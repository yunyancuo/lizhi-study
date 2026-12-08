import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts import serve_gs1
from scripts.gs1.train_systemone import (
    LORA_TARGET_SUFFIXES,
    TrainingConfig,
    calibrated_choice_loss_scalar,
    cosine_warmup_lr,
    extract_trainable_state_dict,
    is_lora_target_module,
    main as train_main,
    plan_training_schedule,
)


class Gs1TrainingTests(unittest.TestCase):
    def test_lora_targets_match_serve_gs1_merge_contract(self) -> None:
        self.assertEqual(LORA_TARGET_SUFFIXES, serve_gs1.LORA_TARGET_SUFFIXES)
        self.assertTrue(is_lora_target_module("language_model.layers.0.self_attn.q_proj"))
        self.assertFalse(is_lora_target_module("vision_tower.encoder.layers.0.self_attn.q_proj"))

    def test_calibrated_choice_loss_nll_plus_brier_math(self) -> None:
        # 均匀分布 [0, 0, 0, 0] -> p = [0.25, 0.25, 0.25, 0.25]
        # NLL = -ln(0.25) = ln(4), Brier = (0.75)^2 + 3 * (0.25)^2 = 0.75
        uniform = calibrated_choice_loss_scalar([0.0, 0.0, 0.0, 0.0], target_index=2, brier_weight=1.0)
        self.assertAlmostEqual(uniform["nll_loss"], math.log(4.0), places=6)
        self.assertAlmostEqual(uniform["brier_loss"], 0.75, places=6)
        self.assertAlmostEqual(uniform["total_loss"], math.log(4.0) + 0.75, places=6)

        # 正确选项置信度更高时，NLL 与 Brier 均严格下降
        confident = calibrated_choice_loss_scalar([0.0, 0.0, 4.0, 0.0], target_index=2, brier_weight=1.0)
        self.assertLess(confident["nll_loss"], uniform["nll_loss"])
        self.assertLess(confident["brier_loss"], uniform["brier_loss"])
        self.assertGreater(confident["target_prob"], 0.9)

    def test_cosine_warmup_lr_schedule(self) -> None:
        lr_start = cosine_warmup_lr(0, 100, 2e-4, warmup_ratio=0.1, min_lr_ratio=0.1)
        lr_peak = cosine_warmup_lr(9, 100, 2e-4, warmup_ratio=0.1, min_lr_ratio=0.1)
        lr_end = cosine_warmup_lr(100, 100, 2e-4, warmup_ratio=0.1, min_lr_ratio=0.1)
        self.assertAlmostEqual(lr_start, 2e-5, places=8)
        self.assertAlmostEqual(lr_peak, 2e-4, places=8)
        self.assertAlmostEqual(lr_end, 2e-5, places=8)

    def test_extract_trainable_state_dict_keeps_only_lora_and_decision_head(self) -> None:
        fake_state = {
            "language_model.layers.0.self_attn.q_proj.base.weight": "frozen",
            "language_model.layers.0.self_attn.q_proj.lora_A": "keep-a",
            "language_model.layers.0.self_attn.q_proj.lora_B": "keep-b",
            "vision_tower.blocks.0.q_proj.lora_A": "frozen-vision",
            "decision_head.cross_attn.weight": "keep-head",
            "attnres_routers.0.weight": "keep-router",
        }
        extracted = extract_trainable_state_dict(fake_state, freeze_vision_tower=True)
        self.assertEqual(
            set(extracted.keys()),
            {
                "language_model.layers.0.self_attn.q_proj.lora_A",
                "language_model.layers.0.self_attn.q_proj.lora_B",
                "decision_head.cross_attn.weight",
                "attnres_routers.0.weight",
            },
        )

    def test_dry_run_generates_schedule_and_plan_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = {
                "id": "q-1",
                "state": "【题干】示例题目",
                "instructions": "直接选出正确选项",
                "criteria": {"A": "A. 1", "B": "B. 2", "C": "C. 3", "D": "D. 4"},
                "label": "B",
                "label_index": 1,
            }
            train_file = root / "train.jsonl"
            val_file = root / "val.jsonl"
            train_file.write_text("\n".join(json.dumps(sample, ensure_ascii=False) for _ in range(32)), encoding="utf-8")
            val_file.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
            out_dir = root / "out"

            rc = train_main(
                [
                    "--model",
                    "bigai/GS1-4B",
                    "--train-file",
                    str(train_file),
                    "--val-file",
                    str(val_file),
                    "--output-dir",
                    str(out_dir),
                    "--epochs",
                    "3",
                    "--grad-accum-steps",
                    "16",
                    "--brier-weight",
                    "1.0",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            plan = json.loads((out_dir / "training_plan.json").read_text(encoding="utf-8"))
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["schedule"]["total_optimizer_steps"], 6)
            self.assertEqual(plan_training_schedule(14900, TrainingConfig())["effective_batch_size"], 16)


if __name__ == "__main__":
    unittest.main()
