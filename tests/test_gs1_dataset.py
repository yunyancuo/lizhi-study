import json
import tempfile
import unittest
from pathlib import Path

from scripts.gs1.prepare_dataset import (
    compute_question_fingerprint,
    deduplicate_samples,
    main as prepare_main,
    normalize_record,
    stratified_split,
)


class Gs1DatasetPipelineTests(unittest.TestCase):
    def test_normalize_record_strips_html_and_excludes_analysis(self) -> None:
        raw = {
            "id": "q-001",
            "module": "言语理解与表达",
            "material_html": "<p>某地推行<strong>数字政务</strong>改革。</p>",
            "stem_html": "<p>下列哪项最能概括文意？</p>",
            "options": [
                {"label": "A", "html": "<p>A. 提升政务效率</p>"},
                {"label": "B", "html": "<p>B、增加审批流程</p>"},
                {"label": "C", "html": "<p>减少公众参与</p>"},
                {"label": "D", "html": "<p>取消线下窗口</p>"},
            ],
            "answer": "a",
            "analysis": "【内部解析】本题选 A，绝对不能泄漏进 state。",
        }
        sample = normalize_record(raw, default_source="lizhi")
        self.assertIsNotNone(sample)
        assert sample is not None
        self.assertEqual(sample["label"], "A")
        self.assertEqual(sample["label_index"], 0)
        self.assertNotIn("<p>", sample["state"])
        self.assertNotIn("内部解析", sample["state"])
        self.assertEqual(sample["criteria"]["A"], "A. 提升政务效率")
        self.assertEqual(sample["criteria"]["B"], "B. 增加审批流程")

    def test_normalize_record_rejects_non_four_choice_and_multi_answer(self) -> None:
        self.assertIsNone(
            normalize_record(
                {
                    "type": "multiple",
                    "stem": "多选题",
                    "options": ["一", "二", "三", "四"],
                    "answer": "AB",
                }
            )
        )
        self.assertIsNone(
            normalize_record(
                {
                    "stem": "只有三个选项",
                    "options": ["一", "二", "三"],
                    "answer": "A",
                }
            )
        )

    def test_deduplicate_and_prevent_train_val_leakage(self) -> None:
        base_q = {
            "stem": "如果所有甲都是乙，且部分丙是甲，那么可以推出：",
            "A": "部分丙是乙",
            "B": "所有乙都是甲",
            "C": "所有丙都是乙",
            "D": "没有丙是乙",
            "answer": 0,
        }
        variant_q = {
            "stem": "  如果所有甲都是乙，且部分丙是甲，那么可以推出: ",
            "options": ["A. 部分丙是乙", "B. 所有乙都是甲", "C. 所有丙都是乙", "D. 没有丙是乙"],
            "answer": "A",
        }
        s1 = normalize_record(base_q, default_source="logiqa")
        s2 = normalize_record(variant_q, default_source="ango")
        assert s1 is not None and s2 is not None
        self.assertEqual(s1["fingerprint"], s2["fingerprint"])

        kept, stats = deduplicate_samples([s1, s2], excluded_fingerprints={s1["fingerprint"]})
        self.assertEqual(kept, [])
        self.assertEqual(stats["leakage_removed"], 2)

    def test_cli_end_to_end_with_explicit_val_and_stratified_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path = root / "train_raw.jsonl"
            val_path = root / "val_raw.json"

            records = []
            for idx in range(10):
                records.append(
                    {
                        "id": f"t-{idx}",
                        "module": "判断推理" if idx < 5 else "资料分析",
                        "stem": f"测试题干编号 {idx}",
                        "options": [f"甲{idx}", f"乙{idx}", f"丙{idx}", f"丁{idx}"],
                        "answer": ["A", "B", "C", "D"][idx % 4],
                    }
                )
            # 故意在训练集塞入一条与验证集重复的题
            train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
            val_path.write_text(json.dumps([records[0], records[5]], ensure_ascii=False), encoding="utf-8")

            out_explicit = root / "out_explicit"
            rc = prepare_main(
                [
                    "--train-input",
                    f"ango={train_path}",
                    "--val-input",
                    f"logiqa={val_path}",
                    "--output-dir",
                    str(out_explicit),
                ]
            )
            self.assertEqual(rc, 0)
            report = json.loads((out_explicit / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["splits"]["val"]["count"], 2)
            self.assertEqual(report["splits"]["train"]["count"], 8)
            self.assertEqual(report["deduplication"]["train"]["leakage_removed"], 2)

            # 测试无独立验证集时的分层切分
            train_split, val_split = stratified_split(
                [normalize_record(r) for r in records],  # type: ignore[list-item]
                val_ratio=0.2,
                seed=7,
            )
            self.assertEqual(len(train_split) + len(val_split), 10)
            self.assertEqual({s["module"] for s in val_split}, {"判断推理", "资料分析"})

    def test_fingerprint_is_deterministic(self) -> None:
        fp1 = compute_question_fingerprint("材料", "题干", {"A": "1", "B": "2", "C": "3", "D": "4"})
        fp2 = compute_question_fingerprint(" 材料 ", "题干！", {"A": "1", "B": "2", "C": "3", "D": "4"})
        self.assertEqual(fp1, fp2)


if __name__ == "__main__":
    unittest.main()
