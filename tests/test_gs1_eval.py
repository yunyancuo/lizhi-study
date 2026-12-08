import json
import tempfile
import threading
import unittest
from pathlib import Path

from scripts import serve_gs1
from scripts.gs1.eval_systemone import (
    compute_ece,
    compute_multiclass_brier,
    evaluate_predictions,
    main as eval_main,
    render_markdown_report,
)


class _StubGs1Runtime:
    def __init__(self) -> None:
        self.served_model_name = "bigai/GS1-4B-kaogong"
        self.supports_vision = False

    def predict(self, payload: dict, visual: bool) -> dict:
        state = str(payload["state"])
        if "题1" in state:
            probs = {"A": 0.85, "B": 0.05, "C": 0.05, "D": 0.05}
            value = "A"
        else:
            probs = {"A": 0.15, "B": 0.65, "C": 0.10, "D": 0.10}
            value = "B"
        return {
            "id": "stub-1",
            "model": self.served_model_name,
            "answers": {
                "q": {
                    "type": "choice",
                    "value": value,
                    "confidence": probs[value],
                    "probabilities": probs,
                }
            },
        }


class Gs1EvaluationTests(unittest.TestCase):
    def test_ece_perfect_vs_overconfident(self) -> None:
        # 完美校准：置信度 0.75，4 题里对 3 题 -> ECE = 0
        perfect = compute_ece([0.75, 0.75, 0.75, 0.75], [1, 1, 1, 0], num_bins=10)
        self.assertAlmostEqual(perfect, 0.0, places=6)

        # 严重过自信：置信度 0.95 但全错 -> ECE = 0.95
        overconf = compute_ece([0.95, 0.95], [0, 0], num_bins=10)
        self.assertAlmostEqual(overconf, 0.95, places=6)

    def test_evaluate_predictions_metrics_and_markdown(self) -> None:
        records = [
            {
                "id": "1",
                "source": "LogiQA-zh",
                "module": "判断推理",
                "label": "A",
                "prediction": "A",
                "confidence": 0.85,
                "probabilities": {"A": 0.85, "B": 0.05, "C": 0.05, "D": 0.05},
                "latency_ms": 140.0,
            },
            {
                "id": "2",
                "source": "ANGO-S1",
                "module": "言语理解",
                "label": "B",
                "prediction": "B",
                "confidence": 0.72,
                "probabilities": {"A": 0.10, "B": 0.72, "C": 0.10, "D": 0.08},
                "latency_ms": 160.0,
            },
            {
                "id": "3",
                "source": "ANGO-S1",
                "module": "言语理解",
                "label": "C",
                "prediction": "D",
                "confidence": 0.55,
                "probabilities": {"A": 0.15, "B": 0.15, "C": 0.15, "D": 0.55},
                "latency_ms": 180.0,
            },
        ]
        metrics = evaluate_predictions(records)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3, places=5)
        self.assertEqual(metrics["by_source"]["LogiQA-zh"]["accuracy"], 1.0)
        self.assertEqual(metrics["by_source"]["ANGO-S1"]["accuracy"], 0.5)
        self.assertEqual(metrics["latency_ms"]["p50"], 160.0)
        self.assertGreater(compute_multiclass_brier(records), 0.0)

        # >= 0.70 阈值覆盖 2/3 且选择性准确率 100%
        curve_70 = [row for row in metrics["confidence_curve"] if row["threshold"] == 0.70][0]
        self.assertEqual(curve_70["count"], 2)
        self.assertEqual(curve_70["accuracy"], 1.0)

        md = render_markdown_report(metrics, model_label="bigai/GS1-4B-kaogong")
        self.assertIn("System One 四选一评测报告", md)
        self.assertIn("LogiQA-zh", md)
        self.assertIn(">= 0.70", md)

    def test_online_http_evaluation_against_serve_gs1(self) -> None:
        stub = _StubGs1Runtime()
        server = serve_gs1.SystemOneHTTPServer(
            ("127.0.0.1", 0),
            served_model_name=stub.served_model_name,
            decide_fn=stub.predict,
            api_key="",
            vision_enabled=False,
            device_label="cpu",
            strict_model_name=False,
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dataset_path = root / "val.jsonl"
                samples = [
                    {
                        "id": "q1",
                        "source": "LogiQA-zh",
                        "module": "判断推理",
                        "state": "题1：测试题干",
                        "instructions": "请选择唯一正确答案",
                        "criteria": {"A": "A. 1", "B": "B. 2", "C": "C. 3", "D": "D. 4"},
                        "label": "A",
                    },
                    {
                        "id": "q2",
                        "source": "C-Eval",
                        "module": "政治理论",
                        "state": "题2：测试题干",
                        "instructions": "请选择唯一正确答案",
                        "criteria": {"A": "A. 1", "B": "B. 2", "C": "C. 3", "D": "D. 4"},
                        "label": "B",
                    },
                ]
                dataset_path.write_text(
                    "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8"
                )
                out_dir = root / "eval_out"
                rc = eval_main(
                    [
                        "--endpoint",
                        f"http://127.0.0.1:{port}/v1",
                        "--dataset",
                        str(dataset_path),
                        "--model",
                        "bigai/GS1-4B-kaogong",
                        "--output-dir",
                        str(out_dir),
                    ]
                )
                self.assertEqual(rc, 0)
                metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(metrics["count"], 2)
                self.assertEqual(metrics["accuracy"], 1.0)
                self.assertTrue((out_dir / "report.md").exists())
                self.assertTrue((out_dir / "predictions.jsonl").exists())
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
