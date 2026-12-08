#!/usr/bin/env python3
"""BIGAI GS1（System One）四选一行测离线与在线评测脚本。

支持两种评测模式：
  1. 在线接口评测（--endpoint http://127.0.0.1:8000/v1 --dataset val.jsonl）：
     逐题调用 POST /v1/systemone，记录选项概率分布、预测答案与单题延迟；
  2. 离线结果分析（--predictions preds.jsonl）：
     直接基于已落盘的预测结果计算综合/分来源/分模块准确率、ECE、Multiclass Brier
     与多阈值置信度-覆盖率-准确率曲线，并生成 JSON 与 Markdown 评测报告。
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_LABELS = ("A", "B", "C", "D")


def normalize_probs(raw_probs: Mapping[str, Any]) -> dict[str, float]:
    """规范化四选一概率分布，确保 A/B/C/D 键齐全且总和为 1。"""
    values = {label: max(0.0, float(raw_probs.get(label, 0.0))) for label in VALID_LABELS}
    total = sum(values.values())
    if total <= 0.0:
        return {label: 0.25 for label in VALID_LABELS}
    return {label: val / total for label, val in values.items()}


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[int],
    *,
    num_bins: int = 10,
) -> float:
    """计算等宽分箱 Expected Calibration Error（ECE）。"""
    if len(confidences) != len(correctness):
        raise ValueError("confidences 与 correctness 长度必须一致。")
    n = len(confidences)
    if n == 0:
        return 0.0
    if num_bins <= 0:
        raise ValueError("num_bins 必须为正整数。")

    bins_conf: list[list[float]] = [[] for _ in range(num_bins)]
    bins_acc: list[list[int]] = [[] for _ in range(num_bins)]

    for conf, corr in zip(confidences, correctness):
        clamped = min(1.0, max(0.0, float(conf)))
        idx = min(num_bins - 1, int(clamped * num_bins))
        bins_conf[idx].append(clamped)
        bins_acc[idx].append(int(bool(corr)))

    ece = 0.0
    for b_conf, b_acc in zip(bins_conf, bins_acc):
        if not b_conf:
            continue
        avg_conf = sum(b_conf) / len(b_conf)
        avg_acc = sum(b_acc) / len(b_acc)
        ece += (len(b_conf) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_multiclass_brier(records: Sequence[Mapping[str, Any]]) -> float:
    """计算多分类 Brier Score：mean_i sum_k (p_{i,k} - y_{i,k})^2。"""
    if not records:
        return 0.0
    total = 0.0
    for rec in records:
        probs = normalize_probs(rec["probabilities"])
        label = str(rec["label"]).upper()
        total += sum((probs[k] - (1.0 if k == label else 0.0)) ** 2 for k in VALID_LABELS)
    return total / len(records)


def percentile(values: Sequence[float], q: float) -> float | None:
    """计算线性插值分位数（q 取值 0~100）。"""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def evaluate_predictions(
    records: Sequence[Mapping[str, Any]],
    *,
    thresholds: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90),
    num_bins: int = 10,
) -> dict[str, Any]:
    """汇总准确率、分来源/分模块准确率、ECE、Brier、置信度曲线与延迟统计。"""
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "accuracy": 0.0,
            "ece": 0.0,
            "brier": 0.0,
            "by_source": {},
            "by_module": {},
            "confidence_curve": [],
            "latency_ms": {"p50": None, "p90": None, "p99": None},
        }

    confidences: list[float] = []
    correctness: list[int] = []
    latencies: list[float] = []
    source_hits: dict[str, list[int]] = defaultdict(list)
    module_hits: dict[str, list[int]] = defaultdict(list)

    for rec in records:
        probs = normalize_probs(rec["probabilities"])
        pred = str(rec.get("prediction") or max(VALID_LABELS, key=lambda k: probs[k])).upper()
        label = str(rec["label"]).upper()
        conf = float(rec.get("confidence", probs[pred]))
        hit = int(pred == label)

        confidences.append(conf)
        correctness.append(hit)
        source_hits[str(rec.get("source") or "unknown")].append(hit)
        module_hits[str(rec.get("module") or "综合行测")].append(hit)
        if rec.get("latency_ms") is not None:
            latencies.append(float(rec["latency_ms"]))

    curve = []
    for thr in thresholds:
        selected = [hit for conf, hit in zip(confidences, correctness) if conf >= thr]
        coverage = len(selected) / n
        sel_acc = (sum(selected) / len(selected)) if selected else None
        curve.append(
            {
                "threshold": round(float(thr), 2),
                "count": len(selected),
                "coverage": round(coverage, 6),
                "accuracy": round(sel_acc, 6) if sel_acc is not None else None,
            }
        )

    def _agg(bucket: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
        return {
            key: {"count": len(vals), "accuracy": round(sum(vals) / len(vals), 6)}
            for key, vals in sorted(bucket.items())
        }

    return {
        "count": n,
        "accuracy": round(sum(correctness) / n, 6),
        "ece": round(compute_ece(confidences, correctness, num_bins=num_bins), 6),
        "brier": round(compute_multiclass_brier(records), 6),
        "by_source": _agg(source_hits),
        "by_module": _agg(module_hits),
        "confidence_curve": curve,
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 2) if latencies else None,
            "p90": round(percentile(latencies, 90), 2) if latencies else None,
            "p99": round(percentile(latencies, 99), 2) if latencies else None,
        },
    }


def render_markdown_report(metrics: Mapping[str, Any], *, model_label: str = "bigai/GS1") -> str:
    """将评测指标渲染为便于归档与汇报的 Markdown 摘要报告。"""
    lines = [
        f"# System One 四选一评测报告（{model_label}）",
        "",
        "## 核心指标",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 样本总量 | {metrics['count']} |",
        f"| 综合准确率 | {metrics['accuracy'] * 100:.2f}% |",
        f"| ECE（校准误差） | {metrics['ece']:.4f} |",
        f"| Multiclass Brier | {metrics['brier']:.4f} |",
    ]
    lat = metrics.get("latency_ms") or {}
    if lat.get("p50") is not None:
        lines.append(f"| 单题延迟 P50 / P90 / P99 | {lat['p50']} ms / {lat['p90']} ms / {lat['p99']} ms |")

    if metrics.get("by_source"):
        lines.extend(["", "## 分来源准确率", "", "| 数据来源 | 题量 | 准确率 |", "| --- | ---: | ---: |"])
        for src, info in metrics["by_source"].items():
            lines.append(f"| {src} | {info['count']} | {info['accuracy'] * 100:.2f}% |")

    if metrics.get("confidence_curve"):
        lines.extend(["", "## 置信度阈值-覆盖率-准确率曲线", "", "| 置信度阈值 | 覆盖题数 | 覆盖率 | 选择性准确率 |", "| --- | ---: | ---: | ---: |"])
        for row in metrics["confidence_curve"]:
            acc_str = f"{row['accuracy'] * 100:.2f}%" if row["accuracy"] is not None else "—"
            lines.append(f"| >= {row['threshold']:.2f} | {row['count']} | {row['coverage'] * 100:.2f}% | {acc_str} |")

    return "\n".join(lines) + "\n"


def query_systemone_endpoint(
    endpoint: str,
    model: str,
    sample: Mapping[str, Any],
    *,
    api_key: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """向 POST {endpoint}/systemone 发送单题四选一请求并解析响应。"""
    url = endpoint.rstrip("/") + "/systemone"
    payload = {
        "model": model,
        "state": sample["state"],
        "questions": {
            "q": {
                "type": "choice",
                "instructions": sample.get("instructions") or "请选择唯一正确的选项。",
                "criteria": sample["criteria"],
            }
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    answer_obj = (body.get("answers") or {}).get("q") or {}
    probs = normalize_probs(answer_obj.get("probabilities") or {})
    prediction = str(answer_obj.get("value") or max(VALID_LABELS, key=lambda k: probs[k])).upper()
    confidence = float(answer_obj.get("confidence", probs[prediction]))
    return {
        "id": sample.get("id", ""),
        "source": sample.get("source", "unknown"),
        "module": sample.get("module", "综合行测"),
        "label": str(sample["label"]).upper(),
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probs,
        "latency_ms": round(latency_ms, 2),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评测 BIGAI GS1（System One）四选一准确率与概率校准指标。")
    parser.add_argument("--predictions", type=Path, help="离线预测结果 JSONL（与 --endpoint 二选一）。")
    parser.add_argument("--endpoint", default="", help="在线 /v1 接口基地址，例如 http://127.0.0.1:8000/v1。")
    parser.add_argument("--dataset", type=Path, help="在线评测使用的验证集 JSONL（由 prepare_dataset.py 生成）。")
    parser.add_argument("--model", default="bigai/GS1-4B", help="请求字段中的模型名及报告标题。")
    parser.add_argument("--api-key", default="", help="可选 Bearer 密钥。")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--bins", type=int, default=10, help="ECE 分箱数。")
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录（metrics.json / report.md）。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.predictions:
        records = _read_jsonl(args.predictions)
    elif args.endpoint and args.dataset:
        dataset = _read_jsonl(args.dataset)
        records = [
            query_systemone_endpoint(args.endpoint, args.model, sample, api_key=args.api_key, timeout=args.timeout)
            for sample in dataset
        ]
        with (output_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        raise SystemExit("必须提供 --predictions，或同时提供 --endpoint 与 --dataset。")

    metrics = evaluate_predictions(records, num_bins=args.bins)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "report.md").write_text(
        render_markdown_report(metrics, model_label=args.model), encoding="utf-8"
    )
    print(
        f"[gs1-eval] 完成：n={metrics['count']}, acc={metrics['accuracy'] * 100:.2f}%, "
        f"ece={metrics['ece']:.4f}, brier={metrics['brier']:.4f} -> {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
