#!/usr/bin/env python3
"""构建 BIGAI GS1（System One）四选一行测决策模型微调数据集。

核心职责：
  1. 统一解析栗知标准题库（lizhi）、LogiQA-zh、ANGO-S1、C-Eval 公务员子集等四选一数据源；
  2. 清洗 HTML 标签并严格隔离参考解析字段，防止训练输入发生答案泄漏；
  3. 基于规范化文本生成 SHA-256 内容指纹，执行集内去重与跨 train/val 防数据泄漏剔除；
  4. 输出符合 BIGAI GS1 Choice 协议的 JSONL 样本与分来源/分模块统计报告。
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

VALID_LABELS = ("A", "B", "C", "D")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(VALID_LABELS)}
DEFAULT_INSTRUCTIONS = "请根据题目材料、题干与四个备选项，直接做出唯一正确的四选一决策。"

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_OPTION_PREFIX_RE = re.compile(r"^[A-Da-d][\.\、\)\）\s:：]+")
_FINGERPRINT_NOISE_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def strip_html(value: Any) -> str:
    """移除 HTML 标签并反转义实体，返回压缩空白后的纯文本。"""
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = _TAG_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def clean_option_text(value: Any) -> str:
    """规范化单个选项文本，去除重复的 A./B./C./D. 前缀。"""
    text = strip_html(value)
    return _OPTION_PREFIX_RE.sub("", text).strip()


def normalize_for_fingerprint(text: str) -> str:
    """生成用于去重与防泄漏比对的规范化文本（NFKC + 小写 + 去标点空白）。"""
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    return _FINGERPRINT_NOISE_RE.sub("", normalized)


def compute_question_fingerprint(material: str, stem: str, options: dict[str, str]) -> str:
    """根据材料、题干与选项内容计算稳定的 SHA-256 去重指纹。"""
    parts = [
        normalize_for_fingerprint(material),
        normalize_for_fingerprint(stem),
        "|".join(normalize_for_fingerprint(options[key]) for key in VALID_LABELS),
    ]
    payload = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _extract_options(raw: dict[str, Any]) -> dict[str, str] | None:
    """从多种原始格式中抽取标准四选一字典 {'A': ..., 'B': ..., 'C': ..., 'D': ...}。"""
    raw_options = raw.get("options") or raw.get("choices") or raw.get("criteria")
    result: dict[str, str] = {}

    if isinstance(raw_options, dict):
        for key in VALID_LABELS:
            val = raw_options.get(key) or raw_options.get(key.lower())
            if val is not None:
                result[key] = clean_option_text(val)
    elif isinstance(raw_options, list):
        if len(raw_options) == 4:
            for idx, item in enumerate(raw_options):
                if isinstance(item, dict):
                    label = str(item.get("label") or item.get("key") or VALID_LABELS[idx]).strip().upper()
                    text = clean_option_text(item.get("text") or item.get("content") or item.get("html") or "")
                    if label in LABEL_TO_INDEX:
                        result[label] = text
                else:
                    result[VALID_LABELS[idx]] = clean_option_text(item)
    else:
        # 兼容 C-Eval / CSV 风格平铺字段 A / B / C / D
        for key in VALID_LABELS:
            val = raw.get(key) or raw.get(f"option_{key.lower()}")
            if val is not None:
                result[key] = clean_option_text(val)

    if len(result) != 4 or any(not result[k] for k in VALID_LABELS):
        return None
    return result


def _extract_label(raw: dict[str, Any]) -> str | None:
    """解析正确答案标签，仅接受单选 A/B/C/D 或 0~3 整数索引。"""
    answer = raw.get("answer")
    if answer is None:
        answer = raw.get("label")
    if answer is None:
        answer = raw.get("correct")
    if isinstance(answer, int) and 0 <= answer < 4:
        return VALID_LABELS[answer]
    if isinstance(answer, str):
        token = answer.strip().upper()
        if token in LABEL_TO_INDEX:
            return token
        if token.isdigit() and 0 <= int(token) < 4:
            return VALID_LABELS[int(token)]
    return None


def build_decision_state(module: str, material: str, stem: str, options: dict[str, str]) -> str:
    """构造送入 BIGAI GS1 的纯文本决策状态（严格不含解析与参考答案）。"""
    sections: list[str] = []
    if module:
        sections.append(f"【模块】{module}")
    if material:
        sections.append(f"【材料】\n{material}")
    sections.append(f"【题干】\n{stem}")
    option_lines = [f"{key}. {options[key]}" for key in VALID_LABELS]
    sections.append("【选项】\n" + "\n".join(option_lines))
    return "\n\n".join(sections)


def normalize_record(
    raw: dict[str, Any],
    *,
    default_source: str = "custom",
    instructions: str = DEFAULT_INSTRUCTIONS,
) -> dict[str, Any] | None:
    """将单条原始题目转换为 GS1 四选一标准训练样本；不合法或非四选一返回 None。"""
    if not isinstance(raw, dict):
        return None

    # 跳过多选题或非选择题
    qtype = str(raw.get("type") or raw.get("question_type") or "single").strip().lower()
    if qtype not in {"single", "choice", "single_choice", "mc", ""}:
        return None

    options = _extract_options(raw)
    label = _extract_label(raw)
    if options is None or label is None:
        return None

    material = strip_html(raw.get("material") or raw.get("material_html") or raw.get("context") or "")
    stem = strip_html(raw.get("stem") or raw.get("stem_html") or raw.get("question") or "")
    if not stem:
        return None

    module = strip_html(raw.get("module") or raw.get("category") or raw.get("subject") or "综合行测") or "综合行测"
    source = strip_html(raw.get("source") or default_source) or default_source
    fingerprint = compute_question_fingerprint(material, stem, options)
    qid = str(raw.get("id") or f"{source}-{fingerprint[:12]}")

    return {
        "id": qid,
        "source": source,
        "module": module,
        "fingerprint": fingerprint,
        "state": build_decision_state(module, material, stem, options),
        "instructions": instructions,
        "criteria": {key: f"{key}. {options[key]}" for key in VALID_LABELS},
        "label": label,
        "label_index": LABEL_TO_INDEX[label],
    }


def load_raw_records(path: Path) -> list[dict[str, Any]]:
    """读取 JSON 数组、含 questions/items 字段的 JSON 对象或 JSONL 文件。"""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("questions", "items", "data", "records"):
            if isinstance(parsed.get(key), list):
                return parsed[key]
    raise ValueError(f"不支持的数据文件结构: {path}")


def deduplicate_samples(
    samples: Iterable[dict[str, Any]],
    *,
    excluded_fingerprints: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """按内容指纹执行集内去重，并剔除与保留集合（如验证集）碰撞的泄漏样本。"""
    excluded = excluded_fingerprints or set()
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    stats = {"input": 0, "kept": 0, "internal_duplicates": 0, "leakage_removed": 0}

    for sample in samples:
        stats["input"] += 1
        fp = sample["fingerprint"]
        if fp in excluded:
            stats["leakage_removed"] += 1
            continue
        if fp in seen:
            stats["internal_duplicates"] += 1
            continue
        seen.add(fp)
        kept.append(sample)
        stats["kept"] += 1

    return kept, stats


def stratified_split(
    samples: list[dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按模块进行确定性分层划分，保证各模块在验证集中分布均衡。"""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio 必须位于 (0, 1) 区间内。")
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        buckets[sample.get("module", "综合行测")].append(sample)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for module in sorted(buckets):
        items = list(buckets[module])
        rng.shuffle(items)
        val_count = max(1, round(len(items) * val_ratio)) if len(items) > 1 else 0
        val.extend(items[:val_count])
        train.extend(items[val_count:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def summarize_split(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """生成样本集分来源、分模块与答案分布统计摘要。"""
    return {
        "count": len(samples),
        "by_source": dict(sorted(Counter(s["source"] for s in samples).items())),
        "by_module": dict(sorted(Counter(s["module"] for s in samples).items())),
        "by_label": dict(sorted(Counter(s["label"] for s in samples).items())),
    }


def write_jsonl(path: Path, samples: Iterable[dict[str, Any]]) -> None:
    """将样本列表以 UTF-8 JSONL 格式落盘。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")


def _parse_source_spec(spec: str) -> tuple[str, Path]:
    """解析 `source_name=path/to/file` 或直接路径参数。"""
    if "=" in spec:
        source_name, raw_path = spec.split("=", 1)
        return source_name.strip() or "custom", Path(raw_path.strip())
    path = Path(spec)
    return path.stem, path


def _load_and_normalize(specs: list[str]) -> tuple[list[dict[str, Any]], int]:
    """批量加载并规范化多个数据源，返回有效样本列表及丢弃计数。"""
    samples: list[dict[str, Any]] = []
    dropped = 0
    for spec in specs:
        source_name, path = _parse_source_spec(spec)
        for raw in load_raw_records(path):
            normalized = normalize_record(raw, default_source=source_name)
            if normalized is None:
                dropped += 1
            else:
                samples.append(normalized)
    return samples, dropped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="构建 BIGAI GS1（System One）四选一行测微调与去重验证数据集。"
    )
    parser.add_argument(
        "--train-input",
        action="append",
        required=True,
        help="训练数据源，支持 `名称=文件路径` 或直接路径，可重复指定。",
    )
    parser.add_argument(
        "--val-input",
        action="append",
        default=[],
        help="独立验证集数据源（可选）；若未提供则按 --val-ratio 从训练集分层切分。",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="未指定 --val-input 时的分层验证集比例。")
    parser.add_argument("--seed", type=int, default=42, help="分层抽样随机种子。")
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录（写入 train.jsonl / val.jsonl / report.json）。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train_raw, train_dropped = _load_and_normalize(args.train_input)

    if args.val_input:
        val_raw, val_dropped = _load_and_normalize(args.val_input)
        val_samples, val_dedup = deduplicate_samples(val_raw)
        val_fingerprints = {s["fingerprint"] for s in val_samples}
        train_samples, train_dedup = deduplicate_samples(train_raw, excluded_fingerprints=val_fingerprints)
    else:
        val_dropped = 0
        deduped_all, train_dedup = deduplicate_samples(train_raw)
        train_samples, val_samples = stratified_split(deduped_all, val_ratio=args.val_ratio, seed=args.seed)
        val_dedup = {"input": len(val_samples), "kept": len(val_samples), "internal_duplicates": 0, "leakage_removed": 0}

    output_dir: Path = args.output_dir
    write_jsonl(output_dir / "train.jsonl", train_samples)
    write_jsonl(output_dir / "val.jsonl", val_samples)

    report = {
        "dropped_invalid": {"train": train_dropped, "val": val_dropped},
        "deduplication": {"train": train_dedup, "val": val_dedup},
        "splits": {
            "train": summarize_split(train_samples),
            "val": summarize_split(val_samples),
        },
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[gs1-dataset] 完成：train={len(train_samples)} 题, val={len(val_samples)} 题, "
        f"跨集防泄漏剔除={train_dedup['leakage_removed']} 题 -> {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
