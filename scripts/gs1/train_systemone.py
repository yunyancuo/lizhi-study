#!/usr/bin/env python3
"""BIGAI GS1（System One）四选一行测决策模型校准微调脚本。

训练策略与工程设计：
  1. 冻结视觉塔与主干大部分权重，仅对语言模型注意力/MLP 线性层注入低秩 LoRA
     （目标模块后缀与 scripts/serve_gs1.py 完全一致），同时全量微调交叉注意力
     decision_head 与 attnres_routers；
  2. 采用 NLL + Multiclass Brier Score 联合校准损失，兼顾四选一分类准确率与
     后验概率分布校准（降低 ECE，避免过自信）；
  3. 仅导出可训练增量权重 best_trainable_state.pt（LoRA + decision_head +
     attnres_routers），可在推理启动期由 scripts/serve_gs1.py --weights 无损合并
     回原生 nn.Linear，实现零推理额外开销；
  4. 顶层零 PyTorch/Transformers 依赖（按需延迟导入），支持 --dry-run 在无 GPU
     环境下校验数据格式、超参与步数计划。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)

TRAINABLE_HEAD_KEYWORDS = ("decision_head", "attnres_routers")


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    """GS1 四选一校准微调超参配置。"""

    model_name: str = "bigai/GS1-4B"
    train_file: str = ""
    val_file: str = ""
    output_dir: str = "artifacts/gs1-kaogong"
    epochs: int = 3
    batch_size: int = 1
    grad_accum_steps: int = 16
    learning_rate: float = 2e-4
    head_learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    brier_weight: float = 1.0
    label_smoothing: float = 0.0
    freeze_vision_tower: bool = True
    seed: int = 42


def softmax(logits: Sequence[float]) -> list[float]:
    """数值稳定的纯 Python Softmax。"""
    if not logits:
        raise ValueError("logits 不能为空。")
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    denom = sum(exps)
    return [v / denom for v in exps]


def calibrated_choice_loss_scalar(
    logits: Sequence[float],
    target_index: int,
    *,
    brier_weight: float = 1.0,
    label_smoothing: float = 0.0,
) -> dict[str, float]:
    """计算单样本 NLL + Multiclass Brier Score 校准联合损失（纯 Python 参考实现）。

    公式：
      L_nll   = -sum_k q_k * log(p_k)
      L_brier =  sum_k (p_k - q_k)^2
      L_total =  L_nll + brier_weight * L_brier
    """
    num_classes = len(logits)
    if num_classes < 2:
        raise ValueError("选项数量必须不少于 2。")
    if not 0 <= target_index < num_classes:
        raise ValueError(f"target_index 越界: {target_index} (num_classes={num_classes})")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing 必须位于 [0, 1) 区间内。")
    if brier_weight < 0.0:
        raise ValueError("brier_weight 不能为负数。")

    probs = softmax(logits)
    smooth_val = label_smoothing / num_classes
    targets = [
        (1.0 - label_smoothing + smooth_val) if idx == target_index else smooth_val
        for idx in range(num_classes)
    ]

    eps = 1e-12
    nll = -sum(q * math.log(max(p, eps)) for p, q in zip(probs, targets))
    brier = sum((p - q) ** 2 for p, q in zip(probs, targets))
    total = nll + brier_weight * brier
    return {
        "total_loss": total,
        "nll_loss": nll,
        "brier_loss": brier,
        "target_prob": probs[target_index],
    }


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_ratio: float = 0.06,
    min_lr_ratio: float = 0.05,
) -> float:
    """线性预热 + 余弦退火学习率调度。"""
    if total_steps <= 0:
        return base_lr
    clamped_step = max(0, min(step, total_steps))
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0

    if warmup_steps > 0 and clamped_step < warmup_steps:
        return base_lr * (clamped_step + 1) / warmup_steps

    progress = (clamped_step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def is_lora_target_module(module_name: str, *, freeze_vision_tower: bool = True) -> bool:
    """判断模块名是否属于需要注入 LoRA 的语言模型目标线性层。"""
    if freeze_vision_tower and any(
        token in module_name for token in ("vision", "visual", "image_encoder", "mm_projector")
    ):
        return False
    leaf = module_name.rsplit(".", 1)[-1]
    return leaf in LORA_TARGET_SUFFIXES


def is_trainable_param_name(param_name: str, *, freeze_vision_tower: bool = True) -> bool:
    """判断参数名是否属于微调更新集合（LoRA 适配器或决策头/路由器参数）。"""
    if freeze_vision_tower and any(
        token in param_name for token in ("vision", "visual", "image_encoder")
    ):
        return False
    if param_name.endswith(".lora_A") or param_name.endswith(".lora_B"):
        return True
    return any(keyword in param_name for keyword in TRAINABLE_HEAD_KEYWORDS)


def extract_trainable_state_dict(
    full_state_dict: Mapping[str, Any],
    *,
    freeze_vision_tower: bool = True,
) -> dict[str, Any]:
    """从完整状态字典中仅抽取可训练增量参数，确保与 serve_gs1.py --weights 兼容。"""
    return {
        name: tensor
        for name, tensor in full_state_dict.items()
        if is_trainable_param_name(name, freeze_vision_tower=freeze_vision_tower)
    }


def load_jsonl_dataset(path: Path) -> list[dict[str, Any]]:
    """读取由 prepare_dataset.py 生成的四选一 JSONL 样本文件。"""
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "state" not in item or "criteria" not in item or "label_index" not in item:
                raise ValueError(f"{path}:{line_no} 缺少 state / criteria / label_index 必填字段。")
            samples.append(item)
    return samples


def plan_training_schedule(train_count: int, config: TrainingConfig) -> dict[str, Any]:
    """根据样本数与超参计算有效 batch 大小、总优化步数与预热步数。"""
    effective_batch = max(1, config.batch_size * config.grad_accum_steps)
    steps_per_epoch = max(1, math.ceil(train_count / effective_batch))
    total_steps = steps_per_epoch * max(1, config.epochs)
    warmup_steps = max(1, int(total_steps * config.warmup_ratio)) if config.warmup_ratio > 0 else 0
    return {
        "train_samples": train_count,
        "effective_batch_size": effective_batch,
        "steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": total_steps,
        "warmup_steps": warmup_steps,
        "lora_rank": config.lora_rank,
        "lora_alpha": config.lora_alpha,
        "brier_weight": config.brier_weight,
        "freeze_vision_tower": config.freeze_vision_tower,
    }


def run_torch_training(config: TrainingConfig, train_samples: list[dict[str, Any]], val_samples: list[dict[str, Any]]) -> dict[str, Any]:
    """执行实际的 PyTorch + Transformers GS1 校准微调并导出 best_trainable_state.pt。"""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError(
            "未检测到 PyTorch / Transformers 依赖，请先安装推理与训练环境："
            'pip install "torch>=2.5" "transformers>=5.3.0" accelerate'
        ) from exc

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    model = AutoModel.from_pretrained(config.model_name, trust_remote_code=True, torch_dtype=dtype)
    model.to(device)

    class LoRALinear(nn.Module):
        """轻量低秩适配器，参数命名与 scripts/serve_gs1.py 无损合并逻辑一致。"""

        def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
            super().__init__()
            self.base = base
            self.scaling = alpha / rank
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            for p in self.base.parameters():
                p.requires_grad = False

        def forward(self, x: Any) -> Any:
            out = self.base(x)
            delta = F.linear(F.linear(self.dropout(x.float()), self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(out.dtype)

    # 冻结全部参数后，仅激活目标 LoRA 与决策头参数
    for param in model.parameters():
        param.requires_grad = False

    injected_layers = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and is_lora_target_module(name, freeze_vision_tower=config.freeze_vision_tower):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, LoRALinear(module, config.lora_rank, config.lora_alpha, config.lora_dropout))
            injected_layers += 1

    lora_params = []
    head_params = []
    for name, param in model.named_parameters():
        if is_trainable_param_name(name, freeze_vision_tower=config.freeze_vision_tower):
            param.requires_grad = True
            if name.endswith(".lora_A") or name.endswith(".lora_B"):
                lora_params.append(param)
            else:
                head_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": config.learning_rate},
            {"params": head_params, "lr": config.head_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )

    schedule = plan_training_schedule(len(train_samples), config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        t0 = time.perf_counter()

        for idx, sample in enumerate(train_samples, start=1):
            logits = model.forward_choice_logits(
                state=sample["state"],
                instructions=sample.get("instructions", ""),
                criteria=sample["criteria"],
            )
            target = torch.tensor([int(sample["label_index"])], device=device, dtype=torch.long)
            probs = torch.softmax(logits.float(), dim=-1)
            one_hot = F.one_hot(target, num_classes=probs.size(-1)).float()
            nll = F.cross_entropy(logits.float(), target, label_smoothing=config.label_smoothing)
            brier = torch.sum((probs - one_hot) ** 2, dim=-1).mean()
            loss = (nll + config.brier_weight * brier) / config.grad_accum_steps
            loss.backward()
            epoch_loss += float(loss.item()) * config.grad_accum_steps

            if idx % config.grad_accum_steps == 0 or idx == len(train_samples):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                lr_scale = cosine_warmup_lr(
                    global_step, schedule["total_optimizer_steps"], 1.0, warmup_ratio=config.warmup_ratio
                )
                optimizer.param_groups[0]["lr"] = config.learning_rate * lr_scale
                optimizer.param_groups[1]["lr"] = config.head_learning_rate * lr_scale
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        # 验证集评估
        model.eval()
        correct = 0
        with torch.no_grad():
            for sample in val_samples:
                logits = model.forward_choice_logits(
                    state=sample["state"],
                    instructions=sample.get("instructions", ""),
                    criteria=sample["criteria"],
                )
                pred = int(torch.argmax(logits, dim=-1).item())
                if pred == int(sample["label_index"]):
                    correct += 1
        val_acc = correct / max(1, len(val_samples))
        elapsed = time.perf_counter() - t0
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(epoch_loss / max(1, len(train_samples)), 6),
            "val_accuracy": round(val_acc, 6),
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(epoch_record)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            delta_state = extract_trainable_state_dict(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                freeze_vision_tower=config.freeze_vision_tower,
            )
            torch.save(
                {
                    "meta": {
                        "base_model": config.model_name,
                        "lora_rank": config.lora_rank,
                        "lora_alpha": config.lora_alpha,
                        "brier_weight": config.brier_weight,
                        "best_val_accuracy": best_val_acc,
                    },
                    "trainable_state_dict": delta_state,
                },
                output_dir / "best_trainable_state.pt",
            )

    summary = {
        "config": dataclasses.asdict(config),
        "schedule": schedule,
        "injected_lora_layers": injected_layers,
        "best_val_accuracy": round(best_val_acc, 6),
        "history": history,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 LoRA + 决策头 + NLL/Brier 校准联合损失微调 BIGAI GS1 四选一决策模型。"
    )
    parser.add_argument("--model", default="bigai/GS1-4B", help="基座模型名称或本地目录。")
    parser.add_argument("--train-file", required=True, help="训练集 JSONL 路径（由 prepare_dataset.py 生成）。")
    parser.add_argument("--val-file", required=True, help="验证集 JSONL 路径。")
    parser.add_argument("--output-dir", default="artifacts/gs1-kaogong", help="增量权重与日志输出目录。")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4, help="LoRA 学习率。")
    parser.add_argument("--head-lr", type=float, default=5e-4, help="decision_head 与路由器学习率。")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--brier-weight", type=float, default=1.0, help="Multiclass Brier Score 校准项权重。")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="仅校验数据集与训练计划，不加载 GPU 权重。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TrainingConfig(
        model_name=args.model,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.lr,
        head_learning_rate=args.head_lr,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        brier_weight=args.brier_weight,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
    )
    train_samples = load_jsonl_dataset(Path(config.train_file))
    val_samples = load_jsonl_dataset(Path(config.val_file))
    schedule = plan_training_schedule(len(train_samples), config)

    if args.dry_run:
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        plan_payload = {
            "dry_run": True,
            "val_samples": len(val_samples),
            "schedule": schedule,
            "config": dataclasses.asdict(config),
        }
        (output_dir / "training_plan.json").write_text(
            json.dumps(plan_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[gs1-train] dry-run 通过：train={len(train_samples)}, val={len(val_samples)}, "
            f"total_steps={schedule['total_optimizer_steps']}"
        )
        return 0

    run_torch_training(config, train_samples, val_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
