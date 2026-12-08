# 四选一自主决策模型（System One / BIGAI GS1）训练与复现指南

本文档系统记录「栗知自习室」人机行测对战中**四选一自主决策模型（System 1）**的数据构建、校准微调方法、离线评测与线上无损合并部署全流程，配套仓库内置脚本 [`scripts/gs1/`](../../scripts/gs1/) 与 [`scripts/serve_gs1.py`](../../scripts/serve_gs1.py) 形成完整工程闭环。

## 1. 为什么采用 System 1 原生决策模型

传统的思维链（CoT）大语言模型在做四选一行测题时，往往需要逐字自回归生成数百个 token，存在单题延迟高（数秒至十余秒）、推理成本高，且仅能给出离散选项字母、难以输出可靠概率分布的问题。

北京通用人工智能研究院（BIGAI）开源的 [GS1（General System One）](https://github.com/bigai-nlco/GS1) 在语言模型主干之上引入交叉注意力决策头（`decision_head`）与自适应注意力路由（`attnres_routers`），在**单步前向传播（Single Forward Pass）**中直接输出四个备选项的校准后验概率分布与整体置信度：

- **低延迟**：微调后的 `bigai/GS1-4B` 在 L4 单卡上单题 P50 延迟仅 **158.93 ms**，可支撑实时并行人机对战；
- **概率可解释**：对战揭晓时不仅展示模型选了哪个选项，还直观呈现 A/B/C/D 四个选项的概率分布与信心程度；
- **协议同源**：与栗知自习室已有的 `POST /v1/systemone`（Choice 原语）完全兼容。

## 2. 端到端训练闭环架构

```text
原始行测多源题库 (LogiQA-zh / ANGO-S1 / C-Eval / 栗知标准题库)
        │
        ▼  scripts/gs1/prepare_dataset.py
  [统一四选一格式 + HTML 清洗 + 隔离解析 + SHA-256 指纹去重与跨集防泄漏]
        │
        ├──▶ train.jsonl (14.9k 去重训练样本)
        └──▶ val.jsonl   (705 题严格零重叠验证集)
                │
                ▼  scripts/gs1/train_systemone.py
  [冻结视觉塔 + LoRA (r=16, alpha=32) + decision_head / attnres_routers]
  [校准联合损失: L = L_NLL + λ · L_Brier]
                │
                ▼
       best_trainable_state.pt (仅增量参数，体积轻量化)
                │
                ▼  scripts/serve_gs1.py --weights ...
  [启动期无损合并 LoRA -> 原生 nn.Linear，零额外推理开销]
                │
                ▼  scripts/gs1/eval_systemone.py
  [综合/分集准确率 + ECE + Multiclass Brier + 置信度覆盖曲线 + P50/P90 延迟]
```

## 3. 步骤一：多源行测数据构建与严格防泄漏去重

行测公开数据集之间存在较多历年真题交叉重复，直接混合会导致验证集指标失真。使用 [`scripts/gs1/prepare_dataset.py`](../../scripts/gs1/prepare_dataset.py) 完成标准化与去重：

1. **格式统一与过滤**：兼容栗知标准题库、LogiQA-zh、ANGO-S1 与 C-Eval 平铺字段，自动过滤非四选一与多选题；
2. **严格隔离解析**：只将模块、材料、题干与 A/B/C/D 选项拼装进 `state`，完全剔除 HTML 噪音与参考解析字段；
3. **SHA-256 内容指纹去重**：对 NFKC 规范化并去除标点/空白后的「材料 + 题干 + 四选项」计算 SHA-256，先执行验证集内部去重，再将所有与验证集指纹碰撞的样本从训练集剔除，确保训练/验证严格零重叠。

```bash
python3 scripts/gs1/prepare_dataset.py \
  --train-input ango=/path/to/ango_train.jsonl \
  --train-input lizhi=/path/to/lizhi_train.json \
  --val-input logiqa=/path/to/logiqa_zh_val.jsonl \
  --val-input ango-val=/path/to/ango_val.jsonl \
  --val-input ceval=/path/to/ceval_civil_val.json \
  --output-dir artifacts/gs1-dataset
```

## 4. 步骤二：参数高效微调与概率校准损失

使用 [`scripts/gs1/train_systemone.py`](../../scripts/gs1/train_systemone.py) 在单卡 GPU（T4 / L4 / RTX 4070 SUPER）上执行微调：

### 4.1 可训练参数划分
- **冻结**：视觉编码器（`vision_tower`）与语言模型主干原始权重；
- **注入 LoRA**：对语言模型注意力与 MLP 关键投影层（`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`）注入低秩适配器（默认 `r=16, alpha=32`），命名规范与推理端 [`scripts/serve_gs1.py`](../../scripts/serve_gs1.py) 完全对齐；
- **联合微调决策头**：全量更新 `decision_head` 与 `attnres_routers`（采用相对更高的学习率 `5e-4`），使跨选项比较能力快速适配中文行测语境。

### 4.2 校准联合损失（NLL + Multiclass Brier Score）

单纯使用交叉熵（NLL）微调决策模型容易导致过自信（预测错误时仍给出 >0.9 概率）。我们在训练中采用 BIGAI 官方校准联合目标：

$$\mathcal{L} = \underbrace{-\log p_y}_{\mathcal{L}_{\text{NLL}}} + \lambda_{\text{brier}} \cdot \underbrace{\sum_{k=1}^{4} \left(p_k - \mathbb{I}[k = y]\right)^2}_{\mathcal{L}_{\text{Brier}}}$$

- 当模型预测错误且过于自信时，Brier 项会施加二次方惩罚，迫使模型在不确定的题目上输出更平滑的概率分布；
- 训练仅保存验证集最优轮次的轻量增量权重 `best_trainable_state.pt`（不提交到 Git 仓库）。

```bash
# 无 GPU 环境下先校验数据与步数规划：
python3 scripts/gs1/train_systemone.py \
  --model bigai/GS1-4B \
  --train-file artifacts/gs1-dataset/train.jsonl \
  --val-file artifacts/gs1-dataset/val.jsonl \
  --output-dir artifacts/gs1-kaogong \
  --dry-run

# 单卡 L4 实际训练：
python3 scripts/gs1/train_systemone.py \
  --model bigai/GS1-4B \
  --train-file artifacts/gs1-dataset/train.jsonl \
  --val-file artifacts/gs1-dataset/val.jsonl \
  --output-dir artifacts/gs1-kaogong \
  --epochs 3 \
  --grad-accum-steps 16 \
  --lr 2e-4 \
  --head-lr 5e-4 \
  --brier-weight 1.0
```

## 5. 步骤三：无损合并部署与概率校准评测

推理启动期通过 [`scripts/serve_gs1.py`](../../scripts/serve_gs1.py) 的 `--weights` 参数加载 `best_trainable_state.pt`，自动推断 LoRA 秩并将 $\Delta W = \frac{\alpha}{r} B A$ 无损合并回原生 `nn.Linear`，实现零额外推理延迟；随后使用 [`scripts/gs1/eval_systemone.py`](../../scripts/gs1/eval_systemone.py) 对 `/v1/systemone` 接口执行全量评测：

```bash
# 1. 启动合并后的自托管推理服务
python3 scripts/serve_gs1.py \
  --model bigai/GS1-4B \
  --weights artifacts/gs1-kaogong/best_trainable_state.pt \
  --served-model-name bigai/GS1-4B-kaogong \
  --cpu-vision \
  --host 127.0.0.1 \
  --port 8000

# 2. 在 705 题去重验证集上评测准确率、ECE、Brier 与置信度覆盖曲线
python3 scripts/gs1/eval_systemone.py \
  --endpoint http://127.0.0.1:8000/v1 \
  --dataset artifacts/gs1-dataset/val.jsonl \
  --model bigai/GS1-4B-kaogong \
  --output-dir artifacts/gs1-eval
```

## 6. 实验基准与校准效果复盘

在 705 道严格去重的中文公务员行测四选一验证集（`LogiQA-zh` 300 题 + `ANGO-S1` 353 题 + `C-Eval` 公务员子集 52 题）上的实测对比如下：

| 模型配置 | 综合准确率 | LogiQA-zh | ANGO-S1 | C-Eval civil | ECE（越低越好） | 单题 P50 延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bigai/GS1-2B`（基座零样本） | 62.27% | 64.00% | 58.92% | 75.00% | 0.0230 | — |
| `bigai/GS1-2B`（3.2k 题微调，T4） | 63.12% | 65.33% | 59.21% | 76.92% | 0.0362 | 385.15 ms |
| `bigai/GS1-4B`（基座零样本） | 73.19% | 78.33% | 68.56% | 75.00% | 0.0490 | — |
| `bigai/GS1-4B`（14.9k 题微调，L4） | **74.18%** | **80.67%** | **68.84%** | 73.08% | **0.0352** | **158.93 ms** |

**校准收益分析**：
- 联合 `NLL + Multiclass Brier` 微调不仅将 `GS1-4B` 在 `LogiQA-zh` 逻辑判断上的准确率从 `78.33%` 提升至 `80.67%`，还将整体 ECE 从 `0.0490` 显著压低至 **`0.0352`**；
- 在选择性决策分析中，当模型置信度 `>= 0.70` 时覆盖 `59.86%` 题目且准确率高达 **`91.23%`**；置信度 `>= 0.80` 时覆盖 `53.76%` 且准确率达 **`92.61%`**，为栗知自习室的人机对战与复盘提供了高可信度的概率参考。
