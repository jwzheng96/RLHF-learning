# 4.1 偏好数据与 Bradley-Terry 模型

Reward Model (RM, 奖励模型) 把"人类对回答的偏好"压缩成一个标量函数 $r_\phi(x, y)$，让 PPO/GRPO 可以拿它做梯度优化。下面是它的数学基础与训练目标。

## 偏好数据的形态

经典格式：成对偏好。

```json
{
  "prompt": "...",
  "chosen":  "...",   // 人类（或 AI）认为更好的回答
  "rejected": "..."   // 较差的回答
}
```

代表数据集：
- `Anthropic/hh-rlhf`（helpful + harmless 两个 split）
- `HuggingFaceH4/ultrafeedback_binarized`（GPT-4 标注的 64k 对）
- `OpenAssistant/oasst1`（人工标注 + 排名）
- `nvidia/HelpSteer2`（多维度评分）

进阶形态：
- **K-wise ranking**：给 K 个回答整体排序（InstructGPT 用 K=4-9）
- **Scalar rating**：1-7 分（HelpSteer 用 5 维度评分）
- **Single-side signal**：只有"好"或"坏"标签（KTO 使用）

成对偏好是最普适的格式，因为 K-wise 可以拆成 $\binom{K}{2}$ 对，scalar 也可以转成对（取分差最大的对）。

## Bradley-Terry 模型

**Bradley-Terry (BT) 模型** 是统计学里最经典的成对偏好模型（1952 年提出，用于体育排名）。它假设每个对象 $y$ 有一个"实力" $r(y)$，则 $y_w$ 战胜 $y_l$ 的概率：

$$
P(y_w \succ y_l) = \frac{\exp(r(y_w))}{\exp(r(y_w)) + \exp(r(y_l))} = \sigma(r(y_w) - r(y_l))
$$

其中 $\sigma$ 是 sigmoid。这正是 logistic regression。

把 reward 视为 $r_\phi(x, y)$（依赖 prompt），训练目标是 **最大化偏好对数据集上的似然**：

$$
\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim D} \bigl[ \log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l)) \bigr]
$$

直觉：让 chosen 的 reward 比 rejected 的 reward 更高，差距越大 loss 越小（但被 sigmoid 饱和）。

**Reward 是相对的**：BT 模型对 reward 加任意常数不变。这意味着训出来的 RM 输出**绝对值无意义**，只有差值有意义。

> 工业实践：这是为什么所有 RLHF 算法里，PPO 会做 advantage standardization（减均值除标准差），DPO 直接用 reward 差。**不要** 试图给 RM 加 L2 正则把 reward 拉回某个范围——会损害比较能力。

## 模型架构：从 LM 到 RM

RM 的网络结构：

```
[input_ids]
    ↓
Transformer (从 SFT 模型初始化)
    ↓
final hidden state [B, T, H]
    ↓
取最后一个非 pad token 的 hidden state [B, H]
    ↓
Linear(H → 1)        ← 唯一新增层
    ↓
scalar reward [B]
```

PyTorch 实现（TRL `RewardTrainer` 用的就是 `AutoModelForSequenceClassification` num_labels=1）：

```python
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen2.5-0.5B",
    num_labels=1,
    torch_dtype=torch.bfloat16,
)
```

它会自动：
1. 加一层 `score` linear（H → 1），随机初始化
2. forward 时返回 `logits` 形状 `[B, 1]`，对应序列分

**关键细节**：是「最后一个非 pad token」，不是 `[CLS]` 或第一个。代码：

```python
# transformers/src/transformers/models/llama/modeling_llama.py
# LlamaForSequenceClassification.forward
sequence_lengths = (input_ids != pad_id).sum(dim=-1) - 1
pooled = hidden_states[range(batch_size), sequence_lengths]
logits = self.score(pooled)
```

## 完整 loss 计算

把一对样本 `(prompt, chosen, rejected)` 喂给同一个 RM，得到两个标量，做 BT loss：

```python
def reward_loss(model, batch):
    # batch["chosen_input_ids"]:   [B, T1]
    # batch["rejected_input_ids"]: [B, T2]
    r_chosen   = model(batch["chosen_input_ids"]).logits.squeeze(-1)   # [B]
    r_rejected = model(batch["rejected_input_ids"]).logits.squeeze(-1) # [B]
    loss = -F.logsigmoid(r_chosen - r_rejected).mean()
    return loss, r_chosen, r_rejected
```

监控指标：
- `train/accuracy = (r_chosen > r_rejected).float().mean()` ——希望 >70%
- `train/margin = (r_chosen - r_rejected).mean()` ——越大越自信
- `train/reward_chosen_mean`, `train/reward_rejected_mean` ——单独看是否合理

## 加 margin 项（可选）

LLaMA-2 论文引入了 **margin penalty**，希望偏好越强差距越大：

$$
\mathcal{L}^{\text{margin}} = -\log \sigma(r_w - r_l - m(\text{pref\_strength}))
$$

其中 $m$ 是预设的 margin：significantly better → m=1, slightly better → m=0.25。LLaMA-2 报告这能提升 RM 准确率 0.5-1 个点。

但需要细粒度的偏好强度标注，多数公开数据集没有，所以使用不广泛。

## K-wise ranking loss

如果数据是 K 个回答的排序，最简单的处理：

**Plackett-Luce 模型**（BT 的 K 维推广）：

$$
P(y_1 \succ y_2 \succ \dots \succ y_K) = \prod_{k=1}^{K-1} \frac{\exp(r(y_k))}{\sum_{j=k}^{K} \exp(r(y_j))}
$$

或更简单：把 K 维排序拆成 $\binom{K}{2}$ 对，每对算 BT loss 后平均（InstructGPT 论文这么做）。

## 训练 RM 的超参经验

| 超参 | 典型值 | 说明 |
|---|---|---|
| LR | 5e-6 ~ 1e-5 | 比 SFT 还小，RM 容易过拟合 |
| Epoch | 1 | 多过几乎必过拟合 |
| Batch size | 64 – 256 pairs | 越大越稳 |
| Init | SFT model | 不要用 base model |
| Pooling | last non-pad | 别用 mean pool |
| Weight decay | 0.01 | 适度正则有帮助 |

> 工业实践：RM 训 **1 epoch** 是 InstructGPT 论文里的经验，几乎所有后续工作都验证了——超过 1 epoch，validation accuracy 不增，但 PPO 阶段的 reward hacking 会显著加重，因为 RM 学到了训练集的虚假模式。

## RM 的两个本质局限

1. **分布偏移（distribution shift）**：RM 在 SFT 模型的输出分布上训练，但 PPO 训练时 policy 会逐渐偏离 SFT。一旦超出 RM 见过的分布，RM 的判断变得不可靠 → reward hacking。
2. **过度自信**：BT 模型用 sigmoid，r_w - r_l = 5 已经几乎 100% 偏好；超过 10 实际上无意义但 PPO 仍会推。所以 PPO 阶段常对 reward 做 normalize / clip。

应对策略：
- 训 reward model **ensemble**（多个 seed），用方差估计 uncertainty，在不确定时减小 reward 权重（Anthropic, *Reward Model Ensembles Help Mitigate Overoptimization*）。
- **Iterative RM**：每轮 PPO 后，让 RM 也在新分布上更新（Tülu-3 路线）。

## 一段最小可运行 RM 训练 loop

```python
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen2.5-0.5B", num_labels=1, torch_dtype=torch.bfloat16
).cuda()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

opt = torch.optim.AdamW(model.parameters(), lr=5e-6)
loader = DataLoader(my_pref_dataset, batch_size=8, collate_fn=pref_collator)

for step, batch in enumerate(loader):
    batch = {k: v.cuda() for k, v in batch.items()}
    r_w = model(input_ids=batch["chosen_ids"]).logits.squeeze(-1)
    r_l = model(input_ids=batch["rejected_ids"]).logits.squeeze(-1)
    loss = -F.logsigmoid(r_w - r_l).mean()
    loss.backward()
    opt.step(); opt.zero_grad()
    acc = (r_w > r_l).float().mean().item()
    if step % 10 == 0:
        print(f"step {step}  loss {loss.item():.4f}  acc {acc:.3f}")
```

完整可分布式版在 [`examples/minimal-rm/`](../../examples/minimal-rm/)。

## RM 训练健康曲线（W&B 实拍）

下面是一份在 `HuggingFaceH4/ultrafeedback_binarized` 上训 Qwen2.5-0.5B 1 epoch 的典型曲线（按 step 平均后的数值）：

| step | train/loss | train/accuracy | margin | rejected mean | chosen mean |
|---|---|---|---|---|---|
| 50    | 0.681 | 0.55 | 0.18 | -0.05 | +0.13 |
| 200   | 0.612 | 0.66 | 0.61 | -0.21 | +0.40 |
| 500   | 0.541 | 0.72 | 1.04 | -0.36 | +0.68 |
| 1000  | 0.493 | 0.76 | 1.41 | -0.48 | +0.93 |
| 1500  | 0.467 | 0.78 | 1.62 | -0.55 | +1.07 |

健康判定：
- `accuracy` 不应超过 0.85（说明数据集对模型太简单，可能需要换难一点的）
- `margin` 增长应平滑，突然飙到 5+ 是 reward outlier
- chosen / rejected mean 维持 ±2 量级，否则 PPO 阶段需要更激进的 reward whitening

## RM 训练问题速查

| 症状 | 可能根因 | 处置 |
|---|---|---|
| accuracy 卡在 0.5 | label 没传进 model / pad_token_id 没设 | `model.config.pad_token_id = tok.pad_token_id` |
| margin 暴涨到 10+ | 数据中存在极端长度差 (length leak) | 加 `--center_rewards_coefficient 0.01` |
| eval/loss 远高于 train | 过拟合（多 epoch 是主因） | 只训 1 epoch；或换更大数据 |
| RewardBench Chat-Hard < 0.4 | base model 区分能力不足 | 上 1.5B/3B base；或加 chat-hard 难例数据 |
| `train/loss` 是 NaN | reward outlier × BF16 溢出 | reward clip 到 ±10；或切 FP32 |
| step 0 loss 不是 ~0.693 | 第一次 forward 就有偏好（init bias 残留） | 一般不影响；只要 loss 在下降即可 |

## 在 RewardBench 上验证

```bash
pip install rewardbench
rewardbench --model ./out-rm --batch_size 4
```

期望输出（Qwen2.5-0.5B baseline，1 epoch ultrafeedback）：

```
============================================================
Model:    ./out-rm
Reward Bench Results
============================================================
  Chat:        0.852
  Chat-Hard:   0.421
  Safety:      0.689
  Reasoning:   0.583
============================================================
  Average:     0.636
```

经验对照：
- Chat ≥ 0.85, Chat-Hard ≥ 0.45 → 可直接拿去做 DPO/PPO
- Chat ≥ 0.90, Chat-Hard < 0.40 → 数据对 RM 太"水"，建议引入难例
- 任何一项 < 0.55 → 数据 / base / 训练超参之一有问题，回查

## 延伸阅读

- 论文：Bradley & Terry, *Rank Analysis of Incomplete Block Designs*, Biometrika 1952
- 论文：Stiennon et al., *Learning to summarize from human feedback*, 2020（RM 范式首次系统化）
- 论文：Coste et al., *Reward Model Ensembles Help Mitigate Overoptimization*, 2024
- 代码：`trl/trainer/reward_trainer.py`（下一节深入）
- 代码：`transformers/src/transformers/models/llama/modeling_llama.py:LlamaForSequenceClassification`
