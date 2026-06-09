# 7.2 KTO：只要单边反馈

**KTO（Kahneman-Tversky Optimization, Ethayarajh et al., 2024）** 解决了 DPO 的一个实际工程痛点：**很多场景拿不到成对偏好数据，只有「这个回答好/坏」的单边标签**。

典型例子：
- 用户在产品里 thumbs up / thumbs down 单个回答（没有对比对象）
- 在安全审核里，标"违规"或"不违规"
- 在 A/B 测试里，只有用户是否点击 / 留存

KTO 允许**直接用这种单边数据训对齐**，不必凑成对。

## 数学来源：Kahneman-Tversky 价值函数

KTO 借用了行为经济学里 Kahneman 与 Tversky 的 **prospect theory**——人类对"赢"和"亏"的敏感度不对称。形式上：

$$
v(z) = \begin{cases}
1 - \exp(-\lambda_D \cdot z) & z \geq 0 \text{ (good)} \\
-\lambda_U \cdot (1 - \exp(\lambda_D \cdot z)) & z < 0 \text{ (bad)}
\end{cases}
$$

其中 $z$ 是 implicit reward 与 reference reward 的差，$\lambda_D, \lambda_U$ 是 "desirable / undesirable" 权重（一般 $\lambda_U > \lambda_D$ 因为人类损失厌恶）。

## KTO loss

对每条样本 $(x, y, \text{label})$，label ∈ {desirable, undesirable}：

$$
\hat r_\theta(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} \quad \text{(implicit reward)}
$$

$$
z_0(x) = \beta \cdot \mathrm{KL}(\pi_\theta \| \pi_{\text{ref}}) \quad \text{(reference point)}
$$

$$
\mathcal{L}_{\text{KTO}} = \mathbb{E}_{(x,y) \sim D}\bigl[w(y) \cdot (1 - v(\hat r - z_0))\bigr]
$$

其中 $w(y) = \lambda_D$ 如果 desirable，$\lambda_U$ 如果 undesirable，$v$ 用 sigmoid 近似。

简化版（实际代码用的形式，TRL `kto_trainer.py`）：

```python
def kto_loss(policy_chosen_logps, policy_rejected_logps,
             ref_chosen_logps, ref_rejected_logps,
             policy_KL_logps, ref_KL_logps,
             beta=0.1, desirable_weight=1.0, undesirable_weight=1.0):
    
    chosen_rewards   = beta * (policy_chosen_logps   - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    
    # KL 估计 —— 在不相关 prompt-response 上算 batch 平均 KL，作为 reference 点
    kl = (policy_KL_logps - ref_KL_logps).mean().clamp(min=0)
    
    if len(chosen_rewards) > 0:
        chosen_losses = 1 - F.sigmoid(beta * (chosen_rewards - kl))
        chosen_losses = desirable_weight * chosen_losses
    else:
        chosen_losses = torch.tensor(0.0)
    
    if len(rejected_rewards) > 0:
        rejected_losses = 1 - F.sigmoid(beta * (kl - rejected_rewards))
        rejected_losses = undesirable_weight * rejected_losses
    else:
        rejected_losses = torch.tensor(0.0)
    
    return torch.cat([chosen_losses, rejected_losses]).mean()
```

直观：
- chosen 样本希望 `r > kl`（reward 高于 reference 基线）
- rejected 样本希望 `r < kl`
- 用 sigmoid + (1 - sigmoid) 形式让两边贡献都有界

## 数据格式

KTO 数据集只需要：

```json
{
  "prompt": "...",
  "completion": "...",
  "label": true        // true = desirable, false = undesirable
}
```

完全不需要成对。一个 prompt 可以有任意数量 completion，每条独立标签。

> 工业实践：KTO **对数据 imbalance 友好**——可以 chosen:rejected = 5:1 或 1:10，调 `desirable_weight` / `undesirable_weight` 即可。DPO 要求 1:1 严格成对。

## TRL KTOTrainer

```python
from trl import KTOTrainer, KTOConfig

config = KTOConfig(
    output_dir="./kto-qwen",
    beta=0.1,
    desirable_weight=1.0,
    undesirable_weight=1.0,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    learning_rate=5e-7,
    bf16=True,
)

trainer = KTOTrainer(
    model=policy,
    ref_model=ref_policy,
    args=config,
    train_dataset=ds,        # dataset 含 prompt, completion, label 三列
    processing_class=tok,
)
trainer.train()
```

源码：[`trl/trainer/kto_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/kto_trainer.py)。

## KTO 与 DPO 的对照实验

KTO 论文报告：在多个 benchmark 上，KTO 略胜 DPO，**尤其在数据 imbalance 严重时**。但差距通常 1-3 个百分点，不是颠覆性。

**真正的优势在数据可获取性**：
- DPO 需要 pair-wise label，每条数据需要标注员对比 2+ 回答
- KTO 单条独立打分，可以直接吃 thumbs up/down 日志

很多团队选 KTO 不是因为更准，而是因为**它能用现有产品数据训**。

## 几个变体

- **BCO**（Binary Classifier Optimization, Jung et al., 2024）：理论框架更清晰的 KTO 变体，与 KTO 几乎等效。TRL 用 `loss_type="bco_pair"`。
- **NCA**（Noise Contrastive Alignment）：另一个单边数据范式。
- **APO**（Anchored Preference Optimization, D'Oosterlinck et al., 2024）：在 DPO/KTO 中显式约束 chosen 不漂移。

这些都在 TRL `DPOTrainer` 的 `loss_type` 选项里支持。

## 超参经验

| 超参 | 典型值 | 备注 |
|---|---|---|
| `beta` | 0.1 | 与 DPO 同范围 |
| `desirable_weight` | 1.0 | imbalance 时调 |
| `undesirable_weight` | 1.0 – 2.0 | rejected 更稀有时调大 |
| `learning_rate` | 5e-7 | 与 DPO 同 |

## 适用场景速查

| 数据形态 | 推荐算法 |
|---|---|
| 成对偏好（人工对比） | DPO |
| 单边 thumbs up/down | KTO |
| 多回答 ranking | DPO（拆对）或 RLHF/PPO |
| 二值正确性（数学/代码） | GRPO + 规则 reward |
| 多维评分（HelpSteer） | RM + PPO/GRPO |
| 偏好对 + 部分单边 | KTO（混训） |

## 延伸阅读

- 论文：Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization*, 2024
- 论文：Jung et al., *Binary Classifier Optimization for Large Language Model Alignment*, 2024
- 代码：[`trl/trainer/kto_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/kto_trainer.py)
- 博客：HuggingFace, *Preference Tuning LLMs with KTO*
