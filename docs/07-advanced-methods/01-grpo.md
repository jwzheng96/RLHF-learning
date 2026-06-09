# 7.1 GRPO（DeepSeek 系列在用）

**GRPO（Group Relative Policy Optimization）** 由 DeepSeek 在 *DeepSeekMath* 论文（2024.02）提出，后被 DeepSeek-V3 / R1 大规模应用，是 2024-2025 年最重要的 RLHF 算法之一。

它的核心创新一句话：**用「同 prompt 多 sample 的相对得分」做 advantage，去掉 critic**。

## 动机：PPO 的 critic 是个累赘

PPO 四模型架构里，critic（value model）有几个痛点：
1. **占额外训练显存**（4 模型变 3 模型省 25%）
2. **难训练**：value 学的是 expected return，监督信号稀疏
3. **bias-variance tradeoff 难调**：GAE 的 λ 是个不直观的超参

GRPO 的想法：既然只有最后一个 token 有 reward（response-level），不如对**同一个 prompt 采 G 个 response**，用它们的 reward 均值作为 baseline。

## GRPO 的核心机制

对每个 prompt $x$，**采 G 个 response** $y_1, \dots, y_G$（用当前 policy），得到对应 reward $r_1, \dots, r_G$。

**Group-relative advantage**：

$$
A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}
$$

直觉：在一组同 prompt 的 response 里，比平均好的标 +，比平均差的标 -。**这是天然的 baseline**，不需要 value model。

把这个 advantage 应用到 response 里 **所有 token**（不是 token-level GAE），然后跑 PPO-style clip：

$$
\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G} \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\bigl(\rho_{i,t} A_i, \; \mathrm{clip}(\rho_{i,t}, 1\pm\epsilon) A_i\bigr) + \beta \cdot \mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})
$$

其中：
- $\rho_{i,t} = \pi_\theta(y_{i,t}|x, y_{i,<t}) / \pi_{\theta_{\text{old}}}(y_{i,t}|x, y_{i,<t})$
- KL 直接放进 loss（不是 reward shaping）
- KL 用 k3 估计（详见 2.2 节）

## GRPO 数据流（一个 step）

```mermaid
flowchart LR
    X["prompt x"] -->|sample G 次| G["G 个 response<br/>y_1, y_2, ..., y_G"]
    G -->|reward fn / RM| R["r_1, ..., r_G"]
    R -->|减均值除标准差| A["group advantage A_i"]
    G --> Pi["π_θ log-prob"]
    G --> PiRef["π_ref log-prob (k3)"]
    Pi --> Clip["PPO clip surrogate"]
    A --> Clip
    PiRef --> KL["KL penalty"]
    Pi --> KL
    Clip --> Loss["GRPO loss"]
    KL --> Loss
    Loss -->|backprop| Pi
    classDef m fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    class X,G,R,A,Pi,PiRef,Clip,KL,Loss m
```

## 与 PPO 的对照表

| 维度 | PPO | GRPO |
|---|---|---|
| 模型数 | 4（actor + ref + reward + critic） | 3（actor + ref + reward） |
| advantage 来源 | GAE，需 value | group baseline，无需 value |
| KL 位置 | reward shaping 里 | loss 里 |
| KL 估计 | k1 (TRL) | k3 |
| Rollout 每 prompt 多少 response | 1 | G（典型 8-64） |
| Per-token reward | KL penalty + final score | KL 在 loss 里，advantage 是 sequence-level 复制到 token |

## 为什么对 reasoning 任务特别有效

GRPO 在 DeepSeek-Math 和 DeepSeek-R1 上证明对数学/代码这类**reward 二值化（对/错）**的任务尤其有效。原因：

1. **二值 reward 没法学 value**：value 模型对 0/1 reward 的回归极不稳定（数据分布过于 bimodal）；group baseline 完全绕开。
2. **同 prompt 的 G 个 response 形成天然对比**：如果 5 个对、3 个错，policy 自然朝"对"的样本走。
3. **省的算力可以加 G**：critic 省下的显存让 G 从 1 涨到 16-64，**探索效率大幅提升**。

## 一段最小 GRPO loss

```python
import torch, torch.nn.functional as F

def grpo_loss(
    logp_new,      # [B, G, T]  当前 policy log_p
    logp_old,      # [B, G, T]  采样时 policy log_p
    logp_ref,      # [B, G, T]  reference log_p
    rewards,       # [B, G]     每个 response 的 reward
    mask,          # [B, G, T]  response 部分为 1
    beta=0.04, eps=0.2,
):
    # group-relative advantage
    adv = (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, keepdim=True) + 1e-8)
    # broadcast 到 token-level
    adv = adv.unsqueeze(-1).expand_as(logp_new)
    
    # PPO clip
    ratio = (logp_new - logp_old).exp()
    pg1 = ratio * adv
    pg2 = ratio.clamp(1 - eps, 1 + eps) * adv
    pg_loss = -torch.min(pg1, pg2)
    
    # KL k3
    log_ratio = logp_ref - logp_new
    kl = log_ratio.exp() - 1 - log_ratio                # k3
    
    loss = (pg_loss + beta * kl) * mask
    return loss.sum() / mask.sum()
```

形式上比 PPO 短 30%——没有 value forward、没有 GAE 反向递推。

## TRL 的 GRPOTrainer

TRL 0.12+ 引入 `GRPOTrainer`：

```python
from trl import GRPOTrainer, GRPOConfig

config = GRPOConfig(
    output_dir="./grpo-qwen-1.5b",
    learning_rate=5e-7,
    num_generations=8,                  # G
    max_prompt_length=512,
    max_completion_length=1024,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    beta=0.04,
    use_vllm=True,
    vllm_gpu_memory_utilization=0.4,
)

def reward_fn(prompts, completions, **kwargs):
    # 自定义 reward —— 可以是 RM 打分、可以是规则、可以是代码运行
    return [score(p, c) for p, c in zip(prompts, completions)]

trainer = GRPOTrainer(
    model="./sft-qwen-1.5b",
    args=config,
    reward_funcs=[reward_fn],          # 可以传多个 reward function
    train_dataset=ds,
)
trainer.train()
```

关键点：
- `reward_funcs` 是**函数列表**，最终 reward 是各函数 sum/avg。可以一个是 RM，一个是规则。
- `num_generations` 即 G，常用 8-16。
- `use_vllm=True` 几乎必开（G 倍 generation 量大，不用 vLLM 不可承受）。

## OpenRLHF 的 GRPO

OpenRLHF 在 `openrlhf/cli/train_grpo_ray.py` 提供命令行入口。与 PPO 共享 90% 代码，主要差异在 `_compute_advantages`：

```python
# openrlhf/trainer/ppo_utils/experience_maker.py 中 if self.advantage_estimator == "group_norm":
if self.advantage_estimator == "group_norm":
    # rewards: [B*G]
    rewards = rewards.view(B, G)
    mean = rewards.mean(dim=1, keepdim=True)
    std  = rewards.std(dim=1, keepdim=True) + 1e-8
    advantages = (rewards - mean) / std                # [B, G]
    advantages = advantages.view(-1).unsqueeze(-1)     # 复制到 token-level
```

## Process Reward + GRPO：未来的方向

DeepSeek-R1 论文进一步引入 **process reward model（PRM）**——不只给最终答案打分，给中间步骤打分。GRPO 在此场景：

- 每个 step 是一个 sub-trajectory
- PRM 给每个 step 打分
- GRPO 在 step-level 而非 sequence-level 算 advantage

代码层面 PRM + GRPO 还在快速演进，2025 年主流框架（OpenRLHF, veRL, TRL）都在加。

## 超参经验值

| 超参 | 典型值 | 备注 |
|---|---|---|
| `num_generations` G | 8 – 64 | G 越大 baseline 越准；显存/吞吐受限 |
| `beta` (KL) | 0.001 – 0.05 | DeepSeek 用 0.001-0.04 |
| `learning_rate` | 1e-6 – 5e-7 | 比 PPO 略大可以 |
| `clip_eps` | 0.2 | 与 PPO 同 |
| `temperature` (rollout) | 1.0 | 需要多样性 |
| `top_p` (rollout) | 0.9 – 1.0 | 别太严格 |

## 失败模式

1. **G 太小**：G=4 时 baseline 方差大，advantage 噪声大。**至少 G=8**。
2. **Reward 全部相同**：std 接近 0，advantage 是 NaN。处理：把那组 prompt 丢掉，或加 std epsilon。
3. **Length hacking**：reward 长度归一化 wrong 时，模型会输出超长。监控 length / reward 关系。
4. **KL 飙升**：β 太小 → policy 漂走 → reward hacking。监控 KL，必要时调大 β。

## 一个常被问的问题：GRPO vs RLOO

**RLOO**（REINFORCE Leave-One-Out, Ahmadian et al., 2024）思想几乎一样——同 prompt 多 sample 做 baseline。差异：

| 维度 | GRPO | RLOO |
|---|---|---|
| Advantage | mean & std normalize | leave-one-out mean |
| Importance ratio | PPO clip | REINFORCE |
| KL | k3，loss 里 | 通常 reward shaping |

实际效果两者非常接近，GRPO 因为 DeepSeek 用得多而知名。TRL 同时支持 `GRPOTrainer` 和 `RLOOTrainer`。

## 从 0 到 1 跑通 GRPO（数学题）

GRPO 的杀手锏在数学/代码这类**可验证 reward** 任务。下面以 GSM8K 为例：

**Step 1 · 准备 prompt 与规则 reward**

```python
import re
def extract_answer(text):
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
    return m.group(1) if m else None

def math_reward(prompts, completions, answer, **kw):
    """answer 是数据集里的 ground truth 字段。"""
    rewards = []
    for c, gt in zip(completions, answer):
        pred = extract_answer(c)
        rewards.append(1.0 if pred is not None and pred == gt else 0.0)
    return rewards
```

**Step 2 · 配置与启动**

```python
from trl import GRPOTrainer, GRPOConfig
from datasets import load_dataset

ds = load_dataset("openai/gsm8k", "main", split="train")
ds = ds.map(lambda x: {"prompt": x["question"], "answer": extract_answer(x["answer"])})

config = GRPOConfig(
    output_dir="./grpo-gsm8k",
    learning_rate=5e-7,
    num_generations=8,                  # G
    max_prompt_length=512,
    max_completion_length=1024,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    beta=0.04,
    use_vllm=True,
    vllm_gpu_memory_utilization=0.4,
    logging_steps=10,
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    args=config,
    reward_funcs=[math_reward],
    train_dataset=ds,
)
trainer.train()
```

**Step 3 · 训练日志解读**

```
[step  20] reward mean 0.18  std 0.39  pass_rate 18%
[step 100] reward mean 0.31  std 0.46  pass_rate 31%
[step 300] reward mean 0.52  std 0.50  pass_rate 52%
[step 600] reward mean 0.71  std 0.45  pass_rate 71%
```

GRPO 的核心信号是 **pass_rate (= reward mean for binary task)**。GSM8K 上从 ~15% 涨到 ~70% 通常需要 500-1000 step。

**Step 4 · 检验 reasoning 长度变化**

```python
# 训练前
"用乘法分配律解：(5+3)×7 = ?"
# → "结果是 56。"

# 训练后（同一 prompt）
"用乘法分配律解：(5+3)×7 = ?"
# → "我可以按以下步骤计算：
#    1. 应用分配律：(5+3)×7 = 5×7 + 3×7
#    2. 计算两部分：5×7=35, 3×7=21
#    3. 求和：35 + 21 = 56
#    #### 56"
```

这就是 GRPO 让模型涌现 chain-of-thought 的典型表现——同一道题，response 长度从 10 token 涨到 80+ token，且推理结构化。

## GRPO 问题速查

| 症状 | 可能根因 | 处置 |
|---|---|---|
| advantage 全是 NaN | 同组内 reward 全相同 → std=0 | std + 1e-8；丢掉该组样本 |
| pass_rate 卡在初始值 | G 太小（baseline 噪声大） | G 从 4 → 8 → 16 |
| KL 暴涨 | β 过小，policy 漂走 | β 从 0.001 提到 0.04 |
| response 长度爆炸 | 没截断 + reward 偏好长 | 加 `max_completion_length` + EOS 奖励 |
| vLLM rollout OOM | n=G 时 KV cache 占满 | 降 `gpu_memory_utilization`；split prompt 池 |
| 训练 reward 高但 holdout 差 | 过拟合规则；reward 设计漏掉 partial credit | 用 process RM 替代或混合规则 |

## 延伸阅读

- 论文：Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024（GRPO 原文）
- 论文：DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, 2025
- 论文：Ahmadian et al., *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (RLOO), 2024
- 代码：[`trl/trainer/grpo_trainer.py`](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py)
- 代码：`openrlhf/cli/train_grpo_ray.py`
