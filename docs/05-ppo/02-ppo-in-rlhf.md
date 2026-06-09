# 5.2 RLHF 中的 PPO：四模型架构与 KL 约束

通用 PPO 上节讲完了。本节专门讲 LLM RLHF 里 PPO 的特殊设计：四模型架构、reward shaping、token-level vs sequence-level。

## 四模型架构

```mermaid
flowchart TB
    D["Prompt 池 D"] -->|sample x| P["Policy π_θ<br/><i>训练中</i>"]
    P -->|generate y| Y["response y"]
    Y --> RM["Reward r_φ<br/><i>冻结</i>"]
    P -->|log π_θ(y_t)| KL[/"KL = log π_θ − log π_ref"/]
    Ref["Reference π_ref<br/><i>冻结，SFT 初始化</i>"] -->|log π_ref(y_t)| KL
    KL -->|per-token KL penalty| Shape["reward shaping"]
    RM -->|scalar r(x,y)| Shape
    V["Value V_ψ<br/><i>训练中</i>"] -->|V(x, y_<t)| GAE
    Shape -->|token-level reward| GAE["GAE → advantage A_t"]
    GAE -->|clip surrogate| Loss["PPO loss"]
    Loss -->|backprop| P
    Loss -->|backprop| V
    classDef m fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    classDef froz fill:#e9e6d9,stroke:#807c70,color:#4d4a44
    class D,P,Y,V,GAE,Shape,Loss,KL m
    class Ref,RM froz
```

四个模型各司其职：

| 模型 | 初始化 | 是否训练 | 作用 |
|---|---|---|---|
| Policy π_θ | SFT model | ✅ | 被优化的对象 |
| Reference π_ref | SFT model | ❌ | KL 锚点 |
| Reward r_φ | RM (第 4 章训出) | ❌ | 给完整 response 打分 |
| Value V_ψ | 通常用 RM 初始化 | ✅ | GAE 的 baseline |

> 工业实践：**Value model 用 RM 初始化** 是个常见做法，因为：
> 1. RM 已经学过把 response 映射到标量
> 2. 共用 backbone 节省一份训练
> 但也有研究表明，让 value 完全独立训反而更稳。这是个仍在争论的实现细节。

## Reward shaping：token-level reward

reward model 给的是 sequence-level scalar，但 PPO 需要 token-level rewards 做 GAE。怎么转？

**标准做法**：

$$
r_t = \begin{cases}
-\beta \cdot \log\dfrac{\pi_\theta(y_t|x, y_{<t})}{\pi_{\text{ref}}(y_t|x, y_{<t})} & t < T \\[2pt]
r_\phi(x, y) - \beta \cdot \log\dfrac{\pi_\theta(y_t|x, y_{<t})}{\pi_{\text{ref}}(y_t|x, y_{<t})} & t = T
\end{cases}
$$

人话：
- 每一步 token 都收到一个小的 **KL penalty**（policy 偏离 reference 越远，惩罚越大）
- 最后一个 token 额外加上 reward model 的分数

这个设计有两个意义：
1. KL 是 dense reward，给 value 一个连续学习信号（否则 GAE 几乎全靠 r_φ 这个稀疏信号）
2. 实现了 RLHF 目标里的 KL 约束项

> 工业实践：β 的取值需要监控 **每条 response 的总 KL**（不是 per-token），常见健康范围 5-30。InstructGPT β=0.02 对应总 KL 在 10 左右；Tülu-3 用 0.05。如果你的 response 长度比 InstructGPT 长得多（如长 CoT），β 要相应调小。

## TRL 的实现（精简）

`trl/trainer/ppo_trainer.py` 中 `_compute_rewards`：

```python
def _compute_rewards(scores, log_probs, ref_log_probs, masks):
    """
    scores:        [B]        reward model 分
    log_probs:     [B, T]     当前 policy 的 log p
    ref_log_probs: [B, T]     reference 的 log p
    masks:         [B, T]     response 部分为 1，prompt 部分为 0
    """
    kl = log_probs - ref_log_probs            # per-token KL
    non_score_reward = -self.kl_coef * kl     # [B, T]
    
    rewards = non_score_reward.clone()
    # 找到每条 response 的最后一个 token，加上 score
    last_idx = masks.sum(dim=1).long() - 1    # [B]
    rewards[torch.arange(B), last_idx] += scores
    
    return rewards, non_score_reward, kl
```

之后送给 GAE 计算 advantage。

## 完整 PPO step（TRL `PPOTrainer.step`）

伪代码版完整流程：

```python
def step(self, prompts):
    # 1. Rollout
    responses, log_probs_old = self.policy.generate(prompts, sample=True, return_log_probs=True)
    
    # 2. 计算 reference log prob
    with torch.no_grad():
        ref_log_probs = self.ref_model(prompts, responses)
    
    # 3. Reward score
    with torch.no_grad():
        scores = self.reward_model(prompts, responses)            # [B]
    
    # 4. Value 估计（当前 policy 看法）
    with torch.no_grad():
        values_old = self.value_model(prompts, responses)         # [B, T]
    
    # 5. Reward shaping → GAE
    rewards, _, kl = self._compute_rewards(scores, log_probs_old, ref_log_probs, masks)
    advantages, returns = self._compute_advantages(rewards, values_old, masks)
    
    # 6. PPO inner-loop
    for epoch in range(self.ppo_epochs):
        for mb in minibatches(...):
            log_probs_new = self.policy(prompts_mb, responses_mb)
            values_new    = self.value_model(prompts_mb, responses_mb)
            
            ratio = (log_probs_new - log_probs_old_mb).exp()
            pg1 = ratio * advantages_mb
            pg2 = torch.clamp(ratio, 1 - eps, 1 + eps) * advantages_mb
            pg_loss = -torch.min(pg1, pg2).mean()
            
            vf_loss = 0.5 * (values_new - returns_mb).pow(2).mean()
            
            loss = pg_loss + self.vf_coef * vf_loss
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
    
    return {"kl": kl.mean(), "reward": scores.mean(), ...}
```

下一节会逐行剖析真实 TRL 源码。

## Value clipping 与 reward whitening

两个工程优化，效果显著：

### Value clipping

类似 policy clip，防止 value 更新太猛：

$$
\mathcal{L}^{\text{VF-clip}} = \max\bigl((V_\psi - R)^2, \;(\mathrm{clip}(V_\psi, V_\text{old} \pm \epsilon_{\text{vf}}) - R)^2\bigr)
$$

TRL 默认开启，`cliprange_value=0.2`。

### Reward whitening

把 reward / advantage 标准化（减均值除标准差），让训练稳定：

```python
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
```

TRL `whiten_rewards=False` 默认关；OpenRLHF 默认 `advantage_normalize=True`。多数实践推荐开。

## KL 系数自适应（Adaptive KL）

InstructGPT 原文用 adaptive KL：监控当前 KL，离目标值（如 6）远了就调整 β。

```python
# 简化版
def update_kl_coef(kl_current, target=6.0, horizon=10000):
    proportional_error = (kl_current - target) / target
    proportional_error = np.clip(proportional_error, -0.2, 0.2)
    multiplier = 1 + proportional_error * (step / horizon)
    self.kl_coef *= multiplier
```

TRL 的 `AdaptiveKLController` 实现了这个；OpenRLHF 通常用固定 β。两种都有人用，固定的更简单，调好之后稳定性可以接受。

## 监控指标完整版

PPO 训练时建议监控的指标列表（不监控的话 debug 是地狱）：

| 指标 | 健康范围 | 异常 |
|---|---|---|
| `kl_mean` (per response) | 5 – 30 | >50：reward hacking 苗头 |
| `reward_mean` | 平稳上升 | 飙后跌：hacking 已发生 |
| `value_loss` | 平稳下降 | 不降：value 学不动 |
| `policy_loss` | 在 0 附近振荡 | 持续负：欠拟合 |
| `clip_frac` | 0.1 – 0.3 | >0.5：LR 太大或 ε 太小 |
| `entropy` | 缓慢下降 | 骤降：策略坍塌 |
| `approx_kl` (per token) | < 0.02 | >0.05：单步走太远 |
| `response_length_mean` | 稳定或可控变化 | 突然暴涨：可能在 hack RM 的 length bias |

> 工业实践：**Response length 暴涨** 是最经典的 reward hacking 信号——RM 偏好长回答，PPO 就训出越来越长的废话。看到 mean_length 翻倍要立刻检查。详见 [10.1 reward hacking](../10-evaluation/01-reward-hacking.md)。

## 显存与算力账本（4 模型 7B）

粗略计算（BF16 训练，A100 80G）：

```
Policy:    7B × 16 bytes = 112 GB    (用 ZeRO-3 + 8 卡 = 14 GB/卡)
Reference: 7B × 2  bytes = 14  GB    (单卡放下，不分布)
Reward:    7B × 2  bytes = 14  GB    (单卡放下)
Value:     7B × 16 bytes = 112 GB    (用 ZeRO-3 + 8 卡 = 14 GB/卡)

Per-card: ~14 (policy) + ~14 (value) + ~14 (ref) + ~14 (reward) = 56 GB 权重相关
+ Activation + KV cache + 缓存的 log_probs/values = 20-30 GB
+ Generation 时的 KV cache (用 vLLM 解决) = 另存
```

8 卡 80G 跑 7B PPO，**没有 vLLM 几乎不可能**——generation 的 KV cache 会把激活区挤爆。

## 延伸阅读

- 论文：Ouyang et al., *Training language models to follow instructions with human feedback*（InstructGPT），2022（PPO + RLHF 的范式定型）
- 论文：Zheng et al., *Secrets of RLHF in Large Language Models Part I: PPO*, 2023（详细工程剖析）
- 代码：`trl/trainer/ppo_trainer.py`（下一节剖析）
- 代码：`openrlhf/trainer/ppo_trainer.py`（5.4 节剖析）
- 博客：[The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
