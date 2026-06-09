# 2.2 强化学习关键概念（够用就行版）

只覆盖看懂后续 PPO / GRPO / DPO 公式与代码所需的最少 RL 概念。修过 RL 课程的读者可直接跳到下一节。

## 把 LLM 看成 RL 智能体

| RL 概念 | LLM 中对应物 |
|---|---|
| 环境（Environment） | 给定 prompt 后逐 token 生成 response 的过程 |
| 状态（State $s_t$） | 当前已生成的 token 序列 $(x, y_{<t})$ |
| 动作（Action $a_t$） | 选下一个 token $y_t \in V$（V 是词表） |
| 策略（Policy $\pi_\theta$） | 语言模型 $\pi_\theta(y_t \mid x, y_{<t})$ |
| 轨迹（Trajectory） | 完整生成 $(x, y_1, y_2, \dots, y_T)$ |
| 奖励（Reward） | Reward Model 在结尾给的标量分 $r_\phi(x, y)$ |
| 折扣（Discount $\gamma$） | RLHF 里通常 $\gamma=1$（episode 短） |

LLM RLHF 是一种 **稀疏 reward、确定性转移、确定结束** 的 MDP——非常容易处理的一类。

## 回报、价值、优势

**回报（Return）** $G_t$：从 $t$ 起到终止的累计 reward。RLHF 里 reward 只在最后一步出现，所以 $G_t = r_T$（如果忽略 KL 中间项）。

**状态价值（Value）** $V^\pi(s)$：从状态 $s$ 出发，按策略 $\pi$ 走能拿到的期望回报。

$$
V^\pi(s_t) = \mathbb{E}_{a_t, s_{t+1}, \dots \sim \pi} \bigl[ G_t \mid s_t \bigr]
$$

**动作价值（Q-value）** $Q^\pi(s,a)$：在 $s$ 选 $a$，之后按 $\pi$ 走的期望回报。

**优势（Advantage）** $A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$：在 $s$ 选 $a$ 比"按平均策略"好多少。

> 直觉：advantage 是 policy gradient 的核心。我们想把概率从"差于平均"的 action 挪到"好于平均"的 action。

## Policy Gradient 定理

REINFORCE 形式：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \biggl[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot \hat A_t \biggr]
$$

直觉：对每个 (s, a) 对，把它的 log-probability 朝着 advantage 的方向推一点。advantage 是正，增加这个动作的概率；是负，减少。

**这是后面所有 RLHF 算法（除了 DPO 系列）的根**。请反复理解上面这个式子。

## GAE：怎么估计 advantage

实际中 $\hat A_t$ 不会用真实 return（方差太大），而用 **Generalized Advantage Estimation**。

```
δ_t   = r_t + γ·V(s_{t+1}) - V(s_t)         # 单步 TD 残差
A_GAE = Σ_{l=0}^{T-t} (γλ)^l · δ_{t+l}      # 截断的指数加权
```

- $\lambda=0$：高 bias，低 variance（纯 TD）
- $\lambda=1$：低 bias，高 variance（Monte Carlo）
- RLHF 中常用 $\lambda \in [0.95, 1.0]$，$\gamma \in [0.99, 1.0]$

**对应代码（TRL）**：`trl/trainer/ppo_trainer.py` 中的 `_compute_advantages`：

```python
# 简化版
lastgaelam = 0
for t in reversed(range(gen_len)):
    nextvalue = values[:, t+1] if t < gen_len-1 else 0
    delta = rewards[:, t] + gamma * nextvalue - values[:, t]
    lastgaelam = delta + gamma * lam * lastgaelam
    advantages[:, t] = lastgaelam
returns = advantages + values
```

这段代码在第 5 章会反复出现。

### GAE 数值例子（自己用纸算一遍）

假设一个 LLM rollout 长度 5、reward 只在最后一步出现：

| t | reward $r_t$ | value $V(s_t)$ |
|---|---|---|
| 1 | 0   | 0.5 |
| 2 | 0   | 0.6 |
| 3 | 0   | 0.7 |
| 4 | 0   | 0.8 |
| 5 | +1  | 0.9 |
| end | —   | 0.0 |

取 $\gamma=1, \lambda=0.95$，从后往前算：

```
δ_5 = 1 + 1·0    - 0.9 = +0.10    A_5 = 0.10
δ_4 = 0 + 1·0.9  - 0.8 = +0.10    A_4 = 0.10 + 0.95·0.10 = 0.195
δ_3 = 0 + 1·0.8  - 0.7 = +0.10    A_3 = 0.10 + 0.95·0.195 ≈ 0.285
δ_2 = 0 + 1·0.7  - 0.6 = +0.10    A_2 ≈ 0.10 + 0.95·0.285 ≈ 0.371
δ_1 = 0 + 1·0.6  - 0.5 = +0.10    A_1 ≈ 0.10 + 0.95·0.371 ≈ 0.452
```

直观：value 估计在每步都"低于"真实未来回报 0.1，所以每步 advantage 都为正；越靠前的 step 累积越多，advantage 越大。policy gradient 会按这个 advantage 加大对应 action 的概率。

如果把表里的 $r_5$ 改成 $-1$，重新算一遍：每步 $\delta$ 都变成负，advantage 也都负——policy gradient 会减小这些 action 的概率。**这就是 RLHF 把"差 response"概率压下去的全部数学。**

## PPO 的核心思想（细节留到 5.1）

PPO 在 policy gradient 上加了 **重要性比率截断（clipped surrogate）**：

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t \Bigl[\min\bigl( \rho_t(\theta) \hat A_t,\; \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon) \hat A_t \bigr)\Bigr]
$$

其中 $\rho_t(\theta) = \pi_\theta(a_t|s_t) / \pi_{\theta_\text{old}}(a_t|s_t)$。

**直觉**：防止策略一步走太远。如果新策略给某个 action 的概率已经比旧策略大很多（$\rho_t > 1+\epsilon$）且 advantage 是正的，就不再继续加大——避免训练不稳定。

## KL 散度：RLHF 的安全带

RLHF 必须加一个 KL 约束，否则 policy 会**过拟合 reward model**，输出胡言乱语但骗到高 reward（reward hacking）。

KL 约束有两种实现方式：

### 方式 A：放进 reward（per-token KL penalty）

$$
\tilde r_t = r_t - \beta \log \frac{\pi_\theta(a_t|s_t)}{\pi_{\text{ref}}(a_t|s_t)}
$$

每个 token 都收到一点惩罚。这是 InstructGPT / TRL PPO 的标准做法。

### 方式 B：放进 loss（KL regularization）

$$
\mathcal{L} = \mathcal{L}^{\text{CLIP}} + \beta \cdot \mathrm{KL}(\pi_\theta \,\|\, \pi_\text{ref})
$$

GRPO 用这种方式。两种数学上等价，工程实现略有不同。

### KL 估计的三种公式

KL 本身没法精确算（需要遍历所有 token），实际用蒙特卡洛估计。常见三种：

```
k1 = log(π_θ/π_ref)                                            # 无偏，方差大
k2 = 0.5 * (log(π_θ/π_ref))^2                                  # 有偏，方差小
k3 = (π_ref/π_θ) - 1 - log(π_ref/π_θ)                          # 无偏，方差最小，>=0
```

OpenRLHF 默认用 k3：`openrlhf/models/utils.py` 中的 `compute_approx_kl`。这是 John Schulman 在博客中推荐的形式。

```python
# OpenRLHF: openrlhf/models/utils.py:approx_kl
def compute_approx_kl(log_probs, log_probs_ref, action_mask=None):
    log_ratio = log_probs - log_probs_ref
    log_ratio = -log_ratio  # 实际算的是 ref - policy
    log_ratio_exp = log_ratio.exp()
    approx_kl = log_ratio_exp - 1 - log_ratio   # k3
    if action_mask is not None:
        approx_kl = approx_kl * action_mask
    return approx_kl
```

> 工业实践：β 是 RLHF 最重要的超参，没有之一。
> - β 太小：reward hacking，模型胡言乱语；
> - β 太大：模型完全不动，等于没训。
> InstructGPT 用 0.02；TRL 默认 0.1；OpenRLHF 默认 0.01；DeepSeek 在 GRPO 里直接用 0.04 或 0.001。
> 一定要监控训练中 KL 的实际值，不要只看 β。

## On-policy vs Off-policy

- **On-policy**：训练数据必须由当前 policy（或非常接近的版本）采样。PPO 是近似 on-policy（用 importance sampling 允许少量过期）。
- **Off-policy**：可以用任意历史数据训练。DPO 是完全 off-policy 的（数据是固定偏好对）。

| 算法 | 类型 | 含义 |
|---|---|---|
| PPO | Near on-policy | 每个 epoch 必须重新 rollout，bottleneck 在 generation |
| GRPO | Near on-policy | 同上 |
| DPO | Off-policy | 直接用静态偏好数据，无需 rollout |
| Online DPO / Iterative DPO | Mixed | 周期性重新采样，介于两者之间 |

这是 PPO 慢、DPO 快的根本原因——前者每 step 都要烧 GPU 做 inference。

## 一段总结性的伪代码（PPO RLHF）

把上面所有概念串起来。这就是第 5 章要展开的全部内容：

```
init: π_θ ← SFT;  π_ref ← SFT (frozen);  V_ψ ← RM init;  r_φ ← RM (frozen)

for iteration in 1..N:
    # 1) Rollout: 用当前 policy 在 prompt 池上采样
    prompts = sample(D_prompt, batch_size)
    responses = π_θ.generate(prompts)              # ← 这一步最慢
    log_probs_old = π_θ(responses | prompts).detach()
    log_probs_ref = π_ref(responses | prompts)
    values = V_ψ(prompts, responses)

    # 2) Score: reward model 给完整 response 打分
    scores = r_φ(prompts, responses)               # token-level: 只在 EOS 给

    # 3) Reward shaping: 加 KL 惩罚
    kl = log_probs_old - log_probs_ref
    rewards = -β * kl                              # 每步都有
    rewards[:, -1] += scores                       # 末尾加 RM 分

    # 4) Advantage: GAE
    A, R = gae(rewards, values)

    # 5) PPO inner-loop: 多个 epoch 在同一份数据上更新
    for _ in range(ppo_epochs):
        log_probs_new = π_θ(responses | prompts)
        ratio = exp(log_probs_new - log_probs_old)
        loss_pg = -min(ratio*A, clip(ratio,1±ε)*A).mean()
        loss_vf = ((V_ψ(...) - R)**2).mean()
        loss = loss_pg + c_vf * loss_vf
        loss.backward(); optimizer.step()
```

这段是第 5 章 PPO 全部内容的浓缩骨架。

## 延伸阅读

- 论文：Schulman et al., *Proximal Policy Optimization Algorithms*, 2017
- 论文：Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2016
- 博客：Schulman, *Approximating KL Divergence*, http://joschu.net/blog/kl-approx.html
- 课程：UC Berkeley CS285 (Sergey Levine) — Lectures 5–7 cover PG / Actor-Critic / PPO
- 代码：`openrlhf/models/utils.py`（KL 估计）, `trl/trainer/ppo_trainer.py`（GAE 与 PPO loss）
