# 5.1 从 Policy Gradient 到 PPO

PPO（Proximal Policy Optimization）是 RLHF 至今最重要的算法之一。理解它就理解了 90% 的 RL 部分。本节从 Vanilla Policy Gradient 一路推到 PPO。

## 起点：Policy Gradient 定理

我们想最大化期望回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]
$$

其中 $\tau = (s_0, a_0, s_1, a_1, \dots)$ 是轨迹，$R(\tau) = \sum_t \gamma^t r_t$。

直接梯度：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\Bigl[\sum_t \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot R(\tau)\Bigr]
$$

这就是 **REINFORCE**。问题：方差极大，因为 $R(\tau)$ 是整个轨迹的回报，单步动作的梯度被无关步骤的随机性淹没。

## 改进 1：用 advantage 替代 return

每一步动作只对**未来**的 reward 负责。用 $A^\pi(s_t, a_t) = Q^\pi - V^\pi$ 替代 $R(\tau)$，方差大幅下降：

$$
\nabla_\theta J(\theta) = \mathbb{E}_\tau\Bigl[\sum_t \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot A^\pi(s_t, a_t)\Bigr]
$$

$V^\pi$ 是 **baseline**，减去它不改变梯度的期望（因为 $\mathbb{E}_{a_t}[\nabla \log \pi \cdot V(s_t)] = 0$），但显著降方差。

## 改进 2：用 GAE 估计 advantage

$A^\pi$ 我们不知道，得估计。第 2.2 节讲了 GAE：

$$
\hat A_t^{\text{GAE}(\lambda)} = \sum_{l=0}^{T-t} (\gamma\lambda)^l \delta_{t+l}, \quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

这就需要训练一个 **value network** $V_\psi$ —— 这是 PPO 比 REINFORCE 多出来的"critic"。

## 改进 3：从 on-policy 到 importance sampling

Vanilla PG 每次梯度更新后必须重新采样（on-policy），样本利用率极低。引入 importance ratio：

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}
$$

把原期望改写为：

$$
J(\theta) = \mathbb{E}_{a_t \sim \pi_{\theta_{\text{old}}}}\bigl[\rho_t(\theta) \cdot A_t\bigr]
$$

现在可以用 $\pi_{\theta_{\text{old}}}$ 收集的数据训多个 epoch。但 $\rho$ 偏离 1 太远时，importance sampling 方差爆炸。

## 改进 4：clip surrogate（PPO 的核心创新）

PPO 不让 ratio 跑太远，**简单粗暴地 clip 掉超出范围的更新**：

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\bigl[\min(\rho_t A_t, \; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t)\bigr]
$$

直观分析（设 $\epsilon = 0.2$）：

| $A_t$ 符号 | $\rho_t$ 状态 | 结果 |
|---|---|---|
| $A_t > 0$（好动作） | $\rho_t < 1+\epsilon$ | 正常梯度，增加概率 |
| $A_t > 0$ | $\rho_t \geq 1+\epsilon$ | clip 截断，**不再增加** |
| $A_t < 0$（坏动作） | $\rho_t > 1-\epsilon$ | 正常梯度，减少概率 |
| $A_t < 0$ | $\rho_t \leq 1-\epsilon$ | clip 截断，**不再减少** |

`min` 操作保证我们只取「更保守的那个」——既限制乐观更新，也限制悲观更新。

## 完整 PPO 目标

$$
\mathcal{L}^{\text{PPO}}(\theta, \psi) = \mathcal{L}^{\text{CLIP}}(\theta) - c_1 \mathcal{L}^{\text{VF}}(\psi) + c_2 H[\pi_\theta]
$$

- $\mathcal{L}^{\text{VF}}(\psi) = (V_\psi(s_t) - R_t)^2$：value loss，回归 GAE 计算的 return
- $H[\pi_\theta]$：熵正则，防止策略过早确定
- $c_1 \approx 0.5$, $c_2 \approx 0.01$

这是原始 PPO 论文的形式。在 LLM RLHF 中：
- $c_2$ 通常设 0（不需要熵正则，LLM 词表巨大本身就提供 entropy）
- $\gamma$ 通常设 1（episode 短）
- $\lambda$ 通常 0.95 或 1
- $\epsilon$ 通常 0.2（与原文一致）

## PPO 的训练循环

```
for iteration:
    # 1. Collect: 用 π_θ_old 采样 N 条轨迹
    trajectories = rollout(π_θ_old)
    
    # 2. Compute advantages: GAE
    A_t, R_t = gae(rewards, V_ψ(states))
    
    # 3. Optimize: K 个 epoch 在同批数据上
    for epoch in 1..K:
        for minibatch:
            ρ = π_θ(a|s) / π_θ_old(a|s)
            L_clip = -min(ρ*A, clip(ρ,1±ε)*A)
            L_vf = (V_ψ(s) - R)^2
            loss = L_clip + c1 * L_vf
            backward(), optimizer.step()
    
    # 4. Sync: π_θ_old ← π_θ
```

**关键参数**：
- `N`（rollout size）：每次采多少。LLM RLHF 常 128-2048 prompts
- `K`（PPO epochs）：在同批数据上更新几次。通常 1-4，越大越 off-policy
- `minibatch_size`：每次梯度的 batch 大小

## PPO vs TRPO

PPO 是 TRPO（Trust Region Policy Optimization, 2015）的简化版。TRPO 用二阶方法约束 KL，PPO 用一阶 + clip 近似 trust region。在 LLM 上 PPO 完胜 TRPO，因为：
- 二阶方法在十亿参数模型上极其昂贵
- clip 形式直接、不需要 backtracking line search

## PPO 在 LLM 上的特殊性

经典 PPO 设计来跑 Atari / MuJoCo（每个 episode 几百步），LLM 不一样：

| 维度 | 经典 PPO | LLM PPO |
|---|---|---|
| Episode 长度 | 几百到几千 | 几十到几千 token |
| Reward 形态 | 每步 reward | 只在 EOS 给 reward |
| 状态空间 | 连续 / 像素 | token 序列 |
| 动作空间 | 几个离散动作 | 数万词表 |
| 采样速度 | 极快（CPU） | 慢（要 GPU forward） |

**结论**：LLM PPO 的瓶颈是 generation 速度，不是梯度计算。这是为什么 vLLM 集成、rollout 异步化是工业 PPO 的关键工程方向。

## 一段最小的 PPO loss 实现

```python
import torch, torch.nn.functional as F

def ppo_loss(log_probs, log_probs_old, advantages, returns, values, eps=0.2, c_vf=0.5):
    """
    log_probs:     [B, T]  新 policy 的 log p
    log_probs_old: [B, T]  采样时 policy 的 log p
    advantages:    [B, T]  GAE
    returns:       [B, T]  GAE + values
    values:        [B, T]  当前 value 估计
    """
    ratio = (log_probs - log_probs_old).exp()
    pg1 = ratio * advantages
    pg2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * advantages
    pg_loss = -torch.min(pg1, pg2).mean()

    vf_loss = 0.5 * (values - returns).pow(2).mean()

    return pg_loss + c_vf * vf_loss
```

这就是 PPO 的全部公式部分。下一节讲它怎么塞进 RLHF 的四模型架构。

## 一个常被问的问题：为什么是 clip 而不是 KL 项

PPO 论文实际比较了三种约束：
1. **Adaptive KL penalty**：动态调 β 系数
2. **Fixed KL penalty**
3. **Clip surrogate**

实验里 clip 最好——简单、不需要调 β、对超参不敏感。

但**在 RLHF 中**，clip 与 KL penalty **同时使用**：
- clip 控制 actor 的单步更新幅度
- KL penalty 控制整个 policy 不偏离 SFT reference 太远

这是两个不同层面的约束。下一节会详细展开。

## 延伸阅读

- 论文：Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017
- 论文：Schulman et al., *Trust Region Policy Optimization*, ICML 2015
- 课程：UC Berkeley CS285 Lecture 9 (Schulman 客座)
- 博客：[37 implementation details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- 代码：`trl/trainer/ppo_trainer.py` 中的 `_compute_advantages` 与 `_compute_loss`
