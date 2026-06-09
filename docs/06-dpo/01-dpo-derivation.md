# 6.1 DPO 推导：从 RLHF 目标到分类损失

DPO（Direct Preference Optimization, Rafailov et al., 2023）是 RLHF 范式的一次革命——它**证明了无需训练 reward model 与跑 RL 即可解出与 PPO 同样的最优 policy**。代码量减少 5x，显存占用减半，调参难度大幅下降。下面给出完整推导。

## DPO 与 PPO 的对比一图

```mermaid
flowchart LR
    subgraph PPO["PPO (4 模型)"]
        Pp["Policy π_θ"]
        Pr["Reference π_ref"]
        Rm["Reward r_φ"]
        Vv["Value V_ψ"]
        Pp -.KL.-> Pr
        Pp -->|rollout| Rm
        Vv -->|GAE baseline| Pp
        Rm -->|reward| Pp
    end
    subgraph DPOg["DPO (2 模型)"]
        Pd["Policy π_θ"]
        Pdr["Reference π_ref"]
        Data["静态偏好对<br/>(x, y_w, y_l)"]
        Data --> Pd
        Pd -.log-ratio.-> Pdr
    end
    classDef m fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    class Pp,Pr,Rm,Vv,Pd,Pdr,Data m
```

## RLHF 的目标函数（回顾）

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim D,\; y \sim \pi_\theta(\cdot|x)} \bigl[r(x, y)\bigr] - \beta \cdot \mathbb{E}_x \mathrm{KL}[\pi_\theta(\cdot|x) \,\|\, \pi_{\text{ref}}(\cdot|x)]
$$

这是 PPO 优化的目标，也是 DPO 优化的目标。

## 第一步：求闭式最优 policy

对**任意给定** $r$，上面这个 KL-regularized 期望优化问题有解析解：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\bigl(\tfrac{1}{\beta} r(x, y)\bigr)
$$

其中 $Z(x) = \sum_y \pi_{\text{ref}}(y|x) \exp(r(x,y)/\beta)$ 是归一化常数。

**推导**：构造拉格朗日，对 $\pi$ 求变分，令梯度为零。这是统计物理 Boltzmann 分布 + KL 的经典结果。

> 这里的关键 insight：**给定 r，最优 π 是 reference 乘以 r 的指数权重**。policy 与 r 一一对应。

## 第二步：用 π* 反解 r

把上式反过来求 r：

$$
r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)
$$

注意 $\log Z(x)$ 只依赖 x、不依赖 y。

## 第三步：代入 Bradley-Terry

BT 偏好概率：

$$
P(y_w \succ y_l \mid x) = \sigma\bigl(r(x, y_w) - r(x, y_l)\bigr)
$$

把上面 $r$ 的表达式代入。由于 $\log Z(x)$ 在 $y_w$ 与 $y_l$ 上**相同**，**相减抵消**：

$$
P(y_w \succ y_l \mid x) = \sigma\!\left(\beta \log \frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)
$$

**关键**：偏好概率只依赖于 $\pi^* / \pi_{\text{ref}}$ 的比值——不需要显式 reward！

## 第四步：DPO loss

把 $\pi^*$ 换成可参数化的 $\pi_\theta$，最大化偏好对数据集似然：

$$
\boxed{\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim D} \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)}
$$

这就是 DPO loss。漂亮、简单、自洽。

## 物理直观

记 **隐式 reward**：

$$
\hat r_\theta(x, y) := \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}
$$

DPO loss 就是「用 $\hat r_\theta$ 替换显式 RM 的 BT loss」：

$$
\mathcal{L}_{\text{DPO}} = -\mathbb{E}\bigl[\log \sigma(\hat r_\theta(y_w) - \hat r_\theta(y_l))\bigr]
$$

形式上与 Reward Model 训练（第 4.1 节）一模一样——但 reward 不再是显式网络，而是 policy 对 reference 的 log ratio。

## 梯度有什么形态

把 $\sigma$ 展开求梯度（论文公式 7）：

$$
\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \cdot \mathbb{E}\!\left[\underbrace{\sigma(\hat r_\theta(y_l) - \hat r_\theta(y_w))}_{\text{被错误偏好的程度}} \cdot \bigl(\nabla_\theta \log \pi_\theta(y_w|x) - \nabla_\theta \log \pi_\theta(y_l|x)\bigr)\right]
$$

直观：
- 当模型把 $y_w$ 评得已经远高于 $y_l$，$\sigma(\cdot)$ 趋近 0，**自动减小该样本的梯度权重**
- 这就是 DPO 自动 "重要性 reweighting"，无需 importance sampling

## DPO 的两个看似简单实则深刻的优势

### 1. 没有显式 reward model = 没有 reward hacking

PPO 的本质风险：policy 在 RM 上过拟合（reward hacking）。DPO 直接用 ground truth 偏好对训 policy，**根本没有 reward 这个代理目标可以被 hack**。

### 2. 离线、稳定、超参少

- **离线**：偏好数据 = 训练数据。无需 rollout，无需 critic。
- **稳定**：分类 loss + SGD，与 SFT 几乎一样的训练动力学。
- **超参**：只有一个 β（RLHF 的所有 β + ε + γ + λ + ppo_epochs 全消失）。

## β 的物理含义

$$
\pi_\theta(y|x) \propto \pi_{\text{ref}}(y|x) \exp\!\bigl(\tfrac{1}{\beta} r(x,y)\bigr)
$$

- β → 0：完全跟随 reward，忽略 reference（强对齐）
- β → ∞：完全跟随 reference，忽略 reward（不动）

实际取值：β ∈ [0.01, 0.5]。
- DPO 论文用 0.1
- 多数后续工作用 0.05-0.1
- Tülu-3 用 5（数据集分数尺度大时）

> 工业实践：β 是 DPO 唯一关键超参。**经验调法**：
> - 训完看 chosen/rejected 的 log_prob 差异（implicit reward margin）；
> - margin 太小（< 0.5）→ β 调大；
> - margin 太大且模型语言能力下降 → β 调小或加 SFT 正则。

## 失败模式 1：likelihood displacement

DPO 论文未充分讨论的现象：训练后 **chosen response 的 log prob 也下降**（只是比 rejected 下降慢）。原因是 DPO 优化的是「差」，不约束绝对值。

观察：W&B 里 `logps/chosen` 持续下降不是 bug，而是 DPO 的固有特性。**只要 `logps/chosen - logps/rejected` 是正且上升**，训练是健康的。

### 缓解方法

后续论文（IPO, ORPO, Anchored DPO）通过加锚项缓解。**最常见的补丁**：在 DPO loss 上加 SFT loss：

$$
\mathcal{L} = \mathcal{L}_{\text{DPO}} + \alpha \cdot \mathcal{L}_{\text{SFT}}(y_w)
$$

即「**DPO + 一项 chosen 的 cross-entropy**」。TRL `DPOTrainer` 通过 `rpo_alpha` 参数支持，OpenRLHF 在 `dpo_trainer` 里默认开启 0.1 系数。

## 失败模式 2：reference 太弱

DPO 的隐式 reward 是 $\log \pi_\theta / \pi_{\text{ref}}$。如果 reference 是个 base model（没 SFT），它对任何 token 都给低分，导致 ratio 不稳定。

**结论**：DPO 的 reference 必须用 SFT 模型，**不能** 跳过 SFT 直接做 DPO。

## 失败模式 3：偏好数据风格 ≠ SFT 风格

如果你的偏好数据的 chosen 是 GPT-4 风格（markdown + 长 + emoji），而 SFT 是 plain text 风格，DPO 会强行把 policy 拉向 GPT-4 风格——但因为偏离 reference 太远，会有 catastrophic forgetting。

**对策**：偏好数据应**从 SFT 模型自身采样**（rejection sampling），保证 distribution 相近。Tülu-3 的"on-policy DPO"就是这个意思。

## 与 PPO 的等价性 vs 差异

| 维度 | 等价 | 差异 |
|---|---|---|
| 优化目标 | ✅ 同一个 KL-regularized RLHF 目标 | — |
| 解 | ✅ 最终 $\pi^*$ 相同（在足够数据下） | — |
| Optimizer | — | PPO on-policy；DPO off-policy |
| 探索 | — | PPO 能探索新分布；DPO 受限于数据 |
| 多次迭代 | — | PPO 自然迭代；DPO 需 "iterative DPO" 模拟 |

**实践上 DPO 不完全等价于 PPO**，因为：
1. 数据是固定的（无新 rollout），损失了"探索"
2. 数学等价依赖 BT 模型 + 无限数据假设，现实不成立

但在多数应用（chat assistant），DPO 已能匹敌 PPO，且实现复杂度差一个数量级。

## 一个最简 DPO 实现

```python
import torch, torch.nn.functional as F

def dpo_loss(policy, ref_policy, batch, beta=0.1):
    """
    batch:
      chosen_input_ids   [B, T1]
      rejected_input_ids [B, T2]
      chosen_labels      [B, T1]   -100 在 prompt 区
      rejected_labels    [B, T2]
    """
    # 策略 log_prob（在 chosen / rejected 上）
    pi_logp_chosen   = logp_of(policy,     batch["chosen_input_ids"],   batch["chosen_labels"])
    pi_logp_rejected = logp_of(policy,     batch["rejected_input_ids"], batch["rejected_labels"])

    # 参考 log_prob
    with torch.no_grad():
        ref_logp_chosen   = logp_of(ref_policy, batch["chosen_input_ids"],   batch["chosen_labels"])
        ref_logp_rejected = logp_of(ref_policy, batch["rejected_input_ids"], batch["rejected_labels"])

    # implicit rewards
    r_chosen   = beta * (pi_logp_chosen   - ref_logp_chosen)
    r_rejected = beta * (pi_logp_rejected - ref_logp_rejected)

    loss = -F.logsigmoid(r_chosen - r_rejected).mean()
    return loss

def logp_of(model, input_ids, labels):
    """计算 log p(response | prompt)，labels 中 -100 处不计。"""
    logits = model(input_ids).logits[:, :-1]
    labels = labels[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    mask = (labels != -100)
    labels = labels.masked_fill(~mask, 0)
    per_token = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    per_token = per_token * mask
    return per_token.sum(dim=-1)         # [B] —— sum over response tokens
```

下一节会剖析 TRL 完整版。

## 一个数值例子：DPO 一步更新做了什么

设 batch 内一条样本，chosen response 长度 10、rejected 长度 12，初始时 $\pi_\theta = \pi_{\text{ref}}$，所以：

```
log π_θ(y_w | x) = log π_ref(y_w | x) = -25.0
log π_θ(y_l | x) = log π_ref(y_l | x) = -30.0

implicit reward (β=0.1):
  r_w = 0.1 × (-25 − (-25)) = 0.0
  r_l = 0.1 × (-30 − (-30)) = 0.0

loss = -log σ(0 - 0) = -log 0.5 ≈ 0.693
```

经过一次梯度更新后，假设 policy 对 chosen 的 log_prob 上升 0.2，对 rejected 的 log_prob 下降 0.3：

```
log π_θ(y_w | x) = -24.8
log π_θ(y_l | x) = -30.3

r_w = 0.1 × 0.2  = +0.02
r_l = 0.1 × -0.3 = -0.03

loss = -log σ(0.02 - (-0.03)) = -log σ(0.05) ≈ 0.668
```

loss 从 0.693 降到 0.668，accuracy 从 50% 升到 ~51%。**DPO 的全部训练过程就是这种小步推动的累积。** 一万条样本训完，typical chosen/rejected log-prob 会分开到差 5–10，对应 implicit reward 差 0.5–1.0，accuracy 升至 75-85%。

## 延伸阅读

- 论文：Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023
- 论文：Azar et al., *A General Theoretical Paradigm to Understand Learning from Human Preferences* (IPO), 2023
- 论文：Pal et al., *Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive*, 2024
- 代码：`trl/trainer/dpo_trainer.py`（下一节剖析）
- 博客：Rafailov, *The Story of DPO*, 2024（一手作者解读）
