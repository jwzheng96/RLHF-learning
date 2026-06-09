# 7.3 SimPO / ORPO / IPO：DPO 的若干变体

DPO 之后，社区涌现一批"DPO 改进"。下面是三个最重要的，按各自解决的 DPO 痛点列出。

## IPO（Identity Preference Optimization）

**痛点**：DPO 的 sigmoid 在 chosen/rejected 差异已经很大时**饱和**——梯度趋零，不再改进。这导致 DPO 对噪声标签过拟合（一个标错的样本会被无限拉远）。

**Azar et al., 2023** 提出把 sigmoid 换成 **平方 loss**：

$$
\mathcal{L}_{\text{IPO}} = \mathbb{E}\!\left[\left(\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} - \frac{1}{2\beta}\right)^2\right]
$$

**关键差异**：平方 loss **不饱和**，超过目标 margin `1/(2β)` 仍然提供梯度（但符号反过来，等于自动抑制过拟合）。

实践效果：在偏好数据噪声大时（如 LLM judge 数据），IPO 通常更稳。

TRL 配置：

```python
config = DPOConfig(loss_type="ipo", beta=0.1, ...)
```

## SimPO（Simple Preference Optimization）

**痛点**：DPO 需要 reference model（双倍权重显存），且 implicit reward `log(π/π_ref)` 与生成 likelihood `log π(y|x)/|y|` **不一致**——optimize 的目标和实际 decode 的目标错位。

**Meng et al., 2024** 提出：**直接用 average log-likelihood 作为 reward**：

$$
r_{\text{SimPO}}(x, y) = \frac{\beta}{|y|} \log \pi_\theta(y \mid x)
$$

完全不用 reference model！loss 形式：

$$
\mathcal{L}_{\text{SimPO}} = -\log \sigma\!\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l|x) - \gamma\right)
$$

- `1/|y|` 是 **length normalization**——长 response 不被惩罚
- `γ` 是目标 margin（典型 0.5-2.0）

**优势**：
1. 只需 1 个模型（policy），显存减半
2. 推理与训练对齐（都看 avg log-likelihood）

**缺点**：
1. 没有 reference 锚点，**容易漂移**——SFT 学到的能力会被部分忘记
2. 对 SFT model 质量敏感（reference 用作 prior 的能力被取消）

TRL 支持：

```python
from trl import CPOTrainer, CPOConfig    # SimPO 在 CPOTrainer 里以 loss_type 形式提供
config = CPOConfig(loss_type="simpo", beta=2.0, simpo_gamma=1.0, ...)
```

> 工业实践：SimPO 适合 **policy 已经经过强 SFT** 的场景。直接拿 base model 上 SimPO 几乎必崩。

## ORPO（Odds Ratio Preference Optimization）

**痛点**：DPO 是 SFT 的后续步骤；从 SFT 到 DPO 经常出现 forgetting（DPO 阶段把 SFT 学到的某些能力擦掉）。能不能**SFT 与偏好优化一步完成**？

**Hong & Lee, 2024** 提出 ORPO：把 SFT loss 和一项 odds-ratio 惩罚合并：

$$
\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w) + \lambda \cdot \mathcal{L}_{\text{OR}}
$$

其中 OR 项是：

$$
\mathcal{L}_{\text{OR}} = -\log \sigma\!\left(\log \frac{\mathrm{odds}_\theta(y_w|x)}{\mathrm{odds}_\theta(y_l|x)}\right), \quad \mathrm{odds}(y|x) = \frac{P(y|x)}{1 - P(y|x)}
$$

**关键差异**：
- 同时优化 SFT (chosen 的负 log-likelihood) 和偏好 (chosen vs rejected)
- 用 odds ratio 而非 log ratio——惩罚更柔和
- **完全不需要 reference model**

**优势**：
1. 一阶段训练，比"SFT → DPO"省一半时间
2. 不容易遗忘 SFT 阶段能力（因为 SFT loss 一直在）
3. 对 base model 友好（实际可以从 pretrain 直接做）

```python
from trl import ORPOTrainer, ORPOConfig
config = ORPOConfig(beta=0.1, ...)
trainer = ORPOTrainer(model, args=config, train_dataset=ds, processing_class=tok)
```

## 三者对比

| 算法 | 解决的痛点 | reference 需要? | 训练阶段 | 主要风险 |
|---|---|---|---|---|
| DPO | RLHF 工程复杂 | ✅ | SFT 之后 | likelihood displacement |
| IPO | sigmoid 饱和导致过拟合 | ✅ | SFT 之后 | 收敛较慢 |
| SimPO | reference 显存 + 训练/推理错位 | ❌ | SFT 之后 | forgetting，对 SFT 敏感 |
| ORPO | SFT/偏好两阶段冗余 | ❌ | 可从 base 直训 | 实验证据相对少 |

## 实战推荐路径

不要被算法多样性吓住——选型其实简单：

| 你的情况 | 推荐 |
|---|---|
| 第一次做对齐 | **DPO**（最成熟，资料最多） |
| 数据噪声大 | IPO 或 cDPO (label_smoothing) |
| 显存特别紧 | SimPO + LoRA |
| 想一步训完不分阶段 | ORPO |
| 想 reproduce 最新 paper | 看 paper 用哪个 |

> 工业实践：2024-2025 工业产线里，**70% 的团队还在用 DPO**。原因不是它最好，而是它生态最稳——TRL、OpenRLHF、HuggingFace blog、社区 issue 全是它的资料。新算法存在 reproducibility 风险。

## 代码差异：全部在 loss_type

TRL 把这些算法做成了 DPOTrainer 的 `loss_type` 选项：

```python
loss_type ∈ {
    "sigmoid",      # 经典 DPO
    "ipo",          # IPO
    "hinge",        # hinge loss DPO
    "kto_pair",     # KTO 退化到 pair
    "bco_pair",     # BCO
    "nca_pair",     # NCA
    "robust",       # Robust DPO
    "exo_pair",     # EXO
    "aot",          # AOT
    "aot_pair",
    "apo_zero",     # APO-zero
    "apo_down",     # APO-down
}
```

所以"换算法"在 TRL 里通常是改一个字符串。源码位置 `trl/trainer/dpo_trainer.py:dpo_loss`。

## 一份 quick-start cheat sheet

```python
# DPO
config = DPOConfig(loss_type="sigmoid", beta=0.1)

# IPO (噪声大时)
config = DPOConfig(loss_type="ipo", beta=0.1)

# cDPO (label smoothing)
config = DPOConfig(loss_type="sigmoid", label_smoothing=0.1, beta=0.1)

# SimPO (无 reference)
from trl import CPOTrainer, CPOConfig
config = CPOConfig(loss_type="simpo", beta=2.0, simpo_gamma=1.0)

# ORPO (一阶段)
from trl import ORPOTrainer, ORPOConfig
config = ORPOConfig(beta=0.1)

# KTO (单边数据)
from trl import KTOTrainer, KTOConfig
config = KTOConfig(beta=0.1)
```

## 延伸阅读

- 论文：Azar et al., *A General Theoretical Paradigm to Understand Learning from Human Preferences*, 2023（IPO）
- 论文：Meng et al., *SimPO: Simple Preference Optimization with a Reference-Free Reward*, 2024
- 论文：Hong & Lee, *ORPO: Monolithic Preference Optimization without Reference Model*, 2024
- 论文：D'Oosterlinck et al., *Anchored Preference Optimization and Contrastive Revisions*, 2024（APO）
- 综述：Xiao et al., *A Comprehensive Survey of Direct Preference Optimization*, 2024
