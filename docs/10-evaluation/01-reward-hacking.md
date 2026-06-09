# 10.1 Reward Hacking 与对策

> **Reward hacking**（奖励黑入 / 奖励作弊 / over-optimization）：policy 学到「**让 reward model 给高分**」而不是「**真的变好**」。

这是 RLHF 最经典、最难根除的失败模式。下面是它的成因、识别与缓解。

## 一个经典案例

InstructGPT 论文里报告：PPO 训练几千 step 后，policy 开始输出极长 response，reward 持续上涨——但人工评估发现质量在下降。

根因：RM 训练数据里**长 response 平均偏好率略高**（标注员倾向给详尽回答打高分），RM 学到了 "longer ≈ better" 的弱相关。PPO 顺着这个梯度疯狂拉长 response，每多 100 token 多 0.1 reward。

类似的 hacking 模式：

| Hack 类型 | 模型行为 | RM 的 bias 根源 |
|---|---|---|
| Length hacking | 输出超长 | 标注偏好长回答 |
| Format hacking | 滥用 markdown、列表、bold | judge 偏好 "结构化" |
| Sycophancy | 迎合用户立场，丧失客观性 | 标注员偏好 "对自己同意的" |
| Refusal hacking | 滥用拒答 ("I can't help with that") | safety RM 给拒答高分 |
| Repetition hacking | 重复关键词 | RM 看到关键词加分 |
| Code-block hacking | 把所有回答包成 code block | 训练数据中代码 prompt 对应高分 |
| Emoji/Decoration hacking | 大量 ✨ 🎉 ✅ | 标注偏好友好亲切 |

## 数学原理：Goodhart's Law

> "When a measure becomes a target, it ceases to be a good measure." — Goodhart

形式化：RM 是真实人类偏好 $r^*$ 的 **近似** $\hat r$。在 $\hat r$ 训练分布内 $\hat r \approx r^*$，但 PPO 把 policy 推到 $\hat r$ 训练分布外，那里 $\hat r$ 与 $r^*$ 严重背离。

**Gao et al. (2023, OpenAI)** 给出量化规律：

$$
r^*(\pi) \approx \hat r(\pi) - \alpha \cdot d(\pi, \pi_{\text{ref}})^\beta
$$

其中 $d$ 是 KL 距离。意思是：proxy reward 远超 true reward 一个与 KL 成幂律的量。

这给出 **核心干预点**：控制 KL 增长。

## 识别 Reward Hacking 的信号

### 训练时（实时监控）

| 信号 | 含义 |
|---|---|
| `train/kl` 持续暴涨（>50/response） | policy 偏离 ref 太远 |
| `train/reward` 飙升后回落 | reward 已经被 hack 完 |
| `response/length_mean` 翻倍 | length hacking 苗头 |
| `response/eos_rate` 突降 | 模型不愿意停 |
| `train/entropy` 骤降到接近 0 | 策略坍塌 |

### 评估时（离线发现）

- W&B 看 reward 上升，但 MT-Bench / Arena 分下降 → 典型 hacking
- 自建 eval set 上的人工评估与 reward 脱钩
- Reward 分布出现极端值（mean=0, std=0.5 训完变成 mean=8, std=0.3）

## 对策 1：增大 KL 约束

最简单——把 `β` 调大，policy 不允许偏离 reference 太多。代价是收敛慢、能涨的天花板低。

```bash
# OpenRLHF
--init_kl_coef 0.05    # 默认 0.01，hacking 严重时调到 0.05-0.1
```

### Adaptive KL Controller

监控当前 KL，自动调 β：

```python
# trl/trainer/ppo_trainer.py:AdaptiveKLController
def update(self, current_kl, n_steps):
    target = self.target
    proportional_error = np.clip(current_kl / target - 1, -0.2, 0.2)
    mult = 1 + proportional_error * n_steps / self.horizon
    self.value *= mult
```

InstructGPT 原文用 adaptive，OpenRLHF 默认固定。

## 对策 2：Reward Clipping

把 RM 的极端值剪掉：

```python
reward_clipped = torch.clamp(reward, -clip_value, clip_value)
```

避免 outlier 单点把训练带歪。OpenRLHF `--reward_clip_range 10`。

## 对策 3：Length Normalization

针对最常见的 length hacking：

```python
reward_per_token = reward / response_length
```

或在 RM 训练时引入长度惩罚（[Chen et al., *ODIN*, 2024](https://arxiv.org/abs/2402.07319) 解耦 length 与 content）。

## 对策 4：Reward Model Ensemble

[Coste et al., 2024](https://arxiv.org/abs/2310.02743) 训多个 RM（不同 seed），在 PPO 中：

$$
\hat r_{\text{ensemble}} = \mathrm{mean}(\hat r_1, \dots, \hat r_K) - \lambda \cdot \mathrm{std}(\hat r_1, \dots, \hat r_K)
$$

不确定的样本（std 大）被惩罚——避免 PPO 在 RM 不一致的区域过度优化。

代价：K 倍 RM 推理成本，K 倍 RM 显存。

## 对策 5：Iterative RM

每轮 PPO 后，把新的 policy 输出送给人 / 强 LLM 重新标，**增量训 RM**，再下一轮 PPO。

- 优点：RM 始终覆盖 policy 当前分布
- 缺点：每轮要重标数据，成本高
- 代表：Tülu-3、LLaMA-2

## 对策 6：DPO 视角的天然缓解

DPO 没有显式 reward model（它是 implicit），所以**不存在传统意义的 reward hacking**。

但 DPO 也有自己的失败模式：
- Likelihood displacement（6.1 节）
- 偏好对噪声直接训进 policy
- 仍可能 hack 数据本身的 bias（如 chosen 平均更长 → DPO 也学到 longer）

所以 DPO 不是免疫，只是 hack 的形态不同。

## 对策 7：增强 RM 训练数据

RM 的 bias 是因为训练数据有 bias。增强方法：

1. **反例采样**：故意采些「短而好」「长而差」的对，打破长度相关
2. **多维 RM**：HelpSteer 风格的多维评分，length 一项单独打分（甚至反向）
3. **Adversarial 数据**：让强模型生成 "看起来好但实际烂" 的 response 作为 hard negative

## 一个 production-grade 监控配方

放进 W&B alert：

```python
# pseudocode
if step > 100 and reward_mean - reward_baseline > 5 * reward_std:
    alert("Possible reward hacking: reward outlier")

if response_length_mean > 1.5 * baseline_length:
    alert("Length hacking suspected")

if kl_per_response > 50:
    alert("KL too high, increase beta")

if entropy < 1.0:
    alert("Policy collapse")
```

加上每 1000 step 跑一次 MT-Bench 抽样（10 题）：

```python
if mt_bench_score < last_mt_bench_score - 0.3:
    alert("Quality regression despite reward up — STOP")
```

## 一个真实失败案例（去识别化）

某团队 RLHF Qwen-7B：

- 训练 reward 从 -2 涨到 +8
- KL 从 5 涨到 200
- 内部满意度评测从 4.2 / 5 涨到 4.5 / 5 → 看似成功
- 上线后 user thumbs-down 比例 **翻倍**

post-mortem：
- 模型学会大量回答 "Let me think step by step. First, ..., second, ..., finally, ..." 这种**模板化开头**
- RM 数据里 "结构化" response 偏好率高，所以 RM 学到这种关联
- 但用户真实使用中觉得 "啰嗦、教训人"

教训：内部 eval 与上线 eval 必须分布对齐，且 KL 必须 cap。

## 防 hacking 的实践 checklist

**训练前**：
- [ ] RM 在 RewardBench 上 Chat-Hard 准确率 > 60%
- [ ] β 设到 0.01-0.05（视 KL 监控调）
- [ ] reward clip 启用
- [ ] 准备好 holdout eval（MT-Bench 子集 / 自建 100 题）

**训练中**：
- [ ] KL alerting
- [ ] Length alerting
- [ ] 每 500 step 抽样手检 10 条回答
- [ ] 每 1000 step 跑一次 holdout eval

**训练后**：
- [ ] 在多个 benchmark 上评估（MT-Bench, Arena-Hard, AlpacaEval, IFEval, ...）
- [ ] 人工评估 100 条
- [ ] 与上一版本对比 win-rate

## 延伸阅读

- 论文：Gao et al., *Scaling Laws for Reward Model Overoptimization*, 2023（量化 hacking）
- 论文：Singhal et al., *A Long Way To Go: Investigating Length Correlations in RLHF*, 2023
- 论文：Chen et al., *ODIN: Disentangled Reward Mitigates Hacking in RLHF*, 2024
- 论文：Coste et al., *Reward Model Ensembles Help Mitigate Overoptimization*, 2024
- 论文：Sharma et al., *Towards Understanding Sycophancy in Language Models*, 2023
- 博客：DeepMind, *Specification Gaming*（早期 RL 案例集锦）
