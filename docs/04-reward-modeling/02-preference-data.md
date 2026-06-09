# 4.2 偏好数据的采集与质量控制

「**RLHF 的天花板是 reward model；RM 的天花板是偏好数据**」。下面是一份从 0 到 1 的偏好数据工程指南。

## 偏好数据的来源谱系

| 来源 | 代表 | 单条成本 | 量级 | 噪声 |
|---|---|---|---|---|
| 专业标注员 | Anthropic HH | $1–10 / 条 | 1w – 10w | 低 |
| 众包平台 | Scale, MTurk | $0.1–1 / 条 | 10w | 中 |
| 开源社区 | OpenAssistant | 志愿者 | 1w | 中 |
| 强 LLM 自动 | UltraFeedback, RLAIF | $0.001–0.01 / 条 | 100w+ | 中-高（取决于 judge） |
| 用户反馈 | thumbs up/down 日志 | 几乎零 | 海量 | 高（biased、稀疏） |
| 可验证信号 | 单元测试通过 / 数学校验 | 几乎零 | 海量 | 低（但仅特定任务） |

## 采集流程：以专业标注为例

```
1. Prompt pool
       ↓ （多模型 / 多温度采样）
2. K-way generation
       ↓
3. Anonymize & shuffle
       ↓
4. 标注员独立排序 / 评分
       ↓ （多标注员 → IAA 计算）
5. 共识聚合
       ↓
6. 质检 (10% sample audit)
       ↓
7. 入库
```

### Prompt 池构造

prompt 必须**覆盖目标分布**。Bad practice 是只用 SFT 训练集的 prompt——这样 RM 只学到现有分布的判断，看不到 PPO 探索区。

实践上：
- 60% real user queries (脱敏)
- 20% 合成 instruction (Self-Instruct)
- 10% safety / red-teaming prompts
- 10% domain-specific (code/math/long-context)

### Response 生成

**多模型采样** 是关键——单一模型的样本太相似，区分度低。建议：

```
Model A (策略本身 SFT)           ────┐
Model B (强 baseline，如 GPT-4o)  ────┤
Model C (弱模型，如 Qwen-0.5B)    ────┼─→ shuffled K-tuple
Model D (策略本身 + 高 temperature)  ──┘
```

K 通常 4-6。多模型保证响应间真有差异，让标注员能区分。

> 工业实践：**别让两个完全相同模型在不同 temperature 下生成 K 个回答**。它们风格高度相似，标注员要么随便挑、要么按表面特征（长度、emoji 数量）打分，污染 RM。

### 标注 UI 设计要点

- **盲评**：完全隐藏来源模型。
- **统一格式**：所有回答相同字体大小、相同最大长度展示。
- **维度提示**：明确告诉标注员评判维度（helpful / harmless / honest / fluent ...）。
- **快捷键**：A 比 B 好用 `1`，B 比 A 好用 `2`，相当用 `3`，都烂用 `4`。
- **强制理由**：困难样本要求填一句话，事后审计用。

## 标注质量度量：IAA

**Inter-Annotator Agreement (IAA)** 是评估数据质量的核心指标。常用：

- **Cohen's κ**（两标注员）
- **Fleiss' κ**（多标注员）
- **Krippendorff's α**（处理缺失）

经验值：
- κ < 0.4：质量很差，标准说明书写得不清楚或任务太主观
- 0.4 ≤ κ < 0.6：中等，可用但要小心
- κ ≥ 0.6：好

实际 RLHF 偏好任务的 IAA 通常在 0.55-0.75 之间——人类对"哪个回答更好"本来就不完全一致。

```python
from sklearn.metrics import cohen_kappa_score
kappa = cohen_kappa_score(annotator1_labels, annotator2_labels)
```

## 噪声鲁棒训练技巧

数据有噪声不可避免。两个常用应对：

### Label smoothing

把硬标签 1 改成 0.95（rest 平摊给 negative 类）。BT loss 变成：

$$
\mathcal{L} = -(1-\epsilon)\log\sigma(r_w - r_l) - \epsilon \log\sigma(r_l - r_w)
$$

DPO 论文也用了相同思想（`cDPO`，conservative DPO）。

### 一致性过滤

用一个粗糙的 baseline RM 给所有训练对打分，**丢掉那些 baseline 都不同意的**（可能标错了）。简单粗暴但有效。

## LLM-as-Judge 偏好生成

**UltraFeedback** 是这个范式的代表——让 GPT-4 给候选回答打 1-10 分，构造大规模偏好数据。

模板（简化）：

```
You are evaluating responses on these aspects:
- Helpfulness
- Truthfulness
- Honesty
- Following instructions

Score each response from 1 to 10, then briefly justify.

Prompt: {prompt}

Response A: {response_a}
Response B: {response_b}
Response C: {response_c}
Response D: {response_d}

Output JSON: {"scores": [a, b, c, d], "rationale": "..."}
```

然后取 max-score 为 chosen，min-score 为 rejected。

**已知 bias**：
- **位置偏好（position bias）**：判官倾向于第一个回答。对策：随机打乱位置后取多次平均。
- **长度偏好**：判官倾向于更长的回答。对策：减去 length 项 / 长度归一化。
- **同源偏好**：GPT 系 judge 偏好 GPT 系输出。对策：用多个不同家族 judge 投票。
- **风格偏好**：偏好 markdown、列表、emoji。对策：在 system prompt 明确告知"不要被风格影响"。

详见 Zheng et al. *Judging LLM-as-a-judge*。

> 工业实践：**永远** 至少抽 5% 让人工 review LLM judge 的结果。我们见过项目花几百美金调用 GPT-4 生成 50w 偏好对，结果 30% 是 judge 对 prompt 理解错误产生的垃圾——这部分送进 RM 会让 RM 学一些奇怪的"GPT-4 的怪癖"。

## RewardBench：评估你的 RM

[RewardBench](https://huggingface.co/spaces/allenai/reward-bench) 是 Allen AI 出的 RM 评测榜，包含四个维度：Chat / Chat-Hard / Safety / Reasoning。

```bash
pip install rewardbench
rewardbench --model your-rm-path --batch_size 8
```

返回每个类别准确率，类似：

```
Chat:        0.93
Chat-Hard:   0.45    ← 这一项最难，多数 RM 在 0.4-0.6
Safety:      0.86
Reasoning:   0.78
Average:     0.755
```

> 工业实践：Chat-Hard 是 RM 真正区分能力的体现——简单 chat 大家都高分。如果你的 RM 在 Chat-Hard 上 < 50%，PPO 阶段一定会出问题，先回去优化数据。

## HelpSteer 多维度评分范式

NVIDIA HelpSteer 用 **5 个维度（helpfulness / correctness / coherence / complexity / verbosity）分别打 0-4 分**，更细颗粒度。然后训 RM 输出 5 个标量，PPO 阶段做加权求和。

优点：可解释、可调整目标。
缺点：标注成本更高，每条要标 5 维。

对应模型：`nvidia/HelpSteer2-Reward-Model`，输出 shape `[B, 5]`。

## 偏好数据的存储与版本管理

工业上偏好数据是核心资产。建议：

- 用 **HuggingFace Datasets 格式** 存（Parquet），方便流式加载
- **不可变 + 版本号**：每次新增不覆盖，建 `v1.0` / `v1.1` 子目录
- **元数据**：每条记录 annotator_id / model_version / time / pref_strength
- 用 [DVC](https://dvc.org) 或 [LakeFS](https://lakefs.io) 做版本控制

## 数据飞轮

工业 RLHF 不是"训一次就完"，而是数据 → 模型 → 用户反馈 → 数据 的循环：

```
模型上线 → 用户 thumbs up/down → 收集 hard cases → 人工标注 → 增量训 RM → 增量训 policy → 上线...
```

每轮 1-2 周。这是 ChatGPT / Claude / Gemini 这种产品快速变好的核心机制。

## 延伸阅读

- 论文：Bai et al., *Training a Helpful and Harmless Assistant with RLHF*, 2022（Anthropic HH 数据集论文）
- 论文：Cui et al., *UltraFeedback: Boosting Language Models with High-quality Feedback*, 2023
- 论文：Wang et al., *HelpSteer / HelpSteer2*, 2023-2024
- 论文：Zheng et al., *Judging LLM-as-a-judge with MT-Bench and Chatbot Arena*, 2023
- 工具：[RewardBench](https://github.com/allenai/reward-bench)
- 工具：[Argilla](https://argilla.io/) 开源偏好数据标注平台
