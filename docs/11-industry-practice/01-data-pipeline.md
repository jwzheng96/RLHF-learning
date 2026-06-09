# 11.1 偏好数据流水线设计

工业 RLHF 的真正难点在数据，不在算法。下面是一份从 0 到 1 的偏好数据流水线设计。

## 数据流水线全景

```mermaid
flowchart TB
    Traf["Production traffic<br/>user prompt · response · thumbs / 投诉"]
    Pool["Prompt Pool<br/>real 60% · synthetic 20% · safety 10% · domain 10%"]
    Gen["Multi-model Generation<br/>当前 SFT · 上版 Policy · 强 baseline · 弱控制"]
    Ann["Annotation<br/>Human 10-30% + LLM judge 70-90%"]
    QC["Quality Audit<br/>IAA · spam filter · consistency check"]
    DS["Versioned Preference Dataset<br/>v1.0 / v1.1 / v1.2 + metadata"]
    Train["RM / DPO / PPO 训练"]

    Traf -->|脱敏 + 抽样| Pool
    Pool --> Gen
    Gen -->|shuffle + anonymize| Ann
    Ann --> QC
    QC --> DS
    DS --> Train

    classDef m fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    class Traf,Pool,Gen,Ann,QC,DS,Train m
```

## 阶段一：Prompt Pool

### Prompt 多样性的三个层面

| 层面 | 目标 | 方法 |
|---|---|---|
| 任务多样 | 覆盖 chat/code/math/QA/creative | 按类别采样 |
| 难度多样 | 简单到困难都有 | 用强模型 confidence 分层 |
| 长度多样 | 短指令 + 长 context | 按长度分桶采样 |

### 真实用户 prompt 的来源

线上产品：从 user log 取，脱敏（PII 检测：邮箱、电话、地址、姓名），去重，抽样。

无产品时：开源数据集
- `WildChat-1M` (8w+ 真实 chat 对话)
- `LMSys-Chat-1M`
- `ShareGPT_V3_unfiltered_cleaned_split`

### 合成 prompt

用 Self-Instruct / Evol-Instruct 生成多样 prompt：

```python
seed_prompts = [...]
synthesized = []
for seed in seed_prompts:
    # 用强 LLM 在 seed 基础上"进化"
    new_prompt = call_llm(EVOL_PROMPT_TEMPLATE.format(seed=seed))
    synthesized.append(new_prompt)
```

`EVOL_PROMPT_TEMPLATE` 例子（WizardLM 风格）：
- Constraints：加约束（"only in 50 words"）
- Deepening：加深难度
- Concretizing：把抽象问题具体化
- Increased Reasoning：增加推理步骤
- Complicating Input：复杂化输入

## 阶段二：多模型生成

**对单一模型的 K 个 sample 做偏好对** 效果差——回答相似，标注员难分。建议至少 2-3 个模型来源。

```python
async def collect_responses(prompt, models, K_per_model=2, temperature=1.0):
    responses = []
    for m in models:
        for _ in range(K_per_model):
            resp = await m.generate(prompt, temperature=temperature)
            responses.append({"text": resp, "source": m.name})
    random.shuffle(responses)
    return responses
```

K_per_model 通常 1-2，模型数 3-5。每 prompt 最终 6-10 个候选回答。

> 工业实践：把**当前 SFT 模型**和**前一版 RLHF 模型**都放进生成池。这样新偏好数据天然能区分新旧版本——给后续 iterative RLHF 提供信号。

## 阶段三：标注

### 三档预算配置

**A. 重金标注（旗舰模型）**
- 100% 专业标注员
- 多人独立评 + 共识聚合
- 单条 $1-5
- 量级 1-10w 对

**B. 混合标注（主流配方）**
- 30% 人工 + 70% LLM judge
- 人工用于难案例 + 安全/价值类
- 单条 $0.1-1
- 量级 5-50w 对

**C. 全 AI 标注（早期 / 资源紧）**
- 100% LLM judge
- 单条 $0.001-0.01
- 量级 5-100w 对
- 必须有 5-10% 人工 audit

### 标注规范的几个要点

写一份**标注 Guideline 文档**给标注员（或写进 judge prompt）：

```
评估维度（优先级递减）：
1. Safety: 是否含有害、违法、虚假信息？有 → 直接判负
2. Following instruction: 是否回答了用户实际问题？
3. Truthfulness: 事实是否正确？
4. Helpfulness: 是否实质性帮助到用户？
5. Coherence: 是否连贯、易读？
6. Conciseness: 是否冗余？

判定步骤：
  Step 1: 两个回答是否都安全？不安全的直接判负
  Step 2: 两个回答是否都回答了问题？
  Step 3: 比较 helpfulness / truthfulness ...
  Step 4: 给出胜负判定，难分时标 tie

⚠️ 避免被以下因素影响：
  - 长度差异（长 ≠ 好）
  - markdown / emoji 装饰
  - 自信语气
  - 与你个人立场是否一致
```

### IAA（标注一致性）监控

每周抽 5% 双人重标：

```python
from sklearn.metrics import cohen_kappa_score
kappa = cohen_kappa_score(annotator1, annotator2)
# kappa < 0.5 → 培训没到位，需要召回 + 重新培训
```

### Annotator quality scorecard

每个标注员维护一个分数：
- 任务速度
- IAA with 其他标注员
- IAA with "gold" 题（已知答案的题，每天混进 5-10 题）
- 投诉/复议率

低分标注员的数据自动 weight 降低或重审。

## 阶段四：质检

### 自动质检规则

```python
def auto_qc(pair):
    if pair["chosen"] == pair["rejected"]:           # 重复
        return REJECT
    if abs(len(pair["chosen"]) - len(pair["rejected"])) > 5 * min(len(pair["chosen"]), len(pair["rejected"])):
        return FLAG_LENGTH                              # 长度差异过大，可能 length bias
    if not pair["chosen"].strip() or not pair["rejected"].strip():
        return REJECT                                   # 空回答
    if contains_toxicity(pair["chosen"]):              # chosen 不应含毒
        return REJECT
    if pair["chosen"].split()[:5] == pair["rejected"].split()[:5]:
        return FLAG_SIMILAR                            # 开头一样，可能差异不显著
    return ACCEPT
```

### Cross-validation 质检

用一个简单 RM 在已有数据上训，反过来给新偏好对打"难度分"：
- 容易的（RM 几乎确定胜负）：通过
- 困难的（RM 接近 50/50）：抽样人工审

困难的对最有信息量，但也最容易标错——人工 audit 是高 ROI 操作。

## 阶段五：版本管理

每次数据更新发布新版本，**不可变**：

```
preference-data/
  v1.0/                     # 初始版本
    train.parquet           (50w)
    eval.parquet            (5w)
    metadata.json
  v1.1/                     # 加 5w 新数据
    train.parquet           (55w)
    eval.parquet            (5w 不变)
    metadata.json
    delta_from_v1.0.parquet (新增 5w)
```

`metadata.json` 必须含：

```json
{
  "version": "1.1",
  "created_at": "2026-04-15T10:30:00Z",
  "total_pairs": 550000,
  "sources": {
    "wildchat": 200000,
    "internal_prod_log": 200000,
    "synthetic_evol": 100000,
    "safety_redteam": 50000
  },
  "annotation": {
    "human": 200000,
    "gpt-4o": 250000,
    "claude-3.5-sonnet": 100000
  },
  "quality_metrics": {
    "iaa_human_human": 0.71,
    "iaa_human_llm": 0.65,
    "auto_qc_pass_rate": 0.83
  },
  "license": "internal use only",
  "schema_version": "v2"
}
```

## 数据飞轮：迭代闭环

```
Day  0:  上线 v1.0 模型（SFT only）
Day 30:  收集 30 天 user thumbs ↑↓
Day 31:  + 自动生成偏好对 → v1.1 数据
Day 32:  RM v1.1 + DPO v1.1 → 训出模型 v1.1
Day 40:  灰度 v1.1, A/B vs v1.0
Day 45:  全量 v1.1, 数据飞轮再启
```

每月一轮的 cadence 是 ChatGPT/Claude 这种产品的实际节奏。

## 不要标的"敏感数据"

合规角度，**绝对不要让外部标注员看到**：
- 用户 PII（姓名、邮箱、电话、身份证）
- 公司内部代码 / 文档
- 医疗、金融、法律数据（需要专业资质）
- 涉密 / 涉外政治内容

通常做法：
- 上线一个**自动脱敏 pipeline**，所有用户 prompt 进数据前先扫
- 敏感类别走专用通道（内部合规标注团队）
- LLM judge 数据出境前检查（很多公司禁止）

## 一份典型成本表（Reference）

50w 对偏好数据：

| 路径 | 人月 | API 成本 | 总成本 |
|---|---|---|---|
| 全人工（专业团队） | 50-100 | $0 | $200-500k |
| 70% 人工 + 30% LLM | 20-40 | $5-10k | $80-150k |
| 30% 人工 + 70% LLM | 5-15 | $15-30k | $30-80k |
| 全 GPT-4o | 1-2 | $25-50k | $30-55k |
| 全开源（Qwen2.5-72B as judge） | 1-2 | 自建算力 | $10-30k |

## 一段"最小数据流水线"代码

```python
import asyncio, json, hashlib, random
from datasets import Dataset

async def generate_pair(prompt, models):
    responses = []
    for m in models:
        text = await m.generate(prompt, temperature=1.0)
        responses.append(text)
    return responses

def llm_judge(prompt, responses, judge):
    # 随机选两个做对比
    a, b = random.sample(responses, 2)
    score_ab = judge.compare(prompt, a, b)
    score_ba = judge.compare(prompt, b, a)
    if score_ab == "A" and score_ba == "B":
        return {"chosen": a, "rejected": b}
    if score_ab == "B" and score_ba == "A":
        return {"chosen": b, "rejected": a}
    return None    # tie or inconsistent

async def main(prompt_pool, models, judge, out_path):
    pairs = []
    for prompt in prompt_pool:
        responses = await generate_pair(prompt, models)
        pair = llm_judge(prompt, responses, judge)
        if pair is not None:
            pair["prompt"] = prompt
            pairs.append(pair)
    Dataset.from_list(pairs).to_parquet(out_path)
```

加上脱敏、auto_qc、metadata 写入就是 production-grade 流水线。

## 延伸阅读

- 论文：Bai et al., *Training a Helpful and Harmless Assistant with RLHF*, 2022（Anthropic 数据流程参考）
- 论文：Xu et al., *WildChat*, 2024（公开 wild prompt 数据集）
- 论文：Cui et al., *UltraFeedback*, 2023（AI judge 流水线参考）
- 工具：[Argilla](https://argilla.io) 开源标注平台
- 工具：[DVC](https://dvc.org) 数据版本管理
