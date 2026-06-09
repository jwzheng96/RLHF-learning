# 3.2 指令数据的构造与清洗

「**数据质量决定 SFT 的天花板**」——这句话被反复验证。LIMA（1k 高质量样本超过 65k 低质量样本）和 LLaMA-2（27k → 用 alignment 加成）是两个经典证据。

## 一条 SFT 样本长什么样

最常见的 OpenAI ChatML 格式：

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "Explain the difference between TCP and UDP."},
    {"role": "assistant", "content": "TCP is connection-oriented..."}
  ]
}
```

多轮也是这个 schema，append 即可。HuggingFace 数据集（如 `HuggingFaceH4/ultrachat_200k`）统一用这个格式。

## 数据来源谱系

| 来源类型 | 代表数据集 | 优点 | 缺点 |
|---|---|---|---|
| 人工编写 | OpenAssistant, Dolly | 质量最高 | 贵、慢、量小 |
| 强模型蒸馏 | UltraChat, WizardLM | 量大、便宜 | 受 teacher 上限约束、有 license 风险 |
| 互联网精筛 | StackExchange QA, GitHub issues | 真实分布 | 噪声大、需要重写为对话 |
| 自洽生成 | Self-Instruct, Evol-Instruct | 完全自动 | 多样性不足、易出现 hallucination |
| 任务数据改造 | FLAN, T0 | 覆盖广 | 风格机械 |

> 工业实践：**2025 年的主流配方**：人工种子（1-10k）+ 强模型蒸馏（50-500k，用 Claude / GPT-4o 给候选答案）+ Rejection Sampling（从模型自身生成多个候选，用 reward model 挑最优）。完全靠 AI 数据可以工作，但 diversity 与 hard case 覆盖会比纯人工差。

## 清洗流水线（推荐顺序）

```
原始数据
   ↓
1. 去重（exact + n-gram + embedding 三层）
   ↓
2. 长度过滤（去掉过短/过长，prompt + response 都查）
   ↓
3. 语言识别（按目标语言过滤）
   ↓
4. 启发式质量分（长度、重复、特殊符号比例）
   ↓
5. 模型打分（用 RM 或 LLM-as-judge 打 1-5 分）
   ↓
6. 安全过滤（敏感词 + 安全分类器）
   ↓
7. 格式校验（合法 JSON、role 顺序、template 兼容）
   ↓
干净数据
```

### 1. 去重

三层去重缺一不可：

- **Exact match**：`hash(text)`，最便宜，先做。
- **n-gram overlap**：MinHash + LSH。`datasketch` 库。阈值 Jaccard 0.7。
- **Embedding 相似**：`sentence-transformers` 算 prompt embedding，FAISS 找邻居。阈值 cosine 0.95。

代码框架（伪）：

```python
from datasketch import MinHash, MinHashLSH
lsh = MinHashLSH(threshold=0.7, num_perm=128)
for i, doc in enumerate(docs):
    m = MinHash(num_perm=128)
    for ng in ngrams(doc, 5):
        m.update(ng.encode())
    lsh.insert(f"doc-{i}", m)
# 查询时
dup_ids = lsh.query(query_minhash)
```

### 2. 长度过滤

```python
def length_filter(ex, min_p=8, max_p=2048, min_r=4, max_r=4096):
    p_len = count_tokens(ex["prompt"])
    r_len = count_tokens(ex["response"])
    return min_p <= p_len <= max_p and min_r <= r_len <= max_r
```

> 工业实践：模型最大上下文是 8k 不代表你应该训 8k 序列。**99 分位长度 + 缓冲** 是常用经验值。超长样本对吞吐打击远大于其训练价值。

### 3. 启发式质量分

不需要模型，几条规则就能过滤 30% 垃圾：

- 重复行比例 > 30% → 丢
- 特殊符号占比 > 10% → 丢
- 平均行长 < 5 字符 → 丢（多半是 ASCII art）
- response 与 prompt 几乎一样 → 丢（echo bug）

参考 RedPajama / SlimPajama 的实现：`Cerebras/SlimPajama-DC`。

### 4. 模型打分

用 LLM-as-judge 给每条样本打 1-5 分，prompt 模板：

```
You are an expert data quality evaluator. Score the following instruction-response pair on:
- Relevance (response addresses the instruction)
- Accuracy (no factual errors)
- Helpfulness (provides useful information)
- Coherence (well-structured)
Give a single integer 1-5.

Instruction: {prompt}
Response: {response}

Score:
```

阈值通常取 ≥ 4 才入训练集。**注意**：judge 自己有 bias（preference for length, sycophancy），训出来的模型会继承。

### 5. 安全过滤

最少两道：
- **关键词黑名单**：低成本，覆盖明显违规。
- **小模型分类器**：如 `meta-llama/Llama-Guard-3-8B`，分类「safe / unsafe」。

## Packing：吞吐的关键

短样本拼成长样本，序列长度填满 `max_seq_len`，吞吐能提升 2-3 倍。

```
原始 batch:                   packing 后:
  [SAMPLE1, PAD, PAD, ...]    [S1][S2][S3][S4][PAD]
  [SAMPLE2, PAD, PAD, ...]    [S5][S6][S7][PAD][PAD]
  [SAMPLE3, PAD, PAD, ...]
```

**坑**：packing 后必须用 **block-diagonal attention mask**，否则不同样本之间会互相看到。flash-attn 通过 `cu_seqlens` 参数表达 sample 边界：

```python
from flash_attn import flash_attn_varlen_func
# cu_seqlens: [0, 12, 30, 45, 60]  表示 4 个样本，长度 12/18/15/15
out = flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, ...)
```

TRL `SFTTrainer` 设 `packing=True` 后自动用 `flash_attn_varlen` —— 但前提是你的模型 forward 支持。Qwen2 / Llama-3 都支持，自定义模型要查 attention 实现。

## 数据混合策略

如果你同时有 chat / code / math / safety 数据，混比例怎么定？

**经验法则**：

1. **训练目标驱动**：想要代码能力强 → code 占 30-40%；通用 chat → chat 占 50%+。
2. **token-balanced**：按 token 数算混比，不是按样本数。代码样本通常长，几千条就能撑起 30%。
3. **多语言**：英文为主时，中/日/韩各占 5-10% 已足够维持能力。

工具：[`mistralai`](https://github.com/mistralai/mistral-finetune) 与 OpenRLHF 都提供 `probabilities` 配置：

```yaml
datasets:
  - name: ultrachat
    probability: 0.5
  - name: codealpaca
    probability: 0.3
  - name: metamath
    probability: 0.2
```

## 一份 baseline 配方（70B 模型，2025 年中位水平）

| 数据 | 样本数 | 备注 |
|---|---|---|
| UltraChat (filtered) | 100k | 通用 chat |
| ShareGPT (cleaned) | 30k | 真实 user 分布 |
| MetaMathQA | 50k | 数学推理 |
| CodeAlpaca-20k | 20k | 代码 |
| Self-generated safety | 5k | 拒答 + 安全 |
| **合计** | **205k** | 训 3 epoch ≈ 600k steps |

LR=5e-6, batch=4M tokens, warmup 3%, cosine to 10% peak。

## 延伸阅读

- 论文：Zhou et al., *LIMA: Less Is More for Alignment*, 2023
- 论文：Xu et al., *WizardLM: Empowering Large Language Models to Follow Complex Instructions*, 2023
- 论文：Lambert et al., *Tülu 3 Technical Report*, 2024（最详尽的公开 SFT 配方）
- 工具：`datatrove` (HuggingFace)，工业级数据流水线框架
- 工具：`fasttext-langdetect`，语言识别
