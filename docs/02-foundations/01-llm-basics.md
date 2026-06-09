# 2.1 LLM 训练范式速通（Pretrain / SFT / Alignment）

LLM 训练三阶段：Pretrain → SFT → Alignment。RLHF 只是 Alignment 阶段的一类方法，与前两阶段的目标和负责的能力完全不同。

## 阶段 1：Pretrain（预训练）

**目标函数**：next token prediction（也叫 causal language modeling）。

$$
\mathcal{L}_{\text{pretrain}}(\theta)
= -\mathbb{E}_{x \sim \mathcal{D}_{\text{pt}}}
\left[
  \sum_{t=1}^{T}
  \log \pi_\theta\!\left(x_t \mid x_{1:t-1}\right)
\right]
$$

其中 $x=(x_1,\dots,x_T)$ 是一段 token 序列，$x_{1:t-1}$ 表示当前位置之前的所有 token。实现里通常按 token 数取平均：

$$
\mathcal{L}_{\text{pretrain}}(\theta)
= -\frac{1}{\sum_{i=1}^{N} T_i}
\sum_{i=1}^{N}
\sum_{t=1}^{T_i}
\log \pi_\theta\!\left(x_t^{(i)} \mid x_{1:t-1}^{(i)}\right)
$$

**数据**：互联网爬取 + 书籍 + 代码 + 多语言混合，量级 1–15T tokens（2025 年水平）。

**关键工程量**：

- 数据去重、质量过滤、毒性过滤
- Tokenizer 设计（BPE / SentencePiece）
- 3D 并行（DP × TP × PP），梯度 checkpoint
- 混合精度（BF16）+ 优化器状态分片（ZeRO）

**产物**：base model（如 `Llama-3.1-8B`, `Qwen2.5-0.5B`），它会"接龙"但**不会听指令**。输入 "Translate to French: Hello"，它可能续写更多英语句子，而不是输出法语翻译。

## 阶段 2：SFT（监督微调）

**目标函数**：仍然是 cross-entropy，但只在 response 部分算 loss。

$$
\mathcal{L}_{\text{SFT}}(\theta)
= -\mathbb{E}_{(x,y) \sim \mathcal{D}_{\text{sft}}}
\left[
  \sum_{t=1}^{|y|}
  \log \pi_\theta\!\left(y_t \mid x, y_{1:t-1}\right)
\right]
$$

写成 chat template 后的单序列形式，就是给每个 token 加一个 mask：

$$
\mathcal{L}_{\text{SFT}}(\theta)
= -\sum_{t=1}^{T}
m_t \log \pi_\theta\!\left(z_t \mid z_{1:t-1}\right),
\qquad
m_t =
\begin{cases}
1, & z_t \in \text{assistant response}, \\
0, & z_t \in \text{system/user prompt}.
\end{cases}
$$

**数据**：人工编写或精筛的指令-回答对，量级 1w – 100w 条。代表数据集：

- `OpenAssistant/oasst1`
- `HuggingFaceH4/ultrachat_200k`
- `meta-math/MetaMathQA`（数学）
- `bigcode/the-stack`（代码）

**关键设计点**：

- **Chat template**：把多轮对话拼成单一 token 序列，区分 system / user / assistant 角色。
- **Loss masking**：user 部分不计入 loss，只算 assistant 输出。
- **Packing**：把多条短样本拼到一条 sample 里以减少 padding 浪费（详见第 3.3 节）。

**产物**：SFT model（如 `Llama-3.1-8B-Instruct`），能跟随指令但风格、安全性、有用性都还不稳定。

## 阶段 3：Alignment（对齐）

**目标**：让模型输出**更符合人类偏好**——更有用（Helpful）、更诚实（Honest）、更无害（Harmless），俗称 HHH。

**方法谱系**：

```mermaid
flowchart TB
    A["Alignment"] --> B["Preference-based<br/>人类 / AI 偏好"]
    A --> C["Verifiable-reward<br/>代码 / 数学可验证"]
    B --> B1["PPO"]
    B --> B2["DPO / KTO / SimPO / ORPO ..."]
    C --> C1["RLVR (GRPO)"]
    C --> C2["Process RM"]
    classDef m fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    class A,B,C,B1,B2,C1,C2 m
```

3-7 章覆盖左边所有分支，第 7 章 GRPO + 第 11 章 RLVR 触及右边。

偏好型 RLHF 通常先训练 reward model。对一条 prompt $x$，人类偏好的回答记为 $y_w$，较差回答记为 $y_l$，Bradley-Terry 损失为：

$$
\mathcal{L}_{\text{RM}}(\phi)
= -\mathbb{E}_{(x,y_w,y_l) \sim \mathcal{D}_{\text{pref}}}
\left[
  \log \sigma\!\left(
    r_\phi(x,y_w) - r_\phi(x,y_l)
  \right)
\right]
$$

PPO 类 RLHF 再用 reward model 分数优化 policy，同时用 reference model 做 KL 约束：

$$
\max_\theta\;
\mathbb{E}_{x \sim \mathcal{D},\; y \sim \pi_\theta(\cdot \mid x)}
\left[
  r_\phi(x,y)
  - \beta
  \sum_{t=1}^{|y|}
  \log
  \frac{
    \pi_\theta\!\left(y_t \mid x, y_{1:t-1}\right)
  }{
    \pi_{\text{ref}}\!\left(y_t \mid x, y_{1:t-1}\right)
  }
\right]
$$

DPO 则绕过显式 reward model，直接在偏好对上优化 policy 与 reference 的相对 log-prob 差：

$$
\mathcal{L}_{\text{DPO}}(\theta)
= -\mathbb{E}_{(x,y_w,y_l) \sim \mathcal{D}_{\text{pref}}}
\left[
  \log \sigma\!\left(
    \beta
    \left[
      \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}
      -
      \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
    \right]
  \right)
\right]
$$

其中序列 log-prob 展开为：

$$
\log \pi_\theta(y \mid x)
= \sum_{t=1}^{|y|}
\log \pi_\theta\!\left(y_t \mid x, y_{1:t-1}\right)
$$

**特征**：

- 数据量小（几千到几十万偏好对）
- 算力开销低于 Pretrain 两个数量级
- 但对最终用户体验的影响 **远大于** Pretrain 算力增量

## 三阶段对比表

| 维度 | Pretrain | SFT | Alignment |
|---|---|---|---|
| 监督信号 | 自监督（next token） | 监督（参考答案） | 比较（偏好对）或 reward |
| 数据量 | 1–15T tokens | 1w–100w 样本 | 1k–50w 偏好对 |
| 算力占比 | ~99% | ~0.5% | ~0.5% |
| 主要能力来源 | 知识、语法、推理 | 指令格式 | HHH、风格、安全 |
| 模型大小变化 | 决定智商上限 | 通常不变 | 通常不变 |
| 典型时长（70B 模型） | 数月 | 1–7 天 | 1–14 天 |

## Loss masking：SFT 的关键细节

很多人第一次看 SFT 代码会困惑：明明是 next token prediction，为什么和 Pretrain 不一样？

答案：**SFT 只在 assistant 的 token 上计算 loss**，user 与 system 部分被 mask 掉。

```python
# 简化示意（真实实现在 TRL DataCollatorForCompletionOnlyLM）
input_ids   = [<|system|>] + sys + [<|user|>] + usr + [<|assistant|>] + asn + [<|eos|>]
labels      = [-100]*len(sys+usr_prefix) + [<|assistant|>] + asn + [<|eos|>]
#              ^^^^^^^^^^^^^^^^^^^^^^^^^   user 部分 mask 成 -100，不算 loss
```

PyTorch `CrossEntropyLoss(ignore_index=-100)` 自动忽略 -100 位置。这是 SFT 与 Pretrain 在代码层面的唯一区别。

> 工业实践：如果你忘了 mask user 部分，模型会"学会预测用户在问什么"，在多轮对话场景会出现严重的 hallucination——它会替用户编下一句问话。这是新手最常见的 bug。

## Chat template：被低估的工程细节

不同模型家族用不同的对话模板。同一份数据，用错模板，效果可以差 30%。

LLaMA-3.1 模板：
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is 2+2?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

4<|eot_id|>
```

Qwen2.5 模板：
```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
4<|im_end|>
```

`transformers` 自带：

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
msgs = [{"role":"user","content":"hi"}]
print(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
```

> 工业实践：RLHF 阶段，**Policy / Reference / Reward 三个模型必须用同一个 chat template**。否则 KL 散度计算时，token 序列不对齐，会得到无意义的惩罚。如果换了 base model，整套 prompt 渲染逻辑都要重做。

## 为什么 RLHF 必须在 SFT 之后

理论上，从 base model 直接做 RLHF 是可以的（早期 OpenAI summarization 工作就是这样）。但实践上不推荐，原因有三：

1. **采样质量**：base model 不会跟随指令，rollout 出来的样本大都跑题，reward model 根本没法打分。
2. **KL 锚点**：RLHF 的 KL penalty 把 policy 拉向 reference。reference 是 base model 的话，policy 会被拉向"互联网风格"而非"助手风格"。
3. **数据效率**：base → SFT → RLHF 等于先在大数据上用便宜的 cross-entropy 学到了 80% 行为，RLHF 只需调整最后 20%；跳过 SFT，等于让 RL 算法去学全部，样本效率极低。

## 延伸阅读

- 论文：Brown et al., *Language Models are Few-Shot Learners*, 2020（GPT-3，Pretrain 范式确立）
- 论文：Wei et al., *Finetuned Language Models Are Zero-Shot Learners*, 2021（FLAN，SFT 范式确立）
- 报告：Lambert et al., *Tülu 3 Technical Report*, 2024（最佳的 SFT→DPO→RLVR 全流程公开实现）
- 代码：`transformers/src/transformers/tokenization_utils_base.py` 中的 `apply_chat_template`
