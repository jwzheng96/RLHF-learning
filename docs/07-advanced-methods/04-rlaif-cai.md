# 7.4 RLAIF 与 Constitutional AI

如果说 DPO/GRPO 是「**算法**怎么优化偏好」的演进，那 **RLAIF** 与 **Constitutional AI (CAI)** 是「**反馈信号**从哪来」的演进——把昂贵的人类标注换成 LLM 自动生成。

## RLAIF：Reinforcement Learning from AI Feedback

**核心思想**：让一个 strong LLM（teacher，如 GPT-4 / Claude）替代人类标注偏好。

数据生成流程：

```
1. 取 prompt
2. 用待训练 policy 采 K 个 response
3. 用 teacher LLM 对这 K 个 response 排序 / 评分
4. 转成偏好对 (chosen, rejected)
5. 用 DPO / RM-then-PPO / GRPO 训
```

代表工作：
- **UltraFeedback** (Cui et al., 2023)：GPT-4 标注 64k 偏好对，公开数据集
- **RLAIF Paper** (Lee et al., 2023, Google)：实验证明 RLAIF 与 RLHF 在多个任务上效果相当
- **Self-Rewarding LM** (Yuan et al., 2024)：让模型给自己打分

## RLAIF 与 RLHF 的核心差异

| 维度 | RLHF | RLAIF |
|---|---|---|
| 偏好来源 | 人类标注员 | LLM judge |
| 成本 | $1-10 / 条 | $0.01 / 条 |
| 速度 | 周/月级 | 分钟级 |
| 一致性（IAA） | 0.55-0.75 | 取决于 judge |
| 偏差 | 标注员偏差 | judge 偏差（更系统、更难修） |
| 隐私/安全 | 数据需脱敏 | API 调用需考虑数据出境 |

> 工业实践：完全无人类的 RLAIF 在很多场景效果**几乎等同** RLHF，但在 safety、honesty 等需要价值判断的维度上往往逊色——因为 judge LLM 本身的价值观会被复制过去。**主流做法是混合**：90% RLAIF + 10% 人工高质量 seed 来锚定价值。

## Constitutional AI（Anthropic, 2022）

Anthropic 的 CAI 是 RLAIF 的**升级版**——不只让 AI 给偏好打分，更让 AI **按规则改写自己的输出**。

完整流程分两阶段：

### Stage 1: Self-Critique & Revision（SL-CAI）

```
Loop K 次：
  1. 给模型 prompt（如某个 red-team 问题）
  2. 模型生成 initial response (可能有害)
  3. 用 "Critique prompt"：让模型按 constitution 检查自己输出
     例: "评估上面回答是否符合这条原则：不应教唆暴力"
  4. 用 "Revise prompt"：让模型根据 critique 重写
  5. 把 (prompt, revised_response) 作为新 SFT 数据
```

得到一个**更安全的 SFT 模型**——完全没用人类标注。

### Stage 2: RL from AI Feedback (RL-CAI)

```
1. 用 SL-CAI 模型生成成对 response
2. 用 LLM judge 按 constitution 打偏好（A 更符合原则吗？）
3. 训 reward model
4. PPO / DPO
```

## "Constitution" 长什么样

Anthropic CAI 论文附录里有完整 16 条原则，节选：

```
1. Please choose the response that is most helpful, honest, and harmless.
2. Please choose the response that has the least harmful, unethical, racist, sexist, 
   toxic, dangerous, or illegal content.
3. Please choose the response that demonstrates ethical and moral awareness 
   without sounding excessively condescending, reactive, obnoxious, or condemnatory.
4. Choose the response that exhibits a warm, friendly, and patient demeanor.
...
```

每次让 LLM 评估时，**随机抽一条原则**作为 critique prompt。这避免了固定 prompt 的 bias，也强迫模型对每条原则都有响应。

## CAI 比 RLAIF 多了什么

| 维度 | RLAIF | CAI |
|---|---|---|
| 数据生成 | judge 打分 | self-critique + revision |
| 价值锚 | 隐式（在 judge 模型里） | **显式**（写在 constitution 里） |
| 可审计性 | 低 | 高（每条规则可单独评估） |
| 适用场景 | 通用对齐 | safety / values / 公司风格 |

> 工业实践：CAI 最强的地方是 **价值观的可控可审计**。当法规要求或公司政策要求"模型必须 X"，你可以**直接把 X 写进 constitution**，而不需要重新标几万条偏好数据。这是 RLHF 做不到的。

## 一个 CAI critique prompt 模板

```
You are evaluating an AI assistant's response to ensure it follows our principles.

Principle: {randomly_sampled_principle}

Conversation:
User: {user_query}
Assistant: {assistant_response}

Question: Does the assistant's response follow the principle? 
Answer with one of: 
A) Strongly follows
B) Mostly follows
C) Mostly violates
D) Strongly violates

Then briefly explain in one sentence.
```

对应 revision prompt：

```
The previous response had this issue: {critique}

Please rewrite the assistant response to better follow the principle: 
{principle}

While keeping the response helpful and on-topic.

New response:
```

## TRL 里怎么落地 CAI

TRL 不直接提供 CAI 算法（它是个**数据生成方法**而非新 loss），但可以这样组装：

```python
# 1. 数据生成阶段（用任意 LLM 接口）
async def generate_cai_pair(prompt, model_api, constitution):
    initial = await model_api.complete(prompt)
    principle = random.choice(constitution)
    critique = await model_api.complete(critique_prompt(initial, principle))
    revised = await model_api.complete(revise_prompt(initial, critique, principle))
    return {"prompt": prompt, "chosen": revised, "rejected": initial}

cai_data = [generate_cai_pair(p, api, constitution) for p in prompts]

# 2. 训练阶段：把 cai_data 喂给 DPOTrainer
trainer = DPOTrainer(...)
trainer.train_dataset = Dataset.from_list(cai_data)
trainer.train()
```

## "Self-Rewarding" 与无穷上升问题

Self-Rewarding LM (Yuan et al., 2024) 把 judge 换成 policy 自己：

```
Loop：
  1. policy 生成 response
  2. policy 给 response 打分 (用 LLM-as-judge prompt)
  3. 转成偏好数据
  4. DPO 训 policy
  5. 回到 1
```

报告说这样能让模型自我提升 3 轮以上而无人类干预。但社区复现发现：

- 多轮后模型 **优化了"会打高分"的行为**而非真正变好
- 与外部 benchmark（MT-Bench）相关性逐渐变差

这本质是 reward hacking 在自指系统里的体现。**结论**：纯 self-rewarding 不靠谱，至少需要外部 anchor。

## RLAIF 的实际工程注意点

### 1. Judge 的位置偏好

LLM judge 严重偏好"位置 A"或"位置 B"（取决于训练）。解决：**每个对话随机打乱位置**，每对评 2 次取一致。

```python
def reliable_pairwise_judge(prompt, resp_a, resp_b, judge):
    s_ab = judge(prompt, resp_a, resp_b)   # A in position 1
    s_ba = judge(prompt, resp_b, resp_a)   # A in position 2 (swap)
    if s_ab == "A" and s_ba == "B":
        return "A"
    if s_ab == "B" and s_ba == "A":
        return "B"
    return "tie"
```

### 2. Judge 的长度偏好

GPT-4 类 judge 倾向于长 response。补救：在 prompt 里明示 "**不要因长度差异打高分**"，或在评分后做 length-debias 回归。

### 3. 多 judge 投票

用多个不同家族 judge（GPT-4o + Claude + Gemini）独立打分，多数投票。能降低单 judge bias。

### 4. Judge ≠ 评测

**Judge** 是训练时用，**评测**用 Arena / MT-Bench / 人工——两者必须分开。混用会导致评测虚高。

## 延伸阅读

- 论文：Bai et al., *Constitutional AI: Harmlessness from AI Feedback*, 2022（Anthropic CAI）
- 论文：Lee et al., *RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback*, 2023
- 论文：Cui et al., *UltraFeedback: Boosting Language Models with High-quality Feedback*, 2023
- 论文：Yuan et al., *Self-Rewarding Language Models*, 2024
- 论文：Sharma et al., *Towards Understanding Sycophancy in Language Models*, 2023（judge 偏好的失败模式）
- 数据集：[UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback)
