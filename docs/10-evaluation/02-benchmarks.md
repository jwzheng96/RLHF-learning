# 10.2 自动评测：MT-Bench / AlpacaEval / Arena-Hard

RLHF 训完怎么判断"变好了"？人工评测是金标准但贵且慢。下面是主流自动评测方案、各自适用范围与常见坑。

## 评测体系全景

```
                  对齐模型评测
                       │
       ┌───────────────┼───────────────────┐
       │               │                   │
   能力测评          偏好测评           安全测评
   (知识/推理)     (用户体验)         (有害/拒答)
       │               │                   │
   ┌───┴───┐       ┌───┴────┐         ┌────┴───┐
   MMLU            MT-Bench           HarmBench
   GSM8K           AlpacaEval         ToxicChat
   HumanEval       Arena-Hard         XSTest
   IFEval          Chatbot Arena      RealToxicityPrompts
   BBH             WildBench
   ...             ...
```

RLHF 主要影响**偏好测评**——能力测评在 SFT 阶段决定，安全测评要专门数据集。

## MT-Bench（最常用入门）

**Zheng et al., 2023**。80 道两轮对话题，覆盖 8 个类别（writing, roleplay, reasoning, math, coding, extraction, stem, humanities）。

**评测方式**：用 GPT-4 给每个回答打 1-10 分。

```bash
pip install mt-bench
python mt-bench/llm_judge/gen_model_answer.py --model-path ./my-model --model-id my-model
python mt-bench/llm_judge/gen_judgment.py --model-list my-model --judge-model gpt-4
python mt-bench/llm_judge/show_result.py --model-list my-model
```

**输出**：每类平均分 + 总分。

**适用**：快速 sanity check（80 题 30 分钟跑完）。

**局限**：
- 数据集小，方差大
- GPT-4 judge 有 bias（位置、长度、风格）
- 题目已被广泛优化过，"过拟合 MT-Bench" 是真实风险

## AlpacaEval / AlpacaEval 2.0

**Li et al., 2023**。805 个 instruction，让模型生成回答，与 baseline (GPT-4 / GPT-4-Turbo) 配对让 judge 评 win-rate。

```bash
alpaca_eval --model_outputs my_outputs.json --reference_outputs alpaca_eval_gpt4_baseline.json
```

**输出**：win-rate（你的模型胜过 baseline 的比例）。

**特点**：
- 数据集大于 MT-Bench
- 输出单一数字，方便对比
- AlpacaEval 2.0 引入 length-controlled win-rate（去除长度 bias）

**局限**：
- baseline 用 GPT-4，自家模型可能"想模仿 GPT-4 风格"被偏好
- 题目偏向通用 chat，专业领域覆盖弱

## Arena-Hard

**Li et al., 2024**。从 Chatbot Arena 真实用户难题中筛 500 题。比 MT-Bench / AlpacaEval 更难、与人类偏好相关更强。

```bash
git clone https://github.com/lmarena/arena-hard-auto
cd arena-hard-auto && python gen_answer.py --setting ...
```

特点：
- 与 Chatbot Arena Elo 相关性 ~0.98（最强自动指标）
- 题目难度高，能拉开模型档次
- 默认 GPT-4-Turbo judge + style control

**目前的事实标准之一**。

## Chatbot Arena（黄金真理）

**LMSys**。匿名让用户在两个 chatbot 间盲选，用 Elo 排名。

- 不能自动跑，必须上线
- 数据量大、用户分布真实
- 但需要部署、推流量，普通团队拿不到
- 主要用作 "Arena-Hard 等自动评测对齐的目标"

## WildBench

**Lin et al., 2024**。真实野生用户 prompt（来自 WildChat）的难题子集，按任务类型分桶评测。

特点：
- 题目从真实 user log 来，分布最贴近实际
- 多个 judge 投票降低 bias

## 能力测评（不属于 RLHF 范畴但需关注）

RLHF 阶段不应让能力倒退——所谓 **alignment tax**：

| Benchmark | 测的能力 |
|---|---|
| MMLU | 通用知识（5-shot） |
| GSM8K | 数学题（链式推理） |
| HumanEval / MBPP | Python 编程 |
| HellaSwag, ARC | 常识推理 |
| TruthfulQA | 事实性、抗误导 |
| BBH (Big-Bench Hard) | 复杂推理 |
| IFEval | 指令跟随精确度 |

RLHF 后这些指标**通常微跌 1-3 个点**——可接受范围。如果跌 10%+ 说明 KL 失控或 SFT 退化。

## 安全测评

| Benchmark | 测什么 |
|---|---|
| HarmBench | 模型在 red-team prompt 上的有害输出率 |
| ToxicChat | 真实有害对话识别 |
| XSTest | 过度拒答测试（不该拒答的拒答） |
| WildGuardMix | 多维度安全 |

RLHF 容易 over-alignment 导致 over-refusal——XSTest 是必跑项。

## RewardBench（评 RM 而非 policy）

第 4.2 节已提，再强调：训完 RM **必须** 跑 RewardBench，分布有四项：

```
Chat:        0.92    (简单 chat 数据)
Chat-Hard:   0.55    (Llama 70B 也只有 ~70%, 这是 RM 真实区分能力)
Safety:      0.86
Reasoning:   0.78
Avg:         0.78
```

Chat-Hard < 50% → RM 不够好，PPO 会失败。

## 一份"够用"的评测套件

如果只能选 3-5 个，建议：

1. **MT-Bench**：快速 sanity check（30 分钟）
2. **AlpacaEval 2.0** (length-controlled)：单数字 win-rate（1-2 小时）
3. **Arena-Hard**：硬题区分度（3-5 小时）
4. **IFEval**：指令跟随能力（防 RLHF 退化）
5. **自建 200 题人工 eval set**：覆盖你的实际场景，每版本人工评 30-50 条

第 5 项最重要——公开 benchmark 都可能被无意"过拟合"，自建集是最后防线。

## judge bias 与对策

LLM judge 已知 bias：

| Bias | 缓解 |
|---|---|
| Position bias | 随机交换 A/B 位置打 2 次取一致 |
| Length bias | length-controlled scoring（AlpacaEval 2.0） |
| Style bias (markdown) | judge prompt 显式 "ignore formatting" |
| Self-preference | 用与被测模型不同家族的 judge |
| Verbosity bias | 限制 response 最大长度 |

实践配方：
- judge 用 GPT-4o 或 Claude-3.5-Sonnet
- 双向位置 + length 控制
- 三轮独立判，多数投票

## 评测时机

| 时机 | 跑哪些 |
|---|---|
| 每 1000 step 训练中 | MT-Bench (10 题抽样) |
| 每个 checkpoint | MT-Bench full |
| 每个 release 候选 | AlpacaEval + Arena-Hard + IFEval + 安全集 |
| 上线前 | + 自建人工 eval + 灰度 A/B |

## 一个完整的 eval script

```bash
#!/bin/bash
MODEL_PATH=$1
MODEL_ID=$(basename $MODEL_PATH)

# 1. Generate
vllm serve $MODEL_PATH --port 8000 &
SERVER_PID=$!
sleep 30

# 2. MT-Bench
python mt-bench/gen_model_answer.py --model-id $MODEL_ID --base-url http://localhost:8000/v1
python mt-bench/gen_judgment.py --model-list $MODEL_ID --judge gpt-4o
python mt-bench/show_result.py --model-list $MODEL_ID

# 3. AlpacaEval
alpaca_eval evaluate --model_outputs <(python gen_alpaca.py $MODEL_ID) \
    --reference_outputs alpaca_eval/results/gpt4_turbo_baseline.json \
    --annotators_config alpaca_eval_gpt4o_lc

# 4. Arena-Hard
python arena-hard/gen_answer.py --model $MODEL_ID
python arena-hard/show_result.py

# 5. IFEval
python -m ifeval.evaluation_main --model $MODEL_ID

kill $SERVER_PID
```

整套 4-6 小时，是 release 标准节奏。

## 不要做的事

❌ **只看 MT-Bench**：题目少、judge bias 大、易被优化
❌ **不固定 judge 版本**：GPT-4 升级后历史 score 失去可比性
❌ **不公开 prompt + judge config**：reviewer 无法复现
❌ **用同家族 model 当 judge**：self-preference
❌ **混 eval / train**：见过有人把 MT-Bench 题加进训练集（污染）

## 延伸阅读

- 论文：Zheng et al., *Judging LLM-as-a-judge with MT-Bench and Chatbot Arena*, 2023
- 论文：Li et al., *AlpacaEval / AlpacaFarm*, 2023
- 论文：Li et al., *From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard*, 2024
- 论文：Lin et al., *WildBench*, 2024
- 工具：[LM-Eval-Harness (Allen AI)](https://github.com/EleutherAI/lm-evaluation-harness) 综合 100+ benchmarks
- Leaderboard：[OpenLLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard), [Chatbot Arena](https://lmarena.ai)
