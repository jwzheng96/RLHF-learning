# 11.3 案例研究：从 LLaMA-2 / DeepSeek-V3 / Tülu-3 看产线选型

不同团队、不同目标，RLHF 选型迥异。本节通过三个公开技术报告，看真实产线长什么样。

## 案例一：LLaMA-2 / LLaMA-2-Chat（Meta, 2023）

**模型规模**：7B / 13B / 70B

**对齐方法**：**Rejection Sampling + PPO** 三阶段

### 数据

- 27,540 条精筛 SFT 数据（小但极高质量）
- 1,418,091 条偏好对（含 Meta 自产 + 公开）
- 偏好分 helpful 和 harmless 两套

### 训练流程

```
Stage 1: SFT
  Llama-2 (base, pretrain) + 27k 精筛数据
  → Llama-2-Chat v1

Stage 2: 训两个 reward model
  RM_helpful  on helpful 偏好对
  RM_harmless on harmless 偏好对
  → 推理时 max(RM_h, RM_s) 或 加权

Stage 3: 五轮迭代
  for round in 1..5:
    1. Rejection Sampling:
       用当前 policy 在 prompt 上生成 K=5-10 个 response
       用 RM 挑最好的作为新 SFT 数据
       SFT 微调
    2. PPO 一轮（最后两轮加）
    3. Eval + 决定是否进入下一轮
```

**关键创新**：
- **Rejection Sampling fine-tuning (RSF)**：用 RM 挑出 best-of-N，作为新 SFT 数据。前几轮纯 RSF，后期才加 PPO。
- **多 RM 加权**：两个 RM 分别捕获 helpful / harmless，组合时按 prompt 类型自适应权重
- **Margin term**：BT loss 里加 margin（4.1 节提到的）

### 显存与资源

70B 模型 RLHF 在 Meta 内部用 64-128 卡 A100，每轮训 1-3 天。

### 教训

- "不是越多 PPO 越好"：纯 PPO 不如 RSF+PPO 混合
- helpful 与 harmless 必须分开 RM，合一个反而互相干扰
- 5 轮迭代是 sweet spot，再多 reward hacking

## 案例二：Tülu-3（Allen AI, 2024）

**模型规模**：8B / 70B（基于 LLaMA-3 / 3.1）

**对齐方法**：**SFT → DPO → RLVR**

最完整公开的 post-training recipe，所有数据、代码、checkpoint 都开源。

### 数据

- SFT: 939k 条精选数据（含数学、代码、安全、通用）
- DPO: 271k 偏好对（含合成 + UltraFeedback + 自产）
- RLVR: 30k 数学/代码可验证 prompt

### 训练流程

```
Stage 1: SFT
  Llama-3.1-8B-base + 939k 多源数据
  → Tülu-3-SFT

Stage 2: DPO (多轮迭代)
  for round in 1..3:
    用当前 model 生成 response → 与 GPT-4 标准答案配偏好
    DPO 训
  → Tülu-3-DPO

Stage 3: RLVR (Reinforcement Learning with Verifiable Rewards)
  用 GRPO 在数学/代码题上训
  reward = 答案是否正确（规则验证）
  → Tülu-3-Final
```

**关键创新**：

1. **完全用 DPO 替代 PPO**：8B 全 DPO 路径在多数 benchmark 与 PPO 持平
2. **RLVR**：数学/代码用规则 reward 而非 RM，避免 RM 学不会的领域
3. **持久 schedule**：每个 stage 都跑 cosine LR + 多个 epoch
4. **完全可复现**：所有 prompt / response / judge prompt 公开

### 资源

- 8B 模型在 8× H100 上跑完整 recipe 约 1-2 周
- 70B 在 32-64 卡 H100 上约 2-4 周

### 教训

- 大多数任务 DPO 已经够，PPO 性价比低
- 但**可验证 reward 任务**（数学/代码）必须用 RL，GRPO 是当下 best practice
- SFT 数据量比想象的重要——Tülu-3 SFT 用了近 1M 条

## 案例三：DeepSeek-V3 / R1（DeepSeek, 2024-2025）

**模型规模**：V3 是 671B MoE（37B active），R1 同架构 reasoning 版

**对齐方法**：**SFT → GRPO（大规模 RLVR）**

### 数据

V3：1.5M SFT + 偏好对（具体数字未公开）
R1：基础同 V3，加大量数学/代码 RL prompt（10w+）

### 训练流程

```
Stage 1: SFT
  DeepSeek-V3-base + 1.5M 多源数据
  
Stage 2: Reward Model 训练
  (V3) 两个 RM: helpful + safety
  (R1) 规则 reward 为主，少量 RM

Stage 3: GRPO
  V3: GRPO 用混合 reward (RM + 规则)
  R1: 几乎纯规则 reward 的 GRPO，超大规模 rollout
```

**关键创新**：

1. **GRPO 替代 PPO**：去 critic，省一半训练显存
2. **极大 group size**：每 prompt 采 16-64 个 response，强 baseline
3. **超长 rollout**：reasoning 时 response 长 8k-32k token
4. **Pure RL 路径 (R1-Zero)**：跳过 SFT 直接 GRPO，证明 reasoning 能从 RL 自发涌现

### 资源

V3 alignment 阶段约 5k H800 GPU-days（来自论文）。R1 同量级。

### 教训

- GRPO 对 reasoning 任务是 game-changer
- 大 G 的探索能力压倒 PPO 的 sample efficiency
- 可验证 reward >>> RM-based reward（在可验证任务上）

## 三家对比

| 维度 | LLaMA-2 (2023) | Tülu-3 (2024) | DeepSeek-V3/R1 (2024-25) |
|---|---|---|---|
| 主算法 | RSF + PPO | DPO + RLVR (GRPO) | 主要 GRPO |
| RM | 双 RM (helpful/harmless) | 训了但 DPO 没用 | 部分用 |
| 可验证奖励 | 无 | 数学/代码 | 大规模 |
| 迭代轮次 | 5 | 3-5 | 多次（具体未公开） |
| 开源程度 | 模型 + 论文 | 全开源 | 模型 + 论文 |
| 主体 model size | 7B-70B | 8B / 70B | 671B MoE |
| Framework | 自研 | TRL + open-instruct | 自研 |

## 趋势观察（2023 → 2025）

1. **PPO 份额下降，DPO/GRPO 上升**：算法简化是大势所趋
2. **RM 重要性下降，可验证 reward 上升**：RM 是 noisy proxy，能不用就不用
3. **Iterative 成为标配**：单次训完已是历史
4. **数据量上升**：SFT 从 27k（LLaMA-2）→ 939k（Tülu-3）→ M+ 级
5. **Reasoning 成为新焦点**：reward 设计、long CoT、process RM 是新前沿

## 给不同团队的选型建议

### 创业/小团队（< 10 人, 预算 < $50k）

**路径**：SFT → DPO（一轮）

工具：TRL + accelerate + LoRA

模型：7B 以下，用开源 instruct 起步

时间：2-4 周

### 中型团队（20-50 人，自有 GPU 集群）

**路径**：SFT → 多轮 iterative DPO（+ RLVR 如果有可验证任务）

工具：TRL（SFT/DPO）+ OpenRLHF（PPO/GRPO）

模型：7B-30B

时间：2-3 个月每轮

### 大型团队（100+ 人，旗舰模型）

**路径**：完整 SFT → RM → 多轮 PPO/GRPO + iterative RM + RLVR

工具：veRL 或自研 + Megatron

模型：70B+

时间：6-12 个月

## 几个常被忽视的产线现实

1. **数据 > 算法**：80% 时间应在数据上，不在调参
2. **评测 > 训练**：训之前先定 eval 集，没 eval 集别开始
3. **小规模快速迭代**：先在 1B 跑通流程，再 scale 到 70B
4. **基础设施先行**：W&B、checkpoint 管理、eval 自动化要在第一轮训之前就建好
5. **safety 不是最后才做**：从第一轮就有 safety 数据，否则 retrofit 极难

## 一份"如果今天从零开始" 的推荐路径

```
Week 1-2:    定 eval set (200-500 题, 含 5-10 类任务)
             选 base model (Llama / Qwen / Mistral)
             跑通 SFT + DPO pipeline (用公开数据 in TRL)

Week 3-4:    自建 SFT 数据 (10k 高质量起步)
             自建偏好数据 (5k 起步)
             第一轮训练 + eval

Week 5-8:    数据扩展（50k SFT + 30k pref）
             第二轮训练
             A/B vs 第一轮

Week 9-12:   引入 iterative
             考虑 GRPO (如果有 reasoning 任务)
             生产灰度发布

Month 4-6:   生产数据飞轮跑起来
             每月一轮迭代
             安全/合规审查到位

Month 6+:    持续迭代
             考虑加 process RM、long CoT 等高级技术
```

## 附：一份初学者从零到一的全流程命令清单

下面是把本教程所有章节串成一条「初学者复现」命令链（单机 24-40G 卡，2 天可全部跑完）：

```bash
# 0) 环境
uv venv .venv --python 3.10 && source .venv/bin/activate
uv pip install torch==2.4.0 transformers==4.46 trl==0.12 datasets==3.0 \
               accelerate==1.0 peft==0.13 bitsandbytes==0.44 wandb
uv pip install flash-attn==2.6.3 --no-build-isolation
uv pip install vllm==0.6.3 rewardbench

# 1) SFT (30-60 min)
python examples/minimal-sft/train.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --max_samples 3000 --epochs 2 \
    --batch_size 4 --grad_accum 8 --lr 2e-5 --flash_attn
# → ./out-sft

# 2) Reward Model (30-60 min)
python examples/minimal-rm/train.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --max_samples 10000 \
    --batch_size 4 --grad_accum 8 --lr 5e-6 --flash_attn
# → ./out-rm

# 3) Reward Bench 验证
rewardbench --model ./out-rm --batch_size 4
# 期望 Chat ≥ 0.85, Chat-Hard ≥ 0.40

# 4) DPO + LoRA (40-60 min)
python examples/minimal-dpo/train.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --max_samples 5000 --beta 0.1 --lr 5e-7 \
    --batch_size 2 --grad_accum 8
# → ./out-dpo

# 5) (可选) PPO (1-3 h, 需要 40G)
python examples/minimal-ppo/train.py \
    --policy_path ./out-sft \
    --reward_path ./out-rm \
    --max_samples 256 --batch_size 16 --mini_batch_size 2 \
    --lr 1e-6 --kl_coef 0.05
# → ./out-ppo

# 6) MT-Bench / AlpacaEval 评测
# 见 docs/10-evaluation/02-benchmarks.md
```

每一步走完都建议**人工 spot-check 5-10 个回答**，确认风格、长度、停止正常，再进入下一步。

## 一张图回顾全教程

```mermaid
flowchart LR
    Pre["Pretrained Base<br/>Qwen2.5-0.5B"] -->|Ch.3 SFT<br/>UltraChat 3k| SFT["π_SFT"]
    SFT -->|Ch.4 RM<br/>UltraFeedback 10k| RM["r_φ (RewardBench ≥ 0.6)"]
    SFT -->|Ch.6 DPO<br/>UltraFeedback 5k| DPO["π_DPO"]
    SFT --> PPO0["π_θ init"]
    RM -->|Ch.5 PPO 256 prompts| PPO["π_PPO"]
    PPO0 --> PPO
    DPO -->|Ch.10 评估<br/>MT-Bench / Arena-Hard| Eval["✅ 可上线"]
    PPO -->|同| Eval
    Eval -->|Ch.11 飞轮<br/>真实流量反馈| RM
    classDef m fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    class Pre,SFT,RM,DPO,PPO,PPO0,Eval m
```

## 延伸阅读

- 报告：Touvron et al., *Llama 2: Open Foundation and Fine-Tuned Chat Models*, 2023
- 报告：Lambert et al., *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*, 2024
- 报告：DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024
- 报告：DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL*, 2025
- 开源：[allenai/open-instruct](https://github.com/allenai/open-instruct)（Tülu-3 完整 recipe）
- 开源：[meta-llama/llama](https://github.com/meta-llama/llama)（LLaMA 模型与训练框架）
