# 1.1 RLHF 是什么、不是什么

## 一句话定义

> **RLHF（Reinforcement Learning from Human Feedback）** 是用「人类对模型输出的偏好」作为奖励信号，对一个已经预训练好的语言模型进行进一步微调的训练范式。

它的产物不是「更聪明」的模型（智商主要在 Pretrain 阶段决定），而是**更听话、更有用、更安全**的模型。

## 为什么 Pretrain + SFT 还不够

预训练让模型学会了 **next token prediction**——即「在互联网语料分布下，下一个最可能的 token 是什么」。这有两个根本性问题：

1. **目标错位（Objective Mismatch）**：next token 不等于「对用户有帮助的回答」。模型可能完美预测下一个词，却倾向输出冗长、套话、甚至有害内容。
2. **多解性（Multi-modal output）**：对一个 prompt，存在大量"合理"的延续，但只有少数是用户真正想要的。SFT 用单一参考答案做 cross-entropy，会强迫模型在不该确定的地方变得过度确定，且无法区分「好」和「更好」。

SFT 可以缓解但不能根治这两点。RLHF 提供的是 **比较信号（comparative signal）**——告诉模型「A 比 B 好」，而不是「A 是唯一正确答案」。

> 工业实践：实际产线里 SFT 仍然是必须的第一步，因为 RLHF 优化的是「在 SFT 模型周围的小邻域内」分布。SFT 模型烂，RLHF 也救不回来。一个常见经验值：SFT 用 1-10w 条高质量指令数据，RLHF 在此基础上微调。

## RLHF 在 LLM 训练全生命周期的位置

```mermaid
flowchart LR
    A["Pretrain<br/>TB 级语料<br/>~99% 算力<br/><i>学知识</i>"] -->|next-token CE| B["SFT<br/>1w–100w 指令<br/>~0.5% 算力<br/><i>学指令格式</i>"]
    B -->|偏好对 / 奖励| C["Alignment<br/>RLHF · DPO · GRPO ...<br/>~0.5% 算力<br/><i>学人类偏好</i>"]
    classDef step fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    class A,B,C step
```

算力占比上，RLHF 远小于预训练，但对最终用户体验的影响极大——这是 ChatGPT 出现后业界突然把 alignment 当成核心竞争力的原因。

## RLHF 的标准三阶段（InstructGPT 范式）

```mermaid
flowchart TB
    subgraph S1[" Stage 1 · SFT "]
        B1["Base Model"] -->|cross-entropy<br/>指令数据| S1out["π_SFT"]
    end

    subgraph S2[" Stage 2 · Reward Model "]
        S1out -.复用为初始化.-> RM["Reward Model r_φ"]
        Pref["偏好对<br/>(prompt, chosen, rejected)"] -->|Bradley-Terry loss| RM
    end

    subgraph S3[" Stage 3 · PPO "]
        S1out -.冻结.-> Ref["π_ref"]
        S1out --> P["Policy π_θ"]
        P -->|rollout 采样| Y["response y"]
        Y -->|RM 打分| RM2["r_φ (frozen)"]
        RM2 -->|reward| GAE["GAE / Advantage"]
        Ref -->|KL penalty| GAE
        V["Value V_ψ"] -->|baseline| GAE
        GAE -->|PPO clip + value loss| P
    end

    classDef m fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    class B1,S1out,RM,RM2,Ref,P,Y,V,GAE,Pref m
```

四个模型同时存在：
- **Policy π_θ**：被训练的对象，从 SFT 初始化。
- **Reference π_ref**：SFT 模型的冻结副本，用于计算 KL 约束。
- **Reward r_φ**：Stage 2 训出来的，给完整 response 打分。
- **Value V_ψ**：PPO 的 critic，估计 token-level value，通常从 Reward Model 初始化。

> 工业实践：四模型同框是 PPO RLHF 显存爆炸的根源。**为什么 DPO/GRPO 流行**？就是因为它们消掉了其中一两个模型。这是后面第 6、7 章会反复出现的主线。

## RLHF 不是什么

为了避免被「RLHF 是万能药」的过度宣传误导：

- ❌ RLHF **不会**给模型注入新知识。模型答错事实题，RLHF 救不了，要回去做 SFT 或 RAG。
- ❌ RLHF **不能**任意改变模型行为。它只能把概率从 SFT 模型的一种合理输出，挪到另一种合理输出。SFT 阶段没见过的能力，PPO 学不出来。
- ❌ RLHF **不只是** PPO。今天的产线里，DPO / GRPO / KTO / RLAIF 是同等重要的选项，PPO 反而因为成本最高而在缩减。
- ❌ Reward Model **不是**人类偏好的真理。它只是一个可能被 hacked 的代理目标，详见 [10.1 Reward Hacking](../10-evaluation/01-reward-hacking.md)。

## 一个最小心智模型

一句话总结：

> **RLHF = 用一个学到的 reward function r_φ，约束在原 SFT policy 的 KL 邻域内做策略优化。**

这句话对应的目标函数：

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim D,\; y \sim \pi_\theta(\cdot|x)} \bigl[ r_\phi(x, y) \bigr] - \beta \cdot \mathrm{KL}\bigl[\pi_\theta(\cdot|x) \,\|\, \pi_{\mathrm{ref}}(\cdot|x)\bigr]
$$

后面几乎所有算法——PPO、DPO、GRPO——都是在解这个同一个目标，只是解法不同。第 6.1 节会用代数证明 DPO 和 RLHF 解的是同一个 $\pi^*$。

## 延伸阅读

- 论文：Ouyang et al., *Training language models to follow instructions with human feedback*, 2022（InstructGPT 原文）
- 论文：Christiano et al., *Deep reinforcement learning from human preferences*, 2017（RLHF 早期工作）
- 综述：Kaufmann et al., *A Survey of Reinforcement Learning from Human Feedback*, 2023
- 博客：Lambert et al., *Illustrating Reinforcement Learning from Human Feedback*, HuggingFace Blog, 2022
