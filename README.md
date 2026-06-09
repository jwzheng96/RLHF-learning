# 大模型 RLHF 全流程教程

从 SFT / Reward Model 到 PPO / DPO / GRPO，结合 TRL / OpenRLHF / DeepSpeed-Chat / veRL 源码的中文教程。

HTML 站点：打开 [`index.html`](index.html) 或本地 `python3 -m http.server` 后浏览。

## 目录

### 第 1 章 引言
- [1.1 RLHF 是什么、不是什么](docs/01-introduction/01-what-is-rlhf.md)
- [1.2 简史：从 InstructGPT 到 GRPO](docs/01-introduction/02-history.md)
- [1.3 环境与软件版本说明](docs/01-introduction/03-prerequisites.md)

### 第 2 章 基础回顾
- [2.1 LLM 训练范式速通](docs/02-foundations/01-llm-basics.md)
- [2.2 强化学习关键概念](docs/02-foundations/02-rl-basics.md)
- [2.3 分布式训练与显存模型](docs/02-foundations/03-pytorch-distributed.md)

### 第 3 章 SFT
- [3.1 SFT 的目标与损失](docs/03-sft/01-sft-theory.md)
- [3.2 指令数据的构造与清洗](docs/03-sft/02-data-prep.md)
- [3.3 代码剖析：TRL SFTTrainer](docs/03-sft/03-trl-sft-walkthrough.md)

### 第 4 章 Reward Modeling
- [4.1 偏好数据与 Bradley-Terry 模型](docs/04-reward-modeling/01-rm-theory.md)
- [4.2 偏好数据的采集与质量控制](docs/04-reward-modeling/02-preference-data.md)
- [4.3 代码剖析：TRL RewardTrainer](docs/04-reward-modeling/03-trl-rm-walkthrough.md)

### 第 5 章 PPO
- [5.1 从 Policy Gradient 到 PPO](docs/05-ppo/01-ppo-theory.md)
- [5.2 RLHF 中的 PPO：四模型架构与 KL 约束](docs/05-ppo/02-ppo-in-rlhf.md)
- [5.3 代码剖析：TRL PPOTrainer](docs/05-ppo/03-trl-ppo-walkthrough.md)
- [5.4 代码剖析：OpenRLHF Ray + vLLM 版 PPO](docs/05-ppo/04-openrlhf-ppo-walkthrough.md)

### 第 6 章 DPO
- [6.1 DPO 推导：从 RLHF 目标到分类损失](docs/06-dpo/01-dpo-derivation.md)
- [6.2 代码剖析：TRL DPOTrainer](docs/06-dpo/02-trl-dpo-walkthrough.md)

### 第 7 章 进阶方法
- [7.1 GRPO](docs/07-advanced-methods/01-grpo.md)
- [7.2 KTO](docs/07-advanced-methods/02-kto.md)
- [7.3 SimPO / ORPO / IPO](docs/07-advanced-methods/03-simpo-orpo-ipo.md)
- [7.4 RLAIF 与 Constitutional AI](docs/07-advanced-methods/04-rlaif-cai.md)

### 第 8 章 主流开源框架横评
- [8.1 TRL](docs/08-frameworks/01-trl.md)
- [8.2 OpenRLHF](docs/08-frameworks/02-openrlhf.md)
- [8.3 DeepSpeed-Chat](docs/08-frameworks/03-deepspeed-chat.md)
- [8.4 veRL](docs/08-frameworks/04-verl.md)

### 第 9 章 工程化
- [9.1 DeepSpeed ZeRO 与 FSDP](docs/09-engineering/01-distributed-training.md)
- [9.2 LoRA / QLoRA / PEFT](docs/09-engineering/02-lora-peft.md)
- [9.3 vLLM 加速 Rollout](docs/09-engineering/03-vllm-rollout.md)
- [9.4 显存与吞吐优化清单](docs/09-engineering/04-memory-optim.md)

### 第 10 章 评估
- [10.1 Reward Hacking 与对策](docs/10-evaluation/01-reward-hacking.md)
- [10.2 自动评测：MT-Bench / AlpacaEval / Arena-Hard](docs/10-evaluation/02-benchmarks.md)

### 第 11 章 工业实践
- [11.1 偏好数据流水线设计](docs/11-industry-practice/01-data-pipeline.md)
- [11.2 迭代 RLHF（Iterative DPO / Online RLHF）](docs/11-industry-practice/02-iterative-rlhf.md)
- [11.3 案例研究：LLaMA-2 / Tülu-3 / DeepSeek](docs/11-industry-practice/03-case-studies.md)

## 最小示例

| 示例 | 用途 | 显存 |
|---|---|---|
| [`examples/minimal-sft`](examples/minimal-sft/) | SFT 最小复现 | 单张 24G |
| [`examples/minimal-rm`](examples/minimal-rm/) | Reward Model 训练 | 单张 24G |
| [`examples/minimal-dpo`](examples/minimal-dpo/) | DPO + LoRA | 单张 24G |
| [`examples/minimal-ppo`](examples/minimal-ppo/) | TRL PPOTrainer | 单张 40G+ |

## 参考开源项目

- [huggingface/trl](https://github.com/huggingface/trl)
- [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)
- [microsoft/DeepSpeedExamples](https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat)
- [volcengine/verl](https://github.com/volcengine/verl)

## License

教程文本 CC-BY 4.0，示例代码 MIT。
