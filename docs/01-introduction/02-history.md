# 1.2 简史：从 InstructGPT 到 GRPO

## 时间线

| 年份 | 工作 | 关键贡献 |
|---|---|---|
| 2017 | Christiano et al. (DeepMind/OpenAI) | 首次提出在 RL 控制任务（Atari、MuJoCo）里用人类偏好替代手工 reward |
| 2019 | Ziegler et al. (OpenAI) | 把 RLHF 思想搬到语言模型（GPT-2 摘要任务），奠定 KL-penalized PPO 框架 |
| 2020 | Stiennon et al. | RLHF 在摘要任务上首次显著超过 SFT，引入「Reward Model 训练 → PPO」两阶段 |
| 2022.01 | InstructGPT（Ouyang et al.） | 三阶段 SFT + RM + PPO 范式定型；指令跟随能力出现质变 |
| 2022.11 | **ChatGPT** 发布 | RLHF 出圈，全行业开始复现 |
| 2023.04 | DeepSpeed-Chat | 微软开源第一个完整的三阶段 RLHF 训练框架 |
| 2023.05 | DPO（Rafailov et al.） | 证明无需 Reward Model 即可优化同一个 RLHF 目标，工程复杂度断崖式下降 |
| 2023.07 | LLaMA-2（Meta） | 工业级 RLHF 公开实现细节：rejection sampling + PPO，引入两个 RM（helpful/harmless） |
| 2023.09 | RLAIF（Bai et al.） | 用 LLM 替代人类生成偏好标签，Constitutional AI 思想成型 |
| 2024.02 | GRPO（DeepSeekMath） | 去掉 Critic，用 group baseline 估计 advantage，显著降低 RL 阶段成本 |
| 2024.04 | KTO（Ethayarajh et al.） | 只需单边「好/坏」标签即可对齐，绕开成对偏好数据收集 |
| 2024.05 | SimPO（Meng et al.） | DPO 的 length-normalized 简化版，去 reference model |
| 2024.06 | ORPO（Hong & Lee） | SFT 与偏好优化合并为单阶段 |
| 2024.11 | Tülu-3（Allen AI） | 公开完整 post-training recipe，确立 SFT → DPO → RLVR 的新范式 |
| 2024.12 | DeepSeek-V3 / R1 | GRPO 大规模成功应用，开启 reasoning RLHF（RLVR）时代 |

## 三条演化主线

把上面的时间线拆成三条主线，更容易理解：

### 主线 1：算法简化（去掉模型）

```
PPO (4 模型: actor + ref + reward + critic)
   │
   │ 去 Critic
   ↓
GRPO (3 模型: actor + ref + reward)
   │
   │ 去 Reward (用偏好对解析)
   ↓
DPO (2 模型: actor + ref)
   │
   │ 去 Reference
   ↓
SimPO / ORPO (1 模型: actor)
```

每一步去掉一个模型，工程复杂度和显存占用都显著下降。代价是各自的假设变强，对数据质量更敏感。

### 主线 2：信号丰富化（reward 的形态变化）

```
人工写 prompt-response       (Pretrain / SFT)
    ↓
人工成对偏好 (chosen vs rejected)   (InstructGPT / DPO)
    ↓
LLM 生成偏好 + Constitutional rules  (RLAIF / CAI)
    ↓
可验证奖励 (代码执行/数学校验)        (RLVR, DeepSeek-R1)
    ↓
过程奖励 (Process Reward Model)      (Math-Shepherd, PRM800K)
```

reward signal 在从「人类主观判断」一步步变成「机器可验证的客观信号」。这是 reasoning 模型崛起的核心驱动力。

### 主线 3：基础设施成熟

```
2022: 单机多卡 + DeepSpeed ZeRO        (DeepSpeed-Chat)
2023: vLLM 分离 rollout 与训练         (TRL + vLLM, OpenRLHF v0.1)
2024: Ray 编排 + 多角色分离             (OpenRLHF, veRL HybridFlow)
2024: 异步 rollout / off-policy         (Async PPO, OpenRLHF latest)
```

基础设施每升级一层，可训规模就大一个量级。今天 70B 模型上做 PPO 已经不再是问题，瓶颈在数据与评测。

## 为什么 PPO 没死

虽然 DPO 简单很多，但 PPO 在以下场景仍然不可替代：

1. **可验证奖励（RLVR）**：reward 是代码执行结果或数学校验，无法用偏好对表达；GRPO/PPO 是必经之路。
2. **在线探索**：DPO 是离线算法，无法在训练中获得新的 response 分布；PPO 是 on-policy 的，可以做 exploration。
3. **多目标 reward**：safety + helpfulness + 风格 + ... 可以用加权 reward 表达，但用偏好对很难直接编码。
4. **极致性能**：Anthropic、OpenAI、Google 旗舰模型在最后一公里仍倾向用 PPO 系列。

PPO（第 5 章）和 DPO 系列（第 6-7 章）因此都仍是必学内容。

## 算法优先级（2026 年视角）

```
必学：  SFT → Reward Model → DPO → GRPO
选学：  PPO（理解原理，工业上视团队规模）
进阶：  Iterative DPO, RLVR, Process Reward
```

DPO 学习曲线最缓、调参最稳、出效果最快，是绝大多数团队从 PPO 切换过去的选择。GRPO 是 reasoning 时代的"新 PPO"。PPO 本身仍是理解全栈的钥匙——多数现代算法都可以看成对 PPO 某一环的简化。

## 延伸阅读

- 论文合集（按上面时间线对应）：每个名字在 arXiv 都能直接搜到。
- 综述：Kaufmann et al., *A Survey of Reinforcement Learning from Human Feedback*, 2023
- 综述：Wang et al., *Reinforcement Learning Enhanced LLMs: A Survey*, 2024
- 报告：Lambert et al., *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*, 2024（极佳的产线案例）
