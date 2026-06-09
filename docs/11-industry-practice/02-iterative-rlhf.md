# 11.2 迭代 RLHF（Iterative DPO / Online RLHF）

「**RLHF 一次训完**」是论文 setting。**真实产线是连续迭代**。下面是 iterative DPO / online RLHF 的设计模式。

## 为什么需要迭代

DPO 是 **off-policy**——数据固定，policy 越训越偏离数据分布，**reference 模型的偏好不一定反映 policy 当下的失败模式**。

类似地，PPO 的 RM 在 SFT 分布上训，policy 训远了 RM 也不可靠（reward hacking 根源）。

**Iterative RLHF** 的核心思想：

```
while not converged:
    1. 用当前 policy 采样新 response
    2. 标注新偏好对
    3. （可选）更新 RM
    4. 用新数据训 policy 一轮
    5. 评估，如果改进则推广为新 policy
```

每轮的偏好数据都覆盖 policy 当前分布，避免 distribution shift。

## Iterative DPO（最常见）

最简单的迭代版 DPO：

```
Round 0: policy_0 = SFT model
         pref_data_0 = 静态偏好集（如 UltraFeedback）
         policy_1 = DPO(policy_0, pref_data_0)

Round 1: 用 policy_1 在 prompt pool 采 K 个 response 每 prompt
         用 judge (人或 LLM) 标偏好 → pref_data_1
         policy_2 = DPO(policy_1, pref_data_1)    # ref 是 policy_1

Round 2: 同上，policy_3 = DPO(policy_2, pref_data_2)

...
```

**关键设计点**：
- 每轮 reference 用上一轮 policy，不用最初的 SFT
- 每轮采样温度要够高，保证 diversity
- 每轮数据量可以小（5k-50k 已够），重要的是 on-policy

## 论文实证

- **Xu et al., 2024 (Snorkel AI)**：iterative DPO 3 轮在 AlpacaEval 上提升 13 个点（vs single-shot DPO）
- **Yuan et al., 2024 (Self-Rewarding LM)**：同样 iterative 思想，让模型自给反馈
- **Tülu-3**：用 iterative DPO + on-policy 数据作为主要 alignment 路径

## 一份伪代码：iterative-dpo loop

```python
policy = load_sft_model()
ref = copy(policy)
prompt_pool = load_prompts()

for round_idx in range(NUM_ROUNDS):
    # 1. Generate samples
    samples = []
    for prompt in sample(prompt_pool, N_PROMPTS):
        responses = [policy.generate(prompt, temperature=1.0) for _ in range(K)]
        samples.append({"prompt": prompt, "responses": responses})
    
    # 2. Label preferences
    pref_data = []
    for s in samples:
        chosen, rejected = judge.pick_best_worst(s["prompt"], s["responses"])
        pref_data.append({"prompt": s["prompt"], "chosen": chosen, "rejected": rejected})
    
    # 3. Train one round of DPO
    new_policy = dpo_train(policy, ref=ref, pref_data=pref_data, epochs=1)
    
    # 4. Eval
    if eval_score(new_policy) > eval_score(policy) + MIN_IMPROVEMENT:
        policy = new_policy
        ref = copy(policy)   # 关键：reference 跟上 policy
    else:
        break   # 收敛
```

注意 **reference 是否每轮更新** 这一选项：
- **每轮更新**：训练更稳定，但容易"温水煮青蛙"——一直微调离初始 SFT 越来越远
- **保持原 SFT**：保持锚点，避免远飘，但后期 KL 太大训不动

Tülu-3 用 **每轮更新**；早期 Snorkel 论文用 **保持原 SFT**。可以混用：每 5 轮更新一次 reference。

## Online DPO

**Online DPO** 是 iterative 的极限版——每个 batch 都 rollout + label + update：

```python
for batch in dataloader:
    # 同一个 step：
    prompts = batch["prompt"]
    
    # 在线生成
    responses_a = policy.generate(prompts, temp=1.0)
    responses_b = policy.generate(prompts, temp=1.0)   # 或不同 temp
    
    # 在线 judge（用一个固定 LLM judge / reward model）
    pref = judge.compare(prompts, responses_a, responses_b)
    chosen, rejected = sort_by_pref(responses_a, responses_b, pref)
    
    # DPO update
    loss = dpo_loss(policy, ref, prompts, chosen, rejected)
    loss.backward()
    optimizer.step()
```

特点：
- 完全 on-policy（每 step 数据都是当前 policy 的）
- 不再需要静态偏好数据集
- 但每 step 都要 generate + judge → **慢，需要 vLLM + judge 服务**

TRL 0.10+ 提供 `OnlineDPOTrainer`：

```python
from trl import OnlineDPOTrainer, OnlineDPOConfig
trainer = OnlineDPOTrainer(
    model=policy,
    ref_model=ref,
    judge=my_judge,        # 接口：judge(prompts, completions) → 偏好结果
    args=config,
    train_dataset=prompts_only_ds,
    processing_class=tok,
)
```

## Iterative SFT + DPO（Tülu-3 路线）

最实用的产线模式 = **不只是 DPO 迭代，连 SFT 数据也迭代**：

```
Round 0:
  SFT_data_0 → policy_sft_0
  pref_data_0 → policy_dpo_0

Round 1:
  收集 policy_dpo_0 的失败案例 (hard prompts) → 让强模型给标准答案 → 加进 SFT_data
  SFT_data_1 → policy_sft_1   (从 base 重新 SFT)
  收集 policy_dpo_0 上偏好对 → pref_data_1
  policy_dpo_1 = DPO(policy_sft_1, pref_data_0 + pref_data_1)

Round 2: ...
```

逻辑：DPO 阶段发现的失败模式，**回流到 SFT 阶段修补**，再 DPO 更深一层对齐。

> 工业实践：Tülu-3 跑了 8 轮迭代，从 LLaMA-3-8B 出发，最终在多个 benchmark 接近 LLaMA-3.1-Instruct。这是迄今最详细公开的 iterative recipe。

## 数据策略：每轮要什么样的 prompt

不要每轮重复同一批 prompt，应当：

| Round | Prompt 来源 |
|---|---|
| 0 | 公开通用数据集（覆盖广） |
| 1 | 上一轮 policy 失败案例（hard examples） |
| 2 | 真实用户 log（贴近实际） |
| 3 | Red-team 数据（安全 + 边界） |
| 4 | 新 domain 数据（按业务需求） |

**Rejection Sampling 数据**也是迭代利器——用当前 policy 采样 K 个，用 RM 选最优作为新 SFT 数据。LLaMA-2 论文里 RS 与 PPO 各贡献 ~50%。

## Reward Model 的迭代

如果用 PPO 路径，RM 也要迭代——否则就是 distribution shift 死循环：

```
RM_0 训于 SFT 分布的偏好对
PPO_0 用 RM_0 训 → policy_ppo_0 (分布偏离 SFT)
RM_1 加入 policy_ppo_0 上新标注的偏好对
PPO_1 用 RM_1 训 → ...
```

Tülu-3 / LLaMA-2 都明确这样做。

## 监控：怎么知道收敛

每轮训完，跑以下检查：

1. **MT-Bench / Arena-Hard 是否上涨**（> 上轮 + 0.2）
2. **KL(new_policy || SFT_original) 是否仍可控**（< 100）
3. **能力指标是否退化**（MMLU / GSM8K 跌幅 < 3%）
4. **安全指标是否退化**（XSTest 拒答率 < 20%）

任何一项不满足 → 该轮回退，调整数据 / 超参再来。

## 何时停止

迭代不是越多越好。停止信号：

- 连续 2 轮 eval 改进 < 0.1
- 出现 reward hacking 苗头（length 暴涨等）
- 能力倒退超过阈值
- 数据收集成本不再合理

实际工业 5-10 轮通常就到收益拐点。

## 一个常见陷阱：自训练循环 collapse

如果 judge 是 policy 自己（self-rewarding），迭代多轮后 policy 学会**自我恭维**——给自己的输出打高分，但实际质量没变好。

**避免方法**：
- judge 至少有部分外部信号（人工 / 外部强模型）
- 每轮加外部 benchmark 评测，作 sanity check
- 不要把 self-judge 的分作为唯一 reward signal

## 与 Active Learning 的接口

迭代 RLHF 与 active learning 思想契合——选**最有信息量**的 prompt 去标：

```python
def select_prompts_for_round(prompts, policy, rm, k):
    # 用 K 次 sample + RM 估计 uncertainty
    scores = []
    for prompt in prompts:
        responses = [policy.generate(prompt) for _ in range(K)]
        rm_scores = [rm.score(prompt, r) for r in responses]
        uncertainty = np.std(rm_scores)
        scores.append((prompt, uncertainty))
    # 选 uncertainty 最高的 k 个
    scores.sort(key=lambda x: -x[1])
    return [p for p, _ in scores[:k]]
```

每轮挑当前 policy 最不确定的 prompt 标注——比随机挑效率高 2-5x。

## 延伸阅读

- 论文：Xu et al., *Some things are more CRINGE than others: Iterative Preference Optimization*, 2023
- 论文：Yuan et al., *Self-Rewarding Language Models*, 2024
- 论文：Lambert et al., *Tülu 3*, 2024（最详细 iterative 公开 recipe）
- 论文：Dong et al., *Self-Play Fine-Tuning*, 2024
- 代码：[`trl/trainer/online_dpo_trainer.py`](https://github.com/huggingface/trl/blob/main/trl/trainer/online_dpo_trainer.py)
- 博客：HuggingFace, *Online DPO with TRL*
