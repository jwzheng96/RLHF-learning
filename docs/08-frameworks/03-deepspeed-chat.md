# 8.3 DeepSpeed-Chat：InstructGPT 三阶段参考实现

[DeepSpeed-Chat](https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat) 是微软 2023.04 开源的 RLHF 框架，严格按 InstructGPT 三阶段范式实现，是历史最早的"完整复现"。2024 年后已基本被 TRL / OpenRLHF 超越，但作为参考实现仍然有价值——结构清晰，与论文一一对应。

## 一句话定位

**DeepSpeed-Chat = 严格对应论文的三阶段 RLHF + DeepSpeed ZeRO 优化**。

## 目录结构

```
DeepSpeed-Chat/
├── training/
│   ├── step1_supervised_finetuning/    # SFT
│   ├── step2_reward_model_finetuning/  # RM
│   └── step3_rlhf_finetuning/          # PPO
└── inference/
```

三个 step 一一对应论文三阶段，每个目录是独立可跑的 trainer。

## 三阶段一键脚本

```bash
cd applications/DeepSpeed-Chat

# Step 1: SFT
python train.py \
    --actor-model facebook/opt-1.3b \
    --reward-model facebook/opt-350m \
    --deployment-type single_gpu \
    --step 1

# Step 2: RM
python train.py ... --step 2

# Step 3: PPO
python train.py ... --step 3
```

这是 RLHF 历史上第一次有"一键复现 InstructGPT"的脚本，2023 年初引起广泛关注。

## Step 3（PPO）的核心实现

`training/step3_rlhf_finetuning/main.py` 主循环精简：

```python
for epoch in range(args.num_train_epochs):
    for step, batch_prompt in enumerate(prompt_train_dataloader):
        # 1. Rollout
        out = trainer.generate_experience(batch_prompt["prompt"], 
                                          batch_prompt["prompt_att_mask"])
        # out 包含 prompts, responses, log_probs, ref_log_probs, values, rewards
        
        # 2. PPO update
        for ppo_ep in range(args.ppo_epochs):
            actor_loss, critic_loss = trainer.train_rlhf(out)
        
        # 3. Optionally: unsupervised loss（保留预训练能力）
        if unsupervised_dataloader is not None:
            unsup_batch = next(unsup_iter)
            unsup_loss = trainer.train_unsupervised(unsup_batch, ...)
```

**注意 `train_unsupervised`**——DeepSpeed-Chat 实现了 InstructGPT 论文里的 "PPO-ptx" 变体：在 PPO 同时加一项 pretrain loss（cross-entropy on 通用语料），防止 alignment tax（对齐税）。

这个细节在很多复现里被省略，但 InstructGPT 论文报告说能挽回部分 base capability。

## `generate_experience` 详解

```python
def generate_experience(self, prompts, prompt_mask):
    self.eval()
    # 1) Actor 采样
    seq = self.actor_model.generate(prompts, ...)
    
    # 2) 计算 logp, ref_logp
    with torch.no_grad():
        output = self.actor_model(seq, attention_mask=attention_mask)
        logprobs = gather_log_probs(output.logits[:, :-1], seq[:, 1:])
        
        output_ref = self.ref_model(seq, attention_mask=attention_mask)
        ref_logprobs = gather_log_probs(output_ref.logits[:, :-1], seq[:, 1:])
        
        # 3) Reward & values
        reward_score = self.reward_model.forward_value(seq, ...)["chosen_end_scores"]
        values = self.critic_model.forward_value(seq, ...)["values"][:, :-1]
    
    self.train()
    return {
        'prompts': prompts, 'logprobs': logprobs, 'ref_logprobs': ref_logprobs,
        'value': values, 'rewards': reward_score, ...
    }
```

`gather_log_probs` 就是从 logits 里 gather 出每个真实 token 的 log prob。这段代码与 5.3 节讲的 TRL 完全一致——证明这是行业共识。

## `train_rlhf` 核心

```python
def train_rlhf(self, inputs):
    prompt_length = inputs["prompts"].size(1)
    start = prompt_length - 1
    
    action_mask = ...   # response 部分为 1
    
    # 1) 重新算当前 policy 的 log_p
    output = self.actor_model(seq, attention_mask=attn_mask)
    actor_logprobs = gather_log_probs(output.logits[:, :-1], seq[:, 1:])
    
    # 2) Reward shaping: KL penalty + final score
    old_rewards = self.compute_rewards(prompts, 
                                       inputs["logprobs"], 
                                       inputs["ref_logprobs"],
                                       inputs["rewards"], 
                                       action_mask)
    
    # 3) GAE
    advantages, returns = self.get_advantages_and_returns(
        values=inputs["value"], rewards=old_rewards, start=start
    )
    
    # 4) Actor loss (clipped surrogate)
    log_ratio = (actor_logprobs - inputs["logprobs"]) * action_mask
    ratio = torch.exp(log_ratio)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - self.cliprange, 1.0 + self.cliprange)
    pg_loss = torch.max(pg_loss1, pg_loss2).sum() / action_mask.sum()
    
    # 5) Critic loss (clipped value)
    values = self.critic_model.forward_value(seq, ...)["values"][:, :-1]
    vf_loss = self.critic_loss_fn(values[:, start:], old_values[:, start:], 
                                   returns, action_mask)
    
    # 6) Update
    self.actor_model.backward(pg_loss)
    self.actor_model.step()
    self.critic_model.backward(vf_loss)
    self.critic_model.step()
```

这就是 PPO RLHF 的全部。**与 TRL 比少了：vLLM、accelerate 抽象、多 loss_type 切换。多了：pretrain loss 选项、明确的 actor/critic 分离写法。**

## `compute_rewards` 与教学价值

```python
def compute_rewards(self, prompts, log_probs, ref_log_probs, reward_score, action_mask):
    kl_divergence_estimate = -self.kl_ctl * (log_probs - ref_log_probs)
    rewards = kl_divergence_estimate
    start = prompts.shape[1] - 1
    ends = start + action_mask[:, start:].sum(1) + 1
    reward_clip = torch.clamp(reward_score, -self.clip_reward_value, self.clip_reward_value)
    batch_size = log_probs.shape[0]
    for j in range(batch_size):
        rewards[j, start:ends[j]][-1] += reward_clip[j]
    return rewards
```

每行都对应论文公式一项：
- `kl_divergence_estimate`：每个 token 的 KL penalty
- `reward_clip`：避免 RM 输出极端值
- 最后一个 response token 处加上 RM 分数

这段就是 InstructGPT 全部 reward shaping 的实现。

## Hybrid Engine：DeepSpeed 的杀手锏

DeepSpeed-Chat 引入 **Hybrid Engine** 概念——同一个 actor 模型，**训练时用 ZeRO-3，推理（generate）时切回 ZeRO-1 + tensor parallel**，规避 ZeRO-3 在 generate 时的低效。

```python
# 训练
self.actor_model.train()              # ZeRO-3 mode

# Rollout
with torch.no_grad():
    seq = self.actor_model.generate(prompts, ...)  # 自动切到 inference mode
```

这是 vLLM 出现之前的最佳方案。今天 vLLM 几乎全面替代了 Hybrid Engine，但思想值得了解。

## 为什么今天不再首选 DeepSpeed-Chat

1. **维护更新慢**：2024 年起更新频率明显下降
2. **vLLM 集成晚**：仍依赖 Hybrid Engine，性能落后
3. **算法只支持 InstructGPT 范式**：DPO / GRPO / KTO 都没有
4. **代码不够工程化**：硬编码多，难以扩展

但作为学习材料它仍是无可替代的——结构和论文 1:1 对齐。

## 关键源码索引

想彻底理解 PPO RLHF 时，DeepSpeed-Chat 里的核心 5 个文件：

1. `training/step3_rlhf_finetuning/main.py`（主循环）
2. `training/utils/model/model_utils.py` — `RewardModel`，RM 用 sequence classification 头的标准实现
3. `training/utils/utils.py` — `gather_log_probs`
4. `training/step3_rlhf_finetuning/ppo_trainer.py` — `train_rlhf` 与 `compute_rewards`
5. `training/step3_rlhf_finetuning/ppo_trainer.py` — `get_advantages_and_returns`（GAE）

## 一段经典的 "Reward Model 的 forward"

`training/utils/model/reward_model.py`：

```python
class RewardModel(nn.Module):
    def __init__(self, base_model, tokenizer, num_padding_at_beginning=0):
        super().__init__()
        self.config = base_model.config
        self.v_head = nn.Linear(self.config.n_embd, 1, bias=False)
        self.rwtransformer = base_model
        self.PAD_ID = tokenizer.pad_token_id
    
    def forward_value(self, input_ids, attention_mask, prompt_length=0):
        transformer_outputs = self.rwtransformer(input_ids, attention_mask=attention_mask)
        hidden_states = transformer_outputs[0]
        values = self.v_head(hidden_states).squeeze(-1)
        # 取最后一个非 pad 位置
        ...
        return {"values": values, "chosen_end_scores": chosen_end_scores}
```

注意 `values` 同时返回了 **token-level** 与 **end score**——前者用于 GAE，后者用于 final reward。这是 RM/Critic 共用一份模型的实现（早期常见做法，今天通常分开）。

## 延伸阅读

- 仓库：[microsoft/DeepSpeedExamples/applications/DeepSpeed-Chat](https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat)
- 论文：Yao et al., *DeepSpeed-Chat: Easy, Fast and Affordable RLHF Training of ChatGPT-like Models at All Scales*, 2023
- 论文：Rajbhandari et al., *ZeRO*, 2020
- 论文：Ouyang et al., *Training language models to follow instructions with human feedback*（InstructGPT）, 2022（与 DS-Chat 的 step3 严格对应）
