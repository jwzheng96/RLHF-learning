# 5.3 代码剖析：TRL PPOTrainer

本节通读 TRL 0.12+ 重构后的 PPO 实现 [`trl/trainer/ppo_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/ppo_trainer.py)。

> **注意**：TRL 在 0.11 → 0.12 之间重构过 PPO，对齐了 InstructGPT/N+ 的实现并去掉了老版的部分技术债。本节以新版（`PPOTrainer` + `PPOConfig`）为准。

## 入口与必备组件

```python
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained("./sft-qwen-1.5b")
tok.pad_token = tok.eos_token

# 1) Policy (with value head)
policy = AutoModelForCausalLM.from_pretrained("./sft-qwen-1.5b", torch_dtype=torch.bfloat16)
value_model = AutoModelForSequenceClassification.from_pretrained(
    "./rm-qwen-0.5b", num_labels=1, torch_dtype=torch.bfloat16
)

# 2) Reference (frozen)
ref_policy = AutoModelForCausalLM.from_pretrained("./sft-qwen-1.5b", torch_dtype=torch.bfloat16)

# 3) Reward model (frozen)
reward_model = AutoModelForSequenceClassification.from_pretrained(
    "./rm-qwen-0.5b", num_labels=1, torch_dtype=torch.bfloat16
)

# 4) Prompt dataset
ds = load_dataset("HuggingFaceH4/instruction-dataset", split="test")  # 只要 prompts

config = PPOConfig(
    output_dir="./ppo-qwen-1.5b",
    learning_rate=1e-6,                 # ← PPO 用极小 LR
    batch_size=64,                       # 每次 rollout 的 prompt 数
    mini_batch_size=8,                   # 每次梯度的 prompt 数
    num_ppo_epochs=4,                    # 同批数据训几轮
    kl_coef=0.05,
    cliprange=0.2,
    cliprange_value=0.2,
    vf_coef=0.1,
    gamma=1.0,
    lam=0.95,
    bf16=True,
)

trainer = PPOTrainer(
    config=config,
    processing_class=tok,
    policy=policy,
    value_model=value_model,
    ref_policy=ref_policy,
    reward_model=reward_model,
    train_dataset=ds,
)
trainer.train()
```

四个模型 + dataset + config。其它都是默认。

## 核心循环：`PPOTrainer.train`

简化后的伪代码（与源码近似）：

```python
def train(self):
    for epoch in range(self.args.num_train_epochs):
        for batch in self.dataloader:
            # ============ Rollout ============
            queries = batch["input_ids"]                               # [B, T_q]
            
            # 用 policy 生成 response（采样）
            with torch.no_grad():
                responses = self.policy.generate(queries, ...)         # [B, T_q+T_r]
                query_resp = responses                                  # 完整序列
                
                # 计算 log_probs (policy & ref) 与 values
                logits_old = self.policy(query_resp).logits
                log_probs_old = self._batched_logp(logits_old, query_resp)   # [B, T_r]
                
                logits_ref = self.ref_policy(query_resp).logits
                log_probs_ref = self._batched_logp(logits_ref, query_resp)
                
                values_old = self.value_model(query_resp).logits[..., 0]      # [B, T_q+T_r]
                values_old = values_old[:, -T_r-1:-1]                          # 取 response 部分
                
                # Reward score（在最后一个 token 上）
                scores = self.reward_model(query_resp).logits[..., 0]
                scores = self._get_last_token_score(scores, masks)             # [B]
            
            # ============ Reward shaping + GAE ============
            rewards = -self.kl_coef * (log_probs_old - log_probs_ref)
            rewards[range(B), last_token_idx] += scores
            
            advantages, returns = self._gae(rewards, values_old, gamma, lam)
            
            # ============ PPO inner-loop ============
            for ppo_epoch in range(self.num_ppo_epochs):
                # mini-batch shuffle
                perm = torch.randperm(B)
                for start in range(0, B, mini_bs):
                    idx = perm[start:start+mini_bs]
                    
                    logits_new = self.policy(query_resp[idx]).logits
                    log_probs_new = self._batched_logp(logits_new, query_resp[idx])
                    
                    values_new = self.value_model(query_resp[idx]).logits[..., 0]
                    values_new = values_new[:, -T_r-1:-1]
                    
                    # PPO loss
                    ratio = (log_probs_new - log_probs_old[idx]).exp()
                    pg1 = ratio * advantages[idx]
                    pg2 = ratio.clamp(1-eps, 1+eps) * advantages[idx]
                    pg_loss = -torch.min(pg1, pg2).mean()
                    
                    # Value loss (with clipping)
                    vf_clipped = values_old[idx] + (values_new - values_old[idx]).clamp(-eps_v, eps_v)
                    vf_loss = 0.5 * torch.max(
                        (values_new - returns[idx]).pow(2),
                        (vf_clipped - returns[idx]).pow(2),
                    ).mean()
                    
                    loss = pg_loss + self.vf_coef * vf_loss
                    self.accelerator.backward(loss)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            # log metrics
            self.log({
                "kl": (log_probs_old - log_probs_ref).sum(-1).mean(),
                "reward": scores.mean(),
                ...
            })
```

## 关键工具函数

### `_batched_logp`：从 logits 到 log_probs

```python
def _batched_logp(self, logits, input_ids):
    """
    logits:    [B, T, V]
    input_ids: [B, T]
    returns:   [B, T-1]  每个位置预测下一个 token 的 log_p
    """
    log_probs = F.log_softmax(logits[:, :-1], dim=-1)
    labels = input_ids[:, 1:].unsqueeze(-1)
    selected = torch.gather(log_probs, -1, labels).squeeze(-1)
    return selected
```

注意 shift——`logits[:, :-1]` 对应预测 `input_ids[:, 1:]`。这是 causal LM 的标准做法。

### `_gae`：advantage 反向递推

```python
def _gae(self, rewards, values, gamma=1.0, lam=0.95):
    """
    rewards: [B, T]
    values:  [B, T+1]   多一个 V(end_state) = 0
    """
    advantages = torch.zeros_like(rewards)
    lastgaelam = 0
    for t in reversed(range(rewards.size(1))):
        nextvalue = values[:, t+1] if t+1 < values.size(1) else 0
        delta = rewards[:, t] + gamma * nextvalue - values[:, t]
        lastgaelam = delta + gamma * lam * lastgaelam
        advantages[:, t] = lastgaelam
    returns = advantages + values[:, :-1]
    return advantages, returns
```

注意是 **从后往前**算的——这是 GAE 的本质。

### `_get_last_token_score`

```python
def _get_last_token_score(self, scores_per_token, mask):
    """
    scores_per_token: [B, T]
    mask:             [B, T]   1=valid, 0=pad
    returns:          [B]      最后非 pad token 的分
    """
    last_idx = mask.sum(dim=1).long() - 1
    return scores_per_token[torch.arange(scores_per_token.size(0)), last_idx]
```

## 三个新版（0.12+）改进

### 1. Whitened rewards

老版在 advantage 上做 whitening。新版改成在 reward shaping 后立即 whiten：

```python
if self.args.whiten_rewards:
    rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    rewards = rewards * mask                # 别让 pad 位置参与
```

效果：训练更稳，对 KL 系数不那么敏感。

### 2. Per-token KL log

新版会单独 log `objective/kl`（per-response）和 `objective/non_score_reward`（KL penalty 部分），方便区分 reward 是来自 RM 还是 KL。这是非常有用的 debug 工具。

### 3. 与 vLLM 集成

新版可以传 `use_vllm=True` 把 generation 委托给 vLLM。policy 权重每 step 同步给 vLLM 进程：

```python
config = PPOConfig(use_vllm=True, vllm_device="auto", ...)
```

效果：generation 加速 5-10x，是大模型 PPO 跑得动的关键。详见 [9.3 vLLM rollout](../09-engineering/03-vllm-rollout.md)。

## 调试 checklist

按顺序排查：

1. **rollout 是否合理**：手动打印一条 `tokenizer.decode(response[0])`，看输出长度与内容是否正常。
2. **score 分布**：scores 应在合理范围（如 RM 训练时的 ±5），不应全是同一个值（说明 RM 没区分能力）或全是 NaN。
3. **KL 是否非零**：第一个 step 之后 KL 应缓慢上升（policy 开始偏离 ref）。如果一直是 0，多半 ref_policy 没 load 或 share parameters 了。
4. **clip_frac 是否在 0.1-0.3**：如果 >0.5，降 LR 或减 ppo_epochs。
5. **value_loss 是否下降**：如果不降，可能 value_model 初始化太离谱（建议从 RM 初始化）。
6. **response length 暴涨**：reward hacking 信号，立刻停。

## 一个最容易忽视的细节：dropout

PPO 训练时 **policy / value 都要关 dropout**！

原因：dropout 让 `log_probs_old`（rollout 时算的）和 `log_probs_new`（PPO inner-loop 算的）即使在相同参数下也不一致，破坏 importance ratio 的语义。

TRL 在 `PPOTrainer.__init__` 里强制设：

```python
for m in [self.policy, self.value_model]:
    disable_dropout_in_model(m)
```

重写 PPO 时**必须**做这件事。

## 一个常踩的坑：generation_config

policy.generate(...) 默认会用 `model.generation_config`，里面可能有 `do_sample=False`（greedy），导致 rollout 全是同一个 response。**必须显式传 `do_sample=True, temperature=1.0, top_k=0, top_p=1.0`**（不要 top_k/top_p 截断，否则 importance ratio 失去意义）。

TRL 内置 `GenerationConfig`：

```python
gen_config = GenerationConfig(
    max_new_tokens=512,
    do_sample=True,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    pad_token_id=tok.pad_token_id,
)
```

## 从 0 到 1 跑通 TRL PPO

前置准备：已完成 SFT（[`./out-sft`](../../examples/minimal-sft/)）与 RM（[`./out-rm`](../../examples/minimal-rm/)）。

**Step 1 · 检查四模型显存**

```python
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification
def mem(m): return sum(p.numel() * p.element_size() for p in m.parameters()) / 1e9
policy = AutoModelForCausalLM.from_pretrained("./out-sft", torch_dtype=torch.bfloat16)
rm     = AutoModelForSequenceClassification.from_pretrained("./out-rm", num_labels=1, torch_dtype=torch.bfloat16)
print(f"policy {mem(policy):.2f} GB, reward {mem(rm):.2f} GB")
# policy 3.10 GB, reward 1.03 GB
# 4 模型 + 激活 + KV cache ≈ 6 × policy ≈ 18+ GB, BF16 + ZeRO-2 在 40G 卡上可跑
```

**Step 2 · 启动训练（单卡 40G）**

```bash
python examples/minimal-ppo/train.py \
    --policy_path ./out-sft \
    --reward_path ./out-rm \
    --max_samples 256 \
    --batch_size 16 \
    --mini_batch_size 2 \
    --lr 1e-6 \
    --kl_coef 0.05
```

**Step 3 · 第一个 batch 的健康日志**

```
[rollout]
  prompts=16, gen_max=256, avg_resp_len=192
[score]
  reward mean= 0.42, std=1.13, min=-2.17, max=3.04
[ppo step]
  policy_loss   = -0.018
  value_loss    =  0.74
  approx_kl     =  0.011   (per token)
  kl_per_resp   =  4.8     (per response)
  clip_frac     =  0.13
  entropy       =  3.21
  grad_norm     =  1.62
```

**Step 4 · 训练曲线该长什么样**

| step | reward mean | kl/response | clip_frac | response_len mean |
|---|---|---|---|---|
| 0    | +0.4 | 0   | 0.10 | 192 |
| 50   | +1.8 | 6   | 0.18 | 203 |
| 100  | +2.7 | 11  | 0.22 | 217 |
| 200  | +3.5 | 18  | 0.24 | 224 |
| 400  | +4.1 | 24  | 0.21 | 231 |
| 600  | +4.4 | 28  | 0.19 | 238 |
| 800  | +4.5 | 30  | 0.17 | 243 |

健康判定：
- reward 应**先涨快后趋平**；800 step 后还在 +0.5/100step 速率涨，多半 hacking
- KL/response 增长但保持 < 50
- response_len 缓涨 < 20%，超过就要警觉 length hacking
- clip_frac 维持 0.1–0.3

## TRL PPO 问题速查

| 症状 | 可能根因 | 处置 |
|---|---|---|
| `approx_kl` 一直是 0 | ref_model 与 policy 是同一对象 | 显式独立加载，不要共享 |
| reward 不涨 / 抖动剧烈 | LR 太大；RM 太弱；KL 太大 | LR 下调到 1e-7 ~ 5e-7；β 下调；先升级 RM |
| `value_loss` 不下降 | value 初始化太离谱 | 从 RM 初始化 value model |
| `clip_frac` > 0.5 | 单步 ratio 偏移过大 | 降 LR；减少 ppo_epochs；增大 batch |
| 生成时 hang / 显存爆 | KV cache 占满；没关 dropout | 强制 `disable_dropout_in_model`；切 vLLM |
| `response_len` 从 200 → 500+ | reward model 偏好长回答 | 加 length 归一化；或 ODIN-style 解耦 |
| reward 涨但 MT-Bench 跌 | reward hacking | 立刻停；加 holdout eval；调大 β |

## 用 vLLM 把 rollout 提速

TRL 0.12+ 支持把 generation 委托给 vLLM：

```python
config = PPOConfig(
    use_vllm=True,
    vllm_device="auto",
    vllm_gpu_memory_utilization=0.5,
    ...
)
```

效果（Qwen-1.5B, 8 卡 H100）：
- 原始 generate: ~12 s/batch (b=64, gen=512)
- vLLM rollout: ~1.5 s/batch
- 总 step 时间：18 s → 5 s, **3.6×** 端到端加速

## 延伸阅读

- 代码：[`trl/trainer/ppo_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/ppo_trainer.py)（重点：`train()` 与 `_compute_*` 系列）
- 代码：[`trl/trainer/utils.py:disable_dropout_in_model`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/utils.py)
- 文档：[TRL PPOTrainer 官方文档](https://huggingface.co/docs/trl/ppo_trainer)
- 实现细节博客：[The N Implementation Details of RLHF with PPO](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)（HuggingFace 官方，与 TRL 实现高度对齐）
