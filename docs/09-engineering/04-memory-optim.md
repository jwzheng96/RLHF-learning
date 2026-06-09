# 9.4 显存与吞吐优化清单

把前几节的工具综合起来，给一份「**显存 / 吞吐优化决策树**」，是排查 OOM、提速 PPO 的实战手册。

## 显存账本（再贴一次）

7B 模型，BF16 PPO，单卡：

```
Actor weight (BF16)          14 GB
Actor grad   (BF16)          14 GB
Actor opt    (FP32×2 Adam)   56 GB
Critic weight                14 GB
Critic grad                  14 GB
Critic opt                   56 GB
Reference weight             14 GB     (no grad/opt)
Reward weight                14 GB     (no grad/opt)
Activations (variable)       10-30 GB
KV cache (gen)               15-40 GB  (per卡 vllm 内)
─────────────────────────────────────
TOTAL                        ~220-280 GB

单卡 80G H100 装不下，必须分布式。
```

## 显存优化按效益排序

### Tier 1：通常必开（性价比极高）

| 优化 | 显存节省 | 速度影响 | 实现 |
|---|---|---|---|
| BF16 mixed precision | -50% on FP32 baseline | +20-30% 速度 | `bf16=True` |
| Flash Attention 2 | -O(N²)→O(N) 激活 | +20-50% 速度 | `attn_implementation="flash_attention_2"` |
| Gradient checkpointing | -70-80% 激活 | -30% 速度 | `model.gradient_checkpointing_enable()` |
| ZeRO-2 (8卡) | -8x 优化器+梯度 | 微影响 | DeepSpeed config |
| vLLM rollout | KV 不进 training memory | +500% 速度 | OpenRLHF `--vllm_num_engines` |

### Tier 2：按需开（中等收益）

| 优化 | 显存节省 | 速度影响 | 实现 |
|---|---|---|---|
| ZeRO-3 (8卡) | -8x weights | -10-20% 速度 | DeepSpeed config |
| LoRA | -98% 训练参数 | +10% 速度 | `peft_config=LoraConfig(...)` |
| Packing samples | 减少 padding | +30-50% 速度 | OpenRLHF `--packing_samples` |
| Sequence parallel | -30% 长序列激活 | 中性 | Megatron only |
| INT8 reference/reward | -50% inference weight | 微影响 | `bitsandbytes` 8-bit |

### Tier 3：最后手段

| 优化 | 显存节省 | 速度影响 | 实现 |
|---|---|---|---|
| QLoRA (NF4) | -75% base weight | -30-50% 速度 | `BitsAndBytesConfig(load_in_4bit=True)` |
| Offload optimizer | -8x opt state on GPU | -30% 速度 | `offload_optimizer.device=cpu` |
| Offload params | -10x weight on GPU | -50%+ 速度 | `offload_param.device=cpu` |

## OOM 排查流程

```
OOM 发生
  │
  ▼
nvidia-smi 看哪个 process 哪类显存爆
  │
  ├─ 训练时 OOM ──────────→
  │   1. 降 batch + 加 accumulation
  │   2. 开 gradient_checkpointing
  │   3. 换 ZeRO-3
  │   4. offload optimizer
  │   5. LoRA
  │   6. 降 max_length
  │
  ├─ Generation 时 OOM ────→
  │   1. 用 vLLM 替代 HF generate
  │   2. 减 max_new_tokens
  │   3. 减 batch_size
  │   4. 调低 gpu_memory_utilization
  │
  └─ Backward 时 OOM ──────→
      1. gradient_checkpointing
      2. activation offload (DeepSpeed)
      3. 减 micro-batch
```

## 吞吐优化按效益排序

### 永远先做的

1. **flash-attn 2/3**（多数情况 +20-40%）
2. **BF16**（vs FP32 +50%）
3. **vLLM for rollout**（PPO/GRPO 必须）
4. **gradient_checkpointing**（虽然 -30% 速度，但能让 batch 更大，net 通常 +）

### 中等收益

5. **Packing samples**（变长序列 +30-50%）
6. **Async rollout**（OpenRLHF v0.5+，让 rollout 与训练 overlap）
7. **Reduce padding**（确保 batch 内长度相近，sort by length 再 batch）

### 进阶

8. **Mixed precision optimizer**（`MixedPrecision Adam`）
9. **CUDA graph**（vLLM `enforce_eager=False`）
10. **Megatron TP/PP**（大模型必须）

## RLHF 各 stage 的典型瓶颈

| Stage | 瓶颈 | 对策 |
|---|---|---|
| SFT | 数据 IO + forward/backward | Packing + flash-attn + ZeRO |
| RM 训练 | 单条样本 forward 两次 | concat chosen/rejected 进 batch |
| PPO Rollout | generation 串行 | vLLM + n=G |
| PPO Reward score | reward forward | colocate reward + reference |
| PPO Update | 4 model 同时 forward/backward | ZeRO-3 + colocate ref/reward |
| DPO | 4 次 forward | precompute_ref_log_probs + concat |

## 一份典型 7B PPO 资源配比（8 卡 H100）

```
GPU 0-1:  Actor (ZeRO-3 train) + Reference (colocate, inference)
GPU 2-3:  Critic (ZeRO-3 train) + Reward (colocate, inference)
GPU 4-5:  vLLM Engine 0 (TP=2)
GPU 6-7:  vLLM Engine 1 (TP=2)
```

OpenRLHF flags：

```
--actor_num_nodes 1 --actor_num_gpus_per_node 2
--ref_num_nodes 1 --ref_num_gpus_per_node 1
--critic_num_nodes 1 --critic_num_gpus_per_node 2
--reward_num_nodes 1 --reward_num_gpus_per_node 1
--vllm_num_engines 2 --vllm_tensor_parallel_size 2
--colocate_actor_ref
--colocate_critic_reward
```

## 一份典型 1B DPO 资源配比（单卡 4090 24G）

```
LoRA + bf16 + flash-attn + gradient_checkpointing
+ precompute_ref_log_probs
+ batch 4 × grad_accum 8
```

显存峰值约 22GB，可在 24G 卡上跑。

## 看板：一个 RLHF 监控 Dashboard 应有的指标

不监控的话 debug RLHF 是地狱。建议的 W&B/TensorBoard panel 分组：

### 训练健康（每 step 看）
- `train/loss` (actor / critic)
- `train/policy_loss`, `train/value_loss`, `train/clip_frac`
- `train/grad_norm`
- `train/lr`

### RLHF 特有（必看）
- `objective/kl` (per response 和 per token)
- `objective/reward` (raw + KL-shaped)
- `objective/scores` (reward model 输出分布)
- `objective/entropy`

### 行为指标（防 hacking）
- `response/length_mean`, `response/length_p95`
- `response/eos_rate`
- 自定义：keyword frequency、回答 diversity

### 系统（防瓶颈）
- `system/gpu_mem_utilization`
- `system/gpu_compute_utilization`
- `time/generation`, `time/train`, `time/score`
- `system/cpu_mem`（看 offload 是否爆）

## 常见性能反模式（避免）

❌ **rollout batch 太小**：generation 起步开销大，batch 1 浪费 90%+ 资源。最小 8-32。

❌ **rollout 与训练同步**：每 step 等 vllm，等训完，再 vllm。应该 async overlap。

❌ **不用 packing**：变长序列里大量 PAD token 占算力。

❌ **过度 offload**：CPU↔GPU PCIe 带宽是瓶颈，能不 offload 别 offload。

❌ **eval 太频繁**：每 100 step eval 一次 generation，时间全花评测。eval 1000 step 一次足够。

❌ **dropout 没关**：RLHF 里 actor/critic/ref/reward 都要关 dropout（破坏 importance ratio）。

## 一个 minimal "能跑就行" 配置（单卡 24G，7B model）

```python
# Stage 1: SFT (LoRA)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),
)
model = prepare_model_for_kbit_training(model)
peft_config = LoraConfig(r=64, lora_alpha=128, target_modules=["q_proj","k_proj","v_proj","o_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, peft_config)
model.gradient_checkpointing_enable()
# trainer: SFTTrainer with batch 1 + accum 16

# Stage 2: DPO (同样 QLoRA)
# 不传 ref_model, DPOTrainer 自动用 disable adapter
```

这套配置我们在 4090 上验证过能跑 Qwen-7B QLoRA DPO，约 30 分钟训完 5k 偏好对。

## 延伸阅读

- 博客：HuggingFace, *Methods and tools for efficient training on a single GPU*
- 论文：Korthikanti et al., *Reducing Activation Recomputation*, 2022
- 论文：Dao, *FlashAttention-2*, 2023
- 论文：Dettmers et al., *QLoRA*, 2023
- 文档：[OpenRLHF Optimization Guide](https://github.com/OpenRLHF/OpenRLHF/blob/main/docs/optimization.md)
