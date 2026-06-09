# 8.2 OpenRLHF：Ray + vLLM + ZeRO-3 工业架构

[OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) 是当前最成熟的 **工业级** 开源 RLHF 框架，主要竞品是 veRL。

## 一句话定位

**OpenRLHF = Ray 编排 + vLLM rollout + DeepSpeed 训练 + Flash-attn 计算**。专为 7B – 70B+ 模型设计。

## 它解决了 TRL 的什么问题

| 痛点 | TRL | OpenRLHF |
|---|---|---|
| Rollout 速度 | HF generate（慢） | vLLM PagedAttention（5-10x） |
| 多模型放在哪 | 同进程，挤显存 | 独立 Ray actor，各自 GPU 组 |
| 多机调度 | 手动 deepspeed launch | Ray cluster 一行 |
| 70B PPO | 几乎跑不动 | 主力场景 |
| 算法迭代速度 | 快（社区） | 慢一些但生产可靠 |

## 总体架构（5 类 Ray actor）

```
                ┌──────────────────────────┐
                │     Ray Driver           │
                │     (PPO main loop)      │
                └────────────┬─────────────┘
                             │ schedule
        ┌──────────┬─────────┼─────────┬──────────────┐
        ▼          ▼         ▼         ▼              ▼
   ┌─────────┐ ┌──────┐ ┌──────┐ ┌──────────┐  ┌────────────┐
   │ Actor   │ │ Ref  │ │Reward│ │ Critic   │  │ vLLM Group │
   │ (train) │ │(inf) │ │(inf) │ │ (train)  │  │ (rollout)  │
   │ ZeRO-3  │ │ZeRO  │ │ZeRO  │ │ ZeRO-3   │  │ TP=N       │
   └─────────┘ └──────┘ └──────┘ └──────────┘  └────────────┘
```

每组都是独立的 Ray placement group，可以指定 GPU 数。可以 colocate（节省 GPU）也可以分开。

## 支持的算法

| 算法 | 命令 |
|---|---|
| SFT | `openrlhf.cli.train_sft` |
| RM | `openrlhf.cli.train_rm` |
| PPO | `openrlhf.cli.train_ppo` / `train_ppo_ray` |
| DPO | `openrlhf.cli.train_dpo` |
| KTO | `openrlhf.cli.train_kto` |
| GRPO | `train_ppo_ray --advantage_estimator group_norm` |
| Iterative DPO | `train_dpo` + rollout pipeline |
| Rejection Sampling | `cli.batch_inference` + filter |
| Conditional SFT | `train_sft --packing_samples ...` |
| PRM | `cli.train_prm` |

## 启动流程：以 7B GRPO 为例

```bash
# 1. 启动 Ray cluster
ray start --head --num-gpus=8

# 2. 提交训练
python -m openrlhf.cli.train_ppo_ray \
  --pretrain ./sft-qwen-7b \
  --reward_pretrain ./rm-qwen-7b \
  --critic_pretrain ./rm-qwen-7b \
  --advantage_estimator group_norm \
  --num_episodes 1 \
  --rollout_batch_size 512 \
  --n_samples_per_prompt 8 \
  --train_batch_size 256 \
  --micro_train_batch_size 4 \
  --max_epochs 1 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 4 \
  --ref_num_nodes 1 --ref_num_gpus_per_node 1 \
  --reward_num_nodes 1 --reward_num_gpus_per_node 1 \
  --critic_num_nodes 1 --critic_num_gpus_per_node 4 \
  --vllm_num_engines 2 --vllm_tensor_parallel_size 1 \
  --colocate_actor_ref \
  --colocate_critic_reward \
  --zero_stage 3 --bf16 --flash_attn \
  --packing_samples \
  --gradient_checkpointing \
  --adam_offload \
  --init_kl_coef 0.001 \
  --actor_learning_rate 1e-6 \
  --critic_learning_rate 9e-6 \
  --prompt_data ./data/prompts.jsonl \
  --save_path ./grpo-qwen-7b
```

## 关键设计点（深入）

### 1. 异步 rollout（v0.5+）

老版本：rollout 一批 → 训练一批 → rollout 一批（同步）。
新版本：rollout 与训练 overlap，actor 训完上一批的同时 vLLM 在生成下一批。GPU 利用率从 ~50% 提升到 ~80%。

代码：`openrlhf/trainer/ppo_trainer.py:async_step`。

### 2. 权重广播

NCCL 直接广播 actor 权重给 vLLM，不走磁盘：

```python
# openrlhf/trainer/ray/launcher.py
def _broadcast_to_vllm(self):
    for name, param in self.actor.named_parameters():
        torch.distributed.broadcast(param.data, src=0, group=self.vllm_pg)
        for engine in self.vllm_engines:
            engine.update_weight.remote(name, str(param.dtype), param.shape)
```

70B 权重在 8 卡 H100 + NVLink 上约 1-2 秒同步完。

### 3. Packing samples（Variable-length 训练）

不再 pad 到 max_len，用 `flash_attn_varlen` 处理变长 batch：

```python
# openrlhf/trainer/ppo_utils/experience_maker.py
if self.packing_samples:
    # 把多条不同长度的样本拼成一个长 sequence
    # 用 cu_seqlens 表达边界
    sequences = torch.cat([s.sequences for s in samples])
    cu_seqlens = compute_cu_seqlens([s.length for s in samples])
```

吞吐通常提升 30-50%。

### 4. KL k3 estimator（默认）

OpenRLHF 默认 `--use_kl_estimator_k3` 用 k3 估计 KL，比 k1 方差小。`openrlhf/models/utils.py:compute_approx_kl`。

### 5. Reward / Critic colocation

通常 reward model 与 critic 都是 SFT model 大小，可以共置在同一 placement group：

```bash
--colocate_critic_reward
```

省一份 GPU。但要确保 reward 和 critic 是同一架构。

## 监控与日志

W&B / TensorBoard 自动 log（与 5.4 节同）：

```
objective/kl, objective/rewards, objective/scores
actor/policy_loss, actor/clip_ratio, actor/entropy
critic/value_loss, critic/explained_variance
system/gpu_mem_*, time/generation, time/score, time/train
```

> 工业实践：盯 `time/generation : time/train` 的比值。理想 1:1。如果 generation > 2x training，说明 vLLM 资源不够；反之 training > 2x generation，说明训练慢，要么开 packing，要么降 batch。

## 已知坑

1. **Ray 在 docker 里需要 host network**：否则 actor 之间 connect 失败。
2. **vLLM 与 actor 的权重对齐**：tokenizer 必须一致；如果你改了 tokenizer 中的 special token，必须同步更新 vLLM。
3. **多机 NCCL timeout**：默认 30s 太短，建议设 `NCCL_TIMEOUT=600`。
4. **大于 32B 模型**：需要 TP > 1 在训练侧（OpenRLHF 用 DeepSpeed inference 模式或显式 megatron）。

## 与 veRL 的对比（在 8.4 节深入）

| 维度 | OpenRLHF | veRL |
|---|---|---|
| 编排 | Ray | Ray |
| 抽象层级 | 角色级（Actor/Critic/Reward） | HybridFlow，细粒度 dataflow |
| 灵活性 | 中 | 高 |
| 上手 | 容易 | 较陡 |
| 性能 | 优 | 优（部分场景更好） |
| 维护团队 | 社区 | 字节跳动 |

## 与 TRL 的混用模式

实际产线常见组合：

- **SFT / RM / DPO 阶段** → TRL（简单，单进程也能跑）
- **PPO / GRPO 阶段** → OpenRLHF（大规模，性能好）

两者输出都是标准 HuggingFace 格式，无需转换。

## 延伸阅读

- 仓库：[OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)
- 论文：Hu et al., *OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework*, 2024
- 文档：仓库 README 与 `examples/scripts/` 目录
- 关键源码：
  - `openrlhf/trainer/ppo_trainer.py`（主循环）
  - `openrlhf/trainer/ppo_utils/experience_maker.py`（rollout & advantage）
  - `openrlhf/trainer/ray/vllm_engine.py`（vLLM 集成）
  - `openrlhf/models/utils.py`（KL k3）
