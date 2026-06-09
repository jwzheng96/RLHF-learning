# 9.1 分布式：DeepSpeed ZeRO 与 FSDP

第 2.3 节给出了显存模型与三种并行的总览。本章聚焦 **RLHF 场景下 ZeRO / FSDP 的实战配置**——尤其是比普通 SFT 多出来的复杂度。

## RLHF 比 SFT 多了什么并行难题

普通 SFT：一个 policy 训练 = 一组 GPU + ZeRO-3 / FSDP。

RLHF PPO：
- 4 个模型同时存在
- 其中 2 个训练（actor, critic），2 个只推理（ref, reward）
- 还要 rollout（generate）
- 训练与 rollout 用同一份 actor 权重，但模式不同（前者要 backward，后者只 forward 且需要 KV cache）

**结论**：不能简单"全部 ZeRO-3"了事。需要细分。

## RLHF 中各模型的最优策略

| 模型 | 推荐配置 | 原因 |
|---|---|---|
| Actor (训练) | ZeRO-3 + bf16 | 训练显存大，必须分片 |
| Actor (rollout) | vLLM 独立进程 | ZeRO-3 不支持高效 generate |
| Reference | ZeRO-3 forward only / 或 INT8 量化 | 只 inference，不要存优化器状态 |
| Reward | 同 Reference | 同 |
| Critic | ZeRO-3 + bf16 | 训练 |

注意一个常见误区：**reference 与 reward 不要 enable optimizer**——它们冻结，不需要 Adam states。OpenRLHF 默认正确处理；TRL 中要小心 `ref_model` 不要不小心 register 到 optimizer。

## ZeRO Stage 选型表

| Stage | 切分 | 显存节省 | 通信开销 | 适用 |
|---|---|---|---|---|
| 0 | 无（纯 DP） | 0 | 低 | < 1B |
| 1 | optimizer states | 4x | 与 DP 同 | 1-3B |
| 2 | + gradients | 8x | 略增 | 3-7B |
| 3 | + parameters | Nx | 显著增 | 7-70B |
| 3 + offload | 卸载到 CPU | 极大 | 极慢 | 资源紧张时救命 |

> 工业实践：
> - **ZeRO-2 是 < 7B 的甜点**：性能比 ZeRO-3 好，显存够用
> - **ZeRO-3 是 7B+ 的标配**
> - **ZeRO-3 + offload 是最后手段**，只在显存爆掉时用
> - 不要默认开 offload，性能会下降 30-50%

## DeepSpeed 配置示例

7B actor on 8× A100：

```json
{
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 8,
  "bf16": { "enabled": true },
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },
    "offload_param": {
      "device": "none"
    },
    "overlap_comm": true,
    "contiguous_gradients": true,
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_prefetch_bucket_size": 5e8,
    "stage3_param_persistence_threshold": 1e6,
    "stage3_gather_16bit_weights_on_model_save": true
  },
  "gradient_clipping": 1.0,
  "wall_clock_breakdown": false
}
```

关键参数：
- `offload_optimizer.device=cpu`：把 Adam states 放 CPU RAM，省显存
- `stage3_max_live_parameters`：一次最多 gather 多少参数到 GPU，越大越快但显存压力大
- `stage3_prefetch_bucket_size`：预取大小

## FSDP 配置示例（PyTorch 原生）

7B actor on 8× A100：

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import (
    BackwardPrefetch, ShardingStrategy, CPUOffload, MixedPrecision,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

bf16_policy = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
    buffer_dtype=torch.bfloat16,
)

auto_wrap_policy = functools.partial(
    transformer_auto_wrap_policy,
    transformer_layer_cls={LlamaDecoderLayer},
)

model = FSDP(
    model,
    auto_wrap_policy=auto_wrap_policy,
    sharding_strategy=ShardingStrategy.FULL_SHARD,    # 等价 ZeRO-3
    mixed_precision=bf16_policy,
    backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
    cpu_offload=None,                                  # 不卸载，要卸载传 CPUOffload(offload_params=True)
    device_id=torch.cuda.current_device(),
    use_orig_params=True,                              # 支持 LoRA 等场景
)
```

`use_orig_params=True` 对支持 LoRA / 部分参数冻结至关重要——`False` 时 FSDP 把所有参数视为一个 flat 张量，无法 freeze 子集。

## ZeRO vs FSDP 怎么选

| 场景 | 推荐 |
|---|---|
| 已有 DeepSpeed 工具链 | ZeRO |
| 喜欢 PyTorch 原生 | FSDP |
| 与 Megatron 结合 | DeepSpeed（Megatron-DeepSpeed 路径成熟） |
| 复杂自定义 hook | FSDP（更易插入） |
| 简单 RLHF | ZeRO（accelerate 配置最简单） |

OpenRLHF 默认 ZeRO，veRL 同时支持，2024 年起 FSDP backend 在 veRL 里逐渐成熟。

## Gradient Checkpointing：必须开的省显存技

激活显存与序列长度 × batch × hidden 成正比。Gradient checkpointing 把激活分段重算：

```python
model.gradient_checkpointing_enable()
```

代价：训练时间 +30-40%。**收益**：激活显存降 70-80%。RLHF 长序列场景几乎必开。

OpenRLHF 命令行：`--gradient_checkpointing`。

## Flash Attention 2/3：必装

Flash-Attn 不只是快，**还显著省显存**（O(N) vs O(N²)）。RLHF 长序列尤其受益。

```bash
pip install flash-attn --no-build-isolation
```

加载模型：

```python
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)
```

Flash-Attn 3 在 H100 上比 2 再快 2x，但还不支持所有模型架构，按需启用。

## 一份完整的 accelerate config（ZeRO-3 + bf16 + 8卡）

`configs/zero3.yaml`：

```yaml
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: 8
  gradient_clipping: 1.0
  offload_optimizer_device: cpu
  offload_param_device: none
  zero3_init_flag: true
  zero3_save_16bit_model: true
  zero_stage: 3
distributed_type: DEEPSPEED
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: 8
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

启动：`accelerate launch --config_file configs/zero3.yaml train.py`

## 多机训练

8 卡不够，要 16/32/64 卡时——

### DeepSpeed 多机

```bash
# hostfile
# node1 slots=8
# node2 slots=8

deepspeed --num_nodes=2 --num_gpus=8 --hostfile=hostfile train.py
```

需要：
- 节点间 SSH 免密
- 共享 NFS 或同步代码
- NCCL 网络通：`NCCL_SOCKET_IFNAME=eth0 NCCL_IB_DISABLE=0`

### Ray Cluster（OpenRLHF / veRL 用）

```bash
# head node
ray start --head --port=6379

# worker nodes
ray start --address=<head_ip>:6379
```

然后正常 submit job，Ray 自动分布到 cluster。

## 调试技巧

1. **单机单卡先跑通**：所有训练问题先在 single GPU 上 reproduce
2. **OOM**：先 `nvidia-smi` 看哪类显存（model / activation / KV）爆，再针对性优化
3. **NCCL hang**：`export NCCL_DEBUG=INFO`，看通信卡在哪
4. **训练慢**：用 `torch.profiler` 看 GPU 利用率，常见原因是 dataloader 慢、padding 多、generation 阻塞 training

## 常见 OOM 处理顺序（按试错顺序）

1. Enable `gradient_checkpointing`
2. Reduce `per_device_train_batch_size`，加 `gradient_accumulation_steps`
3. Switch to flash-attn 2
4. Switch to ZeRO-3（如果是 ZeRO-2）
5. Enable `offload_optimizer` (CPU)
6. Reduce `max_length` (截断输入)
7. Switch to LoRA (大幅省显存)
8. Enable `offload_param` (CPU)，最后手段

## 延伸阅读

- 论文：Rajbhandari et al., *ZeRO*, 2020
- 论文：Korthikanti et al., *Reducing Activation Recomputation*, 2022
- 论文：Dao, *FlashAttention-2*, 2023
- 文档：[DeepSpeed Tutorials](https://www.deepspeed.ai/tutorials/)
- 文档：[PyTorch FSDP](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- 博客：HuggingFace, *Methods and tools for efficient training on a single GPU*
