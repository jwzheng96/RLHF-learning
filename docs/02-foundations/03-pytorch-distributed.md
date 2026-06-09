# 2.3 分布式训练与显存模型

RLHF 是显存大户——同时存四个模型，再加 rollout、KV cache、优化器状态。下面给出一份能算清「这台机器能不能跑」的心智模型。

## 显存账本：先把数字算明白

对于一个 N 参数的模型，BF16 训练时的显存大致是：

| 项目 | 占用（每参数） |
|---|---|
| 模型权重 (BF16) | 2 bytes |
| 梯度 (BF16 或 FP32) | 2 或 4 bytes |
| Adam 优化器状态 (FP32 × 2) | 8 bytes |
| 激活 (与 batch / seq_len 有关) | 视情况 |

**一个简单口诀**：BF16 训练，参数量 × 16 bytes ≈ 主要权重相关开销（不含激活）。

例：7B 模型 → 7 × 10^9 × 16 ≈ 112 GB。一张 80G H100 装不下。

这就是为什么所有 ≥7B 的训练都要分布式。

## 三种并行：DP / TP / PP

### Data Parallel（DP）

每张卡持有完整模型副本，输入数据切片。简单粗暴。

- ✅ 实现简单
- ❌ 显存不省，模型必须能在单卡放下

### Tensor Parallel（TP，又叫 Megatron-style）

把矩阵乘法按列/行切分。每张卡只持有权重的一部分。

```
Y = X @ W
       ┌─────────┐
   W = │ W1 │ W2 │   ← 按列切，每卡存一半
       └─────────┘

GPU0: Y1 = X @ W1
GPU1: Y2 = X @ W2
       all-gather → Y
```

- ✅ 单层显存均分
- ❌ 通信量高（每层 all-reduce），要求高速互联（NVLink）
- ❌ 实现复杂，需要改模型代码

适合 **节点内（intra-node）** 的强连接 GPU。

### Pipeline Parallel（PP）

模型按层切分，不同卡负责不同层段，前向后向像流水线。

```
GPU0: Layer 1-8   →  GPU1: Layer 9-16  →  GPU2: Layer 17-24  →  GPU3: Layer 25-32
```

- ✅ 通信量小（只在 stage 边界传 activation）
- ❌ Bubble（流水线空泡），要靠 micro-batching 摊薄
- ❌ Batch size 必须够大

适合 **跨节点（inter-node）** 的弱连接 GPU。

### 三者结合：3D 并行

实际 70B+ 训练 = TP（节点内 8 卡） × PP（节点间） × DP（多组节点）。

## ZeRO：DeepSpeed 的杀手锏

ZeRO 不是新并行维度，而是把 **DP 模式下的冗余消除掉**。三个 stage：

| Stage | 切分对象 | 显存节省 | 通信开销 |
|---|---|---|---|
| ZeRO-1 | 优化器状态 | ~4x | 与 DP 同 |
| ZeRO-2 | + 梯度 | ~8x | 略增 |
| ZeRO-3 | + 模型权重 | ~Nx (N = world size) | 显著增（每次前向都要 gather） |

**ZeRO-3 的关键思想**：每张卡只持有 1/N 的权重；前向时 layer-by-layer 临时 gather，用完即释放。

**ZeRO-Offload**：把优化器状态放到 CPU RAM。代价是更新慢，但能在 24G 卡上微调 13B 模型。

> 工业实践：
> - **< 7B 模型**：ZeRO-2 + 多卡 DP 通常最快。
> - **7B – 30B**：ZeRO-3 几乎必选。
> - **> 30B**：ZeRO-3 + TP（用 Megatron-DeepSpeed 或 OpenRLHF）。
> - **资源紧张**：ZeRO-3 + offload，性能下降 30-50% 但能跑通。

## FSDP：PyTorch 原生方案

FSDP（Fully Sharded Data Parallel）是 PyTorch 官方对标 ZeRO-3 的实现，思想几乎一致：sharding + 临时 gather。

| 维度 | ZeRO (DeepSpeed) | FSDP (PyTorch) |
|---|---|---|
| 实现成熟度 | 老，社区生态广 | 新，越来越好 |
| 调参直观 | 中等 | 直观 |
| 与 HuggingFace Accelerate 集成 | 很好 | 很好 |
| 与 Megatron-TP 结合 | 有 Megatron-DeepSpeed | 较弱 |

2024 年后 FSDP2 引入了更好的可组合性，veRL / OpenRLHF 都开始原生支持 FSDP backend。

## RLHF 的显存大坑

RLHF 与普通 SFT 的显存差异在哪？

```
SFT 显存 =  policy(权重+梯度+优化器)  +  激活
            ────────────────────────
                   ~16N bytes

PPO 显存 =  policy(权重+梯度+优化器)            ← 训练
         +  reference(只权重)                  ← 推理，可不分布
         +  reward(只权重)                     ← 推理
         +  value(权重+梯度+优化器)              ← 训练
         +  rollout 临时 KV cache             ← generate 时巨大
         +  PPO 多 epoch 缓存的 log_probs 等
```

**对策**（按效果排序）：

1. **vLLM 接管 rollout**：把 policy 权重定期同步给 vLLM，让 vLLM 用 PagedAttention 高效采样。Rollout 阶段 policy 在训练侧可以不分配 KV cache。详见 [9.3](../09-engineering/03-vllm-rollout.md)。
2. **Reference / Reward 共置**：让 reference 和 reward 用同一进程组，CPU offload 或 quantize 到 INT8。OpenRLHF 默认这么做。
3. **LoRA**：只训 LoRA adapter，base 共享给 reference。Reference 即 "policy with adapter disabled"。详见 [9.2](../09-engineering/02-lora-peft.md)。
4. **去 critic（GRPO）**：直接去掉 value 模型，省一份训练显存。

## 几个必须监控的指标

跑 RLHF 时，TensorBoard / W&B 一定要看：

| 指标 | 健康范围 | 异常含义 |
|---|---|---|
| `train/kl` | 5 – 30（per response） | 太高：reward hacking；太低：模型没动 |
| `train/reward_mean` | 平稳上升 | 飙升后回落：reward hacking |
| `train/policy_loss` | 接近 0 振荡 | 持续负或正：clip 失效 |
| `train/value_loss` | 平稳下降 | 不降：value 学不动，critic 初始化问题 |
| `train/clip_fraction` | 0.1 – 0.3 | > 0.5：学习率/βKL 配错 |
| `train/grad_norm` | 0.1 – 10 | > 100：要 clip；< 0.01：梯度消失 |
| GPU 利用率 | > 70% | < 40%：rollout / training 不平衡 |

> 工业实践：实战中 **70% 的 RLHF 失败** 在前 1000 step 就能从指标看出来。建议养成"前 100 step 必看图"的习惯，发现异常立刻停，比等几小时再看要省很多算力。

## 单机多卡的最小启动模板

```bash
# 用 accelerate 启动 4 卡 ZeRO-3 训练
accelerate launch \
    --config_file accelerate_configs/deepspeed_zero3.yaml \
    --num_processes 4 \
    train_ppo.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --learning_rate 1e-6 \
    ...
```

对应 `accelerate_configs/deepspeed_zero3.yaml`：

```yaml
compute_environment: LOCAL_MACHINE
deepspeed_config:
  deepspeed_multinode_launcher: standard
  zero3_init_flag: true
  zero3_save_16bit_model: true
  zero_stage: 3
distributed_type: DEEPSPEED
mixed_precision: bf16
num_machines: 1
num_processes: 4
```

## 延伸阅读

- 论文：Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, 2020
- 论文：Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models*, 2022（重计算策略）
- 博客：HuggingFace, *Performance and Scalability: How to fit a bigger model and train it faster*
- 代码：`deepspeed/runtime/zero/stage3.py`（ZeRO-3 partition_parameters）
- 代码：`torch/distributed/fsdp/fully_sharded_data_parallel.py`（FSDP 主类）
