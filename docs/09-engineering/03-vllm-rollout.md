# 9.3 vLLM 加速 Rollout：generation 与训练解耦

PPO / GRPO 的瓶颈不在反向传播，而在 **generation**——每 step 都要让 policy 生成一批 response，这是计算密集 + 显存密集 + IO 密集的三重负担。**vLLM** 是当前最好的解决方案。

## 为什么 HuggingFace `model.generate` 慢

HF generate 是 **autoregressive + naive batching**：
- 每个 step 跑一次 full forward，复用 KV cache
- 但 batch 内 sequence 长度不齐时，**padding 严重**
- KV cache 内存碎片
- 不能在线 add request（必须等整个 batch 跑完）

7B 模型，batch=8，max_new_tokens=512，HF generate 通常 30-60 秒/batch。

## vLLM 做了什么

1. **PagedAttention**：把 KV cache 分成固定大小的 page，避免内存碎片
2. **Continuous batching**：sequence 早结束的可以提前换出，新 request 立刻进入
3. **Optimized CUDA kernels**：fused attention, weight quantization
4. **Tensor parallelism**：多卡推理

同样 setup 下 vLLM 一般 5-10 秒/batch——**5-10x 提速**。

## RLHF 中 vLLM 的角色

```
┌──────────────────────────────┐
│   Actor (训练侧)               │
│   ZeRO-3, gradient update     │
└───────────┬──────────────────┘
            │ 权重同步 (NCCL broadcast)
            ▼
┌──────────────────────────────┐
│   vLLM Engine (rollout 侧)    │
│   PagedAttention, TP         │
└──────────────────────────────┘
            ▲
            │ prompts in
            │ responses out
        (batched, fast)
```

关键挑战：**actor 权重每 step 都在变**，vLLM 必须能高速同步。

## 三种 vLLM 集成模式

### 模式 A：vLLM 独立进程，每 step 写盘 reload（最简单，最慢）

```python
# 训练
trainer.save_model(tmp_dir)

# Rollout
import subprocess
subprocess.run(["python", "vllm_serve.py", tmp_dir])
```

不实用——70B 写盘 reload 要几分钟。**仅适合 < 1B 实验**。

### 模式 B：vLLM 同进程，weight in-memory swap（TRL 0.10+ 用）

TRL 在 `PPOConfig(use_vllm=True)` 下：

```python
# trl/trainer/utils.py
class _UnpaddedSamplingResult:
    ...

def generate_with_vllm(model, vllm_llm, prompts, ...):
    # 把 model 的 state_dict 临时 load 到 vllm_llm
    vllm_llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights(
        ((name, param) for name, param in model.state_dict().items())
    )
    out = vllm_llm.generate(prompts, ...)
    return out
```

工作但耦合度高，扩展性差。

### 模式 C：Ray + vLLM 独立 actor，NCCL broadcast（OpenRLHF / veRL 用）

最 production-ready 的方式。

```python
# 启动时：vLLM 作为 Ray actor
@ray.remote(num_gpus=N)
class vLLMActor:
    def __init__(self, model_path, tp_size):
        from vllm import LLM
        self.llm = LLM(model=model_path, tensor_parallel_size=tp_size)
    
    def init_process_group(self, master_addr, master_port, rank, world_size):
        # 加入 actor 训练的 NCCL group
        torch.distributed.init_process_group(...)
    
    def update_weight(self, name, dtype, shape):
        # NCCL recv 新权重
        param = torch.empty(shape, dtype=dtype, device="cuda")
        torch.distributed.broadcast(param, src=0, group=self.group)
        self.llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights(
            [(name, param)]
        )
    
    def generate(self, prompts, sampling_params):
        return self.llm.generate(prompts, sampling_params)

# 训练侧：每 step 后广播
for name, param in actor_model.named_parameters():
    torch.distributed.broadcast(param.data, src=0, group=vllm_group)
    for vllm_actor in vllm_actors:
        vllm_actor.update_weight.remote(name, param.dtype, param.shape)
```

OpenRLHF 在 `openrlhf/trainer/ray/launcher.py` 与 `openrlhf/trainer/ray/vllm_engine.py` 实现这个模式。

> 工业实践：70B 权重在 8 卡 H100 内通过 NVLink NCCL 广播约 1-2 秒。换成写盘 reload 60-120 秒。这一项优化能让 70B GRPO 训练加速 30%+。

## 一个常见坑：sampling_params 不对

vLLM 用 `SamplingParams`，与 HF generate 参数语义略不同：

```python
from vllm import SamplingParams
params = SamplingParams(
    temperature=1.0,
    top_p=1.0,
    top_k=-1,                  # ← HF 是 0，vLLM 是 -1 表示不限
    max_tokens=512,             # ← HF 是 max_new_tokens
    n=1,                        # ← 每个 prompt 采几个
    stop_token_ids=[eos_id],
    seed=None,                  # ← 固定 seed 会让 batch 内同 prompt 输出一致
)
```

RLHF 注意：
- `temperature` 必须 > 0（rollout 要随机性）
- `top_p=1.0` `top_k=-1`：**别 truncate**，会破坏 importance ratio
- GRPO 时设 `n=G`（让 vLLM 一次生成 G 个回答）

## n=G 的好处

GRPO 需要同 prompt 多 sample。vLLM `n=G` 会 **共享 prefix KV cache**——prompt 部分只计算一次，G 个 response 共享。比 G 个独立 generate 快 G-1 倍。

```python
params = SamplingParams(n=8, temperature=1.0, max_tokens=512, ...)
outputs = llm.generate([prompt_x], params)
# outputs[0].outputs 是 list[CompletionOutput]，长度 8
```

OpenRLHF / veRL 的 GRPO 默认用这个。

## 内存配置：gpu_memory_utilization

```python
from vllm import LLM
llm = LLM(
    model="./sft-qwen-7b",
    tensor_parallel_size=2,
    gpu_memory_utilization=0.5,   # 用一半 GPU 内存
    dtype="bfloat16",
    enforce_eager=False,           # CUDA Graph 加速
    enable_prefix_caching=True,    # 多个相同 prompt 复用 KV cache
)
```

- `gpu_memory_utilization`：vLLM 占用比例。RLHF 中 actor 训练也在同卡时，留余地（0.3-0.5）
- `enable_prefix_caching`：reasoning 任务（同 system prompt 多个 user query）非常有效

## vLLM 与 SGLang 选型

[SGLang](https://github.com/sgl-project/sglang) 是 vLLM 的强力竞争者：

| 维度 | vLLM | SGLang |
|---|---|---|
| 单 prompt 单 response | 略优 | 略优 |
| 多回答共享 prefix | 较好 | **更好（RadixAttention）** |
| 结构化生成 (JSON, regex) | 普通 | **优秀** |
| 上手 | 简单 | 简单 |
| 生态 | 最广 | 快速增长 |
| RLHF 集成 | TRL, OpenRLHF, veRL | veRL |

**reasoning RLHF**（长 CoT + 多回答）场景，SGLang 通常快 10-20%。

## 实测吞吐对比

7B model on 1× H100, max_new_tokens=512, batch=64：

| Backend | 吞吐 (tok/s) | 相对 |
|---|---|---|
| HF generate (greedy) | ~250 | 1x |
| HF generate (sample) | ~200 | 0.8x |
| vLLM | ~2500 | 10x |
| SGLang | ~2700 | 11x |

数字来源于公开 benchmark，实际取决于 prompt 长度、采样设置。

## 调试 vLLM-RLHF pipeline 的 checklist

1. **rollout 一次手测**：直接调 `llm.generate(["Hello"])`，看输出是否合理
2. **weight sync 后 sanity check**：sync 完拿一个 prompt 让 vllm 输出，与 HF model.forward 后 manual argmax 比对（应大致一致）
3. **采样参数对齐**：vLLM 和 HF 的 sampling 参数语义不同，弄混会出现"vLLM 输出短 / 不停"等问题
4. **KV cache OOM**：调小 `gpu_memory_utilization` 或 `max_model_len`
5. **Tokenizer 一致**：vLLM 自带 tokenizer，必须与训练侧完全一致

## 一段 OpenRLHF + vLLM 启动配置

```bash
--vllm_num_engines 2 \
--vllm_tensor_parallel_size 1 \
--vllm_sync_backend nccl \
--vllm_gpu_memory_utilization 0.5 \
--n_samples_per_prompt 8 \
--prompt_max_len 1024 \
--generate_max_len 2048 \
--temperature 1.0 \
--top_p 1.0
```

`vllm_num_engines × vllm_tensor_parallel_size` 决定 rollout 占多少卡。常见 4 卡：1 个 engine × TP=4，或 2 engines × TP=2。

## 延伸阅读

- 论文：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, 2023 (vLLM)
- 论文：Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, 2024
- 仓库：[vllm-project/vllm](https://github.com/vllm-project/vllm)
- 仓库：[sgl-project/sglang](https://github.com/sgl-project/sglang)
- 代码：`openrlhf/trainer/ray/vllm_engine.py`
- 代码：`verl/workers/rollout/vllm_rollout/vllm_rollout.py`
