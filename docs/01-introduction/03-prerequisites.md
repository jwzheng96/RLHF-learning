# 1.3 环境与软件版本说明

## 教程所依赖的版本

代码引用与示例在如下环境下验证：

| 组件 | 版本 | 备注 |
|---|---|---|
| Python | 3.10 / 3.11 | 3.12 暂不推荐（部分依赖未跟上） |
| PyTorch | 2.4+ | flash-attn 与 vLLM 对 2.4+ 有更好支持 |
| Transformers | 4.46+ | 支持 `Qwen2`, `Llama-3`, `DeepSeek-V2` 等架构 |
| TRL | 0.12+ | 引入 `GRPOTrainer`，教程引用版本 |
| accelerate | 1.0+ | TRL 训练器底层 |
| DeepSpeed | 0.15+ | ZeRO-3 + offload |
| vLLM | 0.6+ | OpenRLHF 与 TRL 都支持作为 rollout backend |
| Ray | 2.40+ | OpenRLHF 编排依赖 |
| OpenRLHF | 0.4+ | 教程引用版本 |
| veRL | 0.2+ | HybridFlow 架构演示 |
| flash-attn | 2.6+ | 训练加速近 2 倍 |
| bitsandbytes | 0.44+ | QLoRA |
| peft | 0.13+ | LoRA |
| datasets | 3.0+ | HuggingFace 数据集 |

> 工业实践：RLHF 依赖栈非常脆。**强烈建议** 用 `uv` 或 `conda` 锁版本，并把 `pip list --format=freeze` 写进训练目录的元数据。我们见过太多次「同样代码，换台机器就 NaN」的故事，根因都是某个 transitive dependency 偷偷升级了。

## 推荐的硬件配置

| 教程模块 | 最小可跑配置 | 推荐配置 |
|---|---|---|
| 第 3 章 SFT 示例（0.5B） | 1× 24G | 1× A100 80G |
| 第 4 章 RM 示例（0.5B） | 1× 24G | 1× A100 80G |
| 第 5 章 PPO 示例（1B） | 1× 40G | 1× A100 80G |
| 第 6 章 DPO 示例（1B） | 1× 24G | 1× A100 80G |
| 第 8-9 章框架对比（7B+） | 8× A100 80G | 8× H100 80G |

对于完全没有 GPU 的读者，建议在 [Colab Pro](https://colab.research.google.com)（A100 40G）或 [Modal](https://modal.com) / [RunPod](https://runpod.io) 等按小时计费云上跑示例。

## 一份能跑起来的最小环境

```bash
# 1. 装 Python 与基础工具（建议用 uv）
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv .venv --python 3.10
source .venv/bin/activate

# 2. 装 PyTorch（按你的 CUDA 版本）
uv pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# 3. 装核心库
uv pip install \
    transformers==4.46.0 \
    accelerate==1.0.1 \
    trl==0.12.0 \
    datasets==3.0.0 \
    peft==0.13.0 \
    deepspeed==0.15.4 \
    bitsandbytes==0.44.0 \
    sentencepiece \
    wandb

# 4. 装 flash-attn（编译可能需要 5-10 分钟）
uv pip install flash-attn==2.6.3 --no-build-isolation

# 5. 装 vLLM（用于 rollout 加速）
uv pip install vllm==0.6.3

# 6. （可选）装 OpenRLHF 或 veRL
uv pip install openrlhf==0.4.0
# 或
git clone https://github.com/volcengine/verl && cd verl && pip install -e .
```

## 验证安装

```python
# verify.py
import torch
print("CUDA:", torch.cuda.is_available(), "| device count:", torch.cuda.device_count())
print("PyTorch:", torch.__version__)

import transformers, trl, accelerate, peft
print("transformers:", transformers.__version__)
print("trl:", trl.__version__)
print("accelerate:", accelerate.__version__)
print("peft:", peft.__version__)

try:
    from flash_attn import flash_attn_func
    print("flash-attn: OK")
except ImportError:
    print("flash-attn: NOT installed (训练会慢但不致命)")

try:
    import vllm
    print("vllm:", vllm.__version__)
except ImportError:
    print("vllm: NOT installed (PPO 章节示例需要)")
```

## 模型与数据集准备

示例统一使用以下小模型，方便单卡复现：

| 用途 | 模型 | 大小 |
|---|---|---|
| SFT / RM base | `Qwen/Qwen2.5-0.5B` | 0.5B |
| PPO / DPO policy | `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B |
| 大规模实验 | `meta-llama/Llama-3.1-8B-Instruct` | 8B |

数据集：
- SFT：`HuggingFaceH4/ultrachat_200k`（subset）
- 偏好：`HuggingFaceH4/ultrafeedback_binarized`（DPO/RM 通用）
- PPO prompt 池：`HuggingFaceH4/instruction-dataset`

下载：

```bash
huggingface-cli login   # 如果模型受 license 限制
huggingface-cli download Qwen/Qwen2.5-0.5B --local-dir ./models/qwen2.5-0.5b
huggingface-cli download HuggingFaceH4/ultrafeedback_binarized --repo-type dataset --local-dir ./data/ultrafeedback
```

## 关于代码引用

后续章节里所有 `trl/trainer/xxx.py:NN` 这样的引用，对应的是 TRL `v0.12.0` 的源码。更新版本里行号可能漂移，但类与函数名一般不变，按符号搜索即可。

OpenRLHF 与 veRL 同理，分别按 `v0.4.0` 与 `v0.2.0` 引用。

## 延伸阅读

- [HuggingFace TRL 安装文档](https://huggingface.co/docs/trl/installation)
- [OpenRLHF README](https://github.com/OpenRLHF/OpenRLHF)
- [vLLM 安装指南](https://docs.vllm.ai/en/latest/getting_started/installation.html)
