# 9.2 LoRA / QLoRA / PEFT 在 RLHF 中的用法

LoRA（Low-Rank Adaptation）是把 RLHF 从"数据中心专属"带到"消费级 GPU 也能玩"的关键技术。下面是它在 RLHF 各阶段的具体配方。

## LoRA 一句话回顾

冻结原模型权重 $W \in \mathbb{R}^{d \times k}$，加上一个低秩增量：

$$
W' = W + \Delta W, \quad \Delta W = B A, \quad B \in \mathbb{R}^{d \times r}, \; A \in \mathbb{R}^{r \times k}
$$

$r$ 通常 8 – 128，参数量从 $dk$ 降到 $r(d+k)$。对 7B 模型，全参 7B，LoRA 通常 30M – 200M。

## LoRA 在 RLHF 各阶段

### SFT-LoRA

最经典用法。`peft` + `transformers` 直接支持：

```python
from peft import LoraConfig, get_peft_model
peft_config = LoraConfig(
    r=64, lora_alpha=128, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, peft_config)
model.print_trainable_parameters()
# trainable params: 161,480,704 || all params: 7,505,162,240 || trainable: 2.15%
```

效果：通常 95-99% 的全参微调质量，1-2% 训练参数。

### RM-LoRA

RM 用 LoRA 同样可以，但 **`score` 线性层必须全参训**（新加的 head，必须学）：

```python
peft_config = LoraConfig(
    r=32, lora_alpha=64,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    modules_to_save=["score"],         # ← 关键
    task_type="SEQ_CLS",
)
```

### DPO-LoRA（最常用）

DPO 用 LoRA 是当下消费级 RLHF 的主流：

```python
peft_config = LoraConfig(
    r=64, lora_alpha=128, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    task_type="CAUSAL_LM",
)

trainer = DPOTrainer(
    model=base_model,
    ref_model=None,                    # ← 关键：不传 ref_model
    args=config,
    train_dataset=ds,
    processing_class=tok,
    peft_config=peft_config,
)
```

**为什么 ref_model=None**：DPOTrainer 检测到 model 是 PEFT model 时，**用 "disable adapter" 的方式获得 reference**。即同一份 base 权重，开 adapter 是 policy，关 adapter 是 reference。**显存省一半**。

实现代码 `trl/trainer/dpo_trainer.py`：

```python
# 简化
def concatenated_forward(self, model, batch):
    # policy forward
    policy_logps = ...
    
    # reference forward — 用 adapter disabled
    with self.null_ref_context():
        ref_logps = ...
    return policy_logps, ref_logps

def null_ref_context(self):
    return contextlib.nullcontext() if self.ref_model is not None \
        else self.accelerator.unwrap_model(self.model).disable_adapter()
```

> 工业实践：DPO + LoRA + Qwen-7B 在**单张 24G 4090** 上能跑。这是个让人惊叹的进步——一年前 7B DPO 还需要 A100。

### PPO-LoRA

PPO + LoRA 也可以但更复杂，因为有 critic：

1. Actor：base + LoRA adapter
2. Reference：base（adapter disabled）
3. Reward：单独训好的 RM（可以也是 LoRA）
4. Critic：base + 另一个 LoRA adapter（与 actor 不同）

trl 的 PPOTrainer 在 0.12+ 对 LoRA 支持仍有 corner case，建议参考最新文档。OpenRLHF 在 `--lora_rank` flag 下支持。

## QLoRA：4-bit 量化 + LoRA

QLoRA = base model **4-bit 量化** + LoRA adapter（仍 bf16）。进一步省显存：

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)

# 准备 4-bit 模型进行 LoRA 训练
from peft import prepare_model_for_kbit_training
base_model = prepare_model_for_kbit_training(base_model)
model = get_peft_model(base_model, peft_config)
```

效果：
- 7B 模型推理 + LoRA 训练在 16G 显存内可跑
- 训练比 bf16 LoRA 慢 30-50%（反量化开销）
- 质量损失通常 < 1% （NF4 + double quant）

## 超参经验

| 超参 | 典型值 | 备注 |
|---|---|---|
| `r` | 16 – 128 | 越大越接近全参，64 是甜点 |
| `lora_alpha` | 通常 = 2r | scaling factor，影响有效 LR |
| `lora_dropout` | 0.0 – 0.1 | 大模型 0.0；小模型 0.05 |
| `target_modules` | 所有 linear / 仅 attn | 全 linear 效果好，attn-only 省 30% 参数 |
| `learning_rate` | 1e-4 – 3e-4 | LoRA 用 **比全参大 10-30x** 的 LR |

> 工业实践：
> - LoRA 的 LR 一定要比全参微调大。全参用 2e-5，LoRA 用 2e-4 是个安全起点
> - `lora_alpha = 2r` 是 paper convention，实测 `alpha = r` 也好用
> - target_modules 列全部 linear 几乎总是更好（7B 模型多算 1% 参数），除非显存紧

## merge：训完合并回 base

```python
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged-model")
```

merge 后模型与全参微调结果**形式上等价**，可以直接用 vLLM serving。

注意：QLoRA 不能 merge（base 是 4-bit），要先 dequantize 或保留 adapter 分发。

## 多个 LoRA 切换：PEFT 的彩蛋

PEFT 支持给同一 base 装多个 adapter，可热切换：

```python
model.add_adapter(adapter_name="domain_a", peft_config=...)
model.add_adapter(adapter_name="domain_b", peft_config=...)

model.set_adapter("domain_a")    # 用 a
output_a = model(...)
model.set_adapter("domain_b")    # 切到 b
output_b = model(...)
```

工业场景：
- 一个 base + 多个 task adapter（推理时按用户/场景切）
- A/B 测试：同时部署两个 adapter，路由分流

vLLM v0.3+ 支持 multi-LoRA serving，运行时切换无停机。

## RLHF + LoRA 完整流程（最小成本）

8G – 24G 单卡可跑：

```
1. 下 base model (Qwen-1.5B 或更小)
2. SFT-LoRA   → adapter_sft
3. 偏好数据预处理
4. DPO-LoRA   → adapter_dpo  (注意：base + adapter_sft merge 后做 DPO 的 base)
5. merge      → final.bin
6. 评估 (MT-Bench / 自建 eval set)
```

这就是开源社区(OpenAssistant / NoRobots / Tülu)的标准入门路径。

## 一个坑：LoRA + DeepSpeed ZeRO-3

ZeRO-3 与 PEFT/LoRA 结合时偶有 bug——adapter 没 register 进 zero3 fragment manager。症状：训完看 W&B loss 看似正常，但 save 后加载，发现 adapter 是随机初始化的（没训）。

**Workaround**：
- 用 `accelerate` 0.30+ 与 `peft` 0.10+
- 在 DeepSpeed config 显式：`"zero3_init_flag": false`（不让 zero3 立即分片）
- 必要时降到 ZeRO-2（LoRA 训练量小，ZeRO-2 也够）

## 何时 **不** 用 LoRA

- 模型 < 1B：全参微调更简单且几乎不省时
- 大幅度 alignment（如从 base 直接 RLHF）：LoRA 容量可能不够
- 蒸馏新能力：LoRA 学新能力的容量有限
- 长 context fine-tune（128k+）：LoRA 训出的长 context 能力有时退化

## 延伸阅读

- 论文：Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
- 论文：Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023
- 文档：[peft 官方](https://huggingface.co/docs/peft)
- 博客：HuggingFace, *Making LLMs Even More Accessible with bitsandbytes, 4-bit Quantization, and QLoRA*
- 代码：`peft/src/peft/tuners/lora/layer.py`（LoRA 层实现）
