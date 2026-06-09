# 3.3 代码剖析：TRL SFTTrainer

直接读 [TRL `SFTTrainer`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/sft_trainer.py) 的核心实现路径。

## TRL 的整体结构

TRL 的 trainer 都继承自 HuggingFace `Trainer`，加上 RLHF 特有的步骤：

```
HuggingFace Trainer  (训练循环, accelerate, save/load, callbacks)
       ↓
SFTTrainer / RewardTrainer / PPOTrainer / DPOTrainer / GRPOTrainer
       ↓
TRL-specific data collator / loss / generation
```

`SFTTrainer` 最薄——主要工作是构造合适的 `Dataset` 和 `DataCollator`，loss 完全复用 HF 的 `Trainer.compute_loss`（其实就是 `model(**batch).loss`）。

## 入口：实例化

```python
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")

config = SFTConfig(
    output_dir="./sft-qwen-0.5b",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    bf16=True,
    max_seq_length=2048,
    packing=True,
    dataset_text_field="messages",     # 或自定义
)

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B",
    args=config,
    train_dataset=dataset,
    eval_dataset=None,
    processing_class=None,             # 自动从 model 取 tokenizer
)
trainer.train()
```

四个最重要参数：
- `dataset_text_field`：数据集里哪一列是文本。如果是 `messages` 这种结构化列，TRL 自动调 `apply_chat_template`。
- `max_seq_length`：截断与 packing 的目标长度。
- `packing`：是否启用 packing 提升吞吐。
- `formatting_func`：自定义把样本变成字符串的函数（覆盖 `dataset_text_field`）。

## 数据流：从 raw dataset 到 model input

`SFTTrainer.__init__` 里的关键逻辑（`trl/trainer/sft_trainer.py`，2024 重构后约 300 行内）：

```python
# 简化版的关键路径
if isinstance(dataset[0][self.dataset_text_field], list):
    # 是 messages 结构 → 渲染 chat template
    dataset = dataset.map(
        lambda ex: {"text": self.tokenizer.apply_chat_template(
            ex[self.dataset_text_field], tokenize=False
        )}
    )

# 分词
dataset = dataset.map(
    lambda ex: self.tokenizer(ex["text"], truncation=True,
                              max_length=self.max_seq_length),
    batched=True,
    remove_columns=dataset.column_names,
)

# Packing（如果启用）
if self.packing:
    dataset = pack_dataset(dataset, seq_length=self.max_seq_length)
```

`pack_dataset` 是关键工具，源码在 `trl/trainer/utils.py`：

```python
# 简化版（真实有 chunk 边界处理）
def pack_dataset(dataset, seq_length):
    all_ids = []
    for ex in dataset:
        all_ids.extend(ex["input_ids"] + [eos_id])
    packed = []
    for i in range(0, len(all_ids) - seq_length, seq_length):
        packed.append({"input_ids": all_ids[i:i+seq_length]})
    return Dataset.from_list(packed)
```

> 工业实践：这种 packing **没有保留样本边界**，等于让模型在「跨文档」位置看到无关上下文。对短样本性能影响不大；对推理类长样本（CoT）有时会伤效果。最新 TRL 提供 `packing_strategy="ffd"`（First-Fit-Decreasing）+ `attn_implementation="flash_attention_2"`，能保留样本边界。

## Loss masking：completion-only 模式

如果只想在 response 上算 loss（最常见），传 `DataCollatorForCompletionOnlyLM`：

```python
from trl import DataCollatorForCompletionOnlyLM
collator = DataCollatorForCompletionOnlyLM(
    response_template="<|im_start|>assistant\n",
    tokenizer=tokenizer,
)
trainer = SFTTrainer(..., data_collator=collator)
```

`DataCollatorForCompletionOnlyLM.__call__` 的核心（`trl/trainer/utils.py`，约 800 行处）：

```python
def __call__(self, examples):
    batch = self.tokenizer.pad(examples, return_tensors="pt")
    labels = batch["input_ids"].clone()
    response_template_ids = self.tokenizer.encode(
        self.response_template, add_special_tokens=False
    )
    for i in range(len(examples)):
        # 在 input_ids[i] 里找 response_template 的位置
        response_start = self._find_response_start(
            batch["input_ids"][i], response_template_ids
        )
        # 那之前全部 mask 成 -100
        labels[i, :response_start] = -100
    batch["labels"] = labels
    return batch
```

如果是多轮，找到 **每一段** assistant 起点，mask 中间的 user 部分。多轮版叫 `DataCollatorForCompletionOnlyLM` + 多模板（自己写）。

> 工业实践：response_template 一定要给 **完整的 special token 序列**，不能是「<|im_start|>assistant」字符串—— tokenizer 可能把它切成多个 token，匹配失败导致整批被 mask。**调试方法**：取一个 batch，打出 `labels[0]`，确认非 -100 的 token 正好覆盖 assistant 的回答。

## 训练循环：复用 HF Trainer

`SFTTrainer.training_step` 不重写——直接用 HF `Trainer`：

```python
def training_step(self, model, inputs):
    model.train()
    inputs = self._prepare_inputs(inputs)
    with self.compute_loss_context_manager():
        loss = self.compute_loss(model, inputs)
    loss = loss / self.args.gradient_accumulation_steps
    self.accelerator.backward(loss)
    return loss.detach()

def compute_loss(self, model, inputs):
    outputs = model(**inputs)
    return outputs.loss            # ← 就这一行
```

所以 `SFTTrainer` 的真正价值在「**前面的数据准备**」，loss 与 backward 都是 HuggingFace 的标准实现。

## NEFTune：免费的小幅 boost

TRL `SFTConfig` 支持 `neftune_noise_alpha`，在 embedding 上加噪：

$$
\tilde e = e + \alpha \cdot \frac{1}{\sqrt{L \cdot d}} \cdot U(-1, 1)
$$

NEFTune（NEur al noise + Fine-Tuning）论文报告在 AlpacaEval 能涨 5-10 个点。代价几乎为零。

代码位置 `trl/trainer/sft_trainer.py` 里的 `_activate_neftune`，本质是替换 embedding 层的 forward hook：

```python
def _activate_neftune(self, model):
    embed = model.get_input_embeddings()
    embed.neftune_noise_alpha = self.args.neftune_noise_alpha
    hook = embed.register_forward_hook(neftune_post_forward_hook)
```

`neftune_post_forward_hook` 在 train 模式下给 embedding 加 uniform 噪声。

> 工业实践：NEFTune 在数据量大时收益变小，**只对小数据微调（< 5w 样本）** 有明显效果。LIMA-scale 用基本必开；UltraChat 200k 上几乎看不到差异。

## LoRA 集成

`SFTTrainer` 接受 `peft_config`：

```python
from peft import LoraConfig
peft_config = LoraConfig(
    r=64, lora_alpha=128, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    task_type="CAUSAL_LM",
)
trainer = SFTTrainer(..., peft_config=peft_config)
```

TRL 内部会 `get_peft_model(model, peft_config)` 包一层。保存时只保存 adapter，方便分发。

## 调试 checklist

按顺序排查问题：

1. **打印一个样本**：`print(tokenizer.decode(batch['input_ids'][0]))`，看 chat template 渲染是否正确。
2. **打印 labels**：`print((batch['labels'][0] != -100).sum())`，确认 unmasked token 数合理（不是 0，不是全长度）。
3. **第一个 batch 的 loss**：未训练时 SFT loss 通常在 2-3 之间；如果是 10+，多半 tokenizer 错了。
4. **学习曲线**：前 100 step loss 应明显下降；不降的话先降 LR 一个量级。
5. **生成测试**：每 epoch 末尾用 `trainer.model.generate(...)` 跑一条样本，眼检风格是否正常。

## 一个常见 bug：generation_prompt

`apply_chat_template(..., add_generation_prompt=True)` 会在末尾加 `<|im_start|>assistant\n` 准备让模型续写。**训练时千万不要加**（会导致 EOS 之后还有 prompt token，浪费 loss budget 且产生 echo）。**推理时一定要加**（不然模型不知道该接什么 role）。

```python
# 训练
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
# 推理
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
```

## 延伸阅读

- 代码：[`trl/trainer/sft_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/sft_trainer.py)
- 代码：[`trl/trainer/utils.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/utils.py) 中的 `DataCollatorForCompletionOnlyLM` 与 `pack_dataset`
- 论文：Jain et al., *NEFTune: Noisy Embeddings Improve Instruction Finetuning*, 2023
- 文档：[TRL SFTTrainer 官方文档](https://huggingface.co/docs/trl/sft_trainer)
