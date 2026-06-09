# 4.3 代码剖析：TRL RewardTrainer

本节通读 [`trl/trainer/reward_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/reward_trainer.py)，并演示如何在 `UltraFeedback` 上跑出一个能用的 RM。

## 入口

```python
from trl import RewardTrainer, RewardConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen2.5-0.5B", num_labels=1, torch_dtype=torch.bfloat16
)
model.config.pad_token_id = tok.pad_token_id

ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")

config = RewardConfig(
    output_dir="./rm-qwen-0.5b",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    learning_rate=5e-6,
    bf16=True,
    max_length=2048,
    remove_unused_columns=False,
    eval_strategy="steps",
    eval_steps=500,
)

trainer = RewardTrainer(
    model=model,
    args=config,
    train_dataset=ds,
    processing_class=tok,
)
trainer.train()
```

数据集字段约定（TRL 0.12+）：每条样本必须有 `chosen` 和 `rejected` 两列，可以是字符串（已渲染好 chat template）或 message list。

## 数据 collator：`RewardDataCollatorWithPadding`

源码位置：`trl/trainer/utils.py`。核心做的事：

```python
# 简化版
class RewardDataCollatorWithPadding:
    def __call__(self, features):
        chosen_features = []
        rejected_features = []
        for f in features:
            chosen_features.append({
                "input_ids": f["chosen_input_ids"],
                "attention_mask": f["chosen_attention_mask"],
            })
            rejected_features.append({
                "input_ids": f["rejected_input_ids"],
                "attention_mask": f["rejected_attention_mask"],
            })
        batch_chosen   = self.tokenizer.pad(chosen_features,   return_tensors="pt")
        batch_rejected = self.tokenizer.pad(rejected_features, return_tensors="pt")
        return {
            "input_ids_chosen":      batch_chosen["input_ids"],
            "attention_mask_chosen": batch_chosen["attention_mask"],
            "input_ids_rejected":    batch_rejected["input_ids"],
            "attention_mask_rejected": batch_rejected["attention_mask"],
            "return_loss": True,
        }
```

注意：**chosen 与 rejected 单独 pad**。它们长度通常不同（rejected 可能更长或更短），所以分两个 batch 处理，最后送 model 两次。

## Loss：`RewardTrainer.compute_loss`

源码核心（精简）：

```python
def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    rewards_chosen = model(
        input_ids=inputs["input_ids_chosen"],
        attention_mask=inputs["attention_mask_chosen"],
    )["logits"]

    rewards_rejected = model(
        input_ids=inputs["input_ids_rejected"],
        attention_mask=inputs["attention_mask_rejected"],
    )["logits"]

    if "margin" in inputs:
        loss = -F.logsigmoid(rewards_chosen - rewards_rejected - inputs["margin"]).mean()
    else:
        loss = -F.logsigmoid(rewards_chosen - rewards_rejected).mean()

    if self.args.center_rewards_coefficient is not None:
        # 把 reward 中心化（让训练后 mean ≈ 0）
        loss = loss + self.args.center_rewards_coefficient * \
               ((rewards_chosen + rewards_rejected) ** 2).mean()

    if return_outputs:
        return loss, {"rewards_chosen": rewards_chosen, "rewards_rejected": rewards_rejected}
    return loss
```

三件事：
1. **两次前向**：分别拿 chosen 和 rejected 的 logits（即 scalar reward）。
2. **BT loss**：`-logsigmoid(r_c - r_l)`。
3. **可选 centering**：`center_rewards_coefficient` 加一项 `(r_c + r_l)^2`，让训练后 reward 分布以 0 为中心。这是 TRL 在 LLaMA-2 论文之后引入的 trick——便于 PPO 阶段的 advantage 标准化。

## 数据预处理：自动 tokenize

`RewardTrainer` 在 `_prepare_dataset` 里自动把 `chosen` / `rejected` 字段 tokenize：

```python
# 简化版
def _tokenize(batch, tokenizer, max_length):
    new_examples = {
        "input_ids_chosen": [], "attention_mask_chosen": [],
        "input_ids_rejected": [], "attention_mask_rejected": [],
    }
    for chosen, rejected in zip(batch["chosen"], batch["rejected"]):
        tokenized_c = tokenizer(chosen, truncation=True, max_length=max_length)
        tokenized_r = tokenizer(rejected, truncation=True, max_length=max_length)
        new_examples["input_ids_chosen"].append(tokenized_c["input_ids"])
        new_examples["attention_mask_chosen"].append(tokenized_c["attention_mask"])
        new_examples["input_ids_rejected"].append(tokenized_r["input_ids"])
        new_examples["attention_mask_rejected"].append(tokenized_r["attention_mask"])
    return new_examples
```

如果 `chosen` / `rejected` 是 message list，TRL 会先调 `apply_chat_template` 渲染。

## 关键超参对应表

| `RewardConfig` 字段 | 默认 | 含义 |
|---|---|---|
| `max_length` | None | 序列最大长度。**必须设**，否则长样本爆显存 |
| `center_rewards_coefficient` | None | reward 中心化系数。建议 0.01 |
| `dataset_num_proc` | None | 数据预处理并行数，加速 tokenize |
| `disable_dropout` | True | 强制关闭 dropout，更稳定 |
| `remove_unused_columns` | False | **必须 False**，TRL 需要 chosen/rejected 列 |

`disable_dropout=True` 这一项的设计有趣——RM 本质是分类器但训练量很小，dropout 会引入随机性导致 loss 噪声大。关掉是经验之选。

## 监控与评估

`RewardTrainer.evaluate` 默认计算：

- `eval/accuracy = mean(r_chosen > r_rejected)`
- `eval/loss`
- `eval/rewards/margin = mean(r_chosen - r_rejected)`
- `eval/rewards/chosen`, `eval/rewards/rejected`

TensorBoard / W&B 应该看到：

```
train/loss          ↓ 平稳下降
eval/accuracy       ↑ 70-80% 后趋稳
eval/margin         ↑ 0.5 → 2.0 范围
train/rewards/chosen   逐渐与 rejected 拉开
```

**警告信号**：
- accuracy 在 90%+ 但 PPO 后效果差 → 过拟合
- margin 飙到 10+ → reward scaling 失控，PPO 会爆
- chosen reward 大幅负数而 rejected 大幅正数 → label 反了（真有人犯过这错）

## 评估在 RewardBench

```python
# 假设你训好了 ./rm-qwen-0.5b
import subprocess
subprocess.run(["rewardbench", "--model", "./rm-qwen-0.5b", "--batch_size", "4"])
```

输出会落到 `./results/rewardbench/<run-name>/results.json`。

## 一个常见 bug：pad_token_id 未设

```python
model.config.pad_token_id = tok.pad_token_id   # ← 必须做
```

`AutoModelForSequenceClassification` 用 `pad_token_id` 找最后一个非 pad 位置作为 pooling 位置。如果没设（很多 Qwen / Llama tokenizer 默认无 pad token），它会 fallback 到 `eos_token_id` 或最后一个位置——多数情况能跑但**得到的 reward 实际是 token 0 的**，全乱套。

正确做法：

```python
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
    tok.pad_token_id = tok.eos_token_id
model.config.pad_token_id = tok.pad_token_id
```

## LoRA 训 RM

完全可以，且推荐——RM 训练量小，LoRA 几乎没有 quality drop。

```python
from peft import LoraConfig
peft_config = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    modules_to_save=["score"],         # ← 关键，score head 必须全参训
    task_type="SEQ_CLS",
)
trainer = RewardTrainer(..., peft_config=peft_config)
```

注意 `modules_to_save=["score"]`——score head 是新增的，必须完整训练，不能用 LoRA 包。

## 与 PPO 的对接

训完 RM 怎么用？最简单的方法是在 PPO 阶段 load 它：

```python
from trl import PPOConfig, PPOTrainer
from transformers import AutoModelForSequenceClassification

reward_model = AutoModelForSequenceClassification.from_pretrained(
    "./rm-qwen-0.5b", torch_dtype=torch.bfloat16
).cuda().eval()

# PPO loop 里
with torch.no_grad():
    scores = reward_model(input_ids=full_seq).logits.squeeze(-1)
```

OpenRLHF 进一步把 reward model 跑在独立的 Ray actor 上（详见 5.4 / 8.2），训练侧不持有 RM 参数。

## 延伸阅读

- 代码：[`trl/trainer/reward_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/reward_trainer.py)
- 代码：[`trl/trainer/utils.py:RewardDataCollatorWithPadding`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/utils.py)
- 文档：[TRL RewardTrainer 官方文档](https://huggingface.co/docs/trl/reward_trainer)
- 论文：Touvron et al., *Llama 2: Open Foundation and Fine-Tuned Chat Models*, 2023（margin term 出处）
