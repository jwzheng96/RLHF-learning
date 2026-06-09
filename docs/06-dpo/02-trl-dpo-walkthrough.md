# 6.2 代码剖析：TRL DPOTrainer

本节走读 [`trl/trainer/dpo_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/dpo_trainer.py)，TRL 里 DPO 的实现。

## 入口

```python
from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained("./sft-qwen-1.5b")
tok.pad_token = tok.eos_token

policy = AutoModelForCausalLM.from_pretrained("./sft-qwen-1.5b", torch_dtype=torch.bfloat16)
# Reference 可以传 None — TRL 会自动 deepcopy 一份并冻结
# 但显式传更清晰
ref_policy = AutoModelForCausalLM.from_pretrained("./sft-qwen-1.5b", torch_dtype=torch.bfloat16)

ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")

config = DPOConfig(
    output_dir="./dpo-qwen-1.5b",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-7,                    # ← DPO 用极小 LR
    bf16=True,
    beta=0.1,
    loss_type="sigmoid",                   # 经典 DPO；也可选 ipo / hinge / kto_pair 等
    max_length=2048,
    max_prompt_length=1024,
    eval_strategy="steps",
    eval_steps=500,
)

trainer = DPOTrainer(
    model=policy,
    ref_model=ref_policy,
    args=config,
    train_dataset=ds,
    processing_class=tok,
)
trainer.train()
```

数据集字段约定（TRL 0.12+）：`{"prompt": str, "chosen": str, "rejected": str}` 或 message list 格式。

## DPOConfig 的关键参数

| 字段 | 默认 | 含义 |
|---|---|---|
| `beta` | 0.1 | DPO 温度 |
| `loss_type` | "sigmoid" | DPO 变体（详见下） |
| `label_smoothing` | 0.0 | cDPO 平滑系数 |
| `rpo_alpha` | None | DPO + α·SFT 正则 |
| `max_length` | None | prompt+response 最大长度 |
| `max_prompt_length` | None | prompt 最大长度（防 truncation 把 chosen 砍掉） |
| `reference_free` | False | 不用 ref（变 SimPO-like，少见） |
| `precompute_ref_log_probs` | False | 提前算 ref 的 logp，省下每 step 一次 forward |

### `loss_type` 支持的变体

| 取值 | 算法 |
|---|---|
| `sigmoid` | 经典 DPO |
| `ipo` | IPO（Azar et al., 2023） |
| `hinge` | hinge loss 变体 |
| `kto_pair` | KTO 的 pairwise 退化 |
| `bco_pair` | BCO（Binary Cross-Entropy Optimization） |
| `nca_pair` | NCA |
| `aot_pair` / `aot` | AOT |
| `apo_zero` / `apo_down` | APO |

详见第 7 章。

## 数据预处理：`DPODataCollatorWithPadding`

`trl/trainer/utils.py`。把 (prompt, chosen, rejected) 三元组 tokenize：

```python
# 简化
def tokenize_row(feature, tokenizer, max_length, max_prompt_length, ...):
    prompt = feature["prompt"]
    chosen = feature["chosen"]
    rejected = feature["rejected"]
    
    prompt_tokens   = tokenizer(prompt,   add_special_tokens=False)
    chosen_tokens   = tokenizer(chosen,   add_special_tokens=False)
    rejected_tokens = tokenizer(rejected, add_special_tokens=False)
    
    # 处理 max length：优先截 prompt
    if len(prompt_tokens) + len(chosen_tokens) > max_length:
        prompt_tokens = prompt_tokens[-(max_length - len(chosen_tokens)):]
    if len(prompt_tokens) + len(rejected_tokens) > max_length:
        prompt_tokens = prompt_tokens[-(max_length - len(rejected_tokens)):]
    
    # 拼接并构造 labels（prompt 部分 -100）
    chosen_input_ids   = prompt_tokens + chosen_tokens + [eos]
    chosen_labels      = [-100]*len(prompt_tokens) + chosen_tokens + [eos]
    
    rejected_input_ids = prompt_tokens + rejected_tokens + [eos]
    rejected_labels    = [-100]*len(prompt_tokens) + rejected_tokens + [eos]
    
    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_input_ids,
        "rejected_labels": rejected_labels,
        ...
    }
```

注意：**两个 sequence 共享同一个 prompt prefix**，但 chosen / rejected 不同——意味着每个 batch 实际跑 2B 次 forward。

## 核心 loss：`DPOTrainer.dpo_loss`

源码精简：

```python
def dpo_loss(self, policy_chosen_logps, policy_rejected_logps,
             reference_chosen_logps, reference_rejected_logps):
    """
    所有输入形状: [B]   每个样本一个 sum-log-prob (over response tokens)
    """
    pi_logratios  = policy_chosen_logps    - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    
    logits = pi_logratios - ref_logratios          # [B]
    
    if self.loss_type == "sigmoid":
        losses = (
            -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
            - F.logsigmoid(-self.beta * logits) * self.label_smoothing
        )
    elif self.loss_type == "ipo":
        # IPO: (logits - 1/(2β))^2
        losses = (logits - 1 / (2 * self.beta)) ** 2
    elif self.loss_type == "hinge":
        losses = torch.relu(1 - self.beta * logits)
    # ... 其它分支
    
    chosen_rewards   = self.beta * (policy_chosen_logps   - reference_chosen_logps).detach()
    rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps).detach()
    
    return losses, chosen_rewards, rejected_rewards
```

关键观察：`logits = (πθ_c - πθ_r) - (πref_c - πref_r)`，正是上一节推导出的 `(π_θ/π_ref) chosen vs rejected` 的 log ratio 差。

`sigmoid` 分支带 label_smoothing 正是 cDPO（conservative DPO）：把假设 chosen 标对的概率从 1 平滑成 0.9-1.0，对噪声鲁棒。

## 4 次前向？2 次？

每个 (chosen, rejected) 对需要：
- policy 在 chosen 上的 logp
- policy 在 rejected 上的 logp
- ref 在 chosen 上的 logp
- ref 在 rejected 上的 logp

= **4 次 forward**。

TRL 的两个优化：

### 1. Concat 减半
把 chosen 和 rejected 拼在一个 batch 里送 forward，**变 2 次**：

```python
def concatenated_forward(self, model, batch):
    # 把 chosen 和 rejected 拼起来
    concat_input_ids = torch.cat([batch["chosen_input_ids"], batch["rejected_input_ids"]])
    concat_labels    = torch.cat([batch["chosen_labels"],    batch["rejected_labels"]])
    
    logits = model(concat_input_ids).logits
    all_logps = self._get_batch_logps(logits, concat_labels)
    
    chosen_logps   = all_logps[:batch_size]
    rejected_logps = all_logps[batch_size:]
    return chosen_logps, rejected_logps
```

### 2. precompute_ref_log_probs

把 reference 的 logp **预先算好**，缓存进数据集。训练时只算 policy forward——**变 1 次 forward**。

代价：训练前要扫一遍数据，且 reference 不能动（不能用 LoRA reference）。

```python
config = DPOConfig(precompute_ref_log_probs=True)
trainer = DPOTrainer(model, ref_model=ref_policy, args=config, ...)
trainer.train()
```

> 工业实践：`precompute_ref_log_probs` 在数据 < 10w 且 reference 是静态时强烈推荐，能省 30-50% 训练时间。但占额外硬盘（每条样本多存 2 个 float 向量）。

## Reference 怎么处理（重要）

DPOTrainer 支持三种 reference：

1. **显式 `ref_model`**：传一个独立 model。最简单，但占双倍权重显存。
2. **`ref_model=None` + 普通 model**：内部 deepcopy 一份并冻结。等价 1。
3. **`ref_model=None` + LoRA model**：DPOTrainer 检测到 model 是 PEFT model，会通过 **禁用 adapter** 来获得 reference。**只占一份 base 权重**，显存最优。

LoRA + DPO 是工业实践的主流路径——8B 模型单卡可训。配置：

```python
from peft import LoraConfig
peft_config = LoraConfig(r=64, lora_alpha=128, ...)

trainer = DPOTrainer(
    model=policy,
    ref_model=None,         # ← 不传
    args=config,
    train_dataset=ds,
    processing_class=tok,
    peft_config=peft_config,
)
# DPOTrainer 内部自动：with model.disable_adapter(): ref_logp = ...
```

## 监控指标

TRL DPO 默认 log：

| 指标 | 含义 |
|---|---|
| `train/loss` | DPO loss |
| `train/rewards/chosen` | β·(π_θ - π_ref) chosen |
| `train/rewards/rejected` | β·(π_θ - π_ref) rejected |
| `train/rewards/accuracies` | (r_chosen > r_rejected) 比例 |
| `train/rewards/margins` | rewards 差均值 |
| `train/logps/chosen` | π_θ 在 chosen 上的 logp |
| `train/logps/rejected` | π_θ 在 rejected 上的 logp |

健康曲线：

- `loss` ↓ 平稳下降
- `rewards/accuracies` ↑ 从 0.5 升到 0.7+
- `rewards/margins` ↑ 从 0 升到 1-5
- `logps/chosen` 和 `logps/rejected` 都缓慢下降（**这是 DPO 已知现象**，见 6.1 节失败模式 1），但 chosen 下降更慢

如果 `logps/chosen` 暴跌（< -50），说明 likelihood displacement 严重，加 `rpo_alpha=0.1`（SFT 正则）。

## 调试 checklist

1. **prompt 渲染**：打印一条 `tokenizer.decode(batch["chosen_input_ids"][0])`，看 chat template 对不对。
2. **labels mask**：`(batch["chosen_labels"] != -100).sum()` 应等于 response 部分的 token 数。
3. **第一步 loss**：未训练时 DPO loss 应约 `log(2) ≈ 0.693`（一半概率猜对）。如果是 5+，预处理有 bug。
4. **rewards/accuracies 是否上升**：前 100 step 应从 0.5 → 0.55+。不升降 LR。
5. **β scan**：默认 0.1 不行时，扫 [0.01, 0.05, 0.1, 0.3, 0.5]。

## 一个常见 bug：chat template 不一致

如果你的偏好数据集里 `chosen` / `rejected` 字段是 **完整渲染过的字符串**（包含 system + user + assistant），但 `prompt` 字段也是完整字符串，TRL 会试图拼接，结果出现重复 prompt。

**正确数据格式**（推荐）：

```json
{
  "prompt":   "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
  "chosen":   "Hello! How can I help?",
  "rejected": "What."
}
```

或用 message list：

```json
{
  "prompt":   [{"role": "user", "content": "Hi"}],
  "chosen":   [{"role": "assistant", "content": "Hello! How can I help?"}],
  "rejected": [{"role": "assistant", "content": "What."}]
}
```

TRL 0.12 起对两种都支持，**强烈建议用 message list 格式**，TRL 自动渲染 chat template，无需你手工拼。

## 从 0 到 1 跑通 DPO + LoRA

前置：已完成 SFT（或直接用现成的 instruct 模型作为 reference 与 init）。

**Step 1 · 数据准备**

```python
from datasets import load_dataset
ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
print(ds[0]["chosen"][-1]["content"][:120])
# "Sure, here are three concrete strategies to reduce server cold-start latency..."
print(ds[0]["rejected"][-1]["content"][:120])
# "Idk maybe just restart the server."
```

UltraFeedback binarized 已经是标准 `chosen/rejected` message list 格式，TRL 直接吃。

**Step 2 · 启动训练**

```bash
python examples/minimal-dpo/train.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --max_samples 5000 \
    --beta 0.1 \
    --lr 5e-7 \
    --batch_size 2 \
    --grad_accum 8
```

**Step 3 · 第一个 batch 的 sanity check**

```
[step  0] dpo_loss=0.6931  (= log 2, 期望初始值)
           rewards/chosen=0.000  rewards/rejected=0.000
           rewards/margin=0.000  rewards/accuracy=0.500
```

dpo_loss=0.6931 ≈ log 2 是 DPO 训练**必出现的正确初始值**——表示初始时 policy 与 ref 完全相同，BT sigmoid 输出 0.5。如果第一步 loss ≠ 0.693，说明 reference 没有冻结。

**Step 4 · 健康训练曲线**

| step | loss | accuracy | margin | logps/chosen | logps/rejected |
|---|---|---|---|---|---|
| 0    | 0.693 | 0.50 | 0.00 | -184.2 | -184.2 |
| 100  | 0.642 | 0.59 | 0.48 | -186.8 | -191.5 |
| 300  | 0.531 | 0.69 | 1.22 | -191.4 | -206.7 |
| 500  | 0.461 | 0.73 | 1.84 | -195.7 | -218.3 |
| 800  | 0.402 | 0.77 | 2.51 | -200.1 | -230.6 |

注意 `logps/chosen` 缓慢下降（≈ -184 → -200）是 DPO 的**正常 likelihood displacement**，不是 bug——只要 `rewards/margin` 一直在涨。

**Step 5 · merge 与部署**

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "./out-dpo")
merged = model.merge_and_unload()
merged.save_pretrained("./out-dpo-merged")
```

merged 后即可被 vLLM 直接 serve：

```bash
vllm serve ./out-dpo-merged --port 8000
```

## TRL DPO 问题速查

| 症状 | 可能根因 | 处置 |
|---|---|---|
| step 0 loss ≠ 0.693 | reference 没冻结 / chat template 不一致 | 检查 `peft_config + ref_model=None`；template 与 SFT 完全相同 |
| accuracy 不升 | LR 太小；β 过大 | LR 提到 1e-6；β 降到 0.05 |
| accuracy 飙到 95% 但生成差 | 过拟合（多 epoch） | 仅训 1 epoch；用 LoRA 限制参数 |
| `logps/chosen` 暴跌 < -50 | likelihood displacement 失控 | 加 `--rpo_alpha 0.1` (DPO + SFT 正则) |
| 生成无意义 | reference 与 base 不同 (用错模型) | reference 必须是 SFT 模型 |
| GPU 显存爆 | 双模型 + 全参 | 切 LoRA + `ref_model=None`；或 `precompute_ref_log_probs` |
| 与 PPO 等价但效果差 | 偏好数据 distribution shift | 用 on-policy / iterative DPO 重采 |

## DPO 训完的 sanity-check 生成

训完后用一组固定 prompt 做眼检：

```python
prompts = [
    "Explain attention mechanism in 3 sentences.",
    "我要在 RLHF 里用 DPO，给我一个具体配置建议。",
    "How do I handle a customer asking for a refund after 90 days?",
]
for p in prompts:
    ids = tok(tok.apply_chat_template([{"role":"user","content":p}],
                                      tokenize=False, add_generation_prompt=True),
              return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=200, do_sample=False)
    print("---")
    print(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True))
```

期待对比 SFT 原模型：
- 更短、更聚焦
- 更少 hedging（"I'm just an AI, but..." 之类）
- 多轮 follow-up 能力略增

## 延伸阅读

- 代码：[`trl/trainer/dpo_trainer.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/dpo_trainer.py)
- 代码：[`trl/trainer/dpo_config.py`](https://github.com/huggingface/trl/blob/v0.12.0/trl/trainer/dpo_config.py)
- 文档：[TRL DPOTrainer 官方文档](https://huggingface.co/docs/trl/dpo_trainer)
- 论文：Rafailov et al., *DPO*, NeurIPS 2023
- 博客：HuggingFace, *Aligning Language Models with Direct Preference Optimization*
