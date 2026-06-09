# 3.1 SFT 的目标与损失

SFT（Supervised Fine-Tuning，监督微调）是 RLHF 三阶段的第一步，也是后面 RM / PPO / DPO 的「**起点**」。SFT 没做好，后面全白搭。

## 损失函数（与 Pretrain 唯一的差别）

SFT 仍然是自回归 cross-entropy，但只在 **assistant response** 部分计算 loss。

设一条样本是一段对话 $x$（包含 system + user 的 prompt）与 response $y = (y_1, \dots, y_T)$。SFT loss：

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})
$$

注意分母——这就是 **token-level 平均** 还是 **sample-level 平均** 的差别。两者训出的模型行为有微妙差异：

- **Token-level 平均**（除以 token 数）：每个 token 等权。短回答与长回答 token 数不同，长回答自然权重大。
- **Sample-level 平均**（每条样本归一化后再平均）：每条样本等权，避免长回答主导梯度。

TRL `SFTTrainer` 默认是 token-level（HF Trainer 标准做法）；OpenRLHF 在 SFT trainer 中提供 `sft_loss_type="sample"` 选项。

> 工业实践：如果你的训练集长度方差很大（如代码 + 短问答混训），**强烈建议** 用 sample-level，否则代码样本会把短问答的 loss 压成噪声。

## 三种 loss masking 形态

```
完整对话 = [SYS][USER1][AST1][USER2][AST2]
                          ^^^^^       ^^^^^
```

不同实现对 mask 范围的处理方式：

| 形态 | mask 范围 | 适用场景 |
|---|---|---|
| Completion only | 只算 last AST 的 token | 单轮指令微调 |
| Multi-turn | 算所有 AST 的 token | 多轮对话微调（最常见） |
| Full sequence | 算所有 token | 想顺便强化 prompt 模板的格式 |

代码层面，HuggingFace 的标准做法是用 `labels = input_ids.clone()`，然后把不想算 loss 的位置改成 `-100`：

```python
labels = input_ids.clone()
# 找到 assistant 之外的 token 区间，置为 -100
for span in non_assistant_spans:
    labels[span.start:span.end] = -100
```

`CrossEntropyLoss` 内部 `ignore_index=-100`，自动忽略。

详细实现见 TRL `trl/trainer/utils.py:DataCollatorForCompletionOnlyLM`：

```python
# 简化版
def __call__(self, examples):
    batch = super().__call__(examples)
    for i, example in enumerate(examples):
        # 找到 response template 在 input_ids 中的位置
        response_start = find_subsequence(batch["input_ids"][i], response_template_ids)
        # response_start 之前的 label 全部置 -100
        batch["labels"][i, :response_start] = -100
    return batch
```

## SFT 与 LM Pretrain 的统一视角

可以把 SFT 看作"**带 prompt-mask 的 Pretrain**"。代码上几乎可以复用 Pretrain 的训练循环，只需更换 collator。

这也是为什么 HuggingFace `Trainer` 一套代码同时支持 Pretrain / SFT / Continued Pretraining——它们的差异是数据层面的，不是优化层面的。

## 超参经验值

| 超参 | 典型值 | 说明 |
|---|---|---|
| Learning rate | 2e-5 ~ 5e-5（全参） / 1e-4 ~ 3e-4（LoRA） | 全参微调用很小的 LR |
| Batch size (tokens) | 0.5M – 2M | 越大越稳，但收益递减 |
| Epoch | 2 – 3 | 超过 3 通常过拟合 |
| LR schedule | cosine, warmup 3% | 标准做法 |
| Weight decay | 0.0 | 不要加 weight decay（会损害已学好的知识） |
| Gradient clipping | 1.0 | 防梯度爆炸 |
| Sequence length | 2048 – 8192 | 视数据长度分布 |
| Packing | 强烈推荐开 | 短样本拼接，提升 30-50% 吞吐 |

> 工业实践：很多团队的"SFT 不收敛"，根因是 **学习率太大**。我们见过用 1e-4 训 8B 全参 SFT 的，loss 一直振荡——降到 5e-6 立刻平滑。LR scan 总是值得的。

## 三个最容易踩的坑

### 坑 1：chat template 不匹配

base model 与 instruct model 用同一份数据训练，效果可能差 10+ 个百分点，因为前者的 tokenizer **没有定义** chat template，需要你手动设置：

```python
tokenizer.chat_template = "{% for m in messages %}..."
```

### 坑 2：BOS / EOS 漏加

`tokenizer.encode(text)` 默认行为不同模型不一致——LLaMA 加 BOS 不加 EOS；Qwen 两个都不加；GPT-2 都不加。一致性靠 `tokenizer.apply_chat_template(..., add_generation_prompt=False)`，**永远** 用这个 API 而不是手拼字符串。

### 坑 3：Packing 时 attention 串扰

把多条样本拼成一条 sample 提升吞吐，但如果不用 **document-level attention mask**，样本 A 会"看到"样本 B 的 token，造成隐性的数据污染。

正确做法：用 **flash-attn with variable length** (`flash_attn_varlen_func`)，把每个样本的边界传进去。TRL `SFTTrainer` 2024 年起默认开启此选项（`packing=True` + `dataset_kwargs={"append_concat_token": True}`）。

## 一个最小可运行 SFT loop

去掉所有抽象，SFT 训练循环本质就是这 20 行：

```python
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model.cuda()

opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
sched = get_cosine_schedule_with_warmup(opt, 100, 10000)
loader = DataLoader(my_dataset, batch_size=4, collate_fn=my_completion_only_collator)

model.train()
for step, batch in enumerate(loader):
    batch = {k: v.cuda() for k, v in batch.items()}
    out = model(**batch)            # labels 已经在 batch 里, -100 mask 已应用
    loss = out.loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()
    if step % 10 == 0:
        print(f"step {step} loss {loss.item():.4f}")
```

完整、能跑、加上分布式的版本在 [`examples/minimal-sft/`](../../examples/minimal-sft/)。

## 从 0 到 1 的 step-by-step 操作

下面是把一份 `messages` 格式的 JSONL 训成 SFT 模型的最短路径，约 30 分钟可在单卡 24G 上跑完。

**Step 1 · 数据准备**

```bash
huggingface-cli download HuggingFaceH4/ultrachat_200k \
    --repo-type dataset --local-dir ./data/ultrachat
head -1 ./data/ultrachat/data/train_sft-00000-of-00003.parquet | wc -c
```

数据集是 parquet，加载后每条记录有 `messages` 列：

```python
from datasets import load_dataset
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").select(range(3000))
print(ds[0]["messages"][:2])
# [
#   {"role": "user", "content": "Explain TCP three-way handshake."},
#   {"role": "assistant", "content": "TCP uses three packets to establish a reliable ..."}
# ]
```

**Step 2 · Tokenizer 渲染 chat template（必检）**

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
text = tok.apply_chat_template(ds[0]["messages"], tokenize=False, add_generation_prompt=False)
print(text[:200])
# <|im_start|>system
# You are a helpful assistant.<|im_end|>
# <|im_start|>user
# Explain TCP three-way handshake.<|im_end|>
# <|im_start|>assistant
# ...
```

如果输出里看不到 `<|im_start|>` 而是纯文本，说明 base model 的 tokenizer 没有内置 chat template，需要手动注册。

**Step 3 · 跑训练**

```bash
python examples/minimal-sft/train.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --max_samples 3000 \
    --epochs 2 \
    --batch_size 4 \
    --grad_accum 8 \
    --lr 2e-5 \
    --flash_attn
```

健康的训练日志大致如下：

```
step  10  loss 2.4180  lr 3.6e-06   tok/s 9.8k
step  20  loss 1.7321  lr 1.0e-05   tok/s 11.2k
step  50  loss 1.1864  lr 1.9e-05   tok/s 11.6k
step 100  loss 0.9742  lr 2.0e-05   tok/s 11.5k
step 200  loss 0.8541  lr 1.9e-05   tok/s 11.4k
step 400  loss 0.7833  lr 1.4e-05   tok/s 11.4k
[end of epoch 2] saved → ./out-sft
```

判定标准：
- 前 50 step loss 必须从 ~2.5 大幅下降到 ~1.5 以下，否则 LR / mask 出问题
- 末尾 loss 收敛在 0.6–1.0 区间属于正常
- tok/s 与 batch × seq_len × cards 成正比，远低于硬件理论值多半是 padding 浪费

**Step 4 · 生成测试（眼检）**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("./out-sft")
model = AutoModelForCausalLM.from_pretrained("./out-sft", torch_dtype="bfloat16").cuda()
prompt = tok.apply_chat_template(
    [{"role": "user", "content": "用三句话解释 PPO 是什么。"}],
    tokenize=False, add_generation_prompt=True,
)
ids = tok(prompt, return_tensors="pt").to("cuda")
out = model.generate(**ids, max_new_tokens=200, do_sample=False)
print(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True))
```

期望输出：完整的中文段落，3 句左右，能正确停止于 `<|im_end|>`。

## SFT 训练问题速查

下面是真实产线里反复出现的几类故障与对应处理：

| 症状 | 可能根因 | 处置 |
|---|---|---|
| loss 一直 >5 不下降 | tokenizer 不匹配 / chat template 错 | 打印一条 sample 的 input_ids 与 decode 结果对比 |
| loss 持续 NaN | LR 太大 / 数据含坏字节 / FP16 溢出 | LR 降一档；切 BF16；过滤异常长度样本 |
| eval 上 loss 远大于 train | 验证集 chat template 与训练不一致 | 统一用同一个 `apply_chat_template(add_generation_prompt=False)` |
| 生成时模型不停 | EOS 没学到 / labels mask 把 EOS mask 掉了 | 检查 collator：assistant 段末尾必须包含 `<|im_end|>` 且 label 不是 -100 |
| 生成时 "echo" 用户提问 | response 段起始位置找错，整段都 mask 了 | 用 `(labels != -100).sum()` 抽样验证 |
| 多轮训练后第一轮答案变差 | 多轮样本的早期 assistant 段被 mask 掉了 | 改用支持多轮的 collator（每段 assistant 都 unmask） |
| OOM 偶发 | 长尾样本超出 max_length | 数据预处理 strict truncate + 99 分位长度 + 安全余量 |

## 一个真实回归案例

某团队用 LLaMA-3-8B + UltraChat 训了一版 SFT，离线 eval 一切正常，上线后用户大量反馈"答完就接着替我提问"。

排查过程：

1. 检查模型生成：果然 assistant 段末尾接了 `<|start_header_id|>user<|end_header_id|>...`
2. 看 collator：response template 配置成了 `"<|start_header_id|>assistant<|end_header_id|>"`，但训练数据里 `apply_chat_template` 实际渲染出来的字符串首尾还多了 `\n\n`
3. 由于子串匹配没找到，`labels[i, :response_start]` 永远没有被 mask
4. 整段对话（含用户提问部分）都进了 loss → 模型把"接下来还会有用户提问"学了进来

修复：用 tokenizer.encode 出来的 token 序列匹配，不要硬编码字符串。**教训**：永远在第一个 batch 上 print labels mask，确认非 `-100` 数量在合理范围。

## 延伸阅读

- 论文：Chung et al., *Scaling Instruction-Finetuned Language Models*, 2022（FLAN-T5）
- 论文：Zhou et al., *LIMA: Less Is More for Alignment*, 2023（数据质量胜过数量）
- 代码：`trl/trainer/sft_trainer.py`（下一节深入剖析）
- 代码：`trl/trainer/utils.py:DataCollatorForCompletionOnlyLM`
