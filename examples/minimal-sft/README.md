# Minimal SFT Example

5k 样本的最小 SFT 示例，能在单张 24G 显卡跑完。

## 运行

```bash
pip install "trl>=0.12" "transformers>=4.46" "datasets>=3.0" accelerate bitsandbytes
python train.py --model_name Qwen/Qwen2.5-0.5B --max_samples 5000
```

可选加速：
```bash
pip install flash-attn --no-build-isolation
python train.py --flash_attn
```

## 预期结果

- 训练 30-60 分钟
- 训练 loss 从 ~2.5 降到 ~1.0
- 输出在 `./out-sft/`

## 验证

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("./out-sft")
model = AutoModelForCausalLM.from_pretrained("./out-sft").cuda()
inputs = tok.apply_chat_template(
    [{"role": "user", "content": "What is TCP?"}],
    add_generation_prompt=True,
    return_tensors="pt",
).cuda()
out = model.generate(inputs, max_new_tokens=200, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

## 对应教程章节

- [3.1 SFT 的目标与损失](../../docs/03-sft/01-sft-theory.md)
- [3.3 代码剖析：TRL SFTTrainer](../../docs/03-sft/03-trl-sft-walkthrough.md)
