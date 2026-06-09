# Minimal DPO Example

5k UltraFeedback 偏好对，**LoRA + 单张 24G 卡** 训 1.5B policy。

## 运行

```bash
pip install "trl>=0.12" "peft>=0.13" "transformers>=4.46" accelerate
python train.py
```

## 预期结果

- 40-60 分钟训完
- train/loss 从 0.693 (= log 2) 下降到 0.3-0.5
- train/rewards/accuracies 从 0.5 升到 0.7+
- train/rewards/margins 升到 1-3
- 输出在 `./out-dpo/`（仅 LoRA adapter，~150MB）

## merge LoRA 后部署

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "./out-dpo")
merged = model.merge_and_unload()
merged.save_pretrained("./out-dpo-merged")
```

merged 目录是标准 HF 格式，可直接用 vLLM serve。

## 健康曲线

W&B / TensorBoard 上：
- `loss` ↓ 平稳
- `rewards/accuracies` ↑ 0.5 → 0.7
- `rewards/margins` ↑ 0 → 1-3
- `logps/chosen` 与 `logps/rejected` **都缓慢下降**（DPO 已知现象，正常）

## 对应教程章节

- [6.1 DPO 推导](../../docs/06-dpo/01-dpo-derivation.md)
- [6.2 代码剖析：TRL DPOTrainer](../../docs/06-dpo/02-trl-dpo-walkthrough.md)
- [9.2 LoRA / QLoRA / PEFT 在 RLHF 中的用法](../../docs/09-engineering/02-lora-peft.md)
