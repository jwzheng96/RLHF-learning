# 最小可运行示例

每个示例 < 300 行，单文件可读，可在单卡（24G – 40G）上跑完。

## 列表

| 示例 | 对应章节 | 显存 | 时长 |
|---|---|---|---|
| [`minimal-sft/`](./minimal-sft/) | 第 3 章 | 24G | 30-60 min |
| [`minimal-rm/`](./minimal-rm/) | 第 4 章 | 24G | 30-60 min |
| [`minimal-dpo/`](./minimal-dpo/) | 第 6 章 | 24G (LoRA) | 40-60 min |
| [`minimal-ppo/`](./minimal-ppo/) | 第 5 章 | 40G+ | 1-3 hr |

## 推荐学习顺序

```
1. minimal-sft         先把 SFT 跑通，得到 SFT 模型
2. minimal-rm          训出 reward model
3. minimal-dpo         用 DPO 跑出一个对齐模型（不依赖 RM/PPO）
4. minimal-ppo         （可选）用 SFT + RM 跑完整 PPO 流水线
```

## 公共依赖

```bash
pip install \
    "torch>=2.4" \
    "transformers>=4.46" \
    "datasets>=3.0" \
    "trl>=0.12" \
    "peft>=0.13" \
    "accelerate>=1.0" \
    "bitsandbytes>=0.44"

# 可选加速
pip install flash-attn --no-build-isolation
```

## 模型与数据

所有示例默认使用：
- **模型**：`Qwen/Qwen2.5-0.5B` / `Qwen/Qwen2.5-1.5B-Instruct`
- **SFT 数据**：`HuggingFaceH4/ultrachat_200k`
- **偏好数据**：`HuggingFaceH4/ultrafeedback_binarized`
- **Prompt 数据**：`HuggingFaceH4/instruction-dataset`

首次运行会自动从 HuggingFace Hub 下载。如果需要 mirror：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```
