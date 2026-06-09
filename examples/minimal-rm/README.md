# Minimal Reward Model Example

10k UltraFeedback 偏好对，单张 24G 卡训 0.5B reward model。

## 运行

```bash
python train.py --model_name Qwen/Qwen2.5-0.5B --max_samples 10000
```

## 预期结果

- 30-60 分钟训完
- eval/accuracy 应升到 ~0.7+
- eval/rewards/margins 应升到 1-3
- 输出在 `./out-rm/`

## 在 RewardBench 上评测

```bash
pip install rewardbench
rewardbench --model ./out-rm --batch_size 4
```

预期 (Qwen-0.5B baseline)：
- Chat: ~0.85
- Chat-Hard: ~0.40-0.50  
- Safety: ~0.65-0.75
- Reasoning: ~0.55-0.65

如果 Chat-Hard < 0.4，说明 RM 区分能力不足，加数据或换更大 base。

## 对应教程章节

- [4.1 偏好数据与 Bradley-Terry 模型](../../docs/04-reward-modeling/01-rm-theory.md)
- [4.3 代码剖析：TRL RewardTrainer](../../docs/04-reward-modeling/03-trl-rm-walkthrough.md)
