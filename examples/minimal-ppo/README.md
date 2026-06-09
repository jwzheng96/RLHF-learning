# Minimal PPO Example

最小 PPO 示例。需要 40G+ 显存（4 个模型同时驻留）。

## 前置

依赖前两个示例的产物：
1. `../minimal-rm/` 已训出 `./out-rm/`
2. （推荐）`../minimal-sft/` 已训出 `./out-sft/` 作为 policy_path

如果跳过 SFT，可以直接用 `Qwen/Qwen2.5-1.5B-Instruct` 作 policy（已经 SFT 过）。

## 运行

```bash
python train.py \
    --policy_path Qwen/Qwen2.5-1.5B-Instruct \
    --reward_path ./out-rm \
    --max_samples 256 \
    --batch_size 16 \
    --mini_batch_size 2
```

## 预期结果

- 1-3 小时（取决于 GPU）
- W&B / TensorBoard 应看到：
  - `objective/kl` 从 0 缓慢上升到 5-20
  - `objective/scores` 缓慢上升
  - `train/policy_loss` 在 0 附近振荡
  - `train/value_loss` 缓慢下降
  - `train/clip_frac` 0.1-0.3

## 显存不够怎么办

1. 用更小的 policy（如 `Qwen/Qwen2.5-0.5B-Instruct`）
2. 加 `--mini_batch_size 1` 与 `--batch_size 8`
3. 用 OpenRLHF + vLLM（见 [5.4 节](../../docs/05-ppo/04-openrlhf-ppo-walkthrough.md)）
4. 用 DPO 替代 PPO（见 [examples/minimal-dpo](../minimal-dpo/)）

## 监控异常信号

- `objective/kl` 突破 50 → 调大 `--kl_coef`
- `response_length` 翻倍 → reward hacking，立刻停（见 [10.1](../../docs/10-evaluation/01-reward-hacking.md)）
- `train/clip_frac` > 0.5 → 调小 `--lr`

## 对应教程章节

- [5.1 从 PG 到 PPO](../../docs/05-ppo/01-ppo-theory.md)
- [5.2 RLHF 中的 PPO](../../docs/05-ppo/02-ppo-in-rlhf.md)
- [5.3 代码剖析：TRL PPOTrainer](../../docs/05-ppo/03-trl-ppo-walkthrough.md)
