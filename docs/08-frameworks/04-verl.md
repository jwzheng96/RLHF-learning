# 8.4 veRL：HybridFlow 解耦角色架构

[veRL](https://github.com/volcengine/verl)（**v**olcano-**e**ngine **R**einforcement **L**earning）是字节跳动 2024 年开源的 RLHF 框架，对应论文 **HybridFlow** (Sheng et al., 2024)。它把 RLHF 训练抽象成"数据流图"，是当前**最灵活的**生产级框架之一。

## 一句话定位

**veRL = HybridFlow dataflow + 多 backend（FSDP / Megatron / vLLM / SGLang）支持 + 角色细粒度调度**。

它的目标用户是：**已经懂 RLHF 算法，需要在百卡 / 千卡上做大量实验** 的研究/工程团队。

## HybridFlow 的核心抽象

传统框架（TRL, OpenRLHF）把 PPO 写成「主循环 + 几个 model 调用」。veRL 把它**显式表达成 DAG**：

```
[Prompt] ─→ [Actor.generate] ─→ [Response]
                                    │
                                    ├─→ [Reward.score] ──┐
                                    ├─→ [Ref.logp] ──────┤
                                    ├─→ [Critic.value] ──┤
                                    └─→ [Actor.logp_old]─┤
                                                          ▼
                                                    [compute_adv]
                                                          │
                                                          ├─→ [Actor.train]
                                                          └─→ [Critic.train]
```

每个节点是一个 **WorkerGroup**（一组 GPU 上的 actor），节点间是 Ray future 串联。

**优势**：
1. 节点可单独换 backend（actor 用 FSDP、critic 用 Megatron、rollout 用 vLLM 或 SGLang）
2. 节点可独立扩缩资源
3. 新算法 = 改 DAG，不需要重写 PPO 主循环

## 三层架构

```
┌────────────────────────────────────────────────┐
│         Trainer Layer                          │
│   (PPO / GRPO / RLOO / Online-DPO / ... 算法)   │  ← 用户主要编辑这一层
└────────────────────────────────────────────────┘
                       │
┌────────────────────────────────────────────────┐
│         WorkerGroup Layer                      │
│   Actor / Ref / Reward / Critic / Rollout      │
│   各自 init backend（FSDP / Megatron / vLLM）    │
└────────────────────────────────────────────────┘
                       │
┌────────────────────────────────────────────────┐
│         Single-Controller Layer (Ray)          │
│   resource allocation, dataflow execution      │
└────────────────────────────────────────────────┘
```

## 主要支持的算法

| 算法 | 状态 |
|---|---|
| PPO | ✅ stable |
| GRPO | ✅ stable |
| RLOO | ✅ |
| ReMax | ✅ |
| DPO | ✅（off-policy 路径） |
| Online DPO | ✅ |
| Reinforce++ | ✅ |
| 自定义算法 | ✅ DAG 配置 |

## 启动一个 GRPO 任务

veRL 的入口是一个 hydra config + python：

```bash
python -m verl.trainer.main_ppo \
  algorithm=grpo \
  data.train_files=./data/prompts/train.parquet \
  data.val_files=./data/prompts/val.parquet \
  data.train_batch_size=512 \
  data.max_prompt_length=1024 \
  data.max_response_length=2048 \
  actor_rollout_ref.model.path=./sft-qwen-7b \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.n=8 \
  critic.model.path=./rm-qwen-7b \
  reward_model.model.path=./rm-qwen-7b \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  trainer.save_freq=200
```

注意层次化配置——`actor_rollout_ref` 是一个 group，可以同时控制 actor、rollout、reference 三个 worker。

## 与 OpenRLHF 的对比

| 维度 | OpenRLHF | veRL |
|---|---|---|
| 抽象 | 角色级（actor/critic/...） | dataflow 级（细粒度 op） |
| 配置 | 命令行 args | hydra YAML |
| Backend 切换 | 默认 DeepSpeed | FSDP / Megatron / 选 |
| Rollout backend | vLLM | vLLM / SGLang |
| 学习曲线 | 中等 | 较陡 |
| 新算法实现 | 改 trainer 类 | 改 DAG / 写新 actor 方法 |
| 性能 | 优 | 优（部分场景更好） |
| 上千卡支持 | 较弱 | 强 |
| 文档完整度 | 高 | 中 |
| 社区活跃 | 极活跃 | 活跃 |

## SGLang 集成（veRL 独有亮点）

[SGLang](https://github.com/sgl-project/sglang) 是新一代 LLM serving 引擎，特别擅长**多轮对话 / 结构化生成**。veRL 是第一个原生集成 SGLang 作为 rollout backend 的 RLHF 框架：

```yaml
actor_rollout_ref:
  rollout:
    name: sglang        # 替代 vllm
    enable_radix_cache: true
    max_total_tokens: 1048576
```

对 reasoning RLHF（长 CoT）特别有用：SGLang 的 RadixAttention 可以跨样本共享前缀的 KV cache，长 prompt 场景比 vLLM 还快。

## Megatron backend：千卡训练的关键

对于 70B+ 模型，DeepSpeed ZeRO-3 在百卡以上会有通信瓶颈。veRL 支持 **Megatron-LM** 后端（TP × PP × DP 3D 并行）：

```yaml
actor_rollout_ref:
  actor:
    strategy: megatron
    megatron:
      tensor_model_parallel_size: 8
      pipeline_model_parallel_size: 4
      virtual_pipeline_model_parallel_size: 2
```

这是 OpenRLHF 暂未达到的能力。Llama-3-405B 级别的 RLHF，目前几乎只有 veRL 与 Nemotron 内部框架能跑。

## 一段 veRL 自定义算法示例

要在 veRL 里加一个新的 advantage estimator，只需在 `verl/trainer/ppo/core_algos.py` 加一个函数：

```python
@register_advantage_estimator("my_novel_method")
def compute_my_novel_advantages(token_level_rewards, values, response_mask, ...):
    # 你的算法逻辑
    advantages = ...
    returns = advantages + values
    return advantages, returns
```

然后在 config 里：

```yaml
algorithm:
  adv_estimator: my_novel_method
```

新算法落地无需改主 trainer——这是 dataflow 抽象的好处。

## 工业实践场景

按规模与场景的选型建议：

| 场景 | 推荐 |
|---|---|
| 7B SFT/DPO | TRL |
| 7B PPO | OpenRLHF |
| 30B PPO | OpenRLHF 或 veRL |
| 70B+ PPO/GRPO | veRL（Megatron backend） |
| 长 CoT reasoning RL | veRL（SGLang rollout） |
| 算法研究、写新 estimator | veRL 或 TRL |
| 复杂 RLHF 流水线（multi-turn, tool-use） | veRL 的 dataflow 抽象更友好 |

## 从 OpenRLHF 切换到 veRL 的最短路径

1. 读 [HybridFlow 论文](https://arxiv.org/abs/2409.19256) 理解 dataflow 抽象
2. 跑 `examples/grpo_trainer/run_qwen2-7b.sh`
3. 读 `verl/trainer/main_ppo.py` 看主循环结构
4. 读 `verl/workers/actor_rollout_worker.py` 看 worker 如何被调度
5. 读 `verl/trainer/ppo/core_algos.py` 看算法核心

## 已知缺点

1. **文档相对 OpenRLHF 少**：依赖看 source。
2. **Hydra config 学习曲线**：嵌套深，新手容易看不懂。
3. **Debug 跨 worker 难**：和所有 Ray 系统一样。
4. **Megatron 部署复杂**：需要环境严格匹配。

## 延伸阅读

- 仓库：[volcengine/verl](https://github.com/volcengine/verl)
- 论文：Sheng et al., *HybridFlow: A Flexible and Efficient RLHF Framework*, 2024
- 文档：[veRL Documentation](https://verl.readthedocs.io)
- 关键源码：
  - `verl/trainer/main_ppo.py`
  - `verl/trainer/ppo/core_algos.py`
  - `verl/workers/actor_rollout_worker.py`
  - `verl/single_controller/`（Ray-based 单控制器实现）
