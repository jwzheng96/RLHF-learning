# 5.4 代码剖析：OpenRLHF Ray + vLLM 版 PPO

[OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) 是目前最成熟的 **工业级** RLHF 框架之一。它解决了 TRL 在 7B+ 模型上「**慢、显存不够、调度复杂**」的问题，方法是：

- 用 **Ray** 编排多角色分离
- 用 **vLLM** 加速 rollout
- 用 **DeepSpeed ZeRO-3** + offload 训大模型

本节走读它的 PPO 实现，对比 TRL 的差异。

## 总体架构

```mermaid
flowchart TB
    Driver["Ray Driver<br/>PPO main loop"]
    Driver --> Actor["Actor Group<br/>ZeRO-3 · 训练"]
    Driver --> Ref["Reference Group<br/>ZeRO · 推理"]
    Driver --> Reward["Reward Group<br/>ZeRO · 推理"]
    Driver --> Critic["Critic Group<br/>ZeRO-3 · 训练"]
    Driver --> vLLM["vLLM Group<br/>TP=N · rollout"]
    Actor -.每 step NCCL 广播权重.-> vLLM
    vLLM -.responses.-> Reward
    vLLM -.responses.-> Ref
    vLLM -.responses.-> Critic

    classDef m   fill:#f3f1e8,stroke:#8b1538,stroke-width:1px,color:#2a2723
    classDef inf fill:#e9e6d9,stroke:#807c70,color:#4d4a44
    classDef gen fill:#ecf3eb,stroke:#2f5d3a,color:#2a2723
    class Driver,Actor,Critic m
    class Ref,Reward inf
    class vLLM gen
```

5 个 Ray actor 组：
- **Actor**（policy）：训练，ZeRO-3
- **Reference**：冻结，只推理
- **Reward**：冻结，只推理
- **Critic**（value）：训练，ZeRO-3
- **vLLM**：专门跑 rollout，TP（tensor parallel）切分

每组独立 GPU 资源。这种解耦使得：
1. Reference/Reward 用更少 GPU 跑（甚至 INT8 量化）
2. vLLM 独占 GPU 做高效 generation
3. Actor 训练完一步，新权重通过 NCCL 广播给 vLLM

## 启动一个 PPO 任务

OpenRLHF 用 Ray 启动脚本：

```bash
# train_ppo_ray.sh
ray start --head --num-gpus=8

python -m openrlhf.cli.train_ppo_ray \
    --pretrain ./sft-qwen-7b \
    --reward_pretrain ./rm-qwen-7b \
    --ref_num_nodes 1 --ref_num_gpus_per_node 1 \
    --reward_num_nodes 1 --reward_num_gpus_per_node 1 \
    --critic_num_nodes 1 --critic_num_gpus_per_node 2 \
    --actor_num_nodes 1 --actor_num_gpus_per_node 2 \
    --vllm_num_engines 2 --vllm_tensor_parallel_size 2 \
    --colocate_actor_ref \
    --colocate_critic_reward \
    --train_batch_size 128 \
    --rollout_batch_size 1024 \
    --micro_train_batch_size 4 \
    --micro_rollout_batch_size 16 \
    --max_samples 100000 \
    --num_episodes 1 \
    --prompt_max_len 1024 \
    --generate_max_len 1024 \
    --actor_learning_rate 5e-7 \
    --critic_learning_rate 9e-6 \
    --init_kl_coef 0.01 \
    --use_wandb true \
    --save_path ./ppo-qwen-7b
```

注意几个独有参数：
- `colocate_actor_ref`：把 actor 和 reference 部署在同一组 GPU 上（节省资源）
- `colocate_critic_reward`：critic 和 reward 同 GPU
- `vllm_num_engines × tensor_parallel_size`：rollout 资源
- `train_batch_size` vs `micro_train_batch_size`：前者总 batch，后者每张卡每次

## 核心 trainer：`openrlhf.trainer.ppo_trainer.PPOTrainer`

主循环精简：

```python
class PPOTrainer:
    def fit(self):
        for episode in range(self.num_episodes):
            for prompts in self.prompt_dataloader:
                # 1. 用 vLLM 生成 response（异步、batched）
                samples = self.experience_maker.make_experience_list(prompts)
                # samples 里有：sequences, attention_mask, action_mask,
                #              values, rewards, advantages, returns
                
                # 2. PPO 多个 epoch 更新
                for _ in range(self.max_epochs):
                    for batch in samples.chunk(self.micro_train_batch_size):
                        actor_loss = self.actor.training_step(batch)
                        critic_loss = self.critic.training_step(batch)
                
                # 3. 同步新权重给 vLLM
                self._broadcast_to_vllm()
```

精髓在 `make_experience_list`——这是 OpenRLHF 与 TRL 设计哲学的主要差异。

## `make_experience_list`：experience maker 模式

`openrlhf/trainer/ppo_utils/experience_maker.py`。这个函数是 PPO 一次 rollout 的全部 IO：

```python
class RemoteExperienceMaker:
    def make_experience_list(self, all_prompts):
        # 1) vLLM 生成
        samples_list = self._generate_with_vllm(all_prompts)
        # samples_list: List[Samples], 每个含 prompt + response tokens
        
        # 2) 并行收集 log_probs / ref_log_probs / values / rewards
        experience_list = []
        for samples in samples_list:
            # actor: 计算当前 policy 的 log_prob
            base_action_log_probs_ref = self.initial_model.forward.remote(
                samples.sequences, ...
            )
            action_log_probs_ref = self.actor.forward.remote(samples.sequences, ...)
            value_ref = self.critic.forward.remote(samples.sequences, ...)
            reward_ref = self.reward_model.forward.remote(samples.sequences, ...)
            
            # 这四个 Ray 远程调用是异步的，可以 overlap
            base_log_probs, log_probs, values, rewards = ray.get([
                base_action_log_probs_ref, action_log_probs_ref,
                value_ref, reward_ref
            ])
            
            # 3) 本地组装 advantages / returns
            kl = log_probs - base_log_probs
            shaped_rewards = -self.kl_ctl * kl
            shaped_rewards[..., -1] += rewards
            
            advantages, returns = compute_advantages_and_returns(
                shaped_rewards, values, action_mask,
                gamma=self.gamma, lam=self.lam,
            )
            
            experience_list.append(Experience(
                sequences=samples.sequences,
                action_log_probs=log_probs,
                values=values,
                returns=returns,
                advantages=advantages,
                ...
            ))
        return experience_list
```

**关键优势**：
1. **rollout 与 score 并行**：生成的同时 ref/reward 已经开始打分
2. **远程模型可以是另一台机器**：Ray 抽象掉了网络细节
3. **vLLM 集成**：generation 走 PagedAttention，速度比 HF generate 快 5-10x

## vLLM 集成的细节

OpenRLHF 在 `openrlhf/trainer/ray/vllm_engine.py` 里包了一个 `LLMRayActor`：

```python
@ray.remote(num_gpus=N)
class LLMRayActor:
    def __init__(self, ...):
        from vllm import LLM
        self.llm = LLM(model_path, tensor_parallel_size=N, ...)
    
    def generate(self, prompts, sampling_params):
        return self.llm.generate(prompts, sampling_params)
    
    def init_process_group(self, master_address, master_port, rank, world_size):
        # 加入与 actor 训练 group 的 NCCL 通信组
        ...
    
    def update_weight(self, name, dtype, shape, empty_cache=False):
        # 接收 actor 广播的新权重，写入 vLLM 内存
        ...
```

actor 每 step 训完后调 `update_weight`，把所有 layer 的权重 NCCL 广播给 vLLM。这避免了"训完写盘 → vLLM 重启 → load"的高开销路径。

具体广播代码在 `openrlhf/trainer/ray/launcher.py:_broadcast_to_vllm`：

```python
def _broadcast_to_vllm(self):
    for name, param in self.actor.model.named_parameters():
        shape = param.shape
        # NCCL broadcast to all vLLM workers
        torch.distributed.broadcast(param.data, src=0, group=self.vllm_group)
        # vLLM 端调 update_weight 写入
        for engine in self.vllm_engines:
            engine.update_weight.remote(name, str(param.dtype), shape)
```

> 工业实践：权重同步是 OpenRLHF 设计中最巧妙的部分。70B 模型大约 140GB 权重，NCCL 在 8 卡内网络上可以 1-2 秒同步完。如果用「写盘 → reload」路径要 60-120 秒。

## KL 估计：用 k3 而非 k1

OpenRLHF 默认用 k3（无偏低方差 KL 估计），见 `openrlhf/models/utils.py`：

```python
def compute_approx_kl(log_probs, log_probs_base, action_mask=None):
    """k3 估计：(e^log_ratio - 1) - log_ratio, 等价于 (π_ref/π - 1 - log(π_ref/π))"""
    log_ratio = log_probs - log_probs_base
    log_ratio = -log_ratio
    log_ratio_exp = log_ratio.exp()
    approx_kl = log_ratio_exp - 1 - log_ratio
    if action_mask is not None:
        approx_kl = approx_kl * action_mask
    return approx_kl
```

TRL 默认用 k1（`log π - log π_ref`），数学上偏好（无偏但方差大）。两者训出的模型几乎无差异，但 k3 在 log 里更平滑——OpenRLHF 选它是为了 metric 看起来更平稳。

## 与 TRL 的对比

| 维度 | TRL PPO | OpenRLHF PPO |
|---|---|---|
| 适用规模 | < 13B | 7B – 70B+ |
| 编排 | 单进程 + accelerate | Ray multi-actor |
| Rollout | HF generate (慢) | vLLM (快 5-10x) |
| 显存模型 | 所有模型同进程 | 各角色独立 GPU 组 |
| 学习曲线 | 简单 | 较陡（要懂 Ray） |
| 调试便利 | 高 | 中（Ray 跨进程 debug 难） |
| 性能 | 中 | 高 |

**选型建议**：
- 学习 / 单机 / < 7B：用 TRL
- 7B+ / 多机 / 生产：用 OpenRLHF 或 veRL

## 监控指标对比

OpenRLHF 自带 W&B 集成，关键 panel：

- `actor/policy_loss`, `actor/clip_ratio`, `actor/entropy`
- `critic/value_loss`, `critic/explained_variance`
- `objective/kl`, `objective/rewards`, `objective/reward_clipped`
- `system/gpu_mem_actor`, `system/gpu_mem_vllm`
- `time/generation`, `time/score`, `time/train`

**explained_variance** = `1 - Var(R - V) / Var(R)`，理想 0.5-0.9。<0.2 说明 value 学得很差。

## 一份生产级 7B PPO 配置示例

```bash
# 8 卡 A100/H100，资源分配：
#   2 卡 vLLM (TP=2)
#   2 卡 Actor (ZeRO-3)
#   2 卡 Critic (ZeRO-3) + Reward (colocate)
#   2 卡 Reference

python -m openrlhf.cli.train_ppo_ray \
    --pretrain ./sft-qwen-7b \
    --reward_pretrain ./rm-qwen-7b \
    --critic_pretrain ./rm-qwen-7b \
    --save_path ./ckpt-ppo-qwen-7b \
    --logging_steps 1 \
    --eval_steps 100 \
    --save_steps 200 \
    --micro_train_batch_size 4 \
    --train_batch_size 128 \
    --micro_rollout_batch_size 16 \
    --rollout_batch_size 1024 \
    --max_samples 100000 \
    --max_epochs 1 \
    --prompt_max_len 1024 \
    --generate_max_len 1024 \
    --zero_stage 3 \
    --bf16 \
    --actor_learning_rate 5e-7 \
    --critic_learning_rate 9e-6 \
    --init_kl_coef 0.01 \
    --adam_offload \
    --flash_attn \
    --gradient_checkpointing \
    --packing_samples \
    --colocate_critic_reward \
    --colocate_actor_ref \
    --vllm_num_engines 1 --vllm_tensor_parallel_size 2 \
    --prompt_data ./data/prompts.jsonl
```

## 延伸阅读

- 代码：[`openrlhf/trainer/ppo_trainer.py`](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/trainer/ppo_trainer.py)
- 代码：[`openrlhf/trainer/ppo_utils/experience_maker.py`](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/trainer/ppo_utils/experience_maker.py)
- 代码：[`openrlhf/trainer/ray/vllm_engine.py`](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/trainer/ray/vllm_engine.py)
- 论文：Hu et al., *OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework*, 2024
- 文档：[OpenRLHF README](https://github.com/OpenRLHF/OpenRLHF/blob/main/README.md)
