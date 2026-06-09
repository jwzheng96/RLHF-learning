# 8.1 TRL：HuggingFace 生态首选

[TRL（Transformer Reinforcement Learning）](https://github.com/huggingface/trl) 是 HuggingFace 官方维护的 RLHF 库，2025 年的 RLHF 入口框架。

## 一句话定位

**TRL = HuggingFace Trainer + RLHF-specific trainer / loss / collator**。

如果你已经会用 `transformers.Trainer`，TRL 几乎零学习曲线。

## 当前覆盖的算法（v0.12+）

| Trainer | 算法 |
|---|---|
| `SFTTrainer` | SFT |
| `RewardTrainer` | Reward Model 训练 |
| `PPOTrainer` | PPO |
| `DPOTrainer` | DPO + 13 个 loss_type 变体（IPO, cDPO, KTO-pair, BCO, NCA, APO, ...） |
| `KTOTrainer` | KTO（unpaired） |
| `ORPOTrainer` | ORPO |
| `CPOTrainer` | CPO / SimPO |
| `GRPOTrainer` | GRPO |
| `RLOOTrainer` | RLOO |
| `BCOTrainer` | BCO |
| `NashMDTrainer` | Nash-MD |
| `OnlineDPOTrainer` | Online DPO（带 rollout） |
| `XPOTrainer` | XPO |
| `PRMTrainer` | Process Reward Model 训练 |
| `JudgeTrainer` 等 | judge tools |

几乎所有主流偏好优化算法都有。

## 优劣分析

### 优势

1. **生态成熟**：与 HF Hub、`accelerate`、`peft`、`bitsandbytes` 无缝集成
2. **API 一致**：所有 trainer 长得几乎一样
3. **文档+社区**：issue 几千个，stackoverflow 答案多
4. **算法跟得最快**：新论文出来 1-2 个月内会有 PR
5. **LoRA / QLoRA 支持完整**

### 劣势

1. **大模型性能不够**：7B+ PPO 慢、显存吃紧
2. **Ray 支持弱**：天然单进程视角；多机做 RLHF 痛苦
3. **vLLM 集成晚**：0.10 才加 PPO vLLM，仍不如 OpenRLHF 成熟
4. **DeepSpeed/FSDP 在 RLHF 场景的 corner case 多**

## 选型决策树

```
数据 + SFT / DPO 训练（任何规模）
    └─→ TRL ✓✓✓ （首选）

需要 PPO，模型 < 7B
    └─→ TRL ✓✓ （能跑且舒服）

需要 PPO/GRPO，模型 7B – 70B
    └─→ TRL 勉强；OpenRLHF / veRL 更合适

需要 reasoning RL (GRPO + 长 CoT)
    └─→ TRL 0.12+ 可用；最新优化在 OpenRLHF / veRL

研究新算法、写新 loss
    └─→ TRL ✓✓✓ （继承 DPOTrainer 几行代码就能加 loss）
```

## 一份 30 秒上手范例（DPO）

```python
from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")

trainer = DPOTrainer(
    model=model,
    ref_model=None,                     # 自动 deepcopy
    args=DPOConfig(output_dir="./dpo", beta=0.1, learning_rate=5e-7,
                   per_device_train_batch_size=2, num_train_epochs=1, bf16=True),
    train_dataset=ds,
    processing_class=tok,
)
trainer.train()
trainer.save_model("./dpo-final")
```

5 分钟在 1× A100 上跑完一次小验证。

## 与 accelerate 的关系

TRL 所有 Trainer 都是 `transformers.Trainer` 子类，自动使用 accelerate 后端：

```bash
accelerate config              # 一次性配置 (DeepSpeed/FSDP/DDP)
accelerate launch train.py     # 启动
```

支持的后端：
- DDP（单机多卡，默认）
- DeepSpeed ZeRO 1/2/3
- FSDP
- 多机（通过 deepspeed `--num_machines` 或 `--multi_gpu`）

## 训出来的 model 怎么 deploy

TRL 训出来的 model 完全是标准 HuggingFace 格式：

```bash
# inference
from transformers import pipeline
pipe = pipeline("text-generation", model="./dpo-final", device_map="auto")
pipe("Hello", max_new_tokens=100)

# vLLM serving
vllm serve ./dpo-final --port 8000

# llama.cpp 量化
python convert.py ./dpo-final --outtype f16
./quantize ./dpo-final-f16.gguf ./dpo-final-q4.gguf q4_k_m
```

## TRL 的设计哲学（看一眼源码就懂）

打开 `trl/trainer/dpo_trainer.py`，结构大致：

```python
class DPOTrainer(Trainer):
    def __init__(self, model, ref_model, args, ...):
        # 自动处理 reference model（包括 LoRA disable adapter trick）
        # 处理 tokenizer
        # 注册数据预处理
        super().__init__(...)

    def get_batch_loss_metrics(self, model, batch, train_eval):
        # 主要 RLHF 逻辑在这
        chosen_logp, rejected_logp = self.concatenated_forward(model, batch)
        ref_chosen, ref_rejected   = self.concatenated_forward(self.ref_model, batch)
        losses, c_rew, r_rew       = self.dpo_loss(chosen_logp, rejected_logp,
                                                   ref_chosen, ref_rejected)
        return losses.mean(), {"rewards/chosen": c_rew.mean(), ...}

    def compute_loss(self, model, inputs, ...):
        # HF Trainer 的标准入口
        loss, metrics = self.get_batch_loss_metrics(model, inputs, "train")
        return loss
```

**TRL 的核心抽象只有两个**：
1. **数据 collator**：把 (prompt, chosen, rejected) tokenize 成模型输入
2. **loss 函数**：dpo_loss / ppo_loss / grpo_loss / kto_loss / ...

其余完全复用 HF Trainer（train loop / save / eval / callback / DeepSpeed wiring）。

## 自定义新算法

新增一个 loss 类型时，继承 `DPOTrainer` 重写 `dpo_loss`：

```python
class MyAlgoTrainer(DPOTrainer):
    def dpo_loss(self, policy_chosen_logps, policy_rejected_logps,
                 reference_chosen_logps, reference_rejected_logps):
        # 完全重写
        pi_log_ratios  = policy_chosen_logps    - policy_rejected_logps
        ref_log_ratios = reference_chosen_logps - reference_rejected_logps
        logits = pi_log_ratios - ref_log_ratios
        
        losses = self.my_novel_function(logits, self.beta)
        chosen_rewards   = self.beta * (policy_chosen_logps   - reference_chosen_logps)
        rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps)
        return losses, chosen_rewards, rejected_rewards
```

20 行新算法落地 + 复用 TRL 的所有数据/分布式/日志/eval。这是 TRL 比 OpenRLHF 在研究侧的优势。

## 版本管理与稳定性

TRL 0.x 还在快速迭代，**0.7 → 0.10 → 0.12 都有 breaking change**。建议：

- 生产用固定版本（如 `trl==0.12.0`）
- 不要随便升级，每次升级跑回归测试
- 大版本升级前看 `CHANGELOG.md` 中标 ⚠️ 的项

## 延伸阅读

- 仓库：[huggingface/trl](https://github.com/huggingface/trl)
- 文档：[https://huggingface.co/docs/trl](https://huggingface.co/docs/trl)
- 博客：HuggingFace, *Aligning LLMs with TRL*（系列）
- 例子：[`trl/examples/scripts/`](https://github.com/huggingface/trl/tree/main/examples/scripts)
