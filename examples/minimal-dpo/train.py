"""
Minimal DPO example with TRL DPOTrainer + LoRA.

Trains a 1.5B policy on 5k UltraFeedback pairs in ~45 minutes
on a single 24G GPU using LoRA + bf16.
"""
import argparse
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig


def to_message_format(example):
    """UltraFeedback already has chosen/rejected as message lists in the binarized split."""
    return {
        "prompt": example["chosen"][:-1],     # all but last assistant turn
        "chosen": example["chosen"][-1:],     # the chosen final assistant turn
        "rejected": example["rejected"][-1:],
    }


def main(args):
    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if args.flash_attn else "eager",
    )

    peft_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds = ds.map(to_message_format, num_proc=4)

    dpo_config = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        beta=args.beta,
        loss_type="sigmoid",
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        logging_steps=10,
        save_strategy="epoch",
        report_to=["tensorboard"],
        gradient_checkpointing=True,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,         # use LoRA disable-adapter trick → save 2x weight memory
        args=dpo_config,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output_dir", default="./out-dpo")
    p.add_argument("--max_samples", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-7)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--max_prompt_length", type=int, default=1024)
    p.add_argument("--flash_attn", action="store_true")
    main(p.parse_args())
