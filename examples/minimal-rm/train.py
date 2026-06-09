"""
Minimal Reward Model example with TRL RewardTrainer.

Trains a 0.5B reward model on a subset of UltraFeedback in ~30 minutes
on a single 24G GPU.
"""
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardTrainer, RewardConfig


def format_pair(example, tokenizer):
    """Convert UltraFeedback rows into the chosen/rejected text fields RewardTrainer expects."""
    return {
        "chosen": tokenizer.apply_chat_template(example["chosen"], tokenize=False),
        "rejected": tokenizer.apply_chat_template(example["rejected"], tokenize=False),
    }


def main(args):
    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if args.flash_attn else "eager",
    )
    model.config.pad_token_id = tok.pad_token_id

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds = ds.map(lambda ex: format_pair(ex, tok), num_proc=4)

    eval_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs")
    eval_ds = eval_ds.select(range(min(500, len(eval_ds))))
    eval_ds = eval_ds.map(lambda ex: format_pair(ex, tok), num_proc=4)

    rm_config = RewardConfig(
        output_dir=args.output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        bf16=True,
        max_length=args.max_length,
        eval_strategy="steps",
        eval_steps=200,
        logging_steps=10,
        save_strategy="epoch",
        report_to=["tensorboard"],
        center_rewards_coefficient=0.01,
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )

    trainer = RewardTrainer(
        model=model,
        args=rm_config,
        train_dataset=ds,
        eval_dataset=eval_ds,
        processing_class=tok,
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--output_dir", default="./out-rm")
    p.add_argument("--max_samples", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--flash_attn", action="store_true")
    main(p.parse_args())
