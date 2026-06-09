"""
Minimal SFT example with TRL SFTTrainer.

Usage:
    accelerate launch train.py
or single GPU:
    python train.py

Expected to run on a single 24G GPU with Qwen2.5-0.5B in about 30-60 minutes
for a 5k sample subset of UltraChat.
"""
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig


def main(args):
    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if args.flash_attn else "eager",
    )

    # Tiny subset for fast iteration; remove [:args.max_samples] for full training.
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        bf16=True,
        max_seq_length=args.max_length,
        packing=True,
        dataset_text_field="messages",
        logging_steps=10,
        save_strategy="epoch",
        report_to=["tensorboard"],
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds,
        processing_class=tok,
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--output_dir", default="./out-sft")
    p.add_argument("--max_samples", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--flash_attn", action="store_true")
    main(p.parse_args())
