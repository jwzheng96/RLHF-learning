"""
Minimal PPO example with TRL PPOTrainer.

Trains a 1.5B policy on prompts with a 0.5B reward model.
Requires ~40G GPU (4x models loaded simultaneously).
"""
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from trl import PPOTrainer, PPOConfig


def prepare_prompts(ds, tok, max_len):
    def _tokenize(example):
        msgs = [{"role": "user", "content": example["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, truncation=True, max_length=max_len)["input_ids"]
        return {"input_ids": ids}
    return ds.map(_tokenize, remove_columns=ds.column_names)


def main(args):
    tok = AutoTokenizer.from_pretrained(args.policy_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(args.policy_path, torch_dtype=torch.bfloat16)
    ref_policy = AutoModelForCausalLM.from_pretrained(args.policy_path, torch_dtype=torch.bfloat16)
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        args.reward_path, num_labels=1, torch_dtype=torch.bfloat16,
    )
    reward_model.config.pad_token_id = tok.pad_token_id

    # Critic is usually initialised from the reward model.
    value_model = AutoModelForSequenceClassification.from_pretrained(
        args.reward_path, num_labels=1, torch_dtype=torch.bfloat16,
    )
    value_model.config.pad_token_id = tok.pad_token_id

    # A small prompt-only dataset.
    raw = load_dataset("HuggingFaceH4/instruction-dataset", split="test")
    if args.max_samples > 0:
        raw = raw.select(range(min(args.max_samples, len(raw))))
    prompt_ds = prepare_prompts(raw, tok, args.prompt_max_len)

    config = PPOConfig(
        output_dir=args.output_dir,
        num_ppo_epochs=4,
        num_mini_batches=1,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        per_device_train_batch_size=args.mini_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.lr,
        bf16=True,
        kl_coef=args.kl_coef,
        cliprange=0.2,
        cliprange_value=0.2,
        vf_coef=0.1,
        gamma=1.0,
        lam=0.95,
        whiten_rewards=True,
        response_length=args.response_length,
        logging_steps=1,
        save_strategy="steps",
        save_steps=100,
        report_to=["tensorboard"],
    )

    trainer = PPOTrainer(
        config=config,
        processing_class=tok,
        policy=policy,
        ref_policy=ref_policy,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=prompt_ds,
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path", default="Qwen/Qwen2.5-1.5B-Instruct",
                   help="A SFT-tuned causal LM (use ./out-sft from minimal-sft for best results).")
    p.add_argument("--reward_path", default="./out-rm",
                   help="Path to a trained reward model (from minimal-rm).")
    p.add_argument("--output_dir", default="./out-ppo")
    p.add_argument("--max_samples", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--mini_batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--kl_coef", type=float, default=0.05)
    p.add_argument("--prompt_max_len", type=int, default=512)
    p.add_argument("--response_length", type=int, default=256)
    main(p.parse_args())
