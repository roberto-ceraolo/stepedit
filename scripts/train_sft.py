"""LoRA fine-tuning on the verified reference solutions.

    python scripts/train_sft.py --model Qwen/Qwen3.5-4B --usd-per-hour 0.89 --max-usd 5
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--usd-per-hour", type=float, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=100, help="keep an adapter every N steps")
    ap.add_argument("--cpu", action="store_true", help="smoke test only")
    args = ap.parse_args()

    from stepedit.budget import BudgetStop

    budget = BudgetStop(args.usd_per_hour, args.max_usd)
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    data = load_dataset("json", data_files=args.data, split="train").select_columns(["prompt", "completion"])
    data = data.map(lambda _: {"chat_template_kwargs": {"enable_thinking": False}})
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32 if args.cpu else torch.bfloat16)
    trainer = SFTTrainer(
        model=model, processing_class=AutoTokenizer.from_pretrained(args.model), train_dataset=data,
        peft_config=LoraConfig(r=32, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=max(1, 16 // args.batch),
            learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=10, max_length=4096,
            logging_steps=5, save_steps=args.save_steps, save_only_model=True, report_to="none",
            bf16=not args.cpu, use_cpu=args.cpu, gradient_checkpointing=not args.cpu,
        ),
        callbacks=[budget],
    )
    trainer.train()
    trainer.save_model(f"{args.out}/adapter")
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(f"{args.out}/merged")
    trainer.processing_class.save_pretrained(f"{args.out}/merged")
    print(f"saved {args.out}/merged, about ${budget.spent:.2f} spent")


if __name__ == "__main__":
    main()
