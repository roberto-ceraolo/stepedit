"""GRPO with the graded geometric reward, vLLM and the trainer sharing one GPU.

    python scripts/train_grpo.py --model runs/sft/merged --usd-per-hour 2.09 --max-usd 25
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--usd-per-hour", type=float, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--reward", choices=("faces", "iou"), default="faces",
                    help="faces: the graded reward. iou: volume IoU, the baseline to beat")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", type=int, default=8, help="tasks per step")
    ap.add_argument("--group", type=int, default=8, help="attempts per task")
    ap.add_argument("--micro-batch", type=int, default=8, help="completions per backward pass")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--lr", type=float, default=5e-6, help="2e-5 collapsed to one template within 200 steps")
    ap.add_argument("--save-steps", type=int, default=20, help="keep an adapter every N steps")
    ap.add_argument("--cpu", action="store_true", help="smoke test only: no vLLM")
    args = ap.parse_args()
    total = args.prompts * args.group
    if total % args.micro_batch:
        ap.error("--prompts * --group must be a multiple of --micro-batch")

    from stepedit.budget import BudgetStop
    from stepedit.env import RewardPool

    budget = BudgetStop(args.usd_per_hour, args.max_usd)
    pool = RewardPool()
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    def geometry(completions, folder, log_metric=None, **_):  # type: ignore[no-untyped-def]
        scores = pool.score(folder, [c[0]["content"] for c in completions], iou=args.reward == "iou")
        if log_metric:
            log_metric("success", sum(s["success"] for s in scores) / len(scores))
            log_metric("runs", sum(s["error"] is None for s in scores) / len(scores))
        return [s["iou" if args.reward == "iou" else "total"] for s in scores]

    data = load_dataset("json", data_files=args.data, split="train").select_columns(["prompt", "folder"])
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32 if args.cpu else torch.bfloat16)
    vllm = {} if args.cpu else dict(
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.35, vllm_max_model_length=5120)
    trainer = GRPOTrainer(
        model=model, processing_class=AutoTokenizer.from_pretrained(args.model),
        reward_funcs=geometry, train_dataset=data,
        peft_config=LoraConfig(r=32, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=GRPOConfig(
            output_dir=args.out, seed=args.seed, max_steps=args.steps, num_generations=args.group,
            per_device_train_batch_size=args.micro_batch,
            gradient_accumulation_steps=total // args.micro_batch,
            max_completion_length=args.max_tokens, temperature=1.0, mask_truncated_completions=True,
            learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5, max_grad_norm=0.5,
            chat_template_kwargs={"enable_thinking": False}, logging_steps=1, save_steps=args.save_steps, save_only_model=True,
            report_to="none", bf16=not args.cpu, use_cpu=args.cpu,
            gradient_checkpointing=not args.cpu, **vllm,
        ),
        callbacks=[budget],
    )
    trainer.train()
    pool.close()
    trainer.save_model(f"{args.out}/adapter")
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(f"{args.out}/merged")
    trainer.processing_class.save_pretrained(f"{args.out}/merged")
    print(f"saved {args.out}/merged, about ${budget.spent:.2f} spent")


if __name__ == "__main__":
    main()
