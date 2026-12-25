"""Merge a saved LoRA adapter into its base model, ready for vLLM.

    python scripts/merge_adapter.py Qwen/Qwen3.5-4B runs/sft/checkpoint-50 runs/sft-50/merged
"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base, adapter, out = sys.argv[1:]
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
print(f"saved {out}")
