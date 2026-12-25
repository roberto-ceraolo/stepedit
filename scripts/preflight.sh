#!/usr/bin/env bash
# Two real steps of everything on the rented GPU, before the paid runs.
# GRPO keeps two copies of the model in memory: a 4B needs far more than 24 GB.
# Usage: scripts/preflight.sh Qwen/Qwen3.5-4B <usd-per-hour>
set -euo pipefail
model=$1 rate=$2
python scripts/build_dataset.py --out data/preflight --train 64 --eval 16
python scripts/train_sft.py --model "$model" --data data/preflight/train.jsonl --out runs/preflight-sft \
  --usd-per-hour "$rate" --max-usd 1 --max-steps 2
python scripts/train_grpo.py --model runs/preflight-sft/merged --data data/preflight/train.jsonl \
  --out runs/preflight-grpo --usd-per-hour "$rate" --max-usd 1 --steps 2 --prompts 2
echo "preflight passed"
