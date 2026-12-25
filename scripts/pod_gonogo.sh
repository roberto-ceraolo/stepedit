#!/usr/bin/env bash
# Unattended go/no-go on a rented GPU: measure the base model, then smoke-test the
# trainers. Everything worth reading goes to stdout, so the pod's log is the report.
#
#   MODEL=Qwen/Qwen3.5-4B RATE=0.89 MAX_HOURS=3 bash scripts/pod_gonogo.sh
#
# The pod deletes itself at the end, on failure, and after MAX_HOURS. Set a
# termination time on the pod as well: this script cannot help if it never starts.
set -uo pipefail
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
SMOKE_MODEL=${SMOKE_MODEL:-Qwen/Qwen3.5-0.8B}  # policy + vLLM copy must share this GPU
RATE=${RATE:-0.89}
MAX_HOURS=${MAX_HOURS:-3}
KEEP_POD=${KEEP_POD:-0}
OUT=${OUT:-/workspace/gonogo}
cd "$(dirname "$0")/.."
mkdir -p "$OUT"

say() { echo "[gonogo $(date -u +%H:%M:%S)] $*"; }

finish() {
  say "FINISHED status=$1"
  sleep 60  # let the log be collected
  if [ "$KEEP_POD" = 0 ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl pod delete "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID"
    sleep infinity  # a container that exits is restarted, and would start over
  fi
  exit "$1"
}

main() {
  set -e
  say "GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc
  say "install"
  python3 -m venv /opt/stepedit && . /opt/stepedit/bin/activate
  pip install -q -U pip && pip install -q -e ".[train,dev]"
  pip list 2>/dev/null | grep -iE "^(torch|vllm|trl|transformers|peft|build123d) " || true
  say "tests"; python -m pytest -q tests | tail -1
  say "data"; python scripts/build_dataset.py --out "$OUT/data" --train 64 --eval 200

  say "serve $MODEL"
  vllm serve "$MODEL" --max-model-len 8192 --gpu-memory-utilization 0.9 > "$OUT/vllm.log" 2>&1 &
  server=$!
  for _ in $(seq 180); do
    curl -sf localhost:8000/health > /dev/null && break
    kill -0 $server 2>/dev/null || { tail -40 "$OUT/vllm.log"; return 1; }
    sleep 5
  done
  curl -sf localhost:8000/health > /dev/null || { tail -40 "$OUT/vllm.log"; return 1; }
  for split in eval transfer; do
    say "RESULT base $split, 8 attempts"
    python scripts/rollout.py --model "$MODEL" --data "$OUT/data/$split.jsonl" --out "$OUT/base-$split.jsonl"
  done
  say "samples"
  python - "$OUT/base-eval.jsonl" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
for want in ("success", "near miss", "failure"):
    pick = [r for r in rows if want == ("success" if r["success"] else "near miss" if r["total"] > 0.3 else "failure")]
    for r in pick[:2]:
        print(f"--- {want} {r['task_id']} reward={r['total']} error={r['error']}\n{r['reply'][:700]}")
PY
  kill $server; wait $server 2>/dev/null || true

  say "trainer smoke test with $SMOKE_MODEL"
  python scripts/train_sft.py --model "$SMOKE_MODEL" --data "$OUT/data/train.jsonl" --out /tmp/sft \
    --usd-per-hour "$RATE" --max-usd 0.5 --max-steps 3
  python scripts/train_grpo.py --model /tmp/sft/merged --data "$OUT/data/train.jsonl" --out /tmp/grpo \
    --usd-per-hour "$RATE" --max-usd 0.5 --steps 3 --prompts 4
  say "PASSED"
}

export -f main say
export MODEL SMOKE_MODEL RATE OUT
timeout --kill-after=30 "$(awk "BEGIN{print int($MAX_HOURS*3600)}")" bash -c main
finish $?
