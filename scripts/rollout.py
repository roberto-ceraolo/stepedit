"""Sample a served model on a split, score it, and say whether RL has a signal.

    vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 &
    python scripts/rollout.py --model Qwen/Qwen3.5-4B --data data/eval.jsonl --n 8

Works with any OpenAI-compatible server. Every attempt is saved with its reward
and error, which is also the training data for a critic.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stepedit.env import RewardPool


def sample(args: argparse.Namespace, row: dict) -> list[str]:
    body = {
        "model": args.model, "messages": row["prompt"], "n": args.n,
        "temperature": args.temperature if args.n > 1 else 0.0, "max_tokens": args.max_tokens,
        "chat_template_kwargs": {"enable_thinking": args.think},
    }
    request = urllib.request.Request(
        f"{args.url}/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'none')}"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                return [c["message"]["content"] or "" for c in json.load(response)["choices"]]
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:  # our mistake: retrying will not help
                raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode()[:500]}") from exc
            failure: OSError = exc
        except OSError as exc:  # dropped connection, timeout
            failure = exc
        time.sleep(2**attempt)
    raise RuntimeError(f"{row['task_id']}: no answer after 5 attempts") from failure


def summarise(rows: list[dict], attempts: dict[str, list[dict]]) -> str:
    """Success per attempt, solved-at-least-once, and the RL signal, by level."""
    lines = [f"{'':10s} {'tasks':>5s} {'success':>8s} {'solved 1+':>9s} {'reward':>7s} {'mixed':>6s}"]
    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row["task_id"])
        groups[f"level {row['level']}"].append(row["task_id"])
    for name in sorted(groups):
        tries = [attempts[t] for t in groups[name]]
        flat = [a for t in tries for a in t]
        mixed = sum(max(a["total"] for a in t) - min(a["total"] for a in t) > 0.05 for t in tries)
        lines.append(
            f"{name:10s} {len(tries):5d} {sum(a['success'] for a in flat) / len(flat):8.1%} "
            f"{sum(any(a['success'] for a in t) for t in tries) / len(tries):9.1%} "
            f"{sum(a['total'] for a in flat) / len(flat):7.3f} {mixed / len(tries):6.1%}")
    flat = [a for t in attempts.values() for a in t]
    success = sum(a["success"] for a in flat) / len(flat)
    if success < 0.03:
        verdict = "NO SIGNAL: almost nothing succeeds. Run SFT first, then measure again."
    elif success > 0.85:
        verdict = "TOO EASY: little left to learn here. Add harder levels before spending on RL."
    else:
        verdict = "GO: some attempts succeed and some fail. RL has something to amplify."
    errors = Counter((a["error"] or "").split(":")[0] for a in flat if a["error"])
    return "\n".join([*lines, f"errors: {dict(errors.most_common(6))}", verdict])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("rollouts.jsonl"))
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--n", type=int, default=8, help="attempts per task; 1 means greedy")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--think", action="store_true", help="let the model reason first (raise --max-tokens)")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.data.open()][: args.limit]
    pool = RewardPool()
    attempts: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(args.concurrency) as threads, args.out.open("w") as out:
        def attempt(row: dict) -> tuple[list[str], list[dict]]:
            replies = sample(args, row)
            return replies, pool.score([row["folder"]] * len(replies), replies)

        for row, (replies, scores) in zip(rows, threads.map(attempt, rows)):
            attempts[row["task_id"]] = scores
            for reply, score in zip(replies, scores):
                out.write(json.dumps({"task_id": row["task_id"], "level": row["level"], "reply": reply, **score}) + "\n")
    pool.close()
    print(summarise(rows, attempts))


if __name__ == "__main__":
    main()
