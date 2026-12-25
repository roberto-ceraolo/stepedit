"""Success and preserved with 95% intervals, and paired differences between models.

    python scripts/compare.py base=base-eval.jsonl sft=sft-eval.jsonl --pairs base:sft

Tasks are resampled, not attempts: attempts on one task are not independent.
``preserved`` is averaged over attempts whose code gave a valid part.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

Table = dict[str, np.ndarray]  # task id -> (attempts, successes, valid, sum of preserved)


def load(path: str) -> Table:
    table: Table = defaultdict(lambda: np.zeros(4))
    for line in open(path):
        r = json.loads(line)
        valid = r["error"] is None
        table[r["task_id"]] += (1, r["success"], valid, r["preserved"] if valid else 0)
    return dict(table)


def rates(counts: np.ndarray) -> np.ndarray:
    """(success, preserved, valid) from counts summed over the task axis."""
    n, success, valid, preserved = np.moveaxis(counts, -1, 0)
    return np.stack([success / n, preserved / np.maximum(valid, 1), valid / n], -1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="name=file")
    ap.add_argument("--pairs", nargs="*", default=[], metavar="a:b", help="report b minus a")
    ap.add_argument("--draws", type=int, default=10_000)
    args = ap.parse_args()
    tables = {name: load(path) for name, path in (m.split("=", 1) for m in args.models)}
    tasks = sorted(set.intersection(*(set(t) for t in tables.values())))
    pick = np.random.default_rng(0).integers(len(tasks), size=(args.draws, len(tasks)))
    point, draws = {}, {}
    print(f"{len(tasks)} tasks in common\n| model | success | preserved | valid code |\n|---|---|---|---|")
    for name, table in tables.items():
        counts = np.stack([table[t] for t in tasks])
        point[name], draws[name] = rates(counts.sum(0)), rates(counts[pick].sum(1))
        low, high = np.percentile(draws[name], [2.5, 97.5], axis=0) * 100
        cells = [f"{p:.1f} [{a:.1f}, {b:.1f}]" for p, a, b in zip(point[name] * 100, low, high)]
        print(f"| {name} | " + " | ".join(cells) + " |")
    if args.pairs:
        print("\n| difference, points | success | preserved |\n|---|---|---|")
    for pair in args.pairs:
        a, b = pair.split(":")
        delta = (draws[b] - draws[a]) * 100
        low, high = np.percentile(delta, [2.5, 97.5], axis=0)
        cells = [f"{d:+.1f} [{x:+.1f}, {y:+.1f}]" for d, x, y in zip((point[b] - point[a]) * 100, low, high)]
        print(f"| {b} - {a} | {cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    main()
