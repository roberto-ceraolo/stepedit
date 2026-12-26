"""Score saved replies on the four families.

    STEPEDIT_CPU_SECONDS=60 python scripts/score_limits.py --tasks tasks.jsonl --replies replies.jsonl --out scored.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from limits.check import score
from stepedit.env import _warm, available_cpus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--tasks", "--replies", "--out"):
        ap.add_argument(a, type=Path, required=True)
    args = ap.parse_args()
    tasks = {t["task_id"]: t for t in map(json.loads, args.tasks.open())}
    rows = [r for r in map(json.loads, args.replies.open()) if r["task_id"] in tasks]
    with ProcessPoolExecutor(available_cpus(), mp_context=mp.get_context("spawn"), initializer=_warm) as pool:
        scores = list(pool.map(score, [tasks[r["task_id"]] for r in rows], [r["reply"] for r in rows]))
    groups = defaultdict(list)
    with args.out.open("w") as out:
        for r, s in zip(rows, scores):
            out.write(json.dumps({**r, **s}) + "\n")
            groups[r["task_id"].split("-")[0]].append(s["success"])
            print("ok  " if s["success"] else "FAIL", r["task_id"], "" if s["success"] else
                  f"{s.get('achieved', '')} {s.get('preserved', '')} {s.get('error') or ''}"[:200])
    for g, v in sorted(groups.items()):
        print(f"{g:10s} {sum(v)} of {len(v)}")


if __name__ == "__main__":
    main()
