"""Score saved replies on real-part tasks.

    python scripts/score_real.py --data real/real.jsonl --replies replies.jsonl --out scored.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from stepedit.env import _warm, available_cpus
from stepedit.real import score


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--replies", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tasks = {t["task_id"]: t for t in map(json.loads, args.data.open())}
    rows = [r for r in map(json.loads, args.replies.open()) if r["task_id"] in tasks]
    with ProcessPoolExecutor(available_cpus(), mp_context=mp.get_context("spawn"), initializer=_warm) as pool:
        scores = list(pool.map(score, [tasks[r["task_id"]]["folder"] for r in rows], [r["reply"] for r in rows]))
    groups = defaultdict(list)
    with args.out.open("w") as out:
        for r, s in zip(rows, scores):
            t = tasks[r["task_id"]]
            out.write(json.dumps({"task_id": r["task_id"], "level": t.get("level"), "kinds": t["kinds"],
                                  "reply": r["reply"], **s}) + "\n")
            for g in ("all", f"level {t['level']}", *t["kinds"]):
                groups[g].append(s["success"])
    for g, v in sorted(groups.items()):
        print(f"{g:16s} {sum(v):3d} of {len(v):3d}  {sum(v) / len(v):6.1%}")


if __name__ == "__main__":
    main()
