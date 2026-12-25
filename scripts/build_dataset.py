"""Generate the splits. Everything is a function of the seed, nothing to download.

    python scripts/build_dataset.py --out data --train 4000 --eval 200

``eval`` uses the training families with unseen seeds, ``transfer`` a part family
that training never shows. Every reference solution is run and must earn 1.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

EVAL_OFFSET = 10_000_000  # far from any training seed


def make(job: tuple[int, bool, str]) -> dict | None:
    from stepedit.describe import describe_step
    from stepedit.env import messages, score_reply, write_task
    from stepedit.tasks import make_task

    seed, held_out, root = job
    task = make_task(seed, held_out=held_out)
    folder = write_task(task, Path(root))
    completion = f"```python\n{task.solution}\n```"
    try:
        if not score_reply(str(folder), completion)["success"]:
            return None
    except ValueError:  # two edits that cancel out: there is nothing to score
        return None
    return {
        "task_id": task.task_id, "folder": str(folder), "level": task.level,
        "family": task.family, "kinds": list(task.kinds),
        "prompt": messages(describe_step(folder / "input.step"), task.instruction),
        "completion": [{"role": "assistant", "content": completion}],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    from stepedit.env import available_cpus

    root = (args.out / "steps").resolve()
    splits = {
        "train": [(i, False, str(root)) for i in range(args.train)],
        "eval": [(EVAL_OFFSET + i, False, str(root)) for i in range(args.eval)],
        "transfer": [(EVAL_OFFSET + i, True, str(root)) for i in range(args.eval)],
    }
    with ProcessPoolExecutor(args.workers or available_cpus(), mp_context=get_context("spawn")) as pool:
        for name, jobs in splits.items():
            made = list(pool.map(make, jobs, chunksize=4))
            rows = [r for r in made if r]
            with (args.out / f"{name}.jsonl").open("w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            kinds = Counter(k for r in rows for k in r["kinds"])
            print(f"{name}: {len(rows)} tasks, {len(made) - len(rows)} dropped (no change, or reference below 1)  {dict(kinds)}")


if __name__ == "__main__":
    main()
