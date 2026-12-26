"""Does the model fix its own edit when it sees what the code did?

    python scripts/two_turns.py --model m --data data/eval.jsonl --out two.jsonl

Every first attempt gets two independent second turns with the same wording:
``feedback`` adds what the kernel says (the error, or the faces that appeared and
disappeared), ``retry`` adds nothing. The gap is the value of the information.
The target is never shown, nor is any score.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from rollout import sample
from stepedit.env import _warm, available_cpus, extract_code, score_reply

ASK = ("Check it against the edit. If it is right, reply with the same code. If not, reply with the "
       "corrected code. It starts again from the original `part`.")


def observe(folder: str, reply: str) -> str:
    """What a user without the answer could see after running the code."""
    from stepedit.describe import describe_step
    from stepedit.sandbox import run_edit

    code = extract_code(reply)
    if code is None:
        return "There was no code block to run."
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "candidate.step"
        error = run_edit(code, Path(folder) / "input.step", out)
        if error:
            return f"The code failed: {error[:300]}"
        before, after = (Counter(re.sub(r"^F\d+: ", "", line) for line in describe_step(p).splitlines())
                         for p in (Path(folder) / "input.step", out))
    gone, new = list((before - after).elements()), list((after - before).elements())
    if not gone and not new:
        return "The code ran, but no face of the part changed."
    return "\n".join(["The code ran.", "Faces that are gone:", *(gone or ["none"]),
                      "Faces that are new:", *(new or ["none"])])


def second_prompt(row: dict, reply: str, seen: str | None) -> list[dict]:
    text = f"{seen}\n\n{ASK}" if seen else ASK
    return [*row["prompt"], {"role": "assistant", "content": reply}, {"role": "user", "content": text}]


def interval(per_task: list[float], draws: int = 4000) -> str:
    rng, n = random.Random(0), len(per_task)
    means = sorted(sum(rng.choices(per_task, k=n)) / n for _ in range(draws))
    return f"{100 * sum(per_task) / n:+.1f} [{100 * means[int(.025 * draws)]:+.1f}, {100 * means[int(.975 * draws)]:+.1f}]"


def report(rows: list[dict]) -> str:
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task_id"]].append(r)
    ok = {a: [sum(r[a]["success"] for r in t) / len(t) for t in tasks.values()] for a in ("first", "retry", "feedback")}
    lines = [f"{a:9s} {interval(v)}" for a, v in ok.items()]
    for a, b in (("feedback", "retry"), ("feedback", "first"), ("retry", "first")):
        lines.append(f"{a} - {b}: {interval([x - y for x, y in zip(ok[a], ok[b])])}")
    for name, group in (("first right", [r for r in rows if r["first"]["success"]]),
                        ("first wrong, kernel error", [r for r in rows if r["first"]["error"]]),
                        ("first wrong, valid part", [r for r in rows if not r["first"]["success"] and not r["first"]["error"]])):
        if group:
            shares = ", ".join(f"{a} right {sum(r[a]['success'] for r in group) / len(group):.1%} "
                               f"(same code {sum(r[a]['same'] for r in group) / len(group):.0%})" for a in ("retry", "feedback"))
            lines.append(f"{name} (n={len(group)}): {shares}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--n", type=int, default=4, help="first attempts per task")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    args.think = False
    # sample() turns n=1 into greedy; second turns must be sampled like the first ones, so ask for 2 and keep 1.
    second = argparse.Namespace(**{**vars(args), "n": 2})
    rows = [json.loads(line) for line in args.data.open()][: args.limit]
    done: list[dict] = []
    with ProcessPoolExecutor(available_cpus(), mp_context=mp.get_context("spawn"), initializer=_warm) as pool, \
            ThreadPoolExecutor(args.concurrency) as threads, args.out.open("w") as out:
        def one(row: dict) -> list[dict]:
            made = []
            for reply in sample(args, row):
                first = pool.submit(score_reply, row["folder"], reply)
                seen = pool.submit(observe, row["folder"], reply).result()
                item = {"task_id": row["task_id"], "level": row["level"], "seen": seen,
                        "first": {"reply": reply, **first.result()}}
                for arm, shown in (("retry", None), ("feedback", seen)):
                    again = sample(second, {**row, "prompt": second_prompt(row, reply, shown)})[0]
                    item[arm] = {"reply": again, "same": extract_code(again) == extract_code(reply),
                                 **pool.submit(score_reply, row["folder"], again).result()}
                made.append(item)
            return made

        for made in threads.map(one, rows):
            done += made
            out.writelines(json.dumps(m) + "\n" for m in made)
            out.flush()
    print(report(done))


if __name__ == "__main__":
    main()
