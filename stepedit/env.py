"""The environment: task files, prompt, and a process pool that scores replies."""
from __future__ import annotations

import multiprocessing as mp
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

SYSTEM = """You edit CAD parts with build123d (Python). The part is already loaded as `part`.
Write code that leaves the edited part, one valid solid, in `result`. Change only what is asked.
Everything in build123d is imported. Lengths are mm, coordinates are the part's own.

Use only these pieces. There is no feature history: you add and cut solids.
- Plane(origin=(x, y, z), z_dir=(0, 0, 1)) * Cylinder(radius, height)
- Plane(origin=(x, y, z), x_dir=(1, 0, 0), z_dir=(0, 0, 1)) * Box(a, b, c)   # a along x_dir, c along z_dir
- result += solid joins, result -= solid cuts
A placed solid is centred on `origin`, half its height on each side. z_dir is its axis.
To remove a hole or pocket, add a solid that fills it exactly. To remove a boss, cut it away.
A cut may run past the outer face of the part, so nothing thin is left behind.

Example. Edit: "Change the 10 mm hole centred at (5, 0, 0) to diameter 6 mm."
The hole wall runs along Z from z=-20 to z=0.
```python
result = part
result += Plane(origin=(5, 0, -10), z_dir=(0, 0, 1)) * Cylinder(5, 20)
result -= Plane(origin=(5, 0, -10), z_dir=(0, 0, 1)) * Cylinder(3, 22)
```

Reply with one short ```python block that starts with `result = part`. No comments, no explanation."""


def user_prompt(faces: str, instruction: str) -> str:
    return f"Faces of the part:\n{faces}\n\nEdit: {instruction}"


def messages(faces: str, instruction: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt(faces, instruction)}]


def extract_code(reply: str) -> str | None:
    """The last complete python block, ignoring any reasoning before it.

    Small models often drop a fence. Bare code is accepted: formatting is not the skill under test.
    """
    reply = reply.rsplit("</think>", 1)[-1]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    bare = re.sub(r"^```.*$", "", reply, flags=re.MULTILINE).strip()
    return bare if bare.startswith("result = part") else None


def write_task(task, root: Path) -> Path:  # type: ignore[no-untyped-def]
    """Write ``input.step`` and ``target.step``; returns the task directory."""
    from build123d import export_step

    folder = root / task.task_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in (("input", task.before), ("target", task.after)):
        path = folder / f"{name}.step"
        # Never reuse a file: it may come from an older version of the generator.
        partial = folder / f".{name}.{os.getpid()}"
        export_step(spec.build(), str(partial))
        partial.replace(path)
    return folder


@lru_cache(maxsize=64)
def _scorer(folder: str):  # type: ignore[no-untyped-def]
    from stepedit.faces import FacedPart
    from stepedit.reward import EditScorer

    return EditScorer(FacedPart(Path(folder) / "input.step"), FacedPart(Path(folder) / "target.step"))


@lru_cache(maxsize=64)
def _target_solid(folder: str):  # type: ignore[no-untyped-def]
    from build123d import import_step

    return import_step(str(Path(folder) / "target.step"))


def volume_iou(folder: str, candidate_step: Path) -> float:
    """Volume IoU with the target: the usual CAD reward, kept as a baseline."""
    from build123d import import_step

    target, candidate = _target_solid(folder), import_step(str(candidate_step))
    common = target.intersect(candidate)
    shared = sum(s.volume for s in common.solids()) if common else 0.0
    return min(1.0, shared / (target.volume + candidate.volume - shared))


def score_reply(folder: str, reply: str, iou: bool = False) -> dict:
    """Reward of one model reply. Failures score 0 and say why in ``error``.

    With *iou*, the volume IoU is measured too and returned as ``iou``.
    """
    from stepedit.faces import FacedPart
    from stepedit.sandbox import run_edit

    zero = {"total": 0.0, "strict": 0.0, "soft": 0.0, "achieved": 0.0, "preserved": 0.0, "success": False,
            "iou": 0.0}
    code = extract_code(reply)
    if code is None:
        return {**zero, "error": "no code block"}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "candidate.step"
        error = run_edit(code, Path(folder) / "input.step", out)
        if error:
            return {**zero, "error": error}
        try:
            candidate = FacedPart(out)
        except RuntimeError as exc:  # exported, but cannot be meshed
            return {**zero, "error": f"unusable result: {exc}"}
        scores = _scorer(folder).score(candidate).to_dict()
        if iou:
            try:
                scores["iou"] = volume_iou(folder, out)
            except Exception:  # noqa: BLE001 - a failed OCC boolean must not end a paid run
                scores["iou"] = 0.0
        return {**scores, "error": None}


def available_cpus() -> int:
    """CPUs this container may use. ``os.cpu_count`` reports the whole host on a rented pod."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:  # cgroup v2, then v1
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    except (OSError, ValueError):
        try:
            quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip()
            period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip()
        except OSError:
            return n
    if quota in ("max", "-1"):
        return n
    return max(1, min(n, round(int(quota) / int(period))))


def _warm() -> None:
    for name in ("OMP_NUM_THREADS", "TBB_NUM_THREADS"):
        os.environ[name] = "1"
    import stepedit.reward  # noqa: F401
    from stepedit.sandbox import limit_occ_threads

    limit_occ_threads()


class RewardPool:
    """Scores batches of replies on all cores. Create once, reuse."""

    def __init__(self, workers: int | None = None) -> None:
        self._pool = ProcessPoolExecutor(
            workers or available_cpus(), mp_context=mp.get_context("spawn"), initializer=_warm)

    def score(self, folders: list[str], replies: list[str], *, iou: bool = False) -> list[dict]:
        return list(self._pool.map(score_reply, folders, replies, [iou] * len(replies)))

    def close(self) -> None:
        self._pool.shutdown()
