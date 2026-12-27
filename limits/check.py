"""Score one reply on one task of any family."""
from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

from stepedit import real
from stepedit.env import extract_code
from stepedit.sandbox import run_edit

SEND = '''
def _send(v):
    return round(float(v), 4) if isinstance(v, (int, float)) else [_send(c) for c in v]
raise ValueError("POINTS " + repr(_send(points)).replace(" ", ""))
'''


def score(task: dict, reply: str, keep: str | None = None) -> dict:
    """``success``, a partial ``total`` where one exists, and why it failed. Set STEPEDIT_CPU_SECONDS=60."""
    from limits import fit
    folder = Path(task["folder"])
    spec = json.loads((folder / "spec.json").read_text()) if (folder / "spec.json").exists() else {}
    if not spec and keep is None:
        return real.score(str(folder), reply)
    code = extract_code(reply)
    if code is None:
        return {"success": False, "error": "no code block"}
    if spec.get("kind") in ("tube", "tubes"):
        with tempfile.TemporaryDirectory() as tmp:
            error = run_edit(code + SEND, folder / "input.step", Path(tmp) / "x.step") or "no points"
        if not error.startswith("ValueError: POINTS "):
            return {"success": False, "error": error}
        points = ast.literal_eval(error[len("ValueError: POINTS "):error.rindex("]") + 1])
        try:
            broken = fit.check_points(spec, points) if spec["kind"] == "tube" else fit.check_many(spec["tubes"], points)
        except (ValueError, ZeroDivisionError, TypeError) as exc:
            broken = f"degenerate route: {exc}"
        return {"success": broken is None, "error": broken, "points": points}
    from build123d import import_step
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(keep or tmp) / "candidate.step"
        error = run_edit(code, folder / "input.step", out)
        if error:
            return {"success": False, "error": error}
        part = import_step(str(out))
        if spec["kind"] == "dfm":
            from limits import dfm
            broken = dfm.check(spec, part)
        else:
            broken = fit.check_bracket(spec, part.solids()[0])
        return {"success": broken is None, "error": broken}
