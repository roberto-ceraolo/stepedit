"""What a model with tools gets: run code on the task's part, read the prints, see the result.

    python -m limits.workbench <task folder> < code.py      # JSON on stdout; needs a display for pictures

It never says whether the answer is right. Nothing about the target or the constraints' status is returned.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
from pathlib import Path


def main() -> None:
    os.environ.setdefault("STEPEDIT_CPU_SECONDS", "60")
    os.environ["STEPEDIT_PRINTS"] = "1"
    from stepedit import real
    from stepedit.sandbox import run_edit
    folder, code = Path(sys.argv[1]), sys.stdin.read()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "x.step"
        error = run_edit(code, folder / "input.step", out)
        notes = out.with_suffix(".txt")
        reply = {"printed": notes.read_text()[:12000] if notes.exists() else "", "error": error}
        if not error:
            from build123d import import_step
            from stepedit.render import render
            solid = import_step(str(out)).solids()[0]
            box = solid.bounding_box()
            reply["result"] = (f"one valid solid, volume {solid.volume:.2f}, {len(solid.faces())} faces, box "
                               f"{tuple(round(v, 3) for v in box.min)} to {tuple(round(v, 3) for v in box.max)}")
            reply["faces"] = real.describe(real.unify(solid.wrapped))[:12000]
            render(out, Path(tmp) / "x.png", size=520)
            reply["png"] = base64.b64encode((Path(tmp) / "x.png").read_bytes()).decode()
    print("\n@@" + json.dumps(reply))


if __name__ == "__main__":
    main()
