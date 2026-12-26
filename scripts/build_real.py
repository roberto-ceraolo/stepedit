"""Edit tasks on real parts, from the Autodesk copy of ABC (single solids, read remotely).

    python scripts/build_real.py --picks picks.json --out real --tasks 50

*picks* lists candidate solids (shard, group, row, stem). Each candidate tries the edits in its own order;
tasks are then chosen so that kinds are balanced. Every target must score 1 and the unchanged part must not.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = ("https://huggingface.co/datasets/ADSKAILab/ABC-1M/resolve/main/test/"
        "brepgen-3ef62ce8a7854009b733e55be707626c-{:06d}-000000-0.parquet")


# The second edit would erase the first one.
POINTLESS = {("change_fillets", "remove_fillets"), ("resize_holes", "delete_hole"), ("move_hole", "delete_hole")}


def fetch(picks: list[dict], out: Path) -> None:
    import fsspec
    import pyarrow.parquet as pq

    def one(p: dict) -> None:
        path = out / f"{p['stem']}.brep"
        if not path.exists():
            f = pq.ParquetFile(fsspec.open(BASE.format(p["shard"]), block_size=1 << 16).open())
            text = f.read_row_group(p["group"], columns=["bytes"])["bytes"][p["row"]].as_py()
            path.write_bytes(text.rstrip() + b"\n\n+1 0 \n")  # the dataset leaves out the line naming the root shape
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(one, picks))


def solid_from(brep: Path):
    """The dataset stores loose faces: sew them back into one closed solid."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepLib import BRepLib
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopoDS import TopoDS, TopoDS_Shape

    from stepedit import real

    raw = TopoDS_Shape()
    BRepTools.Read_s(raw, str(brep), BRep_Builder())
    sew = BRepBuilderAPI_Sewing(1e-4)
    for face in real._faces(raw):
        sew.Add(face)
    sew.Perform()
    shell = sew.SewedShape()
    if shell.ShapeType() != TopAbs_SHELL or sew.NbFreeEdges():
        raise ValueError("does not close")
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shell)).Solid()
    BRepLib.OrientClosedSolid_s(solid)
    return solid


def make(i: int, stem: str, brep: Path, out: Path) -> None:
    """Runs in a forked child. Writes the task folder with ``task.json`` last."""
    from build123d import export_step, import_step

    from stepedit import real
    from stepedit.reward import EditScorer

    folder = out / f"real-{stem}"
    folder.mkdir(parents=True, exist_ok=True)
    export_step(real.wrap(real.unify(solid_from(brep))).solids()[0], str(folder / "input.step"))
    start = real.unify(import_step(str(folder / "input.step")).solids()[0].wrapped)
    diag = real.wrap(start).bounding_box().diagonal
    if not real.sound(start) or not 10 < diag < 1000:
        raise ValueError("unsuitable part")
    prompt = real.describe(start)
    if len(prompt) > 14000 or prompt.count("bspline") > 6:
        raise ValueError("too complex to list")
    names = sorted(real.EDITS)
    first = names[i % len(names)]  # extruding a face fits almost any part, so it only goes last
    order = [first, *sorted((k for k in names if k != first), key=lambda k: (k == "extend_face", k))]
    rng, why = random.Random(f"real-{stem}"), []
    for kind in order:
        try:
            text, after = real.apply(kind, rng, start)
        except Exception as exc:  # noqa: BLE001 - this part does not allow this edit
            why.append(f"{kind}: {exc!r}"[:90])
            continue
        kinds, level = [kind], 1
        if i % 2:
            for second in rng.sample([k for k in names if k != kind], len(names) - 1):
                if (kind, second) in POINTLESS:
                    continue
                try:
                    more, after2 = real.apply(second, rng, after)
                except Exception:  # noqa: BLE001
                    continue
                text, after, kinds, level = f"{text} Then: {more}", after2, [kind, second], 2
                break
        export_step(real.wrap(after).solids()[0], str(folder / "target.step"))
        a, b = real.load(folder / "input.step"), real.load(folder / "target.step")
        scorer = EditScorer(a, b)
        if not scorer.score(b).success or scorer.score(a).success:
            raise ValueError("target does not score 1")
        (folder / "task.json").write_text(json.dumps({
            "task_id": folder.name, "folder": str(folder.resolve()), "level": level, "family": "abc", "kinds": kinds,
            "faces": len(a.faces), "diagonal": round(diag, 2), "prompt": [
                {"role": "system", "content": real.SYSTEM},
                {"role": "user", "content": f"Faces of the part:\n{prompt}\n\nEdit: {text}"}]}))
        return
    raise ValueError("no edit fits; " + "; ".join(why))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seconds", type=int, default=60, help="limit per candidate")
    args = ap.parse_args()
    picks = json.loads(args.picks.read_text())
    breps, steps = args.out / "brep", args.out / "steps"
    breps.mkdir(parents=True, exist_ok=True)
    fetch(picks, breps)
    print("fetched", len(picks), flush=True)
    import build123d  # noqa: F401 - loaded once, inherited by every child
    running, todo = {}, list(enumerate(picks))
    while todo or running:
        while todo and len(running) < args.workers:
            i, p = todo.pop(0)
            pid = os.fork()
            if pid == 0:
                signal.alarm(args.seconds)  # the default action also stops native code
                from stepedit.sandbox import limit_occ_threads
                try:
                    limit_occ_threads()
                    make(i, p["stem"], breps / f"{p['stem']}.brep", steps)
                    note = "ok"
                except BaseException as exc:  # noqa: BLE001
                    note = f"{exc!r}"[:700]
                (breps / f"{p['stem']}.note").write_text(note)
                os._exit(0)
            running[pid] = p
        pid, _ = os.waitpid(-1, 0)
        running.pop(pid, None)
        time.sleep(0)
    made = [json.loads(f.read_text()) for f in sorted(steps.glob("*/task.json"))]
    made = [t for t in made if tuple(t["kinds"]) not in POINTLESS]
    random.Random(0).shuffle(made)
    chosen: list[dict] = []
    used: Counter = Counter()
    while made and len(chosen) < args.tasks:  # the task whose kinds are rarest so far
        best = min(made, key=lambda t: (sum(used[k] for k in t["kinds"]) / len(t["kinds"]), t["level"] != 1 + len(chosen) % 2))
        made.remove(best)
        chosen.append(best)
        used.update(best["kinds"])
    with (args.out / "real.jsonl").open("w") as f:
        f.writelines(json.dumps(t) + "\n" for t in chosen)
    print(len(chosen), "tasks,", len(made), "spare;", dict(used), Counter(t["level"] for t in chosen))


if __name__ == "__main__":
    main()
