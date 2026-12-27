"""Build the pilot: ten tasks for each of the four families.

    python scripts/build_limits.py --real picks/steps --out limits_pilot      # needs a display (Xvfb)
"""
from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SYSTEM = """You write build123d 0.10 (Python) code for exact mechanical CAD work. Lengths are mm.
Everything in build123d and the `math` module is available (plus heapq, itertools and random). Files, other imports and getattr are not. The code may run for up to 60 seconds.
{more}
You answer once and cannot run code first. Reply with one ```python block that sets `{name}`."""
PART = "The part to change is already loaded as `part`; its code can measure it. Leave the changed part, one valid solid, in `result`. Every face that the request does not affect must stay exactly where it is."
NEW = "Leave the part, one valid solid, in `result`."


def rebuild(key, out):
    from build123d import export_step, import_step
    from limits.rebuild import TASKS
    from stepedit import real
    from stepedit.render import render
    make, old, new, text = TASKS[key]
    for n, v in (("input", old), ("target", new)):
        solids = make(v).solids()
        assert len(solids) == 1 and solids[0].is_valid, (n, len(solids))
        export_step(solids[0], str(out / f"{n}.step"))
        render(out / f"{n}.step", out / f"{n}.png")
    faces(out)
    shape = real.unify(import_step(str(out / "input.step")).solids()[0].wrapped)
    return dict(text=f"Faces of the part:\n{real.describe(shape)}\n\nRequest: {text}", system=SYSTEM.format(more=PART, name="result"), pictures=["input.png"])


def faces(out):
    """The target scores 1 and the starting point does not."""
    from stepedit.real import load
    from stepedit.reward import EditScorer
    a, b = load(out / "input.step"), load(out / "target.step")
    s = EditScorer(a, b)
    assert s.score(b).success and not s.score(a).success, "score"


def chain(seed, out, steps=15):
    from build123d import export_step
    from limits.chain import build, task
    a, b, text = task(seed, steps)
    for n, s in (("input", a), ("target", b)):
        export_step(build(s).solids()[0], str(out / f"{n}.step"))
    faces(out)
    x0, x1, y0, y1, t = a["plate"]
    text = text.replace("The part is a plate with", f"The part is a plate from ({x0}, {y0}, 0) to ({x1}, {y1}, {t}) with", 1)
    return dict(text=text, system=SYSTEM.format(more=PART, name="result"), pictures=[])


def drawing(folder, out, hard=False):
    from build123d import Box, Pos, export_step, import_step
    from limits.drawing import TEXT, draw, suitable
    from stepedit import real
    part = suitable(real.unify(import_step(str(Path(folder) / "input.step")).solids()[0].wrapped), *((70, 260) if hard else (16, 60)))
    if part is None:
        return None
    table = draw(part, out, 58, 70, (1900, 1500)) if hard else draw(part, out)
    if table is None:
        return None
    export_step(part.solids()[0], str(out / "target.step"))
    s = part.bounding_box().size
    export_step(Pos(s.X / 2, s.Y / 2, s.Z / 2) * Box(s.X, s.Y, s.Z), str(out / "input.step"))
    faces(out)
    f = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")  # noqa: E731
    return dict(text=TEXT.format(size=f"{f(s.X)} x {f(s.Y)} x {f(s.Z)} (X, Y, Z)", table=table), n_faces=len(part.faces()),
                system=SYSTEM.format(more=NEW, name="result"), pictures=["view-front.png", "view-top.png", "view-right.png"])


def marked(folder, out):
    from build123d import export_step, import_step
    from limits import marked as K
    from stepedit import real
    from stepedit.render import render
    shape = real.unify(import_step(str(Path(folder) / "input.step")).solids()[0].wrapped)
    seed = Path(folder).name
    try:
        chosen, way = K.pick(shape, seed)
    except ValueError:
        return None
    after = shape
    for c, _ in chosen:
        after = real._bool(after, real._rod(c, c.radius), cut=False)
    assert real.sound(after), "unsound"
    export_step(real.wrap(shape).solids()[0], str(out / "input.step"))
    export_step(real.wrap(after).solids()[0], str(out / "target.step"))
    faces(out)
    # a second point one radius away, square to the view, gives the size of a hole in pixels
    side = [(-way[1], way[0], 0)] * len(chosen)
    n = (way[0] ** 2 + way[1] ** 2) ** .5
    points = [p for _, p in chosen] + [tuple(a + c.radius * b / n for a, b in zip(p, s)) for (c, p), s in zip(chosen, side)]
    px = render(out / "input.step", out / "shot.png", views=(("screenshot", way, (0, 0, 1)),), columns=1, size=1300, points=points, cross=True)
    k = len(chosen)
    K.mark(out / "shot.png", px[:k], [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** .5 for a, b in zip(px[:k], px[k:])], seed)
    holes = sum(c.concave and c.sweep > 6.28 for c in real.cylinders(shape))
    return dict(text=K.TEXT.format(n=k, faces=real.describe(shape)), n_faces=holes, system=SYSTEM.format(more=PART, name="result"), pictures=["shot.png"])


def depth(pairs, seed, out):
    from build123d import Box, Pos, export_step
    from limits import depth as D
    from limits.drawing import draw
    prisms = D.layout(pairs, seed)
    part = D.build(prisms)
    solids = part.solids()
    assert len(solids) == 1 and solids[0].is_valid, len(solids)
    assert draw(solids[0], out, 78, 0, (1900, 1500)) == "", "crowded"
    export_step(solids[0], str(out / "target.step"))
    s = solids[0].bounding_box().size
    export_step(Pos(s.X / 2, s.Y / 2, s.Z / 2) * Box(s.X, s.Y, s.Z), str(out / "input.step"))
    faces(out)
    (out / "truth.json").write_text(json.dumps(prisms))
    size = f"{s.X:.0f} x {s.Y:.0f} x {s.Z:.0f} (X, Y, Z)"
    return dict(text=D.TEXT.format(size=size), told=D.told(prisms), n_faces=len(solids[0].faces()),
                system=SYSTEM.format(more=NEW, name="result"), pictures=["view-front.png", "view-top.png", "view-right.png"])


def dfm(level, seed, out):
    from build123d import export_step
    from limits import dfm as D
    from stepedit import real
    from stepedit.render import render
    spec, fixed = D.task(level, seed)
    part, right = D.build(spec), D.build(spec, fixed)
    export_step(part.solids()[0], str(out / "input.step"))
    export_step(right.solids()[0], str(out / "answer.step"))
    assert D.check(spec, right) is None, D.check(spec, right)
    assert D.check(spec, part), "the starting part breaks no rule"
    (out / "spec.json").write_text(json.dumps(spec))
    render(out / "input.step", out / "input.png")
    words = f"Faces of the part:\n{real.describe(real.unify(part.solids()[0].wrapped))}\n\n{D.text(spec)}"
    return dict(text=words, system=SYSTEM.format(more="The part is already loaded as `part`; its code can measure it. " + NEW, name="result"),
                pictures=["input.png"], broken=D.check(spec, part), obvious=D.check(spec, D.build(spec, D.naive(spec))))


def fit(kind, seed, out):
    from build123d import Compound, export_step
    from limits import fit as F
    if kind == "tubes":
        spec, text = F.tubes_task(seed)
        F.save(out, spec)
        export_step(F.solid(spec["tubes"][0]["obstacles"][0]), str(out / "input.step"))
        return dict(text=text, system=SYSTEM.format(more="There is no solid to build here.", name="points"), pictures=[])
    if kind == "tube":
        spec, text = F.tube_task(seed)
        assert F.check_points(spec, spec["answer"]) is None, F.check_points(spec, spec["answer"])
        F.save(out, spec)
        export_step(Compound([F.solid(o) for o in spec["obstacles"]]), str(out / "input.step"))
        return dict(text=text, system=SYSTEM.format(more="There is no solid to build here.", name="points"), pictures=[])
    spec, text, answer = F.bracket_task(seed)
    assert F.check_bracket(spec, answer) is None
    F.save(out, spec)
    export_step(answer, str(out / "answer.step"))
    export_step(Compound([F.solid(o) for o in spec["obstacles"]]), str(out / "input.step"))
    return dict(text=text, system=SYSTEM.format(more="The obstacles are loaded as `part`, one compound. " + NEW, name="result"), pictures=[])


def one(family, name, fn, args, *extra):
    *extra, root = extra
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    try:
        row = fn(*args, out, *extra)
        return row and {"task_id": name, "family": family, "folder": str(out), **row}
    except Exception:  # noqa: BLE001
        return {"task_id": name, "failed": traceback.format_exc()[-600:]}


def main() -> None:
    from limits.rebuild import TASKS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="drawing,rebuild,chain,tube,bracket")
    args = ap.parse_args()
    only, jobs = args.only.split(","), []
    if "rebuild" in only:
        jobs += [("rebuild", f"rebuild-{k}", rebuild, (k,)) for k in TASKS]
    if "chain" in only:
        jobs += [("chain", f"chain-{k}", chain, (k,)) for k in range(10)]
    for kind in ("tube", "bracket"):
        if kind in only:
            jobs += [("fit", f"{kind}-{k}", fit, (kind, k)) for k in range(5)]
    if "drawing" in only:
        jobs += [("drawing", f"drawing-{f.name[5:13]}", drawing, (str(f),)) for f in sorted(args.real.glob("real-*"))]
    # second level, after the first was solved
    if "chain60" in only:
        jobs += [("chain", f"chain60-{k}", chain, (k,), 60) for k in range(100, 105)]
    if "tubes" in only:
        jobs += [("fit", f"tubes-{k}", fit, ("tubes", k)) for k in range(5)]
    if "drawing80" in only:
        jobs += [("drawing", f"drawing80-{f.name[5:13]}", drawing, (str(f),), True) for f in sorted(args.real.glob("real-*"))]
    if "marked" in only:
        jobs += [("marked", f"marked-{f.name[5:13]}", marked, (str(f),)) for f in sorted(args.real.glob("real-*"))]
    if "depth" in only:
        jobs += [("depth", f"depth{p}-{k}", depth, (p, k)) for p in (2, 4, 8) for k in range(10)]
    if "dfm" in only:
        jobs += [("dfm", f"dfm{p}-{k}", dfm, (p, k)) for p in (1, 2, 3) for k in range(10)]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for f in as_completed([pool.submit(one, *j, str(args.out.resolve())) for j in jobs]):
            r = f.result()
            if r and "failed" in r:
                print("FAILED", r["task_id"], r["failed"], flush=True)
            elif r:
                rows.append(r)
                print("ok", r["task_id"], r.get("n_faces", ""), flush=True)
    rows.sort(key=lambda r: r["task_id"])
    with (args.out / f"tasks-{'-'.join(only)}.jsonl").open("w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
