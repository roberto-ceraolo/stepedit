"""Requests as a designer would write them, on real parts, with no coordinates or face names.

    python scripts/build_intent.py --real real --out intent      # after build_real.py

The 24 requests were written by hand (by Claude) after looking at each part. Each has one intended reading,
and the kernel builds that target. Needs a display for the pictures (Xvfb is enough).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stepedit import real

M = "ISO 273 medium fit"


def holes(s, d, where=lambda c: True):
    got = [c for c in real.cylinders(s) if c.concave and c.sweep > 6.28 and abs(2 * c.radius - d) < 1e-3 and where(c)]
    assert got, f"no hole of {d}"
    return got


def size(s, new, *picks):
    for c in picks:
        s = real._redrill(s, c, new / 2)
    return s


def fill(s, *picks):
    for c in picks:
        s = real._bool(s, real._rod(c, c.radius), cut=False)
    return s


def grow(s, normal, step, test, count=1):
    from build123d import Face
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.gp import gp_Vec
    flat = [f for f in real._faces(s) if real._surface(f).GetType() == GeomAbs_Plane]
    flat = [f for f in flat if (Face(f).normal_at() - _vec(normal)).length < 1e-6 and test(Face(f).center())]
    assert len(flat) == count, len(flat)
    for f in flat:
        s = real._bool(s, BRepPrimAPI_MakePrism(f, gp_Vec(*(step * n for n in normal))).Shape(), cut=False)
    return s


def _vec(v):
    from build123d import Vector
    return Vector(*v)


def chamfer(s, amount, d):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    op = BRepFilletAPI_MakeChamfer(s)
    for c in holes(s, d):
        for e in real._edges(c.face):
            if not real._seam(e, c.face):
                op.Add(amount, e)
    op.Build()
    return real.unify(op.Shape())


def refillet(s, old, new):
    from build123d import Edge, Vertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    faces = real._rounds(s)[old]
    sharp, shell = real._defeature(s, faces), real.wrap(s).shells()[0].wrapped
    op = BRepFilletAPI_MakeFillet(sharp)
    for e in real._edges(sharp):
        m = Edge(e).position_at(.5)
        if BRepExtrema_DistShapeShape(Vertex(m.X, m.Y, m.Z).wrapped, shell).Value() > .05 * old:
            op.Add(new, e)
    op.Build()
    return real.unify(op.Shape())


def deepen(s, more, d):
    for c in holes(s, d):  # the counterbores of this part run along +Y
        s = real._bool(s, real._rod(c, c.radius, c.low, tuple(v + more * (i == 1) for i, v in enumerate(c.high))), cut=True)
    return s


TASKS = {
    "00126076": ("The pivot pin is now 16 mm in diameter. Open the pin holes in the two lugs to exactly 16 mm. The mounting holes in the feet stay as they are.",
                 lambda s: size(s, 16, *holes(s, 13))),
    "00803823": ("The middle bearing becomes a 608, so its seat must be 22 mm in diameter. The four outer seats do not change.",
                 lambda s: size(s, 22, *holes(s, 20, lambda c: abs(c.low[0]) + abs(c.low[2]) < 1))),
    "00868485": (f"The four corner screw holes came out with slightly different sizes. Make them all clearance holes for M6 ({M}).",
                 lambda s: size(s, 6.6, *(c for d in (5.9454, 5.9902, 6.0736, 6.0745) for c in holes(s, d)))),
    "00074914": (f"We are switching the corner screws to M4. Open the four through bores to M4 clearance ({M}), and leave the recesses for the screw heads as they are.",
                 lambda s: size(s, 4.5, *holes(s, 3.2))),
    "00136719": ("The two screw holes on the -X side of the front plate are not used any more. Close them, flush on both sides.",
                 lambda s: fill(s, *holes(s, 10, lambda c: c.low[0] < 0))),
    "00261919": ("The cage will carry larger balls. Make every ball pocket 6.6 mm in diameter.", lambda s: size(s, 6.6, *holes(s, 6.2))),
    "00164609": (f"Open the holes in all eight screw bosses around the ring to M6 clearance ({M}).", lambda s: size(s, 6.6, *holes(s, 5.1594))),
    "00393774": ("The shaft is now 35 mm in diameter. Open the bore in the bearing boss to exactly 35 mm.", lambda s: size(s, 35, *holes(s, 32))),
    "00139501": ("Open the shaft bore in the middle of the wheel to 12 mm, then break its edge with a 0.5 mm x 45 degree chamfer on both sides.",
                 lambda s: chamfer(size(s, 12, *holes(s, 11)), .5, 12)),
    "00610749": (f"The cross bolt goes from M3 to M4. It passes freely through one arm of the fork and threads into the other. Resize both arm holes: M4 clearance ({M}) in the free arm, 3.3 mm tap drill in the threaded arm. The hole in the bridge stays.",
                 lambda s: size(size(s, 4.5, *holes(s, 3.5)), 3.3, *holes(s, 2.6, lambda c: c.low[1] > 5))),
    "00752204": ("We no longer pass a cable through the middle of the dish. Close that hole, flush on both sides.", lambda s: fill(s, *holes(s, 10))),
    "00162507": (f"The clamp will be held with M5 screws. Open its mounting holes to M5 clearance ({M}).", lambda s: size(s, 5.5, *holes(s, 3.7973))),
    "00675922": ("The two smaller of the three round holes should be the same size. Enlarge the smallest one to match the other.",
                 lambda s: size(s, 2 * holes(s, 11.1603)[0].radius, *holes(s, 10.3895))),
    "00878980": ("Drop the centre bearing: fill the middle hole completely so the hub is solid, and keep the three outer seats.",
                 lambda s: fill(s, *holes(s, 50, lambda c: abs(c.low[0]) + abs(c.low[1]) < 1))),
    "00410953": (f"The two screw holes in the upright wall should be M4 clearance holes ({M}). The big opening in the base stays.",
                 lambda s: size(s, 4.5, *holes(s, 2.8473))),
    "00192681": ("Make the spout on top of the funnel 10 mm longer, with the same bore and wall thickness.",
                 lambda s: grow(s, (0, 0, 1), 10, lambda c: c.Z > 49)),
    "00006828": ("The hub on top of the disc is too short for the pulley. Make it 4 mm taller, with the bore running through the added length.",
                 lambda s: grow(s, (0, 0, 1), 4, lambda c: c.Z > 13)),
    "00329135": ("The horizontal cross hole that runs through the body from side to side is not needed. Fill it, flush with both sides.",
                 lambda s: fill(s, *holes(s, 20.32))),
    "00748258": ("The two round pegs on opposite sides of the hexagonal body must stick out 2 mm further. Keep their diameter.",
                 lambda s: grow(grow(s, (0, 0, 1), 2, lambda c: c.Z > 22), (0, 0, -1), 2, lambda c: c.Z < -7)),
    "00092963": ("The heads of the three screws stand 1 mm proud of the plate. Deepen their counterbores by 1 mm so that they sit flush.",
                 lambda s: deepen(s, 1, 6)),
    "00467576": ("Round the four corners of the larger outline of the cover more generously: 4 mm radius instead of the present one.",
                 lambda s: refillet(s, 2.54, 4)),
    "00333151": ("The washer goes on a 7 mm shaft. Open the centre hole to exactly 7 mm.", lambda s: size(s, 7, *holes(s, 6.4))),
    "00123720": (f"Open the four corner screw holes of the frame to M3 clearance ({M}).", lambda s: size(s, 3.4, *holes(s, 3))),
    "00819776": ("Close the smallest pair of round holes, flush on both sides. Every other opening stays.", lambda s: fill(s, *holes(s, 4.2268))),
}

HOW = ("\n\nYou answer once and cannot run code first. Your code can measure the part itself: for example "
       "part.faces().filter_by(GeomType.CYLINDER) gives faces with .radius, .center() and .axis_of_rotation.")


def main() -> None:
    from build123d import export_step, import_step

    from stepedit.render import render
    from stepedit.reward import EditScorer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, (text, edit) in TASKS.items():
        source = next((args.real / "steps").glob(f"real-{key}*"))
        folder = args.out / key
        folder.mkdir(exist_ok=True)
        (folder / "input.step").write_bytes((source / "input.step").read_bytes())
        start = real.unify(import_step(str(folder / "input.step")).solids()[0].wrapped)
        try:
            after = edit(start)
            assert real.sound(after), "unsound"
            export_step(real.wrap(after).solids()[0], str(folder / "target.step"))
            a, b = real.load(folder / "input.step"), real.load(folder / "target.step")
            scorer = EditScorer(a, b)
            assert scorer.score(b).success and not scorer.score(a).success, "score"
        except Exception as exc:  # noqa: BLE001
            print("FAILED", key, repr(exc)[:200])
            continue
        render(folder / "input.step", folder / "input.png")
        render(folder / "target.step", folder / "target.png")
        listing = real.describe(start)
        rows.append({"task_id": f"intent-{key}", "folder": str(folder.resolve()), "level": 1, "kinds": ["intent"],
                     "text": text, "system": real.SYSTEM + HOW, "faces": listing, "box": listing.splitlines()[0]})
        print(key, "faces", len(a.faces), "->", len(b.faces), flush=True)
    with (args.out / "intent.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(len(rows), "tasks")


if __name__ == "__main__":
    main()
