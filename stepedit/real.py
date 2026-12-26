"""Edits on real parts (ABC dataset). The CAD kernel builds each target, with no feature history.

A real part has rounds, chamfers, slanted axes and coordinates that are not round, so three things
differ from the synthetic tasks: the face list gives 4 decimals and describes partial cylinders,
cones and tori, the prompt allows all of build123d, and faces thinner than the tolerance are not scored.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

SYSTEM = """You edit real CAD parts with build123d 0.10 (Python). The part is already loaded as `part`.
Write code that leaves the edited part, one valid solid, in `result`. Change only what is asked: every
other face must stay exactly where it is. Lengths are mm, coordinates are the part's own.

Everything in build123d and the `math` module is available: solids, booleans, extrude, fillet, chamfer,
and selectors such as part.faces(), part.edges(), .filter_by(), .sort_by(). There is no feature history,
and files, other imports and getattr are not available. For example:
- result = part - Plane(origin=(x, y, z), z_dir=(0, 0, 1)) * Cylinder(radius, height)   # centred on origin
- to remove a hole, add a solid that fills it exactly; a cut may run past the outer face of the part

Reply with one ```python block that sets `result`."""


def _r(v: float, places: int = 4) -> str:
    text = f"{round(v, places) + 0.0:.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _v(p, places: int = 4) -> str:
    return "(" + ", ".join(_r(c, places) for c in p) + ")"


def _dir(p) -> str:
    """Directions get 6 decimals: over 100 mm a fourth decimal already moves a point by 0.01 mm."""
    return _v(p, 6)


@dataclass
class Cyl:
    """A cylindrical face. ``rims`` are its circular ends when it is a full, uninterrupted cylinder."""

    face: object
    radius: float
    axis: tuple
    low: tuple
    high: tuple
    sweep: float
    concave: bool
    clean: bool = False
    ends: list = field(default_factory=list)  # per end: "open" (inner rim of a flat face), "floor", or None

    @property
    def length(self) -> float:
        return math.dist(self.low, self.high)


def wrap(shape):
    """An OCC solid or compound as a build123d object."""
    from build123d import Compound, Solid
    from OCP.TopAbs import TopAbs_SOLID
    return Solid(shape) if shape.ShapeType() == TopAbs_SOLID else Compound(shape)


def unify(shape):
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    u.Build()
    return u.Shape()


def _faces(shape) -> list:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        out.append(TopoDS.Face_s(ex.Current()))
        ex.Next()
    return out


def _edges(shape) -> list:
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    out, seen, ex = [], [], TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge_s(ex.Current())
        if not any(e.IsSame(s) for s in seen):
            seen.append(e)
            out.append(e)
        ex.Next()
    return out


def _xyz(p) -> tuple:
    return (p.X(), p.Y(), p.Z())


def _surface(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    return BRepAdaptor_Surface(face)


def _concave(face, s, axis) -> bool:
    """Does the outward normal point towards the axis?"""
    from build123d import Face
    u, v = (s.FirstUParameter() + s.LastUParameter()) / 2, (s.FirstVParameter() + s.LastVParameter()) / 2
    p = _xyz(s.Value(u, v))
    n = Face(face).normal_at(p)
    o, d = _xyz(axis.Location()), _xyz(axis.Direction())
    t = sum((p[i] - o[i]) * d[i] for i in range(3))
    return sum(c * (o[i] + t * d[i] - p[i]) for i, c in enumerate((n.X, n.Y, n.Z))) > 0


def _span(face) -> str:
    from build123d import Face
    b = Face(face).bounding_box()
    return f"spans {_v((b.min.X, b.min.Y, b.min.Z))} to {_v((b.max.X, b.max.Y, b.max.Z))}"


def cylinders(shape) -> list[Cyl]:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    owners = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)
    out = []
    for f in _faces(shape):
        s = _surface(f)
        if s.GetType() != GeomAbs_Cylinder:
            continue
        c = s.Cylinder()
        ax = c.Axis()
        d, o = _xyz(ax.Direction()), _xyz(ax.Location())
        at = lambda v: tuple(o[i] + v * d[i] for i in range(3))  # noqa: E731
        sweep = s.LastUParameter() - s.FirstUParameter()
        cyl = Cyl(f, c.Radius(), d, at(s.FirstVParameter()), at(s.LastVParameter()), sweep, _concave(f, s, ax))
        rims = [e for e in _edges(f) if not _seam(e, f)]
        if sweep > 2 * math.pi - 1e-6 and len(rims) == 2:
            curves = [BRepAdaptor_Curve(e) for e in rims]
            if all(k.GetType() == GeomAbs_Circle and k.IsClosed() and abs(k.Circle().Radius() - cyl.radius) < 1e-6
                   and k.Circle().Axis().Direction().IsParallel(ax.Direction(), 1e-6) for k in curves):
                order = sorted(zip(curves, rims), key=lambda t: sum(a * b for a, b in zip(_xyz(t[0].Circle().Location()), d)))
                for curve, rim in order:
                    end = None
                    for g in owners.FindFromKey(rim):
                        g = TopoDS.Face_s(g)
                        if g.IsSame(f) or _surface(g).GetType() != GeomAbs_Plane:
                            continue
                        if not _surface(g).Plane().Axis().Direction().IsParallel(ax.Direction(), 1e-6):
                            continue
                        outer = any(e.IsSame(rim) for e in _edges(BRepTools.OuterWire_s(g)))
                        end = "floor" if outer else "open"
                    cyl.ends.append(end)
                cyl.clean = all(cyl.ends) and "open" in cyl.ends
        out.append(cyl)
    return out


def _seam(edge, face) -> bool:
    from OCP.BRep import BRep_Tool
    return BRep_Tool.IsClosed_s(edge, face) or BRep_Tool.Degenerated_s(edge)


def describe(shape) -> str:
    from build123d import Face
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
    b = wrap(shape).bounding_box()
    lines = []
    for c in cylinders(shape):
        kind = ("hole wall" if c.concave else "outer cylinder") if c.sweep > 2 * math.pi - 1e-6 else (
            f"{'concave' if c.concave else 'convex'} arc of {math.degrees(c.sweep):.1f} degrees")
        lines.append((0, f"cylinder, {kind}, diameter {_r(2 * c.radius)}, axis from {_v(c.low)} to {_v(c.high)}"))
    for f in _faces(shape):
        s, t = _surface(f), _surface(f).GetType()
        if t == GeomAbs_Plane:
            n = Face(f).normal_at()
            lines.append((1, f"plane, outward normal {_dir((n.X, n.Y, n.Z))}, {_span(f)}"))
        elif t == GeomAbs_Cone:
            k = s.Cone()
            half, r0 = k.SemiAngle(), k.RefRadius()
            o, d = _xyz(k.Axis().Location()), _xyz(k.Axis().Direction())
            e = [(abs(r0 + v * math.sin(half)), tuple(o[i] + v * math.cos(half) * d[i] for i in range(3)))
                 for v in (s.FirstVParameter(), s.LastVParameter())]
            lines.append((2, f"cone, {'inner' if _concave(f, s, k.Axis()) else 'outer'}, radius {_r(e[0][0])} at "
                             f"{_v(e[0][1])} to radius {_r(e[1][0])} at {_v(e[1][1])}"))
        elif t == GeomAbs_Torus:
            k = s.Torus()
            lines.append((3, f"torus, major radius {_r(k.MajorRadius())}, minor radius {_r(k.MinorRadius())}, "
                             f"centre {_v(_xyz(k.Axis().Location()))}, axis {_dir(_xyz(k.Axis().Direction()))}, {_span(f)}"))
        elif t == GeomAbs_Sphere:
            k = s.Sphere()
            lines.append((4, f"sphere, radius {_r(k.Radius())}, centre {_v(_xyz(k.Location()))}, {_span(f)}"))
        elif t != GeomAbs_Cylinder:
            lines.append((5, f"{t.name.removeprefix('GeomAbs_').lower()}, {_span(f)}"))
    head = f"bounding box {_v((b.min.X, b.min.Y, b.min.Z))} to {_v((b.max.X, b.max.Y, b.max.Z))}"
    return "\n".join([head, *(f"F{i}: {t}" for i, (_, t) in enumerate(sorted(lines), 1))])


# -- kernel operations -------------------------------------------------------


def _rod(c: Cyl, radius: float, low=None, high=None, before: float = 0.0, after: float = 0.0):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    low, high = low or c.low, high or c.high
    start = tuple(low[i] - before * c.axis[i] for i in range(3))
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*start), gp_Dir(*c.axis)), radius,
                                    math.dist(low, high) + before + after).Shape()


def _bool(a, b, cut: bool):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    op = (BRepAlgoAPI_Cut if cut else BRepAlgoAPI_Fuse)(a, b)
    if not op.IsDone():
        raise ValueError("boolean failed")
    return unify(op.Shape())


def _defeature(shape, faces):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    op = BRepAlgoAPI_Defeaturing()
    op.SetShape(shape)
    for f in faces:
        op.AddFaceToRemove(f)
    op.SetRunParallel(False)
    op.Build()
    if not op.IsDone():
        raise ValueError("defeaturing failed")
    return unify(op.Shape())


def _redrill(shape, c: Cyl, radius: float):
    """A little past the open ends, never past a floor."""
    if radius < c.radius:
        shape = _bool(shape, _rod(c, c.radius), cut=False)
    return _bool(shape, _rod(c, radius), cut=True)


# -- edits: each returns (instruction, new shape, expected change in face count or None) -----------


def _named(c: Cyl, group: list[Cyl]) -> str:
    if len(group) == 1:
        return f"the hole of diameter {_r(2 * c.radius)} mm"
    mid = tuple((a + b) / 2 for a, b in zip(c.low, c.high))
    return f"the hole of diameter {_r(2 * c.radius)} mm whose wall is centred at {_v(mid)}"


def _holes(shape):
    every = [c for c in cylinders(shape) if c.concave and c.sweep > 2 * math.pi - 1e-6]
    groups = defaultdict(list)
    for c in every:
        groups[round(2 * c.radius, 3)].append(c)
    return every, groups


def _nice(rng, d: float, low: float, high: float) -> float:
    """A new size with few decimals, clearly different from *d*."""
    step = 0.5 if d >= 5 else 0.1 if d >= 1 else 0.01
    for _ in range(50):
        new = round(round(d * rng.uniform(low, high) / step) * step, 3)
        if new > 0 and abs(new - d) > 0.08 * d:
            return new
    raise IndexError


def resize_holes(rng, shape):
    _, groups = _holes(shape)
    good = [g for g in groups.values() if all(c.clean for c in g)]
    many = [g for g in good if len(g) > 1]
    g = rng.choice(many or good)
    d = 2 * g[0].radius
    new = _nice(rng, d, 0.6, 1.4)
    text = (f"Change all {len(g)} holes of diameter {_r(d)} mm to diameter {_r(new)} mm, keeping their depth."
            if len(g) > 1 else f"Change {_named(g[0], g)} to diameter {_r(new)} mm, keeping its depth.")
    for c in g:
        shape = _redrill(shape, c, new / 2)
    return text, shape, 0


def delete_hole(rng, shape):
    every, groups = _holes(shape)
    c = rng.choice([c for c in every if c.clean])
    g = groups[round(2 * c.radius, 3)]
    gone = 1 + ("floor" in c.ends)
    return (f"Remove {_named(c, g)} and leave the faces around it flat.",
            _bool(shape, _rod(c, c.radius), cut=False), -gone)


def move_hole(rng, shape):
    every, groups = _holes(shape)
    c = rng.choice([c for c in every if c.clean and max(abs(a) for a in c.axis) > 1 - 1e-9])
    along = next(i for i in range(3) if abs(c.axis[i]) > .5)
    i = rng.choice([k for k in range(3) if k != along])
    step = _nice(rng, 2 * c.radius, 0.3, 2.0) * rng.choice((-1, 1))
    shift = lambda p: tuple(v + step * (k == i) for k, v in enumerate(p))  # noqa: E731
    out = _bool(_bool(shape, _rod(c, c.radius), cut=False), _rod(c, c.radius, shift(c.low), shift(c.high)), cut=True)
    return (f"Move {_named(c, groups[round(2 * c.radius, 3)])} by {_r(abs(step))} mm in the "
            f"{'+' if step > 0 else '-'}{'XYZ'[i]} direction, keeping its diameter and depth."), out, 0


def extend_face(rng, shape):
    from build123d import Face
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.gp import gp_Vec
    diag = wrap(shape).bounding_box().diagonal
    flat = [f for f in _faces(shape) if _surface(f).GetType() == GeomAbs_Plane]
    total = sum(Face(f).area for f in _faces(shape))
    f = rng.choice([f for f in flat if Face(f).area > 0.03 * total and len(_edges(f)) > 4])
    n = Face(f).normal_at()
    step = _nice(rng, 0.08 * diag, 0.5, 1.5)
    out = _bool(shape, BRepPrimAPI_MakePrism(f, gp_Vec(n.X * step, n.Y * step, n.Z * step)).Shape(), cut=False)
    return (f"Extrude the flat face with outward normal {_dir((n.X, n.Y, n.Z))} that {_span(f)} outward by {_r(step)} mm. "
            "Keep its exact outline, with any holes in it."), out, None


def _rounds(shape) -> dict[float, list]:
    """Blend faces by radius: partial cylinders and tori that meet a neighbour smoothly on every long side."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAbs import GeomAbs_C0, GeomAbs_Cylinder, GeomAbs_Torus
    from OCP.ShapeAnalysis import ShapeAnalysis_Edge  # noqa: F401
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.BRepLib import BRepLib
    BRepLib.EncodeRegularity_s(shape, 1e-3)
    owners = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)
    out = defaultdict(list)
    for f in _faces(shape):
        s = _surface(f)
        if s.GetType() == GeomAbs_Cylinder and s.LastUParameter() - s.FirstUParameter() < math.pi * 0.98:
            r = s.Cylinder().Radius()
        elif s.GetType() == GeomAbs_Torus:
            r = s.Torus().MinorRadius()
        else:
            continue
        smooth = 0
        for e in _edges(f):
            if _seam(e, f):
                continue
            pair = [TopoDS.Face_s(g) for g in owners.FindFromKey(e)]
            smooth += len(pair) == 2 and BRep_Tool.Continuity_s(e, *pair) != GeomAbs_C0
        if smooth >= 2:
            out[round(r, 3)].append(f)
    return out


def _round_text(r: float, faces: list) -> str:
    n = len(faces)
    where = f" ({n} faces)" if n > 1 else f" (the face that {_span(faces[0])})"
    return f"radius {_r(r)} mm{where}"


def _pick_round(rng, shape):
    groups = {r: g for r, g in _rounds(shape).items() if len(g) <= 12}
    # The whole radius must be blends, so that "every fillet of radius r" is clear.
    same = Counter()
    for f in _faces(shape):
        s = _surface(f)
        name = s.GetType().name
        if name.endswith("Cylinder"):
            same[round(s.Cylinder().Radius(), 3)] += 1
        elif name.endswith("Torus"):
            same[round(s.Torus().MinorRadius(), 3)] += 1
    groups = {r: g for r, g in groups.items() if same[r] == len(g)}
    r = rng.choice(sorted(groups))
    return r, groups[r], _defeature(shape, groups[r])


def remove_fillets(rng, shape):
    r, faces, sharp = _pick_round(rng, shape)
    return (f"Remove the rounding of {_round_text(r, faces)}, so that the faces it blends meet at a sharp edge again.",
            sharp, -len(faces))


def change_fillets(rng, shape):
    from build123d import Edge, Vertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    r, faces, sharp = _pick_round(rng, shape)
    new = _nice(rng, r, 0.5, 1.6)
    shell = wrap(shape).shells()[0].wrapped
    fresh = []
    for e in _edges(sharp):
        mid = Edge(e).position_at(0.5)
        if BRepExtrema_DistShapeShape(Vertex(mid.X, mid.Y, mid.Z).wrapped, shell).Value() > 0.05 * r:
            fresh.append(e)
    if not fresh:
        raise ValueError("no edge to round")
    op = BRepFilletAPI_MakeFillet(sharp)
    for e in fresh:
        op.Add(new, e)
    op.Build()
    if not op.IsDone():
        raise ValueError("fillet failed")
    return f"Change the rounding of {_round_text(r, faces)} to radius {_r(new)} mm.", unify(op.Shape()), 0


def chamfer_hole(rng, shape):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    every, groups = _holes(shape)
    good = [g for g in groups.values() if all(c.clean for c in g)]
    g = rng.choice([g for g in good if len(g) > 1] or good)
    size = _nice(rng, g[0].radius, 0.15, 0.4)
    op, n = BRepFilletAPI_MakeChamfer(shape), 0
    for c in g:
        rims = [e for e in _edges(c.face) if not _seam(e, c.face)]
        along = lambda e: sum(a * b for a, b in zip(_xyz(BRepAdaptor_Curve(e).Circle().Location()), c.axis))  # noqa: E731, B023
        for e, end in zip(sorted(rims, key=along), c.ends):
            if end == "open":
                op.Add(size, e)
                n += 1
    op.Build()
    if not op.IsDone():
        raise ValueError("chamfer failed")
    what = f"all {len(g)} holes of diameter {_r(2 * g[0].radius)} mm" if len(g) > 1 else _named(g[0], g)
    return (f"Add a {_r(size)} mm x 45 degree chamfer to every open rim of {what} ({n} rim{'s' * (n > 1)}).",
            unify(op.Shape()), n)


EDITS = {f.__name__: f for f in (resize_holes, delete_hole, move_hole, extend_face, remove_fillets,
                                 change_fillets, chamfer_hole)}


def sound(shape) -> bool:
    solids = wrap(shape).solids()
    return len(solids) == 1 and solids[0].is_valid and solids[0].volume > 0


def apply(kind: str, rng: random.Random, shape):
    """(instruction, shape) or an exception when the part does not allow a clear edit of this kind."""
    n = len(_faces(shape))
    text, after, delta = EDITS[kind](rng, shape)
    if not sound(after):
        raise ValueError("unsound target")
    if delta is not None and len(_faces(after)) != n + delta:
        raise ValueError("the edit touches other features")
    return text, after


# -- scoring -----------------------------------------------------------------


def _width(triangles) -> float:
    """Mean width of a face: twice its area over the length of its outline."""
    import numpy as np
    sides, key = {}, np.round(triangles, 6)
    for t in key:
        for i in range(3):
            a, b = tuple(t[i]), tuple(t[(i + 1) % 3])
            k = (min(a, b), max(a, b))
            sides[k] = sides.get(k, 0) + 1
    outline = sum(math.dist(*k) for k, n in sides.items() if n == 1)
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1).sum() / 2
    return 2 * float(area) / outline if outline else math.inf


def load(step):
    """A part without slivers: faces thinner than the scoring tolerance are not a visible difference."""
    from stepedit.faces import FacedPart
    from stepedit.reward import TOLERANCE_FRACTION
    part = FacedPart(step)
    part.faces = [f for f in part.faces if _width(f.triangles) > TOLERANCE_FRACTION * part.diagonal]
    return part


def score(folder: str, reply: str) -> dict:
    """Like ``env.score_reply``, with slivers ignored."""
    import tempfile
    from pathlib import Path

    from stepedit.env import extract_code
    from stepedit.reward import EditScorer
    from stepedit.sandbox import run_edit
    zero = {"total": 0.0, "strict": 0.0, "soft": 0.0, "achieved": 0.0, "preserved": 0.0, "success": False}
    code = extract_code(reply)
    if code is None:
        return {**zero, "error": "no code block"}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "candidate.step"
        error = run_edit(code, Path(folder) / "input.step", out)
        if error:
            return {**zero, "error": error}
        scorer = EditScorer(load(Path(folder) / "input.step"), load(Path(folder) / "target.step"))
        try:
            candidate = load(out)
        except RuntimeError as exc:  # exported, but cannot be meshed
            return {**zero, "error": f"unusable result: {exc}"}
        return {**scorer.score(candidate).to_dict(), "error": None}
