"""Family G, "DFM repair": a milled block breaks some shop rules; fix it and leave the rest alone.

There is no single right answer, so nothing is compared with a target. The checker cuts the result at every
level and tests the rules, the function (inserts still fit, holes still deep enough) and what had to stay.
A rule-of-thumb sheet for 3-axis milling, not a standard: the thresholds are in the prompt.
"""
from __future__ import annotations

import itertools
import math
import random

SIZES = (3, 4, 5, 6, 7, 8, 9, 10, 12)
WALL, REACH, DEEP, NEAR, SLACK = 2.0, 8.0, 5.0, 0.7, 10.0   # wall; depth / corner radius; depth / diameter; size change; zone

RULES = f"""Shop rules (3-axis milling, tools come from +Z):
1. Inside vertical corners of a pocket: radius at least 1/{REACH:.0f} of the pocket depth. The same cutter must reach all of the pocket.
2. Holes: diameter exactly one of {', '.join(map(str, SIZES))} mm. A wrong hole may change by at most {NEAR} mm in diameter, on the same axis.
3. Blind holes: depth at most {DEEP:.0f} times the diameter.
4. At least {WALL:.0f} mm of material between any two pockets or holes, and between them and the outside of the block.
5. Only vertical walls and flat horizontal floors. Nothing may be undercut."""


# ---------- parts: {"block": (w, l, h), "pockets": [{x, y, w, l, depth, r, insert}], "holes": [{x, y, d, depth, need}]}

def _corners(p):
    return [(p["x"] + i * p["w"] / 2, p["y"] + j * p["l"] / 2, i, j) for i in (-1, 1) for j in (-1, 1)]


def need(p):
    return p["depth"] / REACH


def pocket_shape(p, r, relief=None):
    """2D outline; relief is one of d, x, y per corner: a round cut that passes through the sharp corner."""
    from shapely.geometry import Point, box
    a = box(p["x"] - p["w"] / 2, p["y"] - p["l"] / 2, p["x"] + p["w"] / 2, p["y"] + p["l"] / 2)
    if relief is None:
        return a.buffer(-r).buffer(r, quad_segs=64)
    for (cx, cy, i, j), way in zip(_corners(p), relief):
        dx, dy = {"d": (r / 2 ** .5, r / 2 ** .5), "x": (0, r), "y": (r, 0)}[way]
        a = a.union(Point(cx - i * dx, cy - j * dy).buffer(r, quad_segs=64))
    return a


def build(spec, fixed=None):
    """The part, or with ``fixed`` (from ``solve``) the repaired part."""
    from build123d import Align, Axis, Box, Cylinder, Pos, fillet
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    w, l, h = spec["block"]
    s = Pos(w / 2, l / 2, 0) * Box(w, l, h, align=low)
    for n, p in enumerate(spec["pockets"]):
        z = h - p["depth"]
        r, relief = fixed["pockets"][n] if fixed else (p["r"], None)
        a = Pos(p["x"], p["y"], z) * Box(p["w"], p["l"], p["depth"] + 1, align=low)
        if relief is None:
            a = fillet(a.edges().filter_by(Axis.Z), r)
        else:
            for (cx, cy, i, j), way in zip(_corners(p), relief):
                dx, dy = {"d": (r / 2 ** .5, r / 2 ** .5), "x": (0, r), "y": (r, 0)}[way]
                a += Pos(cx - i * dx, cy - j * dy, z) * Cylinder(r, p["depth"] + 1, align=low)
        s -= a
    for n, c in enumerate(spec["holes"]):
        d, depth = fixed["holes"][n] if fixed else (c["d"], c["depth"])
        s -= Pos(c["x"], c["y"], h - depth) * Cylinder(d / 2, depth + 1, align=low)
    return s


def _voids(spec, fixed=None):
    from shapely.geometry import Point
    out = []
    for n, p in enumerate(spec["pockets"]):
        out.append(pocket_shape(p, *(fixed["pockets"][n] if fixed else (p["r"], None))))
    for n, c in enumerate(spec["holes"]):
        out.append(Point(c["x"], c["y"]).buffer((fixed["holes"][n][0] if fixed else c["d"]) / 2, quad_segs=64))
    return out


def walls_ok(spec, voids, wall=WALL):
    from shapely.geometry import box
    edge = box(0, 0, *spec["block"][:2]).exterior
    return all(v.distance(edge) >= wall - 1e-3 for v in voids) and all(a.distance(b) >= wall - 1e-3 for a, b in itertools.combinations(voids, 2))


def solve(spec):
    """A repair that keeps every rule, or None. Walls are judged from above, as if all depths overlapped."""
    pockets = []
    for p in spec["pockets"]:
        if p["r"] >= need(p) - 1e-9 and not p["insert"]:
            pockets.append([(p["r"], None)])
        elif p["insert"]:
            pockets.append([(need(p), "".join(c)) for c in itertools.product("dxy", repeat=4)])
        else:
            pockets.append([(need(p), None)])
    holes = []
    for c in spec["holes"]:
        ds = [c["d"]] if c["d"] in SIZES else [d for d in SIZES if abs(d - c["d"]) <= NEAR + 1e-9]
        holes.append([(d, t) for d in ds for t in (c["depth"], min(c["depth"], DEEP * d)) if c["need"] <= t <= DEEP * d + 1e-9][:2])
    # prune each pocket alone, then search together
    from shapely.geometry import box
    edge = box(0, 0, *spec["block"][:2]).exterior
    pockets = [[o for o in opts if pocket_shape(p, *o).distance(edge) >= WALL - 1e-3] for p, opts in zip(spec["pockets"], pockets)]
    for n, combo in enumerate(itertools.product(*pockets, *holes)):
        if n > 4000:
            return None
        k = len(pockets)
        fixed = {"pockets": combo[:k], "holes": combo[k:]}
        if walls_ok(spec, _voids(spec, fixed)):
            return fixed
    return None


# ---------- tasks

def task(level, seed):
    """Level 1: one broken rule. Level 2: three, one pocket holds a square insert. Level 3: the same with walls so thin
    that the obvious repair of a corner or a hole breaks rule 4."""
    rng = random.Random(f"dfm-{level}-{seed}")
    f = lambda a, b: round(rng.uniform(a, b), 1)  # noqa: E731
    while True:
        w, l, h = rng.randrange(110, 145, 5), rng.randrange(75, 100, 5), rng.randrange(30, 40, 2)
        depth = [rng.randrange(18, h - 5, 2) for _ in range(2)]
        tight = level == 3
        a = dict(w=f(30, 42), l=f(26, 38), depth=depth[0])
        b = dict(w=f(26, 38), l=f(26, 36), depth=depth[1])
        edge = f(2.2, 2.6) if tight else f(12, 16)
        rib = round(max(need(a), need(b)) + f(2.1, 2.6), 1) if tight else f(14, 20)
        a.update(x=round(f(9, 14) + a["w"] / 2, 2), y=round(edge + a["l"] / 2, 2))
        b.update(x=round(a["x"] + a["w"] / 2 + rib + b["w"] / 2, 2), y=round(f(12, 18) + b["l"] / 2, 2))
        bad = {"corner", "size", "deep"} if level > 1 else {("corner", "size", "deep")[seed % 3]}
        a.update(insert=level > 1, r=f(1, need(a) - .7) if "corner" in bad else math.ceil(need(a)) + .5)
        b.update(insert=tight, r=f(1, need(b) - .7) if level > 1 else math.ceil(need(b)) + .5)
        holes = []
        k, up = rng.choice((5, 6, 7, 8)), rng.choice((.4, .6))
        d = round(k + up, 1) if "size" in bad else k
        # next to pocket b; tight: the larger size would leave less than the wall
        gap = round(WALL + (k + 1 - d) / 2 - .1, 2) if tight else f(6, 9)
        holes.append(dict(x=round(b["x"] + b["w"] / 2 + gap + d / 2, 2), y=b["y"], d=d, depth=rng.randrange(12, 20)))
        d2 = rng.choice((3, 4))
        holes.append(dict(x=f(12, 30), y=round(l - f(9, 12), 1), d=d2, depth=round(DEEP * d2 + (f(4, 7) if "deep" in bad else -3), 1)))
        holes.append(dict(x=f(45, 70), y=round(l - f(9, 12), 1), d=rng.choice((8, 10)), depth=h))
        for c in holes:
            c["need"] = c["depth"] if c["depth"] <= DEEP * math.floor(c["d"]) else round(DEEP * math.floor(c["d"]) - 2, 1)
        spec = {"kind": "dfm", "level": level, "block": (w, l, h), "pockets": [a, b], "holes": holes}
        if not walls_ok(spec, _voids(spec)) or max(c["x"] + c["d"] for c in holes) > w - 4 or b["y"] + b["l"] / 2 > l - 18 or a["y"] + a["l"] / 2 > l - 18:
            continue
        if any(c["depth"] > DEEP * c["d"] and c["depth"] < h and c is not holes[1] for c in holes):
            continue
        fixed = solve_through(spec)
        if fixed and (not tight or not lazy(spec)):
            return spec, fixed


def solve_through(spec):
    """Through holes are exempt from rule 3, which speaks of blind holes."""
    h = spec["block"][2]
    s = {**spec, "holes": [c for c in spec["holes"] if c["depth"] < h]}
    fixed = solve(s)
    if fixed is None:
        return None
    it = iter(fixed["holes"])
    fixed = {"pockets": fixed["pockets"], "holes": [next(it) if c["depth"] < h else (c["d"], c["depth"]) for c in spec["holes"]]}
    return fixed if walls_ok(spec, _voids(spec, fixed)) else None


def naive(spec, relief="dddd"):
    """The obvious repair: a diagonal relief in every corner, each hole to the next size up."""
    h = spec["block"][2]
    pockets = [(need(p), relief) if p["insert"] else (max(p["r"], need(p)), None) for p in spec["pockets"]]
    holes = [(c["d"] if c["d"] in SIZES else math.ceil(c["d"]), c["depth"]) for c in spec["holes"]]
    return {"pockets": pockets, "holes": [(d, t if t == h else min(t, DEEP * d)) for d, t in holes]}


def lazy(spec):
    return walls_ok(spec, _voids(spec, naive(spec)))


def text(spec):
    fmt = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")  # noqa: E731
    w, l, h = spec["block"]
    out = [f"The part is an aluminium block, {w} x {l} x {h} mm, corner at the origin, top at Z={h}. It breaks some of the shop rules below. "
           "Repair every violation and change nothing else.", "", RULES, "", "What the part must still do:"]
    for p in spec["pockets"]:
        at = f"the pocket centred at X={fmt(p['x'])} Y={fmt(p['y'])}"
        if p["insert"]:
            out.append(f"- A steel insert with sharp vertical edges, {fmt(p['w'])} x {fmt(p['l'])} mm (X, Y), must still drop into {at} and sit flat on its floor.")
        else:
            out.append(f"- {at[0].upper() + at[1:]} holds no insert; its corner radii may change.")
    for c in spec["holes"]:
        if c["depth"] < h:
            out.append(f"- The hole at X={fmt(c['x'])} Y={fmt(c['y'])} must stay at least {fmt(c['need'])} mm deep, and no deeper than now.")
    return "\n".join(out + ["", f"A change to a pocket must stay within {SLACK:.0f} mm of the corner it repairs. Pocket floors, straight walls, "
                            "hole axes and everything that breaks no rule stay exactly as they are."])


# ---------- checker

def _section(part, z):
    from build123d import Plane, section
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polys = []
    for f in section(part, Plane.XY.offset(z)).faces():
        def ring(wire):
            pts = []
            for e in wire.order_edges():
                n = 1 if e.geom_type.name == "LINE" else 96
                pts += [e @ (i / n) for i in range(n)]
            return [(p.X, p.Y) for p in pts]
        polys.append(Polygon(ring(f.outer_wire()), [ring(i) for i in f.inner_wires()]).buffer(0))
    return unary_union(polys)


def check(spec, part):
    """None if the repair is right, else the first thing wrong."""
    from build123d import GeomType
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from shapely.geometry import Point, box
    w, l, h = spec["block"]
    if len(part.solids()) != 1 or not part.is_valid:
        return "not one valid solid"
    b = part.bounding_box()
    if max(abs(p - q) for p, q in zip((*b.min, *b.max), (0, 0, 0, w, l, h))) > 1e-3:
        return "the block changed size"
    levels = {0.0, float(h)}
    for f in part.faces():
        if f.geom_type == GeomType.PLANE:
            n = abs(f.normal_at().Z)
            if n > 1 - 1e-6:
                levels.add(round(f.center().Z, 3))
            elif n > 1e-6:
                return "rule 5: a sloped face"
        elif f.geom_type != GeomType.CYLINDER or abs(BRepAdaptor_Surface(f.wrapped).Cylinder().Axis().Direction().Z()) < 1 - 1e-6:
            return "rule 5: a face that is not a vertical wall or a flat floor"
    for p in spec["pockets"]:
        levels.add(h - p["depth"])
    levels |= {h - c["depth"] for c in spec["holes"]}
    levels = sorted(levels)
    slabs = [(p, q) for p, q in zip(levels, levels[1:]) if q - p > .01]
    cuts = [(p + q) / 2 for p, q in slabs]
    block = box(0, 0, w, l)
    voids = [block.difference(_section(part, z)) for z in cuts]
    for under, over in zip(voids, voids[1:]):
        if under.difference(over).area > .05:
            return "rule 5: an undercut"
    for (low, _), z, q in zip(slabs, cuts, voids):
        split = [g for g in getattr(q, "geoms", [q]) if g.area > .01]
        want = [(p, "pocket") for p in spec["pockets"] if z > h - p["depth"]] + [(c, "hole") for c in spec["holes"] if z > h - c["depth"]]
        for g in split:
            mine = [(p, k) for p, k in want if g.contains(Point(p["x"], p["y"]))]
            if len(mine) != 1:
                return f"at Z={z:.1f}: a cut that belongs to no single pocket or hole"
            p, kind = mine[0]
            if kind == "hole":
                d = 2 * math.sqrt(g.area / math.pi)
                size = min(SIZES, key=lambda s: abs(s - d))
                if g.symmetric_difference(Point(p["x"], p["y"]).buffer(size / 2, quad_segs=64)).area > .02 * size:
                    return f"rule 2: hole at X={p['x']} is not a standard size on its axis ({d:.2f})"
                if (p["d"] in SIZES and size != p["d"]) or abs(size - p["d"]) > NEAR + 1e-6:
                    return f"hole at X={p['x']}: size changed from {p['d']} to {size}"
                if p["depth"] < h and h - low > DEEP * size + .01:
                    return f"rule 3: hole at X={p['x']} is too deep"
                continue
            r = need(p) * .985
            if g.area - g.buffer(-r, quad_segs=64).buffer(r, quad_segs=64).intersection(g).area > .06:
                return f"rule 1: pocket at X={p['x']} has a corner the cutter cannot reach"
            full = box(p["x"] - p["w"] / 2, p["y"] - p["l"] / 2, p["x"] + p["w"] / 2, p["y"] + p["l"] / 2)
            if p["insert"] and full.difference(g).area > .02:
                return f"function: the insert no longer fits the pocket at X={p['x']}"
            change = g.symmetric_difference(pocket_shape(p, p["r"]))
            if p["r"] >= need(p) and change.area > .05:
                return f"pocket at X={p['x']} broke no rule and was changed"
            for cx, cy, *_ in _corners(p):
                change = change.difference(Point(cx, cy).buffer(SLACK))
            if change.area > .05:
                return f"pocket at X={p['x']}: changed away from its corners"
        deep_enough = [p for p, k in want if k == "pocket" or z > h - p["need"]]
        if any(not any(g.contains(Point(p["x"], p["y"])) for g in split) for p in deep_enough):
            return f"at Z={z:.1f}: a pocket or hole is missing or not deep enough"
        if not walls_ok(spec, split):
            return f"rule 4: a wall thinner than {WALL:.0f} mm at Z={z:.1f}"
    return None
