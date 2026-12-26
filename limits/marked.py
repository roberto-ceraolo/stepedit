"""Family E: the features to change are named only by a red mark on a picture taken from an odd angle."""
from __future__ import annotations

import math
import random


def pick(shape, seed, marks=3, least=10):
    """(holes to mark, camera direction) on a part with many similar holes, or an exception."""
    from build123d import Edge
    from stepedit import real
    rng = random.Random(seed)
    holes = [c for c in real.cylinders(shape) if c.concave and c.sweep > 6.28 and c.clean and "open" in c.ends]
    # a counterbored hole is several cylinders on one axis, and "fill the hole" would not say how many of them
    plain = [c for c in holes if c.ends == ["open", "open"] and not any(o is not c and coaxial(c, o) for o in real.cylinders(shape))]
    if len(holes) < least:
        raise ValueError("too few holes")
    diag = real.wrap(shape).bounding_box().diagonal
    del Edge
    for _ in range(60):
        way = [rng.gauss(0, 1) for _ in range(3)]
        n = math.hypot(*way)
        way = tuple(v / n for v in way)
        if max(map(abs, way)) > .9 or abs(way[2]) > .85:
            continue
        seen = [(c, r) for c in holes for r in [any(c is p for p in plain) and rim(shape, c, way, diag)] if r]
        if len(seen) >= max(least * .6, marks + 3):
            chosen = rng.sample(seen, marks)
            if all(math.dist(a[1], b[1]) > .05 * diag for i, a in enumerate(chosen) for b in chosen[:i]):
                return chosen, way
    raise ValueError("no good view")


def coaxial(a, b):
    """Same axis, and touching end to end."""
    n = math.hypot(*a.axis)
    u = [v / n for v in a.axis]
    w = [q - p for p, q in zip(a.low, b.low)]
    t = sum(i * j for i, j in zip(w, u))
    off = math.hypot(*(i - t * j for i, j in zip(w, u)))
    ends = min(math.dist(p, q) for p in (a.low, a.high) for q in (b.low, b.high))
    return off < 1e-3 and ends < 1e-3


def rim(shape, c, way, diag):
    """Centre of the open end that faces the camera, when its whole rim can be seen."""
    from build123d import Vector
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    hit = IntCurvesFace_ShapeIntersector()
    hit.Load(shape, 1e-6)
    a = Vector(*c.axis).normalized()
    for end, kind in zip((c.low, c.high), c.ends):
        out = Vector(*end) - Vector(*(c.high if end == c.low else c.low))
        if kind != "open" or out.normalized().dot(Vector(*way)) < .35:
            continue
        u = a.cross(Vector(*way)).normalized()
        v = a.cross(u)
        clear = True
        for k in range(8):
            q = math.radians(45 * k)
            p = Vector(*end) + (u * math.cos(q) + v * math.sin(q)) * (c.radius * 1.03) + Vector(*way) * (1e-3 * diag)
            hit.Perform(gp_Lin(gp_Pnt(p.X, p.Y, p.Z), gp_Dir(*way)), 0, 10 * diag)
            clear = clear and hit.NbPnt() == 0
        if clear:
            return tuple(end)
    return None


def mark(png, pixels, radius_px, seed):
    """Loose hand-drawn rings around the pixels."""
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    im = Image.open(png).convert("RGB")
    d = ImageDraw.Draw(im)
    for (x, y), r in zip(pixels, radius_px):
        r = max(14, 1.45 * r) * rng.uniform(1, 1.1)
        f, g = rng.uniform(0, 6), rng.uniform(0, 6)
        line = [(x + r * (1 + .06 * math.sin(2 * t + f)) * math.cos(t), y + r * (1 + .06 * math.cos(3 * t + g)) * math.sin(t))
                for t in [2 * math.pi * k / 60 for k in range(63)]]
        d.line(line, fill=(225, 0, 0), width=4, joint="curve")
    im.save(png)


TEXT = "The picture is a screenshot of the part, with X, Y and Z shown in the corner. Fill the {n} holes ringed in red, flush with the faces around them. All other holes stay.\n\nFaces of the part:\n{faces}"
