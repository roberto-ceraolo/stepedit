"""Family F: slanted prisms on a plate that overlap in the front view, each ending at its own depth.

The front view gives the outlines; which outline ends where is only in the top and right views. A part is kept
only if every prism has two corners whose depth line stands clear of all other lines in one of those views.
"""
from __future__ import annotations

import math
import random

LEVELS = {2: 3, 4: 5, 8: 8}   # overlapping pairs -> prisms
WIDE, HIGH, BACK, PLATE = 400, 300, 200, 20
CLEAR = 3.0                   # mm between lines, 12 pixels on the sheet
STEP = 8                      # mm between two depths, 33 pixels


def _cross(a, b, c, d):
    """Where segments ab and cd cross, or None."""
    r, s = (b[0] - a[0], b[1] - a[1]), (d[0] - c[0], d[1] - c[1])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den
    u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den
    return (a[0] + t * r[0], a[1] + t * r[1]) if 0 <= t <= 1 and 0 <= u <= 1 else None


def inside(p, poly):
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def crossings(p, q):
    return [c for a, b in zip(p, p[1:] + p[:1]) for u, v in zip(q, q[1:] + q[:1]) if (c := _cross(a, b, u, v))]


def _outline(rng, scale):
    """A slanted, uneven polygon of 4 or 5 corners around a random centre."""
    n, turn, tilt = rng.choice((4, 4, 5)), rng.uniform(0, 6.28), rng.uniform(0, 3.14)
    cx, cz, long, thin = rng.uniform(40, WIDE - 40), rng.uniform(40, HIGH - 40), rng.uniform(45, 85) * scale, rng.uniform(18, 32) * scale
    out = []
    for i in range(n):
        q = turn + (i + rng.uniform(-.25, .25)) * 6.2832 / n
        a, b = long * math.cos(q), thin * math.sin(q)
        out.append((round(cx + a * math.cos(tilt) - b * math.sin(tilt)), round(cz + a * math.sin(tilt) + b * math.cos(tilt))))
    return out


def _apart(values, gap):
    v = sorted(values)
    return all(b - a >= gap for a, b in zip(v, v[1:]))


def layout(pairs, seed):
    """Prisms as {"outline": [(x, z)], "y": front depth}, with exactly this many overlapping pairs."""
    rng, n = random.Random(f"depth-{pairs}-{seed}"), LEVELS[pairs]
    while True:
        shapes, met = [], 0
        for _ in range(3000):
            if len(shapes) == n:
                break
            p = _outline(rng, {3: 1.0, 5: .95, 8: .85}[n])
            if not all(10 <= x <= WIDE - 10 and 10 <= z <= HIGH - 10 for x, z in p):
                continue
            old = [c for s in shapes for c in s]
            if not all(_apart([c[i] for c in p + old] + [0, (WIDE, HIGH)[i]], 2) for i in (0, 1)):
                continue
            cuts = [crossings(p, s) for s in shapes]
            if any(not c and (inside(p[0], s) or inside(s[0], p)) for c, s in zip(cuts, shapes)):
                continue
            new = sum(map(bool, cuts))
            if met + new > pairs or (shapes and not new):
                continue
            pts = [c for cs in cuts for c in cs] + p + old
            if any(math.dist(a, b) < CLEAR for i, a in enumerate(pts) for b in pts[:i]):
                continue
            shapes.append(p)
            met += new
        if len(shapes) < n or met != pairs:
            continue
        levels = sorted(rng.sample(range(STEP, BACK - 20, STEP), n - 1))
        ys = [0] + [v + rng.randrange(0, 3) for v in levels]   # gaps of 6 mm or more
        rng.shuffle(ys)
        lines = [[c[i] for s in shapes for c in s] + [c[i] for k, a in enumerate(shapes) for b in shapes[:k] for c in crossings(a, b)]
                 + [0, (WIDE, HIGH)[i]] for i in (0, 1)]
        ok = True
        for k, s in enumerate(shapes):
            free = [c for c in s if not any(inside(c, o) for j, o in enumerate(shapes) if j != k)]
            clear = [c for c in free if any(sum(abs(c[i] - v) < CLEAR for v in lines[i]) == 1 for i in (0, 1))]
            ok &= len(clear) >= 2
        if ok:
            return [{"outline": s, "y": y} for s, y in zip(shapes, ys)]


def build(prisms, swap=None):
    from build123d import Align, Box, Plane, Polygon, Pos, extrude
    ys = [p["y"] for p in prisms]
    if swap:
        i, j = swap
        ys[i], ys[j] = ys[j], ys[i]
    part = Pos(0, BACK, 0) * Box(WIDE, PLATE, HIGH, align=(Align.MIN,) * 3)
    for p, y in zip(prisms, ys):
        # start inside the plate, no shared faces to fuse; XZ looks along -Y, so a positive amount comes towards the viewer
        face = Pos(0, BACK + PLATE / 2, 0) * (Plane.XZ * Polygon(*map(tuple, p["outline"]), align=None))
        part += extrude(face, amount=BACK + PLATE / 2 - y)
    return part


TEXT = """Rebuild this part exactly from its drawing. Each picture is one orthographic view (visible edges solid, hidden edges dashed).
Blue numbers are ordinate dimensions in mm: the coordinate of every edge end along that border, measured from the corner of the part's bounding box, which is at the origin.
All faces are planes. Every slanted face runs along Y.
Overall size: {size}"""


def told(prisms):
    """The control: the same drawing with the depths written out."""
    rows = "\n".join(f"- the prism with a corner at X={p['outline'][0][0]} Z={p['outline'][0][1]} and one at X={p['outline'][2][0]} "
                     f"Z={p['outline'][2][1]} starts at Y={p['y']}" for p in prisms)
    return (f"\n\nThe part is a plate from Y={BACK} to Y={BACK + PLATE} with {len(prisms)} prisms on its front, "
            f"each running along Y from its own depth to Y={BACK}:\n{rows}")
