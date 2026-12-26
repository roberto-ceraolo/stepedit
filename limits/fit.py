"""Family C: design something that must fit between given parts. Many answers are valid, so constraints are checked.

A router finds one legal answer for every scene first, and that answer goes through the same checker.
"""
from __future__ import annotations

import heapq
import json
import math
import random
from pathlib import Path

STEP = 10
DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def gap(p, o):
    """Distance from a point to an obstacle: an axis-aligned box or a cylinder along X, Y or Z."""
    if o["kind"] == "box":
        return math.hypot(*(max(l - c, 0, c - h) for c, l, h in zip(p, o["low"], o["high"])))
    k = "XYZ".index(o["axis"])
    i, j = [q for q in range(3) if q != k]
    r = max(0, math.hypot(p[i] - o["centre"][0], p[j] - o["centre"][1]) - o["d"] / 2)
    return math.hypot(r, max(o["span"][0] - p[k], 0, p[k] - o["span"][1]))


def obstacles(rng, size, n, lo=25, hi=75):
    out = []
    for _ in range(n):
        if rng.random() < .65:
            d = [rng.randrange(lo, hi, 5) for _ in range(3)]
            if rng.random() < .5:
                k = rng.randrange(3)
                d[k] = int(size[k] * rng.uniform(.5, .8)) // 5 * 5
                d[(k + 1) % 3] = 15
            low = [rng.randrange(0, max(5, s - q), 5) for s, q in zip(size, d)]
            out.append({"kind": "box", "low": low, "high": [a + b for a, b in zip(low, d)]})
        else:
            k = rng.randrange(3)
            c = [rng.randrange(20, size[q] - 20, 5) for q in range(3) if q != k]
            out.append({"kind": "cyl", "axis": "XYZ"[k], "centre": c, "d": rng.choice([20, 30, 40]), "span": [0, size[k]]})
    return out


def route(size, obs, a, da, b, db, clear, run=3, lead=3):
    """Shortest path on a 10 mm grid with at least *run* cells between bends. Returns its corner points."""
    free = {}
    def ok(p):
        if p not in free:
            free[p] = all(clear <= c <= s - clear for c, s in zip(p, size)) and all(gap(p, o) >= clear for o in obs)
        return free[p]
    def move(p, d, cells=1):
        q = tuple(c + STEP * cells * v for c, v in zip(p, d))
        for t in range(1, 5 * cells + 1):
            m = tuple(c + STEP * v * t / 5 for c, v in zip(p, d))
            wall = min(math.dist(m, a), math.dist(m, b)) < clear + 1
            if not wall and not ok(m) or wall and any(gap(m, o) < clear for o in obs):
                return None
        return q
    first = move(a, da, lead)
    goal_from = tuple(c + STEP * lead * v for c, v in zip(b, db))
    if not first or not move(b, db, lead):
        return None
    end = tuple(-v for v in db)
    heap, seen, back = [(0, 0, first, da, run)], {}, {(first, da, run): None}
    while heap:
        _, g, p, d, r = heapq.heappop(heap)
        key = (p, d, r)
        if key in seen:
            continue
        seen[key] = g
        if p == goal_from and (d == end or r >= run and d != db):
            pts, k = [b, p], key
            while back[k]:
                k = back[k]
                pts.append(k[0])
            pts.append(a)
            pts.reverse()
            out = [pts[0]]
            for x, y, z in zip(pts, pts[1:], pts[2:]):
                if math.hypot(*(v * w2 - w * v2 for v, w, v2, w2 in [((y[i] - x[i]), (y[j] - x[j]), (z[i] - y[i]), (z[j] - y[j])) for i, j in ((0, 1), (1, 2), (0, 2))])) > 1e-6:
                    out.append(y)
            return out + [pts[-1]]
        for e in DIRS:
            if e == tuple(-v for v in d) or e != d and r < run:
                continue
            q = move(p, e)
            if q:
                n = (q, e, min(run, r + 1) if e == d else 1)
                if n not in seen and n not in back:
                    back[n] = key
                    heapq.heappush(heap, (g + 1 + .01 * (e != d) + sum(abs(u - v) for u, v in zip(q, goal_from)) / STEP, g + 1 + .01 * (e != d), *n))
    return None


def length(points, radius):
    total = sum(math.dist(p, q) for p, q in zip(points, points[1:]))
    for x, y, z in zip(points, points[1:], points[2:]):
        t = turn(x, y, z)
        total += radius * t - 2 * radius * math.tan(t / 2)
    return total


def turn(x, y, z):
    u, v = [q - p for p, q in zip(x, y)], [q - p for p, q in zip(y, z)]
    return math.acos(max(-1, min(1, sum(i * j for i, j in zip(u, v)) / math.hypot(*u) / math.hypot(*v))))


def tube_task(seed):
    rng = random.Random(seed)
    while True:
        size = [rng.choice([200, 220, 240]), rng.choice([140, 160]), rng.choice([110, 130])]
        obs = obstacles(rng, size, 13)
        a = (0, rng.randrange(20, size[1] - 10, 10), rng.randrange(20, size[2] - 10, 10))
        if rng.random() < .5:
            b, db = (size[0], rng.randrange(20, size[1] - 10, 10), rng.randrange(20, size[2] - 10, 10)), (-1, 0, 0)
        else:
            b, db = (rng.randrange(150, size[0] - 10, 10), rng.randrange(20, size[1] - 10, 10), size[2]), (0, 0, -1)
        pts = route(size, obs, a, (1, 0, 0), b, db, 8)
        direct = sum(abs(p - q) for p, q in zip(a, b))
        if pts and len(pts) >= 7 and length(pts, 15) > 1.25 * direct:
            break
    spec = {"kind": "tube", "size": size, "obstacles": obs, "a": a, "da": (1, 0, 0), "b": b, "db": db,
            "limit": math.ceil(1.02 * length(pts, 15)), "answer": pts}
    text = f"""Route a tube inside a closed box. The inside of the box spans (0, 0, 0) to {tuple(size)}, in mm.
The tube has outer diameter 10. Its centreline starts at A = {a} on one wall, leaving along (1, 0, 0), and ends at B = {b} on another wall, arriving along {tuple(-v for v in db)}.

Fixed obstacles:
{listing(obs)}

Give the centreline as a list of corner points `points`, from A to B; every inner corner is then rounded with a bend of centreline radius 15.
- Keep at least 3 mm between the outside of the tube and every obstacle, and between the tube and the walls (so every inner corner point is at least 8 mm from all walls).
- The first and the last 15 mm of the centreline are straight, and between two bends the tube may have no straight part, but bends may not overlap.
- The rounded centreline is at most {spec['limit']} mm long. A route that meets everything exists.

Bends do not have to be at right angles. Your code only has to set `points`, a list of (x, y, z) tuples; it may search for the route."""
    return spec, text


def tubes_task(seed, count=3, n=16):
    """Several tubes in one box: each must also clear the others."""
    rng = random.Random(seed)
    size = [280, 180, 150]
    while True:
        obs, specs, taken = obstacles(rng, size, n), [], []
        for _ in range(60):
            a = (0, rng.randrange(20, size[1] - 10, 10), rng.randrange(20, size[2] - 10, 10))
            b, db = rng.choice([((size[0], rng.randrange(20, size[1] - 10, 10), rng.randrange(20, size[2] - 10, 10)), (-1, 0, 0)),
                                ((rng.randrange(180, size[0] - 10, 10), rng.randrange(20, size[1] - 10, 10), size[2]), (0, 0, -1))])
            pts = route(size, obs + taken, a, (1, 0, 0), b, db, 8)
            if not pts or len(pts) < 5:
                continue
            specs.append({"size": size, "obstacles": obs, "a": a, "da": (1, 0, 0), "b": b, "db": db,
                          "limit": math.ceil(1.05 * length(pts, 15)), "answer": pts})
            # the tube as boxes around its straight runs, so that 8 mm from them is 13 mm between centrelines
            taken += [{"kind": "box", "low": [min(u, v) - 5 for u, v in zip(p, q)], "high": [max(u, v) + 5 for u, v in zip(p, q)]}
                      for p, q in zip(pts, pts[1:])]
            if len(specs) == count:
                break
        if len(specs) == count and check_many(specs, [s["answer"] for s in specs]) is None:
            break
    lines = "\n".join(f"- tube {i}: from A = {s['a']} on one wall, leaving along (1, 0, 0), to B = {s['b']} on another wall, arriving along "
                      f"{tuple(-v for v in s['db'])}; rounded centreline at most {s['limit']} mm long" for i, s in enumerate(specs, 1))
    text = f"""Route {count} tubes inside one closed box. The inside of the box spans (0, 0, 0) to {tuple(size)}, in mm. Every tube has outer diameter 10.
{lines}

Fixed obstacles:
{listing(obs)}

Give each centreline as a list of corner points from A to B; every inner corner is then rounded with a bend of centreline radius 15.
- Keep at least 3 mm between the outside of a tube and every obstacle, every other tube, and the walls (so every inner corner point is at least 8 mm from all walls, and centrelines of different tubes are at least 13 mm apart).
- The first and the last 15 mm of each centreline are straight, and between two bends the tube may have no straight part, but bends may not overlap.
- A solution that meets everything exists.

Bends do not have to be at right angles. Your code only has to set `points`, a list with one list of (x, y, z) tuples per tube, in the order above; it may search for the routes."""
    return {"kind": "tubes", "tubes": specs}, text


def check_many(specs, routes, radius=15.0):
    import numpy as np
    if len(routes) != len(specs):
        return "wrong number of tubes"
    lines = []
    for i, (s, r) in enumerate(zip(specs, routes), 1):
        broken = check_points(s, r)
        if broken:
            return f"tube {i}: {broken}"
        pts = [tuple(map(float, p)) for p in r]
        cut = [0.0] + [radius * math.tan(turn(*pts[k - 1:k + 2]) / 2) for k in range(1, len(pts) - 1)] + [0.0]
        lines.append(np.array(list(centreline(pts, cut, radius)))[::2])
    for i, a in enumerate(lines):
        for j in range(i):
            d = min(np.linalg.norm(lines[j] - p, axis=1).min() for p in a)
            if d < 13 - .02:
                return f"tubes {j + 1} and {i + 1} are {d - 10:.2f} mm apart"
    return None


def listing(obs):
    return "\n".join(f"- box from {tuple(o['low'])} to {tuple(o['high'])}" if o["kind"] == "box" else
                     f"- cylinder of diameter {o['d']} along {o['axis']}, axis through "
                     + ", ".join(f"{n}={c}" for n, c in zip([q for q in "XYZ" if q != o["axis"]], o["centre"]))
                     + f", from {o['axis']}={o['span'][0]} to {o['span'][1]}" for o in obs)


def solid(o):
    from build123d import Box, Cylinder, Pos, Rot
    if o["kind"] == "box":
        return Pos(*((a + b) / 2 for a, b in zip(o["low"], o["high"]))) * Box(*(b - a for a, b in zip(o["low"], o["high"])))
    k = "XYZ".index(o["axis"])
    c = list(o["centre"])
    c.insert(k, sum(o["span"]) / 2)
    return Pos(*c) * [Rot(0, 90, 0), Rot(90, 0, 0), Rot(0, 0, 0)][k] * Cylinder(o["d"] / 2, o["span"][1] - o["span"][0])


def check_points(spec, points, radius=15.0):
    """None when the route is legal, else the first broken rule. Samples the rounded centreline every 0.25 mm."""
    pts = [tuple(float(c) for c in p) for p in points]
    if len(pts) < 2 or math.dist(pts[0], spec["a"]) > .01 or math.dist(pts[-1], spec["b"]) > .01:
        return "does not run from A to B"
    for p, q, d in ((pts[0], pts[1], spec["da"]), (pts[-1], pts[-2], spec["db"])):
        u = [y - x for x, y in zip(p, q)]
        if math.hypot(*(x - math.hypot(*u) * y for x, y in zip(u, d))) > .01:
            return "wrong direction at a port"
    cut = [0.0] + [radius * math.tan(turn(*pts[i - 1:i + 2]) / 2) for i in range(1, len(pts) - 1)] + [0.0]
    for i, (p, q) in enumerate(zip(pts, pts[1:])):
        need = cut[i] + cut[i + 1] + (15 if i == 0 else 0) + (15 if i == len(pts) - 2 else 0)
        if math.dist(p, q) < need - 1e-3:
            return f"bends overlap or no straight lead at segment {i + 1}"
    if any(not 8 - 1e-3 <= c <= s - 8 + 1e-3 for p in pts[1:-1] for c, s in zip(p, spec["size"])):
        return "too close to a wall"
    L = length(pts, radius)
    if L > spec["limit"] + .01:
        return f"too long: {L:.1f} > {spec['limit']}"
    for p in centreline(pts, cut, radius):
        for o in spec["obstacles"]:
            if gap(p, o) < 8 - .01:
                return f"{gap(p, o) - 5:.2f} mm from an obstacle at ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f})"
    return None


def centreline(pts, cut, radius):
    def lerp(p, q, t):
        return tuple(a + (b - a) * t for a, b in zip(p, q))
    here = pts[0]
    for i in range(1, len(pts)):
        p, q = pts[i - 1], pts[i]
        stop = lerp(p, q, 1 - cut[i] / math.dist(p, q))
        n = max(1, int(math.dist(here, stop) / .25))
        yield from (lerp(here, stop, k / n) for k in range(n + 1))
        if i < len(pts) - 1 and cut[i] > 1e-9:
            r = pts[i + 1]
            out = lerp(q, r, cut[i] / math.dist(q, r))
            half = turn(p, q, r) / 2
            mid = lerp(stop, out, .5)
            centre = lerp(q, mid, (radius / math.cos(half)) / math.dist(q, mid))
            a, b = [x - c for x, c in zip(stop, centre)], [x - c for x, c in zip(out, centre)]
            m = max(2, int(2 * half * radius / .25))
            for k in range(m + 1):
                w1, w2 = math.sin((1 - k / m) * 2 * half) / math.sin(2 * half), math.sin(k / m * 2 * half) / math.sin(2 * half)
                yield tuple(c + w1 * x + w2 * y for c, x, y in zip(centre, a, b))
            here = out
        else:
            here = q


# -- brackets ------------------------------------------------------------------

def frame(spec):
    from build123d import Plane
    return Plane(origin=spec["origin"], x_dir=spec["x_dir"], z_dir=spec["normal"])


def places(spec):
    from build123d import Plane
    return ((Plane.XY, spec["floor"], 5.5, 12), (frame(spec), spec["holes"], 4.5, 10))


def bracket_task(seed):
    from build123d import Align, Box, Cylinder, Plane, Pos, Sphere, Vector
    rng = random.Random(seed)
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    while True:
        size = [260, 200, 170]
        tilt, turn_ = math.radians(rng.choice([25, 35, 40, 50])), math.radians(rng.choice([20, 35, 200, 215, 250, 290]))
        n = Vector(math.sin(tilt) * math.cos(turn_), math.sin(tilt) * math.sin(turn_), -math.cos(tilt))
        x = Vector(0, 0, 1).cross(n).normalized()
        spec = {"kind": "bracket", "origin": (rng.randrange(170, 210, 5), rng.randrange(80, 130, 5), rng.randrange(120, 145, 5)),
                "normal": tuple(round(v, 6) for v in n), "x_dir": tuple(round(v, 6) for v in x)}
        cx, cy = 50, 100
        spec["floor"] = [(cx + i, cy + j) for i in (-22, 22) for j in (-18, 18)]
        spec["holes"] = [(i, j) for i in (-16, 16) for j in (-12, 12)]
        obs = obstacles(rng, size, 8, 25, 60)
        f = frame(spec)
        guard = [Pos(cx, cy, 0) * Box(58, 50, 46, align=low), f * Box(44, 36, 46, align=low)]
        if any(s.distance_to(g) < 3 for s in map(solid, obs) for g in guard):
            continue
        tip = f.origin + f.z_dir * 45
        goal = tuple(round(c / 10) * 10 for c in tip)
        # route from above the floor flange to near the tilted flange, then one slanted strut
        pts = None
        for d in DIRS:
            pts = pts or route(size, obs, (cx, cy, 0), (0, 0, 1), tuple(g + 30 * v for g, v in zip(goal, d)), tuple(-v for v in d), 8, run=1, lead=3)
        if not pts or len(pts) < 6:
            continue
        pts = [*pts[:-1], goal, tuple(f.origin)]
        s = Pos(cx, cy, 0) * Box(58, 50, 4, align=low) + f * Box(44, 36, 4, align=low)
        for p, q in zip(pts, pts[1:]):
            if math.dist(p, q) > .1:
                s += Plane(origin=p, z_dir=Vector(*q) - Vector(*p)) * Cylinder(5, math.dist(p, q), align=low)
                s += Pos(*q) * Sphere(5) if q != pts[-1] else Pos(*p) * Sphere(5)
        s -= Pos(0, 0, -50) * Box(600, 600, 50, align=low)
        s -= f * Pos(0, 0, -50) * Box(100, 100, 50, align=low)
        for pl, hs, d, _ in places(spec):
            for h in hs:
                s -= pl * Pos(*h) * Cylinder(d / 2, 4, align=low)
        spec.update(obstacles=obs, limit=1e9)
        if len(s.solids()) != 1 or check_bracket(spec, s.solids()[0]):
            continue
        spec["limit"] = math.ceil(1.1 * s.volume / 100) * 100
        break
    listed = lambda hs: ", ".join(f"({a}, {b})" for a, b in hs)  # noqa: E731
    text = f"""Design a one-piece bracket that joins two mounting faces and avoids fixed obstacles. Lengths in mm.

Mounting face 1: the floor, plane z = 0. The bracket stands on it (all of it at z >= 0). Screw axes along Z at (x, y) = {listed(spec['floor'])}; screw holes of diameter 5.5.
Mounting face 2: a tilted plane through P = {spec['origin']} with unit normal n = {spec['normal']}, which points to the side where the bracket is. All of the bracket is on that side. Its in-plane axes are u = {spec['x_dir']} and v = n x u. Screw axes along n at P + a*u + b*v for (a, b) = {listed(spec['holes'])}; screw holes of diameter 4.5.

At every screw the bracket is exactly 4 mm thick and rests on the mounting face, with solid material at least up to diameter 12 (face 1) or 10 (face 2) around the axis, except for the hole itself. Above that, a cylinder of the same diameter and 40 mm long, on the screw axis, must stay empty for the screwdriver: no part of the bracket may be in it.

Obstacles, to be kept at least 2 mm away from the bracket:
{listing(obs)}

The bracket is one valid solid of at most {spec['limit']} mm3. A design that meets everything exists. Set `result` to the bracket."""
    return spec, text, s.solids()[0]


def check_bracket(spec, s):
    """None when every constraint holds, else the first broken one."""
    from build123d import Align, Box, Cylinder, Pos
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    def common(a, b):
        c = a & b
        return 0.0 if c is None else sum(x.volume for x in c.solids()) if hasattr(c, "solids") else 0.0
    if s.volume > spec["limit"]:
        return f"volume {s.volume:.0f} > {spec['limit']}"
    for i, (pl, hs, d, land) in enumerate(places(spec), 1):
        if common(s, pl * Pos(0, 0, -300) * Box(900, 900, 299.99, align=low)) > 1:
            return f"goes through mounting face {i}"
        for h in hs:
            at = pl * Pos(*h)
            if common(s, at * Cylinder(d / 2 - .02, 44, align=low)) > .5:
                return f"screw hole blocked at {h} on face {i}"
            ring = at * (Cylinder(land / 2, 4, align=low) - Cylinder(d / 2 + .02, 4, align=low))
            if common(s, ring) < .985 * ring.volume:
                return f"missing material around the screw at {h} on face {i}"
            if common(s, at * Pos(0, 0, 4.02) * Cylinder(land / 2, 39.9, align=low)) > .5:
                return f"no room for the screwdriver at {h} on face {i}"
    for o in spec["obstacles"]:
        near = s.distance_to(solid(o))
        if near < 2 - .01:
            return f"{near:.2f} mm from {listing([o])[2:]}"
    return None


def save(folder: Path, spec: dict):
    (folder / "spec.json").write_text(json.dumps(spec))
