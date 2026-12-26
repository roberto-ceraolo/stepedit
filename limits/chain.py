"""Family D: fifteen (or more) edits in one request, each written relative to the results of earlier ones."""
from __future__ import annotations

import math
import random

STEPS = 15


def build(state):
    from build123d import Align, Box, Cylinder, Pos
    low, high = (Align.CENTER, Align.CENTER, Align.MIN), (Align.CENTER, Align.CENTER, Align.MAX)
    x0, x1, y0, y1, t = state["plate"]
    s = Pos((x0 + x1) / 2, (y0 + y1) / 2, 0) * Box(x1 - x0, y1 - y0, t, align=low)
    for f in state["f"].values():
        if f["kind"] == "boss":
            s += Pos(f["x"], f["y"], t) * Cylinder(f["d"] / 2, f["h"], align=low)
    for f in state["f"].values():
        if f["kind"] == "hole":
            s -= Pos(f["x"], f["y"], t) * Cylinder(f["d"] / 2, f["h"] or t, align=high)
    return s


def legal(state):
    x0, x1, y0, y1, _ = state["plate"]
    fs = list(state["f"].values())
    return all(min(f["x"] - x0, x1 - f["x"], f["y"] - y0, y1 - f["y"]) > f["d"] / 2 + 1.5 for f in fs) and all(
        math.dist((a["x"], a["y"]), (b["x"], b["y"])) > (a["d"] + b["d"]) / 2 + 1.5 for i, a in enumerate(fs) for b in fs[i + 1:])


def task(seed, steps=STEPS):
    rng = random.Random(seed)
    W, H = rng.choice([160, 180, 200]), rng.choice([110, 120, 130])
    s = {"plate": [0, W, 0, H, 14], "f": {}}
    names = "ABCDEF"
    while len(s["f"]) < 6:
        n = names[len(s["f"])]
        s["f"][n] = dict(kind="boss" if n in "EF" else "hole", x=rng.randint(12, W - 12), y=rng.randint(12, H - 12),
                         d=rng.choice([8, 10, 12, 14]), h=rng.choice([6, 8]) if n in "EF" else rng.choice([0, 0, 5]))
        if not legal(s):
            del s["f"][n]
    start = {"plate": list(s["plate"]), "f": {k: dict(v) for k, v in s["f"].items()}}
    text, tries = [], 0
    while len(text) < steps and tries < 400 * steps:
        tries += 1
        t = {"plate": list(s["plate"]), "f": {k: dict(v) for k, v in s["f"].items()}}
        line = step(rng, t, len(text) + 1)
        if line and legal(t) and len(t["f"]) <= 14:
            s = t
            text.append(f"{len(text) + 1}. {line}")
    if len(text) < steps:
        return task(seed + 1000, steps)
    head = "\n".join(f"{n}: {'through hole' if f['kind'] == 'hole' and not f['h'] else 'blind hole ' + str(f['h']) + ' deep' if f['kind'] == 'hole' else 'round boss ' + str(f['h']) + ' high'}, "
                     f"diameter {f['d']}, axis at ({f['x']}, {f['y']})" for n, f in start["f"].items())
    return start, s, ("The part is a plate with these features. Holes go down from the top face, bosses stand on it.\n" + head +
                      "\n\nApply these changes in order. Each one refers to the state left by the previous ones. New features are named in the text; "
                      "a copy has the same kind, diameter and depth or height as its original.\n" + "\n".join(text))


def step(rng, s, i):
    F = s["f"]
    names = list(F)
    a, b, c = rng.sample(names, 3)
    new = f"N{i}"
    x0, x1, y0, y1, _ = s["plate"]
    op = rng.choice(["rot", "mid", "mirror", "swap", "near", "mirrorall", "grow", "dia", "ratio", "del", "centroid", "far"])
    if op == "rot":
        q = rng.choice([30, 45, 60, 120, -50])
        dx, dy = F[a]["x"] - F[b]["x"], F[a]["y"] - F[b]["y"]
        F[a]["x"] = F[b]["x"] + dx * math.cos(math.radians(q)) - dy * math.sin(math.radians(q))
        F[a]["y"] = F[b]["y"] + dx * math.sin(math.radians(q)) + dy * math.cos(math.radians(q))
        return f"Rotate {a} about the axis of {b} by {abs(q)} degrees {'counterclockwise' if q > 0 else 'clockwise'}, seen from above."
    if op == "mid":
        F[new] = {**F[c], "x": (F[a]["x"] + F[b]["x"]) / 2, "y": (F[a]["y"] + F[b]["y"]) / 2}
        return f"Add a copy of {c}, named {new}, midway between {a} and {b}."
    if op == "mirror":
        (ax, ay), (bx, by) = (F[a]["x"], F[a]["y"]), (F[b]["x"], F[b]["y"])
        L = math.dist((ax, ay), (bx, by))
        ux, uy = (bx - ax) / L, (by - ay) / L
        px, py = F[c]["x"] - ax, F[c]["y"] - ay
        k = px * ux + py * uy
        F[c]["x"], F[c]["y"] = ax + 2 * k * ux - px, ay + 2 * k * uy - py
        return f"Mirror {c} across the line through the axes of {a} and {b} (move it, no copy)."
    if op == "swap":
        for k in "xy":
            F[a][k], F[b][k] = F[b][k], F[a][k]
        return f"Swap the positions of {a} and {b}."
    if op in ("near", "far"):
        d = sorted((math.dist((F[a]["x"], F[a]["y"]), (F[n]["x"], F[n]["y"])), n) for n in names if n != a)
        if op == "far":
            d.reverse()
        if abs(d[0][0] - d[1][0]) < 2:
            return None
        n = d[0][1]
        F[n]["d"] += 2
        return f"Increase by 2 the diameter of the feature {'closest to' if op == 'near' else 'farthest from'} {a} (axis to axis)."
    if op == "mirrorall":
        for f in F.values():
            f["x"] = x0 + x1 - f["x"]
        return "Mirror the whole pattern of features left to right about the middle of the plate (X direction)."
    if op == "grow":
        g = rng.choice([10, 15])
        side = rng.choice(["-X", "+Y"])
        if side == "-X":
            s["plate"][0] -= g
        else:
            s["plate"][3] += g
        return f"Extend the plate by {g} on its {side} side. The features stay where they are."
    if op == "dia":
        if a == b or F[a]["d"] == (F[b]["d"] + F[c]["d"]) / 2:
            return None
        F[a]["d"] = (F[b]["d"] + F[c]["d"]) / 2
        return f"Make the diameter of {a} the average of the diameters of {b} and {c}."
    if op == "ratio":
        L = math.dist((F[a]["x"], F[a]["y"]), (F[b]["x"], F[b]["y"]))
        g = rng.choice([12, 18, -9])
        for k in "xy":
            F[b][k] += (F[b][k] - F[a][k]) / L * g
        return f"Move {b} {abs(g)} {'away from' if g > 0 else 'towards'} {a}, along the line that joins them."
    if op == "del":
        if len(F) < 7:
            return None
        del F[a]
        return f"Delete {a}."
    if op == "centroid":
        x, y = (sum(F[n][k] for n in (a, b, c)) / 3 for k in "xy")
        d = rng.choice([names_ for names_ in names if names_ not in (a, b, c)])
        F[d]["x"], F[d]["y"] = x, y
        return f"Move {d} to the centroid of the axes of {a}, {b} and {c}."
