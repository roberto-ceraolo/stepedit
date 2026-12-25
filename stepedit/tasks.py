"""Edit tasks: an instruction, the exact target part, and code that performs it.

Every task is a pure function of its seed. The reference solution edits the
imported solid directly, with no feature history, exactly as the model must.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

from stepedit.parts import Boss, Feature, Hole, PartSpec, Pocket, random_feature, random_part

TRAIN_FAMILIES = ("plate", "bracket", "channel")
HELD_OUT_FAMILIES = ("flange",)  # never trained on: measures transfer


@dataclass(frozen=True)
class Edit:
    kind: str
    text: str
    code: list[str]
    after: PartSpec


@dataclass(frozen=True)
class Task:
    task_id: str
    level: int
    family: str
    kinds: tuple[str, ...]
    instruction: str
    solution: str
    before: PartSpec
    after: PartSpec


# -- code snippets -----------------------------------------------------------


def _n(v: float) -> str:
    return f"{v:g}" if abs(v - round(v, 4)) < 1e-9 else f"{v:.4f}"


def _vec(v) -> str:
    return "(" + ", ".join(_n(c) for c in v) + ")"


def _cyl(s: PartSpec, x: float, y: float, z0: float, z1: float, d: float) -> str:
    """Cylinder between local heights z0 < z1, as code in world coordinates."""
    centre = s.point(x, y, (z0 + z1) / 2)
    return (f"Plane(origin={_vec(centre)}, z_dir={_vec(s.direction(0, 0, 1))})"
            f" * Cylinder({_n(d / 2)}, {_n(z1 - z0)})")


def _box(s: PartSpec, x: float, y: float, z0: float, z1: float, w: float, l: float) -> str:
    centre = s.point(x, y, (z0 + z1) / 2)
    return (f"Plane(origin={_vec(centre)}, x_dir={_vec(s.direction(1, 0, 0))}, "
            f"z_dir={_vec(s.direction(0, 0, 1))}) * Box({_n(w)}, {_n(l)}, {_n(z1 - z0)})")


def _drill(s: PartSpec, h: Hole) -> str:
    return f"result -= {_cyl(s, h.x, h.y, -s.t - 1, 1, h.d)}"


def _plug(s: PartSpec, h: Hole) -> str:
    return f"result += {_cyl(s, h.x, h.y, -s.t, 0, h.d)}"


# -- naming features in the instruction --------------------------------------


def _where(s: PartSpec, f: Feature) -> str:
    return _vec(s.point(f.x, f.y, 0))


def _name(rng: random.Random, s: PartSpec, f: Feature, *, by_size: bool) -> str:
    """By size when that is unambiguous and wanted, else by position."""
    if isinstance(f, Hole):
        unique = sum(isinstance(g, Hole) and g.d == f.d for g in s.features) == 1
        label = rng.choice((f"{_n(f.d)} mm hole", f"hole of diameter {_n(f.d)} mm"))
    elif isinstance(f, Boss):
        unique = sum(isinstance(g, Boss) for g in s.features) == 1
        label = "cylindrical boss"
    else:
        unique = sum(isinstance(g, Pocket) for g in s.features) == 1
        label = "rectangular pocket"
    if by_size and unique:
        return f"the {label}"
    return f"the {label} centred at {_where(s, f)}"


def _swap(s: PartSpec, old: Feature, new: Feature | None) -> PartSpec:
    features = tuple(new if f is old else f for f in s.features)
    return replace(s, features=tuple(f for f in features if f is not None))


# -- edits -------------------------------------------------------------------


def _resize_hole(rng, s, by_size):
    h = rng.choice([f for f in s.features if isinstance(f, Hole) and not f.group and not f.cbore_d])
    d = h.d + rng.choice((-1, 1)) * rng.randint(2, 16) / 2
    name = _name(rng, s, h, by_size=by_size)
    text = rng.choice((f"Change {name} to {_n(d)} mm diameter.",
                       f"Resize {name}: the new diameter is {_n(d)} mm."))
    new = replace(h, d=d)
    code = [_drill(s, new)] if d > h.d else [_plug(s, h), _drill(s, new)]
    return text, code, _swap(s, h, new)


def _move_hole(rng, s, by_size):
    h = rng.choice([f for f in s.features if isinstance(f, Hole) and not f.group and not f.cbore_d])
    step = rng.choice((-1, 1)) * rng.randint(2, 20)
    along_x = rng.random() < 0.5
    new = replace(h, x=h.x + step) if along_x else replace(h, y=h.y + step)
    axis = s.direction(*((1, 0, 0) if along_x else (0, 1, 0)))
    i = next(k for k, v in enumerate(axis) if v)
    sign = "+" if axis[i] * step > 0 else "-"
    text = f"Move {_name(rng, s, h, by_size=by_size)} by {abs(step)} mm in the {sign}{'XYZ'[i]} direction."
    return text, [_plug(s, h), _drill(s, new)], _swap(s, h, new)


def _delete_hole(rng, s, by_size):
    h = rng.choice([f for f in s.features if isinstance(f, Hole) and not f.cbore_d])
    name = _name(rng, s, h, by_size=by_size)
    text = rng.choice((f"Remove {name} and fill it flush with the surrounding faces.", f"Delete {name}."))
    return text, [_plug(s, h)], _swap(s, h, None)


def _add_hole(rng, s, by_size):
    h = random_feature(rng, s, "hole")
    axis = "XYZ"[next(k for k, v in enumerate(s.direction(0, 0, 1)) if v)]
    text = (f"Add a through hole of diameter {_n(h.d)} mm centred at {_where(s, h)}, "
            f"with its axis along {axis}.")
    if s.family in ("bracket", "channel"):
        text += " It goes through the base only."
    return text, [_drill(s, h)], replace(s, features=(*s.features, h))


def _resize_pattern(rng, s, by_size):
    holes = [f for f in s.features if isinstance(f, Hole) and f.group and not f.cbore_d]
    d0, others = holes[0].d, [f for f in s.features if isinstance(f, Hole) and not f.group]
    if len(holes) < 4 or any(o.d == d0 for o in others):
        raise IndexError
    d = d0 + rng.choice((-1, 1)) * rng.randint(1, 8) / 2
    text = f"Change all {len(holes)} holes of diameter {_n(d0)} mm to diameter {_n(d)} mm."
    after, code = s, []
    for h in holes:
        new = replace(h, d=d)
        after = _swap(after, h, new)
        code += [_drill(s, new)] if d > d0 else [_plug(s, h), _drill(s, new)]
    return text, code, after


def _boss_height(rng, s, by_size):
    b = rng.choice([f for f in s.features if isinstance(f, Boss)])
    h = b.h + rng.choice((-1, 1)) * rng.randint(2, 12)
    text = f"Make {_name(rng, s, b, by_size=by_size)} {_n(h)} mm tall instead of {_n(b.h)} mm."
    if h > b.h:
        code = [f"result += {_cyl(s, b.x, b.y, 0, h, b.d)}"]
    else:
        code = [f"result -= {_cyl(s, b.x, b.y, h, b.h + 1, b.d + 1)}"]
    return text, code, _swap(s, b, replace(b, h=h))


def _boss_diameter(rng, s, by_size):
    b = rng.choice([f for f in s.features if isinstance(f, Boss)])
    d = b.d + rng.choice((-1, 1)) * rng.randint(2, 12) / 2
    text = f"Change the diameter of {_name(rng, s, b, by_size=by_size)} from {_n(b.d)} mm to {_n(d)} mm."
    code = [] if d > b.d else [f"result -= {_cyl(s, b.x, b.y, 0, b.h + 1, b.d + 1)}"]
    code.append(f"result += {_cyl(s, b.x, b.y, 0, b.h, d)}")
    return text, code, _swap(s, b, replace(b, d=d))


def _delete_boss(rng, s, by_size):
    b = rng.choice([f for f in s.features if isinstance(f, Boss)])
    text = f"Remove {_name(rng, s, b, by_size=by_size)}, leaving the face under it flat."
    return text, [f"result -= {_cyl(s, b.x, b.y, 0, b.h + 1, b.d + 1)}"], _swap(s, b, None)


def _pocket_depth(rng, s, by_size):
    p = rng.choice([f for f in s.features if isinstance(f, Pocket)])
    depth = p.depth + rng.choice((-1, 1)) * rng.randint(1, 8)
    text = f"Change the depth of {_name(rng, s, p, by_size=by_size)} from {_n(p.depth)} mm to {_n(depth)} mm."
    if depth > p.depth:
        code = [f"result -= {_box(s, p.x, p.y, -depth, 1, p.w, p.l)}"]
    else:
        code = [f"result += {_box(s, p.x, p.y, -p.depth, -depth, p.w, p.l)}"]
    return text, code, _swap(s, p, replace(p, depth=depth))


def _delete_pocket(rng, s, by_size):
    p = rng.choice([f for f in s.features if isinstance(f, Pocket)])
    text = f"Fill {_name(rng, s, p, by_size=by_size)} completely, flush with the face it opens on."
    return text, [f"result += {_box(s, p.x, p.y, -p.depth, 0, p.w, p.l)}"], _swap(s, p, None)


def _counterbore(rng, s, by_size):
    h = rng.choice([f for f in s.features if isinstance(f, Hole) and not f.group and not f.cbore_d])
    new = replace(h, cbore_d=h.d + rng.randint(3, 10), cbore_depth=float(rng.randint(2, max(2, int(s.t / 2)))))
    v = s.direction(0, 0, 1)
    i = next(k for k, c in enumerate(v) if c)
    side = f"{'+' if v[i] > 0 else '-'}{'XYZ'[i]}"
    text = (f"Add a counterbore to {_name(rng, s, h, by_size=by_size)}, on its {side} side: "
            f"diameter {_n(new.cbore_d)} mm, depth {_n(new.cbore_depth)} mm.")
    return text, [f"result -= {_cyl(s, h.x, h.y, -new.cbore_depth, 1, new.cbore_d)}"], _swap(s, h, new)


def _extend(rng, s, by_size):
    if s.family not in ("plate", "bracket") or s.grow:
        raise IndexError
    e = float(rng.randint(5, 40))
    v = s.direction(1, 0, 0)
    i = next(k for k, c in enumerate(v) if c)
    side = f"{'+' if v[i] > 0 else '-'}{'XYZ'[i]}"
    text = f"Extend the base by {_n(e)} mm on its {side} side, keeping its thickness and every feature in place."
    code = [f"result += {_box(s, s.w / 2 + e / 2, 0, -s.t, 0, e, s.l)}"]
    return text, code, replace(s, grow=e)


EDITS = {
    "resize_hole": _resize_hole, "move_hole": _move_hole, "delete_hole": _delete_hole,
    "add_hole": _add_hole, "resize_pattern": _resize_pattern, "boss_height": _boss_height,
    "boss_diameter": _boss_diameter, "delete_boss": _delete_boss, "pocket_depth": _pocket_depth,
    "delete_pocket": _delete_pocket, "counterbore": _counterbore, "extend_base": _extend,
}


def _draw(rng: random.Random, s: PartSpec, *, by_size: bool, exclude: str = "") -> Edit:
    """Draw an edit that applies to *s* and leaves a sound part."""
    while True:
        kind = rng.choice([k for k in EDITS if k != exclude])
        try:
            text, code, after = EDITS[kind](rng, s, by_size)
        except IndexError:  # the part has no such feature
            continue
        if after.is_sound():
            return Edit(kind, text, code, after)


def make_task(seed: int, *, held_out: bool = False) -> Task:
    """Level 1: one edit by position, axis-aligned part. 2: rotated part, target
    named by size where possible. 3: two edits on a rotated part."""
    rng = random.Random(f"{'test' if held_out else 'train'}-{seed}")
    level = 1 + seed % 3
    family = rng.choice(HELD_OUT_FAMILIES if held_out else TRAIN_FAMILIES)
    before = random_part(rng, family, rotated=level > 1)
    edits = [_draw(rng, before, by_size=level > 1)]
    if level == 3:
        second = _draw(rng, edits[0].after, by_size=True, exclude=edits[0].kind)
        while second.after == before:  # e.g. "add a hole, then remove it"
            second = _draw(rng, edits[0].after, by_size=True, exclude=edits[0].kind)
        edits.append(second)
    text = edits[0].text if len(edits) == 1 else f"{edits[0].text} Then: {edits[1].text}"
    lines = ["result = part", *(line for e in edits for line in e.code)]
    return Task(
        task_id=f"{'test' if held_out else 'train'}-{seed}", level=level, family=family,
        kinds=tuple(e.kind for e in edits), instruction=text, solution="\n".join(lines),
        before=before, after=edits[-1].after,
    )


def task_from_id(task_id: str) -> Task:
    split, seed = task_id.rsplit("-", 1)
    return make_task(int(seed), held_out=split == "test")
