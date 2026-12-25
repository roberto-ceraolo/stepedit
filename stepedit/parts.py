"""Parametric parts described as a base plus a list of features.

Local frame: the working face is z = 0 and the base fills z in [-T, 0]. A part
also carries a pose (axis permutation plus translation), so neither the model
nor the reference solutions can assume that "up" is +Z.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, replace

import numpy as np
from build123d import Box, Cylinder, Location, Part, Plane, Pos

GAP = 4.0  # minimum material between features, and to the border (mm)


@dataclass(frozen=True)
class Hole:
    x: float
    y: float
    d: float
    cbore_d: float = 0.0
    cbore_depth: float = 0.0
    group: int = 0  # holes of one pattern share a group; 0 means single

    @property
    def reach(self) -> tuple[float, float]:
        r = max(self.d, self.cbore_d) / 2
        return r, r


@dataclass(frozen=True)
class Boss:
    x: float
    y: float
    d: float
    h: float

    @property
    def reach(self) -> tuple[float, float]:
        return self.d / 2, self.d / 2


@dataclass(frozen=True)
class Pocket:
    x: float
    y: float
    w: float
    l: float
    depth: float

    @property
    def reach(self) -> tuple[float, float]:
        return self.w / 2, self.l / 2


Feature = Hole | Boss | Pocket


@dataclass(frozen=True)
class PartSpec:
    family: str  # plate | bracket | channel | flange
    w: float  # extent along x (diameter for a flange)
    l: float  # extent along y
    t: float  # base thickness
    wall: float  # wall thickness (bracket, channel)
    wall_h: float
    features: tuple[Feature, ...]
    axes: tuple[tuple[int, int, int], ...]  # rotation matrix, rows
    origin: tuple[float, float, float]
    grow: float = 0.0  # extra length added on the +x side

    # -- frame ---------------------------------------------------------------

    def point(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        p = np.array(self.axes) @ np.array([x, y, z]) + np.array(self.origin)
        return tuple(round(float(v), 4) + 0.0 for v in p)

    def direction(self, x: int, y: int, z: int) -> tuple[int, int, int]:
        return tuple(int(v) for v in np.array(self.axes) @ np.array([x, y, z]))

    # -- layout --------------------------------------------------------------

    def free_area(self) -> tuple[float, float, float, float]:
        """x0, x1, y0, y1 available to features."""
        x0, x1, y0, y1 = -self.w / 2, self.w / 2, -self.l / 2, self.l / 2
        if self.family in ("bracket", "channel"):
            x0 += self.wall
        if self.family == "channel":
            x1 -= self.wall
        return x0, x1, y0, y1

    def is_sound(self) -> bool:
        """Features stay inside the base, apart from each other, and buildable."""
        x0, x1, y0, y1 = self.free_area()
        for f in self.features:
            rx, ry = f.reach
            if self.family == "flange":
                if np.hypot(abs(f.x) + (rx if isinstance(f, Pocket) else 0),
                            abs(f.y) + (ry if isinstance(f, Pocket) else 0)) + (
                                0 if isinstance(f, Pocket) else rx) + GAP > self.w / 2:
                    return False
            elif not (x0 + GAP <= f.x - rx and f.x + rx <= x1 - GAP
                      and y0 + GAP <= f.y - ry and f.y + ry <= y1 - GAP):
                return False
            if isinstance(f, Pocket) and not 1 <= f.depth <= self.t - 2:
                return False
            if isinstance(f, Hole) and f.d < 3:
                return False
            if isinstance(f, Hole) and f.cbore_d and not (
                    f.cbore_d >= f.d + 2 and 1 <= f.cbore_depth <= self.t - 2):
                return False
            if isinstance(f, Boss) and (f.h < 2 or f.d < 5):
                return False
        for a, b in itertools.combinations(self.features, 2):
            if (abs(a.x - b.x) < a.reach[0] + b.reach[0] + GAP
                    and abs(a.y - b.y) < a.reach[1] + b.reach[1] + GAP):
                return False
        return True

    # -- geometry ------------------------------------------------------------

    def build(self) -> Part:
        w, l, t = self.w, self.l, self.t
        if self.family == "flange":
            solid = Pos(0, 0, -t / 2) * Cylinder(w / 2, t)
        else:
            solid = Pos(self.grow / 2, 0, -t / 2) * Box(w + self.grow, l, t)
        if self.family in ("bracket", "channel"):
            wall = Box(self.wall, l, self.wall_h)
            solid += Pos(-w / 2 + self.wall / 2, 0, self.wall_h / 2) * wall
            if self.family == "channel":
                solid += Pos(w / 2 - self.wall / 2, 0, self.wall_h / 2) * wall
        for f in self.features:
            if isinstance(f, Boss):
                solid += Pos(f.x, f.y, f.h / 2) * Cylinder(f.d / 2, f.h)
            elif isinstance(f, Pocket):
                solid -= Pos(f.x, f.y, -f.depth / 2) * Box(f.w, f.l, f.depth)
            else:
                solid -= Pos(f.x, f.y, -t / 2) * Cylinder(f.d / 2, t)
                if f.cbore_d:
                    solid -= Pos(f.x, f.y, -f.cbore_depth / 2) * Cylinder(
                        f.cbore_d / 2, f.cbore_depth)
        frame = Plane(origin=self.origin, x_dir=self.direction(1, 0, 0),
                      z_dir=self.direction(0, 0, 1))
        return solid.moved(Location(frame))


def _rotations() -> list[tuple[tuple[int, int, int], ...]]:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3), dtype=int)
            for row, (col, s) in enumerate(zip(perm, signs)):
                m[row, col] = s
            if round(np.linalg.det(m)) == 1:
                out.append(tuple(tuple(int(v) for v in r) for r in m))
    return out


ROTATIONS = _rotations()
IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
FAMILIES = ("plate", "bracket", "channel", "flange")


def _half(rng: random.Random, lo: float, hi: float) -> float:
    return rng.randint(int(lo * 2), int(hi * 2)) / 2


def random_part(rng: random.Random, family: str, *, rotated: bool) -> PartSpec:
    """Draw a sound part with 3 to 9 features."""
    while True:
        w = float(rng.randrange(80, 201, 5))
        l = w if family == "flange" else float(rng.randrange(60, 161, 5))
        spec = PartSpec(
            family=family, w=w, l=l, t=float(rng.randint(8, 25)),
            wall=float(rng.randint(6, 12)), wall_h=float(rng.randrange(20, 61, 5)),
            features=(), axes=rng.choice(ROTATIONS) if rotated else IDENTITY,
            origin=tuple(float(rng.randrange(-50, 51, 5)) for _ in range(3))
            if rotated else (0.0, 0.0, 0.0),
        )
        spec = _add_pattern(rng, spec)
        for _ in range(rng.randint(1, 4)):
            for _attempt in range(25):
                trial = replace(spec, features=(*spec.features, random_feature(rng, spec)))
                if trial.is_sound():
                    spec = trial
                    break
        if spec.is_sound() and len(spec.features) >= 3:
            return spec


def _add_pattern(rng: random.Random, spec: PartSpec) -> PartSpec:
    d = _half(rng, 4, 10)
    if spec.family == "flange":
        n, r = rng.choice((4, 6)), round(spec.w * rng.uniform(0.33, 0.4))
        pts = [(round(r * np.cos(2 * np.pi * k / n), 3), round(r * np.sin(2 * np.pi * k / n), 3))
               for k in range(n)]
    else:
        x0, x1, y0, y1 = spec.free_area()
        m = d / 2 + GAP + rng.randint(1, 6)
        pts = [(x, y) for x in (round(x0 + m), round(x1 - m)) for y in (round(y0 + m), round(y1 - m))]
    return replace(spec, features=tuple(Hole(float(x), float(y), d, group=1) for x, y in pts))


def random_feature(rng: random.Random, spec: PartSpec, kind: str | None = None) -> Feature:
    x0, x1, y0, y1 = (round(v) for v in spec.free_area())
    x, y = float(rng.randint(x0, x1)), float(rng.randint(y0, y1))
    kind = kind or rng.choice(("hole", "hole", "boss", "pocket"))
    if kind == "hole":
        return Hole(x, y, _half(rng, 5, 30))
    if kind == "boss":
        return Boss(x, y, _half(rng, 8, 30), float(rng.randint(4, 30)))
    return Pocket(x, y, float(rng.randint(10, 40)), float(rng.randint(10, 40)),
                  float(rng.randint(2, max(2, int(spec.t) - 3))))
