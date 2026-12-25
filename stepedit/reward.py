"""Graded reward for an edit. Exact edit 1, unchanged input 0, in between a slope.

Two terms, both on merged BREP faces (every face weighs the same):

- ``strict``: faces the edit adds or removes that came out right, times the share
  of all other faces left intact. Only an exact edit gets 1.
- ``soft``: how much of the initial surface error the candidate removed. A bore
  taken halfway earns about half; new damage subtracts.

``strict`` alone gives RL nothing to climb, ``soft`` alone rewards "close enough".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from stepedit.faces import Face, FacedPart

TOLERANCE_FRACTION = 1e-3
SOFT_WEIGHT = 0.4
_NORMAL_COS = float(np.cos(np.radians(20.0)))
_PRESENT = 0.9
_SAMPLES = 128
# Beyond this fraction of the diagonal, farther is not worse.
_CAP_FRACTION = 0.05


@dataclass(frozen=True)
class Reward:
    total: float
    strict: float
    soft: float
    achieved: float
    preserved: float
    success: bool

    def to_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


class _Probe:
    """Samples of every face of one part, reused across comparisons."""

    def __init__(self, part: FacedPart) -> None:
        self.part = part
        drawn = [f.sample(_SAMPLES) for f in part.faces]
        self.points = np.concatenate([p for p, _ in drawn])
        self.normals = np.concatenate([n for _, n in drawn])

    def against(self, other: FacedPart, tolerance: float, cap: float) -> tuple[np.ndarray, np.ndarray]:
        """Per face: is it present on *other*, and its mean capped distance."""
        foot, normal = other.closest(self.points)
        gap = np.linalg.norm(self.points - foot, axis=1)
        on = (gap <= tolerance) & (np.einsum("ij,ij->i", self.normals, normal) >= _NORMAL_COS)
        shape = (len(self.part.faces), _SAMPLES)
        # Meshing error is not an edit error.
        gap = np.where(gap <= tolerance, 0.0, np.minimum(gap, cap))
        return on.reshape(shape).mean(axis=1) >= _PRESENT, gap.reshape(shape).mean(axis=1)


class EditScorer:
    """Scores candidates for one (input, target) pair; both are loaded once."""

    def __init__(self, before: FacedPart, after: FacedPart) -> None:
        self.before, self.after = before, after
        self.tolerance = TOLERANCE_FRACTION * after.diagonal
        self.cap = _CAP_FRACTION * after.diagonal
        self._after = _Probe(after)
        old = _Probe(before)
        in_before, gap_a = self._after.against(before, self.tolerance, self.cap)
        in_after, gap_b = old.against(after, self.tolerance, self.cap)
        self.added = ~in_before
        self._removed = [f for f, stays in zip(before.faces, in_after) if not stays]
        self.initial_error = float(gap_a.sum() + gap_b.sum())
        if not self.added.any() and not self._removed or self.initial_error == 0:
            raise ValueError("the edit changes no face beyond the tolerance")

    def score(self, candidate: FacedPart) -> Reward:
        probe = _Probe(candidate)
        built, gap_a = self._after.against(candidate, self.tolerance, self.cap)
        right, gap_c = probe.against(self.after, self.tolerance, self.cap)
        shares = []
        n_added, n_built = int(self.added.sum()), int(built[self.added].sum())
        if n_added:
            shares.append(n_built / n_added)
        if self._removed:
            shares.append(float(np.mean([not self._present(f, candidate) for f in self._removed])))
        kept = ~self.added
        n_kept, survived = int(kept.sum()), int(built[kept].sum())
        old, _ = probe.against(self.before, self.tolerance, self.cap)
        stray = max(0, int((~right & ~old).sum()) - (n_added - n_built) - (n_kept - survived))
        preserved = survived / (n_kept + stray) if n_kept + stray else 1.0
        achieved = min(shares)
        strict = achieved * preserved
        soft = max(0.0, 1.0 - float(gap_a.sum() + gap_c.sum()) / self.initial_error)
        success = strict == 1.0 and bool(right.all())
        return Reward(total=1.0 if success else SOFT_WEIGHT * soft + (1 - SOFT_WEIGHT) * strict,
                      strict=strict, soft=soft, achieved=achieved, preserved=preserved, success=success)

    def _present(self, face: Face, other: FacedPart) -> bool:
        points, normals = face.sample(_SAMPLES)
        foot, normal = other.closest(points)
        on = np.linalg.norm(points - foot, axis=1) <= self.tolerance
        return bool((on & (np.einsum("ij,ij->i", normals, normal) >= _NORMAL_COS)).mean() >= _PRESENT)
