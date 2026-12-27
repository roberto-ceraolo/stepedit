"""Wrong repairs that the DFM checker must refuse, and how close the unrepaired part is by volume overlap.

    python scripts/check_dfm.py out      # the folder build_limits.py --only dfm wrote
"""
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def one(folder):
    from build123d import Box, Cylinder, Pos, import_step

    from limits import dfm as D
    spec = json.loads((folder / "spec.json").read_text())
    right = import_step(str(folder / "answer.step")).solids()[0]
    start = import_step(str(folder / "input.step")).solids()[0]
    w, l, h = spec["block"]
    a, fixed = spec["pockets"][0], D.solve_through(spec)
    c = spec["holes"][0]
    wrong = {"moved hole": right + Pos(c["x"], c["y"], h - c["depth"] / 2) * Cylinder(c["d"] / 2 + .5, c["depth"]) - Pos(c["x"], c["y"] + .3, h) * Cylinder(3, 20),
             "deeper pocket": right - Pos(a["x"], a["y"], h - a["depth"]) * Box(a["w"] - 12, a["l"] - 12, 1),
             "extra cut": right - Pos(w - 3, 3, h) * Cylinder(1.5, 4),
             "smaller block": right & Pos(w / 2, l / 2, h / 2 - .1) * Box(w, l, h),
             "raised floor": right + Pos(a["x"], a["y"], h - a["depth"] + .25) * Box(a["w"], a["l"], .5)}
    if a["insert"]:
        round_ = {"pockets": [(D.need(p), None) for p in spec["pockets"]], "holes": fixed["holes"]}
        wrong["larger radius, insert blocked"] = D.build(spec, round_)
    both = (start & right).volume
    return {k: D.check(spec, v if hasattr(v, "is_valid") else v[0]) for k, v in wrong.items()}, both / (start.volume + right.volume - both), D.check(spec, right)


def main():
    passed, tried, overlap, bad = Counter(), Counter(), [], 0
    with ProcessPoolExecutor(3) as pool:
        for r, iou, right in pool.map(one, sorted(Path(sys.argv[1]).glob("dfm[0-9]*"))):
            overlap.append(iou)
            bad += right is not None
            for k, v in r.items():
                tried[k] += 1
                passed[k] += v is None
    for k in tried:
        print(f"{k}: {passed[k]} of {tried[k]} wrongly accepted")
    print("right repairs refused:", bad, "of", len(overlap))
    print(f"overlap (IoU) of the unrepaired part with the right one: lowest {min(overlap):.4f}, mean {sum(overlap) / len(overlap):.4f}")


if __name__ == "__main__":
    main()
