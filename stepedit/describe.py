"""Text view of a STEP part: the faces a text-only model needs to locate things."""
from __future__ import annotations

from pathlib import Path


def _v(p) -> str:
    return "(" + ", ".join(f"{round(c, 2) + 0.0:g}" for c in (p.X(), p.Y(), p.Z())) + ")"


def describe_step(step: str | Path) -> str:
    """One line per face, same-domain neighbours merged. Lengths in mm."""
    from build123d import Face, import_step
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    shape = import_step(str(step))
    bb = shape.bounding_box()
    unify = ShapeUpgrade_UnifySameDomain(shape.wrapped, True, True, False)
    unify.Build()
    planes, cylinders, other = [], [], []
    explorer = TopExp_Explorer(unify.Shape(), TopAbs_FACE)
    while explorer.More():
        raw = TopoDS.Face_s(explorer.Current())
        explorer.Next()
        face, surface = Face(raw), BRepAdaptor_Surface(raw)
        box = face.bounding_box()
        span = f"spans {_v(box.min.wrapped)} to {_v(box.max.wrapped)}"
        if surface.GetType() == GeomAbs_Plane:
            planes.append(f"plane, outward normal {_v(face.normal_at().wrapped)}, {span}")
        elif surface.GetType() == GeomAbs_Cylinder:
            cylinder = surface.Cylinder()
            # A left-handed axis system flips the natural normal once more.
            outward = cylinder.Direct() != (raw.Orientation() == TopAbs_REVERSED)
            axis = cylinder.Axis().Direction()
            centre = box.center()
            along = max(range(3), key=lambda i: abs((axis.X(), axis.Y(), axis.Z())[i]))
            length = (box.size.X, box.size.Y, box.size.Z)[along]
            cylinders.append(
                f"{'outer cylinder' if outward else 'hole wall'}, diameter {2 * cylinder.Radius():g}, "
                f"axis along {'XYZ'[along]}, centre {_v(centre.wrapped)}, length {round(length, 2):g}")
        else:
            other.append(f"{surface.GetType().name.removeprefix('GeomAbs_').lower()}, {span}")
    lines = [f"bounding box {_v(bb.min.wrapped)} to {_v(bb.max.wrapped)}"]
    lines += [f"F{i}: {t}" for i, t in enumerate(sorted(cylinders) + sorted(planes) + sorted(other), 1)]
    return "\n".join(lines)
