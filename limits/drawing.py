"""Family A: rebuild a real part from a dimensioned drawing (ordinate dimensions plus a hole table).

Three views with hidden lines. Every distinct coordinate of a view is written on its border, and every circle
or arc has a row in the table, so the drawing fixes the part completely for axis-aligned planes and cylinders.
"""
from __future__ import annotations

import math

VIEWS = (("FRONT", (0, -1, 0), (0, 0, 1), "X", "Z"), ("TOP", (0, 0, 1), (0, 1, 0), "X", "Y"),
         ("RIGHT", (1, 0, 0), (0, 0, 1), "Y", "Z"))
MAX_TICKS = 22


def suitable(shape, least=16, most=60):
    """The part moved to the origin if it has only axis-aligned planes and cylinders, else None."""
    from build123d import Pos
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    from stepedit.real import _faces, wrap
    faces = _faces(shape)
    if not least <= len(faces) <= most:
        return None
    n_cyl = 0
    for f in faces:
        s = BRepAdaptor_Surface(f)
        kind = s.GetType().name
        if kind == "GeomAbs_Plane":
            d = s.Plane().Axis().Direction()
        elif kind == "GeomAbs_Cylinder":
            d = s.Cylinder().Axis().Direction()
            n_cyl += 1
        else:
            return None
        if kind == "GeomAbs_Cylinder" and max(abs(d.X()), abs(d.Y()), abs(d.Z())) < 1 - 1e-9:
            return None
    if n_cyl < 3:
        return None
    s = wrap(shape).solids()[0]
    b = s.bounding_box()
    return Pos(-b.min.X, -b.min.Y, -b.min.Z) * s


def _distinct(values, eps):
    out = []
    for v in sorted(values):
        if not out or v - out[-1] > eps:
            out.append(v)
    return out


def draw(part, folder, ticks=MAX_TICKS, rounds=16, sheet=(1400, 1100)):
    """Write one PNG per view; returns the table text, or None when a view would be too crowded."""
    from build123d import GeomType, Vector
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default(17)
    # a round between two others may end in ellipses only: its radius would not be on the drawing
    for f in part.faces().filter_by(GeomType.CYLINDER):
        if not any(e.geom_type == GeomType.CIRCLE and abs(e.radius - f.radius) < 1e-6 for e in f.edges()):
            return None
    size = part.bounding_box().size
    eps = 2e-4 * size.length
    table, tag, images = [], 0, []
    for name, toward, up, u_name, v_name in VIEWS:
        ax = {"X": lambda p: p.X, "Y": lambda p: p.Y, "Z": lambda p: p.Z}
        fu, fv = ax[u_name], ax[v_name]
        us, vs, circles = [], [], {}
        for e in part.edges():
            kind = e.geom_type
            for p in (e @ 0, e @ 1):
                us.append(fu(p)), vs.append(fv(p))
            if kind == GeomType.CIRCLE:
                n = e.normal()
                c = e.arc_center
                if abs(n.dot(Vector(*toward))) > .999:
                    full = e.is_closed
                    key = (round(fu(c), 3), round(fv(c), 3), round(e.radius, 3))
                    circles[key] = circles.get(key, False) or full
                    us.append(fu(c)), vs.append(fv(c))
        us, vs = _distinct(us, eps), _distinct(vs, eps)
        if len(us) > ticks or len(vs) > ticks or len(circles) > rounds:
            return None
        big = part.bounding_box().center() + Vector(*toward) * 1000
        vis, hid = part.project_to_viewport(tuple(big), up, tuple(part.bounding_box().center()))
        c0 = part.bounding_box().center()
        lu, lv = fu(size), fv(size)
        w, h, m = *sheet, 130
        k = min((w - 2 * m) / lu, (h - 2 * m) / lv)
        ox, oy = (w - k * lu) / 2, (h + k * lv) / 2
        im = Image.new("RGB", (w, h), "white")
        d = ImageDraw.Draw(im)
        def xy(u, v):
            return ox + k * u, oy - k * v
        def line(e, hidden):
            n = 1 if e.geom_type == GeomType.LINE else 48
            pts = [e @ (i / n) for i in range(n + 1)]
            pts = [xy(p.X + fu(c0), p.Y + fv(c0)) for p in pts]
            if not hidden:
                d.line(pts, fill="black", width=3)
                return
            on, left = True, 9.0
            for a, b in zip(pts, pts[1:]):
                L, at = math.dist(a, b), 0.0
                while at < L:
                    s = min(left, L - at)
                    if on:
                        q = [tuple(a[i] + (b[i] - a[i]) * t / L for i in (0, 1)) for t in (at, at + s)]
                        d.line(q, fill=(90, 90, 90), width=2)
                    at, left = at + s, left - s
                    if left <= 1e-9:
                        on, left = not on, 9.0 if not on else 6.0
        for e in hid:
            line(e, True)
        for e in vis:
            line(e, False)
        def spread(pos, gap, lo, hi):
            pos = list(pos)
            for _ in range(400):
                for i in range(len(pos) - 1):
                    if pos[i + 1] - pos[i] < gap:
                        mid = (pos[i] + pos[i + 1]) / 2
                        pos[i], pos[i + 1] = mid - gap / 2, mid + gap / 2
                if pos[0] < lo:
                    pos = [max(p, lo + i * gap) for i, p in enumerate(pos)]
                if pos[-1] > hi:
                    pos = [min(p, hi - (len(pos) - 1 - i) * gap) for i, p in enumerate(pos)]
            return pos
        fmt = lambda v: f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) > 5e-4 else "0"  # noqa: E731
        bottom, left_ = oy + 12, ox - 12
        for u, p in zip(us, spread([xy(u, 0)[0] for u in us], 24, 20, w - 20)):
            x = xy(u, 0)[0]
            d.line([(x, oy + 4), (x, bottom + 8), (p, bottom + 30), (p, bottom + 36)], fill=(0, 70, 170), width=1)
            t = Image.new("RGB", (90, 22), "white")
            ImageDraw.Draw(t).text((88, 0), fmt(u), fill=(0, 70, 170), font=font, anchor="ra")
            im.paste(t.rotate(90, expand=True), (int(p) - 11, int(bottom + 38)))
        ys = sorted(vs, reverse=True)
        for v, p in zip(ys, spread([xy(0, v)[1] for v in ys], 21, 14, h - 14)):
            y = xy(0, v)[1]
            d.line([(ox - 4, y), (left_ - 8, y), (left_ - 26, p), (left_ - 32, p)], fill=(0, 70, 170), width=1)
            d.text((left_ - 35, p), fmt(v), fill=(0, 70, 170), font=font, anchor="rm")
        for (cu, cv, r), full in sorted(circles.items()):
            tag += 1
            x, y = xy(cu, cv)
            d.line([(x - 6, y), (x + 6, y)], fill=(190, 0, 0)), d.line([(x, y - 6), (x, y + 6)], fill=(190, 0, 0))
            q = math.radians(35 + 47 * tag % 360)
            tip = (x + k * r * math.cos(q), y + k * r * math.sin(q))
            if full:
                end = (tip[0] + 20 * math.cos(q), tip[1] + 20 * math.sin(q))
                d.line([tip, end], fill=(190, 0, 0))
            else:
                end = (x + 14 * math.cos(q), y + 14 * math.sin(q))
            d.text(end, str(tag), fill=(190, 0, 0), font=font, anchor="mm", stroke_width=3, stroke_fill="white")
            table.append(f"{tag}: {name}, centre {u_name}={fmt(cu)} {v_name}={fmt(cv)}, "
                         + (f"diameter {fmt(2 * r)}" if full else f"arc of radius {fmt(r)}"))
        d.text((w - 12, 10), f"{name}   {u_name} to the right, {v_name} up", fill="black", font=font, anchor="ra")
        im.save(f"{folder}/view-{name.lower()}.png", optimize=True)
    return "\n".join(table)


TEXT = """Rebuild this part exactly from its drawing. Each picture is one orthographic view (visible edges solid, hidden edges dashed).
Blue numbers are ordinate dimensions in mm: the coordinate of every edge end and arc centre along that border, measured from the corner of the part's bounding box, which is at the origin. Red numbers mark circles and arcs, listed below.
All faces are planes or cylinders. Every cylinder runs along X, Y or Z.
Overall size: {size}

Circles and arcs:
{table}"""
