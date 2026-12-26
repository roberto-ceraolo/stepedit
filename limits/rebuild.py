"""Family B: a change that must propagate, on a STEP file with no history.

Each part is a function of its parameters. The model sees only the solid before the change; the target is
the same function called with the new value, so it is exact.
"""
from __future__ import annotations

import math

from build123d import (Align, Axis, Box, Circle, Cone, Cylinder, Edge, Face, GeomType, Helix, Plane, Polyline, Pos,
                       Rectangle, RectangleRounded, RegularPolygon, Rot, Spline, Wire, chamfer, extrude, fillet, make_face,
                       revolve, sweep)

LOW = (Align.CENTER, Align.CENTER, Align.MIN)


def impeller(n):
    ring = Circle(41.5) - Circle(38.5)
    c = (20, 34.641)
    blade = Pos(*c) * ring & Circle(46) & Plane((0, 0, 0), x_dir=(34.641, -20, 0)) * Pos(50, 0) * Rectangle(100, 100)
    blade = extrude(blade, 20)
    blade &= Pos(0, 0, 0) * Cone(66, 40, 26, align=LOW)
    s = Cylinder(50, 4, align=LOW) + Cylinder(15, 30, align=LOW)
    for k in range(n):
        s += Rot(0, 0, 360 * k / n) * blade
    return s - Cylinder(5, 30, align=LOW)


def enclosure(t):
    def slab(dx, dy, r, z0, h):
        return Pos(0, 0, z0) * extrude(RectangleRounded(dx, dy, r), h)
    s = slab(100, 70, 6, 0, 30) - slab(100 - 2 * t, 70 - 2 * t, 6 - t, 2.5, 40)
    for y in (-8, 12):
        s += Pos(0, y, 2.5) * Box(100 - 2 * t, 2, 10, align=LOW)
    s -= slab(100 - t, 70 - t, 6 - t / 2, 28, 5)
    for x in (-39, 39):
        for y in (-24, 24):
            s += Pos(x, y, 2.5) * Cylinder(3.5, 18, align=LOW)
            s -= Pos(x, y, 6.5) * Cylinder(1.25, 20, align=LOW)
    return s - Pos(50, 2, 18) * Rot(0, 90, 0) * extrude(RectangleRounded(8, 20, 2), 20, both=True)


def gear(z, m=2.0):
    rp, ra, rf = m * z / 2, m * z / 2 + m, m * z / 2 - 1.25 * m
    rb = rp * math.cos(math.radians(20))
    inv = lambda a: math.tan(a) - a  # noqa: E731
    half = math.pi / 2 / z + inv(math.radians(20))
    def flank(r):
        return half - inv(math.acos(min(1, rb / r)))
    lo = max(rb, rf)
    rs = [lo + (ra - lo) * (i / 12) ** 1.5 for i in range(13)]
    up = [(r * math.cos(flank(r)), r * math.sin(flank(r))) for r in rs]
    down = [(x, -y) for x, y in up]
    inner = rf - 1
    a = flank(lo)
    foot = (inner * math.cos(a), inner * math.sin(a))
    top = Edge.make_three_point_arc(up[-1], (ra, 0), down[-1])
    edges = [Edge.make_line(foot, up[0]), Edge.make_spline([(*p, 0) for p in up]), top,
             Edge.make_spline([(*p, 0) for p in down]), Edge.make_line(down[0], (foot[0], -foot[1])),
             Edge.make_line((foot[0], -foot[1]), foot)]
    tooth = extrude(Face(Wire(edges)), 12, dir=(0, 0, 1))
    s = Cylinder(rf, 12, align=LOW)
    for k in range(z):
        s += Rot(0, 0, 360 * k / z) * tooth
    s += Cylinder(12, 20, align=LOW)
    return s - Cylinder(6, 20, align=LOW) - Pos(6, 0, 0) * Box(5, 4, 20, align=LOW)


def elbow(angle):
    def pipe(r, extra=0.0):
        a = Pos(0, 0, -extra) * Cylinder(r, 40 + extra, align=LOW)
        bend = revolve(Plane.XY.offset(40) * Circle(r), Axis((30, 0, 40), (0, 1, 0)), angle)
        return a + bend + end * Cylinder(r, 35 + extra, align=LOW)
    t = math.radians(angle)
    end = Plane((30 - 30 * math.cos(t), 0, 40 + 30 * math.sin(t)), x_dir=(math.cos(t), 0, -math.sin(t)),
                z_dir=(math.sin(t), 0, math.cos(t)))
    def flange(p, square):
        f = p * (Cylinder(22, 6, align=LOW) if not square else Box(40, 40, 6, align=LOW))
        cut = [p * Pos(17 * math.cos(q), 17 * math.sin(q), 0) * Cylinder(2.5, 6, align=LOW)
               for q in ([math.radians(45 + 90 * k) for k in range(4)] if square else
                         [math.radians(a) for a in (30, 90, 150, 210, 270, 330)])]
        return f, cut
    f1, c1 = flange(Plane.XY, False)
    f2, c2 = flange(end.offset(29), True)
    s = pipe(10) + f1 + f2
    s -= pipe(8, 1)
    for c in c1 + c2:
        s -= c
    return s


def profile(t):
    def tube(w, h, r, grow=0.0):
        return Plane.XZ * extrude(RectangleRounded(w, h, r), 45 + grow, both=True)
    s = tube(60, 40, 3 + t) - tube(60 - 2 * t, 40 - 2 * t, 3, 1)
    s -= Pos(0, 0, 20) * Box(60 - 2 * (15), 100, 20)
    for y in (-30, 0, 30):
        s -= Pos(0, y, -20) * Cylinder(3, 20)
    for x in (-30, 30):
        s -= Pos(x, 10, -2) * Rot(0, 90, 0) * extrude(RectangleRounded(8, 24, 3.9), 8, both=True)
    return s


def ribbed(length):
    s = Pos(0, 0, 0) * Box(length, 50, 5, align=(Align.MIN, Align.MIN, Align.MIN))
    s += Box(length, 5, 45, align=(Align.MIN, Align.MIN, Align.MIN))
    n = math.ceil((length - 4) / 45)
    pitch = (length - 4) / n
    tri = extrude(Plane.YZ * make_face(Polyline((5, 5), (42, 5), (42, 9), (9, 40), (5, 40), close=True)), 4, dir=(1, 0, 0))
    for k in range(n + 1):
        s += Pos(k * pitch, 0, 0) * tri
    for k in range(n):
        s -= Pos(2 + (k + .5) * pitch, 30, 0) * Cylinder(3.3, 5, align=LOW)
        s -= Pos(2 + (k + .5) * pitch, 30, 3) * Cylinder(6, 2, align=LOW)
    return s


def mould(draft):
    s = Box(90, 70, 32, align=LOW)
    pocket = extrude(Plane.XY.offset(32) * RectangleRounded(64, 46, 9), -20, taper=draft)
    island = extrude(Plane.XY.offset(26) * Pos(6, 0) * RectangleRounded(20, 14, 4), -14, taper=-draft)
    s = s - pocket + island
    for x in (-39, 39):
        s -= Pos(x, 0, 12) * Cylinder(3, 20, align=LOW)
    return s


def shaft(d):
    s = Cylinder(10, 25, align=LOW) + Pos(0, 0, 25) * Cylinder(d / 2, 40, align=LOW)
    s += Pos(0, 0, 65) * Cylinder(20, 8, align=LOW) + Pos(0, 0, 73) * Cylinder(14, 30, align=LOW)
    corner = [e for e in s.edges().filter_by(GeomType.CIRCLE) if abs(e.center().Z - 65) < .01 and abs(e.radius - d / 2) < .01]
    s = fillet(corner, 1.5)
    rim = [e for e in s.edges().filter_by(GeomType.CIRCLE) if abs(e.center().Z - 25) < .01 and abs(e.radius - d / 2) < .01]
    s = chamfer(rim, 1)
    s -= Pos(0, 0, 29) * (Cylinder(d, 1.6, align=LOW) - Cylinder(d / 2 - 1, 1.6, align=LOW))
    key = Plane((0, 0, 46), x_dir=(0, 0, 1), z_dir=(1, 0, 0)).offset(d / 2 - 3.5) * RectangleRounded(20, 6, 2.99)
    return s - extrude(key, 20) - Pos(0, 0, 0) * Cylinder(3, 18, align=LOW)


def vent(cell):
    s = extrude(RectangleRounded(110, 76, 8), 4)
    p = cell + 1.5
    for i in range(-20, 21):
        for j in range(-20, 21):
            x, y = p * (i + j / 2), p * j * math.sqrt(3) / 2
            # flats face +-X; a cell is kept when it lies wholly inside the 90 x 56 window
            if abs(x) + cell / 2 <= 45 + 1e-6 and abs(y) + cell / math.sqrt(3) <= 28 + 1e-6:
                s -= Pos(x, y) * extrude(Rot(0, 0, 30) * RegularPolygon(cell / 2, 6, major_radius=False), 4)
    for x in (-50, 50):
        for y in (-33, 33):
            s -= Pos(x, y) * Cylinder(1.6, 4, align=LOW)
    return s


def drum(pitch):
    s = Cylinder(20, 80, align=LOW) + Cylinder(26, 5, align=LOW) + Pos(0, 0, 75) * Cylinder(26, 5, align=LOW)
    path = Pos(0, 0, 15) * Helix(pitch, 48, 20)
    start = Plane(origin=path @ 0, z_dir=path % 0)
    groove = sweep(start * Circle(2), path, is_frenet=True)
    return s - groove - Cylinder(6, 80, align=LOW)


TASKS = {
    "impeller": (impeller, 6, 8, "Give the impeller 8 blades instead of 6. Same blade shape, equally spaced, and the blade that is now first (the one leaving the hub towards 330 degrees, measured from +X in the XY plane) stays where it is. Hub, bore and back plate do not change."),
    "enclosure": (enclosure, 2, 3, "Make the side walls 3 mm thick instead of 2 mm. The outside does not change, so the walls grow inwards; the inner corner rounds stay concentric with the outer ones. The step around the rim is always half the wall thickness wide and keeps its depth. The floor thickness, the four screw posts, the height and position of the two ribs and the side window stay as they are."),
    "gear": (gear, 20, 26, "Change the spur gear from 20 to 26 teeth, same module (2 mm), 20 degree pressure angle, no profile shift, addendum 1 module, dedendum 1.25 module, zero backlash. Below the base circle the flanks go straight in towards the root circle along a radius, with no root fillet. A tooth stays centred on +X. Face width, hub, bore and keyway do not change."),
    "elbow": (elbow, 90, 55, "Change the bend of the pipe from 90 to 55 degrees. The bend radius and the lengths of both straight legs stay the same, the round flange does not move, and the pipe keeps bending in the same plane and towards the same side. The square flange moves rigidly with the end of the pipe."),
    "profile": (profile, 2, 3.5, "This bent sheet metal profile will be made from 3.5 mm sheet instead of 2 mm. The outer envelope (60 x 40 x 90) and the width of the open slot on top do not change, so the sheet grows inwards. The inner bend radius stays 3 mm at all four bends, and the outer one follows (inner radius plus thickness). Holes and slots keep position and size."),
    "ribbed": (ribbed, 120, 200, "Make the bracket 200 mm long instead of 120 mm, growing towards +X. The rules of the design still apply: ribs of the same shape, the first and last flush with the two ends, equally spaced, with the fewest ribs that keep the centre distance between neighbours at 45 mm or less; and one counterbored hole midway between each pair of neighbouring ribs, on the same line as now."),
    "mould": (mould, 5, 9, "Increase the draft of the cavity walls and of the walls of the island inside it from 5 to 9 degrees. The cavity keeps its outline at the top face of the block, the island keeps its outline at its own top face, and all heights and depths stay. Corner rounds follow the wall as a constant offset of those outlines, so their radius changes along the height."),
    "shaft": (shaft, 25, 32, "The middle bearing seat of the shaft goes from 25 to 32 mm in diameter. Its length and axial position stay. The features on it follow the new surface: the fillet at the shoulder (R1.5), the 1 mm chamfer, the retaining ring groove (1 mm deep), and the keyway, whose floor stays 3.5 mm below the crown of the seat. Everything else is unchanged."),
    "vent": (vent, 8, 11, "Make the hexagonal holes of the vent 11 mm across flats instead of 8 mm, keeping the 1.5 mm web between neighbours, the orientation of the hexagons and one hole centred in the plate. As now, the pattern has every hexagon of the grid that lies wholly inside a centred window of 90 x 56 mm, and no others. The plate and corner holes do not change."),
    "drum": (drum, 8, 12, "Change the pitch of the rope groove from 8 to 12 mm. The groove starts at the same point, runs in the same direction and still covers 48 mm along the axis. Its section stays a circle of radius 2 mm centred on the surface of the drum and normal to the helix. Nothing else changes."),
}
