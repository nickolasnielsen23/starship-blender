"""Tank farm + horizontal-tank pit between the pad and the road. The buildings beside it are in buildings.py.

Positions come from one least-squares fit of the video (frames 300, 500, 700), the public-domain NOAA aerial
of early 2026 and three 4K aerials of November and December 2026. That fit puts the ground here about 1.4 m
above the launch pad (GRADE). The state shown is 12 December 2026."""

import math

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from kit import COL, Kit, V, unit


def vtank(K, x, y, top, r, z0=0.9, legs=True, gn=False, m="white"):
    K.mat(m).tank((x, y, z0), (x, y, top), r, 0.45, 32)
    K.mat("steelD")
    for z in np.arange(z0 + 3, top - 2, 3.05):
        K.lathe((x, y, z - 0.03), (x, y, z + 0.03), [(0, r + 0.015), (1, r + 0.015)], 32, False)
    if legs:
        for i in range(4):
            a = math.pi / 4 + i * math.pi / 2
            K.mat("concD").beam(
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), 0),
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), z0 + 1.2),
                0.3,
            )
    K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, 0.35))
    K.mat("steel").tube((x, y, top - 0.1), (x, y, top + 0.35), 0.22, 8)
    K.pipe([(x + r + 0.18, y, 0.8), (x + r + 0.18, y, top - 1.2), (x + 0.3, y, top + 0.25)], 0.09, 10)


def crate(K, c, d, z=0, m="white", yaw=0, ribs=True):
    T = K.T.copy()
    K.frame((c[0], c[1], z), yaw)
    K.mat(m).box((-d[0] / 2, -d[1] / 2, 0.12), (d[0] / 2, d[1] / 2, d[2]))
    K.mat("steelD")
    for x in (-d[0] / 2, d[0] / 2):
        for y in (-d[1] / 2, d[1] / 2):
            K.box((x - 0.08, y - 0.08, 0), (x + 0.08, y + 0.08, d[2] + 0.05))
    if ribs:
        K.mat(m)
        n = int(d[0] / 0.32)
        for i in range(n):
            x = -d[0] / 2 + 0.16 + (d[0] - 0.32) * i / max(1, n - 1)
            K.box((x - 0.07, -d[1] / 2 - 0.05, 0.25), (x + 0.07, d[1] / 2 + 0.05, d[2] - 0.15))
    K.T = T


def car(K, x, y, yaw, m="dark", truck=False, z=0.0):
    T = K.T.copy()
    K.frame((x, y, z), yaw)
    L = 5.6 if truck else 4.6
    prof = [
        (-L / 2, 0.45),
        (L / 2, 0.45),
        (L / 2, 1.0),
        (L / 2 - 1.2, 1.12),
        (L / 2 - 1.9, 1.75),
        (L / 2 - 3.2, 1.8),
    ] + ([(L / 2 - 3.5, 1.1), (-L / 2, 1.1)] if truck else [(-L / 2 + 0.4, 1.6), (-L / 2, 1.0)])
    K.mat(m).extr(prof, -0.92, 0.92, "y")
    K.mat("glass").extr(
        [(L / 2 - 1.25, 1.16), (L / 2 - 1.88, 1.7), (L / 2 - 3.1, 1.74), (L / 2 - 3.1, 1.16)],
        -0.94,
        0.94,
        "y",
    )
    K.mat("black")
    for a in (-L / 2 + 1, L / 2 - 1):
        for s in (-0.8, 0.8):
            K.tube((a, s - 0.12, 0.36), (a, s + 0.12, 0.36), 0.36, 12)
    K.T = T


GRADE = 1.4  # ground level of the farm above the launch pad (z = 0)
WALL_FOOT = 2.15, 1.87  # ground level along the south face of the blast wall, at its bend and its east end
TANK_R, TANK_Z = 1.65, 5.55  # horizontal tanks: radius, axis height
COL["bareF"] = (0.64, 0.61, 0.57)  # bare stainless pipe of the farm, bright under the weathering
COL["ribF1"], COL["ribF2"] = (0.56, 0.54, 0.51), (0.63, 0.61, 0.57)  # strips of the ribbed slab
COL["wallC"], COL["wallJoint"] = (
    (0.785, 0.765, 0.745),
    (0.40, 0.37, 0.34),
)  # blast wall: concrete, plate joints
COL["wallPlate"], COL["wallBand"] = (
    (0.655, 0.66, 0.665),
    (0.64, 0.625, 0.61),
)  # its cladding, the stained foot
HEADER_Z = 9.05  # weathered header pipes, straight above the tank crowns
HEADER_A = 8.5  # the same pipes over bank A, lower: about 1.1 m from the riser flange to the axis
RUN_Z = 2.4  # axis of the big pipes that run just above the ground
UP = V(0, 0, 1)


def flange(K, c, d, r, bolts=None, m="steel"):
    """Bolted flange pair on a pipe of radius r. c = centre, d = direction; bolts: by size if not given."""
    c, d = V(*c), unit(V(*d))
    K.mat(m)
    n = 24 if r > 0.15 else 12
    for s in (-1, 1):
        K.tube(c + d * s * 0.02, c + d * s * (0.05 + 0.2 * r), r * 1.38, n)
    if bolts is None:
        bolts = max(4, 4 * round(r * 10))
    if bolts:
        K.bolts(c, d, r * 1.2, bolts, 0.07 + 0.2 * r, min(0.05, 0.02 + 0.1 * r))


def blind(K, c, d, r, bolts=20, m="steel"):
    """Closed pipe end: flange pair and a thick cover plate. d points out of the pipe."""
    c, d = V(*c), unit(V(*d))
    flange(K, c, d, r, 0)
    t = 0.05 + 0.2 * r
    K.mat(m).tube(c + d * (t + 0.012), c + d * (t + 0.07), r * 1.36, 24)
    K.mat("steel")
    K.bolts(c + d * 0.045, d, r * 1.2, bolts, t + 0.06, min(0.05, 0.02 + 0.1 * r))


def weld(K, c, d, r, n=16):
    """Weld bead round a pipe or tank of radius r. c = centre, d = axis."""
    c, d = V(*c), unit(V(*d))
    K.tube(c - d * 0.014, c + d * 0.014, r + 0.009, n)


def hand_valve(K, c, d, r, m="red"):
    """Small gate valve: body, bonnet and handwheel; flanges on the larger sizes."""
    c, d = V(*c), unit(V(*d))
    n = 12 if r < 0.1 else 18
    K.mat("steel").lathe(
        c - d * 2.4 * r, c + d * 2.4 * r, [(0, r), (0.3, 1.6 * r), (0.7, 1.6 * r), (1, r)], n
    )
    if r >= 0.1:
        for s in (-2.4, 2.4):
            K.tube(c + d * (s * r - 0.02), c + d * (s * r + 0.02), 1.9 * r, n)
    K.beam(c, c + UP * 4.5 * r, 0.8 * r)
    hub = c + UP * 4.6 * r
    K.mat(m).tube(hub - UP * 0.25 * r, hub + UP * 0.25 * r, 0.45 * r, 8)
    a, b = V(1.8 * r, 0, 0), V(0, 1.8 * r, 0)
    turn = [k * math.pi / 6 for k in range(13)]
    K.pipe([hub + a * math.cos(w) + b * math.sin(w) for w in turn], 0.2 * r, 10)
    for s in (a, b):
        K.beam(hub - s, hub + s, 0.22 * r)


def ring(K, c, d, r, bolts, m="steel", t=0.035, rim=1.38):
    """One loose flange with its bolt heads. c = centre, d = axis, r = pipe radius."""
    c, d = V(*c), unit(V(*d))
    K.mat(m).tube(c - d * t, c + d * t, r * rim, 16)
    if bolts:
        K.bolts(c, d, r * (rim - 0.13), bolts, t * 1.8, 0.036)


def small_valve(K, c, d, r, m):
    """Small line valve: hexagonal body and an upright actuator with a coloured cap."""
    c, d = V(*c), unit(V(*d))
    K.mat("steel").tube(c - d * 0.07, c + d * 0.07, 1.9 * r, 10)
    side = unit(np.cross(d, UP)) if abs(d[2]) > 0.9 else UP
    if abs(d[2]) > 0.9:
        side = V(0, -1, 0)
    K.tube(c, c + side * 0.12, 0.022, 8)
    K.tube(c + side * 0.11, c + side * 0.25, 0.05, 10)
    K.mat(m).tube(c + side * 0.25, c + side * 0.29, 0.052, 10)


def actuated_valve(K, x, y, z, m, small=False):
    """Quarter-turn valve between bolted flanges on a black foot; its actuator lies along the pipe (+x).

    Sizes from the 25 November oblique: red actuators 2.35 m long, orange 2.05 m, the steel ones 1.15 m."""
    K.mat("steel").lathe(
        (x - 0.3, y, z), (x + 0.3, y, z), [(0, 0.24), (0.3, 0.33), (0.7, 0.33), (1, 0.24)], 12
    )
    for s in (-0.34, 0.34):
        flange(K, (x + s, y, z), (1, 0, 0), 0.22, 8)
    K.mat("black").beam((x, y, GRADE), (x, y, z - 0.3), 0.12, 0.2)
    K.beam((x, y - 0.2, z - 0.3), (x, y + 0.2, z - 0.3), 0.16, 0.08)
    K.mat("steelD").tube((x, y, z + 0.25), (x, y, z + 0.5), 0.09, 8)
    K.cbox((x, y, z + 0.42), (0.3, 0.26, 0.05))
    top = z + 0.74
    if small:
        K.mat(m).lathe(
            (x - 0.62, y, top), (x + 0.53, y, top), [(0, 0.18), (0.06, 0.26), (0.94, 0.26), (1, 0.18)], 14
        )
        K.mat("steelD")
        for s in (-0.3, 0.04):
            K.tube((x + s - 0.03, y, top), (x + s + 0.03, y, top), 0.28, 14)
        K.mat("steel").cbox((x + 0.04, y, top + 0.33), (0.18, 0.14, 0.16))
        for s in (-0.24, 0.24):
            K.pipe(
                [(x + 0.04, y, top + 0.35), (x + 0.2, y + s, top + 0.25), (x + 0.2, y + s, z + 0.3)], 0.015, 4
            )
        return
    k = 1.15 if m == "red" else 1.0
    r = 0.265 * k
    # spring can with a stepped end, yoke housing with the position box, air cylinder with tie rods
    can, a, b = x - 1.08 * k, x + 0.4 * k, x + 0.95 * k
    K.mat(m).lathe(
        (can, y, top), (x - 0.12, y, top), [(0, 0.13), (0.03, 0.17 * k), (0.97, 0.17 * k), (1, 0.2)], 14
    )
    K.cbox((x + 0.14 * k, y, top), (0.52 * k, 0.4 * k, 0.4 * k))
    K.lathe((a, y, top), (b, y, top), [(0, r), (0.85, r), (0.86, r * 0.9), (1, r * 0.84)], 8)
    K.mat("steelD")
    for u in (x - 0.1, a):
        K.tube((u - 0.025, y, top), (u + 0.025, y, top), r * 1.04, 8 if u == a else 14)
    for i in range(4):
        w = math.pi / 4 + i * math.pi / 2
        c, s = r * 1.03 * math.cos(w), r * 1.03 * math.sin(w)
        K.beam((a, y + c, top + s), (b - 0.06, y + c, top + s), 0.03)
    if m != "red":  # white label on the spring can
        K.mat("white").box((x - 0.85, y - 0.176, top - 0.06), (x - 0.45, y - 0.165, top + 0.07))
    K.mat("steel").cbox((x + 0.1, y, top + 0.29 * k), (0.24, 0.2, 0.2))
    K.mat("black").tube((x + 0.1, y, top + 0.39 * k), (x + 0.1, y, top + 0.39 * k + 0.07), 0.06, 8)
    for s, e in ((-0.2, b - 0.12), (0.2, a + 0.12)):
        K.mat("steel").pipe(
            [
                (x + 0.1, y + s * 0.5, top + 0.28 * k),
                (x + 0.12, y + s * 1.7, top + 0.24),
                (e, y + s * 1.7, top + 0.2),
                (e, y + s * 1.25, top + 0.12),
            ],
            0.016,
            4,
        )


def vent_branch(K, valve, stack, m):
    """One vent along local +x from a pipe at the origin: valve, then upright stack on a pad."""
    z = RUN_Z
    K.mat("pipeB").tube((0.2, 0, z), (stack, 0, z), 0.19, 12)
    K.tube((stack, 0, GRADE), (stack, 0, z + 0.55), 0.19, 14)
    K.tube((stack, 0, z + 0.38), (stack, 0, z + 0.44), 0.205, 14)
    K.mat("black").tube((stack, 0, z + 0.55), (stack, 0, z + 0.56), 0.15, 12)
    K.mat("concL").box((stack - 0.27, -0.25, GRADE), (stack + 0.27, 0.25, GRADE + 0.06))
    K.mat("steelD").box((stack - 0.24, -0.22, GRADE + 0.06), (stack + 0.24, 0.22, GRADE + 0.09))
    flange(K, (stack - 0.45, 0, z), (1, 0, 0), 0.19, 8)
    actuated_valve(K, valve, 0, z, m, m == "steel")


def air_line(K, x, y0, y1, n, supply=()):
    """Instrument-air line on posts beside a row of stacks; regulator and gauge at the north end.

    supply = points (x, y) from the gas bottle to that end."""
    z = GRADE + 0.5
    K.mat("steelD").pipe([(x, y0, z), (x, y1, z), (x - 0.35, y1, z - 0.3)], 0.028, 10)
    for i in range(n):
        y = y0 + (y1 - y0) * (i + 0.5) / n
        K.beam((x, y, GRADE), (x, y, z), 0.05)
        K.mat("steel").tube((x, y - 0.05, z), (x, y + 0.05, z), 0.045, 10)
        K.mat("steelD")
    if supply:
        K.pipe([*((*q, z) for q in supply), (x, y0, z)], 0.028, 10)
    small_valve(K, (x, y0 - 0.15, z), (0, 1, 0), 0.045, "steelD")
    K.mat("steel").tube((x, y0, z), (x, y0, z + 0.35), 0.03, 10)
    K.tube((x - 0.03, y0, z + 0.42), (x + 0.03, y0, z + 0.42), 0.075, 10)
    K.tube((x, y0 - 0.12, z + 0.2), (x, y0 + 0.12, z + 0.2), 0.04, 10)


def valve_skid(K, start, yaw, branches, pitch, end, stack=2.45, first=1.6, valve=1.0, supply=()):
    """Row of vent branches on a big pipe: valve with actuator, then an open upright stack.

    The pipe starts at `start` and runs along local -y for `end` metres; branches point to local +x."""
    K.frame((*start, 0), yaw)
    z = RUN_Z
    K.mat("pipeB").tube((0, 0, z), (0, -end, z), 0.36, 16)
    flange(K, (0, -0.35, z), (0, 1, 0), 0.36, 20)
    ys = [-first - pitch * i for i in range(len(branches))]
    T = K.T.copy()
    for y, m in zip(ys, branches):
        K.T = T @ np.array([[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        vent_branch(K, valve, stack, m)
    K.T = T
    K.mat("steelD")
    x0, x1, y0, y1 = -0.55, stack + 0.35, ys[-1] - 0.5, ys[0] + 0.5
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        K.beam((*a, GRADE + 0.05), (*b, GRADE + 0.05), 0.1)
    for y in (ys[0] + 0.55, -end + 0.45):
        K.beam((0, y, GRADE), (0, y, z - 0.3), 0.3, 0.5)
    air_line(K, x1 + 0.12, y1 + 0.35, y0 - 0.1, 2 * len(branches), supply)
    K.frame()


def bottle(K, x, y, h, r=0.38):
    """Slate grey upright gas bottle on a skirt, with a dark top ring, its small valve and tubing."""
    K.mat("steelD").tank((x, y, GRADE + 0.25), (x, y, GRADE + h), r, 0.7, 20)
    K.mat("black").tube((x, y, GRADE + h - 0.3), (x, y, GRADE + h - 0.25), r * 1.01, 20)
    K.mat("steelD").tube((x, y, GRADE), (x, y, GRADE + 0.45), r * 0.8, 14)
    K.tube((x, y, GRADE), (x, y, GRADE + 0.04), r * 1.05, 14)
    K.mat("steel").tube((x, y, GRADE + h - 0.05), (x, y, GRADE + h + 0.2), 0.05, 10)
    K.pipe([(x, y, GRADE + h + 0.15), (x + 0.55, y, GRADE + h + 0.15), (x + 0.55, y, GRADE + 0.4)], 0.025, 8)
    small_valve(K, (x + 0.55, y, GRADE + 1.1), (0, 0, 1), 0.035, "steelD")
    K.mat("black").beam((x + 0.62, y, GRADE), (x + 0.62, y, GRADE + 1.5), 0.05)


def cabinet(K, x, y, yaw, d, m="black", fittings=False):
    """Control cabinet with a light cap and a door line; fittings = tubing panel on its east side."""
    K.frame((x, y, GRADE), yaw)
    K.mat(m).box((-d[0] / 2, -d[1] / 2, 0.1), (d[0] / 2, d[1] / 2, d[2]))
    K.mat("grey").box(
        (-d[0] / 2 - 0.04, -d[1] / 2 - 0.04, d[2]), (d[0] / 2 + 0.04, d[1] / 2 + 0.04, d[2] + 0.04)
    )
    K.mat("black").tube((-0.05, 0.0, d[2] + 0.04), (-0.05, 0.0, d[2] + 0.05), 0.08, 8)
    K.mat("steelD").box((-0.02, -d[1] / 2 - 0.02, 0.15), (0.02, -d[1] / 2, d[2] - 0.05))
    if fittings:
        u = d[0] / 2 + 0.1
        for i, c in enumerate(("blue", "steelD", "blue", "steelD")):
            v = -0.24 + 0.16 * i
            K.mat("steel").pipe(
                [(u - 0.1, v, d[2] - 0.2), (u, v, d[2] - 0.2), (u, v, 0.25), (u + 0.2, v, 0.12)], 0.018, 5
            )
            small_valve(K, (u, v, d[2] - 0.5 - 0.12 * (i % 2)), (0, 0, 1), 0.03, c)
    K.frame()


def eye_plate(K, c, d, half, h, m="white"):
    """Lifting lug: upright plate with sloping sides, round head and eye. c = foot, d = along the plate."""
    c, d = V(*c), unit(V(*d))
    n = V(-d[1], d[0], 0) * 0.02
    q = h * 0.42
    top = c + UP * (h - q)
    K.mat(m).hexa(
        [
            c + n * i + d * j * w + UP * z
            for z, w in ((-0.12, half), (h - q, q * 1.02))
            for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
    )
    K.lathe(top - n * 1.15, top + n * 1.15, [(0, 0.055), (0, q), (1, q), (1, 0.055), (0, 0.055)], 20, False)
    K.mat("dark").tube(top - n * 0.9, top + n * 0.9, 0.056, 12)


def saddle(K, c, a, d, last):
    """Tank saddle: white web and end plates on a black steel frame.

    One frame carries a whole bank: a cap beam that runs on to the next tank, with one column under the west
    end of every saddle. Shape from the north saddle of the first tank (7, 13 December and 25 November); the
    others, and the column at the east end (last), are taken as equal."""
    low, plinth = TANK_Z - TANK_R, GRADE + 2.0
    K.mat("white").hexa(
        [
            c + a * i * w - d * j * 0.03 + UP * z
            for z, w in ((plinth, 1.12), (low + 0.75, 1.24))
            for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
    )
    for i in (-1, 1):  # end plates, square to the web, leaning out with it
        foot, head = c + a * i * 1.12 + UP * plinth, c + a * i * 1.27 + UP * (low + 0.85)
        K.beam(foot, head, 0.42, 0.04, up=a)
    for i in (-0.55, 0, 0.55):
        K.beam(c + a * i + UP * plinth, c + a * i + UP * (low + 0.25), 0.04, 0.4)
    K.beam(c - a * 1.3 + UP * (plinth - 0.025), c + a * 1.3 + UP * (plinth - 0.025), 0.54, 0.05)
    K.mat("black")
    z = plinth - 0.35
    K.ibeam(c - a * (1.5 if last else 2.35) + UP * z, c + a * 1.45 + UP * z, 0.42, 0.6)
    for i in (1.05, -1.05) if last else (1.05,):
        q = c + a * i
        K.mat("black").beam(q + UP * (GRADE + 0.04), q + UP * (z - 0.34), 0.45, 0.45)
        for s in (-1, 1):  # knee plates and web stiffeners at the column
            K.beam(q + a * s * 0.2 + UP * (z - 0.72), q + a * s * 0.5 + UP * (z - 0.34), 0.3, 0.05)
            K.beam(q + a * s * 0.2 + UP * (z - 0.25), q + a * s * 0.2 + UP * (z + 0.25), 0.03, 0.4)
        K.beam(q - d * 0.45 + UP * (GRADE + 0.025), q + d * 0.45 + UP * (GRADE + 0.025), 1.1, 0.05)
        for u in (-0.42, 0.42):
            for v in (-0.34, 0.34):
                p = q + a * u + d * v
                K.tube(p + UP * (GRADE + 0.04), p + UP * (GRADE + 0.12), 0.024, 6)
        K.mat("steelD").beam(q - d * 0.5 + UP * (z - 0.32), q + d * 0.4 + UP * (z - 0.32), 0.95, 0.04)


def horizontal_tank(
    K,
    cap,
    tee,
    south,
    north,
    stubs,
    saddles,
    clamps,
    wraps=(),
    side=False,
    h=HEADER_Z,
    lugs=(5.65,),
    shades=(),
    last=False,
):
    """One tank and its header pipe. cap/tee = south/north end of the header, h = height of its axis.

    From aerials of 17 and 25 November and 5, 7 and 13 December.
    south/north = how far the tank runs past those ends; stubs and clamps = distances of the risers
    and of the bolted joints from the tee; saddles = south and north saddle, from the ends;
    wraps = the risers whose tee is wrapped in weathered tape; side = capped nozzle beside the south end;
    lugs = the pairs of lifting lugs, from the tee; shades = colours of the header between its joints."""
    d = unit(tee - cap)
    a = V(-d[1], d[0], 0)
    p, q = cap - d * south + UP * TANK_Z, tee + d * north + UP * TANK_Z
    long, run = np.linalg.norm(q - p), np.linalg.norm(tee - cap)
    K.mat("white").tank(p, q, TANK_R, 0.55, 40)
    for t in np.arange(0.92, long - 0.8, (long - 1.84) / round((long - 1.84) / 2.2)):  # seams of the shell
        weld(K, p + d * t, d, TANK_R - 0.005, 40)
    for t in (saddles[0], long - saddles[1]):
        c = p + d * t
        c[2] = 0
        saddle(K, c, a, d, last)

    top = UP * h
    r = 0.34
    ends = (0, *clamps, run) if shades else (0, run)
    names = ("taupe", *shades) if shades else ("taupe",)
    for s, t, m in zip(ends, ends[1:], names):
        K.mat(m).tube(tee + top - d * t, tee + top - d * s, r, 20)
    blind(K, cap + top, -d, r, m="alu" if shades else "taupe")

    for t in clamps:
        flange(K, tee + top - d * t, d, r, 20)
    crown = TANK_Z + TANK_R
    for t in stubs:
        c = tee - d * t
        m = names[sum(t > s for s in clamps)] if shades else "taupe"
        K.mat(m)
        K.lathe(c + top - d * 0.45, c + top + d * 0.45, [(0, r + 0.02), (1, r + 0.02)], 20)  # welded tee
        for s in (-0.46, 0.46):
            weld(K, c + top + d * s, d, r + 0.014)
        if t in wraps:
            K.mat("asphalt").tube(c + top - d * 0.4, c + top + d * 0.42, r + 0.035, 20)
            K.mat("steelD")
            for s, w in ((-0.41, 0.03), (-0.16, 0.012), (0.1, 0.012), (0.4, 0.03)):  # tape edges
                K.tube(c + top + d * s, c + top + d * (s + w), r + 0.042, 20)
            K.mat(m)
        K.lathe(  # the branch narrows from the header to the tank nozzle
            c + UP * (crown + 0.05),
            c + top,
            [(0, 0.17), (0.3, 0.17), (0.5, 0.26), (1, 0.26)]
            if shades
            else [(0, 0.17), (0.42, 0.17), (0.62, 0.27), (1, 0.27)],
            16,
            False,
        )
        flange(K, c + UP * (crown + 0.2), UP, 0.19, m=m)
        K.mat("white").tube(c + UP * (crown - 0.06), c + UP * (crown + 0.09), 0.3, 20)
    if side:
        c = cap + top + d * 0.3
        K.mat("taupe").tube(c, c + a * 0.52, 0.2, 14)
        K.lathe(c + a * 0.5, c + a * 0.62, [(0, 0.225), (0.5, 0.215), (1, 0.1)], 14)
    for t in lugs:  # lifting lugs in pairs, one on each side of the header
        for s in (-0.64, 0.64):
            c = tee - d * t + a * s + UP * (TANK_Z + math.sqrt(TANK_R**2 - s**2))
            eye_plate(K, c, d, 0.33, 0.42)
    if side:  # flanged nozzle near the south head, on bank B only
        c = cap - d * (south - 2.3) + UP * (crown - 0.05)
        K.mat("white").tube(c, c + UP * 0.3, 0.09, 16)
        K.mat("bareF").tube(c + UP * 0.29, c + UP * 0.325, 0.17, 20)
        K.tube(c + UP * 0.332, c + UP * 0.37, 0.17, 20)
        K.bolts(c + UP * 0.33, UP, 0.135, 8, 0.065, 0.022)


def crown_line(K):
    """Thin gas line over the north crowns of bank A, from aerials of 7 and 13 December.

    It starts at the closed west end of the manifold, runs north along the first tank and then east over a
    flanged nozzle on every tank; from the last nozzle a loop leads up, across and down to the ground. The
    valves beside the first nozzle are only seen small; their arrangement is a guess."""
    z, crown = 7.75, TANK_Z + TANK_R
    first, step = V(12.34, 99.97, 0), V(3.685, 0.703, 0)
    e = unit(step)
    s = V(e[1], -e[0], 0)  # to the south
    last = first + step * 4
    west, corner = V(11.21, 99.75, z), V(11.86, 96.02, z)
    up = V(11.86, 96.02, 8.32)
    K.mat("taupeG").pipe(
        [up + e * 0.2, up, corner, west, first + UP * z, last + e * 0.12 + UP * z], 0.05, 14, 2
    )
    flange(K, up + e * 0.16, e, 0.05, 4)
    flange(K, corner * 0.35 + west * 0.65, west - corner, 0.05, 4)
    for k in range(5):
        c = first + step * k
        K.mat("white").tube(c + UP * (crown - 0.06), c + UP * (crown + 0.1), 0.13, 18)
        flange(K, c + UP * (crown + 0.19), UP, 0.09, 6)
        K.mat("steel").tube(c + UP * (crown + 0.3), c + UP * z, 0.05, 12)
        for t in (-0.16, 0.16):
            ring(K, c + e * t + UP * z, e, 0.055, 4, t=0.02, rim=1.7)
        if k in (1, 2, 3):  # low blind cover south of the nozzle
            c = c + s * 0.58
            K.mat("steelD").lathe(
                c + UP * (crown - 0.05),
                c + UP * (crown + 0.1),
                [(0, 0.11), (0.5, 0.11), (0.5, 0.16), (1, 0.16)],
                20,
            )
    c = first + s * 0.42 + e * 0.05  # relief valve on its own nozzle beside the first one
    K.mat("white").tube(c + UP * (crown - 0.06), c + UP * (crown + 0.08), 0.13, 18)
    flange(K, c + UP * (crown + 0.17), UP, 0.09, 6)
    K.mat("steelD").lathe(
        c + UP * (crown + 0.25),
        c + UP * (crown + 0.75),
        [(0, 0.06), (0.2, 0.1), (0.45, 0.1), (0.55, 0.05), (1, 0.05)],
        16,
    )
    K.mat("steel").pipe([c + UP * (crown + 0.42), c - e * 0.5 + UP * (crown + 0.42)], 0.045, 12)
    hand_valve(K, c - e * 0.34 + UP * (crown + 0.42), e, 0.045, "steelD")
    eye_plate(K, first + s * 0.95 + UP * (crown - 0.03), e, 0.2, 0.3)
    a = last + e * 0.12 + UP * z
    b = V(29.3, 103.25, 0)
    K.mat("taupeG").pipe([a, a + UP * 1.6, b + UP * (z + 1.6), b + UP * GRADE], 0.06, 14, 2)
    q = b + V(0.19, 0.05, 0)
    K.mat("black").beam(q + UP * GRADE, q + UP * 5.2, 0.16)  # post beside its long drop
    for h in (2.6, 3.8, 5.0):
        K.beam(b + UP * h - e * 0.08, q + UP * h, 0.1, 0.05)


def head_lines(K, caps, tees):
    """Thin lines on the south crowns of bank B, from the aerial of 5 December (about 0.2 m).

    Two separate vapour lines, each over three tanks; the drains from the end covers of the second and fifth
    header, each over a black drip tray; a hose on the third tank; a blanked nozzle on the fifth head."""
    d = unit(tees[0] - caps[0])
    crown = TANK_Z + TANK_R

    def nozzle(p):
        K.mat("white").tube(p + UP * (crown - 0.08), p + UP * (crown + 0.04), 0.2, 16)
        ring(K, p + UP * (crown + 0.12), UP, 0.09, 8, "steel", 0.03, 1.7)
        ring(K, p + UP * (crown + 0.2), UP, 0.09, 0, "steel", 0.03, 1.7)
        K.mat("pipeB").tube(p + UP * crown, p + UP * 8.0, 0.075, 14)

    def cap_end(q, n):
        ring(K, q, n, 0.09, 0, "steel", 0.03, 1.6)
        ring(K, q + n * 0.07, n, 0.09, 6, "steel", 0.03, 1.6)

    a, b, c = V(43.95, 78.45, 0), V(47.55, 79.2, 0), V(51.45, 80.02, 0)  # first line and its nozzles
    e = unit(c - a)
    K.mat("pipeB").tube(a - e * 0.3 + UP * 8, c + e * 0.3 + UP * 8, 0.085, 14)
    for p in (a, b, c):
        nozzle(p)
    cap_end(a - e * 0.3 + UP * 8, -e)
    cap_end(c + e * 0.3 + UP * 8, e)
    flange(K, b + e * 0.5 + UP * 8, e, 0.085, 8)
    flange(K, b - e * 0.35 + UP * 8, e, 0.085, 8)
    # second line: its ends turn north to the nozzles of the fourth and sixth tank
    a, b, c = V(55.23, 79.55, 0), V(59.23, 80.42, 0), V(63.1, 81.3, 0)
    e = unit(c - a)
    for p, q in ((a, V(55.23, 80.88, 0)), (c - e * 0.15, V(62.86, 81.98, 0))):
        nozzle(q)
        K.mat("pipeB").pipe([p + UP * 8, q + UP * 8, q + UP * 7.6], 0.075, 14, 2)
    nozzle(b)
    K.mat("pipeB").tube(a - e * 0.12 + UP * 8, c + UP * 8, 0.085, 14)
    cap_end(a - e * 0.12 + UP * 8, -e)
    cap_end(c + UP * 8, e)
    flange(K, b + e * 0.45 + UP * 8, e, 0.085, 8)
    flange(K, b - e * 0.35 + UP * 8, e, 0.085, 8)
    for k, end in ((1, V(47.6, 79.21, 8.0)), (4, V(59.25, 80.42, 8.0))):
        c = caps[k]
        path = [c - d * t + UP * z for t, z in ((0.15, HEADER_Z), (0.72, HEADER_Z), (0.85, 8.1), (1.1, 8.02))]
        K.mat("pipeB").pipe([*path, end], 0.085, 14, 1.8)
        flange(K, c - d * 0.3 + UP * HEADER_Z, d, 0.085, 8)
        flange(K, c - d * 1.35 + UP * 8.0, d, 0.085, 8)
        a = V(-d[1], d[0], 0)  # tray on the crown under the end cover
        p, q = c + d * 0.7 + UP * (crown + 0.08), c - d * 0.95 + UP * (crown + 0.08)
        K.mat("dark").beam(p, q, 0.46, 0.03)
        for w in (-0.23, 0.23):
            K.beam(p + a * w + UP * 0.05, q + a * w + UP * 0.05, 0.03, 0.12)
        for t in (p, q):
            K.beam(t - a * 0.23 + UP * 0.05, t + a * 0.23 + UP * 0.05, 0.03, 0.12)
    K.mat("black").pipe(  # hose from a riser down the west flank of the third tank
        [
            (49.95, 88.2, 7.4),
            (49.75, 88.05, 7.27),
            (49.2, 87.75, 7.05),
            (48.65, 87.4, 6.55),
            (48.38, 87.25, 5.5),
        ],
        0.035,
        10,
        6,
    )
    c = caps[4] - d * 7.05 + V(0.53, 0.1, TANK_Z - 0.55)
    K.mat("white").tube(c, c - d * 0.32, 0.2, 18)
    blind(K, c - d * 0.36, -d, 0.2, 12)


def pit(K):
    """5 + 6 horizontal tanks with their header pipes, manifolds, white return pipes and vent-valve skids."""
    caps = [V(17.80 + 3.70 * k, 69.0 + 0.72 * k, 0) for k in range(5)]
    tees = [V(12.95 + 3.74 * k, 96.3 + 0.69 * k, 0) for k in range(5)]
    for k, (c, t) in enumerate(zip(caps, tees)):
        mid = 14.3 if k == 0 else 14.1
        horizontal_tank(
            K,
            c,
            t,
            6.3,
            5.9,
            (1.02, mid, 26.97),
            (7.9, 6.3),
            (0.42, 8.28, 19.85),
            h=HEADER_A,
            lugs=(9.55, 18.85),
            shades=("taupeB" if k % 2 else "taupeG", "taupeG", "taupeG"),
            last=k == 4,
        )
    west = tees
    # wide bottom outlet of the first tank with a bolted cover to the west (17, 25 November and 13 December)
    side = unit(V(-0.985, -0.173, 0))
    c = V(13.95, 79.62, 3.5)
    K.mat("white").pipe([c - side * 1.75 + UP * 0.75, c - side * 1.75, c], 0.66, 32, 1.0)
    blind(K, c, side, 0.66, 36, "white")
    caps = [V(43.48 + 3.766 * k, 80.87 + 0.816 * k, 0) for k in range(6)]
    tees = [V(40.47 + 3.772 * k, 97.05 + 0.802 * k, 0) for k in range(6)]
    for k, (c, t) in enumerate(zip(caps, tees)):
        stubs = (1.0, 5.0, 10.4, 15.6) if k < 4 else (2.6, 5.2, 10.5, 15.7)
        wraps = stubs[2:] if k < 2 else ()
        horizontal_tank(
            K, c, t, 7.2, 2.85, stubs, (5.1, 3.2), (0.6 if k < 5 else 1.8,), wraps, True, last=k == 5
        )
    head_lines(K, caps, tees)
    # north manifolds: bank A drops to the skid between the banks, B1-B3 to a low pipe beside it,
    # B4-B6 to the east skid. clamps = bolted joints, as distances from the closed end
    for end, drop, foot, tap, clamps, h in (
        ((12.2, 96.16), (30.89, 99.63), RUN_Z, west, (3.87, 18.2), HEADER_A),
        ((48.6, 98.8), (37.05, 96.35), RUN_Z, tees[:3], (3.85, 8.9), HEADER_Z),
        ((51.24, 99.34), (62.55, 101.74), RUN_Z, tees[3:], (9.75,), HEADER_Z),
    ):
        e, g = V(*end, h), V(*drop, h)
        d = unit(g - e)
        K.mat("taupe").pipe([e, g, V(*drop, foot + 0.6 if tap is west else foot - 0.36)], 0.36, 16, 3)
        if tap is west:  # elbow into the pipe of the skid, which starts a little further south
            K.pipe([V(*drop, foot + 0.62), V(*drop, foot), (30.99, 99.0, foot)], 0.36, 16, 1.5)
        for c, n in ((g - d * 1.1, d), (g - d * 2.9, d), (g - UP * 1.1, UP), (g - UP * 3.1, UP)):
            weld(K, c, n, 0.36)
        blind(K, e, -d, 0.36)
        for t in clamps:
            flange(K, e + d * t, d, 0.36, 20)
        flange(K, V(*drop, foot + 0.75), UP, 0.36, 20)
        K.mat("steelD").beam(V(*drop, GRADE), V(*drop, foot - 0.3), 0.4)
        for t in tap:
            K.mat("taupe").tube(t + UP * h - d * 0.5, t + UP * h + d * 0.5, 0.39, 14)
    crown_line(K)
    white_returns(K)
    return_valves(K)
    sumps(K)
    # vent skids: actuated valves in front of open stacks, on the ends of the three down pipes
    colours = ("red", "steel", "orange", "orange")
    valve_skid(K, (30.99, 99.0), 9.6, colours, 0.82, 4.95, first=1.75, supply=((1.2, 1.1), (1.5, 0.6)))
    blind(K, (31.82, 94.1, RUN_Z), (0.166, -0.986, 0), 0.36)
    valve_skid(K, (62.55, 101.74), 11.9, ("red", "steel", "red", "orange"), 0.88, 4.3, first=1.05)
    # third skid lies east-west: two valves on its west end, three beyond the flange
    K.frame((38.1, 91.25, 0), 12.2)
    K.mat("pipeB").pipe([(-0.0, 4.9, RUN_Z), (0, 0, RUN_Z), (-3.6, 0, RUN_Z)], 0.36, 16)
    K.lathe((-3.6, 0, RUN_Z), (-4.05, 0, RUN_Z), [(0, 0.36), (0.2, 0.36), (0.9, 0.21), (1, 0.21)], 16)
    K.tube((-4.0, 0, RUN_Z), (-7.0, 0, RUN_Z), 0.21, 14)
    flange(K, (-4.15, 0, RUN_Z), (1, 0, 0), 0.21, 12)
    flange(K, (-3.5, 0, RUN_Z), (1, 0, 0), 0.36, 20)
    flange(K, (0, 2.0, RUN_Z), (0, 1, 0), 0.36, 20)
    blind(K, (-7.0, 0, RUN_Z), (-1, 0, 0), 0.21, 12)
    K.mat("steelD")
    for x, top in ((-6.7, 0.18), (-5.55, 0.18), (-3.1, 0.3), (-0.6, 0.3)):
        K.beam((x, 0, GRADE), (x, 0, RUN_Z - top), 0.5, 0.3)
    T = K.T.copy()
    for x, m, valve, stack in (
        (-6.2, "red", 0.4, 1.75),
        (-4.95, "red", 0.4, 1.75),
        (-3.0, "steel", 1.35, 2.75),
        (-2.25, "orange", 1.35, 2.75),
        (-1.5, "red", 1.35, 2.75),
    ):
        K.T = T @ np.array([[0, -1, 0, x], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        vent_branch(K, valve, stack, m)
    K.frame()
    # low feeds from the skids up into the belly of the nearest tank
    for path in (
        [(37.8, 94.2), (41.15, 94.95)],
        [(63.44, 97.5), (63.65, 96.3), (60.3, 95.55)],
    ):
        path = [(*p, RUN_Z) for p in path]
        K.mat("pipeB").pipe([*path, (*path[-1][:2], TANK_Z - TANK_R + 0.15)], 0.34, 14)
        flange(K, (*path[-1][:2], TANK_Z - TANK_R - 0.25), UP, 0.34, 20)
        a, b, c = V(*path[0]), V(*path[1]), V(*path[-2]) * 0.55 + V(*path[-1]) * 0.45
        flange(K, a + unit(b - a) * 0.25, b - a, 0.34, 20)
        K.mat("black").beam((*c[:2], GRADE), (*c[:2], RUN_Z - 0.3), 0.3, 0.16)  # pipe shoe
    bottle(K, 31.7, 100.15, 2.7)
    bottle(K, 33.75, 91.85, 2.55)
    bottle(K, 63.2, 102.75, 2.3)
    bottle(K, 38.85, 108.8, 2.2)
    cabinet(K, 30.0, 97.7, 11, (0.8, 0.7, 1.45))
    cabinet(K, 62.0, 100.1, 11, (0.8, 0.7, 1.45), fittings=True)
    # small lines on posts along the last tank of bank A, and a lamp post
    feet = [V(31.6, 83.0, 0), V(30.84, 89.82, 0), V(30.27, 92.95, 0), V(29.78, 95.47, 0)]
    lines = ((-0.38, 0.085), (-0.14, 0.03), (0.08, 0.045), (0.3, 0.03))
    for k, p in enumerate(feet):
        K.mat("black").beam(p + UP * GRADE, p + UP * 3.9, 0.14)
        K.beam(p + V(-0.55, -0.11, 3.82), p + V(0.5, 0.1, 3.82), 0.13)
        for s, r in lines:  # pipe clamps
            K.beam(p + V(s, s * 0.2 - 0.04, 3.9 + r), p + V(s, s * 0.2 + 0.04, 3.9 + r), 2.6 * r, 2.4 * r)
        K.mat("steel").cbox((p[0], p[1], GRADE + 0.045), (0.42, 0.42, 0.03))
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            K.tube(p + V(0.15 * x, 0.15 * y, GRADE + 0.05), p + V(0.15 * x, 0.15 * y, GRADE + 0.12), 0.022, 6)
        if k in (1, 2):  # junction box on the arm, with a tube down the post
            K.mat("black").cbox((p[0] + 0.42, p[1] + 0.02, 3.98), (0.3, 0.22, 0.2))
            q = p + V(0.3, 0.12, 0)
            K.mat("steel")
            K.pipe([q + UP * 3.9, q + UP * (GRADE + 0.25), q + V(0.25, 0.1, GRADE + 0.04)], 0.02, 8)
    for s, r in lines:
        K.mat("pipeB").pipe([p + V(s, s * 0.2, 3.9 + r) for p in feet], r, 12)
    for i in range(4):  # tubes that drop from these lines and run along the ground to the control cabinet
        x, y = 29.72 + 0.09 * i, 95.75 + 0.11 * i
        path = [(x, y - 0.25, 3.93), (x, y, 3.8), (x, y, GRADE + 0.25), (x + 0.03, 97.3, GRADE + 0.25)]
        K.mat("steel").pipe(path, 0.028, 8)
    K.mat("black").beam((36.28, 96.01, GRADE), (36.28, 96.01, 4.6), 0.16)
    K.cbox((36.15, 96.0, 4.7), (0.6, 0.35, 0.25))


def sumps(K):
    """Row of narrow concrete covers between the banks, the sump west of the east vent skid, and the small
    lines on the ground between them.

    The covers are pale with dark joints about every half metre on aerials of 7 and 13 December, where most
    of them lie in shade; how many there are is a guess. The other points on the ground come from the 25
    November oblique; the parts hidden by the tanks and white pipes are extrapolated."""
    g = GRADE
    K.mat("pad").prism([(30.0, 89.0), (30.9, 84.2), (39.3, 86.2), (38.6, 90.95)], g - 0.05, g + 0.03)
    n0, n1, s0, s1 = V(30.0, 89.0, 0), V(38.6, 90.95, 0), V(30.9, 84.2, 0), V(39.3, 86.2, 0)
    for i in range(16):  # narrow concrete covers side by side, each a little different in colour
        p, q, r, t = (
            a + (b - a) * w for w in ((i + 0.03) / 16, (i + 0.97) / 16) for a, b in ((s0, s1), (n0, n1))
        )
        shade = 0.62 + 0.13 * math.sin(2.4 * i + 0.6) + 0.08 * math.sin(5.1 * i)
        v, tone = [], []
        for j in range(13):
            w = j / 12
            for k, c in enumerate((p + (q - p) * w, r + (t - r) * w)):
                v.append(c + UP * (g + 0.045))
                stain = 0.05 * math.sin(3.1 * w * (1 + i % 3) + 1.7 * i + 0.8 * k)
                tone.append(float(np.clip(shade + stain - (0.12 if j in (0, 12) else 0), 0, 1)))
        faces = [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(12)]
        K.mat("slabT").add(v, faces, tone)
        for c, d in ((p, q), (r, t)):  # sides in the joints
            rim = [c + UP * (g - 0.02), d + UP * (g - 0.02), d + UP * (g + 0.045), c + UP * (g + 0.045)]
            K.add(rim, [(0, 1, 2, 3) if c is p else (3, 2, 1, 0)], [0.1] * 4)
    K.mat("asphalt").slab([v + UP * (g + 0.036) for v in (s0, s1, n1, n0)], 0.02)  # dark joints
    for a, b in (((29.95, 89.04), (38.6, 91.0)), ((30.9, 84.1), (39.3, 86.1))):  # steel edge channels
        a, b = V(*a, g + 0.05), V(*b, g + 0.05)
        n = V(0.22, -0.975, 0)
        for o, m, w in ((-0.1, "steelD", 0.05), (0, "concD", 0.14), (0.1, "steelD", 0.05)):
            K.mat(m).beam(a + n * o, b + n * o, w, 0.06 if m == "concD" else 0.09)
    K.mat("concL").beam((29.95, 89.04, g + 0.05), (30.9, 84.1, g + 0.05), 0.1, 0.1)
    # wet sump: dark floor in a low kerb, two dividing pipes and a yellow hose
    rim = [(57.2, 96.15), (62.47, 97.4), (62.15, 99.3), (61.35, 99.15), (60.95, 100.95), (56.4, 99.95)]
    K.mat("asphalt").prism(rim, g - 0.05, g + 0.03)
    K.mat("concL")
    for a, b in zip(rim, rim[1:] + rim[:1]):
        K.beam((*a, g + 0.06), (*b, g + 0.06), 0.12, 0.14)
    K.mat("white").pipe([(59.62, 98.86, g + 0.1), (60.75, 99.15, g + 0.1), (60.45, 100.7, g + 0.1)], 0.04, 10)
    K.tube((61.65, 97.51, g + 0.1), (60.95, 100.4, g + 0.1), 0.05, 10)
    K.mat("yellow").pipe(
        [(59.93, 100.47, g + 0.06), (60.47, 99.46, g + 0.17), (60.6, 98.8, g + 0.06), (61.3, 97.6, g + 0.06)],
        0.025,
        5,
    )
    # four lines along the ground: two turn north and rise in a hairpin to a nozzle on the flank of the white
    # pipe, two turn south onto low stands beside the third white pipe
    z, low = g + 0.16, g + 0.4
    for k, x in enumerate((38.06, 38.22, 38.17, 37.92)):
        y = 82.55 - 0.27 * k
        path = [(31.2, y - 1.6, z), (35.1, y - 0.72, z), (x, y - 0.03, z)]
        if k < 2:
            north, top = 84.09 + 0.5 * k, 4.15 + 0.05 * k
            path += [(x, north, z), (x, north, top), (37.78, 84.12, top + 0.12)]
        else:
            path += [(x, 81.35, low), (x + 0.49, 78.4, low), (x + 0.98, 75.5, low), (x + 1.0, 75.4, g)]
        K.mat("bareF").pipe(path, 0.055, 12)
    K.mat("steel").tube((37.82, 84.14, 4.3), (37.55, 84.05, 4.3), 0.13, 10)
    K.mat("black").beam((38.03, 84.02, 2.15), (38.17, 84.66, 2.15), 0.06)
    K.cbox((37.6, 83.55, g + 0.12), (0.5, 0.16, 0.2))
    for x, y in ((38.21, 80.26), (38.95, 76.1)):
        K.mat("black").beam((x - 0.35, y, g + 0.3), (x + 0.35, y + 0.08, g + 0.3), 0.1)
        for s in (-0.3, 0.3):
            K.beam((x + s, y, g), (x + s, y, g + 0.3), 0.08)
    hand_valve(K, (38.24, 80.92, low), (-0.16, 1, 0), 0.075)
    for x, y in ((38.24, 80.92), (37.99, 80.92)):
        for s in (-0.3, 0.3):
            flange(K, (x - 0.16 * s, y + s, low), (-0.16, 1, 0), 0.055)
    # two lines on posts that cross under the arches, from below bank B to below bank A (5 December; their
    # height is an estimate)
    for a, b in ((V(43.6, 77.65, 0), V(32.8, 76.0, 0)), (V(38.4, 75.55, 0), V(32.9, 74.65, 0))):
        K.mat("bareF").tube(a + UP * (g + 1.6), b + UP * (g + 1.6), 0.06, 14)
        for t in (0.06, 0.36, 0.7) if a[0] > 40 else (0.05, 0.6):
            p = a + (b - a) * t
            K.mat("black").beam(p + UP * g, p + UP * (g + 1.5), 0.1)
            K.beam(p + V(0.05, -0.3, g + 1.5), p + V(-0.05, 0.3, g + 1.5), 0.08)
            K.mat("steelD").cbox(p + UP * (g + 0.012), (0.25, 0.25, 0.024))
    # end of the small lines at the corner of the slab: post with a cross-arm, two drops into the ground
    K.mat("black").beam((31.1, 84.95, g), (31.1, 84.95, g + 1.2), 0.14)
    K.beam((30.85, 84.88, g + 1.05), (31.6, 85.08, g + 1.05), 0.12)
    K.cbox((31.45, 85.25, g + 1.15), (0.45, 0.2, 0.22))
    for x, y in ((31.07, 85.12), (31.33, 85.2)):
        K.mat("pipeB").tube((x, y, g), (x, y, g + 1.05), 0.05, 10)
    # loose hoses on the ground round the ramps
    K.mat("steelD")
    for path in (
        ((34.4, 84.6), (34.79, 84.22), (35.08, 84.2), (35.3, 83.75)),
        ((36.65, 83.35), (36.53, 84.12), (36.35, 85.09), (36.1, 85.45)),
        ((35.67, 83.14), (35.89, 82.58), (36.15, 82.44)),
        ((37.3, 83.3), (37.2, 83.9), (37.55, 84.5)),
    ):
        K.pipe([(*p, g + 0.03) for p in path], 0.022, 8, 12)
    for q in (  # ribbed aluminium ramps over the hoses
        ((35.24, 84.99), (35.9, 85.12), (36.05, 84.22), (35.45, 84.08)),
        ((35.41, 83.82), (36.17, 83.96), (36.17, 83.29), (35.52, 83.16)),
    ):
        a, b, c, d = (V(*p, g + 0.09) for p in q)
        K.mat("steel").slab([a, d, c, b], 0.03)
        for i in range(7):
            f = (i + 0.5) / 7
            K.beam(a + (d - a) * f + UP * 0.02, b + (c - b) * f + UP * 0.02, 0.03, 0.02)


def crest_valve(K, p):
    """Vent valve on top of an arch: nozzle, body, blue actuator and two looped air hoses."""
    K.mat("steel").tube(p, p + UP * 0.12, 0.1, 10)
    flange(K, p + UP * 0.14, UP, 0.1)
    K.tube(p + UP * 0.16, p + UP * 0.36, 0.17, 10)
    K.mat("blue").tube(p + UP * 0.36, p + UP * 0.72, 0.19, 14)
    K.mat("steel").tube(p + UP * 0.72, p + UP * 0.77, 0.13, 12)
    K.mat("pipeB").tube(p + V(0.12, -0.02, 0.26), p + V(0.42, -0.08, 0.26), 0.05, 10)
    K.mat("dark")
    for s in (-1, 1):
        path = [p + V(x * s, -0.2, z) for x, z in ((0.12, 0.5), (0.38, 0.42), (0.36, -0.12), (0.12, -0.05))]
        K.pipe(path, 0.022, 5, 10)


def pipe_ladder(K, a, b):
    """Light cable tray clipped along the top of a white pipe that dives from a to b."""
    d = unit(b - a)
    s = unit(np.cross(d, UP))
    n = np.cross(s, d)
    a, b = a + d * 0.5 + n * 0.8, b - d * 0.3 + n * 0.8
    K.mat("pipeB")
    for o in (-0.42, -0.12):
        K.beam(a + s * o, b + s * o, 0.05, 0.08)
    count = round(np.linalg.norm(b - a) / 0.55)
    for i in range(count + 1):
        c = a + (b - a) * i / count
        K.beam(c - s * 0.45, c - s * 0.09, 0.05)
        if i % 3 == 1:  # clip down to the pipe
            K.mat("steel").beam(c - s * 0.5, c - s * 0.45 - n * 0.3, 0.06)
            K.mat("pipeB")
    K.mat("black").tube(a - s * 0.27 + n * 0.05, b - s * 0.27 + n * 0.05, 0.04, 10)


def white_returns(K):
    """White return pipes. Two twins rise from sleeves in the ground north of the wall, arch over at about
    8.9 m, then dive to a low run under the nearest tank of each bank; a third stays low.

    Arches: 25 November aerial and the video together. Rise, sleeves, tee, ports, strapped line and the third
    pipe: aerial of 5 December (about 0.3 m). The elbow of the west twin is on the aerial of 13 December; on
    the 5th its branch was still blanked off, and in the video the wall hides it. The twins are taken to be
    equal."""
    belly = TANK_Z - TANK_R + 0.45  # the risers end inside the tank shells
    twins = (
        ((38.05, 70.1), (37.35, 73.1), (36.7, 75.6), (36.2, 77.0), (34.75, 83.4, 1.8), (31.9, 82.6)),
        ((39.65, 72.3), (39.0, 75.1), (38.4, 77.35), (38.1, 78.9), (36.9, 85.3, 3.0), (43.35, 87.0)),
    )
    axes = []
    for k, (elbow, mid, high, crest, dive, tank) in enumerate(twins):
        foot = V(elbow[0] + 0.1, elbow[1] - 0.35, 0)
        rise = [V(*elbow, 2.2), V(*mid, 4.4), V(*high, 7.6), V(*crest, 8.9)]
        axes.append(rise)
        over = V(crest[0] - 0.2, crest[1] + 0.6, 8.9)
        K.mat("white").pipe(
            [foot + UP * 0.9, foot + UP * 1.7, *rise, over, dive, (*tank, dive[2]), (*tank, belly)],
            0.7,
            28,
            2.6,
        )
        sleeve(K, foot, 0.7)
        flange(K, (*tank, 3.45), UP, 0.7, 16, "white")
        d = unit(rise[2] - rise[1])
        side = unit(np.cross(d, UP))
        n = np.cross(side, d)
        K.mat("concL")
        for t in (0.02, 0.5, 0.98):
            weld(K, rise[1] + (rise[2] - rise[1]) * t, d, 0.7, 28)
        # small ports: two on the upper side of the west twin, white-capped ones on the flanks of both
        for t in (0.1, 0.75) if k == 0 else ():
            c = rise[1] + (rise[2] - rise[1]) * t + n * 0.68
            K.mat("steelD").tube(c, c + n * 0.09, 0.05, 14)
        for t, s in ((-0.45, -1), (0.35, -1), (0.6, 1), (-0.3, 1)):
            c = rise[1] + (rise[2] - rise[1]) * t if t > 0 else rise[1] + (rise[0] - rise[1]) * -t
            K.mat("steel").tube(c + side * s * 0.66, c + side * s * 0.82, 0.03, 12)
            K.mat("white").tube(c + side * s * 0.82, c + side * s * 0.93, 0.07, 14)
        crest_valve(K, V(*crest, 8.9) + V(0.05, 0.25, 0.65))
        pipe_ladder(K, over, V(*dive))
    # two thin lines strapped along the top of the east twin, with a valve at the upper end
    low, mid, high = axes[1][0], axes[1][1], axes[1][2]
    d = unit(high - mid)
    side = unit(np.cross(d, UP))
    n = np.cross(side, d)
    out = 0.79
    for o in (0.0, 0.2):
        top = mid + (high - mid) * 0.86 + n * out + side * o
        foot = low + (mid - low) * 0.25 + n * out + side * o
        K.mat("bareF").pipe([top, mid + n * out + side * o, foot], 0.035, 12, 6)
    K.mat("steelD")
    for t in (-0.55, 0.0, 0.4, 0.8):  # straps round the pipe, each with a clamp block
        c = mid + (high - mid) * t if t >= 0 else mid + (low - mid) * -t
        turn = np.linspace(-1.5, 1.5, 13)
        K.pipe([c + n * 0.725 * math.cos(w) + side * 0.725 * math.sin(w) for w in turn], 0.014, 8)
        K.cbox(c + n * (out + 0.02) + side * 0.1, (0.34, 0.1, 0.1))
    c = mid + (high - mid) * 0.88 + n * (out + 0.03) + side * 0.05
    K.mat("steelD").tube(c, c + d * 0.3, 0.09, 14)
    K.mat("steel").tube(c + d * 0.1, c + d * 0.1 + n * 0.2, 0.045, 12)
    # cross pipe between the twins
    a, b = axes[0][0] + (axes[0][1] - axes[0][0]) * 0.55, axes[1][0] + (axes[1][1] - axes[1][0]) * 0.2
    K.mat("white").tube(a, b, 0.52, 24)
    K.mat("concL")
    for t in (0.42, 0.62):
        weld(K, a + (b - a) * t, b - a, 0.52, 24)
    # branch of the west twin: a sleeve joint, then an elbow round to the south and into the ground
    a, b = V(37.95, 70.75, 2.3), V(36.75, 70.7, 2.55)
    drop = V(35.55, 68.15, 0)
    K.mat("white").pipe(
        [a, b, (35.5, 70.35, 2.65), (35.35, 69.3, 2.65), drop + UP * 2.35, drop + UP * 0.9], 0.5, 28, 0.95
    )
    e = unit(b - a)
    K.lathe(b - e * 0.12, b + e * 0.12, [(0, 0.505), (0, 0.56), (1, 0.56), (1, 0.505)], 28, False)
    K.mat("concL")
    for t in (-0.13, 0.13):
        weld(K, b + e * t, e, 0.5, 28)
    K.mat("dark").tube((35.38, 69.75, 3.1), (35.38, 69.75, 3.17), 0.06, 14)
    sleeve(K, drop, 0.5)
    # third, thinner pipe: out of the ground, low beside the first tank of bank B, then under it
    a, b = V(41.78, 71.75, 2.25), V(40.6, 83.75, 2.25)
    d = unit(b - a)
    foot = V(41.85, 71.2, 0)
    K.mat("white").pipe(
        [foot + UP * 0.9, foot + UP * 2.25, b, (42.6, 84.4, 2.25), (42.6, 84.4, belly)], 0.55, 24, 1.7
    )
    sleeve(K, foot, 0.55)
    flange(K, (42.6, 84.4, 3.45), UP, 0.55, 16, "white")
    for t in (1.35, 2.3):  # large valve between two bolted joints
        flange(K, a + d * t, d, 0.55, 28, "white")
    K.mat("steelD").tube(a + d * 1.5, a + d * 2.15, 0.6, 24)
    K.mat("steel").cbox(a + d * 1.82 + V(0.1, 0, 0.8), (0.3, 0.3, 0.35))
    for t in (4.5, 8.0, 11.2):
        K.mat("concD").beam((a + d * t) * V(1, 1, 0), a + d * t - UP * 0.5, 0.9, 0.4)


def yard(x, y):
    """Height of the modelled ground between the wall and the tank heads, which rises a little to the wall."""
    return 1.62 - 0.0133 * (0.981 * (y - 53.5) - 0.196 * (x + 6))


def sleeve(K, p, r):
    """Collar where a pipe of radius r goes into the ground: narrow dark gap in a patch of newer concrete."""
    p = p + UP * yard(p[0], p[1])
    K.mat("black").tube(p, p + UP * 0.012, r + 0.075, 28)
    K.mat("concL").lathe(
        p - UP * 0.05,
        p + UP * 0.03,
        [(0, r + 0.27), (1, r + 0.25), (1, r + 0.075), (0.55, r + 0.075)],
        28,
        False,
    )


def return_valves(K):
    """Valve group east of the third return pipe and the one between the heads of the third and fourth tank of
    bank B. Aerial of 5 December, about 0.2 m on the ground; the cables that lay along the wall then are gone
    on 13 December and left out.

    Frames, headers, the two orange valves, the three blue ones, the hairpins and the black post are read
    from it; heights are estimates, and the small tubes only fill the dense part as the picture shows it."""
    g = yard(43.5, 74)
    header = [V(42.6, 75.35, 2.2), V(43.12, 72.95, 2.2)]
    h = unit(header[1] - header[0])
    K.mat("pipeB").tube(*header, 0.075, 16)
    for q, n in ((header[0], -h), (header[1], h)):
        blind(K, q, n, 0.075, 8)
    # frame with two bays, open to the east
    nw, ne, se, sw = V(43.45, 74.88, 0), V(44.5, 75.08, 0), V(44.85, 73.25, 0), V(43.8, 73.02, 0)
    mid = (nw + sw) / 2, (ne + se) / 2
    K.mat("steelD")
    for p in (nw, ne, se, sw, *mid):
        K.beam(p + UP * g, p + UP * 2.65, 0.05)
        K.cbox(p + UP * (g + 0.012), (0.16, 0.16, 0.024))
    for z in (2.62, 1.75):
        for p, q in ((nw, ne), (sw, se), mid, (ne, se), (nw, sw)):
            K.beam(p + UP * z, q + UP * z, 0.045)
    for p, q in ((nw, mid[1]), (mid[0], se)):
        K.beam(p + UP * 1.75, q + UP * 2.62, 0.03)
    for f in (0.27, 0.77):  # a line through each bay with an orange valve
        p, q = nw + (sw - nw) * f, ne + (se - ne) * f
        o = unit(q - p)
        p = p - o * 0.75
        K.mat("bareF").tube(p + UP * 2.2, q - o * 0.18 + UP * 2.2, 0.04, 14)
        blind(K, q - o * 0.15 + UP * 2.2, o, 0.04, 6)
        for t in (0.35, 0.95):
            flange(K, p + o * t + UP * 2.2, o, 0.04, 6)
        c = p + o * 1.28 + UP * 2.2
        K.mat("steel").lathe(c - o * 0.15, c + o * 0.15, [(0, 0.05), (0.3, 0.1), (0.7, 0.1), (1, 0.05)], 16)
        K.tube(c, c + UP * 0.2, 0.035, 12)
        K.mat("orange").tube(c + UP * 0.28 - o * 0.02, c + UP * 0.28 + o * 0.26, 0.105, 18)
        K.mat("steel").tube(c + UP * 0.28 - o * 0.2, c + UP * 0.28 - o * 0.02, 0.085, 18)
        K.pipe(
            [c + UP * 0.38, c + UP * 0.55 + o * 0.2, c + UP * 0.4 + o * 0.42, p + o * 1.75 + UP * 1.75],
            0.014,
            8,
            5,
        )
    # small tubes on both sides of the header, with their valves
    for i in range(12):
        c = header[0] + h * (0.14 + 0.195 * i)
        o = V(h[1], -h[0], 0)
        w = -0.62 if i % 2 else -0.45
        K.mat("bareF").tube(c + o * w, c + o * 0.5, 0.022, 12)
        K.pipe(
            [
                c + o * w,
                c + o * w + UP * (0.25 if i % 3 else -0.3),
                c + o * (w - 0.12) + UP * -0.35,
                c + o * (w - 0.12) + UP * -0.75,
            ],
            0.018,
            10,
            3,
        )
        small_valve(K, c + o * (0.3 if i % 2 else -0.28), o, 0.035, ("steelD", "red", "steel")[i % 3])
    for w, z in ((-0.35, 1.85), (-0.55, 2.35), (0.42, 1.9)):
        o = V(h[1], -h[0], 0) * w + UP * (z - 2.2)
        K.mat("bareF").tube(header[0] + h * 0.1 + o, header[1] - h * 0.1 + o, 0.025, 12)
    K.mat("black")
    for t in (0.5, 1.9):
        c = header[0] + h * t
        K.beam(V(c[0], c[1], g), c - UP * 0.08, 0.08)
    # a tall hairpin at each end, and the three blue valves
    for a, b in (((42.27, 75.93), (42.86, 75.8)), ((43.12, 72.1), (42.74, 72.36))):
        a, b = V(*a, 0), V(*b, 0)
        K.mat("pipeB").pipe([a + UP * g, a + UP * 2.95, b + UP * 2.95, b + UP * g], 0.05, 14, 2.2)
        ring(K, a + UP * 2.0, UP, 0.05, 6)
    for x, y in ((42.24, 75.45), (42.69, 73.05), (42.95, 72.45)):
        c = V(x, y, 1.75)
        K.mat("steel").lathe(
            c - h * 0.13, c + h * 0.13, [(0, 0.045), (0.3, 0.08), (0.7, 0.08), (1, 0.045)], 14
        )
        K.tube(c, c + UP * 0.18, 0.03, 12)
        K.mat("blue").tube(c + UP * 0.18, c + UP * 0.36, 0.1, 16)
        K.mat("bareF").pipe([c - h * 0.13, c - h * 0.3, c - h * 0.3 - UP * 0.35], 0.035, 12, 2)
    # line from the strapped pair on the east twin across the third pipe to the frame, and on to the tank
    K.mat("bareF").pipe(
        [(39.75, 72.75, 3.25), (40.0, 72.95, 3.15), (43.0, 73.7, 3.15), (43.05, 73.7, 2.3)], 0.045, 14, 2
    )
    hand_valve(K, (40.85, 73.17, 3.15), (1, 0.25, 0), 0.055)
    K.mat("bareF").pipe(
        [(39.8, 72.55, 3.25), (40.05, 72.75, 3.15), (42.95, 73.48, 3.15), (43.1, 73.5, 2.3)], 0.035, 14, 2
    )
    K.mat("steelD")
    for t in (0.35, 0.68, 0.94):  # cross clips that hold the pair together
        c = V(40.02, 72.85, 3.15) + V(2.95, 0.74, 0) * t
        K.beam(c - V(-0.05, 0.2, 0.05), c + V(-0.05, 0.2, -0.05), 0.05, 0.03)
    K.mat("steelD").tube((43.45, 74.6, 2.62), (45.6, 75.05, 2.9), 0.02, 10)
    # pipes on the ground between the heads of the third and fourth tank, round a black valve body
    z = 2.2
    K.mat("bareF").pipe(
        [(54.1, 80.2, z), (54.6, 76.8, z), (54.45, 76.42, z), (53.9, 76.28, z)], 0.12, 18, 1.6
    )
    K.pipe([(53.35, 76.17, z), (52.78, 76.08, z), (52.9, 77.6, z), (52.9, 77.6, 4.2)], 0.085, 16, 1.8)
    e = unit(V(0.98, 0.2, 0))
    for p, q in ((V(54.05, 76.32, z), 0.12), (V(53.27, 76.16, z), 0.1)):
        flange(K, p, e, q, 8)
    K.mat("dark").beam((53.4, 76.19, z), (53.95, 76.29, z), 0.3, 0.36)
    K.mat("steel").lathe(
        (53.66, 76.24, z + 0.18),
        (53.66, 76.24, z + 0.42),
        [(0, 0.1), (0.5, 0.1), (0.52, 0.17), (1, 0.17)],
        20,
    )
    K.bolts((53.66, 76.24, z + 0.4), UP, 0.14, 10, 0.04, 0.026)
    K.mat("black").beam((53.7, 75.85, g), (53.7, 75.85, 3.05), 0.12)  # post with an arm to the north
    K.beam((53.7, 75.85, 3.05), (53.55, 77.3, 3.05), 0.12)
    K.beam((53.55, 77.3, 3.05), (53.55, 77.3, g), 0.1)
    K.beam((53.7, 75.85, 1.5), (53.2, 76.1, 1.5), 0.07)
    K.mat("steelD").cbox((53.7, 75.85, g + 0.015), (0.3, 0.3, 0.03))
    for x, y in ((54.3, 78.1), (54.42, 77.5)):
        small_valve(K, (x + 0.1, y, z + 0.12), (0, 1, 0), 0.04, "steelD")


# base frame of a control skid, from its bay's centre: west, east, south, north
SKID = (-0.88, 0.88, -3.2, -0.15)


def actuator(K, c, w, m="blue"):
    """Quarter-turn valve with its pneumatic actuator lying north-south, c = centre of the actuator.

    Shape from a ground picture of a farm skid on a trailer: grey body, coloured end caps, a round switch box
    on top, and a flanged valve below."""
    c = V(*c)
    K.mat("grey").cbox(c, (w, 0.36, 0.17))
    K.tube(c - V(0, 0.18, 0), c + V(0, 0.18, 0), 0.5 * w + 0.004, 16)
    for q in (-1, 1):
        K.mat(m).lathe(
            c + V(0, 0.18 * q, 0), c + V(0, 0.27 * q, 0), [(0, 0.54 * w), (0.7, 0.54 * w), (1, 0.42 * w)], 16
        )
        K.mat("steel").bolts(c + V(0, 0.27 * q, 0), (0, q, 0), 0.32 * w, 4, 0.012, 0.016)
    K.mat("steelD").tube(c + UP * 0.08, c + UP * 0.13, 0.03, 12)
    K.mat("grey").lathe(
        c + UP * 0.13, c + UP * 0.24, [(0, 0.055), (0.75, 0.055), (0.8, 0.062), (1, 0.05)], 14
    )
    K.mat("steel").cbox(c - UP * 0.15, (0.09, 0.09, 0.14))
    b = c - UP * 0.32
    K.lathe(b - V(0, 0.14, 0), b + V(0, 0.14, 0), [(0, 0.05), (0.25, 0.085), (0.75, 0.085), (1, 0.05)], 14)
    for q in (-1, 1):
        ring(K, b + V(0, 0.16 * q, 0), (0, 1, 0), 0.055, 8)


def skid_top(K, x):
    """Pipework on a control skid, read from above in an undated aerial close-up taken without the canopy.

    Places across the skid are good to about 0.1 m. Heights are not visible and are guesses, and the lines
    are carried on south of the picture's edge as straight runs."""
    g, s = GRADE, -2.55
    K.mat("bareF").tube((x - 0.08, 0.1, g + 0.72), (x - 0.08, s, g + 0.72), 0.07, 16)  # main line
    for v in (0.12, s):
        blind(K, (x - 0.08, v, g + 0.72), (0, 1 if v > 0 else -1, 0), 0.07, 8)
    for v in (-0.95, -1.9):
        flange(K, (x - 0.08, v, g + 0.72), (0, 1, 0), 0.07, 8)
        K.mat("black").beam((x - 0.08, v - 0.25, g + 0.12), (x - 0.08, v - 0.25, g + 0.65), 0.07)
    K.mat("rust").tube((x + 0.17, 0.05, g + 0.6), (x + 0.17, s, g + 0.6), 0.028, 12)
    # east side: a line with a valve, four thin tubes, one that bends over to the main line
    K.mat("steel").tube((x + 0.67, 0.12, g + 1.0), (x + 0.67, s, g + 1.0), 0.024, 12)
    K.lathe(
        (x + 0.67, -0.2, g + 1.0),
        (x + 0.67, -0.46, g + 1.0),
        [(0, 0.03), (0.2, 0.05), (0.8, 0.05), (1, 0.03)],
        14,
    )
    K.tube((x + 0.67, -0.33, g + 1.0), (x - 0.08, -0.33, g + 0.8), 0.022, 12)
    for o in (0.6, 0.56, 0.52, 0.48):
        K.tube((x + o, 0.1, g + 0.96), (x + o, s, g + 0.96), 0.01, 8)
    K.pipe(
        [
            (x + 0.43, s, g + 0.98),
            (x + 0.43, 0.08, g + 0.98),
            (x - 0.06, 0.08, g + 0.98),
            (x - 0.06, 0.08, g + 0.75),
        ],
        0.014,
        8,
        5,
    )
    for v in (-0.05, -0.9, -1.7, -2.45):
        K.mat("steelD").beam((x + 0.4, v, g + 0.93), (x + 0.72, v, g + 0.93), 0.04, 0.03)
        K.beam((x + 0.7, v, g + 0.12), (x + 0.7, v, g + 0.93), 0.04)
    # west side: two actuated valves side by side, their red conduits and a tube along the edge
    for o, v in ((-0.4, -0.62), (-0.61, -0.58)):
        actuator(K, (x + o, v, g + 1.3), 0.185)
        K.mat("bareF").tube((x + o, 0.1, g + 0.98), (x + o, -0.42, g + 0.98), 0.045, 12)
        K.tube((x + o, v - 0.16, g + 0.98), (x + o, -1.35, g + 0.98), 0.045, 12)
        K.mat("red").pipe(
            [
                (x + o + 0.06, v, g + 1.48),
                (x + o + 0.18, v + 0.12, g + 1.5),
                (x - 0.24, -0.12, g + 1.2),
                (x - 0.3 + 0.2 * (o + 0.4), 0.1, g + 1.08),
            ],
            0.015,
            8,
            5,
        )
    K.mat("steel").pipe(
        [
            (x - 0.82, s, g + 0.9),
            (x - 0.82, 0.05, g + 0.9),
            (x - 0.74, 0.14, g + 0.9),
            (x - 0.6, 0.14, g + 0.9),
        ],
        0.02,
        12,
        4,
    )
    # valve row across the north end, and the cable tray in front of it
    K.mat("bareF").tube((x - 0.72, 0.14, g + 0.98), (x + 0.45, 0.14, g + 0.98), 0.03, 12)
    for i, o in enumerate((-0.62, -0.42, -0.24, -0.02, 0.16, 0.34)):
        small_valve(K, (x + o, 0.14, g + 0.98), (1, 0, 0), 0.032, ("steelD", "red", "steel")[i % 3])
        K.mat("steel").pipe(
            [(x + o + 0.08, 0.14, g + 0.98), (x + o + 0.08, 0.28, g + 0.9), (x + o + 0.08, 0.3, g + 0.3)],
            0.012,
            8,
        )
    K.mat("black").beam((x - 0.95, 0.42, g + 0.72), (x + 0.93, 0.42, g + 0.72), 0.15, 0.08)
    for o in (-0.8, 0.8):
        K.beam((x + o, 0.42, g), (x + o, 0.42, g + 0.7), 0.07)
    K.mat("grey").cbox((x + 0.35, 0.52, g + 0.92), (0.17, 0.14, 0.24))


def control_skid(K, x, burner_x, head=None):
    """Valve skid that feeds one gas generator (canopy frame, x = centre of its bay).

    Base and grating: 25 November oblique. Upright frame, black panel, tube loops and the bundle at the south
    end: the damaged skid standing in the yard on 7 December. Pipework on it: see skid_top. Five upright
    tubes: 25 November. What each line carries is not known. head = centre of the generator's head; None
    leaves out everything that runs to a generator."""
    g = GRADE
    x0, x1, y0, y1 = x + SKID[0], x + SKID[1], SKID[2], SKID[3]
    K.mat("grey")
    for u in (x0, x + 0.12, x + 0.48, x1):
        K.beam((u, y0, g + 0.09), (u, y1, g + 0.09), 0.07, 0.17)
    for v in (y0, -1.65, y1):
        K.beam((x0, v, g + 0.08), (x1, v, g + 0.08), 0.07, 0.15)
    K.mat("dark")
    for u, w in ((x + 0.3, 0.28), (x + 0.68, 0.32)):  # grating strips on the east side
        for k in range(20):
            v = y0 + 0.1 + 0.15 * k
            K.beam((u - w / 2, v, g + 0.13), (u + w / 2, v, g + 0.13), 0.06, 0.05)
    # black upright frame, about 1.1 m wide; the nitrogen line of the generator passes beside or through it
    beside = burner_x - x > 0.2
    f0, f1, s, n, top = x - 0.85, x + (0.2 if beside else 0.3), -2.65, -0.7, g + 2.1
    K.mat("black")
    for u in (f0, f1):
        for v in (s, n):
            K.beam((u, v, g + 0.1), (u, v, top), 0.08)
        K.beam((u, s, top), (u, n, top), 0.07)
        K.beam((u, s, g + 1.05), (u, n, g + 1.05), 0.05)
    for v in (s, n):
        K.beam((f0, v, top), (f1, v, top), 0.07)
        K.beam((f0, v, g + 1.05), (f1, v, g + 1.05), 0.06)
    K.mat("dark").box((f1 - 0.36, s - 0.05, g + 1.4), (f1, s, g + 1.95))  # instrument panel
    K.mat("steel")
    for i in range(3):  # tube loops beside it
        u = x - 0.32 - 0.13 * i
        K.pipe(
            [
                (u, s, g + 1.05),
                (u, s, g + 1.75 + 0.06 * i),
                (u, s + 0.28, g + 1.75 + 0.06 * i),
                (u, s + 0.28, g + 0.9),
            ],
            0.018,
            5,
        )
    skid_top(K, x)
    if head is None:
        return
    # supply tubes drop from the rack to the north end, each second one with a valve
    for j, u in enumerate((x - 0.6, x - 0.44, x, x + 0.16, x + 0.55)):
        path = [
            (u, 1.05, 4.85),
            (u, 0.75, 4.5),
            (u, 0.7, g + 2.4),
            (u, -0.28, g + 2.2),
            (u, -0.28, g + 0.55),
            (u, -0.75, g + 0.55),
        ]
        K.mat("steel").pipe(path, 0.022 + 0.012 * (j % 2), 8)
        if j % 2 == 0:
            small_valve(K, (u, -0.28, g + 1.25), (0, 0, 1), 0.03, "steelD")
    # bundle of cross lines at the south end; from each a tube rises and bends over to the generator
    head = V(*head)
    for i, (r, m, cap) in enumerate(
        (
            (0.05, "steel", "red"),
            (0.07, "black", "blue"),
            (0.045, "rust", "red"),
            (0.06, "black", "steelD"),
            (0.04, "steel", "blue"),
        )
    ):
        v, z = -2.72 - 0.1 * i, g + 0.42 + 0.15 * i
        K.mat(m).tube((x - 0.85, v, z), (x + 0.45, v, z), r, 8)
        K.mat("steel").tube((x + 0.45, v, z), (x + 0.52, v, z), r * 1.5, 8)
        small_valve(K, (x + 0.1 - 0.12 * (i % 2), v, z), (1, 0, 0), max(r, 0.045), cap)
        u, a = x - 0.79 + 0.1025 * i, math.radians(205 - 32 * i)
        end = head + V(0.17 * math.cos(a), 0.17 * math.sin(a), 0.02 + 0.03 * i)
        K.mat("steel").pipe(
            [(u, v, z), (u, v, g + 1.85 + 0.05 * i), (u + 0.1, v - 0.35, end[2] + 0.12), end], 0.024, 6, 5
        )
    # tan cabinet at the skid's south-west corner
    K.mat("tan").box((x - 1.04, -2.86, g + 0.25), (x - 0.9, -2.62, g + 1.65))


def control_boxes(K, x, y):
    """Two black control boxes on a stand of two rails with a cable ladder, west of a generator.

    y = the rails, just south of the manifold; the boxes hang on their north side."""
    g = GRADE
    K.mat("black")
    for s in (-0.32, 0.32):
        K.beam((x + s, y, g), (x + s, y, g + 2.5), 0.1)
        K.beam((x + s, y - 0.45, g + 0.05), (x + s, y + 0.45, g + 0.05), 0.1)
        for v in (-0.4, 0.4):
            K.beam((x + s, y + v, g + 0.08), (x + s, y, g + 0.6), 0.05)
    for z in (0.7, 1.62, 2.45):
        K.beam((x - 0.32, y, g + z), (x + 0.32, y, g + z), 0.07)
    for s in (-0.2, 0.2):
        K.mat("dark").box((x + s - 0.19, y + 0.1, g + 1.68), (x + s + 0.19, y + 0.35, g + 2.53))
        K.mat("steelD").box((x + s - 0.16, y + 0.35, g + 1.72), (x + s + 0.16, y + 0.365, g + 2.49))
        K.mat("steel").box((x + s + 0.1, y + 0.36, g + 2.05), (x + s + 0.13, y + 0.385, g + 2.17))
    K.mat("steelD")  # cable ladder below the boxes, with its cables
    for s in (-0.2, 0.2):
        K.beam((x + s, y - 0.08, g + 0.1), (x + s, y - 0.08, g + 1.66), 0.03, 0.06)
    for k in range(5):
        K.beam((x - 0.2, y - 0.08, g + 0.2 + 0.33 * k), (x + 0.2, y - 0.08, g + 0.2 + 0.33 * k), 0.03)
    for s in (-0.1, 0.0, 0.08):
        K.mat("black").beam((x + s, y - 0.11, g + 0.1), (x + s, y - 0.11, g + 1.66), 0.035)


HEAD = 1.4  # centre of a generator's head above the manifold axis


def burner(K, x, y, z):
    """Methalox gas generator on its nozzle, held by a black stand. x, y, z = manifold axis (canopy frame).

    Nozzle (0.39 m bore, 0.63 m pad) from the broken manifold of 7 December. Body: a bare generator on a
    trailer (undated, scaled by the 6 in reflector strips of the trailer): flared foot, thick ring manifold
    with one flanged inlet, narrower neck, bolted head flange and block with two round transmitters. That
    it is the same type as the ones installed is likely but not certain. Harness, hose, boxes and stand:
    25 November to 7 December. The order of the parts inside the harness is a guess."""
    g = GRADE
    K.mat("pipeB").tube((x, y, z + 0.3), (x, y, z + 0.4), 0.315, 18, 0.27)
    K.tube((x, y, z + 0.36), (x, y, z + 0.56), 0.205, 16)
    for s in (0.56, 0.64):
        ring(K, (x, y, z + s), UP, 0.225, 12)
    foot, neck, v = z + 0.66, 0.165, z + 1.155  # v = axis of the ring manifold
    K.mat("bareF").lathe(
        (x, y, foot),
        (x, y, foot + 0.76),
        [
            (0, 0.28),
            (0.05, 0.28),
            (0.07, 0.21),
            (0.15, 0.185),
            (0.26, 0.185),
            (0.3, 0.2),
            (0.54, 0.2),
            (0.6, neck),
            (1, neck),
        ],
        24,
    )
    K.mat("steel").bolts((x, y, foot + 0.02), UP, 0.25, 12, 0.03, 0.036)
    K.mat("pipeB")  # heat-stained bands at the welds
    for t, q in ((0.13, 0.19), (0.19, 0.19), (0.66, neck + 0.004)):
        K.tube((x, y, foot + t), (x, y, foot + t + 0.02), q, 24)
    arc = [math.pi * k / 8 for k in range(9)]
    K.mat("bareF").lathe(  # thick ring manifold round the middle
        (x, y, v - 0.083),
        (x, y, v + 0.083),
        [(0, 0.17), *((0.5 - 0.5 * math.cos(a), 0.19 + 0.083 * math.sin(a)) for a in arc), (1, 0.17)],
        28,
    )
    for a in (0.9, 2.3, 3.9, 5.4):  # plugged ports on it
        c = V(math.cos(a), math.sin(a), 0)
        K.mat("steel").tube(V(x, y, v) + c * 0.25, V(x, y, v) + c * 0.3, 0.026, 12)
    ring(K, (x, y, foot + 0.76), UP, neck, 16, "steel", 0.02, 1.26)  # head flange
    K.mat("steel").lathe(
        (x, y, foot + 0.78),
        (x, y, foot + 0.97),
        [(0, 0.14), (0.1, 0.14), (0.14, 0.095), (0.8, 0.095), (0.82, 0.11), (0.96, 0.11), (1, 0.05)],
        20,
    )
    for s, dz in ((-1, 0.83), (-1, 0.93), (1, 0.88)):  # two transmitters with round dials, a capped igniter
        c = V(x + 0.09 * s, y - 0.05, foot + dz)
        K.mat("steel").tube(c, c + V(0.12 * s, -0.02, 0), 0.016, 12)
        c = c + V(0.16 * s, -0.02, 0)
        if s < 0:
            K.mat("grey").tube(c - V(0, 0.05, 0), c + V(0, 0.05, 0), 0.046, 18)
            K.mat("white").tube(c - V(0, 0.054, 0), c - V(0, 0.05, 0), 0.03, 18)
        else:
            K.mat("steel").lathe(
                c - V(0.05, 0, 0), c + V(0.1, 0, 0), [(0, 0.03), (0.3, 0.045), (0.9, 0.045), (1, 0.02)], 16
            )
    # nitrogen line: lagged where it leaves the rack, bare with a bellows and flanges at the ring manifold
    n = V(0, 1, 0)
    K.mat("black").pipe([(x, 2.75, 4.43), (x, 0.4, 4.43), (x, 0.4, v), (x, y + 1.35, v)], 0.115, 14, 1.6)
    K.mat("steel").tube((x, y + 0.18, v), (x, y + 1.36, v), 0.085, 14)
    for t in (0.36, 1.3):
        ring(K, (x, y + t, v), n, 0.1, 8, "steel", 0.03)
    for t in range(5):
        K.mat("steel").tube((x, y + 0.5 + 0.06 * t, v), (x, y + 0.53 + 0.06 * t, v), 0.115, 14)
    # stand: near-upright front legs, long feet, two rails under the wide ring, braces
    K.mat("black")
    top = z + 0.84
    for s in (-1, 1):
        foot, knee, back = (
            V(x + s * 0.38, y - 1.03, g + 0.1),
            V(x + s * 0.31, y - 0.68, top),
            V(x + s * 0.31, y + 0.5, top),
        )
        K.beam(foot, knee, 0.13, 0.15)
        K.beam(knee, back, 0.09, 0.14)
        K.beam(back, (x + s * 0.38, y + 0.55, g + 0.1), 0.11)
        K.beam(foot - UP * 0.05 - V(0, 0.12, 0), (x + s * 0.38, y + 0.7, g + 0.05), 0.13, 0.1)
        K.beam((foot + knee) / 2, knee + V(0, 0.45, 0), 0.07)
        K.mat("steelD").beam((x + s * 0.38, y - 1.2, g), (x + s * 0.38, y - 0.95, g), 0.24, 0.04)
        K.mat("black")
    K.beam((x - 0.42, y - 0.68, top + 0.02), (x + 0.42, y - 0.68, top + 0.02), 0.12)
    K.beam((x - 0.38, y - 0.98, g + 0.5), (x + 0.38, y - 0.98, g + 0.5), 0.08)
    K.beam((x - 0.31, y + 0.42, top), (x + 0.31, y + 0.42, top), 0.09)
    for s, w in ((-0.19, 0.31), (0.18, 0.31)):  # two grey boxes on the front rail
        K.mat("grey").box((x + s - w / 2, y - 0.99, top - 0.1), (x + s + w / 2, y - 0.75, top + 0.16))
        K.mat("steelD").box(
            (x + s - w / 2 + 0.03, y - 1.0, top - 0.07), (x + s + w / 2 - 0.03, y - 0.985, top + 0.13)
        )
        K.mat("black").pipe(
            [
                (x + s, y - 0.87, top - 0.1),
                (x + s, y - 0.87, top - 0.35),
                (x + s * 0.6, y - 0.6, top - 0.4),
                (x + s * 0.6, y - 0.3, top + 0.1),
            ],
            0.018,
            4,
        )
    # orange-red harness: two loops round the head and drops to the boxes
    head = V(x, y - 0.05, z + HEAD)
    for r, dz, m in ((0.29, 0.02, "red"), (0.26, 0.28, "red"), (0.32, -0.16, "steel")):
        pts = [
            head + V(r * math.cos(a), r * math.sin(a), dz + 0.05 * math.sin(3 * a))
            for a in np.linspace(0.4, 6.4, 11)
        ]
        K.mat(m).pipe(pts, 0.021 if m == "red" else 0.028, 8)
    for i, (a, m) in enumerate(
        (
            (3.6, "red"),
            (4.1, "steel"),
            (4.6, "red"),
            (5.1, "steel"),
            (5.6, "red"),
            (0.5, "steel"),
            (2.6, "red"),
        )
    ):
        c, s = math.cos(a), math.sin(a)
        K.mat(m).pipe(
            [
                head + V(0.13 * c, 0.13 * s, 0.42),
                head + V(0.33 * c, 0.33 * s, 0.4 - 0.04 * (i % 3)),
                head + V(0.34 * c, 0.34 * s, -0.1),
                head + V(0.3 * c, 0.3 * s - 0.12, -0.42),
            ],
            0.018 if m == "red" else 0.024,
            5,
        )
    for a in (0.2, 1.5, 3.3, 4.7):  # short side ports with their fittings
        c, s = math.cos(a), math.sin(a)
        K.mat("steel").tube(head + V(0.15 * c, 0.15 * s, 0.1), head + V(0.25 * c, 0.25 * s, 0.1), 0.032, 10)
        K.tube(head + V(0.2 * c, 0.2 * s, 0.1), head + V(0.23 * c, 0.23 * s, 0.1), 0.05, 10)
    K.mat("white").pipe(  # white hose with an open end, on the east side
        [
            head + V(0.16, 0.0, 0.05),
            head + V(0.36, -0.22, 0.0),
            head + V(0.45, -0.62, -0.25),
            head + V(0.54, -1.02, -0.52),
            head + V(0.55, -1.1, -0.75),
        ],
        0.036,
        7,
    )
    control_boxes(K, x - 0.84, y - 0.47)


def harness(K, x, y, z, skid, seed):
    """Loose cables and hoses round a generator (canopy frame; x, y, z = manifold axis, skid = x of its bay).

    The obliques show a dense tangle here. Its amount and colours are read from them; every route is a
    guess."""
    rg = np.random.default_rng(seed)
    head = V(x, y, z + HEAD)
    for i in range(14):
        t = rg.uniform(0, 2 * math.pi)
        out = V(math.cos(t), math.sin(t), 0)
        a = head + out * 0.2 + UP * rg.uniform(-0.75, 0.15)
        if i % 3 == 0:  # to the control boxes
            b = V(x - 0.84 + rg.uniform(-0.25, 0.25), y - 0.2, GRADE + rg.uniform(1.5, 1.8))
        elif i % 3 == 1:  # north to the control skid
            b = V(skid + rg.uniform(-0.8, 0.8), -3.1, GRADE + rg.uniform(0.5, 2.2))
        else:  # up to the louvres
            b = V(x + rg.uniform(-0.9, 0.9), rg.choice((-3.4, -4.3)), 4.55)
        m = a + (b - a) * rg.uniform(0.4, 0.6) + out * 0.15 - UP * rg.uniform(0.1, 0.45)
        r = rg.uniform(0.012, 0.024)
        K.mat(("black", "black", "red", "black", "white", "steelD", "red")[i % 7])
        K.pipe([a, a + out * 0.22, m, b], r, 8, 8)


def canopy(K, a, b, roof, bays, first, manifold):
    """Open canopy over a row of gas generators. a, b = north corners of its roof; first = first generator.

    The grating roof is 2.77 m deep; louvre beams carry on to 4.3 m. The generators stand in the open
    south of it on a common gas manifold (manifold = its west and east end)."""
    a, b = V(*a), V(*b)
    L = np.linalg.norm(b - a)
    K.frame((*a, 0), math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    solid, deep, g, bay = 2.77, 4.3, GRADE, L / bays
    # deep-bar grating: solid grey from any side, even 48 degrees down (13 December), but the skids show
    # through from straight above (7 December)
    K.mat("grey")
    n = round(L / 0.05)
    for i in range(n + 1):
        x = L * i / n
        K.box((x - 0.013, -solid, roof - 0.12), (x + 0.013, 0, roof))
    for i in range(7):
        y = -solid * i / 6
        K.box((0, y - 0.01, roof - 0.045), (L, y + 0.01, roof - 0.005))
    K.mat("concL" if bays == 4 else "black")  # joint covers: only the west canopy has pale ones
    K.beam((0, -2.05, roof + 0.05), (L, -2.05, roof + 0.05), 0.1, 0.05)
    for i in range(1, bays):
        w = 0.07 if bays == 4 and i == 2 else 0.14
        K.beam((bay * i, 0, roof + 0.06), (bay * i, -deep, roof + 0.06), w, 0.07)
    K.mat("black")
    for v in (0, -solid, -deep):
        K.beam((0, v, roof - 0.19), (L, v, roof - 0.19), 0.14, 0.2)
    for i in range(bays + 1):
        x = min(max(bay * i, 0.1), L - 0.1)
        for v, w in ((-0.1, 0.22), (-solid, 0.22), (-deep, 0.13)):
            K.beam((x, v, g), (x, v, roof - 0.1), w)
        K.beam((x, 0, roof - 0.2), (x, -deep, roof - 0.2), 0.12, 0.18)
        K.mat("steelD")
        for v in (-0.1, -solid):
            K.box((x - 0.2, v - 0.2, g), (x + 0.2, v + 0.2, g + 0.04))
        K.mat("black")
    for i in range(4):
        K.beam(
            (0, -solid - 0.32 - 0.31 * i, roof - 0.1), (L, -solid - 0.32 - 0.31 * i, roof - 0.1), 0.13, 0.06
        )
    for x in (0.1, L - 0.1):
        for z in (1.1, 2.1):
            K.beam((x, -0.1, g + z), (x, -solid, g + z), 0.07)
    y, z = -3.85, 2.15  # the manifold: 25 November oblique and 7 December from above
    w, e = manifold
    K.mat("pipeB").tube((w, y, z), (e, y, z), 0.37, 16)
    blind(K, (w, y, z), (-1, 0, 0), 0.37)
    blind(K, (e, y, z), (1, 0, 0), 0.37)
    pitch = (L - 0.05) / bays
    for i in range(bays):
        x = first + pitch * i
        control_skid(K, bay * (i + 0.5), x, (x, y, z + HEAD))
        burner(K, x, y, z)
        harness(K, x, y, z, bay * (i + 0.5), 100 * bays + i)
        K.mat("concD").box((x - 0.3, y - 0.3, g), (x + 0.3, y + 0.3, z - 0.34))
        if i:
            flange(K, (x - pitch / 2, y, z), (1, 0, 0), 0.37, 20)
    K.frame()


def canopies(K):
    """Gas generators that push the water out.

    The middle set (two generators, about (42.7, 109.5) to (47.4, 110.4)) failed in a test on 5 December
    2026: by 7 December its generators and manifold were gone and its canopy was being taken away, so only
    the two control skids are left here."""
    canopy(K, (28.9, 106.45), (38.19, 108.28), 4.9, 4, 1.5, (0.75, 9.3))
    canopy(K, (56.83, 112.38), (63.73, 113.77), 4.75, 3, 0.98, (-0.8, 6.4))
    K.mat("pipeB").pipe(  # gas pipe from the west manifold to the vent skid
        [(32.42, 103.25, 2.15), (32.3, 101.7, 2.15), (31.05, 100.6, 2.3), (30.99, 98.9, RUN_Z)], 0.36, 16
    )
    flange(K, (32.42, 102.4, 2.15), (0.17, 1, 0), 0.36, 20)
    K.frame((42.66, 109.45, 0), 11)
    control_skid(K, 1.2, 1.2)
    control_skid(K, 3.6, 3.6)
    K.frame()


def cryo_tank(K, x, y, top, r, shoulder, tall):
    """Upright tank on four plate legs. Legs and the ports of the north side are read from a ground photo;
    the rim, the shallow head inside it, lifting lugs and nozzles from the aerials of November and December
    2026."""
    z0, z1, rim = shoulder - 0.45 * r, GRADE + 0.15, top - 0.3
    c = V(x, y, 0)

    def ray(deg):
        a = math.radians(deg)
        return V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0)

    bowl = [(z0 + (shoulder - z0) * (1 - math.cos(a)), r * math.sin(a)) for a in np.linspace(0.05, 1.5708, 9)]
    fall, inner = top - rim + 0.07, r - 0.05
    head = [(top - fall * q * q, inner * q) for q in (1, 0.96, 0.88, 0.75, 0.6, 0.45, 0.3, 0.12)]
    shape = [*bowl, (rim, r), (rim, r - 0.045), (rim - 0.07, r - 0.05), *head]
    K.mat("white").lathe((x, y, z0), (x, y, top), [((z - z0) / (top - z0), q) for z, q in shape], 40)
    for z in (shoulder, *np.arange(shoulder + 2.9, rim - 1, 2.95)):
        K.lathe((x, y, z - 0.02), (x, y, z + 0.02), [(0, r + 0.012), (1, r + 0.012)], 40, False)
    for k in range(4):
        n, t = ray(57 + 90 * k)
        a, b = c + n * (r - 0.24), c + n * (r - 0.02)
        for w0, w1, lo, hi in (
            (0.2, 0.2, z1 + 0.04, shoulder - 0.45),
            (0.2, 0.46, shoulder - 0.45, shoulder + 0.08),
        ):
            K.mat("white").hexa(
                [
                    p + t * s * w + UP * z
                    for z, w in ((lo, w0), (hi, w1))
                    for p, s in ((a, -1), (b, -1), (b, 1), (a, 1))
                ]
            )
        q = c + n * (r - 0.13)
        K.mat("steelD").beam(q + UP * z1, q + UP * (z1 + 0.04), 0.36, 0.5, up=t)
        for s in (-1, 1):
            K.tube(q + t * 0.23 * s + UP * z1, q + t * 0.23 * s + UP * (z1 + 0.12), 0.025, 6)

    def lug(deg, w, h):
        """Lifting lug: plate against the shell, its round head with the eye above the rim."""
        n, t = ray(deg)
        p, up = c + n * (r + 0.035), 0.24
        K.beam(p + UP * (rim + up - h), p + UP * (rim + up - 0.06), w, 0.07, up=n)
        K.beam(p - n * 0.02 + UP * (rim - h * 0.6), p - n * 0.02 + UP * (rim - 0.08), w + 0.12, 0.04, up=n)
        eye, half = p + UP * (rim + up), n * 0.035
        K.lathe(
            eye - half, eye + half, [(0, 0.055), (0, w / 2), (1, w / 2), (1, 0.055), (0, 0.055)], 20, False
        )

    def port(deg, z, q=0.1, out=0.07):
        n, _ = ray(deg)
        K.tube(c + n * (r - 0.05) + UP * z, c + n * (r + out) + UP * z, q, 18)

    def nozzle(deg, away, q):
        n, _ = ray(deg)
        p = c + n * away + UP * (top - 0.37 * (away / r) ** 2)
        K.tube(p - UP * 0.05, p + UP * 0.1, q * 0.8, 18)
        K.tube(p + UP * 0.1, p + UP * 0.15, q, 18)

    K.mat("white")
    if tall:
        for deg in (53, 233):
            lug(deg, 0.32, 1.25)
            port(deg, rim - 1.25, 0.15)
        port(294, rim - 1.2, 0.13)
        port(233, shoulder + 1.28, 0.16)
        for z in (rim - 1.25, shoulder + 1.28):
            port(-2, z, 0.07)
        port(55, shoulder + 1.28, 0.13)
        nozzle(103, 0.0, 0.17)
        nozzle(103, 0.82, 0.17)
    else:
        for deg in (146, 327):
            lug(deg, 0.28, 1.15)
        for z in (rim - 0.45, shoulder + 0.84):
            port(12, z, 0.1, 0.36)
            port(12, z, 0.14, 0.05)
        port(27, rim - 1.15, 0.09)
        port(27, shoulder + 1.35, 0.09)
        port(255, rim - 1.45, 0.12)
        nozzle(103, 0.2, 0.17)


def gas_feed(K):
    """Between the main rack and the gas container: valve stand with a cabinet, the upright line at the rack's
    corner, the line on the ground and the one along the container.

    Feet, posts, rails, cabinet and pipe ends are triangulated from 30 November and 7 December (about 0.15 m).
    How the lines join each other and the headers at the far end is a guess."""
    at, d = on_rack, RACK_D
    v = 4.4
    K.mat("black")
    for u in (35.59, 37.3):
        K.beam(at(u, v, GRADE), at(u, v, 3.92), 0.13)
        K.beam(at(u, v, GRADE), at(u, v, GRADE + 0.03), 0.34)
        for s in (-1, 1):
            K.beam(at(u, v + 0.42 * s, GRADE + 0.05), at(u, v, 2.3), 0.07)
        K.beam(at(u, v - 0.45, GRADE + 0.04), at(u, v + 0.45, GRADE + 0.04), 0.1, 0.08)
    for z in (3.82, 3.45, 2.98, 2.38):
        K.beam(at(35.59, v, z), at(37.3, v, z), 0.09)
    for i, (dv, z) in enumerate(
        ((0.24, 3.5), (-0.05, 3.62), (0.24, 3.05))
    ):  # lines on the stand, with valves
        K.mat("bareF").tube(at(35.45, v + dv, z), at(37.55, v + dv, z), 0.035, 12)
        blind(K, at(37.55, v + dv, z), d, 0.035, 6)
        for u in (36.1, 36.95):
            small_valve(K, at(u + 0.12 * i, v + dv, z), d, 0.045, ("red", "steelD", "blue")[i])
    K.mat("tan").beam(at(36.05, v - 0.2, 2.25), at(36.05, v - 0.2, 3.15), 0.62, 0.3, up=RACK_N)  # cabinet
    K.mat("white").beam(at(35.99, v - 0.37, 2.2), at(35.99, v - 0.37, 3.17), 0.05, 0.05)
    K.mat("steel").beam(at(36.25, v - 0.36, 2.65), at(36.25, v - 0.36, 2.78), 0.03)
    K.mat("black")
    for u in (35.9, 36.2):  # its conduits
        K.pipe([at(u, v - 0.2, 2.25), at(u + 0.1, v - 0.22, 1.9), at(u + 0.05, v - 0.4, 1.45)], 0.02, 8, 4)
    # upright line at the corner of the rack; its foot joins the line on the ground
    K.mat("bareF").pipe(
        [at(35.7, 4.3, 4.3), at(35.1, 3.9, 4.3), at(35.1, 3.9, 1.75), at(35.95, 4.11, 1.75)], 0.055, 14, 2.5
    )
    flange(K, at(35.1, 3.9, 2.2), UP, 0.055, 8)
    flange(K, at(35.95, 4.11, 1.75), d, 0.055, 8)
    # line at half height along the container, from the drop of the thin rack line to its east end
    K.mat("bareF").pipe(
        [at(35.34, 4.15, 4.5), at(35.34, 4.15, 4.35), at(35.58, 4.67, 4.35), at(46.6, 4.8, 4.35)],
        0.045,
        14,
        2,
    )
    for u in (37.6, 40.3, 43.1, 45.9):
        K.mat("steelD").beam(at(u, 4.7, 4.28), at(u, 5.4, 4.28), 0.05, 0.05)
        ring(K, at(u, 4.67 + 0.0118 * (u - 35.58), 4.35), d, 0.045, 0)
    # three pale hoses from the corner of the container to the stand
    for u, m in ((35.16, "white"), (35.3, "steel"), (35.45, "white")):
        K.mat(m).pipe(
            [
                at(u, 5.2, 4.1),
                at(u, 4.75, 4.15),
                at(u + 0.04, 4.45, 3.7),
                at(u - 0.03, 4.3, 3.1),
                at(u + 0.03, 4.35, 2.2),
                at(u + 0.1, 4.5, 1.5),
            ],
            0.028,
            12,
            7,
        )


def gas_container(K):
    """Stack of three tube frames, four gas tubes each, on two concrete piers east of the main rack.

    Seen from above in the flyover of 7 December (place, four tubes across, cross frames) and from the
    north-east in a ground photo (piers, layers, headers on the east end, empty west bay, cabinet). The south
    manifold and the pipe along the ground are from the flyover; how they join the headers is a guess."""
    a, L, B = 0.2, 11.8, 2.44  # west end, east end, width
    base, step = 0.98, 0.79  # underside above the ground, height of a layer
    K.frame((61.05, 120.32, GRADE), 12)
    # piers, with anchor plates and the braces beside the west one
    for x0, x1 in ((a + 0.1, a + 1.1), (L - 0.6, L - 0.08)):
        K.mat("concL").box((x0, -0.1, -0.1), (x1, B + 0.12, base - 0.02))
        K.mat("steelD")
        for y in (0.35, 0.95, 1.55, 2.15):
            K.box(
                (x1 if x0 > 6 else x0 - 0.03, y - 0.04, 0.25), (x1 + 0.03 if x0 > 6 else x0, y + 0.04, 0.75)
            )
    K.mat("white")
    for y in (0.2, B - 0.2):
        for d in (0.0, 0.35):
            K.beam((a + 1.95 + d, y, 0), (a + 1.2 + d, y, base), 0.07)
    r, bay = 0.265, 0.97
    frames = (bay, 3.75, 6.5, 9.25, L - 0.1)
    Y = [0.4 + 0.547 * i for i in range(4)]
    for k in range(3):
        z0, z1 = base + step * k, base + step * (k + 1) - 0.035
        zc = (z0 + z1) / 2 + 0.01
        K.mat("white")
        for y in (0.05, B - 0.05):
            K.beam((a, y, z0 + 0.06), (L, y, z0 + 0.06), 0.1, 0.12)
            K.beam((a, y, z1 - 0.04), (L, y, z1 - 0.04), 0.1, 0.08)
            for x in (a + 0.05, *frames):
                K.beam((x, y, z0), (x, y, z1), 0.1 if x in (bay, a + 0.05, frames[-1]) else 0.08, 0.09)
            K.beam((a + 0.1, y, z0 + 0.12), (bay - 0.05, y, z1 - 0.08), 0.06)  # brace of the empty bay
        for x in (a + 0.05, *frames):
            K.beam((x, 0.05, z0 + 0.06), (x, B - 0.05, z0 + 0.06), 0.09, 0.12)
            K.beam((x, 0.05, z1 - 0.04), (x, B - 0.05, z1 - 0.04), 0.09, 0.08)
        K.box((L - 0.13, 0.05, z0 + 0.1), (L - 0.07, B - 0.05, z0 + 0.3))  # tube sheet, in two strips
        K.box((L - 0.13, 0.05, z1 - 0.26), (L - 0.07, B - 0.05, z1 - 0.06))
        for y in Y:
            K.mat("white").lathe(
                (bay + 0.12, y, zc),
                (L - 0.16, y, zc),
                [(0, 0.05), (0.004, 0.15), (0.012, 0.225), (0.026, r), (0.974, r), (0.988, 0.225), (1, 0.12)],
                20,
            )
            K.mat("steel").tube((L - 0.16, y, zc), (L + 0.16, y, zc), 0.05, 10)
            K.mat("steelD").cbox((L + 0.02, y, zc), (0.12, 0.13, 0.13))
            K.mat("black").tube((L + 0.02, y, zc + 0.06), (L + 0.02, y, zc + 0.17), 0.018, 8)
        # header across the east end, blind flange at its north end
        K.mat("pipeB").tube((L + 0.2, -0.5, zc), (L + 0.2, B - 0.2, zc), 0.055, 12)
        blind(K, (L + 0.2, B - 0.2, zc), (0, 1, 0), 0.06, 8)
        flange(K, (L + 0.2, -0.32, zc), (0, 1, 0), 0.055, 8)
        # name plates and hazard diamond on the north tube
        K.mat("blue").box((bay + 0.55, Y[3] + r - 0.02, zc + 0.02), (bay + 1.3, Y[3] + r + 0.012, zc + 0.15))
        K.box((bay + 0.55, Y[3] + r - 0.035, zc - 0.1), (bay + 1.3, Y[3] + r + 0.004, zc - 0.03))
    c = V(6.95, B - 0.02, base + 1.5 * step)
    for m, dx, dz in (("blue", 1, 0), ("red", 0, 1), ("white", -1, 0), ("yellow", 0, -1)):
        q = c + V(dx * 0.085, 0, dz * 0.085)
        K.mat(m).beam(q - V(0.06, 0, 0.06), q + V(0.06, 0, 0.06), 0.012, 0.12, up=(1, 0, -1))
    # riser at the south-east corner, down to a loop on the ground around the pier
    x, top = L + 0.2, base + 2.5 * step
    K.mat("pipeB").pipe([(x, -0.5, top), (x, -0.5, 0.35), (x + 0.1, B + 0.1, 0.22)], 0.055, 12, 2)
    blind(K, (x, -0.5, top + 0.12), UP, 0.06, 8)
    K.pipe(
        [(x, -0.5, 0.35), (x + 0.75, -0.5, 0.2), (x + 0.75, B + 0.2, 0.2), (x + 0.3, B + 0.2, 0.2)],
        0.055,
        12,
        2,
    )
    K.mat("black")
    for y in (0.3, 2.1):
        K.beam((x + 0.05, y, 0), (x + 0.05, y, 0.2), 0.07)
        K.beam((x + 0.75, y, 0), (x + 0.75, y, 0.14), 0.07)
    # upright post at the north-east corner
    K.mat("steelD").tube((L, B + 0.66, 0), (L, B + 0.66, 3.35), 0.13, 20)
    K.tube((L, B + 0.66, 0), (L, B + 0.66, 0.04), 0.24, 20)
    # black cabinet on the north side
    x0, x1, y = 8.1, 9.95, B + 0.28
    K.mat("black").box((x0, y, 0.55), (x1, y + 0.28, 1.8))
    for x in (x0 + 0.2, (x0 + x1) / 2, x1 - 0.2):
        K.beam((x, y + 0.14, 0), (x, y + 0.14, 0.55), 0.1)
    K.mat("steelD")
    for i in range(4):
        x = x0 + 0.05 + i * (x1 - x0 - 0.1) / 3
        K.beam((x, y + 0.29, 0.6), (x, y + 0.29, 1.75), 0.03, 0.02)
    for x in (x0 + 0.52, x0 + 1.13, x0 + 1.72):
        K.cbox((x, y + 0.3, 1.15), (0.03, 0.03, 0.2))
    K.mat("steel")
    for i in range(5):  # conduits out of its underside
        x = x0 + 0.25 + 0.33 * i
        K.pipe(
            [
                (x, y + 0.14, 0.55),
                (x, y + 0.14, 0.3),
                (x, y - 0.6 - 0.12 * i, 0.3),
                (x, y - 0.6 - 0.12 * i, 0),
            ],
            0.02,
            8,
        )
    # valve panel in front of the east end, 3.4 m long
    a, b, y0, y1, h = 8.75, 12.1, -0.95, -0.25, 2.0
    for x in (a, (a + b) / 2, b):
        for y in (y0, y1):
            K.mat("black").beam((x, y, 0), (x, y, h if y == y1 else 1.15), 0.08)
            K.mat("steelD").cbox((x, y, 0.02), (0.26, 0.26, 0.04))
        K.mat("black").beam((x, y0, 1.12), (x, y1, 1.12), 0.07)
    for y, z in ((y0, 1.12), (y1, 1.12), (y1, h - 0.04), (y1, 0.4)):
        K.beam((a, y, z), (b, y, z), 0.07)
    for i, z in enumerate((0.65, 0.95, 1.4, 1.7)):
        y = y1 - 0.12
        K.mat("steel").tube((a + 0.05, y, z), (b - 0.05, y, z), 0.028, 10)
        for j in range(4):
            x = a + 0.45 + 0.8 * j + 0.17 * (i % 2)
            K.mat("steel").cbox((x, y - 0.02, z), (0.13, 0.1, 0.1))
            K.mat(("red", "steelD", "blue", "steelD")[(i + j) % 4]).tube(
                (x, y - 0.07, z), (x, y - 0.16, z), 0.05, 10
            )
        for j in range(3):
            x = a + 0.7 + 0.95 * j
            if i < 3:
                K.mat("steel").tube((x, y, z), (x, y, (0.95, 1.4, 1.7)[i]), 0.018, 8)
    for j in range(3):  # gauges
        x = a + 0.6 + 1.0 * j
        K.mat("steelD").tube((x, y1 - 0.1, 1.9), (x, y1 - 0.17, 1.9), 0.08, 14)
        K.mat("white").tube((x, y1 - 0.17, 1.9), (x, y1 - 0.175, 1.9), 0.07, 14)
    # supply pipe along the ground, from the upright line at the main rack to the panel
    z = 0.35
    K.mat("bareF").pipe(
        [(1.35, -1.25, z), (12.7, -1.25, z), (12.7, -0.75, z), (12.7, -0.6, 0.95), (12.05, -0.4, 0.95)],
        0.057,
        12,
        1.6,
    )
    for x in (4.2, 7.0, 9.8, 12.2):
        K.mat("black").beam((x, -1.25, 0), (x, -1.25, z - 0.05), 0.09)
        K.cbox((x, -1.25, 0.015), (0.24, 0.24, 0.03))
        K.mat("steelD").tube((x - 0.025, -1.25, z), (x + 0.025, -1.25, z), 0.066, 12)
    K.frame()


COL["gasRust"] = (0.50, 0.34, 0.22)  # rusty edge of the gas store's posts
GAS_YAW = 10.3  # both stacks of the west gas store
GAS_FRONT = (15.0, 108.89, 0), 10.0  # start and yaw of the pipe rack along their south side
GAS_BASE, GAS_STEP, GAS_L, GAS_B = 3.45, 0.79, 11.47, 2.44  # underside, layer height, length, width


def tube_stack(K, x, y, layers):
    """Stack of tube frames, four gas tubes each, on two concrete piers; x, y = its middle.

    Corners, layers and cross frames measured in the aerials of 7 and 13 December 2026, the recessed end
    plates and the brown strips from one of 25 November. The fittings in the open east bay are simplified."""
    K.frame((x, y, GAS_BASE), GAS_YAW)
    T = np.eye(4)
    T[:3, 3] = -GAS_L / 2, -GAS_B / 2, 0
    K.T = K.T @ T
    length, B, r, inner = GAS_L, GAS_B, 0.265, GAS_L - 1.0
    middle = (2.55, 5.35, 8.1)
    for x0 in (0.15, length - 0.75):
        K.mat("concL").box((x0, 0, -2.2), (x0 + 0.6, B, -0.01))
        K.mat("steelD")
        for v in (0.12, B - 0.12):
            K.cbox((x0 + 0.3, v, 0.0), (0.5, 0.2, 0.04))
    Y = [0.4 + 0.547 * i for i in range(4)]
    for k in range(layers):
        z0, z1 = GAS_STEP * k, GAS_STEP * (k + 1) - 0.03
        zc = (z0 + z1) / 2
        for v, out in ((0.05, -1), (B - 0.05, 1)):
            K.mat("white").beam((0, v, z0 + 0.05), (length, v, z0 + 0.05), 0.08, 0.1)
            if k == layers - 1:
                K.beam((0, v, z1 - 0.03), (length, v, z1 - 0.03), 0.08, 0.07)
            for u in (0.05, 0.36, *middle, inner, length - 0.05):
                K.beam((u, v, z0), (u, v, z1), 0.1 if u in (0.05, inner, length - 0.05) else 0.08, 0.09)
            K.mat("gasRust")
            for u in (0.36, inner):  # bare edge of the posts next to the tubes
                K.cbox((u + 0.01, v + out * 0.052, (z0 + z1) / 2), (0.075, 0.012, z1 - z0))
            K.mat("steel").tube((0.2, v + out * 0.02, zc - 0.12), (0.2, v + out * 0.02, zc + 0.12), 0.045, 10)
            K.mat("white").tube((0.2, v - out * 0.1, zc), (0.2, v + out * 0.09, zc), 0.07, 12)
        K.mat("white")
        for u in (0.05, inner, length - 0.05):
            K.beam((u, 0.05, z0 + 0.05), (u, B - 0.05, z0 + 0.05), 0.09, 0.1)
            K.beam((u, 0.05, z1 - 0.04), (u, B - 0.05, z1 - 0.04), 0.09, 0.08)
        for u in middle:
            K.beam((u, 0.05, z0 + 0.05), (u, B - 0.05, z0 + 0.05), 0.07, 0.08)
        K.mat("grey").box((0.15, 0.1, z0 + 0.1), (0.17, B - 0.1, z1 - 0.08))  # end plate, set back
        for v in Y:
            K.mat("white").lathe(
                (0.4, v, zc),
                (inner - 0.06, v, zc),
                [(0, 0.05), (0.004, 0.15), (0.012, 0.225), (0.026, r), (0.974, r), (0.988, 0.225), (1, 0.12)],
                20,
            )
            # neck, valve and its handle in the open bay
            K.mat("steel").tube((inner - 0.06, v, zc), (length - 0.22, v, zc), 0.035, 10)
            K.lathe(
                (inner + 0.2, v, zc),
                (inner + 0.42, v, zc),
                [(0, 0.04), (0.2, 0.075), (0.8, 0.075), (1, 0.04)],
                10,
            )
            K.mat("steelD").tube((inner + 0.31, v, zc), (inner + 0.31, v, zc + 0.17), 0.015, 8)
            K.beam((inner + 0.31, v - 0.09, zc + 0.17), (inner + 0.31, v + 0.09, zc + 0.17), 0.03, 0.015)
        # header of the layer across the bay, and the flexible hose from its end to the riser
        K.mat("steel").tube((length - 0.22, 0.2, zc), (length - 0.22, B - 0.2, zc), 0.045, 12)
        blind(K, (length - 0.22, B - 0.2, zc), (0, 1, 0), 0.045, 6)
        K.mat("steel").pipe(
            [
                (length - 0.22, 0.3, zc),
                (length + 0.2, 0.3, zc + 0.02),
                (length + 0.34, 0.14, zc - 0.2),
                (length + 0.2, 0.0, zc - 0.42),
                (length + 0.09, -0.02, zc - 0.44),
            ],
            0.04,
            12,
            3,
        )
        flange(K, (length + 0.09, 0.42, zc), UP, 0.05, 6)
    top = GAS_STEP * layers - 0.03
    K.mat("steel").tube((length + 0.09, 0.0, -0.3), (length + 0.09, 0.0, top - 0.25), 0.05, 12)  # risers
    K.tube((length + 0.09, 0.42, -0.3), (length + 0.09, 0.42, top - 0.25), 0.05, 12)
    K.mat("white").beam((inner, B / 2, top - 0.04), (length, B / 2, top - 0.04), 0.09, 0.08)
    # thin straps over the uppermost tubes
    zc = GAS_STEP * (layers - 1) + (GAS_STEP - 0.03) / 2
    turn = [math.radians(a) for a in range(10, 171, 20)]
    for u in middle:
        K.mat("alu").tube((u, 0.05, zc + 0.29), (u, B - 0.05, zc + 0.29), 0.012, 8)
        for v in Y:
            K.pipe([(u, v - 0.275 * math.cos(a), zc + 0.275 * math.sin(a)) for a in turn], 0.012, 8, 2)
    K.frame()


def tubing_panel(K, a, b, z0, z1, seed, reds=()):
    """Upright black frame with instrument tubing and small valves; a, b = its ends seen from the west,
    reds = places of the red actuators, as fractions of its length. Frame measured, tubing laid out freely."""
    a, b = V(*a, 0), V(*b, 0)
    d, length = unit(b - a), np.linalg.norm(b - a)
    out = V(d[1], -d[0], 0)
    rng = np.random.default_rng(seed)

    def P(s, z, o=0.0):
        return a + d * s + out * o + UP * z

    K.mat("black")
    for s in (0, length):
        K.beam(P(s, ground(*P(s, 0)[:2])), P(s, z1), 0.09)
        K.cbox(P(s, ground(*P(s, 0)[:2]) + 0.015), (0.26, 0.26, 0.03))
    for z in (z0, z1):
        K.beam(P(0, z), P(length, z), 0.09)
    rows = np.linspace(z0 + 0.22, z1 - 0.18, 4)
    for z in rows[:3]:
        K.mat("black").beam(P(0, z + 0.07), P(length, z + 0.07), 0.04)
    count = int(length / 0.26)
    for i in range(count):
        s = 0.18 + (length - 0.36) * i / (count - 1)
        lo, hi = sorted(rng.choice(4, 2, replace=False))
        turn = 0.1 * (1 if i % 2 else -1)
        K.mat(("steelD", "steel", "dark")[i % 3]).pipe(
            [
                P(s, z0 - 0.35 if i % 4 == 0 else rows[lo], 0.07),
                P(s, rows[hi] - 0.1, 0.07),
                P(s + turn, rows[hi] - 0.02, 0.07),
                P(s + turn, z1 - 0.06, 0.07),
            ],
            0.014,
            8,
        )
        small_valve(K, P(s, (rows[lo] + rows[hi]) / 2 - 0.1, 0.07), UP, 0.028, "steelD")
    for z in rows:
        K.mat("steel").tube(P(0.1, z, 0.05), P(length - 0.1, z, 0.05), 0.014, 8)
    K.mat("steel")
    for s in (0.62, 0.78):  # two gauges
        c = P(length * s, z0 + 0.12, 0.08)
        K.mat("steel").tube(c, c + out * 0.05, 0.065, 14)
        K.mat("white").tube(c + out * 0.05, c + out * 0.055, 0.056, 14)
    for f in reds:
        c = P(length * f, z0 + 0.62, 0.17)
        K.mat("red").lathe(c, c + UP * 0.42, [(0, 0.06), (0.06, 0.085), (0.94, 0.085), (1, 0.06)], 14)
        K.mat("steel").tube(c - UP * 0.32, c + UP * 0.02, 0.03, 10)
        K.lathe(c - UP * 0.24, c - UP * 0.06, [(0, 0.035), (0.25, 0.07), (0.75, 0.07), (1, 0.035)], 10)


def west_manifold(K):
    """West side of the gas store: two tubing panels, the low valve line in front of them, and the dark drum
    with its pale pipe. Places from four aerials; the drum fits all four, the valves are laid out freely."""
    tubing_panel(K, (12.89, 115.23), (13.32, 113.3), 2.45, 3.85, 1)
    tubing_panel(K, (12.98, 110.98), (13.54, 108.32), 2.75, 4.15, 2, (0.42, 0.93))
    a, b = V(12.6, 115.6, 0), V(13.62, 107.95, 0)
    d, length = unit(b - a), np.linalg.norm(b - a)
    out = V(d[1], -d[0], 0)
    z = 1.95

    def P(s, h, o=0.0):
        return a + d * s + out * o + UP * h

    for s in np.linspace(0.1, length - 0.1, 7):
        g = ground(*P(s, 0)[:2])
        K.mat("black").beam(P(s, g + 0.03, -0.22), P(s, g + 0.03, 0.22), 0.1, 0.06)
        for o in (-0.2, 0.2):
            K.beam(P(s, g, o), P(s, z - 0.12, o), 0.07)
        K.beam(P(s, z - 0.12, -0.24), P(s, z - 0.12, 0.24), 0.07)
    for o in (-0.2, 0.2):
        K.mat("black").beam(P(0, z - 0.2, o), P(length, z - 0.2, o), 0.05, 0.08)
    for o, h, r in ((-0.12, z, 0.045), (0.1, z - 0.02, 0.055)):
        K.mat("bareF").tube(P(0, h, o), P(length, h, o), r, 14)
        blind(K, P(length, h, o), d, r, 6)
        blind(K, P(0, h, o), -d, r, 6)
    for i in range(14):
        s = 0.45 + i * (length - 0.9) / 13
        small_valve(K, P(s, z, -0.12), d, 0.045, ("steelD", "black", "steelD", "blue")[i % 4])
        if i % 2:
            hand_valve(K, P(s, z - 0.02, 0.1), d, 0.055, "steelD")
        else:
            flange(K, P(s, z - 0.02, 0.1), d, 0.055, 6)
    for s in (1.6, 4.2, 6.4):  # bright filter bodies on the west rail
        K.mat("steel").lathe(
            P(s - 0.19, z + 0.16, 0.2),
            P(s + 0.19, z + 0.16, 0.2),
            [(0, 0.05), (0.15, 0.1), (0.85, 0.1), (1, 0.05)],
            16,
        )
        for e in (-0.12, 0.12):
            K.tube(P(s + e, z - 0.02, 0.1), P(s + e, z + 0.14, 0.18), 0.02, 8)
    c = V(11.78, 112.28, 0)
    g = ground(*c[:2])
    K.mat("steelD").lathe(
        c + UP * g, c + UP * 2.66, [(0, 0.4), (0.02, 0.45), (0.94, 0.45), (0.97, 0.47), (1, 0.45)], 32
    )
    for t in (0.36, 0.68):
        K.tube(c + UP * (g + 1.0 * t), c + UP * (g + 1.0 * t + 0.035), 0.463, 32)
    K.mat("bareF").pipe(
        [(14.3, 112.95, 2.98), (13.15, 112.5, 2.96), (11.95, 112.16, 2.86), (11.86, 112.14, 2.6)],
        0.065,
        16,
        2,
    )
    flange(K, (11.86, 112.14, 2.7), UP, 0.065, 6)


def gas_link(K):
    """Pipes between the west end of the main rack and the corner of the gas store. The two upper pipes and
    the hoops they end in are from the aerials of 7 and 13 December 2026; how the lower lines join is
    a guess."""
    at, d = on_rack, RACK_D
    end = -2.72
    lagged_pipe(K, 2.3, 6.42, end, -0.5, ((-1.15, -0.5),), (-1.9,), 0.18, 0.13)
    K.mat("bareF").tube(at(end, 1.87, 6.4), at(-0.6, 1.87, 6.4), 0.084, 14)
    for v, r, o in ((2.3, 0.075, 0.0), (1.87, 0.06, -0.24)):
        blind(K, at(end, v, 6.41), -d, 0.13 if o == 0 else 0.084, 8)
        foot = at(end + 0.3, v, 6.4)
        top = V(25.72 + 0.6 * o, 111.05 + 0.1 * o, 7.0)
        K.mat("steel").pipe(
            [
                foot,
                V(foot[0], foot[1], 7.5 + 0.5 * o),
                V(top[0], top[1] - 0.05, 7.5 + 0.5 * o),
                V(top[0], top[1], 6.9),
            ],
            r,
            14,
            4,
        )
        flange(K, foot + UP * 0.3, UP, r, 6)
    for v in (1.87, 2.3):
        flange(K, at(-0.75, v, 6.41), d, 0.13 if v == 2.3 else 0.084, 8)
    # lines of the lower level, straight on to an upright manifold beside the front rack's last post
    m = V(25.62, 110.62, 0)
    u, v = float((m - RACK_W) @ d), float((m - RACK_W) @ RACK_N)
    K.mat("bareF").pipe(
        [
            at(-0.6, 1.04, 6.4),
            at(-0.85, 1.04, 6.4),
            at(-0.85, 1.04, 5.15),
            at(u, 1.04, 5.15),
            at(u, v, 5.15),
        ],
        0.084,
        14,
        2.2,
    )
    flange(K, at(-0.85, 1.04, 5.75), UP, 0.084, 8)
    flange(K, at(-1.6, 1.04, 5.15), d, 0.084, 8)
    for y, r, z in ((1.66, 0.04, 4.81), (2.15, 0.04, 4.81), (1.4, 0.018, 4.81)):
        K.mat("bareF").pipe([at(-0.68, y, z), at(u + 0.03 * y, y, z), at(u + 0.03 * y, v, z - 0.1)], r, 12, 3)
    K.mat("bareF").tube(m + UP * 2.2, m + UP * 5.3, 0.075, 16)
    blind(K, m + UP * 5.3, UP, 0.075, 6)
    for z in (4.5, 3.05):
        flange(K, m + UP * z, UP, 0.075, 6)
    # the three thin lines of the front rack go on under the main rack and up to its lower level
    o, yaw = V(*GAS_FRONT[0]), math.radians(GAS_FRONT[1])
    p, n = V(math.cos(yaw), math.sin(yaw), 0), V(-math.sin(yaw), math.cos(yaw), 0)
    for i, (y0, y1, r) in enumerate(((0.02, 1.66, 0.022), (0.14, 2.15, 0.03), (0.28, 1.4, 0.022))):
        a, b = o + p * 11.8 + n * y0 + UP * 4.1, o + p * (14.5 + 0.14 * i) + n * y0 + UP * 4.1
        w = float((b - RACK_W) @ d)
        K.mat("bareF").pipe([a, b, b + UP * 0.9, at(w, y1, 5.0), at(w, y1, 4.83)], r, 12, 3)


def gas_front(K):
    """Pipe rack along the south side of the west gas store, with its white boxes, and the valve stand and
    grey bottle at its west end. From the aerials of 7 December 2026: posts, pipes and boxes to about 0.2 m,
    the tubing of the stand is laid out freely. An unclear brown object near the east end is left out."""
    K.frame(*GAS_FRONT)
    low, main = (1.22, 2.34), (4.37, 6.3, 8.02, 9.85, 11.17)
    for u in (*low, *main):
        top = 2.75 if u in low else 4.05
        K.mat("black").beam((u, 0, GRADE), (u, 0, top), 0.14)
        K.cbox((u, 0, GRADE + 0.02), (0.32, 0.3, 0.04))
        for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            K.tube((u + 0.12 * i, 0.11 * j, GRADE + 0.03), (u + 0.12 * i, 0.11 * j, GRADE + 0.08), 0.018, 6)
    for u in main:
        for z in (4.02, 3.53, 3.2):
            K.mat("black").beam((u, -0.05, z), (u, 0.42, z), 0.08, 0.07)
        K.beam((u, 0.4, 3.16), (u, 0.4, 4.05), 0.08)
        K.beam((u, 0.05, GRADE + 0.5), (u, 0.55, GRADE + 0.03), 0.07)
    # the two larger pipes: bare lengths between black lagging
    for z, bare in (
        (3.7, ((4.66, 5.88), (6.42, 6.95), (8.2, 9.55))),
        (3.37, ((4.6, 5.8), (6.42, 7.6), (8.15, 10.2))),
    ):
        K.mat("bareF").tube((3.3, 0.18, z), (10.8, 0.18, z), 0.1, 18)
        blind(K, (3.3, 0.18, z), (-1, 0, 0), 0.1, 8)
        edges = [3.45, *(e for p in bare for e in p), 10.6]
        for a, b in zip(edges[::2], edges[1::2]):
            K.mat("black").lathe(
                (a, 0.18, z), (b, 0.18, z), [(0, 0.105), (0.01, 0.128), (0.99, 0.128), (1, 0.105)], 18
            )
        for u in main:
            K.mat("steelD").tube((u - 0.03, 0.18, z), (u + 0.03, 0.18, z), 0.136, 18)
    # the lower one turns down at its east end into a pale pipe near the ground, the upper one joins a riser
    K.mat("bareF").pipe(
        [(9.3, -0.14, 2.2), (10.72, -0.14, 2.2), (10.72, -0.14, 3.37), (10.72, 0.18, 3.37)],
        0.075,
        16,
        1.8,
    )
    blind(K, (9.3, -0.14, 2.2), (-1, 0, 0), 0.075, 6)
    blind(K, (10.82, 0.18, 3.7), (1, 0, 0), 0.1, 8)
    flange(K, (10.72, -0.14, 2.75), UP, 0.075, 6)
    for u in main[3:]:
        K.mat("black").beam((u, -0.12, 2.09), (u, 0, 2.09), 0.08, 0.06)
    # three thin lines on top, with small valves; at the west end they turn down
    for i, (v, r) in enumerate(((0.02, 0.022), (0.14, 0.03), (0.28, 0.022))):
        w = 1.0 + 0.25 * i
        K.mat("bareF").pipe([(w - 0.18, 0.3, 3.55), (w, v, 4.1), (11.9, v, 4.1)], r, 12, 3)
        for u in ((4.0, 6.75), (3.3, 5.1, 7.05), (5.9, 8.6))[i]:
            small_valve(K, (u, v, 4.1), (1, 0, 0), r + 0.01, "steelD")
    for u in (2.35, 3.3):
        K.mat("steelD").beam((u, 0.0, 4.05), (u, 0.45, 4.05), 0.05, 0.05)
    # boxes on single posts in front of the rack
    for u in (6.9, 7.8, 8.85):
        K.mat("white").box((u - 0.33, -0.5, 2.36), (u + 0.33, -0.2, 3.12))
        K.hexa(
            [
                (u - 0.36, -0.54, 3.12),
                (u + 0.36, -0.54, 3.12),
                (u + 0.36, -0.18, 3.12),
                (u - 0.36, -0.18, 3.12),
                (u - 0.36, -0.54, 3.15),
                (u + 0.36, -0.54, 3.15),
                (u + 0.36, -0.18, 3.21),
                (u - 0.36, -0.18, 3.21),
            ]
        )
        K.mat("steelD").box((u - 0.006, -0.508, 2.4), (u + 0.006, -0.5, 3.1))  # gap between its doors
        for z in (2.5, 2.98):
            for s in (-0.31, 0.31):
                K.cbox((u + s, -0.508, z), (0.03, 0.016, 0.09))
        K.mat("steel").tube((u + 0.05, -0.5, 2.7), (u + 0.05, -0.53, 2.7), 0.022, 10)
        K.beam((u, -0.35, GRADE), (u, -0.35, 2.36), 0.09)
        K.cbox((u, -0.35, GRADE + 0.015), (0.28, 0.28, 0.03))
        K.mat("steelD")
        for s in (-0.2, 0.0, 0.2):
            K.pipe(
                [(u + s, -0.3, 2.36), (u + s, -0.3, 2.12), (u + s, 0.12, 2.05), (u + s, 0.12, 3.2)], 0.016, 8
            )
    K.mat("grey").box((5.45, -0.42, 2.3), (6.05, -0.16, 3.05))
    K.mat("white").beam((5.7, -0.44, 2.2), (5.7, -0.44, 3.1), 0.06, 0.04)
    for u in (5.5, 6.0):
        K.mat("black").beam((u, -0.29, GRADE), (u, -0.29, 2.3), 0.07)
    # valve stand: low frame, two supply lines with valves, red hoses
    K.mat("black")
    for v in (-0.5, 0.12):
        for z in (1.62, 2.6):
            K.beam((0.6, v, z), (3.2, v, z), 0.07)
        for u in (0.62, 3.18):
            K.beam((u, v, GRADE), (u, v, 2.62), 0.07)
    for u in (0.62, 1.9, 3.18):
        for z in (1.62, 2.6):
            K.beam((u, -0.5, z), (u, 0.12, z), 0.06)
    for i, (v, z) in enumerate(((-0.4, 1.82), (-0.18, 2.02), (-0.36, 2.3), (0.02, 2.36))):
        K.mat("bareF").tube((0.45, v, z), (3.35 + 0.3 * (i == 0), v, z), 0.03, 12)
        for j in range(5):
            u = 0.75 + 0.55 * j + 0.13 * i
            small_valve(K, (u, v, z), (1, 0, 0), 0.034, ("steelD", "steelD", "black", "red")[(i + 2 * j) % 4])
            if j % 2 == i % 2:
                flange(K, (u + 0.24, v, z), (1, 0, 0), 0.03, 6)
    for i in range(6):
        u = 1.75 + 0.2 * i
        K.mat("red").pipe(
            [
                (u, -0.4, 1.86 + 0.05 * (i % 2)),
                (u + 0.06, -0.56, 2.2),
                (u + 0.2, -0.5, 2.62 + 0.06 * (i % 3)),
                (u + 0.32, -0.2, 2.74),
                (u + 0.3, 0.02, 2.4),
            ],
            0.024,
            10,
            5,
        )
    for u, v in ((2.75, -0.62), (2.98, -0.6)):  # two thin uprights with a hooked end
        K.mat("steel").pipe([(u, v, GRADE), (u, v, 4.35), (u + 0.1, v, 4.5), (u + 0.22, v, 4.4)], 0.02, 10, 3)
        small_valve(K, (u, v, 3.2), UP, 0.026, "steelD")
        K.mat("black").beam((u, v, 2.6), (u, -0.5, 2.6), 0.04)
    K.frame()
    bottle(K, 14.7, 108.62, 2.65, 0.28)
    for k in range(10):  # bollards along the north side
        x, y = 24.25 - 1.1444 * k, 117.87 - 0.2 * k
        g = ground(x, y)
        K.mat("white").tube((x, y, g), (x, y, g + 1.05), 0.08, 14)
    for k in range(5):  # and from the south-west corner along the south end, with dark caps
        x, y = 9.7 + 1.17 * k, 106.15 + 0.17 * k
        g = ground(x, y)
        K.mat("white").tube((x, y, g), (x, y, g + 1.02), 0.08, 14)
        K.mat("dark").lathe((x, y, g + 1.02), (x, y, g + 1.09), [(0, 0.085), (0.6, 0.085), (1, 0.05)], 14)


RACK_W, RACK_E = V(28.34, 108.0, 0), V(62.94, 115.25, 0)  # front chord of the pipe rack behind the canopies
RACK_L = np.linalg.norm(RACK_E - RACK_W)
RACK_D = unit(RACK_E - RACK_W)
RACK_N = V(-RACK_D[1], RACK_D[0], 0)


def on_rack(u, v, z):
    """Point on the main rack: u along its front chord from the west end, v north of it, z height."""
    return RACK_W + RACK_D * u + RACK_N * v + UP * z


def rack_frame(K):
    """Steel of the main rack: five box trusses of 6.6 m, end to end on I-section columns.

    Members triangulated from 25 November, 30 November and 7 December (within 0.1 m). The top is open: cross
    beams at the thirds, no diagonals. The rear face is only clear for the east truss (ground photo from the
    north-east); the other four are taken to be the same."""
    at, high, low, w = on_rack, 6.05, 4.62, 2.62
    for a, b in ((0.41, 7.02), (7.5, 14.1), (14.6, 21.14), (21.69, 28.32), (28.87, RACK_L + 0.08)):
        K.mat("black")
        for v in (0, w):
            for z in (low, high):
                K.beam(at(a, v, z), at(b, v, z), 0.22, 0.24)
            for u in (a, b):
                K.beam(at(u, v, low), at(u, v, high), 0.2)
        for k in range(4):  # cross beams, open sections with a groove along the top
            u = a + (b - a) * k / 3
            K.beam(at(u, 0, high - 0.01), at(u, w, high - 0.01), 0.2, 0.2)
            K.beam(at(u, 0, low), at(u, w, low), 0.18, 0.2)
        for u in (a + 1.5, b - 1.6):
            K.beam(at(u, 0, low), at(u, 0, high), 0.18)
        for p, q in ((1.35, 0.2), (1.95, 3.15), (4.6, 3.4), (5.15, 6.4)):  # top end, foot
            K.beam(at(a + p, 0, high - 0.1), at(a + q, 0, low + 0.1), 0.14, 0.16)
        for p, q in ((1.6, 0.2), (1.75, 3.2), (4.75, 3.4), (4.9, 6.4)):
            K.beam(at(a + p, w, high - 0.1), at(a + q, w, low + 0.1), 0.14, 0.16)
        K.mat("steelD")
        for u, v in ((a + 3.27, 0), (a + 3.3, w)):  # gussets at the foot of the middle pair
            K.beam(at(u - 0.3, v - 0.09, low + 0.2), at(u + 0.3, v - 0.09, low + 0.2), 0.02, 0.2)
        for u in (a, b):
            K.bolts(at(u, 0, high - 0.32), RACK_N, 0.05, 4, 0.115, 0.035)
    for u in (0.4, 5.6, 11.85, 18.85, 23.83, 26.2, RACK_L - 0.4):
        for v in (0, w):
            K.mat("black").ibeam(at(u, v, GRADE), at(u, v, low - 0.1), 0.3, 0.3)
            K.beam(at(u, v, GRADE + 0.13), at(u, v, GRADE + 0.16), 0.46)
            K.mat("concL").beam(at(u, v, GRADE - 0.1), at(u, v, GRADE + 0.12), 0.75)
            K.mat("steel").bolts(at(u, v, GRADE + 0.15), UP, 0.27, 4, 0.03, 0.05)


def lagged_pipe(K, v, z, a, b, bare, clamps, r, core):
    """Insulated pipe along the rack from a to b: black lagging of radius r, bare lengths of the steel pipe
    (radius core) with their weld rings, and pale clamp bands round the lagging."""
    at, d = on_rack, RACK_D
    K.mat("bareF").tube(at(a, v, z), at(b, v, z), core, 18)
    ends = [a, *(u for pair in bare for u in pair), b]
    for u0, u1 in zip(ends[::2], ends[1::2]):
        if u1 - u0 > 0.05:
            K.mat("black").lathe(
                at(u0, v, z),
                at(u1, v, z),
                [(0, core), (0, r - 0.01), (0.01, r), (0.99, r), (1, r - 0.01), (1, core)],
                18,
            )
    for u0, u1 in bare:
        n = max(1, round((u1 - u0) / 0.75))
        K.mat("bareF")
        for u in (u0 + 0.06, u1 - 0.06):  # end collar of the lagging
            K.tube(at(u - 0.05, v, z), at(u + 0.05, v, z), core + 0.02, 18)
        K.mat("pipeB")
        for k in range(1, n + 1):
            weld(K, at(u0 + (u1 - u0) * k / (n + 1), v, z), d, core, 18)
    for u in clamps:
        K.mat("concL").tube(at(u - 0.035, v, z), at(u + 0.035, v, z), r + 0.012, 18)
        K.mat("steel").cbox(at(u, v, z + r + 0.03), (0.07, 0.05, 0.06))


def rack_pipes(K):
    """Pipes on the top of the main rack. Lengths, joints, clamps, ends and the two loops to the north are
    read from 7 December and triangulated with 25 and 30 November; sizes from their width in the pictures."""
    at, d, n = on_rack, RACK_D, RACK_N
    # front header, with a flanged valve near its middle and a valved stub under each bare length
    bare = (
        (0.14, 1.79),
        (3.08, 3.89),
        (5.48, 8.71),
        (10.53, 11.87),
        (12.48, 13.48),
        (15.0, 15.96),
        (17.34, 18.13),
        (19.59, 20.57),
        (22.14, 25.39),
        (25.97, 27.71),
        (29.31, 30.32),
        (31.59, 32.62),
        (33.89, 34.95),
    )
    v, z = 0.18, 6.46
    lagged_pipe(K, v, z, 0.14, 34.95, bare, (2.5, 9.65, 14.06, 31.06, 33.29), 0.225, 0.178)
    blind(K, at(0.1, v, z), -d, 0.178, 12)
    blind(K, at(35.0, v, z), d, 0.178, 12)
    flange(K, at(23.53, v, z), d, 0.178, 12)
    K.mat("steelD").tube(at(10.95, v, z), at(11.45, v, z), 0.2, 18)  # valve
    for u in (10.9, 11.5):
        ring(K, at(u, v, z), d, 0.19, 0)
    K.mat("steel").bolts(at(11.2, v, z), d, 0.245, 10, 0.33, 0.04)
    K.tube(at(11.2, v, z), at(11.2, v, z + 0.36), 0.05, 12)
    K.mat("grey").cbox(at(11.2, v, z + 0.42), (0.26, 0.2, 0.16))
    # thin line, medium line and the shorter one behind it
    K.mat("bareF").pipe(  # turns north at the east end and crosses to the gas container
        [
            at(-0.55, 0.6, 6.42),
            at(35.2, 0.6, 6.42),
            at(35.28, 0.6, 6.82),
            at(35.34, 4.15, 6.82),
            at(35.34, 4.15, 4.35),
        ],
        0.04,
        12,
        3,
    )
    K.tube(at(-0.6, 1.04, 6.4), at(36.75, 1.04, 6.4), 0.084, 14)
    blind(K, at(36.75, 1.04, 6.4), d, 0.084, 8)
    for u in (0.03, 12.18):
        flange(K, at(u, 1.04, 6.4), d, 0.084, 8)
    K.mat("bareF").pipe(
        [
            at(-0.6, 1.87, 6.4),
            at(17.95, 1.87, 6.4),
            at(17.94, 1.95, 7.0),
            at(17.94, 3.35, 7.0),
            at(17.94, 3.35, 6.2),
        ],
        0.084,
        14,
        2.6,
    )
    flange(K, at(17.5, 1.87, 6.4), d, 0.084, 8)
    K.mat("pipeB")
    for u in np.arange(3.1, 35, 3.3):
        weld(K, at(u, 1.04, 6.4), d, 0.084, 14)
        if u < 17:
            weld(K, at(u + 0.4, 1.87, 6.4), d, 0.084, 14)
    # rear header in two lengths; the second starts under the other loop
    lagged_pipe(K, 2.3, 6.42, -0.5, 17.55, ((-0.5, 0.7), (6.2, 6.45), (11.7, 12.35)), (9.0,), 0.18, 0.13)
    lagged_pipe(K, 2.3, 6.42, 18.2, 23.75, ((18.2, 18.6), (23.4, 23.75)), (21.14,), 0.18, 0.13)
    for u in (0.3, 11.95):
        flange(K, at(u, 2.3, 6.42), d, 0.13, 8)
    blind(K, at(23.78, 2.3, 6.42), d, 0.13, 8)
    K.mat("bareF").pipe([at(18.3, 2.3, 6.45), at(18.3, 2.35, 7.0), at(18.29, 3.6, 7.0)], 0.09, 14, 2.4)
    flange(K, at(18.3, 2.3, 6.68), UP, 0.09, 8)
    # thin vent line behind the rear chord, fed from the top of the two tank feeds
    for u0, u1, f0, f1 in ((9.4, 14.6, 7.2, 9.35), (28.15, 21.3, 26.7, 28.15)):
        s = np.sign(u1 - u0) * 0.05
        K.mat("bareF").pipe(
            [at(f0, 2.8, 7.2), at(f1, 2.93, 7.2), at(f1 + s, 2.93, 6.3), at(u1, 2.9, 6.3)], 0.028, 12, 3
        )
    K.pipe([at(15.4, 2.97, 6.3), at(17.6, 2.97, 6.3)], 0.028, 12)
    # branch of the medium line that crosses to the north beside the finned panel, west end (7 December)
    K.mat("bareF").pipe(
        [
            at(0.67, 1.04, 6.45),
            at(0.67, 1.04, 6.78),
            at(0.77, 4.27, 6.78),
            at(0.87, 9.1, 6.78),
            at(0.87, 9.1, 5.6),
        ],
        0.084,
        14,
        2.2,
    )
    flange(K, at(0.68, 1.42, 6.78), n, 0.084, 8)
    for u, v in ((0.87, 8.85), (0.83, 6.9)):  # its posts; the foot of the second one is hidden
        K.mat("black").beam(at(u, v, GRADE), at(u, v, 6.62), 0.2)
        K.beam(at(u - 0.2, v, 6.65), at(u + 0.2, v, 6.65), 0.12, 0.08)
        K.beam(at(u, v, GRADE), at(u, v, GRADE + 0.04), 0.45)
        K.mat("steelD").tube(at(u, v - 0.03, 6.78), at(u, v + 0.03, 6.78), 0.095, 14)

    K.mat("pipeB")
    for v in (2.5, 5.6):
        weld(K, at(0.7 + 0.03 * v, v, 6.78), n, 0.084, 14)
    # shoes of the pipes on the cross beams
    K.mat("steelD")
    for a, b in ((0.41, 7.02), (7.5, 14.1), (14.6, 21.14), (21.69, 28.32), (28.87, 35.43)):
        for k in range(4):
            u = a + (b - a) * k / 3
            for y, r, end in (
                (0.18, 0.225, 35),
                (0.6, 0.04, 36),
                (1.04, 0.084, 36),
                (1.87, 0.084, 17),
                (2.3, 0.18, 23.7),
            ):
                if u < end:
                    K.beam(at(u, y, 6.14), at(u, y, 6.44 - 0.75 * r), 0.12, 1.3 * r)


def rack_lower(K):
    """Lower level of the main rack: four long lines, drops from the front header with their valves, and
    bundles of five thin tubes crossing the rack beside its columns.

    The four lines, their sleeves and small capped valves (one of each per generator) are read from an
    undated aerial close-up of the rack's west end, 7 mm per pixel, which has the same joints as December.
    That they run the whole length is a guess, and so are the valves on the drops. Bundles: striped patches
    in the pictures of 25 and 30 November and 7 December."""
    at, d, n, z = on_rack, RACK_D, RACK_N, 4.76
    bays = (*(1.41 + 2.37 * i for i in range(4)), *(29.95 + 2.35 * i for i in range(3)))
    for v, r in ((1.18, 0.018), (1.4, 0.018), (1.66, 0.04), (2.15, 0.04)):
        K.mat("bareF").tube(at(-0.7, v, z + 0.05), at(34.9, v, z + 0.05), r, 12)
        if r > 0.03:
            for u in (-0.72, 34.9):
                ring(K, at(u, v, z + 0.05), d, r, 6)
    for u in bays:
        for v, o in ((1.66, -0.18), (2.15, -0.7)):  # sleeves
            K.mat("pipeB").lathe(
                at(u + o - 0.22, v, z + 0.05),
                at(u + o + 0.22, v, z + 0.05),
                [(0, 0.04), (0.08, 0.064), (0.92, 0.064), (1, 0.04)],
                14,
            )
        for v, o in ((1.18, 0.0), (1.4, -0.33)):  # small upright valves with a round cap
            c = at(u + o, v, z + 0.05)
            K.mat("steel").tube(c - d * 0.09, c + d * 0.09, 0.032, 12)
            K.tube(c, c + UP * 0.12, 0.022, 12)
            K.lathe(c + UP * 0.12, c + UP * 0.2, [(0, 0.05), (0.5, 0.065), (1, 0.03)], 14)
    for i, u in enumerate((1.1, 3.43, 8.25, 13.0, 15.5, 17.72, 20.1, 24.9, 26.9, 29.8, 32.1, 34.4)):
        m = ("steelD", "steel", "steelD")[i % 3]
        K.mat("bareF").pipe(
            [at(u, 0.18, 6.3), at(u, 0.18, 5.05), at(u, 0.95, 5.05), at(u, 0.95, 4.85)], 0.05, 12, 1.8
        )
        flange(K, at(u, 0.18, 6.05), UP, 0.05, 6)
        small_valve(K, at(u, 0.18, 5.62), UP, 0.055, m)
        flange(K, at(u, 0.62, 5.05), n, 0.05, 6)
        K.mat("steel").pipe(
            [at(u + 0.09, 0.18, 5.8), at(u + 0.3, 0.12, 5.8), at(u + 0.34, 0.1, 4.8)], 0.014, 8
        )
    for u in (1.67, 5.29, 9.1, 10.3, 12.5, 17.15, 19.6, 22.07, 24.3, 26.75, 31.6, 33.8):
        for k in range(5):
            s = 0.1 * (k - 2)
            K.mat("bareF" if k % 4 else "steel").pipe(
                [
                    at(u + s, 2.35 - 0.12 * k, 4.95),
                    at(u + s, 0.12, 4.95),
                    at(u + s, -0.2, 4.95),
                    at(u + s, -0.24, 4.45),
                ],
                0.016,
                8,
                3,
            )
        K.mat("steelD")
        for v in (0.32, 1.7):
            K.beam(at(u - 0.27, v, 4.91), at(u + 0.27, v, 4.91), 0.04, 0.04)


def main_rack(K):
    """Two-level east-west pipe rack behind the canopies."""
    d, L, at = RACK_D, RACK_L, on_rack
    rack_frame(K)
    rack_pipes(K)
    rack_lower(K)
    # front tier: one pipe with expansion loops and two thin lines on brackets
    tier = 5.1
    K.mat("bareF").tube(at(-0.05, -0.66, tier), at(L + 0.75, -0.66, tier), 0.11, 14)
    blind(K, at(L + 0.75, -0.66, tier), d, 0.11, 8)
    blind(K, at(-0.05, -0.66, tier), -d, 0.11, 8)
    for v in (-0.85, -1.07):
        K.mat("bareF").tube(at(-0.15, v, tier - 0.03), at(L + 0.45, v, tier - 0.03), 0.03, 12)
    for u in (
        0.35,
        2.2,
        4.6,
        7.3,
        9.5,
        11.8,
        13.97,
        14.45,
        16.6,
        18.9,
        21.1,
        21.6,
        23.8,
        25.56,
        28.3,
        28.9,
        31.2,
        33.5,
        35.3,
    ):
        K.mat("black").beam(at(u, 0, tier - 0.17), at(u, -1.2, tier - 0.17), 0.09, 0.1)
        K.beam(at(u, 0, 4.6), at(u, -0.85, tier - 0.2), 0.06)
        K.mat("steelD").tube(at(u - 0.02, -0.66, tier), at(u + 0.02, -0.66, tier), 0.12, 14)
    for u in (0.92, 7.99, 15.13, 22.32, 29.47):  # expansion loops
        K.mat("bareF").pipe(
            [
                at(u + s, -0.7, tier + z)
                for s, z in ((-0.6, 0), (-0.2, 0), (-0.2, 0.86), (0.2, 0.86), (0.2, 0), (0.6, 0))
            ],
            0.112,
            14,
            1.9,
        )
        for s in (-0.86, 0.56):
            flange(K, at(u + s, -0.66, tier), d, 0.11, 8)
    # thin tubes and cables from the front tier down behind each canopy bay, to the control skids. The photos
    # of 25 November and 7 December show them as a dark tangle; the single routes are guesses.
    rg = np.random.default_rng(7)
    for c in (*(1.4 + 2.37 * i for i in range(4)), *(29.95 + 2.35 * i for i in range(3))):
        for i in range(17):
            cable = i > 12
            u, s = c + rg.uniform(-1.1, 1.1), rg.uniform(-0.3, 0.3, 3) * (2.2 if cable else 1)
            v, low = rg.uniform(-1.12, -0.85), rg.uniform(2.6, 3.3)
            K.mat("black" if cable else ("steelD", "steel", "black", "steelD", "tan")[i % 5]).pipe(
                [
                    at(u, v, tier - 0.03),
                    at(u + s[0] * 0.4, v - rg.uniform(0.02, 0.14), tier - rg.uniform(0.25, 0.5)),
                    at(u + s[0], v - rg.uniform(0.1, 0.3), tier - rg.uniform(0.8, 1.1)),
                    at(u + s[1], -1.4, tier - 1.55),
                    at(u + s[2], -1.55, low),
                ],
                0.011 if cable else rg.uniform(0.01, 0.02),
                8,
                6,
            )
    # feeds from the vertical tanks, stack skids and a finned panel north of the rack
    for x, y, u, tank in ((34.52, 112.65, 6.95, (31.68, 115.6)), (53.72, 116.7, 26.38, (55.72, 121.22))):
        p, j = V(x, y, 0), at(u, 0.18, 0)
        K.mat("bareF").pipe([p + UP * 2.4, p + UP * 7.15, j + UP * 7.15, j + UP * 6.5], 0.17, 18, 2.2)
        K.mat("black").tube(p + UP * 2.6, p + UP * 6.45, 0.225, 18)
        K.tube(p + (j - p) * 0.2 + UP * 7.15, p + (j - p) * 0.74 + UP * 7.15, 0.225, 18)
        flange(K, j + UP * 6.74, UP, 0.17, 12)
        q = V(tank[0] + 0.2, tank[1] - 2.6, 2.1)  # to the drain valve under the tank; this route is a guess
        c = q + RACK_D * ((p - q) @ RACK_D)
        K.mat("black").pipe([p + UP * 2.6, p + UP * 2.1, V(c[0], c[1], 2.1), q], 0.15, 14)
    stack_skid(K, 41.68, 117.1, 1.55)
    stack_skid(K, 46.7, 118.2, -2.5)
    skid_pipes(K)
    for p, q in (((59.4, 118.0), (58.4, 122.6)), ((29.1, 110.6), (27.9, 117.4))):
        p, q = V(*p, GRADE + 0.3), V(*q, GRADE + 0.3)
        K.mat("steelD")
        n = int(np.linalg.norm(q - p) / 0.255)
        for k in range(n + 1):  # upright finned tubes
            c = p + (q - p) * k / n
            K.mat("steelD").beam(c, c + UP * 2.55, 0.2, 0.05, up=q - p)
            K.beam(c, c + UP * 2.55, 0.05, 0.17, up=q - p)
            K.mat("steel").tube(c + UP * 2.5, c + UP * 2.74, 0.022, 8)
        for z in (0.1, 1.25, 2.74):
            K.tube(p + UP * z, q + UP * z, 0.05, 10)
        d = unit(q - p)
        K.mat("pipeB").pipe([q + UP * 2.74, q + d * 0.55 + UP * 2.74, q + d * 0.55 + UP * 0.3], 0.055, 12, 3)
        for c in (p + d * 0.5, p + d * 2.6):  # low guard rails on the yard side
            o = V(d[1], -d[0], 0) * (0.5 if p[0] > 45 else -0.5)
            K.mat("steel").pipe(
                [
                    c + o - UP * 0.3,
                    c + o + UP * 0.75,
                    c + o + d * 1.7 + UP * 0.75,
                    c + o + d * 1.7 - UP * 0.3,
                ],
                0.03,
                8,
                2,
            )


def skid_pipes(K):
    """Pipes round the two stack skids, north of the rack.

    From 7 December, triangulated with 25 and 30 November where the same point shows (valve on the lagged
    line, south end of the grey line, line east of the skids: about 0.2 m). Elsewhere the height is assumed,
    and so are the places where the lines go down to the ground."""
    at, n, d = on_rack, RACK_N, RACK_D
    # grey line and lagged line running north between the skids
    K.mat("bareF").pipe(
        [
            at(18.0, 2.15, 4.85),
            at(18.0, 3.6, 4.85),
            at(18.03, 3.7, 5.1),
            at(18.05, 9.0, 5.1),
            at(18.05, 9.0, 1.8),
        ],
        0.085,
        14,
        2,
    )
    flange(K, at(18.03, 6.6, 5.1), n, 0.085, 8)
    K.mat("bareF").tube(at(18.29, 3.5, 7.0), at(18.27, 4.0, 6.7), 0.09, 14)
    hand_valve(K, at(18.27, 4.3, 6.45), n, 0.1, "steelD")
    K.mat("black").pipe(
        [at(18.27, 4.55, 6.4), at(18.3, 5.1, 6.2), at(18.42, 8.7, 6.2), at(18.42, 8.7, 1.8)], 0.15, 16, 2
    )
    flange(K, at(18.33, 5.9, 6.2), n, 0.15, 10)
    for v in (4.9, 8.2):  # goal-post support of the two lines
        for u in (17.75, 18.75):
            K.mat("black").beam(at(u, v, GRADE), at(u, v, 6.0), 0.1)
        K.beam(at(17.75, v, 4.96), at(18.75, v, 4.96), 0.1)
        K.beam(at(17.75, v, 6.0), at(18.75, v, 6.0), 0.1)
    # large bare line east of the skids: north along the second one, then east behind the tanks
    a, b, c = V(48.22, 118.08, 3.0), V(47.72, 120.45, 3.0), V(47.73, 121.6, 3.0)
    e = V(51.6, 122.15, 3.0)
    K.mat("bareF").pipe([a - UP * 1.4, a, b, c, e], 0.135, 18, 1.6)
    K.pipe([b + V(-0.03, 0.2, 0), b + V(0.45, 0.75, 0), e - V(0, 0.75, 0)], 0.1, 16, 2.4)
    flange(K, V(48.25, 121.67, 3.0), e - c, 0.135, 10)
    flange(K, (a + b) / 2, b - a, 0.135, 10)
    for p in (a + (b - a) * 0.25, a + (b - a) * 0.9, c + (e - c) * 0.6):
        K.mat("black").beam((p[0], p[1], GRADE), (p[0], p[1], 2.86), 0.1)
        K.beam((p[0], p[1], GRADE), (p[0], p[1], GRADE + 0.03), 0.3)
    for t in (0.3, 0.7):  # small valved branches on its yard side
        p = a + (b - a) * t
        K.mat("steel").tube(p, p + V(0.4, 0.08, 0), 0.03, 12)
        small_valve(K, p + V(0.3, 0.06, 0), (1, 0.2, 0), 0.032, "steelD")
    # two lines from the west tank into the first skid
    z = 2.2
    K.mat("bareF").pipe([(39.14, 118.6, z), (39.34, 116.83, z), (40.5, 117.05, z)], 0.1, 14, 1.8)
    K.pipe([(38.55, 117.2, z), (38.9, 116.15, z), (40.5, 116.47, z)], 0.085, 14, 1.8)
    for p in ((39.9, 116.94), (39.8, 116.33)):
        flange(K, (*p, z), d, 0.09, 8)
        K.mat("black").beam((*p, GRADE), (*p, z - 0.09), 0.09)
    # grey cabinet on a post between the skids, with its conduits
    p = V(44.2, 119.5, 0)
    K.mat("white").beam(p + UP * GRADE, p + UP * 2.6, 0.08)
    K.mat("grey").cbox(p + V(0, -0.1, 2.35), (0.32, 0.16, 0.6))
    K.mat("steel").cbox(p + V(0.12, -0.185, 2.35), (0.025, 0.02, 0.1))
    for o in (-0.09, 0.0, 0.09):
        K.pipe([p + V(o, -0.1, 2.05), p + V(o, -0.1, 1.55), p + V(o - 0.9, -0.3, 1.48)], 0.014, 8, 4)


def stack_skid(K, x, y, riser):
    """Skid between the vertical tanks: two control valves, a cross header and a tall open stack.

    Triangulated from the views of 25 November and 7 December (within about 0.1 m). riser = local x of the
    header's bolted end pipe. What stands under the header is too dark to read and is left out."""
    K.frame((x, y, GRADE), 11)
    w, e, s, n, top = -1.35, 1.02, -2.3, 1.77, 3.04
    K.mat("black")
    for u in (w, e):
        for v in (s, n):
            K.beam((u, v, 0), (u, v, top), 0.14)
        K.beam((u, s, 0.12), (u, n, 0.12), 0.16)
        K.beam((u, s + 0.1, 0.2), (u, s + 1.6, top - 0.1), 0.08)
        K.beam((u, n - 0.1, 0.2), (u, n - 1.6, top - 0.1), 0.08)
    for u in (w, -0.2, e):
        K.beam((u, s, top), (u, n, top), 0.12)
    for v in (s, n):
        K.beam((w, v, top), (e, v, top), 0.14)
        K.beam((w, v, 0.12), (e, v, 0.12), 0.16)
    # two control valves: upright silver actuators with a blue band, on short lines running south
    for u in (-0.55, 0.08):
        K.mat("steel").lathe(
            (u, 1.65, 0.82),
            (u, 1.65, 1.82),
            [(0, 0.1), (0.04, 0.16), (0.8, 0.16), (0.93, 0.12), (1, 0.05)],
            14,
        )
        K.mat("blue").tube((u, 1.65, 1.1), (u, 1.65, 1.28), 0.168, 14)
        K.mat("steel").tube((u, 1.65, 0.6), (u, 1.65, 0.84), 0.05, 8)
        K.lathe((u, 1.45, 0.5), (u, 1.85, 0.5), [(0, 0.09), (0.3, 0.14), (0.7, 0.14), (1, 0.09)], 10)
        for v in (1.42, 1.88):
            ring(K, (u, v, 0.5), (0, 1, 0), 0.1, 8)
        K.mat("pipeB").pipe([(u, 1.4, 0.5), (u, 0.15, 0.5), (u, 0.15, 0.1)], 0.09, 8)
        K.mat("steelD").beam((u, 0.8, 0), (u, 0.8, 0.42), 0.1)
        K.mat("steel").cbox((u + 0.22, 1.65, 1.2), (0.12, 0.12, 0.2))
        K.pipe([(u + 0.22, 1.65, 1.1), (u + 0.22, 1.5, 0.95), (u + 0.1, 1.45, 1.0)], 0.015, 8)
    # instrument tube across the skid, with small valves on its drops
    K.mat("steel").tube((w, 1.45, 1.0), (1.3, 1.45, 1.0), 0.04, 8)
    for i in range(11):
        u = -1.2 + 0.22 * i
        K.mat("steel").pipe([(u, 1.45, 1.0), (u, 1.1, 1.0), (u, 1.05 - 0.05 * (i % 3), 0.25)], 0.018, 8)
        small_valve(K, (u, 1.28, 1.0), (0, 1, 0), 0.03, ("steelD", "steel", "red")[i % 3])
    # black manifold with handwheels in the middle: a dense dark tangle in the pictures, so only its
    # character is meant (black pipes, red wheels, pale valve bodies: ground photo from the north)
    for i, v in enumerate((0.75, 0.3, -0.35, -0.9)):
        z = 0.55 + 0.22 * (i % 2)
        K.mat("black").tube((w + 0.1, v, z), (e - 0.1, v, z), 0.055, 14)
        for u in (w + 0.1, e - 0.1):
            ring(K, (u, v, z), (1, 0, 0), 0.055, 6)
        for u in (-0.95 + 0.2 * (i % 2), 0.55 - 0.15 * i):
            hand_valve(K, (u, v, z), (1, 0, 0), 0.055, "red")
        q = 0.35 - 0.2 * i
        K.mat("bareF").pipe(
            [(q, v, z), (q, v, z + 0.75), (q, v - 0.35, z + 0.75), (q, v - 0.35, 0.15)], 0.03, 12, 2
        )
    # cross header with its bolted end pipe
    h = 3.3
    far = e + 0.05 if riser < 0 else w - 0.2
    K.mat("pipeB").pipe([(far, -1.52, h), (riser, -1.52, h), (riser, -0.75, h)], 0.12, 12, 2.5)
    blind(K, (far, -1.52, h), (far - riser, 0, 0), 0.12, 8)
    flange(K, (0.45, -1.52, h), (1, 0, 0), 0.12, 8)
    K.mat("steel").lathe(
        (riser, -0.75, h), (riser, -0.3, h), [(0, 0.12), (0.3, 0.17), (0.7, 0.17), (1, 0.12)], 12
    )
    for v in (-0.74, -0.34):
        flange(K, (riser, v, h), (0, 1, 0), 0.14, 10)
    blind(K, (riser, -0.25, h), (0, 1, 0), 0.14, 10)
    K.mat("black").beam((riser, -0.9, 0), (riser, -0.9, h - 0.12), 0.1)
    # open stack with a cross-braced mouth, a clamp and black legs
    u, v, mouth, r = -0.38, -1.45, 6.13, 0.27
    K.mat("pipeB").lathe((u, v, 2.9), (u, v, mouth), [(0, 0.16), (0.08, r), (1, r)], 20)
    K.tube((u, v, mouth - 0.05), (u, v, mouth + 0.03), 0.31, 20)
    K.mat("black").tube((u, v, mouth + 0.03), (u, v, mouth + 0.04), 0.27, 20)
    K.mat("pipeB")
    for a in (0, math.pi / 2):
        c, q = 0.29 * math.cos(a), 0.29 * math.sin(a)
        K.beam((u - c, v - q, mouth + 0.05), (u + c, v + q, mouth + 0.05), 0.05)
    for a in range(8):
        a0, a1 = a * math.pi / 4, (a + 1) * math.pi / 4
        p, q = V(u, v, mouth + 0.05), 0.15
        K.beam(
            p + V(q * math.cos(a0), q * math.sin(a0), 0), p + V(q * math.cos(a1), q * math.sin(a1), 0), 0.035
        )
    K.mat("steelD").tube((u, v, 4.75), (u, v, 4.87), r + 0.03, 20)
    K.mat("black")
    K.beam((u - 0.45, v - 0.3, 4.81), (u + 0.45, v - 0.3, 4.81), 0.07)
    for a, b in ((-0.4, -0.3), (0.4, -0.3), (-0.4, 0.35), (0.4, 0.35)):
        K.beam((u + a, v + b, 0), (u + a, v + b, 4.85 if b < 0 else 2.9), 0.09)
        K.beam((u + a, v + b, 2.85), (u, v, 2.95), 0.07)
    K.frame()


def front_row(K):
    """Pipe row on low stands along the north side of the upright tanks.

        A lagged pipe in six lengths with bare joints and valve groups between them, thin lines on both sides.
    The lengths and gaps are measured on an aerial of 13 December. The row lies in shade there, so what each
    valve group is made of (gate valve, control valve, relief line, drain, gauge) is a guess."""
    K.frame((33.6, 119.0, GRADE), 12.01)  # x along the row to the east, y to the north
    e, n = V(1, 0, 0), V(0, 1, 0)
    west, east, z, r = -4.6, 23.3, 0.6, 0.12
    K.mat("bareF").tube((west, 0, z), (east, 0, z), r, 20)
    blind(K, (west, 0, z), -e, r, 8, "bareF")
    blind(K, (east, 0, z), e, r, 8, "bareF")
    for a, b in ((-4.1, -0.75), (1.35, 4.3), (5.8, 10.5), (11.15, 13.1), (15.3, 18.3), (20.1, 22.85)):
        w = 0.08 / (b - a)
        lag = [(0, r), (0.004, 0.17), (w, 0.2), (1 - w, 0.2), (0.996, 0.17), (1, r)]
        K.mat("black").lathe((a, 0, z), (b, 0, z), lag, 24)
        for x in np.arange(a + 0.45, b - 0.2, 0.95):  # straps of the lagging
            K.mat("steelD").tube((x, 0, z), (x + 0.025, 0, z), 0.204, 24)
    for x in np.arange(west + 0.75, east, 2.62):  # stands: two posts, a cross bar and a pipe shoe
        K.mat("black")
        for y in (-0.52, 0.48):
            K.beam((x, y, 0), (x, y, 0.86 if y < 0 else 0.42), 0.08)
            K.cbox((x, y, 0.012), (0.2, 0.2, 0.024))
            for i, j in ((-1, -1), (1, 1)):
                K.tube((x + 0.07 * i, y + 0.07 * j, 0.02), (x + 0.07 * i, y + 0.07 * j, 0.05), 0.012, 6)
        K.beam((x, -0.6, 0.34), (x, 0.56, 0.34), 0.08)
        K.beam((x, -0.6, 0.82), (x, -0.22, 0.82), 0.06)
        K.mat("steelD").cbox((x, 0, 0.42), (0.16, 0.2, 0.1))
        clips = ((-0.3, 0.91, 0.055), (-0.44, 0.88, 0.03), (0.34, 0.46, 0.08), (0.5, 0.42, 0.025))
        for y, h, q in clips:
            K.mat("steel").tube((x - 0.02, y, h), (x + 0.02, y, h), q + 0.012, 12)
    K.mat("bareF").pipe(
        [(west + 0.2, -0.3, 0.2), (west + 0.2, -0.3, 0.91), (east - 0.3, -0.3, 0.91)], 0.055, 14
    )
    K.mat("steel").tube((west + 0.4, -0.44, 0.88), (east - 0.2, -0.44, 0.88), 0.03, 12)
    K.mat("pipeB").tube((west + 0.3, 0.34, 0.46), (east, 0.34, 0.46), 0.08, 16)
    K.mat("steel").tube((west + 0.6, 0.5, 0.42), (east - 0.5, 0.5, 0.42), 0.025, 12)
    for k, c in enumerate((0.3, 5.05, 14.2, 19.2)):
        for x in (c - 0.78, c + 0.8):
            flange(K, (x, 0, z), e, r, 8)
        # gate valve with a rising stem
        x = c - 0.34
        K.mat("steelD").lathe(
            (x - 0.24, 0, z), (x + 0.24, 0, z), [(0, r), (0.25, 0.19), (0.75, 0.19), (1, r)], 20
        )
        for i in (-1, 1):
            ring(K, (x + 0.24 * i, 0, z), e, r, 8, t=0.022, rim=1.6)
        K.mat("steelD").lathe(
            (x, 0, z + 0.12),
            (x, 0, z + 0.42),
            [(0, 0.13), (0.4, 0.09), (0.45, 0.14), (0.6, 0.14), (0.62, 0.05), (1, 0.05)],
            16,
        )
        for i in (-1, 1):
            K.beam((x + 0.05 * i, 0, z + 0.3), (x + 0.05 * i, 0, z + 0.62), 0.025, 0.04)
        K.mat("steel").tube((x, 0, z + 0.3), (x, 0, z + 0.86), 0.016, 10)
        turn = [i * math.pi / 8 for i in range(17)]
        K.mat("steelD").pipe([(x + 0.17 * math.cos(w), 0.17 * math.sin(w), z + 0.64) for w in turn], 0.014, 8)
        for i, j in ((1, 0), (0, 1)):
            K.beam((x - 0.17 * i, -0.17 * j, z + 0.64), (x + 0.17 * i, 0.17 * j, z + 0.64), 0.018)
        # control valve with a round actuator, its positioner box and tubing to the thin line
        x = c + 0.36
        K.mat("steel").lathe(
            (x - 0.22, 0, z), (x + 0.22, 0, z), [(0, r), (0.3, 0.17), (0.7, 0.17), (1, r)], 20
        )
        for i in (-1, 1):
            ring(K, (x + 0.22 * i, 0, z), e, r, 8, t=0.022, rim=1.6)
        K.mat("steel").tube((x, 0, z + 0.14), (x, 0, z + 0.4), 0.05, 14)
        for i in (-1, 1):
            K.beam((x, 0.06 * i, z + 0.3), (x, 0.06 * i, z + 0.56), 0.02, 0.03)
        head = [
            (0, 0.05),
            (0.1, 0.13),
            (0.4, 0.17),
            (0.5, 0.19),
            (0.56, 0.19),
            (0.62, 0.16),
            (0.9, 0.1),
            (1, 0.03),
        ]
        K.mat("white" if k % 2 else "steelD").lathe((x, 0, z + 0.56), (x, 0, z + 0.8), head, 22)
        K.mat("alu").cbox((x + 0.02, 0.13, z + 0.44), (0.13, 0.1, 0.15))
        for i in (-0.03, 0.03):
            path = [
                (x + i, -0.16, z + 0.68),
                (x + i, -0.24, z + 0.68),
                (x + i, -0.24, 0.98),
                (x + i, -0.44, 0.9),
            ]
            K.mat("steel").pipe(path, 0.008, 8)
        # branch towards the tank, with a flange and a small valve
        x = c - 0.02
        K.mat("bareF").pipe([(x, 0, z), (x, -0.95, z), (x, -0.95, 0.98), (x, -1.9, 0.98)], 0.07, 14)
        flange(K, (x, -0.72, z), n, 0.07, 6)
        hand_valve(K, (x, -1.45, 0.98), n, 0.07, "steelD")
        K.mat("black").beam((x, -1.12, 0), (x, -1.12, 0.9), 0.07)
        K.cbox((x, -1.12, 0.012), (0.2, 0.2, 0.024))
        # relief line up, drain down on the north side, gauge
        x = c + 0.68
        K.mat("steel").tube((x, 0, z + 0.1), (x, 0, z + 0.72), 0.022, 12)
        K.lathe(
            (x, 0, z + 0.36),
            (x, 0, z + 0.62),
            [(0, 0.03), (0.2, 0.05), (0.5, 0.05), (0.6, 0.032), (1, 0.032)],
            14,
        )
        K.pipe([(x, 0, z + 0.44), (x, 0.24, z + 0.44), (x, 0.24, z + 1.25), (x, 0.4, z + 1.25)], 0.022, 12)
        x = c - 0.64
        K.mat("steel").pipe([(x, 0, z - 0.1), (x, 0, z - 0.3), (x, 0.72, z - 0.3), (x, 0.72, 0.1)], 0.024, 12)
        hand_valve(K, (x, 0.6, z - 0.3), n, 0.024, "steelD")
        K.mat("steel").tube((x, 0, z + 0.1), (x, 0, z + 0.4), 0.012, 10)
        K.mat("steelD").tube((x, 0.0, z + 0.47), (x, 0.05, z + 0.47), 0.07, 20)
        K.mat("white").tube((x, 0.045, z + 0.47), (x, 0.056, z + 0.47), 0.058, 20)
    # thin drops from the pale line to the north side, between the light frames
    for x in (2.1, 3.4, 6.4, 7.6, 8.5, 9.7, 11.9, 13.4, 16.4, 21.2):
        K.mat("steel").pipe([(x, -0.44, 0.9), (x, -0.44, 1.1), (x, 0.66, 1.1), (x, 0.66, 0.03)], 0.016, 10)
        K.cbox((x, 0.66, 0.62), (0.05, 0.05, 0.09))
        K.mat("black").tube((x, 0.66, 0.62), (x + 0.1, 0.7, 0.62), 0.007, 8)
    K.frame()


def north_front(K):
    """Bollards, pipes and light pipe frames along the north side, from the ground photo."""
    a, d = V(73.09, 128.58, GRADE), V(-1.136, -0.187, 0)
    K.mat("white")
    for i in (*range(28), *range(32, 38)):  # four are missing opposite the second skid
        p, h = a + d * i, 1.47 if i < 4 else 0.99
        K.lathe(p - UP * 0.1, p + UP * h, [(0, 0.085), (0.97, 0.085), (1, 0.05)], 14)
    t = unit(V(23.5, 5.0, 0))
    n = V(-t[1], t[0], 0)
    o = V(33.6, 119.0, GRADE)  # west end of the front row
    front_row(K)
    # two light frames of double pipe, open to the north
    for s0, s1, z in ((9.2, 15.2, 2.2), (4.2, 9.0, 2.12)):
        K.mat("black")
        for s in (s0, s1):
            q = o + t * s - n * 0.5
            K.beam(q, q + UP * z, 0.09)
            K.beam(q, q + UP * 0.03, 0.26)
            K.beam(q + UP * z, q + UP * z - n * 1.3, 0.08)
        for w in (0.0, -0.24):
            K.tube(o + t * s0 + n * (w - 0.5) + UP * z, o + t * s1 + n * (w - 0.5) + UP * z, 0.045, 10)
    # line from the rack over the skids, dropping through a wider lagged leg
    p, q = o + t * 14.6 - n * 0.4 + UP * 3.1, o + t * 8.9 - n * 0.1 + UP * 2.95
    K.mat("black").pipe([p, q, q - UP * 2.75], 0.11, 14, 3)
    K.tube(q - UP * 0.55, q - UP * 2.7, 0.19, 18)
    for w in (0.6, 2.55):
        K.mat("steelD").tube(q - UP * w, q - UP * (w + 0.05), 0.205, 18)
    flange(K, p - t * 0.6, t, 0.11, 8)
    # quarter-turn valves with twin blue actuators between the front row and the skids
    for s in (7.3, 12.5):
        c = o + t * s - n * 1.4 + UP * 0.42
        K.mat("bareF").pipe(
            [c - t * 0.9 - UP * 0.42, c - t * 0.9, c + t * 0.8, c + t * 0.8 + n * 1.4], 0.08, 14
        )
        K.mat("steelD").beam(c - t * 0.45 - UP * 0.42, c - t * 0.45 - UP * 0.08, 0.1)
        K.mat("steel").tube(c - t * 0.2, c + t * 0.2, 0.11, 12)
        K.mat("black").tube(c, c + UP * 0.45, 0.04, 10)
        K.mat("white").box(*sorted([tuple(c + V(-0.42, -0.1, 0.45)), tuple(c + V(0.16, 0.1, 0.68))]))
        K.mat("blue")
        for w in (0.02, 0.34):
            K.tube(
                c + t * (w - 0.1) + UP * 0.55 + n * 0.08, c + t * (w - 0.1) + UP * 0.55 + n * 0.34, 0.12, 16
            )
    # drain manifolds under the four tanks, each with two red handwheels; pipe routes are guesses
    for s in (0.4, 5.6, 18.0, 22.6):
        c = o + t * s - n * 0.75
        K.mat("steel").tube(c - t * 0.75 + UP * 0.62, c + t * 0.95 + UP * 0.62, 0.05, 10)
        for w, z in ((-0.45, 0.95), (0.05, 0.75), (0.6, 0.95)):
            q = c + t * w
            K.mat("steel").tube(q, q + UP * z, 0.035, 8)
            K.mat("steelD").cbox(tuple(q + UP * 0.62), (0.16, 0.16, 0.16))
            K.mat("steel").tube(q + UP * z, q + UP * z - n * 0.6, 0.035, 8)
        for w in (-0.45, 0.6):
            hand_valve(K, c + t * w + UP * 0.62 + n * 0.2, n, 0.05)


def stair_tower(K):
    """Outside stair on the east end of the low control building, from the same photo. Its lower end is
    outside the picture, so the foot is extended at the same slope."""
    K.frame((44.65, 132.0, GRADE), 6)
    w, y0, y1, h = 1.9, -0.75, 0.42, 3.2
    y2 = y1 + h * 1.22  # foot of the flight
    K.mat("steelD").box((0, y0, h - 0.08), (w, y1, h))
    K.mat("white")
    for x in (0.04, w - 0.04):
        K.beam((x, y0, h - 0.14), (x, y1, h - 0.14), 0.08, 0.26)
        K.beam((x, y1 - 0.05, h - 0.16), (x, y2, 0.0), 0.08, 0.3)
    K.beam((0, y0, h - 0.14), (w, y0, h - 0.14), 0.08, 0.26)
    K.mat("steelD")
    for i in range(1, 16):
        z = h * (1 - i / 16)
        y = y1 + (h - z) * 1.22
        K.box((0.08, y - 0.14, z - 0.03), (w - 0.08, y + 0.14, z))
    slope = V(0, 1.22, -1)
    for x in (0.04, w - 0.04):
        K.mat("white")
        for y in (y0 + 0.08, y1 - 0.02):
            K.beam((x, y, h - 0.25), (x, y, h + 1.12), 0.13)
        for k in (0.42, 0.88):
            K.beam(
                (x, y1 + 1.22 * h * k, h * (1 - k) - 0.1), (x, y1 + 1.22 * h * k, h * (1 - k) + 1.15), 0.13
            )
        for g in (0.35, 0.72, 1.08):
            K.beam((x, y0 + 0.08, h + g), (x, y1, h + g), 0.05)
            K.beam(V(x, y1, h + g), V(x, y1, h + g) + slope * h * 0.9, 0.05)
    for g in (0.35, 0.72, 1.08):
        K.beam((0.04, y0 + 0.08, h + g), (w - 0.04, y0 + 0.08, h + g), 0.05)
    # closed side under the flight, and the cabinet in front of it
    K.mat("steelD").add(
        [
            (w - 0.1, y0 + 0.55, 0),
            (w - 0.1, y2 - 0.3, 0),
            (w - 0.1, y1, h - 0.3),
            (w - 0.1, y0 + 0.55, h - 0.3),
        ],
        [(0, 1, 2, 3), (3, 2, 1, 0)],
    )
    K.mat("grey").box((w + 0.02, 0.95, 0.05), (w + 0.75, 2.05, 1.7))
    K.box((w - 0.02, 0.91, 1.7), (w + 0.8, 2.09, 1.76))
    K.mat("black").box((w + 0.05, 1.0, 0), (w + 0.7, 2.0, 0.06))
    K.beam((w + 0.76, 1.5, 0.15), (w + 0.76, 1.5, 1.62), 0.015, 0.012)
    K.frame()


HALL_O, HALL_YAW = (
    V(-20.57, 62.8, 0),
    12.75,
)  # west post of the steel wall; u along the wall, v along the racks
YARD = 2.1  # ground round the pipe hall, higher than at the tanks
HALL_PIT = (6.9, 6.3, 15.6, 15.6)  # u, v, u, v of the open pit in the hall frame


def in_hall(u, v):
    """World x, y of a point of the hall frame."""
    a = math.radians(HALL_YAW)
    return HALL_O[0] + u * math.cos(a) - v * math.sin(a), HALL_O[1] + u * math.sin(a) + v * math.cos(a)


def ground(x, y):
    """Height of the farm's ground: level round the pipe hall and buildings, lower from the first tank on."""
    t = min(1.0, max(0.0, (x - 8.0) / 6.0))
    return YARD * (1 - t) + max(GRADE, yard(x, y)) * t


def grade(K):
    """The farm's raised ground with the open pit of the pipe hall in it, sloping down on every side.
    Heights west of the first tank from manholes, slab corners and column feet in the aerial photos; how the
    ground falls away further out is a guess."""
    edge = (  # corners of the level part and the foot of the slope below each of them
        ((-2.5, 53.0), (-6.0, 42.0)),
        ((69.0, 68.0), (74.0, 56.0)),
        ((74.0, 80.0), (86.0, 78.0)),
        ((77.0, 143.0), (88.0, 153.0)),
        ((46.0, 141.5), (46.0, 147.5)),
        ((42.6, 146.0), (43.2, 147.6)),
        ((42.6, 163.0), (43.0, 167.0)),
        ((31.0, 163.5), (30.0, 168.0)),
        ((-3.5, 155.0), (-5.0, 159.5)),
        ((-20.0, 146.5), (-22.0, 150.0)),
        ((-24.0, 132.0), (-29.5, 132.0)),
        ((-26.0, 116.0), (-30.0, 116.0)),
        ((-32.0, 108.0), (-34.0, 113.5)),
        ((-44.0, 102.0), (-60.0, 110.0)),
        ((-46.0, 68.0), (-64.0, 68.0)),
        ((-45.5, 60.5), (-62.0, 50.0)),
        ((-32.5, 55.5), (-42.0, 36.0)),
        ((-12.0, 52.0), (-16.0, 38.5)),
    )
    n = len(edge)
    u0, v0, u1, v1 = HALL_PIT
    hole = [in_hall(u, v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
    pts = [Vector(p) for p, _ in edge] + [Vector(p) for p in hole]
    along = unit(WALL_E - WALL_BEND)
    away = V(along[1], -along[0], 0)

    def height(p):
        """The ground, but a little higher in front of the wall; the step is inside the wall."""
        q = V(p[0], p[1], 0) - WALL_BEND
        s = min(1.0, max(0.0, float(q @ along) / 72.5))
        return (
            WALL_FOOT[0] + (WALL_FOOT[1] - WALL_FOOT[0]) * s if q @ away > 0.1 and p[0] > -10 else ground(*p)
        )

    for s in np.linspace(0, 1, 13):
        for o in (0.3, -0.3):
            p = WALL_BEND + (WALL_E - WALL_BEND) * s + away * o
            pts.append(Vector(p[:2]))
    pts += [Vector((x, y)) for x in np.arange(-44, 76, 6.0) for y in np.arange(54, 162, 9.0)]
    lines = [(i, (i + 1) % n) for i in range(n)] + [(n + i, n + (i + 1) % 4) for i in range(4)]
    # closer points where the ground starts and stops falling, so that slabs and feet meet it
    pts += [Vector((x, y)) for x in (8.0, 11.0, 14.0) for y in np.arange(57.5, 120, 3.0)]
    P, _, F, *_ = delaunay_2d_cdt(pts, lines, [list(range(n))], 1, 1e-4)
    a = math.radians(HALL_YAW)

    def open_pit(f):
        c = sum((P[i] for i in f), Vector((0, 0))) / len(f) - Vector(HALL_O[:2])
        u, v = c[0] * math.cos(a) + c[1] * math.sin(a), c[1] * math.cos(a) - c[0] * math.sin(a)
        return u0 < u < u1 and v0 < v < v1

    K.mat("pad").add([(p[0], p[1], height(p)) for p in P], [tuple(f) for f in F if not open_pit(f)])
    rings = []
    for t in (0, 0.2, 0.4, 0.6, 0.8, 1):  # rounded at the top and at the foot
        h = (1 + math.cos(math.pi * t)) / 2
        for p, q in edge:
            x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
            rings.append((x, y, height(p) * h - 0.03 * t))
    K.add(
        rings,
        [
            (j * n + i, j * n + n + i, j * n + n + (i + 1) % n, j * n + (i + 1) % n)
            for j in range(5)
            for i in range(n)
        ],
    )


HALL_LEVELS = (8.65, 7.35, 6.05)  # beam axes of the west rack


def hall_post(K, u, v, top, foot, levels):
    """Column of the pipe hall: I section with a cap plate, a bolted splice below every beam level and, if it
    stands on the ground, a base plate on a low plinth. The splices are from a ground photo."""
    low = YARD + 0.34 if foot else levels[-1] - 0.42
    K.mat("black").ibeam((u, v, low), (u, v, top), 0.28, 0.3)
    K.cbox((u, v, top + 0.02), (0.44, 0.46, 0.04))
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for z in levels:
        for s in (-1, 1):
            K.cbox((u, v, z - 0.31 + 0.022 * s), (0.42, 0.44, 0.034))
        for i, j in corners:
            K.tube((u + 0.17 * i, v + 0.18 * j, z - 0.39), (u + 0.17 * i, v + 0.18 * j, z - 0.23), 0.024, 6)
    if foot:
        K.cbox((u, v, YARD + 0.33), (0.5, 0.5, 0.05))
        for i, j in corners:
            K.tube((u + 0.2 * i, v + 0.2 * j, YARD + 0.2), (u + 0.2 * i, v + 0.2 * j, YARD + 0.44), 0.025, 6)
        K.mat("conc").cbox((u, v, YARD + 0.12), (0.72, 0.72, 0.38))


def hall_frame(K, west, width, modules, top, levels):
    """Rack made of modules: each is a list of (v, stands on the ground). west(v) = u of the west columns."""
    for m in modules:
        for v, foot in m:
            for u in (west(v), west(v) + width):
                hall_post(K, u, v, top, foot, levels)
            K.mat("black")
            for z in levels:
                K.ibeam((west(v) + 0.15, v, z), (west(v) + width - 0.15, v, z), 0.2, 0.34)
        K.mat("black")
        for (a, _), (b, _) in zip(m, m[1:]):
            for u in (0, width):
                for z in levels:
                    K.ibeam((west(a) + u, a + 0.15, z), (west(b) + u, b - 0.15, z), 0.2, 0.34)


def hall_lines(K, line, z, offsets, radii, south, north, seed):
    """Parallel pipes along a rack: offsets from line(v) across it; both ends vary a little, some are capped.
    How many there are and where they lie is measured, the thickness and end of each one is a guess."""
    rg = np.random.default_rng(seed)
    for o in offsets:
        r = radii[rg.integers(len(radii))]
        a, b = south + rg.uniform(0, 1.2), north - rg.uniform(0, 0.9)
        p, q = V(line(a) + o, a, z), V(line(b) + o, b, z)
        K.mat("bareF").tube(p, q, r, 12)
        d = unit(q - p)
        if rg.random() < 0.6:
            blind(K, p, -d, r, max(4, 4 * round(r * 14)))
        for v in (24.55, 32.9):
            if a < v < b and rg.random() < 0.6:
                w = v + rg.uniform(-0.3, 0.3)
                flange(K, (line(w) + o, w, z), d, r)


def west_line(v):
    """u of the west columns of the west rack."""
    return 2.12 + 0.028 * (v - 14.2)


def east_line(v):
    """u of the west columns of the east rack."""
    return 17.2 + 0.0434 * (v - 2.83)


def hall_wall(K):
    """Galvanised steel wall south of the pipe hall: plates on the south face, close ribs on the north face,
    six posts, each with a strut down to the ground on the pit side. Posts, caps and struts are measured."""
    posts, top = (0.0, 5.45, 7.23, 12.68, 17.15, 21.5), 8.5
    K.mat("grey")
    for a, b in zip((-0.3, *posts[1:]), (*posts[1:-1], 21.8)):
        for z0, z1 in ((YARD, 4.2), (4.2, 6.3), (6.3, 8.4)):
            K.box((a + 0.012, -0.36, z0 + 0.012), (b - 0.012, -0.28, z1 - 0.012))
    K.mat("steelD").box((-0.3, -0.28, YARD), (21.8, -0.24, 8.38))
    K.mat("grey")
    for a, b in zip(posts, posts[1:]):
        for z in np.arange(YARD + 0.25, 8.4, 0.27):
            K.beam((a, -0.16, z), (b, -0.16, z), 0.16, 0.11)
    for u in posts:
        K.ibeam((u, 0.0, YARD), (u, 0.0, top), 0.36, 0.42)
        K.cbox((u, 0.0, top + 0.02), (0.56, 0.56, 0.05))
        K.ibeam((u, 0.2, 6.55), (u, 6.05, YARD + 0.12), 0.3, 0.3)
        K.cbox((u, 6.1, YARD + 0.03), (0.6, 0.7, 0.06))
        for i in (-0.22, 0.22):
            for j in (-0.27, 0.27):
                K.tube((u + i, 6.1 + j, YARD), (u + i, 6.1 + j, YARD + 0.13), 0.03, 6)
        for z in np.arange(YARD + 0.6, 8.3, 0.54):  # bolts through the flange next to the ribs
            for s in (-0.13, 0.13):
                K.tube((u + s, 0.2, z), (u + s, 0.245, z), 0.022, 6)


def west_rack(K):
    """Western rack of the pipe hall. Columns, levels and the long line on its top are measured; the pipes
    slung under the beams and the hairpins follow a ground photo of its west side."""
    main = [
        [(14.2, False), (17.0, True), (20.25, False), (23.7, True)],
        [(25.4, True), (28.85, False), (32.05, True)],
        [(33.7, True), (36.95, False), (40.3, True)],
    ]
    hall_frame(K, west_line, 3.32, main, 9.68, HALL_LEVELS)
    hall_frame(K, lambda v: 0.55, 4.85, [[(5.3, True), (8.6, False), (11.8, True)]], 9.68, HALL_LEVELS)
    a, b, c = HALL_LEVELS
    hall_lines(K, west_line, a - 0.26, np.arange(0.85, 3.1, 0.19), (0.04, 0.05, 0.06, 0.07), 3.2, 41.0, 1)
    hall_lines(K, west_line, b - 0.26, np.arange(0.5, 3.1, 0.3), (0.05, 0.06, 0.08), 3.4, 41.0, 2)
    hall_lines(K, west_line, b + 0.3, (0.95, 1.6, 2.2), (0.1, 0.12), 12.0, 40.8, 3)
    hall_lines(K, west_line, c - 0.26, np.arange(0.6, 3.1, 0.42), (0.05, 0.06), 4.6, 40.6, 4)
    hall_lines(K, west_line, c + 0.33, (0.5, 1.15, 2.0, 2.65), (0.12, 0.16), 5.0, 40.8, 5)
    # long line on the east edge of the top: from the ground at the west face over to the bridge
    K.mat("bareF").pipe(
        [
            (2.42, 35.7, YARD),
            (2.42, 35.7, 9.0),
            (5.3, 35.6, 9.0),
            (5.2, 18.4, 9.0),
            (17.4, 17.9, 9.0),
            (17.4, 17.9, 7.9),
        ],
        0.11,
        16,
    )
    for p, d in (
        ((3.1, 35.68, 9.0), (1, 0, 0)),
        ((5.27, 30.0, 9.0), (0, 1, 0)),
        ((5.24, 24.6, 9.0), (0, 1, 0)),
    ):
        flange(K, p, d, 0.11)
    # pipes that come down on the east side: thin ones in two groups, thicker ones between them
    for v, r in ((5.4, 0.1), (6.0, 0.1), (6.7, 0.05), (7.2, 0.05), (7.75, 0.05), (8.25, 0.05)):
        u = 5.95 if r > 0.06 else 6.15
        K.mat("bareF").pipe([(4.4, v, 7.09), (u, v, 7.09), (u, v, YARD)], r, 12)
        flange(K, (u, v, YARD + 0.75), UP, r)
    for v in (9.55, 9.85, 10.15, 10.45):
        K.mat("bareF").pipe([(3.6, v, 7.75), (5.95, v, 7.75), (5.95, v, YARD)], 0.045, 12)
        hand_valve(K, (5.95, v, YARD + 1.0), UP, 0.05, "steelD")
    # hairpins from the big lines of the lowest level up over the second and down to the ground
    for u, v in (
        (4.75, 9.0),
        (4.1, 11.3),
        (4.65, 13.2),
        (4.65, 14.9),
        (4.1, 18.6),
        (4.75, 19.4),
        (4.75, 27.0),
    ):
        w = u + west_line(v) - west_line(14.2)
        out = 6.0 + 0.45 * (u < 4.5)
        K.mat("bareF").pipe(
            [
                (w, v, 6.4),
                (w, v, 7.85),
                (out, v, 7.85),
                (out, v, 4.6),
                (out, v + 0.9, 4.6),
                (out, v + 0.9, YARD),
            ],
            0.1,
            14,
        )
        flange(K, (w, v, 6.75), UP, 0.1)
        weld(K, (out, v, 5.4), UP, 0.1)
        weld(K, (out, v + 0.9, 3.0), UP, 0.1)


def hall_valve(K, u, v, r, cap):
    """Remote valve in an upright line at the foot of the pipe hall: flanged body and an upright actuator
    beside it."""
    z = YARD + 1.55
    for s in (-0.32, 0.32):
        flange(K, (u, v, z + s), UP, r)
    K.mat("steel").tube((u, v, z - 0.2), (u, v, z + 0.2), 1.5 * r, 14)
    K.tube((u, v, z), (u, v + 0.3, z), 0.045, 10)
    K.mat("steelD").tube((u, v + 0.3, z - 0.22), (u, v + 0.3, z + 0.22), 0.09, 14)
    K.mat(cap).tube((u, v + 0.3, z + 0.22), (u, v + 0.3, z + 0.27), 0.095, 14)


def hall_crossing(K):
    """Line of posts between the two racks and the parallel pipes that cross over it from the west rack to the
    valves in front of the east rack. Post feet and the number of pipes are measured, the valves are
    simplified."""
    for u, vs in ((10.0, (24.9, 30.0, 30.9, 36.0, 36.9, 41.5)), (14.35, (30.9, 36.2, 41.4))):
        for v in vs:
            hall_post(K, u, v, 7.05, True, (6.55, 5.3))
        K.mat("black")
        for a, b in zip(vs, vs[1:]):
            for z in (6.55, 5.3):
                K.ibeam((u, a + 0.15, z), (u, b - 0.15, z), 0.18, 0.3)
    thick = [(20.9 + 0.86 * k, 11.3 + 0.35 * (k % 3), (0.13, 0.1, 0.12)[k % 3]) for k in range(8)]
    thin = [(28.4 + 0.94 * k, 14.6 + 0.4 * (k % 2), 0.05) for k in range(11)]
    for i, (v, end, r) in enumerate(thick + thin):
        z = 6.72 + r
        K.mat("bareF").pipe([(west_line(v) + 2.2, v, z), (end, v, z), (end, v, YARD + 0.35)], r, 14)
        hall_valve(K, end, v, r, "steelD" if i % 4 else "blue")
        flange(K, (6.3, v, z), (1, 0, 0), r)
    # low black skids that carry the valves, with cross bars and a header along each
    for u0, u1, v0, v1 in ((13.6, 15.9, 28.0, 39.4), (10.7, 13.2, 20.3, 27.5)):
        K.mat("black")
        for u in (u0, u1):
            K.beam((u, v0, YARD + 0.15), (u, v1, YARD + 0.15), 0.16, 0.24)
            K.beam((u, v0, YARD + 1.0), (u, v1, YARD + 1.0), 0.08)
            for v in np.linspace(v0, v1, 6):
                K.beam((u, v, YARD), (u, v, YARD + 1.0), 0.09)
        for v in np.arange(v0, v1 + 0.1, 0.8):
            K.beam((u0, v, YARD + 0.2), (u1, v, YARD + 0.2), 0.08, 0.1)
        K.mat("bareF")
        for s, r in ((0.35, 0.09), (0.7, 0.06), (u1 - u0 - 0.3, 0.09)):
            K.tube((u0 + s, v0 - 0.6, YARD + 0.45), (u0 + s, v1 + 0.3, YARD + 0.45), r, 14)


def east_rack(K):
    """Eastern rack of the pipe hall, lower than the western one, with its valve stands and vents. Columns and
    beam levels are measured; which pipe joins which is a guess."""
    lv = (7.72, 6.5)
    modules = [
        [(4.6, True), (7.3, False), (10.0, True)],
        [(13.1, False), (16.4, True), (19.6, False)],
        [(22.9, False), (24.6, True), (28.0, False), (31.4, True)],
        [(34.9, False), (38.6, True)],
    ]
    hall_frame(K, east_line, 3.45, modules, 8.4, lv)
    hall_lines(K, east_line, lv[0] - 0.25, np.arange(0.55, 3.2, 0.24), (0.04, 0.05, 0.07), 3.8, 39.6, 6)
    hall_lines(K, east_line, lv[1] - 0.25, np.arange(0.6, 3.2, 0.42), (0.05, 0.06), 4.2, 39.4, 7)
    hall_lines(K, east_line, lv[1] + 0.32, (0.55, 1.3, 2.4), (0.12, 0.15), 4.0, 39.2, 8)
    # two lines that come up at the south-east corner and run north on the top
    for v, z, u, r, end in ((3.75, 8.62, 17.75, 0.17, 22.4), (4.35, 8.2, 18.6, 0.13, 13.0)):
        far = u + 0.0434 * end
        K.mat("bareF").pipe([(22.3, v, YARD), (22.3, v, z), (u, v, z), (far, end, z), (far, end, 6.9)], r, 16)
        flange(K, (22.3, v, YARD + 0.9), UP, r)
        for t in (0.35, 0.8):
            flange(K, (u + 0.0434 * end * t, v + (end - v) * t, z), (0.0434, 1, 0), r)
    # pipes that leave the top as an inverted U and come down on the west side
    for v, r in ((7.6, 0.08), (16.6, 0.11), (18.3, 0.11), (24.1, 0.11), (26.0, 0.11), (33.0, 0.07)):
        a, b = east_line(v) + 2.6, east_line(v) - 0.45
        K.mat("bareF").pipe([(a, v, 7.5), (a, v, 8.95), (b, v, 8.95), (b, v, YARD)], r, 14)
        flange(K, (b, v, YARD + 1.1), UP, r)
        flange(K, (a, v, 8.3), UP, r)
    # vents at both ends with a bent-over mouth
    for u, v, z in ((22.45, 40.0, 9.1), (18.1, 2.9, 9.0)):
        K.mat("bareF").pipe(
            [(u, v, 6.3), (u, v, z), (u + 0.5, v + 0.1, z), (u + 0.62, v + 0.1, z - 0.3)], 0.07, 14
        )
        flange(K, (u, v, z - 0.8), UP, 0.07)
    # two goalpost stands east of the rack with hoses hung over them, a grey box and a white four-part cabinet
    for a, b in (((21.95, 23.0), (21.85, 24.75)), ((22.0, 25.9), (22.15, 27.2))):
        a, b = V(*a, 0), V(*b, 0)
        K.mat("black")
        for p in (a, b):
            K.beam(p + UP * YARD, p + UP * 4.65, 0.14)
            K.cbox(p + UP * (YARD + 0.02), (0.34, 0.34, 0.04))
        for z in (4.6, 3.5):
            K.beam(a + UP * z, b + UP * z, 0.12)
        for t in (0.2, 0.75):
            p = a + (b - a) * t
            path = [p + V(-0.9, 0, 6.2), p + V(0, 0, 5.6), p + V(0.12, 0, 4.9), p + V(0.12, 0, YARD)]
            K.mat("pipeB").pipe(path, 0.05, 12, 6)
            small_valve(K, p + V(0.12, 0, 3.3), UP, 0.05, "steelD")
    K.mat("grey").cbox((22.15, 23.05, 3.75), (0.3, 0.5, 0.6))
    K.mat("white")
    for k in range(4):
        K.cbox((22.35, 25.98 + 0.3 * k, 3.7), (0.26, 0.27, 0.72))
    for v in (23.5, 24.8, 26.25, 27.8):  # bollards
        K.tube((23.85, v, YARD), (23.85, v, YARD + 1.05), 0.075, 12)


def hall_bridge(K):
    """Two-level cross bridge over the pit's north end, between the racks. Its four column pairs are measured
    on the north side, the south side is set by the pit."""
    us, lv = (7.55, 10.84, 14.06, 17.0), (7.9, 6.6)
    for v in (16.1, 19.45):
        for u in us:
            hall_post(K, u, v, 8.55, True, lv)
        K.mat("black")
        for a, b in zip(us, us[1:]):
            for z in lv:
                K.ibeam((a + 0.15, v, z), (b - 0.15, v, z), 0.2, 0.34)
    for u in us:
        for z in lv:
            K.ibeam((u, 16.25, z), (u, 19.3, z), 0.2, 0.34)
    for i, (z, n, pitch) in enumerate(((7.64, 6, 0.5), (6.34, 6, 0.5), (6.92, 3, 0.95))):
        for k in range(n):
            v, r = 16.6 + pitch * k, 0.13 if i == 2 else (0.05, 0.07, 0.06)[k % 3]
            K.mat("bareF").tube((5.0, v, z), (18.6 - 0.4 * (k % 3), v, z), r, 14)
            for u in (9.2, 15.6):
                if (k + i) % 2:
                    flange(K, (u, v, z), (1, 0, 0), r)
    for k in range(7):  # upright lines at the pit's north rim with a valve in each
        u = 8.3 + 1.2 * k
        if min(abs(u - w) for w in us) < 0.3:
            u += 0.4
        K.mat("bareF").pipe([(u, 17.4, 6.34), (u, 15.95, 6.34), (u, 15.95, YARD + 0.2)], 0.06, 12)
        hall_valve(K, u, 15.95, 0.06, "blue" if k in (1, 4) else "steelD")


def hall_pit(K):
    """Open concrete pit inside the hall with big silver bends, a rail and a caged ladder. Outline and bends
    are measured; it is deeper in reality, here the floor is the level of the launch pad."""
    u0, v0, u1, v1 = HALL_PIT
    rim, t = YARD + 0.4, 0.3
    K.mat("asphalt")
    K.box((u0 - t, v0 - t, 0.0), (u1 + t, v0, rim))
    K.box((u0 - t, v1, 0.0), (u1 + t, v1 + t, rim))
    K.box((u0 - t, v0, 0.0), (u0, v1, rim))
    K.box((u1, v0, 0.0), (u1 + t, v1, rim))
    K.mat("dark").box((u0, v0, 0.0), (u1, v1, 0.04))
    for u in (10.55, 11.75):  # the two bends that come out of the south side
        w = u - 0.95
        path = [(u, v0, 1.1), (u, 8.1, 1.1), (w, 9.6, 1.1), (w, 9.6, 2.75), (w - 0.5, 11.5, 2.75)]
        K.mat("steel").pipe([*path, (w - 0.5, 11.5, 0.04)], 0.27, 20, 1.6)
        flange(K, (u, v0 + 0.5, 1.1), (0, 1, 0), 0.27)
        K.mat("steel")
        weld(K, (w, 9.6, 1.95), UP, 0.275, 20)
        weld(K, (w - 0.5, 11.5, 2.2), UP, 0.275, 20)
    K.mat("steel").pipe([(7.9, v1, 1.55), (8.6, 12.6, 1.55), (11.0, 13.0, 1.55), (u1, 13.2, 1.55)], 0.34, 20)
    flange(K, (13.2, 13.1, 1.55), (1, 0.04, 0), 0.34)
    for k in range(5):  # small lines on the pit's north side with bends down to the floor
        u, v = 11.6 + 0.42 * k, 14.6 - 0.25 * k
        K.mat("bareF").pipe([(u, 15.4, 2.9), (u, v, 2.9), (u, v - 2.4, 1.3), (u, v - 2.4, 0.04)], 0.09, 14)
        flange(K, (u, v - 2.4, 0.8), UP, 0.09)
    # two black lagged lines in front of the wall; one goes on over the rim into the pit
    K.mat("black").tube((8.95, 3.5, 3.1), (11.05, 2.9, 3.1), 0.2, 16)
    K.tube((8.2, 1.85, 3.1), (9.9, 1.15, 3.1), 0.2, 16)
    K.mat("white").tank((7.95, 1.95, 3.1), (8.35, 1.79, 3.1), 0.21, 0.9, 16)
    K.mat("steelD")
    for u, v in ((9.4, 3.37), (10.7, 3.0), (8.6, 1.68), (9.6, 1.27)):
        K.beam((u, v, YARD), (u, v, 2.92), 0.12)
        K.cbox((u, v, 2.9), (0.2, 0.5, 0.06))
    K.mat("steel").pipe([(8.95, 3.5, 3.1), (8.6, 3.6, 3.1), (8.85, 7.5, 3.1), (8.85, 7.5, 0.04)], 0.13, 16)
    flange(K, (8.67, 4.7, 3.1), (0.06, 1, 0), 0.13)
    for k in range(5):  # small manifold at the south-east corner, its lines go over the rim
        u = 13.0 + 0.48 * k
        K.mat("bareF").pipe([(u, 4.3, YARD), (u, 4.3, 2.95), (u, 7.0, 2.95), (u, 7.0, 0.04)], 0.055, 12)
        hand_valve(K, (u, 5.1, 2.95), (0, 1, 0), 0.055, "steelD")
        flange(K, (u, 4.75, 2.95), (0, 1, 0), 0.055)
    K.mat("steel").rail([(6.75, 15.5, rim), (6.75, 6.15, rim), (7.6, 6.15, rim)], 1.05, 0.024, 1.5)
    K.rail([(8.5, 6.15, rim), (15.75, 6.15, rim), (15.75, 15.5, rim)], 1.05, 0.024, 1.5)
    K.ladder((8.05, 6.42, 0.05), rim + 1.05, 0.5, (1, 0))
    turn = [math.pi * k / 8 for k in range(9)]
    for z in (rim + 0.1, rim + 0.6, rim + 1.05):  # safety cage
        K.pipe([(8.05 + 0.42 * math.cos(w), 6.45 + 0.72 * math.sin(w), z) for w in turn], 0.02, 6)
    for w in turn[2:7:2]:
        p = V(8.05 + 0.42 * math.cos(w), 6.45 + 0.72 * math.sin(w), 0)
        K.beam(p + UP * (rim + 0.1), p + UP * (rim + 1.05), 0.03)


def pipe_hall(K):
    """Pipe hall west of the tanks: steel wall, two pipe racks, bridge, crossing pipes and the open pit.
    Measured in the aerial photos of 7 and 13 December 2026."""
    K.frame(HALL_O, HALL_YAW)
    hall_wall(K)
    west_rack(K)
    hall_crossing(K)
    east_rack(K)
    hall_bridge(K)
    hall_pit(K)
    K.frame()


WALL_W, WALL_BEND, WALL_E = (
    V(-9.8, 56.4, 0),
    V(-2.53, 54.73, 0),
    V(68.43, 69.64, 0),
)  # centre line of the wall


WALL_FORM, WALL_POUR, WALL_LIFT = (
    1.343,
    7.9,
    2.44,
)  # pitch of the form joints, of the pour joints, form height


def wall_forms(K, a, b, tops, foot, start=0.0):
    """Cast face from a to b with the marks of its forms: fine joints, wider ones between two pours. Pitches
    and places on the long south face from an aerial of 17 November 2026, on the other faces a guess."""
    d, length = unit(b - a), np.linalg.norm(b - a)
    pours = [s for s in 35.56 + WALL_POUR * np.arange(-5, 6) if start + 0.3 < s < length - 0.3]
    forms = [s for s in 31.18 + WALL_FORM * np.arange(-24, 31) if start + 0.3 < s < length - 0.3]
    forms = [s for s in forms if min((abs(s - q) for q in pours), default=1) > 0.25]
    edges = sorted([start, *pours, *forms, length])
    for s in pours:  # shadow in the wide joints
        top = tops[0] + (tops[1] - tops[0]) * s / length - 0.02
        p, q = a + d * (s - 0.02) + UP * foot, a + d * (s + 0.02) + UP * foot
        K.mat("wallJoint").slab([p, q, q + UP * (top - foot), p + UP * (top - foot)], 0.017)
    K.mat("wallC")
    for s0, s1 in zip(edges, edges[1:]):
        g0, g1 = (0.012 if s in pours else 0.007 for s in (s0, s1))
        p, q = a + d * (s0 + g0), a + d * (s1 - g1)
        t0, t1 = (tops[0] + (tops[1] - tops[0]) * s / length - 0.01 for s in (s0, s1))
        for j in range(4):
            z0, z1 = (max(foot, t - WALL_LIFT * (j + 1) + 0.008) for t in (t0, t1))
            u0, u1 = t0 - WALL_LIFT * j, t1 - WALL_LIFT * j
            if min(u0 - z0, u1 - z1) > 0.05:
                K.slab([p + UP * z0, q + UP * z1, q + UP * u1, p + UP * u0], 0.02)


def wall_plates(K, a, b, tops, foot, rake):
    """Steel cladding from a to b: two rows of lying plates with studs, one of upright plates, below them a
    stained band. rake: the two distances from a where it ends at the top and at the foot."""
    d = unit(b - a)
    out = V(d[1], -d[0], 0)
    slope = (tops[1] - tops[0]) / np.linalg.norm(b - a)
    rows = [tops[0] - h for h in (0.02, 1.22, 2.44, 4.88)]  # heights at a; the rows follow the wall's top

    def end(z):
        return rake[0] + (rake[1] - rake[0]) * (rows[0] - z) / (rows[0] - foot)

    def P(s, z, o):
        return a + d * s + out * o + UP * (z + slope * s)

    # Dark strips in the joints only. A dark sheet behind all of it shows through the plates from far away,
    # where the depth buffer cannot tell a few centimetres apart.
    K.mat("wallJoint")
    for z in rows:
        e = end(z)
        K.slab(
            [P(0, z - 0.03, 0.022), P(e, z - 0.03, 0.022), P(e, z + 0.02, 0.022), P(0, z + 0.02, 0.022)], 0.02
        )
    for i, (first, pitch) in enumerate(((0.43, 2.4), (0.43, 2.4), (0.76, 1.19))):
        z1, z0 = rows[i] - 0.012, rows[i + 1] + 0.012
        edges = [0.0, *(s for s in first + pitch * np.arange(30) if 0.2 < s < end(z1) - 0.1)]
        for s, e in zip(edges, [*edges[1:], 1e3]):
            q0, q1 = min(e - 0.018, end(z0)), min(e - 0.018, end(z1))
            if s:
                K.mat("wallJoint").slab(
                    [P(s + o, z, 0.022) for o, z in ((-0.03, z0), (0.03, z0), (0.03, z1), (-0.03, z1))], 0.02
                )
            K.mat("wallPlate").slab(
                [P(s + 0.018, z0, 0.07), P(q0, z0, 0.07), P(q1, z1, 0.07), P(s + 0.018, z1, 0.07)], 0.05
            )
            K.mat("steelD")
            for k in range(5 if i < 2 else 0):
                for z in ((z1 - 0.09, (z0 + z1) / 2, z0 + 0.07), ((z0 + z1) / 2, z0 + 0.07))[i]:
                    x = e - pitch + 0.12 + 0.54 * k if e < 1e3 else s + 0.12 + 0.54 * k
                    if s + 0.05 < x < end(z) - 0.05:
                        K.tube(P(x, z, 0.068), P(x, z, 0.103), 0.03, 6)
    # the band: smooth noise on a grid, lighter towards the west
    rng = np.random.default_rng(5)
    n, m = max(4, int(rake[1] / 0.42)), 8
    noise = (
        0.5 * rng.random((m + 1, n + 1)) + 0.5 * np.repeat(rng.random((m + 1, n // 3 + 1)), 3, 1)[:, : n + 1]
    )
    v, tone = [], []
    for j in range(m + 1):
        z = foot + (rows[3] - 0.01 - foot) * j / m
        for i in range(n + 1):
            v.append(P(end(z) * i / n, z, 0.055))
            pale = max(0.0, 1 - v[-1][0] / 15) * (1 if 0 < j < m else 0.4)
            tone.append(min(1.0, 0.05 + 0.6 * noise[j, i] * (1 if 0 < j < m else 0.4) + 0.42 * pale))
    w = n + 1
    faces = [(j * w + i, j * w + i + 1, j * w + w + i + 1, j * w + w + i) for j in range(m) for i in range(n)]
    K.mat("wallBand").add(v, faces, tone)


def blast_wall(K):
    """Concrete wall south of the tanks, 0.9 m thick, with a short western leg that turns away from the pad.
    Ends, bend and top from the aerials of 7 and 13 December 2026; form joints, steel cladding with its raked
    end and the stained band below it from one of 17 November. How the cladding goes on over the short leg,
    which the tower's arm hides there, is a guess."""
    d0, d1 = unit(WALL_BEND - WALL_W), unit(WALL_E - WALL_BEND)
    n0, n1 = V(d0[1], -d0[0], 0), V(d1[1], -d1[0], 0)  # to the south
    m = unit(n0 + n1)
    m = m / float(m @ n1)
    south = [WALL_W + n0 * 0.43, WALL_BEND + m * 0.43, WALL_E + n1 * 0.43]
    north = [WALL_W - n0 * 0.43, WALL_BEND - m * 0.43, WALL_E - n1 * 0.43]
    tops = (9.83, 9.8, 9.64)
    v = [(p[0], p[1], z) for q in (south, north) for p, z in zip(q, tops)]  # 0-2 south, 3-5 north top edge
    v += [(p[0], p[1], 0.0) for p in (*south, *north)]  # 6-8 and 9-11: the same points on the ground
    faces = [(0, 1, 4, 3), (1, 2, 5, 4), (6, 7, 1, 0), (7, 8, 2, 1), (10, 9, 3, 4), (11, 10, 4, 5)]
    K.mat("wallC").add(v, [*faces, (9, 6, 0, 3), (8, 11, 5, 2)])
    s0, s1, s2 = (p + n * 0.02 for p, n in zip(south, (n0, m, n1)))
    t0, t1, t2 = (p - n * 0.02 for p, n in zip(north, (n0, m, n1)))
    wall_forms(K, s1, s2, tops[1:], WALL_FOOT[1] - 0.05, 27.5)
    wall_forms(K, t1, t0, (tops[1], tops[0]), YARD)
    wall_forms(K, t2, t1, (tops[2], tops[1]), GRADE)
    leg = float(np.linalg.norm(s1 - s0))
    wall_plates(K, s1, s2, tops[1:], WALL_FOOT[0] - 0.05, (28.63, 31.8))
    wall_plates(K, s0, s1, tops[:2], WALL_FOOT[0] - 0.4, (leg, leg))


def wall_tanks(K):
    """The two white upright tanks inside the wall's west end: platforms, the vent pipe that joins their tops
    and comes down beside the wall, and the line along their feet. Measured in the aerials of November and
    December 2026; platform details, manway and lifting lugs from a ground photo of 5 November."""
    r, top, shoulder, base = 1.57, 13.6, 4.1, YARD + 0.12
    tanks = V(3.06, 60.48, 0), V(7.72, 61.4, 0)
    d = unit(tanks[1] - tanks[0])
    n = V(-d[1], d[0], 0)  # to the north
    K.mat("ribF1").prism(
        [
            tuple((tanks[i] + d * s + n * o)[:2])
            for i, s, o in ((0, -2.3, -2.4), (1, 2.6, -2.4), (1, 2.6, 2.3), (0, -2.3, 2.3))
        ],
        GRADE,
        base,
    )
    for c in tanks:
        K.mat("white").tank(c + UP * (shoulder - 0.72 * r), c + UP * top, r, 0.6, 40)
        for z in (shoulder, 6.6, 9.1, 11.75):
            weld(K, c + UP * z, UP, r, 40)
        for k in range(4):
            a = math.radians(57 + 90 * k)
            e, t = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0)
            K.mat("white").beam(
                c + e * (r - 0.02) + UP * base, c + e * (r - 0.02) + UP * (shoulder + 0.5), 0.14, 0.42, t
            )
            K.mat("steelD").cbox(c + e * (r - 0.02) + UP * (base + 0.02), (0.5, 0.5, 0.04))
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                q = c + e * (r - 0.02) + V(0.2 * i, 0.2 * j, base)
                K.tube(q, q + UP * 0.11, 0.022, 6)
        for s in (-1, 1):  # lifting lugs on the shoulder
            K.mat("white").beam(
                c + d * s * (r + 0.03) + UP * 11.5, c + d * s * (r + 0.03) + UP * 12.35, 0.26, 0.06, n
            )
        flange(K, c - d * 0.75 + n * -0.6 + UP * (top + 0.12), UP, 0.09)
        K.mat("white").tube(
            c - d * 0.75 - n * 0.6 + UP * (top - 0.4), c - d * 0.75 - n * 0.6 + UP * (top + 0.1), 0.09, 14
        )
        # platform of bar grating round the nozzle, on two brackets
        z = top + 0.3
        K.mat("steelD")
        for s in (-0.95, 0.95):
            K.beam(c + d * s - n * 0.45 + UP * (z - 0.1), c + d * s + n * 1.35 + UP * (z - 0.1), 0.1, 0.2)
            K.mat("white").beam(
                c + d * s * 0.8 + n * 1.3 + UP * 12.1, c + d * s * 0.8 + n * 1.5 + UP * (z - 0.1), 0.12
            )
            K.mat("steelD")
        for t in np.arange(-0.45, 1.36, 0.1):
            if t > 0.3 or t < -0.3:
                K.beam(c - d * 0.95 + n * t + UP * z, c + d * 0.95 + n * t + UP * z, 0.02, 0.05)
            else:
                for s in (-1, 1):
                    K.beam(c + d * s * 0.95 + n * t + UP * z, c + d * s * 0.32 + n * t + UP * z, 0.02, 0.05)
        corners = [(-0.95, 0.2), (-0.95, 1.35), (0.95, 1.35), (0.95, -0.45), (-0.95, -0.45)]
        K.mat("steel").rail([c + d * s + n * t + UP * z for s, t in corners], 1.1, 0.024, 1.1)
        # vent nozzle up to the header
        K.mat("taupe").tube(c + UP * (top - 0.1), c + UP * 15.3, 0.16, 18)
        for h in (0.55, 0.95):
            flange(K, c + UP * (top + h), UP, 0.16, m="taupe")
    # header over both tanks and the riser between them and the wall
    a, b = tanks[1] + d * 0.45 + UP * 15.3, tanks[0] - d * 0.55 + UP * 15.3
    foot = V(3.35, 57.95, 0)
    K.mat("taupe").tube(a, b, 0.17, 18)
    blind(K, a, d, 0.17, 12, "taupe")
    flange(K, b + d * 0.12, d, 0.17, m="taupe")
    q = b - d * 0.25
    K.mat("taupe").pipe([b, q, V(foot[0], foot[1], 15.3), foot + UP * 2.5, foot + V(0, 0.9, 2.5)], 0.16, 18)
    for z in (12.6, 6.0):
        flange(K, foot + UP * z, UP, 0.16, m="taupe")
    c = tanks[0] - d * 0.75 - n * 0.6
    K.mat("taupe").pipe([c + UP * (top + 0.2), c + UP * 14.5, V(foot[0], foot[1] + 0.05, 14.5)], 0.05, 12)
    # flanged manway low on the west tank, and the bottom line that runs round the east tank to the wall
    e = unit(-d - n * 0.35)
    c = tanks[0] + UP * 4.75
    K.mat("white").tube(c + e * (r - 0.2), c + e * (r + 0.28), 0.36, 24)
    blind(K, c + e * (r + 0.24), e, 0.36, 20, "white")
    z = base + 0.45
    path = [(4.2, 62.2), (9.4, 63.05), (11.4, 63.35), (12.0, 60.6), (12.2, 58.6)]
    K.mat("bareF").pipe(
        [(*tanks[0][:2], 3.0), (*tanks[0][:2], z), (3.4, 62.05, z), *((*p, z) for p in path)], 0.14, 16
    )
    K.mat("bareF").pipe([(*tanks[1][:2], 3.0), (*tanks[1][:2], z), (7.45, 62.75, z)], 0.14, 16)
    for p in (path[0], path[1], path[3]):
        flange(K, (*p, z), unit(V(1.0, 0.18, 0)) if p is not path[3] else (0.2, -1, 0), 0.14)
        K.mat("steelD").beam((*p, base - 0.1), (*p, z - 0.14), 0.14)


def pipe_stands(K):
    """Row of 13 filling connections along the west side of the first tank: a pipe out of the ground, an elbow
    and a ribbed coupling that points west, with a black support and a white bollard in front. A cabinet on a
    post stands at the north end; what is in it is not known.

    Row and pitch from an aerial of 13 December 2026, heights and shapes from 17 and 25 November. The
    joints low on the east side, into a header pipe, are only seen as bright spots; their form is a guess."""
    d = unit(V(-0.2077, 1.0, 0))
    w = V(-d[1], d[0], 0)  # to the west
    first, pitch = V(12.25, 76.5, 0), 1.461
    for k in range(15):
        end = first + d * pitch * k
        if k not in (4, 5, 6):
            q = end + V(-0.33, -0.98, 0)
            g = ground(*q[:2])
            K.mat("white").tube(q + UP * g, q + UP * (g + 1.05), 0.08, 14)
            K.lathe(q + UP * (g + 1.05), q + UP * (g + 1.1), [(0, 0.08), (0.6, 0.06), (1, 0.01)], 14)
        if k > 12:
            continue
        p = end - w * 0.66
        g = ground(*p[:2])
        z = g + 1.5
        a, b = p + UP * z, end + UP * z
        K.mat("bareF").pipe([p + UP * (g - 0.05), a, b - w * 0.4], 0.047, 14, 2.6)
        rib = [(0, 0.05), (0.02, 0.085), (0.12, 0.085), (0.14, 0.055), (0.24, 0.055), (0.26, 0.08)]
        rib += [(0.36, 0.08), (0.38, 0.055), (0.5, 0.055), (0.52, 0.078), (0.62, 0.078), (0.64, 0.06)]
        K.mat("steel").lathe(b - w * 0.42, b - w * 0.02, [*rib, (0.8, 0.06), (0.82, 0.075), (1, 0.075)], 18)
        K.mat("dark").tube(b - w * 0.03, b, 0.066, 18)
        for s in (-1, 1):  # cam levers of the coupling
            K.mat("steelD").beam(b - w * 0.08 + d * s * 0.075, b - w * 0.22 + d * s * 0.1, 0.03, 0.012)
        K.mat("black").tube(b - w * 0.47 - d * 0.21, b - w * 0.47 + d * 0.21, 0.014, 8)  # valve handle
        K.mat("steel").lathe(
            a + w * 0.12, a + w * 0.26, [(0, 0.05), (0.25, 0.072), (0.75, 0.072), (1, 0.05)], 14
        )
        q = p + w * 0.17
        K.mat("bareF").beam(q + UP * g, q + UP * (z - 0.05), 0.1)
        K.mat("black").cbox(q + UP * (g + 0.015), (0.28, 0.28, 0.03))
        for s in (-1, 1):
            K.tube(q + d * 0.1 * s + UP * g, q + d * 0.1 * s + UP * (g + 0.06), 0.016, 6)
        K.beam(q + UP * (g + 0.95), p + UP * (g + 0.95), 0.06, 0.05)
        ring(K, p + UP * (g + 0.95), UP, 0.047, 0)
        c = p + UP * (g + 0.3)  # joint on the east side, into the header pipe
        K.mat("bareF").tube(c, c - w * 0.42, 0.05, 14)
        for s in (0.12, 0.27):
            flange(K, c - w * s, w, 0.05, 6)
    # the northernmost stand carries a cabinet with a small light on top instead of a connection
    q = first + d * pitch * 13 - w * 0.45
    g = ground(*q[:2])
    K.mat("steelD").beam(q + UP * g, q + UP * (g + 2.2), 0.09)
    K.cbox(q + UP * (g + 0.015), (0.28, 0.28, 0.03))
    c = q + w * 0.17 + UP * (g + 1.4)
    K.mat("alu").beam(c - UP * 0.42, c + UP * 0.42, 0.42, 0.22, d)
    K.beam(c + w * 0.115 - UP * 0.36, c + w * 0.115 + UP * 0.36, 0.36, 0.012, d)
    for s in (-0.3, 0.3):  # brackets to the post
        K.mat("steelD").beam(c + UP * s - d * 0.18 - w * 0.12, c + UP * s + d * 0.18 - w * 0.12, 0.04, 0.03)
    K.tube(c - UP * 0.42, c - UP * 1.36, 0.02, 10)  # conduit down to the ground
    K.mat("alu").lathe(
        q + UP * (g + 2.2), q + UP * (g + 2.36), [(0, 0.05), (0.2, 0.09), (0.8, 0.09), (1, 0.03)], 16
    )
    axis = [first - w * 1.08 + d * s for s in (-0.45, *np.arange(1, 14, 3) * pitch, 13 * pitch + 3.4)]
    line = [p + UP * (ground(*p[:2]) + 0.3) for p in axis]
    turn = line[-1] - w * 2.4  # the header turns east under the first tank; where it ends is not seen
    K.mat("bareF").pipe([*line, turn, turn - UP * 0.5], 0.13, 18, 1.6)
    blind(K, line[0], -d, 0.13, 8, "bareF")
    for p, q in zip(line, line[1:]):
        weld(K, p + (q - p) * 0.5, d, 0.13, 18)
        K.mat("black").beam(p + (q - p) * 0.4 - UP * 0.32, p + (q - p) * 0.4 - UP * 0.12, 0.14, 0.4)
        K.mat("bareF")


def lid(K, x, y, r, m="column"):
    """Round cast cover in a low concrete collar."""
    g = ground(x, y)
    K.mat("concL").tube((x, y, g - 0.05), (x, y, g + 0.012), r + 0.12, 28)
    K.mat(m).tube((x, y, g), (x, y, g + 0.025), r, 28)
    K.mat("steelD")
    for i in (-1, 1):  # lifting pockets
        K.cbox((x + 0.6 * r * i, y, g + 0.026), (0.12, 0.05, 0.006))


COL["slabT"], COL["slabRust"] = (0.605, 0.59, 0.565), (0.565, 0.505, 0.45)  # cast slab, its stained edge


def cast_slab(K):
    """Two lanes of cast concrete west of the first tank: joints, tyre marks and stained edges.

    Corners, joints and dark bands from aerials of 17 November and 13 December. The marks are drawn as soft
    bands, not one by one; the west end of both lanes is a guess."""

    def quad(q, z, m, cells=(1, 1), shade=None):
        """Patch between four corners (SW, SE, NE, NW) laid on the ground; shade(x, y) = 0 dark .. 1 light."""
        n, k = cells
        q = [V(*p, 0) for p in q]
        v = []
        for j in range(k + 1):
            a, b = q[0] + (q[3] - q[0]) * j / k, q[1] + (q[2] - q[1]) * j / k
            v += [a + (b - a) * i / n for i in range(n + 1)]
        tone = [float(np.clip(shade(*p[:2]), 0, 1)) for p in v] if shade else [0.5] * len(v)
        faces = [
            (i + j * (n + 1), i + 1 + j * (n + 1), i + 1 + (j + 1) * (n + 1), i + (j + 1) * (n + 1))
            for j in range(k)
            for i in range(n)
        ]
        K.mat(m).add([(p[0], p[1], ground(*p[:2]) + z) for p in v], faces, tone)

    def strip(a, b, w, z, m):
        """Line of width w along the ground, cut where the ground bends."""
        a, b = V(*a, 0), V(*b, 0)
        n = unit(b - a) @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) * w / 2
        k = max(1, round(2 * np.linalg.norm(b - a)))
        for i in range(k):
            p, q = a + (b - a) * i / k, a + (b - a) * (i + 1) / k
            quad([(p + n)[:2], (q + n)[:2], (q - n)[:2], (p - n)[:2]], z, m)

    def bands(s, rows):
        return sum(d * math.exp(-(((s - c) / w) ** 6)) for c, w, d in rows)

    def patchy(x, y, k):  # uneven wear, the same every time
        a, b = math.sin(1.7 * x + 2.3 * y + k), math.sin(4.1 * y - 2.9 * x + 2 * k)
        return a * b + 0.6 * math.sin(7.3 * x + k)

    def south(x, y):  # tyre marks run north-south, so they depend on the distance along the lane
        s = x + 0.2 * (y - 82) + 0.06 * math.sin(1.3 * y)
        rows = ((2.6, 0.4, 0.13), (3.9, 0.2, 0.16), (5.2, 0.15, 0.12), (7.3, 0.55, 0.15), (0.2, 0.9, 0.1))
        return 0.66 - bands(s, rows) + 0.035 * patchy(x, y, 1)

    def north(x, y):
        s = x + 0.2 * (y - 82) + 0.05 * math.sin(1.7 * y)
        v = y - 0.19 * x  # across the lane, from joint to joint
        far = min(1.0, max(0.05, (v - 85.2) / 2.8))
        rows = ((1.1, 0.75, 0.62), (2.6, 0.24, 0.55), (3.55, 0.3, 0.62), (4.75, 0.36, 0.66), (6.6, 0.6, 0.45))
        light = bands(v, ((88.75, 0.3, 0.4), (90.0, 0.14, 0.25)))
        broken = 0.75 + 0.25 * math.sin(5.2 * v) * math.sin(2.1 * v + 1)
        tone = 0.74 - far * broken * (0.14 + bands(s, rows))
        return tone + light * far * (0.7 - tone) / 0.4 + 0.045 * patchy(x, y, 4)

    def stain(x, y):
        return 0.5 + 0.35 * patchy(0.6 * x, 0.6 * y, 2)

    m = "slabT"
    quad([(-2.5, 78.3), (20.0, 82.9), (20.0, 87.45), (-2.5, 83.4)], 0.014, m, (134, 20), south)
    quad([(0.1, 83.9), (9.5, 85.6), (8.1, 92.5), (-1.1, 91.05)], 0.018, m, (110, 70), north)
    strip((0.1, 83.92), (14.3, 86.43), 0.045, 0.021, "asphalt")
    joints = ((84.0, 86.22), (85.18, 87.05), (85.8, 87.72), (87.38, 89.1), (87.6, 89.7), (90.2, 91.3))
    for y0, y1 in joints:  # sealed joints across the north lane, from edge to edge
        a, b = V(-1.75, y0, 0), V(8.75, y1, 0)
        t = [(b - a) * k / 100 for k in range(-5, 106)]
        t = [a + q for q in t]
        t = [q for q in t if 0.1 - 0.168 * (q[1] - 83.9) < q[0] < 9.4 - 0.203 * (q[1] - 85.6)]
        strip(t[0][:2], t[-1][:2], 0.035, 0.027, "conc")
    for x0, x1, m in (
        (9.34, 9.95, "asphalt"),
        (7.72, 8.42, "conc"),
        (5.17, 6.0, "conc"),
        (2.6, 3.4, "conc"),
    ):
        strip((x1, 80.02 + 0.2068 * (x1 - 6)), (x0, 84.96 + 0.1726 * (x0 - 6)), 0.035, 0.022, m)
    for a, b, t in (  # brown strips along the edges, each with a pale curb line outside
        ((9.66, 85.5), (8.26, 92.45), 0.3),
        ((9.5, 85.72), (14.3, 86.6), 0.24),
        ((-2.5, 78.12), (14.3, 81.56), 0.26),
        ((-0.05, 83.85), (-1.25, 91.0), 0.26),
        ((-1.25, 91.2), (8.2, 92.68), 0.26),
        ((-2.5, 83.52), (-0.05, 83.96), 0.26),
    ):
        a, b = V(*a, 0), V(*b, 0)
        n = V(b[1] - a[1], a[0] - b[0], 0) / np.linalg.norm(b - a) * t / 2
        quad([(a - n)[:2], (b - n)[:2], (b + n)[:2], (a + n)[:2]], 0.016, "slabRust", (24, 2), stain)
    strip((-2.5, 77.92), (14.3, 81.36), 0.09, 0.02, "concL")
    strip((9.88, 85.55), (8.48, 92.5), 0.09, 0.02, "concL")


def farm_ground(K):
    """Ground details round the pipe hall: cast slab, covers, bollards, and the line that leaves the west rack
    for a red valve group. All places from the aerial of 13 December."""
    cast_slab(K)
    for x, y in ((4.72, 99.8), (-2.03, 98.3), (7.2, 113.25)):
        lid(K, x, y, 0.5)
    lid(K, 1.31, 99.0, 0.5, "conc")
    for x, y in ((-16.9, 107.49), (-19.78, 106.84), (-23.47, 106.4), (-27.75, 105.82), (-3.87, 65.56)):
        lid(K, x, y, 0.52, "steelD")
    for x, y in ((-4.82, 60.52), (-4.39, 62.96)):
        lid(K, x, y, 0.75, "concD")
    K.mat("white")
    for x, y in (
        (-13.33, 109.08),
        (-14.49, 108.9),
        (-15.67, 108.62),
        (-15.39, 107.37),
        (-8.48, 109.7),
        (-9.81, 109.58),
        (-11.0, 109.55),
        (-10.43, 108.45),
        (4.76, 115.86),
        (5.28, 114.51),
        (5.59, 112.82),
        (5.98, 111.32),
        (6.32, 109.67),
        (6.76, 108.12),
        (7.03, 106.75),
        (7.43, 105.17),
        (7.2, 116.21),
        (8.95, 116.34),
        (10.6, 116.16),
        (12.14, 116.24),
    ):
        g = ground(x, y)
        K.tube((x, y, g), (x, y, g + 1.05), 0.075, 12)
        K.lathe((x, y, g + 1.05), (x, y, g + 1.1), [(0, 0.075), (0.6, 0.055), (1, 0.01)], 12)
    # line along the ground from the foot of the west rack, under a steel ramp, to two red valves
    x, y = in_hall(2.42, 35.7)
    z = YARD + 0.14
    K.mat("bareF").pipe(
        [(x, y, z + 0.4), (x, y, z), (-28.7, 97.4, z), (-29.7, 100.4, z), (-29.75, 102.0, z)], 0.11, 14
    )
    a, b = V(-26.3, 98.05, 0), V(-28.35, 97.45, 0)
    d = unit(b - a)
    n = V(-d[1], d[0], 0)
    for s in (-1, 1):
        q = [a + n * 0.62 * s, b + n * 0.62 * s, b + n * 0.16 * s, a + n * 0.16 * s]
        q = [p + UP * (YARD + (0.02 if i < 2 else 0.31)) for i, p in enumerate(q)]
        K.mat("steel").slab(q if s < 0 else q[::-1], 0.02)
    K.slab([p + UP * (YARD + 0.31) for p in (a - n * 0.16, b - n * 0.16, b + n * 0.16, a + n * 0.16)], 0.02)
    for y in (100.7, 101.6):
        hand_valve(K, (-29.72, y, z), (0, 1, 0), 0.11)
        K.mat("red").pipe(
            [(-29.72, y + 0.35, z), (-29.3, y + 0.35, z), (-29.3, y + 0.35, z + 0.75)], 0.07, 12
        )
        flange(K, (-29.3, y + 0.35, z + 0.5), UP, 0.07, m="red")
    blind(K, (-29.75, 102.0, z), (0, 1, 0), 0.11, 8)


def build():
    K = Kit("GRP_farm")
    grade(K)
    for x, y, t, r, z in (
        (31.68, 115.6, 22.6, 1.8, 3.35),
        (36.96, 116.8, 22.6, 1.8, 3.35),
        (50.5, 119.95, 17.05, 1.5, 2.93),
        (55.2, 120.95, 17.05, 1.5, 2.93),
    ):
        cryo_tank(K, x, y, t, r, z, t > 20)
        K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, GRADE + 0.15))
        # drain with a handwheel on the south side
        K.mat("pipeB").pipe([(x, y, 2.8), (x, y, 2.1), (x + 0.2, y - 2.6, 2.1)], 0.14, 10)
        hand_valve(K, (x + 0.15, y - 1.9, 2.1), (0.08, -1, 0), 0.14, "steelD")
    north_front(K)
    stair_tower(K)
    pit(K)
    blast_wall(K)
    main_rack(K)
    canopies(K)
    tube_stack(K, 19.95, 111.31, 5)
    tube_stack(K, 19.35, 114.7, 3)
    gas_front(K)
    gas_link(K)
    west_manifold(K)
    # black frame east of it; what it carries is outside the 25 November photo
    for x, y in ((26.24, 107.29), (25.75, 110.01)):
        K.mat("black").beam((x, y, GRADE), (x, y, 5.6), 0.2)
        K.mat("steel").cbox((x, y, GRADE + 0.05), (0.5, 0.5, 0.04))
        for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            K.tube(
                (x + 0.18 * i, y + 0.18 * j, GRADE + 0.06),
                (x + 0.18 * i, y + 0.18 * j, GRADE + 0.14),
                0.025,
                6,
            )
    K.mat("black").beam((26.31, 106.9, 5.5), (25.68, 110.4, 5.5), 0.2)
    gas_container(K)
    gas_feed(K)
    pipe_hall(K)
    wall_tanks(K)
    pipe_stands(K)
    farm_ground(K)
    # dark paving patches east of the pit, on the slope down from the farm
    for q in (
        ((74.7, 97.7), (84.9, 102.1), (84.0, 109.3), (74.1, 105.4)),
        ((84.6, 100.1), (97.3, 101.5), (97.6, 105.4), (84.4, 104.0)),
    ):
        K.mat("concD").slab(
            [(x, y, max(0.0, GRADE - (x - 74) / 12 * (GRADE + 0.03)) + 0.03) for x, y in q], 0.05
        )
    return K.done()
