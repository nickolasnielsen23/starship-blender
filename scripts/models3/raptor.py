"""Raptor 3, sea level, as it flies on the booster. Heights and radii read off SpaceX's side-by-side photo of
Raptor 1, 2 and 3 (August 2024), scaled to the published 1.3 m nozzle exit (+-0.02 m). Pipe routes, the cover
over the methane pump and the markings are from a photo of a V3 booster with its engines (+-0.05 m), finishes,
clamps and thin lines from ground-level photos of 2026.

Frame: z up from the nozzle exit, chamber axis at x = y = 0, methane pump at -x, main methane pipe at +y."""

import math

import numpy as np

import boosterparts as bp
import materials
from kit import COL, V, unit
from parts import part, rbox, turn

COL.update(
    {
        "boPre": (0.155, 0.15, 0.148),  # mottled dark casting of the preburner
        "boHeat": (0.33, 0.36, 0.42),  # band of bare metal, blue from heat
        "boGold": (0.66, 0.52, 0.27),  # thin tubes round the throat
    }
)
materials.SURF.update(
    {
        "boPre": materials.surf(0.52, 0.10, (0.28, 0.27, 0.26), 0.14, metal=0.45, part=(0.10, 0.03)),
        "boHeat": materials.surf(0.36, 0.25, (0.20, 0.14, 0.10), 0.08, metal=0.9, part=(0.06, 0.03)),
        "boGold": materials.surf(0.32, 0.4, (0.06, 0.06, 0.06), 0.06, metal=0.9, part=(0.10, 0.02)),
    }
)

PUMP_X = -0.55
EXIT_R = 0.648
# where the feed lines enter the booster's bulkhead: x and radius of the oxygen and the methane line
OXYGEN_LINE, METHANE_LINE = (0.0, 0.12), (PUMP_X, 0.075)

# numbers of the chambers that can be read beside an engine's number; the others are made up
CHAMBERS = {47: 8, 92: 43, 98: 66, 63: 21, 72: 37, 50: 11}
LUGS, LUG_R, LUG_Z = (-38, 38), 0.255, 2.115  # eyes for the steering actuators

# outer walls as (height, radius); smooth() rounds them, a repeated height is a step
BELL = (
    (0, EXIT_R),
    (0.1, 0.637),
    (0.25, 0.612),
    (0.45, 0.57),
    (0.65, 0.518),
    (0.85, 0.455),
    (1.02, 0.39),
    (1.06, 0.373),
)
BELL_INSIDE = (
    (0, EXIT_R - 0.02), (0.25, 0.592), (0.45, 0.55), (0.65, 0.498), (0.85, 0.435), (1.05, 0.355),
    (1.2, 0.285),
    (1.35, 0.205), (1.46, 0.145), (1.53, 0.122), (1.6, 0.14), (1.68, 0.17), (1.85, 0.17),
)  # fmt: skip
CONE = (
    (1.06, 0.365),
    (1.1, 0.352),
    (1.145, 0.345),
    (1.19, 0.335),
    (1.225, 0.3),
    (1.31, 0.258),
    (1.4, 0.21),
    (1.46, 0.185),
)
THROAT = (
    (1.46, 0.165),
    (1.51, 0.135),
    (1.545, 0.13),
    (1.58, 0.138),
    (1.61, 0.16),
    (1.625, 0.17),
    (1.64, 0.18),
    (1.67, 0.19),
)
BARREL = ((1.67, 0.2), (1.7, 0.207), (1.75, 0.209), (1.81, 0.209), (1.85, 0.215))
NECK = ((1.85, 0.225), (1.885, 0.245), (1.93, 0.25))
METHANE_OUTLET = (
    (1.925, 0.172), (1.9, 0.15), (1.875, 0.124), (1.85, 0.121), (1.83, 0.125), (1.8, 0.118), (1.765, 0.108),
    (1.73, 0.11), (1.69, 0.123), (1.66, 0.127), (1.63, 0.121), (1.61, 0.11), (1.585, 0.105),
)  # fmt: skip
# cover over the methane pump and its valves: height, share of the full outline
PUMP_COVER = (
    (2.03, 0.72), (2.05, 0.82), (2.1, 0.93), (2.17, 0.98), (2.235, 1), (2.235, 1.05), (2.247, 1.05),
    (2.247, 0.99),
    (2.28, 0.86), (2.32, 0.6), (2.345, 0.42), (2.36, 0.37),
)  # fmt: skip
# strokes of the stencilled markings, as (across, up) in a box 0.6 wide and 1 high, with the stencil's gaps
STROKES = {
    "0": (((0.24, 0), (0.08, 0.12), (0, 0.3), (0, 0.7), (0.08, 0.88), (0.24, 1)),
          ((0.36, 0), (0.52, 0.12), (0.6, 0.3), (0.6, 0.7), (0.52, 0.88), (0.36, 1))),
    "1": (((0.1, 0.8), (0.3, 1), (0.3, 0.56)), ((0.3, 0.46), (0.3, 0))),
    "2": (((0, 0.74), (0.08, 0.93), (0.3, 1), (0.54, 0.9), (0.58, 0.7), (0.4, 0.44)), ((0.33, 0.36),
          (0, 0), (0.6, 0))),
    "3": (((0.02, 0.86), (0.22, 1), (0.48, 0.94), (0.55, 0.74), (0.45, 0.58), (0.24, 0.53)),
          ((0.45, 0.48), (0.6, 0.28), (0.5, 0.06), (0.26, 0), (0, 0.14))),
    "4": (((0.42, 0), (0.42, 0.2)), ((0.6, 0.27), (0, 0.27), (0.42, 1), (0.42, 0.37))),
    "5": (((0.56, 1), (0.08, 1), (0.05, 0.56)), ((0.12, 0.58), (0.36, 0.64), (0.58, 0.48), (0.58, 0.18),
          (0.4, 0), (0, 0.06))),
    "6": (((0.5, 0.95), (0.3, 1), (0.08, 0.8), (0, 0.45), (0.04, 0.14), (0.24, 0)),
          ((0.36, 0), (0.56, 0.12), (0.58, 0.42), (0.38, 0.58), (0.12, 0.5))),
    "7": (((0, 1), (0.6, 1), (0.42, 0.55)), ((0.38, 0.45), (0.22, 0))),
    "8": (((0.25, 0.54), (0.05, 0.7), (0.1, 0.95), (0.25, 1)), ((0.35, 1), (0.5, 0.95), (0.55, 0.7),
          (0.35, 0.54)),
          ((0.25, 0.46), (0, 0.28), (0.06, 0.05), (0.25, 0)), ((0.35, 0), (0.54, 0.05), (0.6, 0.28),
          (0.35, 0.46))),
    "9": (((0.1, 0.05), (0.3, 0), (0.52, 0.2), (0.6, 0.55), (0.56, 0.86), (0.36, 1)),
          ((0.24, 1), (0.04, 0.88), (0.02, 0.58), (0.22, 0.42), (0.48, 0.5))),
    "T": (((0, 1), (0.6, 1)), ((0.3, 0.9), (0.3, 0))),
    "C": (((0.6, 0.85), (0.35, 1), (0.08, 0.86), (0, 0.5), (0.08, 0.14), (0.35, 0), (0.6, 0.15)),),
    "A": (((0, 0), (0.3, 1), (0.6, 0)), ((0.18, 0.3), (0.42, 0.3))),
    "S": (((0.56, 0.86), (0.3, 1), (0.04, 0.84), (0.08, 0.6), (0.5, 0.42), (0.58, 0.16), (0.3, 0),
          (0, 0.14)),),
    "N": (((0, 0), (0, 1), (0.6, 0), (0.6, 1)),),
}  # fmt: skip


def smooth(profile, steps=2):
    """Catmull-Rom curve through the points of a profile or path."""
    p = np.array(profile, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        for u in np.arange(steps) / steps:
            out.append(b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a))))
    return [*out, p[-2]]


def turned(K, profile, n, x=0.0, y=0.0):
    """Open body of revolution about the vertical through (x, y); profile = (height, radius)."""
    z0, z1 = profile[0][0], profile[-1][0]
    K.lathe((x, y, z0), (x, y, z1), [((z - z0) / (z1 - z0), r) for z, r in profile], n, False)


def torus(K, x, z, r, tube, n=28, m=11):
    """Horizontal ring pipe round (x, 0)."""
    angles = [2 * math.pi * k / m for k in range(m + 1)]
    profile = [(0.5 + 0.5 * math.sin(a), r + tube * math.cos(a)) for a in angles]
    K.lathe((x, 0, z - tube), (x, 0, z + tube), profile, n, False)


def swept(K, path, r, n=10, steps=3):
    """Smooth pipe through the points; r: one radius, or one per point."""
    radii = [r] * len(path) if np.isscalar(r) else r
    pts = np.array(smooth([(*p, q) for p, q in zip(path, radii)], steps))
    v = []
    a = None
    for i, p in enumerate(pts):
        t = unit(pts[min(i + 1, len(pts) - 1)][:3] - pts[max(i - 1, 0)][:3])
        if a is None:
            a = np.cross(t, V(0, 0, 1) if abs(t[2]) < 0.9 else V(1, 0, 0))
        a = unit(a - t * (a @ t))
        b = np.cross(t, a)
        for k in range(n):
            c = 2 * math.pi * k / n
            v.append(p[:3] + (a * math.cos(c) + b * math.sin(c)) * p[3])
    m = len(pts)
    K.add(
        v,
        [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(m - 1)
            for i in range(n)
        ]
        + [tuple(range(n)), tuple((m - 1) * n + i for i in range(n))],
    )


def squarish(K, sections, n=32, turn=0.0):
    """Closed body with rounded-square sections (height, half width, power): power 2 is a circle."""
    v = []
    for z, r, power in sections:
        for k in range(n):
            a = 2 * math.pi * k / n
            c, s = math.cos(a), math.sin(a)
            q = r / (abs(c) ** power + abs(s) ** power) ** (1 / power)
            v.append((q * math.cos(a + turn), q * math.sin(a + turn), z))
    m = len(sections)
    f = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(m - 1)
        for i in range(n)
    ]
    K.add(v, [*f, tuple(range(n)), tuple((m - 1) * n + i for i in range(n))])


def squarish_along(K, p, d, length, half):
    """Box with rounded edges from p along the horizontal direction d."""
    t = V(-d[1], d[0], 0)
    v = []
    for u, k in ((0, 0.8), (0.08, 1), (0.92, 1), (1, 0.8)):
        for a in np.radians(np.arange(16) * 22.5):
            c, q = math.cos(a), math.sin(a)
            w = half * k / (c**4 + q**4) ** 0.25
            v.append(p + d * length * u + t * w * c + V(0, 0, w * q))
    f = [
        (16 * j + i, 16 * j + (i + 1) % 16, 16 * j + 16 + (i + 1) % 16, 16 * j + 16 + i)
        for j in range(3)
        for i in range(16)
    ]
    K.add(v, [*f, tuple(range(16)), tuple(range(48, 64))])


def studs(K, c, d, r, n, length, w, first=0.0):
    """n studs of the given length on a bolt circle round c, each with a hexagonal nut at its foot."""
    c, d = V(*c), unit(V(*d))
    _, a, b = K._fr(c, c + d)
    foot = [(0, w * 0.58, 6), (w, w * 0.58, 6)]
    pin = [(w, w * 0.32, 4), (length, w * 0.32, 4)]
    for i in range(n):
        t = first + 2 * math.pi * i / n
        p = c + (a * math.cos(t) + b * math.sin(t)) * r
        for ends in (foot, pin) if length > w else (foot,):
            m = ends[0][2]
            turns = [2 * math.pi * k / m for k in range(m)]
            v = [p + d * h + (a * math.cos(k) + b * math.sin(k)) * q for h, q, _ in ends for k in turns]
            K.add(v, [tuple(range(m, 2 * m)), *[(k, (k + 1) % m, m + (k + 1) % m, m + k) for k in range(m)]])


def plate_outline(grow=0.0, n=18):
    """Plate that carries both pumps: a large and a small disc joined by hollow flanks."""
    big, small = 0.292 + grow, 0.236 + grow
    a0, b0 = math.radians(128), math.radians(62)
    front = [(big * math.cos(a), big * math.sin(a)) for a in np.linspace(-a0, a0, n)]
    back = [
        (PUMP_X + small * math.cos(a), small * math.sin(a)) for a in np.linspace(b0, 2 * math.pi - b0, n - 6)
    ]
    waist = (-0.315, 0.206 + grow)
    flank = smooth([front[-1], waist, back[0]], 4)[1:-1]
    return [*front, *flank, *back, *[(x, -y) for x, y in flank[::-1]]]


def nozzle_and_chamber(K):
    K.mat("engine")
    turned(K, smooth(BELL), 56)
    lip = [(0, EXIT_R - 0.02), (0, EXIT_R + 0.003), (0.016, EXIT_R + 0.003), (0.020, EXIT_R - 0.002)]
    turned(K, lip, 56)
    for z in (0.62, 0.79, 1.005, 1.018, 1.031):  # fine lines round the bell
        ring_weld(K, z, surface(smooth(BELL), z), n=48)
    turned(K, [(1.050, 0.376), (1.050, 0.379), (1.064, 0.379), (1.064, 0.366)], 48)  # joint above the bell
    turned(K, smooth(CONE), 40)
    for z in (1.27, 1.36):
        ring_weld(K, z, surface(smooth(CONE), z))
    turned(K, smooth(THROAT), 28)
    turned(K, [(1.6, 0.13), (1.6, 0.168), (1.632, 0.168), (1.632, 0.15)], 28)
    turned(K, BARREL, 36)
    for z in (1.705, 1.728, 1.796, 1.812):
        ring_weld(K, z, surface(BARREL, z))
    turned(K, NECK, 36)
    torus(K, 0, 1.183, 0.365, 0.038, 48)  # lower and upper methane manifold
    torus(K, 0, 1.458, 0.183, 0.057, 36, 12)
    torus(K, 0, 1.672, 0.192, 0.034, 32)
    torus(K, 0, 1.848, 0.24, 0.047, 36)
    for z, r, tube, n in ((1.183, 0.365, 0.038, 8), (1.458, 0.183, 0.057, 5), (1.848, 0.24, 0.047, 6)):
        for i in range(n):  # welds round the manifolds' own tubes
            a = 360 * (i + 0.35) / n
            collar(K, bp.on(a, r, z), bp.on(a + 90, 1), tube, 0.004, 0.003, 12)
    for i in range(24):  # ribs between the lower manifold and the bell
        e = bp.on(15 * i + 4, 1)
        t = V(-e[1], e[0], 0) * 0.004
        K.hexa(
            [
                e * r + t * s + V(0, 0, z)
                for s in (-1, 1)
                for r, z in ((0.36, 1.075), (0.386, 1.085), (0.386, 1.160), (0.34, 1.160))
            ]
        )
    for z, r, turns in (
        (1.183, 0.403, (20, 75, 128, 250)),
        (1.458, 0.24, (55, 118, 300)),
        (1.672, 0.226, (115, 10)),
    ):
        for a in turns:
            boss(K, bp.on(a, r, z), bp.on(a, 1))
    K.mat("inconel")
    channels(K, BELL_INSIDE)
    K.lathe((0, 0, 1.85), (0, 0, 1.86), [(0, 0.17), (0, 0.001)], 32, False)  # injector face, a guess
    K.mat("black")
    for n, r in ((1, 0.0), (6, 0.036), (12, 0.072), (18, 0.108), (26, 0.144)):
        for i in range(n):
            c = bp.on(360 * i / n, r, 1.8492)
            ring = [c + bp.on(60 * k, 0.0085) for k in range(6)]
            K.add(ring, [tuple(range(6))])


def pump_plate(K):
    """Two flanges bolted face to face, with a groove between them, nuts along the edge and lugs on the
    rim."""
    K.mat("engine")
    for z0, z1, grow in ((1.922, 1.964, 0), (1.964, 1.986, -0.012), (1.986, 2.03, 0)):
        K.prism(plate_outline(grow), z0, z1)
    K.prism(plate_outline(-0.05), 2.03, 2.036)
    for x, a in ((0, -70), (0, 25), (0, 95), (PUMP_X, 120), (PUMP_X, 180), (PUMP_X, 240)):
        r = 0.292 if x == 0 else 0.236
        e = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
        for z in (1.94, 2.008):
            K.beam(V(x, 0, z) + e * (r - 0.01), V(x, 0, z) + e * (r + 0.018), 0.045, 0.024)
        bp.head(K, V(x, 0, 2.02) + e * (r + 0.004), V(0, 0, 1), 0.022)
    rim = [V(x, y, 0) for x, y in plate_outline(-0.024, 30)]
    steps = np.cumsum([0, *[np.linalg.norm(b - a) for a, b in zip(rim, rim[1:] + rim[:1])]])
    loop = np.array([*rim, rim[0]])
    K.mat("steelD")
    for u in np.arange(0, steps[-1], 0.062):
        p = V(*[np.interp(u, steps, loop[:, k]) for k in range(3)])
        turn(
            K,
            [(0, 0.0125), (0.014, 0.0125), (0.014, 0.007), (0.026, 0.006)],
            p + V(0, 0, 2.03),
            V(0, 0, 1),
            6,
        )
        bp.head(K, p + V(0, 0, 1.922), V(0, 0, -1), 0.022)


def oxygen_pump(K):
    """Pump and preburner on the chamber axis, up to the oxygen inlet."""
    K.mat("steelD")
    studs(K, (0, 0, 2.03), (0, 0, 1), 0.245, 30, 0.05, 0.03)
    K.mat("taupe")  # stepped housing with grooves
    steps = [(2.03, 0.217), (2.047, 0.217), (2.050, 0.207), (2.057, 0.207), (2.060, 0.213), (2.078, 0.212)]
    steps += [(2.081, 0.203), (2.088, 0.203), (2.091, 0.208), (2.112, 0.202), (2.130, 0.197), (2.133, 0.188)]
    turned(K, [*steps, (2.141, 0.188), (2.144, 0.191), (2.2, 0.168), (2.2, 0.15)], 40)
    K.mat("boHeat")
    turned(K, [(2.165, 0.182), (2.167, 0.186), (2.192, 0.177), (2.194, 0.171)], 40)
    K.mat("tubing")  # clamp band with its two bolts
    band = [(2.2, 0.15), (2.2, 0.160), (2.203, 0.168), (2.209, 0.168), (2.2125, 0.163), (2.216, 0.168)]
    turned(K, [*band, (2.222, 0.168), (2.225, 0.160), (2.225, 0.15)], 40)
    for a in (75, 255):
        e = bp.on(a, 1)
        t = bp.on(a + 90, 1)
        for s in (-1, 1):
            rbox(K, tuple(e * 0.178 + t * s * 0.022 + V(0, 0, 2.2125)), (0.020, 0.020, 0.026), 0.003)
        p = e * 0.182 + V(0, 0, 2.2125)
        turn(
            K,
            [
                (-0.045, 0.009),
                (-0.036, 0.009),
                (-0.036, 0.005),
                (0.040, 0.005),
                (0.040, 0.009),
                (0.050, 0.009),
            ],
            p,
            t,
            6,
        )
    K.mat("alu")
    for a in LUGS:  # pairs of lugs for the steering actuators
        e, t = bp.on(a, 1), bp.on(a + 90, 1)
        for q in (-0.03, 0.03):
            hole = e * LUG_R + t * q + V(0, 0, LUG_Z)
            K.beam(e * 0.17 + t * q + V(0, 0, LUG_Z), hole, 0.016, 0.076)
            turn(K, [(-0.008, 0.038), (0.008, 0.038), (0.010, 0.034), (0.010, 0.017)], hole, t, 16)
        turn(
            K, [(-0.075, 0.012), (-0.070, 0.016), (0.012, 0.016), (0.012, 0.024), (0.022, 0.024)], hole, t, 8
        )
    K.mat("boPre")
    body = smooth(
        [
            (2.225, 0.158, 2), (2.27, 0.163, 2), (2.31, 0.172, 2), (2.335, 0.185, 2.1), (2.36, 0.178, 2.2),
            (2.39, 0.188, 2.6), (2.42, 0.196, 3.2), (2.47, 0.2, 3.8), (2.556, 0.204, 4),
        ],
        2,
    )  # fmt: skip
    squarish(K, body, 40)
    for z, r in ((2.262, 0.1625), (2.298, 0.1695)):
        ring_weld(K, z, r)
    for a in range(0, 360, 45):  # injectors round the preburner; the two towards the methane pump feed pipes
        e = bp.on(a + 22.5, 1)
        c = V(0, 0, 2.477)
        K.mat("boPre")
        turn(K, [(0.17, 0.052), (0.222, 0.048), (0.226, 0.044)], c, e, 18)
        K.mat("tubing")  # bright rim
        turn(K, [(0.224, 0.046), (0.226, 0.049), (0.238, 0.049), (0.241, 0.046), (0.241, 0.030)], c, e, 20)
        if a in (135, 180):
            K.mat("alu")
            turn(K, [(0.238, 0.036), (0.250, 0.036), (0.250, 0.001)], c, e, 16)
            studs(K, c + e * 0.241, e, 0.032, 8, 0.008, 0.011)
        else:  # black knurled cap with a bolt
            K.mat("boBlack")
            _, p, q = K._fr(c, c + e)
            v = [
                c
                + e * h
                + (p * math.cos(math.pi * k / 16) + q * math.sin(math.pi * k / 16)) * (r - 0.003 * (k % 2))
                for h, r in ((0.240, 0.036), (0.262, 0.036), (0.268, 0.030))
                for k in range(32)
            ]
            K.add(v, [*bp.loops(3, 32), tuple(range(64, 96))])
            K.mat("zinc")
            bp.head(K, c + e * 0.268, e, 0.020)
    K.mat("alu")
    squarish(K, [(2.556, 0.208, 4), (2.559, 0.212, 4), (2.597, 0.214, 4), (2.6, 0.210, 4)], 40)
    K.mat("zinc")
    for a in range(0, 360, 90):
        for q in (-0.13, -0.045, 0.045, 0.13):
            bp.head(K, bp.on(a, 0.2125, 2.578) + bp.on(a + 90, q), bp.on(a, 1), 0.020)
    K.mat("boPre")
    squarish(K, [(2.6, 0.218, 3), (2.603, 0.222, 3), (2.619, 0.222, 3), (2.622, 0.218, 3)], 40)
    neck = [(2.62, 0.125), (2.645, 0.133), (2.66, 0.134), (2.662, 0.139), (2.672, 0.139), (2.674, 0.134)]
    turned(K, [*neck, (2.7, 0.134), (2.77, 0.13), (2.77, OXYGEN_LINE[1])], 36)
    K.mat("steelD")
    studs(K, (0, 0, 2.622), (0, 0, 1), 0.182, 18, 0.075, 0.02)


def methane_pump(K):
    K.mat("engine")
    turned(K, smooth(METHANE_OUTLET[::-1]), 28, PUMP_X)
    turned(K, [(1.585, 0.105), (1.588, 0.1), (1.594, 0.1)], 24, PUMP_X)
    for z in (1.875, 1.83, 1.745, 1.655):
        ring_weld(K, z, surface(METHANE_OUTLET[::-1], z), PUMP_X)
    # outlet elbow: swings out behind, narrows, and feeds the cone below the upper manifold
    path = [(PUMP_X, 0, 1.6), (-0.555, -0.01, 1.53), (-0.545, -0.045, 1.45), (-0.49, -0.085, 1.4)]
    swept(
        K,
        [*path, (-0.4, -0.095, 1.385), (-0.3, -0.08, 1.385), (-0.225, -0.065, 1.385)],
        [0.102, 0.104, 0.1, 0.088, 0.066, 0.052, 0.05],
        18,
        3,
    )
    collar(K, (-0.4, -0.095, 1.385), (1, 0.05, 0), 0.066, 0.012, 0.007, 20)
    collar(K, (-0.27, -0.074, 1.385), (1, 0.2, 0), 0.052, 0.005, 0.004, 18)
    for p, q in (
        ((-0.655, 0.02, 1.52), (-0.668, 0.022, 1.52)),
        ((-0.51, 0.09, 1.55), (-0.507, 0.103, 1.55)),
        ((-0.592, -0.082, 1.384), (-0.600, -0.088, 1.373)),
    ):
        boss(K, q, V(*q) - V(*p))
    K.mat("dark")
    outline = cover_outline(18)
    n = len(outline)
    v = [(PUMP_X + (x - PUMP_X) * k, y * k, z) for z, k in PUMP_COVER for x, y in outline]
    K.add(v, bp.loops(len(PUMP_COVER), n))
    K.mat("label")  # two rows of white stitches round the cover's widest part
    path = np.array([(*p, 0) for p in [*outline, outline[0]]])
    steps = np.cumsum([0, *np.linalg.norm(np.diff(path, axis=0), axis=1)])
    for z in (2.212, 2.262):
        k = float(np.interp(z, *zip(*[(a, b) for a, b in PUMP_COVER if b != 1.05]))) + 0.004
        for u in np.arange(0, steps[-1], 0.024):
            p, q = (V(*[np.interp(u + e, steps, path[:, i]) for i in range(3)]) for e in (-0.005, 0.005))
            p, q = (V(PUMP_X + (c[0] - PUMP_X) * k, c[1] * k, z) for c in (p, q))
            up = V(0, 0, 0.0028)
            K.add([p - up, q - up, q + up, p + up], [(0, 1, 2, 3)])
    K.mat("boFoil")  # light padding below it
    pad = ((2.032, 0.80), (2.036, 0.93), (2.052, 0.985), (2.078, 0.99), (2.094, 0.95), (2.098, 0.88))
    K.add([(PUMP_X + (x - PUMP_X) * k, y * k, z) for z, k in pad for x, y in outline], bp.loops(len(pad), n))
    K.mat("dark")
    # box over the pump's outlet joint
    d = unit(V(0.12, 0.45, 0))
    squarish_along(K, V(-0.62, 0.17, 2.12), d, 0.2, 0.075)
    K.mat("zinc")
    for u in (0.05, 0.15):
        for h in (-0.045, 0.045):
            bp.head(K, V(-0.62, 0.17, 2.12 + h) + d * u + V(-d[1], d[0], 0) * 0.075, V(-d[1], d[0], 0), 0.014)
    K.mat("taupe")
    turned(K, [(2.35, METHANE_LINE[1]), (2.76, METHANE_LINE[1])], 20, PUMP_X)
    K.mat("tubing")
    band = [
        (-0.018, 0.0),
        (-0.018, 0.012),
        (-0.004, 0.012),
        (0.0, 0.007),
        (0.004, 0.012),
        (0.018, 0.012),
        (0.018, 0.0),
    ]
    for z in (2.385, 2.52):
        turned(K, [(z + h, METHANE_LINE[1] + q) for h, q in band], 24, PUMP_X)
    # main methane pipe: out past the plate, straight down and round into the upper manifold
    K.mat("engine")
    path = [
        (-0.6, 0.3, 2.13),
        (-0.56, 0.44, 2.13),
        (-0.48, 0.545, 2.06),
        (-0.42, 0.575, 1.9),
        (-0.35, 0.565, 1.72),
    ]
    swept(K, [*path, (-0.25, 0.48, 1.55), (-0.13, 0.32, 1.475), (0.0, 0.185, 1.458)], 0.057, 16, 4)
    collar(K, (-0.127, 0.316, 1.475), (0.42, -0.9, -0.06), 0.057, 0.014, 0.006, 20)
    collar(K, (-0.42, 0.575, 1.9), (0.3, 0.03, -1), 0.057, 0.005, 0.004, 18)
    collar(K, (-0.353, 0.566, 1.73), (0.36, -0.12, -1), 0.057, 0.005, 0.004, 18)
    K.mat("tubing")
    collar(K, (-0.455, 0.562, 1.99), (0.36, 0.12, -1), 0.057, 0.016, 0.009, 20)


def small_pipes(K):
    K.mat("engine")
    # valve block to methane outlet; plate to the chamber's ring pipe; methane outlet to lower manifold
    path = [(-0.33, 0.27, 2.08), (-0.33, 0.272, 1.95), (-0.34, 0.265, 1.86), (-0.4, 0.2, 1.76)]
    swept(K, [*path, (-0.49, 0.09, 1.67)], 0.0155, 10, 4)
    path = [(-0.27, 0.15, 1.93), (-0.27, 0.15, 1.75), (-0.2, 0.17, 1.62), (-0.1, 0.19, 1.545)]
    swept(K, [*path, (0.0, 0.2, 1.555), (0.03, 0.205, 1.65)], 0.012, 8, 4)
    path = [(-0.48, 0.06, 1.6), (-0.41, 0.115, 1.54), (-0.36, 0.125, 1.44), (-0.35, 0.125, 1.27)]
    swept(K, path, 0.017, 10, 4)
    foot = [(1.29, 0.017), (1.29, 0.021), (1.265, 0.021), (1.24, 0.02), (1.21, 0.032), (1.18, 0.045)]
    turned(K, foot[::-1], 12, -0.35, 0.125)
    # big pipe on the other side: chamber's top ring to the lower manifold, narrower below a joint
    path = [(0.1, -0.2, 1.848), (0.09, -0.31, 1.825), (0.08, -0.415, 1.71), (0.08, -0.45, 1.585)]
    swept(K, path, 0.042, 14, 4)
    path = [(0.08, -0.45, 1.6), (0.08, -0.435, 1.48), (0.07, -0.395, 1.32), (0.06, -0.36, 1.19)]
    swept(K, path, 0.034, 14, 4)
    collar(K, (0.0835, -0.385, 1.755), (0, -0.55, -0.8), 0.042, 0.005, 0.004)
    collar(K, (0.076, -0.418, 1.405), (0, 0.25, -1), 0.034, 0.005, 0.004)
    # thin branch beside it, held by two clips
    path = [
        (0.17, -0.18, 1.86),
        (0.17, -0.30, 1.84),
        (0.165, -0.40, 1.72),
        (0.16, -0.43, 1.56),
        (0.14, -0.40, 1.36),
    ]
    swept(K, [*path, (0.12, -0.35, 1.21)], 0.014, 8, 4)
    for y in (-0.2, 0.2):  # short loops under the ring round the chamber
        swept(K, [(0.08, y, 1.66), (0.085, y * 1.04, 1.59), (0.07, y * 0.97, 1.5)], 0.011, 8, 4)
    swept(K, [(-0.2, -0.16, 1.93), (-0.23, -0.18, 1.78), (-0.19, -0.13, 1.68)], 0.012, 8, 4)
    K.mat("tubing")
    collar(K, (0.08, -0.451, 1.59), (0, 0, 1), 0.042, 0.018, 0.009, 20)
    for p in ((0.12, -0.442, 1.60), (0.108, -0.402, 1.38)):
        rbox(K, p, (0.10, 0.012, 0.022), 0.003)
    # igniter and spin-start lines arching from the preburner to the valves
    K.mat("tubing")
    for a, end in ((157.5, (-0.335, 0.2, 2.3)), (202.5, (-0.38, -0.12, 2.3))):
        e = bp.on(a, 1)
        p = e * 0.25 + V(0, 0, 2.477)
        x, y, z = end
        swept(K, [p, p + e * 0.05, (0.75 * x + 0.25 * p[0], y, 2.49), (x, y, 2.44), (x, y, z)], 0.017, 12, 5)
        turn(
            K,
            [(0, 0.028), (0.010, 0.028), (0.012, 0.024), (0.030, 0.024), (0.034, 0.018)],
            (x, y, z),
            V(0, 0, 1),
            6,
        )
        turn(K, [(0.0, 0.022), (0.016, 0.022), (0.018, 0.018)], p, e, 6)
    # thin lines round the throat, gold and bright
    for a, r1, m in (
        (30, 0.012, "boGold"),
        (68, 0.0, "tubing"),
        (150, 0.012, "boGold"),
        (205, 0.0, "boGold"),
        (285, 0.012, "tubing"),
        (335, 0.0, "boGold"),
    ):
        K.mat(m)
        path = [bp.on(a, 0.385, 1.215), bp.on(a + 3, 0.36 + r1, 1.275), bp.on(a + 14, 0.27 + r1, 1.36)]
        path += [bp.on(a + 24, 0.262 + r1, 1.46), bp.on(a + 30, 0.235 + r1, 1.56), bp.on(a + 32, 0.232, 1.66)]
        swept(K, path, 0.0055, 6, 3)
        for p in (path[0], path[-1]):
            turn(K, [(-0.012, 0.009), (0.010, 0.009)], p, V(0, 0, 1), 6)
    for z, a0, a1 in ((1.605, 40, 250), (1.700, 200, 420)):  # two that run round the chamber
        K.mat("tubing")
        r = 0.245 if z < 1.65 else 0.232
        swept(
            K,
            [bp.on(a, r, z + 0.012 * math.sin(math.radians(3 * a))) for a in np.arange(a0, a1 + 1, 15)],
            0.005,
            6,
            2,
        )


def surface(profile, z):
    """Radius of a turned profile at height z."""
    zs, radii = zip(*profile)
    return float(np.interp(z, zs, radii))


def stencil(K, text, profile, azimuth, z, height, width=0.2):
    """White stencilled text wrapped round a turned part, read from outside; (azimuth, z) is its centre."""
    K.mat("white")
    step = 0.85
    start = -(step * (len(text) - 1) + 0.6) / 2
    middle = surface(profile, z)
    for i, letter in enumerate(text):
        for stroke in STROKES.get(letter, ()):
            pts = [V(start + step * i + x, y - 0.5, 0) for x, y in stroke]
            v = []
            for k, p in enumerate(pts):
                before = unit(p - pts[k - 1]) if k else None
                after = unit(pts[k + 1] - p) if k < len(pts) - 1 else None
                d = unit(before + after) if k and after is not None else (after if before is None else before)
                miter = 1 / max(0.6, d @ (after if before is None else before))
                side = V(-d[1], d[0], 0) * width / 2 * miter
                for q in (p - side, p + side):
                    up = z + q[1] * height
                    a = math.radians(azimuth) + q[0] * height / middle
                    radius = surface(profile, up) + 0.004
                    v.append((radius * math.cos(a), radius * math.sin(a), up))
            K.add(v, [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(len(pts) - 1)], [0.5] * len(v))


def markings(K, number):
    """Serial number twice on the bell; the chamber has a number of its own, small, on the barrel."""
    for azimuth in (-62, 62):
        stencil(K, str(number), BELL, azimuth, 0.9, 0.15)
    stencil(K, f"TCA SN {CHAMBERS.get(number, number * 7 % 90 + 3)}", BARREL, 8, 1.76, 0.034)


def channels(K, profile, n=96):
    """Inside of the nozzle: fine upright ribs of alternating shade, as cooling channels give it."""
    profile = smooth(profile, 1)
    v, tone = [], []
    for z, r in profile:
        for i in range(n):
            t = 2 * math.pi * i / n
            q = r - 0.0025 * (i % 2)
            v.append((q * math.cos(t), q * math.sin(t), z))
            tone.append(0.75 if i % 2 else 0.2)
    K.add(v, bp.loops(len(profile), n), tone)


def ring_weld(K, z, r, x=0.0, h=0.003, n=36):
    """Thin raised line round a turned part."""
    turned(K, [(z - 0.004, r - 0.001), (z - 0.002, r + h), (z + 0.002, r + h), (z + 0.004, r - 0.001)], n, x)


def collar(K, p, d, r, half=0.016, lift=0.006, n=14):
    """Band round a pipe of radius r at p: a weld, a sleeve or a clamp."""
    prof = [(-half, r), (-half, r + lift), (half, r + lift), (half, r)]
    turn(K, prof, p, d, n)


def boss(K, p, d):
    """Sensor in its boss on a part: hexagon, bright body, and the start of its line."""
    p, d = V(*p), unit(V(*d))
    K.mat("engine")
    turn(K, [(-0.012, 0.015), (0.010, 0.013)], p, d, 10)
    K.mat("tubing")
    turn(K, [(0.010, 0.012), (0.020, 0.012), (0.022, 0.007), (0.036, 0.007), (0.038, 0.004)], p, d, 6)


def cover_outline(n=14, grow=0.0):
    """Outline of the cover: drawn round the pump and, towards the chamber, round the valves."""
    ends = ((PUMP_X, 0, 0.2 + grow, 75, 285), (-0.37, 0.05, 0.16 + grow, -75, 75))
    return [
        (x + q * math.cos(a), y + q * math.sin(a))
        for x, y, q, a0, a1 in ends
        for a in np.radians(np.linspace(a0, a1, n))
    ]


def valve(K, p, d, up, k=1.0):
    """Small valve: block with a bolted cap, its drive in a bright cylinder, a plug and the cable. p =
    middle of the block, d = where the drive points. Its look is a guess."""
    p, d, up = V(*p), unit(V(*d)), V(*up)
    side = np.cross(up, d)
    K.mat("steelD")
    K.beam(p - d * 0.035 * k, p + d * 0.035 * k, 0.075 * k, 0.075 * k, up=up)
    K.mat("alu")
    turn(
        K,
        [
            (0.035 * k, 0.036 * k),
            (0.045 * k, 0.036 * k),
            (0.047 * k, 0.027 * k),
            (0.115 * k, 0.027 * k),
            (0.12 * k, 0.022 * k),
            (0.128 * k, 0.001),
        ],
        p,
        d,
        16,
    )
    turn(
        K,
        [(0.075 * k, 0.027 * k), (0.075 * k, 0.030 * k), (0.082 * k, 0.030 * k), (0.082 * k, 0.027 * k)],
        p,
        d,
        16,
    )
    K.mat("zinc")
    for s in (-1, 1):
        for t in (-1, 1):
            bp.head(K, p + side * s * 0.026 * k + up * t * 0.026 * k + d * 0.045 * k, d, 0.013 * k)
    K.mat("boBlack")
    q = p + d * 0.095 * k
    turn(K, [(0.02 * k, 0.011 * k), (0.045 * k, 0.011 * k), (0.048 * k, 0.006 * k)], q, up, 8)
    return q + up * 0.046 * k


def harness(K):
    """Valves on both sides of the preburner, a box for the wiring, and cables with their clips. Placed by
    eye."""
    up = V(0, 0, 1)
    plugs = [
        valve(K, (-0.27, 0.235, 2.085), (0.35, 1, 0), up),
        valve(K, (-0.20, -0.262, 2.085), (0.5, -1, 0), up),
        valve(K, (0.17, -0.265, 2.075), (0.6, -1, 0), up, 0.85),
    ]
    K.mat("boBlack")  # wiring box on two feet above the plate
    rbox(K, (0.215, 0.215, 2.105), (0.10, 0.12, 0.10), 0.008)
    K.mat("steelD")
    rbox(K, (0.215, 0.215, 2.158), (0.11, 0.13, 0.008), 0.003)
    for y in (0.175, 0.255):
        rbox(K, (0.215, y, 2.045), (0.05, 0.02, 0.03), 0.002)
    K.mat("zinc")
    for x in (0.172, 0.258):
        for y in (0.162, 0.268):
            bp.head(K, (x, y, 2.162), up, 0.013)
    sockets = [V(0.268, 0.175 + 0.027 * i, 2.09 + 0.03 * (i % 2)) for i in range(4)]
    for p in sockets:
        turn(K, [(-0.004, 0.012), (0.010, 0.012), (0.012, 0.009), (0.028, 0.009)], p, V(1, 0, 0), 8)
    ends = [bp.on(20, 0.42, 1.19), bp.on(10, 0.245, 1.672), bp.on(75, 0.42, 1.19), bp.on(55, 0.26, 1.46)]
    for p, q in zip(sockets, ends):  # close to the chamber, over the rings, then down the cone
        a = math.degrees(math.atan2(q[1], q[0]))
        fall = [
            (0.330, 1.965),
            (0.302, 1.85),
            (0.262, 1.75),
            (0.252, 1.60),
            (0.262, 1.46),
            (0.300, 1.34),
            (0.392, 1.24),
        ]
        fall = [(r, z) for r, z in fall if z > q[2] + 0.06]
        turns = np.linspace(0.5 * (a + 38), a, len(fall))
        path = [
            p + V(0.026, 0, 0),
            p + V(0.062, 0, -0.03),
            *[bp.on(t, r, z) for t, (r, z) in zip(turns, fall)],
            q,
        ]
        K.mat("rubber")
        swept(K, path, 0.0065, 6, 3)
        K.mat("zinc")
        for i in (1, 3):
            if i < len(fall):
                rbox(K, tuple(bp.on(turns[i], fall[i][0] - 0.004, fall[i][1])), (0.024, 0.024, 0.014), 0.003)
    K.mat("rubber")
    for i, p in enumerate(plugs):  # from the valves round the pump to the box
        a = math.degrees(math.atan2(p[1], p[0]))
        a1 = 48.0 if a > 0 else 400.0
        a0 = a if a > 0 else a + 360
        turns = np.linspace(a0, a1, 7)[1:]
        path = [
            p,
            p + up * 0.05,
            *[bp.on(q, 0.232 + 0.012 * i, 2.155 - 0.012 * i + 0.008 * (k % 2)) for k, q in enumerate(turns)],
        ]
        swept(K, [*path, (0.215, 0.215 - 0.03 * i, 2.158)], 0.0075, 6, 3)
    for a in (0, 45, 225, 270, 315):  # caps of the preburner have thin leads
        e = bp.on(a + 22.5, 1)
        p = e * 0.262 + V(0, 0, 2.442)
        path = [
            p,
            p + e * 0.022 - up * 0.02,
            bp.on(a + 28, 0.262, 2.36),
            bp.on(a + 34, 0.225, 2.27),
            bp.on(a + 36, 0.222, 2.16),
        ]
        swept(K, path, 0.0045, 5, 3)
    K.mat("zinc")
    for a in (100, 140, 200, 300, 350, 385):
        rbox(K, tuple(bp.on(a, 0.236, 2.15)), (0.022, 0.022, 0.034), 0.003)


@part
def engine(K):
    """One engine; its origin is the middle of the nozzle exit."""
    nozzle_and_chamber(K)
    pump_plate(K)
    oxygen_pump(K)
    methane_pump(K)
    small_pipes(K)
    harness(K)


@part
def fixed_mount(K, top=2.76):
    """What an outer engine wears under the hull's edge, at height top above its exit: a dark conical boot
    with a bright lip and a riveted patch, partly outside the hull."""
    K.mat("boBlack")
    boot = [
        (top - 0.225, 0.276),
        (top - 0.225, 0.284),
        (top - 0.215, 0.288),
        (top - 0.03, 0.330),
        (top - 0.018, 0.330),
    ]
    turned(K, boot, 44)
    for z in (top - 0.17, top - 0.11):
        ring_weld(K, z, 0.288 + (z - top + 0.215) * 0.227, n=40)
    K.mat("boSheet")
    turned(K, [(top - 0.018, 0.326), (top - 0.018, 0.340), (top + 0.004, 0.340), (top + 0.004, 0.10)], 44)
    K.mat("zinc")
    for i in range(30):
        a = 12 * i
        bp.head(K, bp.on(a, 0.3265, top - 0.04), bp.on(a, 1, -0.22), 0.014)
        if i % 2:
            bp.head(K, bp.on(a, 0.291, top - 0.198), bp.on(a, 1, -0.22), 0.012)
    K.mat("steelD")  # patch, outwards and to one side

    def skin(a, h, off):
        return bp.on(a, 0.288 + (0.215 - h) * 0.227 + off, top - h)

    grid = [(a, h) for h in (0.19, 0.07) for a in (18, 28, 38, 48)]
    K.add([skin(a, h, o) for o in (-0.002, 0.007) for a, h in grid], bp.sheet_faces(4))
    K.mat("zinc")
    for a in (20, 29, 37, 46):
        for h in (0.18, 0.08):
            bp.head(K, skin(a, h, 0.007), bp.on(a, 1, -0.22), 0.012)


@part
def steering(K, top=3.0):
    """What an engine that steers hangs on, up to the bulkhead at height top above its exit: feed lines
    with bellows, a cloth boot round the upper joint, two actuators. Seen from below in photos; the details
    are a guess."""
    up = V(0, 0, 1)
    z0, z1 = 2.80, top - 0.11
    K.mat("boPre")
    turned(K, [(2.70, 0.136), (2.72, 0.156), (2.765, 0.160), (2.77, 0.148), (z1, 0.148)], 28)
    K.mat("tubing")
    n = max(3, round((z1 - z0 - 0.05) / 0.034))
    pitch = (z1 - 0.03 - z0) / n
    prof = []
    for i in range(n):
        z = z0 + pitch * i
        prof += [(z, 0.150), (z + 0.2 * pitch, 0.170), (z + 0.5 * pitch, 0.175), (z + 0.8 * pitch, 0.170)]
    turned(K, [*prof, (z1 - 0.03, 0.150)], 32)
    for z in (z0 - 0.012, z1 - 0.018):
        turned(K, [(z - 0.012, 0.15), (z - 0.012, 0.166), (z + 0.012, 0.166), (z + 0.012, 0.15)], 32)
    rng = np.random.default_rng(8)
    v = []
    for h, r in ((0.115, 0.170), (0.095, 0.192), (0.07, 0.232), (0.04, 0.275), (0.015, 0.318), (0.0, 0.335)):
        for i in range(30):
            t = math.pi * i / 15
            q = r + 0.010 * math.cos(math.pi * i) * min(1, h * 12) + 0.005 * rng.uniform(-1, 1)
            v.append((q * math.cos(t), q * math.sin(t), top - h))
    K.mat("boFoil").add(v, bp.loops(6, 30))
    x, r = METHANE_LINE
    K.mat("taupe")
    turned(K, [(2.74, r), (top, r)], 20, x)
    K.mat("tubing")
    m = 6
    z2 = 0.5 * (2.76 + top) - 0.07
    prof = []
    for i in range(m):
        prof += [
            (z2 + 0.022 * i, r + 0.002),
            (z2 + 0.022 * i + 0.006, r + 0.016),
            (z2 + 0.022 * i + 0.016, r + 0.016),
        ]
    turned(K, [*prof, (z2 + 0.022 * m, r + 0.002)], 24, x)
    for z in (z2 - 0.014, z2 + 0.022 * m + 0.014):
        turned(K, [(z - 0.01, r), (z - 0.01, r + 0.012), (z + 0.01, r + 0.012), (z + 0.01, r)], 24, x)
    for a in LUGS:
        e, t = bp.on(a, 1), bp.on(a + 90, 1)
        p, q = e * LUG_R + up * LUG_Z, e * 0.58 + up * (top - 0.06)
        length = np.linalg.norm(q - p)
        d = (q - p) / length
        K.mat("alu")
        turn(K, [(-0.018, 0.034), (0.018, 0.034), (0.018, 0.016), (-0.018, 0.016), (-0.018, 0.034)], p, t, 18)
        turn(
            K,
            [
                (0.028, 0.022),
                (0.07, 0.022),
                (0.075, 0.030),
                (0.10, 0.030),
                (0.105, 0.021),
                (length * 0.36, 0.021),
            ],
            p,
            d,
            14,
        )
        K.mat("boBlack")
        lo, hi = length * 0.34, length * 0.93
        turn(
            K,
            [
                (lo, 0.024),
                (lo, 0.047),
                (lo + 0.03, 0.050),
                (lo + 0.034, 0.043),
                (hi - 0.034, 0.043),
                (hi - 0.03, 0.050),
                (hi, 0.050),
                (hi, 0.02),
            ],
            p,
            d,
            20,
        )
        _, u, w = K._fr(p, q)
        K.mat("tubing")
        for k in range(4):  # tie rods
            o = p + (u * math.cos(math.pi * (k + 0.5) / 2) + w * math.sin(math.pi * (k + 0.5) / 2)) * 0.056
            turn(
                K,
                [
                    (lo - 0.01, 0.009),
                    (lo + 0.004, 0.009),
                    (lo + 0.004, 0.005),
                    (hi - 0.004, 0.005),
                    (hi - 0.004, 0.009),
                    (hi + 0.008, 0.009),
                ],
                o,
                d,
                6,
            )
        K.mat("zinc")
        turn(K, [(hi, 0.022), (length, 0.022)], p, d, 12)
        turn(K, [(-0.055, 0.013), (0.055, 0.013)], q, t, 10)
        K.mat("steelD")  # bracket on the bulkhead
        rbox(K, tuple(q + up * 0.052), (0.15, 0.15, 0.016), 0.004)
        for s in (-1, 1):
            K.beam(q + t * s * 0.034 - up * 0.022, q + t * s * 0.034 + up * 0.05, 0.05, 0.012, up=t)
        K.mat("zinc")
        for s in (-1, 1):
            for h in (-1, 1):
                bp.head(K, q + V(s * 0.056, h * 0.056, 0.044), -up, 0.018)
        o = p + d * (hi - 0.06) - e * 0.0 + t * 0.045  # hydraulic hose from the cylinder up to the bulkhead
        K.mat("tubing")
        turn(K, [(0, 0.014), (0.016, 0.014), (0.018, 0.010), (0.03, 0.010)], o, t, 6)
        K.mat("rubber")
        swept(
            K,
            [o + t * 0.028, o + t * 0.07 + up * 0.01, o + t * 0.08 + up * 0.09, V(*(o + t * 0.05)[:2], top)],
            0.010,
            8,
            4,
        )
