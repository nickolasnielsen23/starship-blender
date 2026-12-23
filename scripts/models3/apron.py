"""What stands on, and is built into, the Pad 2 apron: basin, drains, steel plates, joints, patches.

Sources, in order of trust (positions are for z = 0 unless a height is given):
- target video, frames 1, 150 and 200, read at 3840x2160 (12 Dec 2026)
- RGV flyover "Production Ramping QUICK!!" (youtube.com/watch?v=Rt7zBN98VUQ), 1108.5 s, about 16 Dec 2026: the
  apron from above. Placed with 15 bollards that the video also shows (0.07 m across, 0.2 m in depth rms), the
  mount and the tower, so parts hidden from the drone are good to about 1 m.
Lifts, generators, a sump with its hose, ropes and marker posts in the flyover are left out: the video does
not show them."""

import math

import numpy as np

from kit import Kit, V, unit

UP = V(0, 0, 1)
LEFT = [
    (-98.6, 49),
    (-80.5, 20),
    (-66.5, 4),
    (-53.5, -14),
    (-36.3, -35),
    (-18.9, -61.4),
]  # kerbs in ground.py
RIGHT = [(18.3, -60.5), (25.8, -50.5), (39, -35.8), (49, -20)]
BASIN = [(-18.9, -61.4), (0.6, -93.0), (18.3, -60.5)]  # wall centre line: west end, front corner, east end
TOP = [-0.25, 0.05, 0.05]  # height of the wall at those points (frame 1)
WATER = -0.6  # where the video sees the shoreline on the ramp


def along(line, s, off=0.0, z=0.0):
    """Point s metres along a plan line, off metres to the drone's side of it, at height z."""
    for a, b in zip(line, line[1:]):
        a, b = V(*a, 0), V(*b, 0)
        n = np.linalg.norm(b - a)
        if s <= n or b[0] == line[-1][0]:
            break
        s -= n
    d = (b - a) / n
    side = V(d[1], -d[0], 0)
    return a + d * s + side * (off if side[1] < 0 else -off) + UP * z


def joint(K, pts, w=0.035):
    """Joint in the slab: a dark line just above the surface."""
    K.mat("concD")
    for a, b in zip(pts, pts[1:]):
        K.beam((*a, -0.02), (*b, -0.02), w, 0.02)


def basin(K):
    """Drive-in basin at the front corner: two cast walls, water up to the foot of the ramp."""
    west, front, east = (V(*p, z) for p, z in zip(BASIN, TOP))
    lip = [(16.4, -58.4), (12, -54), (6, -50.5), (-5, -50), (-12, -52.5), (-16, -57)]
    K.mat("water").prism([BASIN[0], BASIN[1], BASIN[2], *lip], WATER - 0.05, WATER)
    for a, b in ((west, front), (front, east)):
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        o = o if o[1] < 0 else -o
        K.mat("wallB").wall(a - d * 0.2, b + d * 0.2, 0.4, 1.9)
    # flood lights or cameras behind the west wall
    d = unit(front - west)
    o = V(d[1], -d[0], 0)
    o = o if o[1] < 0 else -o
    for s in (15.6, 19.4, 24.0):
        p = west + d * s + o * 0.6
        K.mat("steelD").beam(p - UP * 1.4, p - UP * 0.1, 0.1)
        K.mat("white").beam(p + d * -0.32 + UP * 0.12, p + d * 0.32 + UP * 0.12, 0.42, 0.42)
        K.mat("black").beam(p + d * 0.32 + UP * 0.12, p + d * 0.36 + UP * 0.12, 0.36, 0.36)
    # small pipe loop near the corner
    p = west + d * 30.2 + o * 0.45
    K.mat("steel").pipe([p - UP * 1.3, p + UP * 0.2, p + d * 1.9 + UP * 0.2, p + d * 1.9 - UP * 1.3], 0.07)
    # east wall: two conduits from the corner to a grey cabinet, lamp beside it, valve on the ground
    d = unit(east - front)
    o = V(d[1], -d[0], 0)
    for z in (-0.2, -0.55):
        K.mat("steel").tube(front + d * 0.2 + o * 0.28 + UP * z, front + d * 8.6 + o * 0.28 + UP * z, 0.05, 8)
        K.mat("steelD")
        for s in np.arange(0.8, 8.6, 1.5):
            K.beam(front + d * s + o * 0.2 + UP * z, front + d * s + o * 0.36 + UP * z, 0.08, 0.14)
    c = front + d * 9.2 + o * 0.5
    K.mat("steelD").beam(c - d * 0.55 - UP * 0.45, c + d * 0.55 - UP * 0.45, 0.55, 1.3)
    K.mat("dark").beam(c - d * 0.5 + o * 0.28 - UP * 0.45, c + d * 0.5 + o * 0.28 - UP * 0.45, 0.03, 1.15)
    for t in (-0.45, 0.45):
        K.mat("steelD").beam(c + d * t - UP * 1.4, c + d * t - UP * 1.1, 0.1)
    c = front + d * 10.3 + o * 0.5
    K.mat("white").beam(c - d * 0.2 - UP * 0.1, c + d * 0.2 - UP * 0.1, 0.35, 0.35)
    K.mat("steelD").beam(c - UP * 1.4, c - UP * 0.25, 0.08)


def right_edge(K):
    """Sand banked up against the kerb, slot drain, pipe couplings."""
    s0, s1 = 5.1, 18.2  # slot drain, metres along the kerb
    stops = [0.5, s0, 12.5, s1, 23.7, 32.3, 39.7, 45.7, 50.7]
    for a, b in zip(stops, stops[1:]):
        slot = s0 <= a < s1
        rows = (
            [(2.0, -0.22), (4.0, -0.32), (7.2, -1.42)]
            if slot
            else [(0.28, -0.14), (4.0, -0.32), (7.2, -1.42)]
        )
        if b == stops[-1]:
            ends = [(o, z - 1.3 if o < 7 else z) for o, z in rows]
        else:
            ends = rows
        v = [along(RIGHT, a, *r) for r in rows] + [along(RIGHT, b, *r) for r in ends]
        K.mat("beach").add(v, [(0, 1, 4, 3), (1, 2, 5, 4)])
        if slot:
            K.mat("concL")
            for o, w in ((0.6, 0.6), (1.9, 0.2)):
                K.beam(along(RIGHT, a, o, -0.55), along(RIGHT, b, o, -0.55), w, 0.9)
            K.mat("concD").beam(along(RIGHT, a, 1.35, -0.85), along(RIGHT, b, 1.35, -0.85), 0.95, 0.2)
    for s in (s0, s1):
        K.mat("concL").beam(along(RIGHT, s, 0.9, -0.55), along(RIGHT, s, 1.9, -0.55), 0.2, 0.9)
    # two black couplings on the sand beside the kerb
    for s in (30.9, 31.8):
        q = along(RIGHT, s, 0.62, 0.05)
        d = unit(along(RIGHT, s + 0.1, 0.62, 0.05) - q)
        K.mat("black").tube(q - d * 0.28, q + d * 0.28, 0.2, 12)
        K.mat("steelD").tube(q - d * 0.34, q - d * 0.28, 0.27, 12)
        K.tube(q, q + UP * 0.35, 0.08, 8)


def left_edge(K):
    """Pipe along the foot of the left kerb, from a small instrument on the wall to the basin."""
    s0, s1 = 74.6, 135.8
    stops = [s0, 77.7, 104.8, s1]
    K.mat("steelD")
    K.pipe([along(LEFT, s0, 0.4, -0.1), *(along(LEFT, s, 0.4, -1.0) for s in stops)], 0.05, 8)
    for s in np.arange(s0 + 1.5, s1, 3):
        K.beam(along(LEFT, s, 0.3, -1.0), along(LEFT, s, 0.46, -1.0), 0.06, 0.14)
    K.mat("dark")
    for s, z in ((s0, -0.15), (s0 - 0.75, 0.25)):
        K.beam(along(LEFT, s - 0.18, 0.42, z), along(LEFT, s + 0.18, 0.42, z), 0.24, 0.42)
    K.beam(along(LEFT, s0 - 0.75, 0.42, 0.25), along(LEFT, s0, 0.42, -0.15), 0.06)
    # small dark fitting on the face of the wall, on top of the pipe
    K.beam(along(LEFT, 105.2, 0.42, -1.0), along(LEFT, 105.2, 0.42, -0.35), 0.1)
    K.beam(along(LEFT, 105.05, 0.42, -0.45), along(LEFT, 105.35, 0.42, -0.45), 0.16, 0.16)


def riprap(K):
    """Broken rock at the foot of the left kerb, down to the water."""
    rg = np.random.default_rng(23)
    K.mat("concD")
    for _ in range(520):
        s = rg.uniform(13.7, 59.5)
        t = rg.random()
        r = rg.uniform(0.13, 0.32)
        c = along(LEFT, s, 0.45 + 1.5 * t, -1.08 - 0.3 * t)
        yaw = rg.uniform(0, math.pi)
        a = V(math.cos(yaw), math.sin(yaw), 0)
        b = V(-a[1], a[0], 0)
        q = [
            (-1, -1, -1),
            (1, -1, -1),
            (1, 1, -1),
            (-1, 1, -1),
            (-1, -1, 1),
            (1, -1, 1),
            (1, 1, 1),
            (-1, 1, 1),
        ]
        K.hexa(
            [
                c + r * ((a * x * 1.3 + b * y) * rg.uniform(0.45, 1) + UP * z * rg.uniform(0.4, 0.9))
                for x, y, z in q
            ]
        )


def slab_details(K):
    """Joints, patches of newer concrete, steel plates and covers set into the slab."""
    joint(K, [(10.1, -49.3), (33.7, -19.5)])
    joint(K, [(19.1, -36.0), (14.8, -31.1)])
    joint(K, [(2.63, 23.03), (0.82, 23.2), (-2.45, 27.2), (-4.39, 27.55)])
    joint(K, [(2.63, 23.03), (9.5, 22.2), (17.5, 22.55), (16.5, 11.84)])
    joint(K, [(2.63, 23.03), (3.79, 33.07), (4.58, 36.5)])
    joint(K, [(-73.9, 121.3), (-66.9, 88.4)])
    joint(K, [(-63.7, 6.7), (-60.0, 22.0)])
    K.mat("concL")
    K.prism(
        [
            (26.5, -41.4),
            (27.9, -42.1),
            (26.5, -38.0),
            (22.7, -30.9),
            (19.9, -24.8),
            (18.7, -25.4),
            (24.3, -36.8),
        ],
        -0.02,
        0.008,
    )
    K.prism(
        [(33.35, -18.9), (40.9, -21.1), (44.6, -24.9), (47.4, -20.9), (47.6, -19.9), (33.8, -17.9)],
        -0.02,
        0.008,
    )

    # nine steel plates in a U north of the mount
    plates = [(2.9, 9.1), (3.2, 13.1), (3.5, 16.6), (3.85, 20.8), (7.4, 20.45), (10.9, 20.5), (14.6, 21.0)]
    plates += [(14.3, 16.8), (14.1, 13.1)]
    for x, y in plates:
        K.frame((x, y, 0), -4)
        K.mat("concD").box((-0.87, -0.87, -0.02), (0.87, 0.87, 0.006))
        K.mat("rust").box((-0.8, -0.8, 0), (0.8, 0.8, 0.025))
    for x, y, w in ((4.45, 18.25, 0.37), (12.5, 19.7, 0.37), (9.2, 21.1, 0.17)):  # small covers
        K.frame((x, y, 0), -4)
        K.mat("dark").box((-w, -w, -0.02), (w, w, 0.02))
    K.frame((1.27, 15.06, 0), -4)
    K.mat("concL").box((-0.8, -0.95, -0.02), (0.8, 0.95, 0.012))
    for x, y in ((0, -0.45), (-0.37, 0.35), (0.22, 0.43)):  # three round covers in one slab
        K.mat("steelD").tube((x, y, 0), (x, y, 0.025), 0.29, 20)
    K.frame()


def ribbed_strip(K):
    """Dark ribbed strip laid along the south side of the west trench; its east end is black."""
    K.frame((0, 0, 0), -7.5)
    x0, x1, y0, y1 = -43.0, -24.9, -12.95, -9.2
    K.mat("dark").box((x0, y0, -0.02), (x1, y1, 0.05))
    for x in np.arange(x0, x1 - 0.1, 0.25):
        K.mat("dark" if x > -30 else "steelD").box((x + 0.03, y0, 0.05), (x + 0.2, y1, 0.1))
    K.frame()


def far_side(K):
    """Low kerb at the pump farm's blast wall. The valve box west of the tower is in farm.py."""
    K.mat("concL")
    P = [(114.4, 96.9), (116.4, 93.5), (120.4, 85.3)]
    for a, b in zip(P, P[1:]):
        K.beam((*a, 0.2), (*b, 0.2), 0.35, 0.42)


def build():
    K = Kit("GRP_apron")
    basin(K)
    right_edge(K)
    left_edge(K)
    riprap(K)
    slab_details(K)
    ribbed_strip(K)
    far_side(K)
    return K.done()
