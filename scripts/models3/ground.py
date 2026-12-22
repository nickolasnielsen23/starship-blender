"""Pad slab, kerbs, bollards, road, terrain, sea (Earth curvature).

The terrain is work/sat/terrain.npz, which scripts/make_terrain.py derives from public lidar and imagery."""

import math
import os

import bmesh
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from kit import COL, Kit, V, unit
from mount import PIT, YAW
from production_plan import offset
from site_plan import FENCE, ISLAND, ISLAND_R, KERBED, LOT, PAD, ROAD, ROUNDABOUT

R_ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COL.update({"kerbPaint": (0.55, 0.47, 0.31)})  # yellow paint under dust
SURFACE = -0.1  # top of the road
TERRAIN = {"sea", "beach", "sand", "soil", "scrub", "grass", "mud", "pond", "fill", "foam"}


def terrain(K, hole):
    """Land, water and sea as one sheet; `hole` (4 corners) is left open for the flame trench."""
    data = np.load(R_ + "/work/sat/terrain.npz")
    names = [str(c) for c in data["classes"]]
    v = np.cumsum(data["verts"], 0) * (0.1, 0.1, 0.01)  # east, north, height
    xy = v[:, :2] @ data["rotation"].T
    runs = np.cumsum(data["runs"])
    edges, sides = [], []  # class borders, and the class on the left and right of each piece
    i = 0
    for n, left, right in data["borders"].tolist():
        r = runs[i : i + n].tolist()
        i += n
        edges += zip(r, r[1:])
        sides += [(left, right)] * (n - 1)
    n = len(xy)
    P, out_edges, tris, from_vert, from_edge, _ = delaunay_2d_cdt(
        [Vector(p) for p in np.concatenate([xy, hole]).tolist()],
        edges + [(n + k, n + (k + 1) % 4) for k in range(4)],
        [],
        0,
        1e-3,
    )
    P = np.array([p[:] for p in P])
    tris = np.array(tris)
    a, b, c = P[tris].transpose(1, 0, 2)
    flip = np.cross(np.c_[b - a, a[:, 0] * 0], np.c_[c - a, a[:, 0] * 0])[:, 2] < 0
    tris[flip] = tris[flip][:, ::-1]

    # heights; corners that the triangulation added take the mean of their neighbours
    known = np.concatenate([v[:, 2], np.full(4, -1.4)])
    z = np.array([known[o[0]] if o else np.nan for o in from_vert])
    for k in np.nonzero(np.isnan(z))[0]:
        z[k] = np.nanmean(z[tris[(tris == k).any(1)]])
    z -= (P**2).sum(1) / (2 * 6.371e6)

    # a triangle beside a border knows its class; the others share it with their neighbours
    border = {tuple(sorted(e)): o[0] for e, o in zip(out_edges, from_edge) if o}
    group = list(range(len(tris)))

    def find(t):
        while group[t] != t:
            group[t] = group[group[t]]
            t = group[t]
        return t

    votes, seen = [], {}
    for t, (i, j, k) in enumerate(tris.tolist()):
        for e in ((i, j), (j, k), (k, i)):
            key = tuple(sorted(e))
            src = border.get(key)
            if src is None:
                if key in seen:
                    group[find(t)] = find(seen[key])
                seen[key] = t
            elif src < len(edges):
                p, q = edges[src]
                along = (P[e[1]] - P[e[0]]) @ (xy[q] - xy[p])
                votes.append((t, sides[src][0 if along > 0 else 1], abs(along) ** 0.5))
    tally = np.zeros((len(tris), len(names)))
    for t, cls, w in votes:
        tally[find(t), cls] += w
    cls = tally.argmax(1)[[find(t) for t in range(len(tris))]]

    # leave the trench open
    hx, hy = unit(V(*hole[1]) - V(*hole[0])), unit(V(*hole[3]) - V(*hole[0]))
    mid = P[tris].mean(1) - hole[0]
    inside = (mid @ hx > 0) & (mid @ hx < math.dist(hole[0], hole[1]))
    inside &= (mid @ hy > 0) & (mid @ hy < math.dist(hole[0], hole[3]))
    for m, name in enumerate(names):
        t = tris[(cls == m) & ~inside]
        used, idx = np.unique(t, return_inverse=True)
        K.mat(name).add(np.c_[P[used], z[used]], idx.reshape(-1, 3).tolist())


BOLLARD_X = (-18.1, -16.2, -14.1, -12.1, -9.6, -6.6, -3.5, -0.5, 2.5, 5.6, 8.7, 11.0, 13.2, 15.3, 17.5)
BOLLARD_Y = (
    -59.9,
    -56.9,
    -53.8,
    -51.3,
    -49.8,
    -49.7,
    -49.7,
    -49.7,
    -49.5,
    -49.2,
    -49.1,
    -51.0,
    -53.9,
    -56.7,
    -59.0,
)

# where the kerbs really meet the walls of the storm basin (video frame 200): outline point -> measured point
MOVED = {(-36.3, -43): (-36.3, -35), (-24, -61): (-18.9, -61.4), (18, -58): (18.3, -60.5)}


def moved(x, y):
    return MOVED.get((round(float(x), 1), round(float(y), 1)), (x, y))


def paving(K):
    """Road and roundabout as one sheet; west of the third point highway.py carries the road on along the
    mapped route. The island is left open."""
    road = ROAD[2:]  # 10 m wide: aerial photos of 7 and 13 December 2026
    turn = np.arange(72) * math.tau / 72
    ring = [(ISLAND[0] + ISLAND_R * math.cos(t), ISLAND[1] + ISLAND_R * math.sin(t)) for t in turn]
    outlines = [offset(road, -5) + offset(road, 5)[::-1], ROUNDABOUT, ring]
    ends = np.cumsum([0] + [len(p) for p in outlines]).tolist()
    points, _, faces, *_, origin = delaunay_2d_cdt(
        [Vector(p) for outline in outlines for p in outline],
        [],
        [list(range(a, b)) for a, b in zip(ends, ends[1:])],
        1,
        1e-4,
    )
    K.mat("asphalt").add(
        [(*p, SURFACE) for p in points], [tuple(f) for f, o in zip(faces, origin) if 2 not in o]
    )


def island(K):
    """Flat paved disc behind a low sloping kerb that lorries can drive over, painted yellow.

    The kerb's height (0.12 m) follows from its shadow on 7 December 2026 (+-0.05 m); its rounding is a guess.
    Road markings, if any, lay under dust that day and are left out."""
    n = 72
    turn = np.arange(n) * math.tau / n
    kerb = [(0, SURFACE), (0.03, SURFACE + 0.05), (0.12, SURFACE + 0.1), (0.24, SURFACE + 0.12), (0.34, 0.02)]
    kerb.append((0.35, 0.01))
    rings = [
        [
            (ISLAND[0] + (ISLAND_R - d) * math.cos(t), ISLAND[1] + (ISLAND_R - d) * math.sin(t), z)
            for t in turn
        ]
        for d, z in kerb
    ]
    K.mat("kerbPaint").add(
        [p for ring in rings for p in ring],
        [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(len(kerb) - 1)
            for i in range(n)
        ],
        [0.5] * n * len(kerb),
    )
    K.mat("asphalt").add([*rings[-1], (*ISLAND, 0.01)], [(i, (i + 1) % n, n) for i in range(n)])


def rounded(corners, r, n=5):
    """Outline of a plate with round corners (counter-clockwise)"""
    out = []
    for a, b, c in zip(corners[-1:] + corners[:-1], corners, corners[1:] + corners[:1]):
        a, b, c = V(*a), V(*b), V(*c)
        p, q = unit(a - b), unit(c - b)
        half = math.acos(p @ q) / 2
        middle = b + unit(p + q) * r / math.sin(half)
        start = math.atan2(*(b + p * r / math.tan(half) - middle)[::-1])
        out += [
            (middle[0] + r * math.cos(t), middle[1] + r * math.sin(t))
            for t in start + np.linspace(0, math.pi - 2 * half, n)
        ]
    return out


# give-way signs: x, y, direction they face, heights over the road of the middle of the triangle and of the
# plate below. The first, at the ramp, is measured in two photos (0.3 m, 6 degrees), the western one in one
# photo and by its shadow (0.5 m, 10 degrees). Both have the standard sizes, 36 and 30 inches.
SIGNS = [(466.8, 273.9, -24, 2.9, 2.06), (433.3, 245.65, 174, 3.8, 2.95)]


def give_way(K, x, y, facing, high, low):
    """Give-way sign over a plate with the three arrows of a roundabout, on a square post. The word on the
    triangle is too small to read in the photos and is left out."""
    K.frame((x, y, SURFACE), facing)
    side = 0.914
    tip = side / math.sqrt(3)
    K.mat("steel").box((-0.065, -0.025, -0.6), (-0.015, 0.025, high + tip / 2 - 0.03))

    def plate(outline, z, near, name):
        K.mat(name).extr([(u, z + v) for u, v in outline[::-1]], near, near + 0.004)

    def triangle(size, r):
        u, v = side / 2 * size, tip / 2 * size
        return rounded([(0, -2 * v), (u, v), (-u, v)], r)

    def square(half, r):
        return rounded([(-half, -half), (half, -half), (half, half), (-half, half)], r)

    for outline, z in ((triangle(1, 0.05), high), (square(0.381, 0.048), low)):
        plate(outline, z, -0.015, "alu")  # bare from behind
    plate(triangle(1, 0.05), high, -0.0105, "white")
    plate(triangle(0.93, 0.045), high, -0.005, "red")
    plate(triangle(0.5, 0.02), high, 0, "white")
    plate(square(0.381, 0.048), low, -0.0105, "black")
    plate(square(0.365, 0.04), low, -0.005, "white")
    K.mat("black")
    for k in range(3):  # arrows anticlockwise, as the traffic goes
        turn = math.tau * k / 3 + np.linspace(0.35, 1.7, 9)
        arc = [(r * math.cos(t), r * math.sin(t)) for t in turn for r in (0.195, 0.255)]
        t, end = turn[-1], turn[-1] + 0.5
        head = [(r * math.cos(t), r * math.sin(t)) for r in (0.15, 0.3)]
        head.append((0.225 * math.cos(end), 0.225 * math.sin(end)))
        K.add(
            [(0.001, u, low + v) for u, v in arc + head],
            [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(8)] + [(18, 19, 20)],
        )
    K.mat("steel")
    for z in (high - 0.2, high + 0.18, low - 0.29, low + 0.29):
        K.tube((-0.075, 0, z), (0.008, 0, z), 0.008, 6)
        K.tube((0, 0, z), (0.006, 0, z), 0.014, 6)
    K.frame()


def build():
    K = Kit("GRP_site")
    up = V(0, 0, 1)
    # slab with the flame-trench cut-out (built as strips round the hole)
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    a, b = PIT
    H = [(c * x - s * y, s * x + c * y) for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))]
    vs, _, fs, *_r = delaunay_2d_cdt(
        [Vector(p) for p in PAD + H],
        [],
        [list(range(len(PAD))), list(range(len(PAD), len(PAD) + 4))],
        1,
        1e-4,
    )
    orig = _r[-1]
    K.mat("pad").add(
        [(*moved(v.x, v.y), -0.02) for v in vs], [tuple(f) for f, o in zip(fs, orig) if 0 in o and 1 not in o]
    )
    for a, b in [(PAD[i], PAD[i + 1]) for i in KERBED]:  # retaining kerb with precast joints
        a, b = V(*a, 0), V(*b, 0)
        a, b = V(*moved(*a[:2]), 0), V(*moved(*b[:2]), 0)
        L = np.linalg.norm(b - a)
        d = unit(b - a)
        K.mat("concL").beam(a - up * 0.75, b - up * 0.75, 0.6, 1.5)
        K.beam(a + up * 0.12, b + up * 0.12, 0.35, 0.3)
        o = V(d[1], -d[0], 0) * 0.31
        K.mat("concD")
        for t in np.arange(1.5, L, 3):
            K.beam(a + d * t + o - up * 1.5, a + d * t + o, 0.06)
    # ramp through the kerb, between the walls of the storm basin (apron.py) and down under its water
    lip = [
        (-18.9, -61.4),
        (-19, -56.2),
        (-12.5, -49),
        (-4, -46.6),
        (5.4, -47.2),
        (14.4, -52.2),
        (18.3, -60.5),
    ]
    bot = [(x, -68) for x in (-14.8, -11, -6, -0.3, 5, 10, 14.2)]
    K.mat("concL").add(
        [(*(V(*p) + (V(*q) - V(*p)) * t / 8), -0.02 - 0.16 * t) for t in range(9) for p, q in zip(lip, bot)],
        [(i, i + 7, i + 8, i + 1) for i in range(56) if i % 7 < 6],
    )
    # bollards along the lip, measured in video frame 200; two carry a small box
    for i, p in enumerate(zip(BOLLARD_X, BOLLARD_Y)):
        p = V(*p, 0)
        K.mat("concL").tube(p - up * 0.4, p + up * 1.25, 0.13, 10)  # the outer ones stand on the ramp
        if i in (5, 10):
            K.mat("dark").cbox(p + up * 1.25, (0.3, 0.3, 0.3))
    paving(K)
    island(K)
    for sign in SIGNS:
        give_way(K, *sign)
    terrain(K, H)

    # silt fence, spoil berm, foam patch and north service lot (plan traced from f1/f150/f300)
    def blob(m, c, r, z, n=28, seed=0, sq=(1, 1), yaw=0):
        g = np.random.default_rng(seed)
        ph = g.random(4) * 6.28
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        P = []
        for i in range(n):
            a = 2 * math.pi * i / n
            q = r * (
                1
                + 0.22 * math.sin(2 * a + ph[0])
                + 0.14 * math.sin(3 * a + ph[1])
                + 0.08 * math.sin(5 * a + ph[2])
            )
            x, y = q * math.cos(a) * sq[0], q * math.sin(a) * sq[1]
            P.append((c[0] + x * cy - y * sy, c[1] + x * sy + y * cy, z))
        K.mat(m).add(P + [(*c, z)], [(i, (i + 1) % n, n) for i in range(n)])

    blob("foam", (-22, -24), 9.5, 0.005, seed=5, sq=(0.8, 1.5), yaw=-25)
    K.mat("black")
    for a, b in zip(FENCE, FENCE[1:]):
        K.beam((*a, -1), (*b, -1), 0.05, 0.9)
        K.beam((*a, -1.4), (*a, 0.1), 0.09)
    K.mat("fill").add(
        [
            (26, -52, -1.3),
            (60, -14, -1.25),
            (130, 60, -1.25),
            (150, -20, -1.3),
            (90, -120, -1.3),
            (30, -112, -1.3),
            (52, -52, -0.5),
            (88, -8, -0.4),
            (108, -14, -0.4),
            (72, -74, -0.5),
        ],
        [
            (0, 1, 6),
            (1, 7, 6),
            (1, 2, 7),
            (2, 8, 7),
            (2, 3, 8),
            (3, 4, 8),
            (4, 9, 8),
            (4, 5, 9),
            (5, 0, 9),
            (0, 6, 9),
            (6, 7, 8, 9),
        ],
    )
    K.mat("pad").prism(LOT, -1.3, -0.03)
    root = K.done()
    # open sheets have no inside, so make their normals point up
    for o in root.children:
        if o.data.materials[0].name in TERRAIN:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if f.normal.z < 0])
            bm.to_mesh(o.data)
            bm.free()
    return root
