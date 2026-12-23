"""Detailed parts of the booster's hull, built like those of parts.py: one mesh, many copies.

Unless a docstring says otherwise a part's origin is on the hull's axis, x points outwards through the
middle of the part and z up, so a part is placed with at = (0, 0, height) and x = the direction of its
azimuth. Shapes are from photos of Booster 19 (March 2026), of sister hulls and of the first V3 grid fin
(August 2025). Later details are from ground-level photos of 2026. What none of these show is called a
guess at the part."""

import math

import numpy as np

import materials
from kit import COL, V, unit
from parts import X, Y, Z, bent, part, plate, rbox, studs, turn

COL.update(
    {
        "boPipe": (0.50, 0.475, 0.45),  # drawn stainless pipe round the aft end, a little brown
        "boSheet": (0.74, 0.74, 0.735),  # bright sheet: clip boxes, raceway covers, chine panels, truss tubes
        "boTint": (0.56, 0.54, 0.52),  # heat tint beside a weld
        "boSpot": (0.42, 0.32, 0.25),  # spot welds
        "boWeld": (0.25, 0.20, 0.165),  # wavy welds over the upright seams, brown from heat
        "boCopper": (0.60, 0.36, 0.24),  # copper-coloured tube ends
        "boBlack": (0.075, 0.077, 0.083),  # black painted steel fittings
        "boChine": (0.56, 0.54, 0.505),  # dull, stained sheet of the chines
        "boFin": (0.085, 0.085, 0.09),  # bare, scorched steel of the grid fins
        "boFinEdge": (0.20, 0.195, 0.19),  # their worn upper edges
        "boScorch": (0.565, 0.57, 0.575),  # stainless skin, darkened towards a fin's shaft
        "boMat": (0.045, 0.05, 0.07),  # black mat on the lowest ring
        "boFoil": (0.66, 0.65, 0.62),  # crinkled foil and glass cloth on boots
        "boOrange": (0.72, 0.23, 0.08),  # orange cable jackets
    }
)
materials.SURF.update(
    {
        "boPipe": materials.surf(0.30, 1.2, (0.07, 0.07, 0.07), 0.08, metal=0.85, part=(0.10, 0.04)),
        "boSheet": materials.surf(
            0.34, 1.5, (0.05, 0.05, 0.05), 0.08, metal=0.75, streak=0.05, part=(0.07, 0.02)
        ),
        "boTint": materials.surf(0.40, 0.4, (0.10, 0.12, 0.14), 0.08, metal=0.9, part=(0.06, 0.03)),
        "boWeld": materials.surf(0.55, 0.5, (0.25, 0.22, 0.20), 0.08, metal=0.5, part=(0.30, 0.05)),
        "boSpot": materials.surf(0.60, 0.5, (0.25, 0.22, 0.20), 0.08, metal=0.4, part=(0.35, 0.05)),
        "boCopper": materials.surf(0.36, 0.5, (0.08, 0.08, 0.08), 0.08, metal=0.8, part=(0.12, 0.03)),
        "boBlack": materials.surf(0.48, 1.0, (0.14, 0.13, 0.12), 0.10, metal=0.1, part=(0.10, 0.0)),
        "boChine": materials.surf(
            0.40, 0.8, (0.11, 0.11, 0.11), 0.10, metal=0.75, streak=0.10, part=(0.07, 0.03)
        ),
        "boFin": materials.surf(0.46, 1.2, (0.16, 0.15, 0.14), 0.10, metal=0.45, part=(0.10, 0.03)),
        "boFinEdge": materials.surf(0.40, 0.6, (0.14, 0.14, 0.14), 0.10, metal=0.7, part=(0.10, 0.0)),
        "boScorch": materials.surf(0.42, 0.8, (0.06, 0.06, 0.06), 0.06, metal=1.0, part=(0.72, 0.0)),
        "boMat": materials.surf(0.85, 0.6, (0.10, 0.10, 0.10), 0.05),
        "boFoil": materials.surf(0.36, 0.12, (0.16, 0.16, 0.16), 0.16, metal=0.6, part=(0.10, 0.03)),
        "boOrange": materials.surf(0.50, 1.0, (0.08, 0.08, 0.08), 0.08),
    }
)
R = 4.5  # the hull's radius
RING = 1.83  # height of a steel ring
SIDES = 200  # of the hull: one per column of spot welds, 1.8 degrees


def on(a, r, z=0.0):
    """Point at azimuth a (degrees), radius r and height z."""
    a = math.radians(a)
    return V(r * math.cos(a), r * math.sin(a), z)


def loops(n, m, closed=True):
    """Faces between n rings of m points that follow each other in a list."""
    k = m if closed else m - 1
    return [
        (j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i)
        for j in range(n - 1)
        for i in range(k)
    ]


def caps(n, m):
    return [tuple(range(m)), tuple((n - 1) * m + i for i in range(m))]


def sheet_faces(n):
    """Faces of a curved plate of 2 x n points: its back, then its front."""
    top = [(2 * n + i, 2 * n + i + 1, 3 * n + i + 1, 3 * n + i) for i in range(n - 1)]
    low = [(i, i + 1, 2 * n + i + 1, 2 * n + i) for i in range(n - 1)]
    high = [(n + i, 3 * n + i, 3 * n + i + 1, n + i + 1) for i in range(n - 1)]
    return [*top, *low, *high, (0, 2 * n, 3 * n, n), (n - 1, 2 * n - 1, 4 * n - 1, 3 * n - 1)]


def hoop(K, r, z, tube, n=72, m=6, a0=0.0, a1=360.0):
    """Horizontal ring pipe around the hull between azimuths a0 and a1; tube = pipe radius."""
    v = []
    for i in range(n + 1):
        for q in range(m):
            b = 2 * math.pi * q / m
            v.append(on(a0 + (a1 - a0) * i / n, r + tube * math.cos(b), z + tube * math.sin(b)))
    K.add(v, loops(n + 1, m) + ([] if a1 - a0 >= 360 else caps(n + 1, m)))


def arc(K, section, a0, a1, n):
    """Closed section of (radius, height) swept round the hull's axis from azimuth a0 to a1."""
    v = [on(a0 + (a1 - a0) * i / n, r, z) for i in range(n + 1) for r, z in section]
    K.add(v, loops(n + 1, len(section)) + caps(n + 1, len(section)))


def sleeve(K, a, r, z, rad, half, lip=0.006):
    """Coupling on a ring pipe: a sleeve with a raised band at each end."""
    prof = [(-half, rad), (-half, rad + lip), (-half * 0.72, rad + lip), (-half * 0.66, rad)]
    turn(K, prof + [(-u, q) for u, q in prof[::-1]], on(a, r, z), on(a + 90, 1), 16)


def head(K, p, d, w, h=0.45, n=6):
    """Bolt head of few faces, for parts with very many of them. w = width over the flats."""
    p, d = V(*p), unit(V(*d))
    _, a, b = K._fr(p, p + d)
    turns = [2 * math.pi * k / n for k in range(n)]
    v = [
        p + (a * math.cos(t) + b * math.sin(t)) * w * q + d * w * u
        for u, q in ((0, 0.58), (h * 0.75, 0.58), (h, 0.46))
        for t in turns
    ]
    K.add(v, [*loops(3, n), tuple(range(2 * n, 3 * n))])


def heads(K, a, b, d, n, w, ends=True):
    """n bolt heads in a row from a to b on a face whose normal is d."""
    a, b = V(*a), V(*b)
    for i in range(n):
        head(K, a + (b - a) * ((i / (n - 1) if n > 1 else 0.5) if ends else (i + 0.5) / n), d, w)


def bead(K, a, b, d, w, h, taper=0.0):
    """Half-round ridge from a to b on a face whose normal is d: a pressed bead or a weld. taper = length of
    its sloping ends."""
    a, b, d = V(*a), V(*b), unit(V(*d))
    t = unit(b - a)
    s = np.cross(d, t)
    sec = [(-w / 2, 0), (-w * 0.36, h * 0.7), (0, h), (w * 0.36, h * 0.7), (w / 2, 0)]
    stops = [(a, 0.05), (a + t * taper, 1), (b - t * taper, 1), (b, 0.05)] if taper else [(a, 1), (b, 1)]
    v = [p + s * x * (0.5 + 0.5 * k) + d * y * k for p, k in stops for x, y in sec]
    K.add(v, loops(len(stops), 5, False) + caps(len(stops), 5))


def ridge(K, pts, normals, w, h):
    """Weld along a polyline: three-sided, h high above the surface with the given normals."""
    P = [V(*p) for p in pts]
    v = []
    for i, (p, n) in enumerate(zip(P, normals)):
        s = unit(np.cross(n, P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)])) * w / 2
        v += [p - s, p + n * h, p + s]
    K.add(v, loops(len(P), 3, False))


def zigzag(K, a, z0, z1, side=1, amp=0.034, pitch=0.115, w=0.013, h=0.006):
    """Wavy weld up the hull at azimuth a, with round turns; side = -1 mirrors it."""
    n = round((z1 - z0) / pitch)
    wave = [(k / 8, side * amp * math.sin(math.pi * k / 4)) for k in range(8)]
    pts = [(a + math.degrees(y / R), z0 + (z1 - z0) * (i + t) / n) for i in range(n) for t, y in wave]
    ridge(K, [on(q, R + 0.007, z) for q, z in pts], [on(q, 1) for q, _ in pts], w, h)


def dashes(K, spots, w, h, lift=0.003):
    """Small marks on the hull at (azimuth, height), w wide and h high: spot welds of the frames inside it."""
    half = math.degrees(w / 2 / R)
    for a, z in spots:
        v = [on(a + s * half, R + lift, z + u * h / 2) for s, u in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        K.add(v, [(0, 1, 2, 3)])


def columns(K, z0, z1, a0=0.0, a1=360.0, first=0):
    """Columns of single spot welds 1.8 degrees apart, about every 9 cm, from z0 to z1."""
    n = round((z1 - z0) / 0.0915)
    K.mat("boSpot")
    for i in range(first, round((a1 - a0) / 1.8)):
        dashes(K, [(a0 + 1.8 * i, z0 + (z1 - z0) * (j + 0.5) / n) for j in range(n)], 0.014, 0.034)


def pad(K, z, w, h, y=0.0, t=0.012, screw=0.016):
    """Foot plate on the hull at x = R with a screw in each corner."""
    rbox(K, (R + t / 2 - 0.004, y, z), (t + 0.008, w, h), 0.004)
    for s in (-1, 1):
        for u in (-1, 1):
            head(K, (R + t, y + s * (w / 2 - screw), z + u * (h / 2 - screw)), X, screw)


# ---- the hull


@part
def hull_ring(K):
    """One steel ring, from the weld below it (z = 0) to the next: that weld's thin bead and heat tint, 200
    columns of spot welds, doubled next to the seams, and the ring's own upright seam: a strip under two
    wavy welds that mirror each other, short dashes between them and a denser column on each side."""
    w, tint = 0.010, 0.045
    K.mat("stainless").lathe((0, 0, tint), (0, 0, RING - tint), [(0, R), (1, R)], SIDES, False)
    K.mat("boTint")
    prof = [(-tint, R), (-w, R), (0, R + 0.009), (w, R), (tint, R)]
    K.lathe((0, 0, -tint), (0, 0, tint), [((z + tint) / 2 / tint, r) for z, r in prof], SIDES, False)
    columns(K, 0.13, RING - 0.13, first=3)
    for z in (0.085, RING - 0.085):
        spots = [(1.8 * i + s * 0.26, z) for i in range(3, 199) for s in (-1, 1)]
        dashes(K, spots, 0.014, 0.034)
    K.mat("boSheet")
    half = math.degrees(0.115 / R)
    lo, hi = tint + 0.01, RING - tint - 0.01
    arc(K, [(R - 0.004, lo), (R + 0.005, lo), (R + 0.005, hi), (R - 0.004, hi)], 1.2 - half, 1.2 + half, 4)
    for s in (-1, 1):
        K.mat("boWeld")
        zigzag(K, 1.2 + s * half * 0.52, lo + 0.01, hi - 0.01, s)
        dashes(K, [(1.2 + s * 1.9, 0.12 + 0.07 * i) for i in range(24)], 0.012, 0.030)
    dashes(K, [(1.2, 0.115 + 0.115 * i) for i in range(15)], 0.030, 0.012, 0.007)


@part
def stringer(K, m="steel"):
    """Hat-section stringer of the intertank band, 2.15 m high from z = 0: its upper end cut to a V, its lower
    end square, the flanges held by short welds."""
    h, top = 0.095, 2.15
    b, c, e = 0.044, 0.040, 0.062  # half widths: at the hull, at the crown, of the flanges
    K.mat(m)
    v, f = [], []
    for s, up in ((-1, 0), (-1, 1), (1, 1), (1, 0)):
        y, r = s * (c if up else b), R + (h if up else 0.004)
        for t in (0.0, 0.005):  # the sheet's outside and inside
            q = (r - t * up, y - s * t)
            v += [(*q, 0.0 if not up else 0.045), (*q, top - (0.0 if not up else 0.13))]
    for j in range(3):  # side, crown, side
        a, n = 4 * j, 4 * j + 4
        f += [
            (a, n, n + 1, a + 1),
            (a + 2, a + 3, n + 3, n + 2),
            (a, a + 2, n + 2, n),
            (a + 1, n + 1, n + 3, a + 3),
        ]
    K.add(v, f)
    for s in (-1, 1):
        rbox(K, (R + 0.002, s * (b + e) / 2, top / 2), (0.012, e - b + 0.004, top), 0.002)
        # prong of the V and the lower corner
        K.slab(
            [
                (R + 0.004, s * b, top - 0.01),
                (R + 0.004, s * (b - 0.004), top - 0.15),
                (R + h, s * c, top - 0.13),
                (R + h * 0.55, s * (c + 0.002), top - 0.02),
            ],
            0.005,
        )
    K.mat("steelD")
    for s in (-1, 1):
        for i in range(30):
            z = 0.05 + (top - 0.10) * i / 29
            plate(K, (R + 0.008, s * (e + 0.001), z), Y * 0.009, Z * 0.0045, X, 0.004)
    K.mat("black")
    for s in (-1, 1):  # drain holes at both ends of the sides
        for z in (0.10, 0.16, 0.22, top - 0.36, top - 0.30, top - 0.24):
            head(K, (R + h * 0.5, s * (b + c) / 2 + s * 0.0005, z), (0, s, 0), 0.022, 0.03, 8)


@part
def vent_port(K, hole=0.17, cap=0):
    """Round port in the hull: octagonal doubler plate with rows of slot welds, raised rim and, with cap=1,
    a domed plug; else a dark throat. hole = its radius; the plate grows with it. The throat's inside is a
    guess."""
    k = hole / 0.17
    c = X * R
    a, b = 0.40 * k, 0.33 * k  # half width and height of the plate
    q = 0.17 * k  # cut corner

    def bow(y, z, off):
        return V(math.sqrt(R * R - y * y) + off, y, z)

    # the plate follows the hull: strips between upright lines
    K.mat("boSheet")
    ys = [-a, -a + q / 2, -a + q, -a / 3, 0, a / 3, a - q, a - q / 2, a]
    v = []
    for y in ys:
        top = b - max(0.0, abs(y) - (a - q))
        for z, off in ((-top, -0.004), (-top, 0.007), (top, 0.007), (top, -0.004)):
            v.append(bow(y, z, off))
    K.add(v, loops(len(ys), 4) + caps(len(ys), 4))
    K.mat("steelD")

    def slot(y, z, u, w):
        """Slot weld at (y, z), 7 cm long along the direction u, lying on the plate."""
        u = V(*u) * 0.036 * k
        t = V(-u[1], u[0]) / np.linalg.norm(u) * w
        rim = ((-1, 0), (-0.7, -1), (0.7, -1), (1, 0), (0.7, 1), (-0.7, 1))
        K.add([bow(*(V(y, z) + u * e + t * q), 0.0105) for e, q in rim], [tuple(range(6))])

    for s in (-1, 1):
        for i in range(8):
            z = b * 0.86 * (2 * i / 7 - 1)
            slot(s * (a * 0.90 - max(0.0, abs(z) - (b - q))), z, (1, 0), 0.010 * k)
            if abs(z) < b * 0.6 or i in (0, 7):
                slot(s * (a * 0.68 - max(0.0, abs(z) - (b - q)) * 0.9), z, (1, 0), 0.010 * k)
    for i in range(10):
        t = 2 * math.pi * (i + 0.5) / 10
        slot(math.cos(t) * hole * 1.36, math.sin(t) * hole * 1.36, (-math.sin(t), math.cos(t)), 0.010 * k)
    K.mat("boTint")
    turn(
        K,
        [
            (0.0, hole * 1.12),
            (0.012, hole * 1.12),
            (0.026, hole * 1.05),
            (0.030, hole * 1.0),
            (0.026, hole * 0.95),
            (0.0, hole * 0.94),
        ],
        c,
        X,
        40,
    )
    if cap:
        K.mat("grey")
        turn(
            K,
            [
                (0.004, hole * 0.94),
                (0.03, hole * 0.9),
                (0.055, hole * 0.7),
                (0.072, hole * 0.4),
                (0.077, 0.001),
            ],
            c,
            X,
            32,
        )
        return
    K.mat("black")
    turn(K, [(0.0095, hole * 0.95), (0.010, 0.001)], c, X, 32)
    K.mat("steelD")
    for d in (Y, Z):
        rbox(K, c + X * 0.016, X * 0.018 + d * hole * 1.88 + (Y + Z - d) * 0.012, 0.003)
    turn(K, [(0.004, hole * 0.26), (0.026, hole * 0.26), (0.032, hole * 0.2), (0.032, 0.001)], c, X, 18)


@part
def lifting_eye(K):
    """Small hook plate welded to the hull, for the ropes of the people who worked on it."""
    K.mat("boPipe")
    K.slab(
        [
            (R - 0.004, -0.006, 0.11),
            (R - 0.004, -0.006, -0.10),
            (R + 0.05, -0.006, -0.10),
            (R + 0.055, -0.006, -0.06),
        ],
        -0.012,
    )
    ring = [
        on(0, R + 0.036 + 0.02 * math.cos(t), -0.075 + 0.02 * math.sin(t))
        for t in np.linspace(0, 2 * math.pi, 13)
    ]
    bent(K, [p + Y * 0.016 for p in ring], 0.005, 0.005, 6, 1)
    K.mat("steelD")
    ridge(K, [(R + 0.001, 0.014, -0.1), (R + 0.001, 0.014, 0.11)], [X, X], 0.012, 0.007)
    ridge(K, [(R + 0.001, -0.014, -0.1), (R + 0.001, -0.014, 0.11)], [X, X], 0.012, 0.007)


@part
def rung(K, w=0.33):
    """Low bar on two posts for tying a rope."""
    K.mat("boPipe")
    for s in (-1, 1):
        turn(
            K,
            [(-0.005, 0.02), (0.006, 0.02), (0.008, 0.011), (0.055, 0.011), (0.06, 0.007)],
            (R, s * w / 2, 0),
            X,
            10,
        )
    K.tube((R + 0.045, -w / 2 - 0.02, 0), (R + 0.045, w / 2 + 0.02, 0), 0.009, 10)


# ---- pipes, boxes and windows round the aft end; z = 0 is the hull's lower edge

LOW_PIPES = ((0.66, R + 0.20, 0.080), (0.98, R + 0.17, 0.085))  # height, radius of the ring, pipe radius
HIGH_PIPES = ((1.64, R + 0.12, 0.046), (1.90, R + 0.12, 0.046))
TUBES = [(z, R + 0.12) for z in (1.20, 1.29, 1.38)]  # the three between the boxes
BOX = math.degrees(0.115 / R)  # half width of a clip box


@part
def aft_hoops(K):
    """Nine degrees of the pipework round the aft end, a clip box in the middle: two thin ring pipes on
    braced standoffs with a wire harness between them, three tubes with copper-coloured couplings that run
    through the boxes, the fat jointed pipe the boxes sit on, and the lowest pipe."""
    K.mat("boPipe")
    for z, r, tube in HIGH_PIPES:
        hoop(K, r, z, tube, 5, 12, -4.5, 4.5)
    # standoff at the right-hand end, half way between two boxes
    K.frame((0, 0, 0), 4.5)
    K.mat("steelD")
    pad(K, 1.77, 0.10, 0.40)
    for z, _, _ in HIGH_PIPES:
        rbox(K, (R + 0.035, 0, z), (0.07, 0.035, 0.05), 0.004)
    K.mat("boSheet")
    for z, r, tube in HIGH_PIPES:
        for s in (-1, 1):  # halves of the pipe block
            rbox(K, (r + s * 0.031, 0, z), (0.056, 0.05, 2 * tube + 0.052), 0.006)
    K.mat("zinc")
    for z, r, tube in HIGH_PIPES:
        for s in (-1, 1):
            head(K, (r + 0.059, 0, z + s * (tube + 0.013)), X, 0.02)
    K.mat("tubing")
    z, r, tube = HIGH_PIPES[0]
    for s in (-1, 1):  # brace of two rods down to the hull
        foot = (R - 0.01, s * 0.12, z - 0.16)
        bent(K, [(r + 0.01, s * 0.015, z - tube - 0.02), (R + 0.02, *foot[1:]), foot], 0.007, 0.03, 6, 3)
        turn(K, [(0.01, 0.02), (0.018, 0.02)], foot, X, 10)
    z = HIGH_PIPES[1][0] + 0.03
    hook = [(R, -0.06, z), (R + 0.09, -0.06, z + 0.06), (R + 0.09, 0.06, z + 0.06), (R, 0.06, z)]
    bent(K, hook, 0.006, 0.03, 6, 3)
    K.frame()
    # harness: two cables that sway between their clips
    for k, (m, w) in enumerate((("rubber", 0.009), ("grey", 0.007))):
        K.mat(m)
        sway = [0.0, 0.016, -0.012, 0.02, -0.016, 0.01, 0.0]
        path = [
            on(-4.5 + 1.5 * i, R + 0.032, 1.775 + 0.018 * k + q * (1 - 1.6 * k)) for i, q in enumerate(sway)
        ]
        bent(K, path, w, 0.05, 6, 2)
    K.mat("zinc")
    for a in (-2.2, 2.2):
        rbox(K, on(a, R + 0.02, 1.785), (0.045, 0.02, 0.06), 0.004)
    K.mat("boPipe")
    for z, r, tube in LOW_PIPES:
        hoop(K, r, z, tube, 5, 16, -4.5, 4.5)
    z, r, tube = LOW_PIPES[1]
    for s in (-1, 1):  # joints of the fat pipe: flanged sleeve, bellows cover, band
        sleeve(K, s * 1.85, r, z, tube + 0.004, 0.020, 0.012)
        sleeve(K, s * 2.35, r, z, tube, 0.014)
        sleeve(K, s * 3.55, r, z, tube + 0.005, 0.075, 0.004)
    sleeve(K, 4.5, r, z, tube, 0.012)
    z, r, tube = LOW_PIPES[0]
    for a in (-3.0, 3.0):
        sleeve(K, a, r, z, tube, 0.010, 0.003)
    for z, r in TUBES:
        for s in (-1, 1):
            hoop(K, r, z, 0.019, 2, 10, *sorted((s * BOX, s * 4.5)))
    for z, r in TUBES:  # couplings: a notched ring at the box, two nuts, a collar
        for s in (-1, 1):
            p, d = on(s * BOX, r, z), on(s * (90 + BOX), 1)
            K.mat("boCopper")
            turn(K, [(-0.01, 0.036), (0.012, 0.036), (0.014, 0.033)], p, d, 12)
            turn(K, [(0.014, 0.030), (0.034, 0.030), (0.037, 0.026)], p, d, 6)
            turn(K, [(0.037, 0.025), (0.043, 0.025), (0.043, 0.032), (0.060, 0.032), (0.064, 0.027)], p, d, 6)
            for i in range(6):
                t = math.pi * i / 3
                q = p + d * 0.004 + (X * math.cos(t) + Z * math.sin(t)) * 0.037
                turn(K, [(-0.010, 0.006), (0.010, 0.006)], q, d, 5)
            K.mat("zinc")
            turn(K, [(0.066, 0.021), (0.066, 0.024), (0.092, 0.024), (0.092, 0.021)], p, d, 12)
    # the box: bowed front with round edges, side flanges with teeth, a screwed lower cover, black foot
    lo, hi = 0.955, 1.44
    K.mat("boSheet")
    y = R * math.sin(math.radians(BOX))
    front = [(R - 0.03, -y), (R + 0.180, -y), (R + 0.203, -y * 0.93), (R + 0.219, -y * 0.76)]
    front += [(R + 0.226, -y * 0.4), (R + 0.229, 0)]
    front += [(q, -w) for q, w in front[-2::-1]]

    def shell(z0, z1, out, wide):
        K.prism([(q + (out if q > R else 0), w * wide) for q, w in front], z0, z1)

    shell(lo, hi, 0, 1)
    shell(lo + 0.03, 1.19, 0.0035, 1.012)
    shell(lo - 0.006, lo + 0.008, 0.005, 1.05)
    shell(hi - 0.008, hi + 0.006, 0.005, 1.05)
    for s in (-1, 1):
        for i in range(9):  # teeth of the folded side flange
            rbox(K, (R + 0.150, s * (y + 0.004), lo + 0.05 + 0.048 * i), (0.05, 0.012, 0.026), 0.003)
    K.mat("zinc")
    for s in (-1, 1):
        for z in (lo + 0.05, 1.075, 1.165):
            head(K, (R + 0.2245, s * y * 0.70, z), (1, s * 0.25, 0), 0.013)
        head(K, (R + 0.221, s * y * 0.70, hi - 0.04), (1, s * 0.25, 0), 0.013)
    K.mat("boTint")
    plate(K, (R + 0.2275, -0.02, 1.32), Y * 0.03, Z * 0.035, X, 0.002)
    K.mat("boBlack")
    z, r, tube = LOW_PIPES[1]
    turn(K, [(-0.10, tube), (-0.10, tube + 0.016), (0.10, tube + 0.016), (0.10, tube)], (r, 0, z), Y, 20)
    rbox(K, (r + 0.02, 0, z - tube - 0.015), (0.12, 0.17, 0.04), 0.006)
    K.mat("zinc")
    for s in (-1, 0, 1):
        head(K, (r + 0.08, s * 0.06, z - tube - 0.015), X, 0.016)
    K.mat("steelD")
    for s in (-1, 1):
        rbox(K, (R + 0.01, s * (y + 0.02), 1.2), (0.028, 0.05, 0.40), 0.005)
    # bent rail that leaves the box's top, runs along the hull and turns into it
    K.mat("tubing")
    rail = [(R + 0.06, 0.05, hi), (R + 0.06, 0.05, 1.535), (R + 0.05, 0.42, 1.535), (R - 0.03, 0.42, 1.535)]
    bent(K, rail, 0.008, 0.03, 8, 4)
    turn(K, [(0.0, 0.022), (0.022, 0.022)], rail[-1], X, 10)


@part
def hoop_saddle(K):
    """What hangs on the lowest ring pipe at every engine: a band clamp, a small flanged filter on top with
    bent tubes to both sides, a three-cornered bracket with its pin below, and a feed tube with a clamped
    valve that runs down beside the engine's cover into the skirt."""
    z, r, tube = LOW_PIPES[0]
    K.mat("boSheet")
    band = [(-0.03, tube + 0.002), (-0.03, tube + 0.010), (0.03, tube + 0.010), (0.03, tube + 0.002)]
    turn(K, band, (r, 0, z), Y, 24)
    rbox(K, (r + tube + 0.012, 0, z), (0.022, 0.05, 0.04), 0.004)
    K.mat("steelD")
    pad(K, z, 0.12, 0.20, t=0.012, screw=0.018)
    rbox(K, (R + 0.065, 0, z), (0.12, 0.03, 0.06), 0.004)
    K.mat("zinc")
    head(K, (r + tube + 0.023, 0, z), X, 0.022)
    # filter on top of the pipe, along it
    top = z + tube + 0.045
    K.mat("tubing")
    rbox(K, (r, -0.005, z + tube + 0.012), (0.05, 0.05, 0.024), 0.004)
    prof = [(-0.05, 0.016), (-0.02, 0.016), (-0.02, 0.031), (-0.008, 0.031), (-0.008, 0.024), (0.036, 0.024)]
    prof += [(0.036, 0.032), (0.050, 0.032), (0.050, 0.025), (0.085, 0.025), (0.09, 0.018)]
    turn(K, prof, (r, 0, top), Y, 16)
    K.mat("zinc")
    for i in range(6):
        t = math.pi * i / 3
        for y in (-0.020, 0.036):
            head(K, (r + 0.027 * math.cos(t), y, top + 0.027 * math.sin(t)), -Y, 0.009)
    K.mat("tubing")
    left = [(r, -0.05, top), (r, -0.17, top), (r - 0.05, -0.20, top + 0.045), (R - 0.01, -0.20, top + 0.045)]
    low = z - tube - 0.06
    right = [(r, 0.09, top), (r, 0.29, top), (r - 0.02, 0.29, low + 0.02), (r - 0.05, 0.05, low + 0.02)]
    side = [(R - 0.01, 0.12, top + 0.03), (r - 0.03, 0.12, top + 0.03), (r, 0.12, top)]
    bent(K, left, 0.009, 0.03, 8, 4)
    bent(K, right, 0.009, 0.045, 8, 5)
    bent(K, side, 0.007, 0.03, 8, 4)
    for p in (left[-1], side[0]):
        turn(K, [(0.0, 0.02), (0.018, 0.02)], p, X, 10)
    # three-cornered bracket and pin
    K.mat("steelD")
    foot = low - 0.045
    for y in (-0.018, 0.018):
        for s in (-1, 1):
            K.beam((r - 0.01, y, z - tube + 0.005), (r - 0.01 + s * 0.042, y, foot), 0.007, 0.014, up=X)
        K.beam((r - 0.06, y, foot), (r + 0.04, y, foot), 0.007, 0.014, up=X)
    K.mat("zinc")
    pin = [(-0.07, 0.013), (-0.055, 0.013), (-0.055, 0.008), (0.05, 0.008), (0.055, 0.004)]
    turn(K, pin, (r + 0.03, 0, foot), Y, 10)
    # feed tube with its valve, left of the engine's cover
    x, y = R + 0.07, -R * math.sin(math.radians(6.4)) - 0.02
    K.mat("tubing")
    path = [(r - 0.02, -0.04, low + 0.03), (r - 0.03, y + 0.05, low + 0.03), (x, y, low - 0.03), (x, y, 0.42)]
    bent(K, path, 0.013, 0.05, 10, 5)
    bent(K, [(x, y, 0.32), (x, y, 0.20), (R - 0.02, y, 0.18)], 0.013, 0.05, 10, 5)
    turn(K, [(0.0, 0.034), (0.010, 0.034), (0.012, 0.020), (0.022, 0.020)], (R, y, 0.18), X, 12)
    prof = [(0, 0.017), (0.012, 0.017), (0.016, 0.030), (0.062, 0.030), (0.066, 0.036), (0.082, 0.036)]
    turn(K, [*prof, (0.086, 0.022), (0.11, 0.017)], (x, y, 0.32), Z, 18)
    K.mat("steelD")
    rbox(K, (R + 0.02, y, 0.392), (0.09, 0.05, 0.014), 0.003)
    rbox(K, (R + 0.004, y, 0.392), (0.014, 0.09, 0.07), 0.003)
    K.mat("zinc")
    turn(K, [(0.03, 0.007), (0.085, 0.007), (0.085, 0.012), (0.095, 0.012)], (x, y, 0.392), Y, 8)
    for s in (-1, 1):
        head(K, (R + 0.011, y + s * 0.034, 0.392), X, 0.014)


@part
def skirt_window(K):
    """Small recessed opening in the skirt half way between two outer engines: thin welded frame, a sill that
    catches the light, dark inside."""
    z, w, h, b = 0.27, 0.19, 0.29, 0.016
    lo, hi = z - h / 2, z + h / 2
    K.mat("black")
    rbox(K, (R - 0.001, 0, z), (0.012, w, h), 0.002)
    K.mat("boPipe")
    for s in (-1, 1):
        rbox(K, (R + 0.006, s * (w + b) / 2, z), (0.034, b, h + 2 * b), 0.005)
        rbox(K, (R + 0.006, 0, z + s * (h + b) / 2), (0.034, w, b), 0.005)
    # what is seen of the frame behind: the lower sill and one side, slanting inwards
    x, y, q = R + 0.006, w / 2, z - h * 0.24
    K.add([(x, -y, lo), (x, y, lo), (x, w * 0.36, q), (x, -w * 0.20, q)], [(0, 1, 2, 3)])
    K.mat("boTint").add(
        [(x, y, lo), (x, y, hi), (x, w * 0.36, z + h * 0.40), (x, w * 0.36, q)], [(0, 1, 2, 3)]
    )
    y, lo, hi = y + 0.022, lo - 0.022, hi + 0.022
    ring = [(R + 0.001, -y, lo), (R + 0.001, y, lo), (R + 0.001, y, hi), (R + 0.001, -y, hi)]
    for a, c in zip(ring, ring[1:] + ring[:1]):
        bead(K, a, c, X, 0.016, 0.006)


# ---- chines: tall three-sided covers. z = 0 is the lower end of the piece

ROOT, RIDGE, HALF = 4.46, 5.65, 0.5  # radius at the hull and at the ridge, half width at the hull


RIB = 0.229  # height of one pressed rib of a chine's sides, eight to a ring


def chine_side(s):
    """Side s of a chine: a point at (u from the hull to the ridge, height, distance off the sheet), and the
    normal."""
    a, b = V(ROOT, s * HALF, 0), V(RIDGE, 0, 0)
    n = unit(V(HALF, s * (RIDGE - ROOT), 0))
    return (lambda u, z, off=0.0: a + (b - a) * u + n * off + Z * z), n


def root_angle(K, h):
    """Angles that hold both sides of a chine on the hull, with their welds."""
    for s in (-1, 1):
        K.mat("steelD")
        rbox(K, (R - 0.012, s * (HALF + 0.045), h / 2), (0.05, 0.09, h - 0.004), 0.004)
        K.mat("boSpot")
        n = round(h / 0.14)
        for i in range(n):
            plate(K, (R + 0.0125, s * (HALF + 0.06), h * (i + 0.5) / n), Y * 0.006, Z * 0.014, X, 0.002)


@part
def chine_row(K, h=1.83):
    """One ring's length of a chine: pressed sheet, eight ribs each bulging out over a shadow gap and flat
    above, their ends folded to arrows; bolted edges on both sides, the folded ridge, and a flat strip with
    screws over the joint at its lower end."""
    root_angle(K, h)
    ribs = round(h / RIB)
    for s in (-1, 1):
        at, n = chine_side(s)
        K.mat("boChine")
        v, tone = [], []
        for i in range(ribs):  # each rib stands off at its lower edge and dies away towards the next
            for t, o in (
                (0.0, 0.0),
                (0.045, 0.020),
                (0.12, 0.023),
                (0.30, 0.013),
                (0.50, 0.004),
                (0.52, 0.009),
                (0.94, 0.001),
            ):
                z = h * (i + t) / ribs
                v += [at(0, z), at(0.06, z), at(0.13, z, o), at(0.89, z, o), at(0.955, z), at(1, z)]
                tone += [0.5] * 2 + [0.35 + 0.3 * ((i * 5) % 7) / 6] * 2 + [0.5] * 2
        v += [at(u, h) for u in (0, 0.06, 0.13, 0.89, 0.955, 1)]
        K.add(v, loops(7 * ribs + 1, 6, False), [*tone, *[0.5] * 6])
        K.mat("steelD")
        for i in range(ribs):
            z = h * (i + 0.27) / ribs
            for a, b in ((0.070, 0.135), (0.945, 0.885)):
                p = [at(b, z + 0.040, 0.010), at(a, z, 0.003), at(b, z - 0.040, 0.016)]
                ridge(K, p, [n] * 3, 0.008, 0.005)
        K.mat("zinc")
        for u in (0.028, 0.978):
            heads(K, at(u, 0), at(u, h), n, 24, 0.016, False)
        joint_strip(K, at, n)
    K.mat("boPipe")
    nose = [(RIDGE - 0.055, -0.034), (RIDGE - 0.004, -0.017), (RIDGE + 0.010, 0)]
    K.prism([*nose, *[(r, -y) for r, y in nose[-2::-1]]], 0, h)


def sheet(K, pts, n, t=0.010, back=0.03):
    """Flat sheet with the outline pts, t in front of them and back behind."""
    n = unit(V(*n))
    pts = [V(*p) for p in pts]
    K.add([p - n * back for p in pts] + [p + n * t for p in pts], loops(2, len(pts)) + caps(2, len(pts)))


@part
def chine_foot(K):
    """Lower end of a chine, 0.85 m high: ribbed sides, a slanting dark closing plate with an uneven net of
    stiffeners on it, and a bottom plate from which bent steel tubes go to the two thin ring pipes, 0.35 and
    0.61 m below, and taped orange cables loop back to the hull."""
    h, x1 = 0.85, 5.05  # height; radius where the slanting plate meets the bottom
    w = HALF * (RIDGE - x1) / (RIDGE - ROOT)
    tip = V(RIDGE, 0, h)
    toes = [V(x1, -w, 0), V(x1, w, 0)]
    u1 = (x1 - ROOT) / (RIDGE - ROOT)
    root_angle(K, h)
    for s in (-1, 1):
        at, n = chine_side(s)
        root, up, toe = at(0, 0), at(0, h), toes[s > 0]
        K.mat("boChine")
        sheet(K, [root, toe, tip, up], n, 0.002)
        for i in range(4):
            z0 = 0.02 + RIB * i * 0.88
            z1 = z0 + RIB * 0.86
            slat(K, at, z0, z1, *((u1 + (1 - u1) * z / h) * 0.95 - 0.045 for z in (z0, z1)))
        K.mat("zinc")
        c = (root + toe + tip + up) / 4
        for a, b, k in ((root, toe, 8), (toe, tip, 14), (up, root, 12)):
            heads(K, a + (c - a) * 0.05 + n * 0.002, b + (c - b) * 0.05 + n * 0.002, n, k, 0.016)
        K.mat("boPipe").beam(root, toe, 0.03, 0.03)
        K.beam(toe, tip, 0.024, 0.024)
    d = unit(V(h, 0, -(RIDGE - x1)))  # outward normal of the closing plate
    K.mat("steelD")
    sheet(K, [*toes, tip], d, 0.002)

    def slope(u, y):  # u = 0 at the lower edge, 1 at the tip; y = -1..1 across
        return V(x1, 0, 0) + (tip - V(x1, 0, 0)) * u + Y * y * w * (1 - u) + d * 0.002

    K.mat("boPipe")
    rows = (
        (0.05, -0.86, 0.86),
        (0.24, -0.84, 0.82),
        (0.43, -0.80, 0.80),
        (0.62, -0.74, 0.76),
        (0.84, -0.4, 0.4),
    )
    for i, (u, a, b) in enumerate(rows):
        bead(K, slope(u + 0.012 * (i % 2), a), slope(u - 0.012 * (i % 2), b), d, 0.013, 0.007)
        if i + 1 < len(rows):
            q, e, f = rows[i + 1]
            splits = (
                ((-0.25, -0.1), (0.35, 0.3)) if i == 0 else ((0.15 - 0.3 * (i % 2), -0.05 + 0.25 * (i % 2)),)
            )
            for y, g in ((a, e), (b, f), *splits):
                bead(K, slope(u, y), slope(q, g), d, 0.013, 0.007)
    K.beam(*toes, 0.03, 0.03)
    K.prism([(ROOT, -HALF), (x1, -w), (x1, w), (ROOT, HALF)], -0.012, 0.004)
    nut = [(0, 0.038), (0.020, 0.038), (0.022, 0.032), (0.045, 0.032)]
    for y in (-0.27, 0.27):
        for k, z in ((0.0, -0.30), (0.10, -0.56)):
            p, q = V(4.60 + k, y * (1 - k), 0), y * (0.80 - 2.2 * k)
            K.mat("boPipe")
            bent(K, [p, p - Z * 0.10, V(R + 0.15, q, -0.20), V(R + 0.15, q, z)], 0.026, 0.07, 12, 5)
            turn(K, [(-0.05, 0.026), (-0.05, 0.034), (0, 0.034), (0.015, 0.052)], (R + 0.15, q, z), -Z, 12)
            K.mat("zinc")
            turn(K, nut, p, -Z, 6)
    for y, sag in ((0.10, -0.33), (-0.12, -0.42)):  # kept inside r = 4.77, clear of the lids round the hull
        path = [
            V(4.725, y, 0.01),
            V(4.735, y, -0.12),
            V(4.73, y + 0.06, sag + 0.06),
            V(R + 0.17, y + 0.16, sag),
        ]
        path += [
            V(R + 0.17, y + 0.26, sag + 0.10),
            V(R + 0.05, y + 0.30, -0.12),
            V(R + 0.03, y + 0.30, -0.04),
        ]
        K.mat("boOrange")
        bent(K, path, 0.013, 0.09, 8, 5)
        K.mat("label")  # turns of tape
        for a, b in zip(path[1:], path[2:]):
            turn(K, [(-0.010, 0.0145), (0.010, 0.0145)], (a + b) / 2, b - a, 8)
        K.mat("zinc")
        turn(K, [(0, 0.030), (0.018, 0.030), (0.030, 0.020)], (4.725, y, 0), -Z, 6)


@part
def chine_head(K, low=0.17):
    """Upper end of a chine: a plain piece low high, then a wedge of 2.6 m with ribbed sides, a small
    grille in each, and a bright bolted cap plate on its slope with a dark window in it."""
    h = low + 2.6
    foot, top = V(RIDGE, 0, low), V(ROOT, 0, h)
    root_angle(K, h)
    ribs = round(h / RIB)
    for s in (-1, 1):
        at, n = chine_side(s)
        K.mat("boChine")
        sheet(K, [at(0, 0), at(1, 0), foot, at(0, h)], n, 0.002)
        for i in range(ribs - 1):
            z0, z1 = h * i / ribs, h * (i + 0.95) / ribs
            a, b = (min(1.0, (h - z) / 2.6) * 0.95 - 0.03 for z in (z0, z1))
            if b > 0.18:
                slat(K, at, z0, z1, a, b)
        K.mat("zinc")
        heads(K, at(0.028, 0.05, 0.002), at(0.028, h - 0.15, 0.002), n, 34, 0.016)
        heads(K, at(0.955, low + 0.03, 0.002), at(0.03, h - 0.10, 0.002), n, 30, 0.016)
        joint_strip(K, at, n)
        K.mat("black")
        box = ((0.20, 1.06), (0.48, 1.06), (0.48, 1.22), (0.20, 1.22))
        K.add([at(u, low + z, 0.021) for u, z in box], [(0, 1, 2, 3)])
        K.mat("steel")
        for z in (1.055, 1.11, 1.17, 1.225):
            K.beam(at(0.195, low + z, 0.024), at(0.485, low + z, 0.024), 0.012, 0.012)
        for i in range(8):
            u = 0.20 + 0.04 * i
            K.beam(at(u, low + 1.055, 0.024), at(u, low + 1.225, 0.024), 0.012, 0.012)
    length = np.linalg.norm(top - foot)
    d = (top - foot) / length
    o = unit(np.cross(Y, d))
    o = o * (1 if o[0] > 0 else -1)
    K.mat("boSheet")
    sheet(K, [foot, top + Y * HALF, top - Y * HALF], o, 0.010)

    def slope(u, y, off=0.010):
        return foot + d * length * u + Y * y + o * off

    K.mat("zinc")
    for s in (-1, 1):
        heads(K, slope(0.10, s * 0.022), slope(0.97, s * (HALF * 0.97 - 0.03)), o, 26, 0.016)
    heads(K, slope(0.97, -HALF * 0.88), slope(0.97, HALF * 0.88), o, 10, 0.016)
    a, b, w, q = 0.735, 0.925, 0.27, 0.05
    e = q / length
    out = [(a, -w + q), (a, w - q), (a + e, w), (b - e, w), (b, w - q), (b, -w + q), (b - e, -w), (a + e, -w)]
    K.mat("black").add([slope(u, y, 0.012) for u, y in out], [tuple(range(8))])
    K.mat("boTint")
    for p, r in zip(out, out[1:] + out[:1]):
        K.beam(slope(*p, 0.014), slope(*r, 0.014), 0.014, 0.012, up=o)
    K.mat("steelD")
    rbox(K, slope(0.60, 0, 0.03), (0.06, 0.13, 0.05), 0.008)  # small bracket below it
    K.beam(slope(1, -HALF, 0.0), slope(1, HALF, 0.0), 0.05, 0.03, up=o)


# ---- raceways: flat covers over the cables that run up the hull


@part
def raceway(K, w=0.16, length=1.8):
    """One length of cable cover from z = 0 up: ribbed channel w wide, a strap over the joint at its lower
    end, feet with screws, and the clip box beside it with its glands and cables."""
    out = 0.14
    y = w / 2
    K.mat("dark")
    sec = [
        (R - 0.03, -y),
        (R + out - 0.03, -y),
        (R + out, -y + 0.03),
        (R + out, y - 0.03),
        (R + out - 0.03, y),
        (R - 0.03, y),
    ]
    K.prism(sec, 0.002, length - 0.002)
    for q in (-0.25, 0.25) if w > 0.2 else (0.0,):
        bead(K, (R + out, q * w, 0.14), (R + out, q * w, length - 0.08), X, 0.03, 0.009, 0.04)
    K.mat("steelD")
    strap = [(R - 0.03, -y - 0.006), (R + out - 0.027, -y - 0.006), (R + out + 0.006, -y + 0.027)]
    K.prism([*strap, *[(r, -q) for r, q in strap[::-1]]], -0.045, 0.045)
    for s in (-1, 1):
        for i in range(5):
            z = 0.18 + (length - 0.32) * i / 4
            rbox(K, (R + 0.004, s * (y + 0.028), z), (0.016, 0.06, 0.07), 0.003)
    K.mat("zinc")
    for s in (-1, 1):
        for i in range(5):
            head(K, (R + 0.012, s * (y + 0.036), 0.18 + (length - 0.32) * i / 4), X, 0.018)
        for z in (-0.026, 0.026):
            head(K, (R + out + 0.006, s * (y - 0.045), z), X, 0.016)
            head(K, (R + out * 0.45, s * (y + 0.006), z), Y * s, 0.016)
    # clip box on the -y side
    c = V(R + 0.055, -y - 0.12, 0.72)
    K.mat("boSheet")
    rbox(K, c, (0.13, 0.17, 0.24), 0.010)
    rbox(K, c + X * 0.067, (0.012, 0.186, 0.256), 0.004)
    K.mat("zinc")
    for s in (-1, 1):
        heads(K, c + V(0.073, s * 0.08, -0.115), c + V(0.073, s * 0.08, 0.115), X, 4, 0.013)
    K.mat("boCopper")
    for z in (-0.05, 0.05):
        turn(K, [(0, 0.024), (0.014, 0.024), (0.014, 0.019), (0.030, 0.019)], c + V(0, 0.085, z), Y, 6)
    K.mat("tubing")
    for q in (-0.04, 0.04):
        turn(K, [(0, 0.022), (0.016, 0.022), (0.016, 0.016), (0.034, 0.016)], c + V(0, q, 0.12), Z, 6)
    K.mat("rubber")
    for q, top in ((-0.04, 0.36), (0.04, 0.30)):
        p = c + V(0, q, 0.12)
        bent(K, [p, p + Z * (top - 0.12), (p[0], -y + 0.01, p[2] + top - 0.12)], 0.011, 0.05, 8, 4)


@part
def raceway_end(K, w=0.16):
    """Closed end of a cable cover: a sloped cap above z = 0 with screws round it."""
    y, out, h = w / 2 + 0.006, 0.146, 0.24
    K.mat("steelD")
    K.hexa(
        [(R - 0.03, -y, -0.05), (R + out, -y, -0.05), (R + out, y, -0.05), (R - 0.03, y, -0.05)]
        + [(R - 0.03, -y, h), (R + 0.03, -y, h), (R + 0.03, y, h), (R - 0.03, y, h)]
    )
    K.mat("zinc")
    n = V(h + 0.05, 0, out - 0.03)
    for s in (-1, 1):
        heads(K, (R + out - 0.02, s * (y - 0.03), 0.0), (R + 0.045, s * (y - 0.03), h - 0.03), n, 4, 0.016)


@part
def pipe_clamp(K, r=0.05):
    """Clamp that holds a pipe of radius r, 0.15 m off the hull, along y."""
    x = R + 0.15
    K.mat("steelD")
    pad(K, 0, 0.10, 0.14)
    rbox(K, (R + 0.05, 0, 0), (0.10, 0.03, 0.05), 0.004)
    K.mat("boSheet")
    turn(K, [(-0.02, r + 0.001), (-0.02, r + 0.010), (0.02, r + 0.010), (0.02, r + 0.001)], (x, 0, 0), Y, 20)
    for s in (-1, 1):
        rbox(K, (x, 0, s * (r + 0.022)), (0.03, 0.04, 0.04), 0.003)
    K.mat("zinc")
    for s in (-1, 1):
        head(K, (x + 0.015, 0, s * (r + 0.024)), X, 0.018)


# ---- open truss of the hot stage; z = 0 is the upper edge of the hull

RIM = (2.63, 2.98)  # lower and upper edge of the rim


@part
def truss_bay(K):
    """Eighteen degrees of the truss: a pair of round struts with conical ends that rise from a black
    forked foot welded over the hull's edge, and the piece of rim above it, a channel that is open inwards
    with slanting ribs."""
    n = 22
    for s in (-1, 1):
        p, q = on(s * 1.1, 4.6, 0.05), on(s * 7.9, 4.45, RIM[0] + 0.02)
        length = np.linalg.norm(q - p)
        d = (q - p) / length
        K.mat("boPipe")
        turn(K, [(-0.06, 0.036), (0.02, 0.036), (0.21 * length, 0.099)], p, d, n)
        turn(K, [(0.868 * length, 0.099), (0.985 * length, 0.034), (length, 0.034)], p, d, n)
        turn(
            K,
            [
                (0.21 * length, 0.101),
                (0.213 * length, 0.110),
                (0.218 * length, 0.110),
                (0.221 * length, 0.105),
            ],
            p,
            d,
            n,
        )
        turn(
            K,
            [
                (0.862 * length, 0.105),
                (0.865 * length, 0.110),
                (0.870 * length, 0.110),
                (0.873 * length, 0.098),
            ],
            p,
            d,
            n,
        )
        K.mat("boSheet")
        turn(K, [(0.221 * length, 0.105), (0.862 * length, 0.105)], p, d, n)
        K.mat("steelD")
        turn(
            K,
            [(0.965 * length, 0.05), (0.972 * length, 0.056), (0.985 * length, 0.056), (0.99 * length, 0.05)],
            p,
            d,
            6,
        )
        rbox(K, q + V(0.0, 0, -0.012), (0.10, 0.10, 0.03), 0.004)
    # forked foot: back plate, raised ribs round a pocket, two tapering prongs down the hull
    K.mat("boBlack")
    x0 = R - 0.02
    back = [
        (-0.13, -0.33),
        (-0.145, -0.05),
        (-0.10, 0.045),
        (0.10, 0.045),
        (0.145, -0.05),
        (0.13, -0.33),
        (0.075, -0.31),
        (0.0, -0.285),
        (-0.075, -0.31),
    ]
    K.add([(x, y, z) for x in (x0, R + 0.025) for y, z in back], loops(2, 9) + caps(2, 9))

    def rib(pts, w, depth):
        """Bar along points (y, z) on the hull, w wide; depth = height at each point."""
        P = [V(0, *p) for p in pts]
        v = []
        for i, (p, e) in enumerate(zip(P, depth)):
            t = unit(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)])
            u = np.cross(X, t) * (w if np.isscalar(w) else w[i]) / 2
            v += [p + X * x0 - u, p + X * (R + e) - u * 0.8, p + X * (R + e) + u * 0.8, p + X * x0 + u]
        K.add(v, loops(len(P), 4) + caps(len(P), 4))

    for s in (-1, 1):
        rib(
            [
                (s * 0.095, 0.18),
                (s * 0.125, 0.04),
                (s * 0.135, -0.08),
                (s * 0.135, -0.33),
                (s * 0.135, -0.78),
                (s * 0.135, -0.84),
                (s * 0.135, -0.97),
            ],
            [0.03, 0.042, 0.046, 0.046, 0.042, 0.022, 0.018],
            [0.10, 0.10, 0.085, 0.075, 0.045, 0.035, 0.012],
        )
    rib([(-0.125, 0.02), (0.125, 0.02)], 0.045, [0.085, 0.085])
    rib([(-0.12, -0.27), (0.0, -0.25), (0.12, -0.27)], 0.045, [0.07, 0.07, 0.07])
    rbox(K, (R + 0.03, 0.0, -0.02), (0.05, 0.10, 0.045), 0.006)
    K.mat("zinc")
    for y in (-0.05, 0.0, 0.05):
        head(K, (R + 0.025, y, -0.10), X, 0.024)
    K.mat("steelD")
    for s in (-1, 1):  # welds along the prongs
        for q in (-1, 1):
            ridge(
                K,
                [(R + 0.001, s * 0.135 + q * 0.026, -0.34), (R + 0.001, s * 0.135 + q * 0.015, -0.96)],
                [X, X],
                0.014,
                0.008,
            )
    # rim
    lo, hi = RIM
    K.mat("stainless")
    sec = [
        (4.36, hi),
        (4.525, hi),
        (4.53, hi - 0.006),
        (4.53, lo + 0.006),
        (4.525, lo),
        (4.36, lo),
        (4.36, lo + 0.018),
    ]
    arc(K, [*sec, (4.514, lo + 0.018), (4.514, hi - 0.018), (4.36, hi - 0.018)], -9, 9, 10)
    for i in range(12):
        a, b = -9 + 1.5 * i, -9 + 1.5 * (i + 1)
        a, b = (a, b) if i % 2 else (b, a)
        r0, r1 = 4.375, 4.516
        w = 0.05
        v = [
            on(q + e, r, z)
            for q, z in ((a, lo + 0.016), (b, hi - 0.016))
            for r, e in ((r0, -w), (r1, -w), (r1, w), (r0, w))
        ]
        K.add(v, loops(2, 4) + caps(2, 4))
    K.mat("steelD")
    for z in (lo + 0.028, hi - 0.028):
        ridge(
            K,
            [on(-9 + 1.8 * i, 4.5305, z) for i in range(11)],
            [on(-9 + 1.8 * i, 1) for i in range(11)],
            0.008,
            0.003,
        )
    K.mat("zinc")
    for j, m in enumerate((5, 4, 4, 3, 2, 2)):  # triangle of bolts halfway between two pairs of struts
        for i in range(m):
            a = 0.34 * (i - (m - 1) / 2)
            head(K, on(a, 4.53, lo + 0.09 + 0.030 * j), on(a, 1), 0.019)
    for i in range(10):
        head(K, on(-2.4 + 0.53 * i, 4.445, lo), -Z, 0.022)
    for a in (-8.6, -7.2, 7.2, 8.6):
        for r in (4.41, 4.48):
            head(K, on(a, r, hi), Z, 0.024)
    K.mat("rubber")
    bent(K, [on(-9 + 1.8 * i, 4.40 - 0.006 * (i % 2), lo + 0.030) for i in range(11)], 0.010, 0.05, 6, 1)


DOME_R, DOME_H = 4.42, 2.5  # the forward dome: radius and height


def dome(a, t, off=0.0):
    """Point on the dome at azimuth a and angle t up its side (0 = edge, 90 = top), and the normal there."""
    c, s = math.cos(math.radians(t)), math.sin(math.radians(t))
    n = unit(V(c / DOME_R, 0, s / DOME_H))
    e = on(a, 1)
    n = e * n[0] + Z * n[2]
    return e * DOME_R * c + Z * DOME_H * s + n * off, n


@part
def dome_gore(K):
    """Eighteen degrees of the forward dome's outside: the seam between two gores, the ladder of short
    welds beside its upper part, and four rows of spot welds along the edge."""
    K.mat("boTint")
    ts = np.linspace(2, 79, 28)
    P = [dome(9, t, 0.0005) for t in ts]
    ridge(K, [p for p, _ in P], [n for _, n in P], 0.02, 0.006)
    hoop_z = [dome(-9 + 1.8 * i, 1.2, 0.001) for i in range(11)]
    ridge(K, [p for p, _ in hoop_z], [n for _, n in hoop_z], 0.022, 0.009)
    K.mat("steelD")

    def mark(a, t, w, h, off=0.004):
        p, n = dome(a, t, off)
        e = on(a + 90, 1)
        u = np.cross(n, e)
        K.add([p - e * w - u * h, p + e * w - u * h, p + e * w + u * h, p - e * w + u * h], [(0, 1, 2, 3)])

    for i in range(34):
        t = 40 + 1.05 * i
        r = DOME_R * math.cos(math.radians(t))
        for j in (-1, 0, 1):
            mark(9 + math.degrees((j + 0.5 * (i % 2) - 0.25) * 0.062 / r), t, 0.024, 0.008)
    K.mat("boSpot")
    for i in range(10):
        for t in (2.6, 4.2, 5.8, 7.6):
            mark(-8.1 + 1.8 * i, t, 0.008, 0.017)


@part
def edge_marks(K):
    """Eighteen degrees of the two rows of double dashes on the topmost ring, 0.07 and 0.93 m below its
    edge."""
    K.mat("boSpot")
    for z in (-0.07, -0.93):
        dashes(
            K,
            [(-7.2 + 3.6 * i + s * 0.55, z + q) for i in range(5) for s in (-1, 1) for q in (0, 0.022)],
            0.07,
            0.009,
        )


@part
def skirt_edge(K):
    """Eighteen degrees of the hull's lower edge (z = 0): a strip of short hinged clips, and in the middle
    the small arch over a hold-down socket."""
    K.mat("boPipe")
    arc(K, [(R - 0.006, 0.055), (R + 0.007, 0.055), (R + 0.007, 0.0), (R - 0.006, -0.004)], -9, 9, 10)
    K.mat("steel")
    for i in range(26):
        a = -9 + 18 * (i + 0.5) / 26
        if abs(a) < 1.9:
            continue
        K.frame((0, 0, 0), a)
        rbox(K, (R + 0.012, 0, 0.006 + 0.008 * (i % 2)), (0.018, 0.044, 0.030), 0.003)
        if i % 2:
            K.tube((R + 0.020, -0.03, -0.004), (R + 0.020, 0.03, -0.004), 0.006, 6)
        K.frame()
    K.mat("boPipe")
    arch = [
        on(1.8 * math.cos(t), R + 0.008, 0.075 * math.sin(t) - 0.006) for t in np.linspace(0, math.pi, 13)
    ]
    bent(K, arch, 0.011, 0.011, 6, 1)
    K.mat("black").add([p + X * 0.001 for p in arch], [tuple(range(13))])


@part
def riser(K):
    """One ring's length of the round pipe that runs up the hull from z = 0: pipe with weld collars, a
    half-round clamp on two feet, and beside it a pressed bracket with two dark pockets that carries the
    cables."""
    r, x, c = 0.085, R + 0.125, 1.0
    K.mat("boPipe")
    turn(K, [(0, r), (RING, r)], (x, 0, 0), Z, 20)
    for z in (0.05, 0.62, 1.42):
        turn(K, [(-0.012, r), (-0.012, r + 0.005), (0.012, r + 0.005), (0.012, r)], (x, 0, z), Z, 20)
    K.mat("steelD")
    turn(
        K,
        [(-0.055, r + 0.001), (-0.055, r + 0.009), (0.055, r + 0.009), (0.055, r + 0.001)],
        (x, 0, c),
        Z,
        20,
    )
    for s in (-1, 1):
        rbox(K, (R + 0.055, s * (r + 0.012), c), (0.13, 0.016, 0.11), 0.004)
        rbox(K, (R + 0.006, s * (r + 0.045), c), (0.018, 0.07, 0.13), 0.004)
    K.mat("zinc")
    for s in (-1, 1):
        for u in (-0.04, 0.04):
            head(K, (R + 0.015, s * (r + 0.05), c + u), X, 0.020)
        head(K, (x - 0.02, s * (r + 0.020), c), Y * s, 0.018)
    # cable bracket at +y: waisted block, pockets, two cables that run up through it
    y0, y1 = r + 0.07, r + 0.25
    K.mat("boSheet")
    rim = [(y0, c - 0.13), (y1, c - 0.16), (y1 - 0.055, c), (y1, c + 0.16), (y0, c + 0.13)]
    K.add([(q, y, z) for q in (R - 0.004, R + 0.10) for y, z in rim], loops(2, 5) + caps(2, 5))
    K.mat("black")
    for s in (-1, 1):
        p = [(y0 + 0.03, 0.022), (y1 - 0.065, 0.030), (y1 - 0.02, 0.135), (y0 + 0.03, 0.112)]
        K.add([(q, y, c + s * z) for q in (R + 0.098, R + 0.1015) for y, z in p], loops(2, 4) + caps(2, 4))
    K.mat("boSpot")
    for z in (c - 0.10, c, c + 0.10):
        plate(K, (R + 0.10, y0 + 0.012, z), Y * 0.005, Z * 0.010, X, 0.002)
    K.mat("rubber")
    for y, w in ((r + 0.105, 0.013), (r + 0.135, 0.010)):
        K.tube((R + 0.020, y, 0), (R + 0.020, y, RING), w, 8)
    K.mat("zinc")
    for z in (0.25, 0.55, 1.45, 1.70):
        rbox(K, (R + 0.018, r + 0.12, z), (0.044, 0.07, 0.022), 0.004)


@part
def riser_foot(K):
    """Lower end of the riser at z = 0: a bright ring, a black collar and a black pipe that parts into two
    hoses with thick cuffs; the hoses end in the two thin ring pipes, 1.00 and 1.26 m further down."""
    x = R + 0.125
    K.mat("tubing")
    turn(K, [(-0.03, 0.088), (-0.03, 0.100), (0.0, 0.094), (0.03, 0.086)], (x, 0, 0), Z, 24)
    K.mat("boBlack")
    collar = [(-0.105, 0.080), (-0.105, 0.102), (-0.098, 0.106), (-0.040, 0.106), (-0.032, 0.100)]
    turn(K, [*collar, (-0.032, 0.085)], (x, 0, 0), Z, 24)
    turn(K, [(-0.36, 0.060), (-0.32, 0.081), (-0.10, 0.081)], (x, 0, 0), Z, 20)
    K.mat("zinc")
    for i in range(8):
        t = math.pi * (i + 0.5) / 4
        head(K, (x + 0.106 * math.cos(t), 0.106 * math.sin(t), -0.070), (math.cos(t), math.sin(t), 0), 0.014)
    for s, drop in ((-1, 1.00), (1, 1.26)):
        a, b = V(x + 0.012, s * 0.095, -0.46), V(x + 0.02, s * (0.26 if s < 0 else 0.34), -drop + 0.26)
        d = unit(b - a)
        K.mat("boBlack")
        bent(K, [V(x, s * 0.012, -0.24), V(x, s * 0.03, -0.33), a, a + d * 0.05], 0.056, 0.10, 14, 5)
        cuff = [(-0.004, 0.056), (0.0, 0.066), (0.012, 0.068)]  # ribbed cuff with a groove at its end
        for i in range(6):
            u = 0.020 + 0.018 * i
            cuff += [(u, 0.064), (u + 0.004, 0.068), (u + 0.014, 0.068)]
        turn(
            K,
            [*cuff, (0.134, 0.058), (0.142, 0.058), (0.146, 0.062), (0.160, 0.062), (0.164, 0.05)],
            a,
            d,
            18,
        )
        K.mat("rubber")
        end = V(R + 0.15, b[1], -drop + 0.02)
        bent(K, [a + d * 0.15, b, end], 0.048, 0.14, 14, 7)
        K.mat("tubing")
        turn(K, [(-0.03, 0.060), (0.018, 0.060), (0.022, 0.050)], end + Z * 0.03, Z, 14)
        K.mat("boBlack")
        turn(K, [(0.0, 0.052), (0.0, 0.057), (0.07, 0.057), (0.074, 0.05)], end + Z * 0.056, Z, 14)
    K.mat("boOrange")  # two sleeved cables from the collar, down between the hoses
    front = x + 0.115
    for y, p in (
        (-0.045, [(front, -0.045, -0.06), (front + 0.02, -0.03, -0.17), (front, 0.02, -0.24)]),
        (0.06, [(front, 0.06, -0.06), (front + 0.02, 0.055, -0.15), (front, 0.02, -0.24)]),
    ):
        bent(
            K,
            [*p, (front - 0.02, -0.06 + y, -0.31), (x + 0.03, 0.02 + y * 0.4, -0.55), (x, y * 0.6, -0.86)],
            0.013,
            0.05,
            8,
            4,
        )
    K.mat("label")
    for z, w in ((-0.62, 0.05), (-0.74, 0.042)):
        rbox(K, (x + 0.022, 0.02, z), (0.036, w + 0.03, 0.018), 0.003)


@part
def qd_box(K, side=1):
    """The hull's half of the quick disconnect: a six-sided steel box whose flat face, 4.86 m from the
    hull's axis, holds one large coupling (its axis is the origin), two small ones below it and three latch
    pockets; a pipe leaves the bottom to the side given. The box is from photos; what is inside the
    couplings is a guess."""
    x0, x1 = R - 0.08, 4.86
    back = [(-0.20, 0.68), (0.20, 0.68), (0.60, -0.18), (0.38, -0.72), (-0.38, -0.72), (-0.60, -0.18)]
    front = [(-0.13, 0.52), (0.13, 0.52), (0.50, -0.14), (0.36, -0.46), (-0.36, -0.46), (-0.50, -0.14)]
    n = 6
    A, B = [V(x0, *p) for p in back], [V(x1 - 0.012, *p) for p in front]
    K.mat("boSheet").add([*A, *B], loops(2, n) + caps(2, n))
    K.mat("zinc")
    for i in range(n):  # screws along the folded edges of the sides
        a, b, c, d = A[i], A[(i + 1) % n], B[(i + 1) % n], B[i]
        m = (a + b + c + d) / 4
        q = unit(np.cross(b - a, d - a))
        q = q * (1 if q @ (m - V(R, 0, 0)) > 0 else -1)
        for e, f in ((a, d), (d, c), (c, b)):
            k = max(3, round(np.linalg.norm(f - e) / 0.09))
            heads(K, e + (m - e) * 0.10, f + (m - f) * 0.10, q, k, 0.013)
    K.mat("steel")
    c = sum(B) / n
    rim = [c + (b - c) * k + X * u for u, k in ((0, 1), (0.012, 1), (0.012, 0.94), (0.003, 0.94)) for b in B]
    K.add(rim, loops(4, n))
    face = X * (x1 - 0.012)
    # large coupling: bolted ring, seal, cone, poppet on its nut
    K.mat("steelD")
    ring = [(0, 0.205), (0.012, 0.205), (0.014, 0.20), (0.014, 0.18), (0.012, 0.172), (0.012, 0.160)]
    turn(K, [*ring, (-0.02, 0.140), (-0.034, 0.135), (-0.034, 0.001)], face + X * 0.036, X, 40)
    K.mat("tubing")
    turn(K, [(0.036, 0.168), (0.052, 0.168), (0.054, 0.163), (0.050, 0.158)], face, X, 40)
    turn(K, [(0.003, 0.112), (0.022, 0.108), (0.036, 0.080), (0.042, 0.030), (0.042, 0.001)], face, X, 32)
    K.mat("rubber")
    turn(K, [(0.003, 0.134), (0.014, 0.129), (0.014, 0.117), (0.003, 0.113)], face, X, 32)
    K.mat("steelD")
    turn(K, [(0.0, 0.212), (0.036, 0.206)], face, X, 40)
    K.mat("zinc")
    for i in range(16):
        t = math.pi * (i + 0.5) / 8
        head(K, face + V(0.050, 0.191 * math.cos(t), 0.191 * math.sin(t)), X, 0.018)
    turn(K, [(0.040, 0.016), (0.052, 0.016), (0.056, 0.012)], face, X, 6)
    for s in (-1, 1):  # small couplings
        p = face + V(0, s * 0.16, -0.28)
        K.mat("steelD")
        cup = [(0, 0.080), (0.012, 0.080), (0.014, 0.064), (0.040, 0.060), (0.043, 0.054), (0.043, 0.048)]
        turn(K, [*cup, (0.008, 0.044), (0.008, 0.001)], p, X, 24)
        K.mat("tubing")
        turn(K, [(0.009, 0.033), (0.024, 0.030), (0.032, 0.017), (0.032, 0.001)], p, X, 18)
        K.mat("zinc")
        for i in range(6):
            t = math.pi * i / 3
            head(K, p + V(0.012, 0.072 * math.cos(t), 0.072 * math.sin(t)), X, 0.011)
    for y, z in ((0, 0.42), (-0.42, -0.18), (0.42, -0.18)):  # latch pockets
        p = face + V(0, y, z)
        K.mat("black")
        rbox(K, p + X * 0.004, (0.014, 0.060, 0.070), 0.003)
        K.mat("steel")
        for s in (-1, 1):
            rbox(K, p + V(0.018, s * 0.038, 0), (0.045, 0.018, 0.090), 0.005)
        rbox(K, p + V(0.018, 0, 0.040), (0.045, 0.068, 0.014), 0.004)
        K.mat("tubing").tube(p + V(0.026, -0.052, -0.010), p + V(0.026, 0.052, -0.010), 0.009, 12)
        K.mat("zinc")
        for s in (-1, 1):
            head(K, p + V(0.026, s * 0.047, -0.010), Y * s, 0.016)
    K.mat("label")
    plate(K, face + V(0.001, -0.26, -0.40), Y * 0.05, Z * 0.022, X, 0.002)
    # crumpled foil round the bottom, the pipe that leaves it, a bracket
    rng = np.random.default_rng(2)
    v = []
    for u, q in ((0.0, 0.11), (0.03, 0.125), (0.06, 0.105), (0.09, 0.115), (0.12, 0.08)):
        for i in range(16):
            t = math.pi * i / 8
            k = q * (1 + 0.10 * rng.uniform(-1, 1))
            v.append((R + 0.16 + k * math.cos(t), k * 1.6 * math.sin(t), -0.58 - u))
    K.mat("boFoil").add(v, loops(5, 16) + caps(5, 16))
    K.mat("boPipe")
    x, z = R + 0.12, -0.80
    path = [on(side * a, r, z) for a, r in ((5.5, R + 0.13), (10, x), (14, x), (14.2, R - 0.03))]
    bent(K, [(x, side * 0.05, -0.64), (x, side * 0.05, z), *path], 0.044, 0.08, 14, 5)
    joint = [(-0.012, 0.044), (-0.012, 0.062), (0.012, 0.062), (0.012, 0.044)]
    turn(K, joint, on(side * 9, R + 0.124, z), on(side * 99, 1), 16)
    K.mat("steelD")
    for a in (7.0, 12.0):
        K.frame((0, 0, 0), side * a)
        rbox(K, (R + 0.05, 0, z), (0.11, 0.03, 0.05), 0.004)
        turn(K, [(-0.02, 0.045), (-0.02, 0.053), (0.02, 0.053), (0.02, 0.045)], (R + 0.125, 0, z), Y, 16)
        K.frame()


def slots(K, r, n, half, wide, off=0.0105):
    """n slot welds on a circle of radius r round the x axis, lying on a plate that follows the hull."""
    shape = ((-1, 0), (-0.7, -1), (0.7, -1), (1, 0), (0.7, 1), (-0.7, 1))
    for i in range(n):
        t = 2 * math.pi * (i + 0.5) / n
        c, s = math.cos(t), math.sin(t)
        P = [(r * c - s * half * a + c * wide * b, r * s + c * half * a + s * wide * b) for a, b in shape]
        K.add([(math.sqrt(R * R - y * y) + off, y, z) for y, z in P], [tuple(range(6))])


@part
def toothed_port(K, hole=0.29):
    """Large round port behind a closed black cover with a dense ring of bolts; round it two rows of slot
    welds and a doubler plate whose toothed edge is welded along every tooth, more slots above and below."""
    toothed(K, hole * 1.02, hole * 1.98, 34, [(hole * 1.38, 18, 0.04), (hole * 1.68, 24, 0.035)])
    K.mat("boTint")
    collar = [(-0.02, 1.22), (0.022, 1.22), (0.026, 1.20), (0.026, 0.98), (0.018, 0.97)]
    turn(K, [(x, hole * k) for x, k in collar], X * R, X, 44)
    K.mat("boBlack")
    turn(K, [(0.019, hole * 0.97), (0.030, hole * 0.6), (0.034, 0.001)], X * R, X, 44)
    K.mat("zinc")
    for i in range(44):
        t = math.pi * i / 22
        head(K, (R + 0.026, hole * 1.09 * math.cos(t), hole * 1.09 * math.sin(t)), X, 0.024)
    K.mat("boWeld")
    a = math.degrees(1 / R)
    spots = [
        (a * 0.10 * (i - (n - 1) / 2), s * hole * u)
        for s in (-1, 1)
        for u, n in ((2.10, 6), (2.26, 5), (2.42, 4))[: 1 if s > 0 else 3]
        for i in range(n)
    ]
    dashes(K, spots, 0.055, 0.016, 0.004)


@part
def exhaust_stub(K, side=1):
    """Short flaring pipe that leaves the hull below the stringers through a slotted plate and points down
    and to the side given: crumpled foil round its bend, two seams, open dark end."""
    vent_port.draw(K, 0.14, 1)
    b, c = V(R + 0.17, 0, -0.03), V(R + 0.30, side * 0.16, -0.80)
    d = unit(c - b)
    e = b + (c - b) * 0.12
    end = np.linalg.norm(c - e)
    K.mat("boPipe")
    bent(K, [V(R, 0, 0), b, b + (c - b) * 0.3], 0.115, 0.13, 20, 6)
    prof = [(0.12, 0.120), (end * 0.45, 0.145), (end * 0.46, 0.151), (end * 0.48, 0.151), (end * 0.49, 0.147)]
    turn(K, [*prof, (end * 0.93, 0.168), (end * 0.94, 0.176), (end, 0.178), (end, 0.168)], e, d, 26)
    K.mat("black")
    turn(K, [(end + 0.001, 0.169), (end + 0.0015, 0.001)], e, d, 26)
    rng = np.random.default_rng(6)
    _, p, q = K._fr(e, e + d)
    v = []
    for u, r in ((-0.10, 0.125), (-0.05, 0.142), (0.0, 0.132), (0.05, 0.142), (0.10, 0.130), (0.14, 0.127)):
        for i in range(18):
            t = math.pi * i / 9
            w = r * (1 + 0.05 * rng.uniform(-1, 1))
            v.append(e + d * u + (p * math.cos(t) + q * math.sin(t)) * w)
    K.mat("boFoil").add(v, loops(6, 18))
    K.mat("steelD").beam((R, 0, -0.32), b + (c - b) * 0.5 - X * 0.10, 0.03, 0.05)


def joint_strip(K, at, n):
    """Flat strip with two rows of screws over the joint at z = 0 of a chine's side."""
    K.mat("boSheet")
    ends = ((0, -0.065), (1, -0.065), (1, 0.065), (0, 0.065))
    K.hexa([at(u, z, o) for o in (-0.004, 0.022) for u, z in ends])
    K.mat("zinc")
    for z in (-0.042, 0.042):
        heads(K, at(0.04, z, 0.022), at(0.96, z, 0.022), n, 14, 0.014)


def slat(K, at, z0, z1, a, b):
    """One rib of a chine's end pieces, from u = 0.1 to a at its lower and b at its upper edge."""
    zs = ((0.045, 0.020), (0.12, 0.023), (0.30, 0.013), (0.50, 0.004), (0.52, 0.009), (0.94, 0.002))
    v = [at(0.085, z0, -0.002), at(0.10, z0, 0.0), at(a, z0, 0.0), at(a + 0.02, z0, -0.002)]
    for t, o in zs:
        z, e = z0 + (z1 - z0) * t, a + (b - a) * t
        v += [at(0.06, z, -0.002), at(0.12, z, o), at(e, z, o), at(e + 0.03, z, -0.002)]
    K.add(v, loops(len(zs) + 1, 4, False))


@part
def riser_head(K):
    """Upper end of a riser at z = 0: two more metres of pipe, a flanged joint, then an elbow into the hull
    through a plate; the cables beside it end in plugs on a small bracket."""
    r, x = 0.085, R + 0.125
    K.mat("boPipe")
    bent(K, [(x, 0, 0), (x, 0, 1.9), (R - 0.05, 0, 1.9)], r, 0.12, 20, 7)
    turn(
        K,
        [
            (-0.03, r),
            (-0.03, r + 0.022),
            (-0.004, r + 0.022),
            (0, r + 0.014),
            (0.004, r + 0.022),
            (0.03, r + 0.022),
            (0.03, r),
        ],
        (x, 0, 0.72),
        Z,
        24,
    )
    K.mat("zinc")
    for i in range(8):
        t = math.pi * i / 4
        head(K, (x + 0.096 * math.cos(t), 0.096 * math.sin(t), 0.75), Z, 0.014)
        head(K, (x + 0.096 * math.cos(t), 0.096 * math.sin(t), 0.69), -Z, 0.014)
    K.mat("steelD")
    band = [(-0.04, r + 0.001), (-0.04, r + 0.009), (0.04, r + 0.009), (0.04, r + 0.001)]
    turn(K, band, (x, 0, 1.3), Z, 20)
    rbox(K, (R + 0.02, 0, 1.3), (0.06, 0.12, 0.08), 0.004)
    K.mat("boSheet")
    rbox(K, (R + 0.002, 0, 1.9), (0.02, 0.36, 0.32), 0.004)
    turn(K, [(0.01, 0.115), (0.03, 0.11), (0.03, 0.088)], X * R + Z * 1.9, X, 24)
    K.mat("zinc")
    for y in (-0.16, 0.16):
        heads(K, (R + 0.012, y, 1.78), (R + 0.012, y, 2.02), X, 4, 0.016)
    K.mat("steelD")
    rbox(K, (R + 0.012, r + 0.12, 1.50), (0.03, 0.13, 0.10), 0.004)
    for y, w in ((r + 0.105, 0.013), (r + 0.135, 0.010)):
        K.mat("rubber")
        bent(
            K,
            [(R + 0.020, y, 0), (R + 0.020, y, 1.30), (R + 0.042, y, 1.36), (R + 0.042, y, 1.40)],
            w,
            0.04,
            8,
            4,
        )
        K.mat("tubing")
        turn(
            K,
            [(0, w), (0.004, w + 0.007), (0.03, w + 0.007), (0.034, w + 0.003), (0.06, w + 0.003)],
            (R + 0.042, y, 1.40),
            Z,
            8,
        )
    K.mat("rubber")
    bent(
        K,
        [(R + 0.042, r + 0.105, 1.45), (R + 0.045, r + 0.108, 1.66), (R - 0.02, r + 0.12, 1.70)],
        0.009,
        0.05,
        6,
        5,
    )


def toothed(K, r0, r1, teeth, rows):
    """Doubler plate on the hull round a hole of radius r0: its edge, about r1 from the middle, is cut to
    teeth and welded along every tooth. rows = (radius, how many, half length) of rings of slot welds."""
    n = 2 * teeth

    def ring(radius, off):
        out = []
        for i in range(n):
            t = 2 * math.pi * i / n
            y, z = radius(i) * math.cos(t), radius(i) * math.sin(t)
            out.append(V(math.sqrt(R * R - y * y) + off, y, z))
        return out

    edge = ring(lambda i: r1 - 0.035 if i % 2 else r1 + 0.035, 0.008)
    inner = [ring(lambda _i, q=q: r0 + (r1 - 0.05 - r0) * q, 0.008) for q in (0, 0.5, 1)]
    skirt = [p - X * 0.012 for p in edge]
    K.mat("boSheet").add([p for q in (*inner, edge, skirt) for p in q], loops(5, n))
    K.mat("boSpot")
    ridge(K, [p - X * 0.003 for p in [*edge, *edge[:2]]], [X] * (n + 2), 0.018, 0.009)
    for r, k, half in rows:
        slots(K, r, k, half, 0.010)


def plugs(K, spots, r, lift=0.003):
    """Round plug welds on the hull at (azimuth, height)."""
    K.mat("boSpot")
    for a, z in spots:
        t = [math.pi * i / 3 for i in range(6)]
        v = [on(a + math.degrees(r * math.cos(q) / R), R + lift, z + r * math.sin(q)) for q in t]
        K.add([*v, on(a, R + lift + 0.003, z)], [(i, (i + 1) % 6, 6) for i in range(6)])


@part
def skirt_bay(K):
    """Eighteen degrees of the bare skirt, from its lower edge at z = 0 to the first ring seam 1.27 m up:
    rows of large plug welds and columns of spot welds; the window in the middle."""
    spots = [(-8.55 + 0.9 * i, z) for i in range(20) for z in (0.10, 0.50, 0.60)]
    plugs(K, [(a, z) for a, z in spots if abs(a) > 1.9 or z > 0.55], 0.017)
    plugs(K, [(-8.4 + 1.2 * i + 0.3 * s, z) for i in range(15) for s in (-1, 1) for z in (1.14, 1.20)], 0.013)
    columns(K, 0.70, 1.08, -9, 9)
    skirt_window.draw(K)


@part
def heavy_seam(K):
    """What marks a ring seam (z = 0) with a frame behind it: a raised band and six rows of double spot
    welds."""
    K.mat("boTint")
    turn(K, [(-0.022, R), (-0.012, R + 0.012), (0.012, R + 0.012), (0.022, R)], (0, 0, 0), Z, SIDES)
    for z in (-0.30, -0.24, -0.12, 0.12, 0.24, 0.30):
        plugs(K, [(3.6 * i + s * 0.33, z) for i in range(100) for s in (-1, 1)], 0.0095)


@part
def black_mat(K, h=1.42):
    """Black mat on the lowest full ring between two chines, 4 m wide at its upper edge (z = 0)."""
    n, m = 28, 7
    rows = [(0, 25.9, R), *[(-h * i / m, 26 + 11 * i / m, R + 0.018) for i in range(m + 1)], (-h, 37.1, R)]
    v = [on(-half + 2 * half * i / n, r, z) for z, half, r in rows for i in range(n + 1)]
    K.mat("boMat").add(v, loops(m + 3, n + 1, False))
    for s in (-1, 1):
        side = [
            on(s * (26 + 11 * i / m), r, -h * i / m) for i in range(m + 1) for r in (R - 0.004, R + 0.018)
        ]
        K.add(side, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(m)])
        K.mat("boBlack")
        edge = [(26 - 0.25 + 11 * i / m, -h * i / m) for i in range(m + 1)]
        ridge(K, [on(s * a, R + 0.018, z) for a, z in edge], [on(s * a, 1) for a, _ in edge], 0.03, 0.004)
        K.mat("boMat")


@part
def slim_vessel(K, length=2.6):
    """Slim gas bottle in two saddles on the hull, z = 0 at its lower end: conical ends, bands of white
    foil, a valve and a tube at the bottom. After a sister booster; whether this one has it is a guess."""
    r, x = 0.19, R + 0.24
    ends = [(0.0, 0.03), (0.03, 0.05), (0.30, r)]
    K.mat("boPipe")
    turn(K, [*ends, *[(length - u, q) for u, q in ends[::-1]]], (x, 0, 0), Z, 28)

    def band(z, half, t):
        turn(K, [(-half, r + 0.001), (-half, r + t), (half, r + t), (half, r + 0.001)], (x, 0, z), Z, 28)

    K.mat("label")
    for i in range(6):
        band(0.42 + (length - 0.84) * i / 5, 0.045, 0.004)
    for z in (0.62, length - 0.62):
        K.mat("steelD")
        band(z, 0.03, 0.012)
        rbox(K, (R + 0.04, 0, z), (0.10, 0.24, 0.10), 0.008)
        pad(K, z, 0.40, 0.14)
        K.mat("zinc")
        for s in (-1, 1):
            rbox(K, (x, s * (r + 0.022), z), (0.05, 0.03, 0.05), 0.003)
            head(K, (x + 0.025, s * (r + 0.024), z), X, 0.02)
    K.mat("tubing")
    turn(K, [(0, 0.028), (0.03, 0.028), (0.035, 0.02), (0.10, 0.02)], (x, 0, 0), -Z, 6)
    path = [(x, 0, -0.08), (x, 0, -0.18), (R + 0.03, 0.10, -0.24), (R + 0.03, 0.10, -0.60)]
    bent(K, [*path, (R - 0.02, 0.10, -0.60)], 0.010, 0.05, 8, 4)
    turn(K, [(-0.02, 0.024), (0.012, 0.024)], (R + 0.004, 0.10, -0.60), X, 10)


@part
def cover_box(K, w=0.5, h=0.7, d=0.17):
    """Flat dark box on the hull with a screwed lid, cable glands and cables that run into the hull."""
    K.mat("boBlack")
    rbox(K, (R + d / 2 - 0.02, 0, 0), (d + 0.04, w, h), 0.02)
    K.mat("steelD")
    rbox(K, (R + d + 0.002, 0, 0), (0.014, w - 0.05, h - 0.05), 0.005)
    face = R + d + 0.009
    for s in (-1, 1):
        K.mat("steelD")
        bead(K, (face, s * w / 4, -h * 0.3), (face, s * w / 4, h * 0.3), X, 0.03, 0.006, 0.03)
        K.mat("zinc")
        y, z = s * (w / 2 - 0.045), h / 2 - 0.045
        heads(K, (face, y, -z), (face, y, z), X, max(2, round(h / 0.12)), 0.016)
        for z in (-h * 0.35, h * 0.35):
            rbox(K, (R + 0.004, s * (w / 2 + 0.03), z), (0.016, 0.07, 0.06), 0.003)
            head(K, (R + 0.012, s * (w / 2 + 0.04), z), X, 0.02)
        x, y = R + d * 0.5, s * w * 0.22
        turn(K, [(0, 0.022), (0.02, 0.022), (0.022, 0.016), (0.04, 0.016)], (x, y, -h / 2), -Z, 6)
        K.mat("rubber")
        path = [(x, y, -h / 2 - 0.03), (x, y, -h / 2 - 0.12), (R - 0.02, y, -h / 2 - 0.16)]
        bent(K, path, 0.010, 0.05, 8, 5)


@part
def rim_box(K):
    """Small camera housing on top of the rim: base plate, body with cooling ribs, hood over the lens,
    cable. z = 0 is the rim's top; it looks along x. A guess: photos show two small boxes there."""
    K.mat("steelD")
    rbox(K, (0, 0, 0.008), (0.18, 0.26, 0.016), 0.003)
    K.mat("boBlack")
    rbox(K, (-0.01, 0, 0.085), (0.14, 0.20, 0.13), 0.012)
    for i in range(6):
        rbox(K, (-0.01, -0.08 + 0.032 * i, 0.152), (0.12, 0.006, 0.014), 0.002)
    c = (0, 0, 0.085)
    turn(K, [(0.05, 0.045), (0.088, 0.045), (0.09, 0.042), (0.09, 0.036), (0.066, 0.034)], c, X, 20)
    K.mat("glass")
    turn(K, [(0.066, 0.034), (0.070, 0.02), (0.072, 0.001)], c, X, 16)
    K.mat("zinc")
    for s in (-1, 1):
        for x in (-0.07, 0.07):
            head(K, (x, s * 0.115, 0.016), Z, 0.02)
        for z in (0.04, 0.13):
            head(K, (0.06, s * 0.085, z), X, 0.012)
    K.mat("rubber")
    bent(K, [(-0.08, 0.04, 0.05), (-0.13, 0.04, 0.05), (-0.13, 0.04, -0.12)], 0.010, 0.03, 8, 4)


# ---- grid fins; x points along the fin, z = 0 is the middle of its depth

HALF_FIN = [(4.62, 0.5), (5.85, 1.85), (7.87, 1.85), (8.5, 1.1)]  # half its outline: radius, side
FIN = [(r, -s) for r, s in HALF_FIN] + HALF_FIN[::-1]
PITCH = 0.45  # between parallel webs
DEPTH, TOOTH = 0.38, 0.13  # depth of the webs, and what their points add below


def fin_edges():
    return zip(FIN, FIN[1:] + FIN[:1])


def inside(p, d):
    """Where the line from p along d enters and leaves the fin's outline: two distances, equal if it does
    not."""
    lo, hi = -99, 99
    for a, b in fin_edges():
        nx, ny = b[1] - a[1], a[0] - b[0]
        den = nx * d[0] + ny * d[1]
        num = nx * (a[0] - p[0]) + ny * (a[1] - p[1])
        if abs(den) < 1e-9:
            if num < 0:
                return 0, 0
        elif den > 0:
            hi = min(hi, num / den)
        else:
            lo = max(lo, num / den)
    return lo, hi


def covered(p, clear):
    """Is p inside the fin's outline, clear away from its edge?"""
    for a, b in fin_edges():
        nx, ny = b[1] - a[1], a[0] - b[0]
        if (nx * (a[0] - p[0]) + ny * (a[1] - p[1])) / math.hypot(nx, ny) < clear:
            return False
    return True


def web(K, p, q, cusps, thick, steps=6):
    """Upright web from p to q (radius, side): chamfered straight top edge, worn bright, and a lower edge
    ground sharp that runs in arches between points at the cusps (distances from p)."""
    p, q = V(*p, 0), V(*q, 0)
    length = np.linalg.norm(q - p)
    d = (q - p) / length
    n = V(-d[1], d[0], 0) * thick
    cut = [0.0, *[c for c in cusps if 0.03 < c < length - 0.03], length]
    stops = [
        (a + (b - a) * i / steps, TOOTH * abs(2 * i / steps - 1) ** 1.7)
        for a, b in zip(cut, cut[1:])
        for i in range(steps)
    ]
    v = []
    for u, drop in [*stops, (length, TOOTH)]:
        c, hi, lo = p + d * u, DEPTH / 2, -DEPTH / 2 - drop
        side = [(0.3, hi), (0.5, hi - 0.016), (0.5, lo + 0.03), (0.12, lo)]
        v += [c + n * s + Z * z for s, z in [*side, *[(-s, z) for s, z in side[::-1]]]]
    m = len(stops) + 1
    K.mat("boFin").add(v, loops(m, 8) + caps(m, 8))
    e = Z * (DEPTH / 2 + 0.0008)
    n = n * 0.3
    K.mat("boFinEdge").add([p + n + e, q + n + e, q - n + e, p - n + e], [(0, 1, 2, 3)])


@part
def grid_fin(K):
    """Grid fin of the third kind: deep frame, lattice at 45 degrees whose lower edges are arches that meet
    in points, welded nodes, root beam, and the arm that carries it on its shaft. The arm's shape is a
    guess."""
    for a, b in fin_edges():
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        teeth = max(1, round(length / PITCH))
        web(K, a, b, [length * i / teeth for i in range(1, teeth)], 0.09, 8)
        K.mat("boFin").tube(V(*a, -DEPTH / 2 - TOOTH), V(*a, DEPTH / 2 - 0.004), 0.06, 12)
    half = math.sqrt(0.5)
    for d in ((half, half), (half, -half)):
        for k in range(-8, 9):
            p = (6.6 - d[1] * k * PITCH, d[0] * k * PITCH)
            lo, hi = inside(p, d)
            if hi - lo > 0.15:
                ends = [(p[0] + d[0] * u, p[1] + d[1] * u) for u in (lo, hi)]
                web(K, *ends, [m * PITCH - lo for m in range(-12, 13)], 0.032)
    K.mat("boFin")
    for i in range(-8, 9):  # weld nodes where webs cross
        for j in range(-8, 9):
            a, b = 6.6 * half + i * PITCH, 6.6 * half - j * PITCH
            r, s = (a + b) * half, (a - b) * half
            if covered((r, s), 0.12):
                K.tube((r, s, -DEPTH / 2 - TOOTH + 0.012), (r, s, DEPTH / 2 - 0.014), 0.030, 8)
    # root beam, its cover strips and bolts
    rbox(K, (5.85, 0, 0), (0.16, 3.62, 0.40), 0.015)
    for z in (-1, 1):
        K.mat("boFin")
        rbox(K, (5.85, 0, z * 0.205), (0.11, 3.3, 0.02), 0.005)
        K.mat("steelD")
        heads(K, (5.85, -1.6, z * 0.215), (5.85, 1.6, z * 0.215), Z * z, 25, 0.026)
    # arm: two deep side plates, cover plates with openings, shaft and its bolted flange
    K.mat("boFin")
    for s in (-1, 1):
        plan = ((4.80, 0.27), (5.80, 0.56), (5.80, 0.64), (4.80, 0.35))
        K.hexa([(r, s * y, z) for z in (-0.19, 0.19) for r, y in plan])
        for z in (-0.15, 0.15):
            K.beam((4.86, s * 0.37, z), (5.76, s * 0.655, z), 0.04, 0.05)
    for z in (-0.17, 0.15):
        plan = ((4.82, -0.28), (5.80, -0.57), (5.80, 0.57), (4.82, 0.28))
        K.hexa([(r, y, q) for q in (z, z + 0.02) for r, y in plan])
    for z in (0.1705, -0.1705):
        for r, a, b in ((5.10, 0.10, 0.16), (5.45, 0.12, 0.26)):
            v = [(r + a * math.cos(t), b * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 25)]
            K.mat("black").add(v[:-1], [tuple(range(24))])
            K.mat("boFinEdge")
            bent(K, v, 0.010, 0.010, 6, 1)
    K.mat("boFin")
    shaft = [(4.40, 0.36), (4.70, 0.36), (4.72, 0.43), (4.80, 0.43), (4.82, 0.40), (4.86, 0.36), (4.90, 0.20)]
    turn(K, shaft, (0, 0, 0), X, 36)
    K.mat("steelD")
    for i in range(18):
        t = math.pi * i / 9
        head(K, (4.72, 0.395 * math.cos(t), 0.395 * math.sin(t)), -X, 0.034)
    K.mat("boFinEdge")
    eye = [(-0.008, 0.045), (0.008, 0.045), (0.008, 0.02), (-0.008, 0.02), (-0.008, 0.045)]
    for y in (-1.23, -1.17, 1.17, 1.23):  # lifting eyes on the root beam
        turn(K, eye, (5.85, y, 0.245), Y, 16)


@part
def fin_hub(K):
    """What the hull carries round a fin's shaft (the origin): darkened skin, doubler with a toothed edge
    and slot welds, a deep collar with bolts, and a bracket above. How dark the skin is, is a guess: it
    grows with use."""
    n, rings = 48, 9
    v, tone = [], []
    for j in range(rings):
        q = j / (rings - 1)
        for i in range(n):
            t = 2 * math.pi * i / n
            r = 0.72 + (0.60 + 0.08 * math.sin(3 * t) + 0.22 * max(0, -math.sin(t))) * q
            y, z = r * math.cos(t), r * math.sin(t)
            v.append((math.sqrt(R * R - y * y) + 0.0018, y, z))
            tone.append(min(1.0, 0.25 + 0.75 * q**0.8))
    K.mat("boScorch").add(v, loops(rings, n), tone)
    toothed(K, 0.70, 0.93, 60, [(0.80, 40, 0.028)])
    o = (0, 0, 0)
    K.mat("boBlack")
    collar = [
        (4.36, 0.75),
        (4.52, 0.75),
        (4.58, 0.70),
        (4.58, 0.64),
        (4.55, 0.62),
        (4.44, 0.60),
        (4.44, 0.30),
    ]
    turn(K, collar, o, X, 48)
    K.mat("steelD")
    turn(K, [(4.50, 0.46), (4.56, 0.46), (4.57, 0.44), (4.57, 0.37)], o, X, 40)
    K.mat("zinc")
    for m, r, x, w in ((32, 0.67, 4.58, 0.030), (16, 0.415, 4.57, 0.026)):
        for i in range(m):
            t = 2 * math.pi * (i + 0.5) / m
            head(K, (x, r * math.cos(t), r * math.sin(t)), X, w)
    K.mat("steel")  # bracket above the root
    rbox(K, (4.66, 0, 0.30), (0.12, 1.10, 0.22), 0.012)
    K.mat("steelD")
    for s in (-1, 1):
        rbox(K, (4.60, s * 0.50, 0.30), (0.26, 0.04, 0.28), 0.006)
        K.beam((4.50, s * 0.36, 0.52), (4.66, s * 0.36, 0.41), 0.03, 0.06)
    K.mat("zinc")
    for s in (-1, 1):
        heads(K, (4.72, s * 0.12, 0.30), (4.72, s * 0.44, 0.30), X, 4, 0.03)
    # marks of the frames behind the skin, and short zigzags below
    K.mat("boSpot")
    spots = [
        (s * (17.5 + 1.8 * i), z) for s in (-1, 1) for i in range(3) for z in np.arange(-0.85, 0.66, 0.11)
    ]
    dashes(K, spots, 0.05, 0.012, 0.004)
    for i in range(7):
        a = -10.5 + 3.5 * i
        zig = ((-0.5, 0), (-0.35, 0.10), (0, 0.02), (0.35, 0.10), (0.5, 0))
        ridge(K, [on(a + q, R + 0.002, -1.22 + z) for q, z in zig], [on(a, 1)] * 5, 0.014, 0.005)


# ---- underside round the engines; z = 0 is the bulkhead's face, x points to an outer engine


def tube_clip(K, p, r=0.018):
    """Clip that holds a tube of radius r whose middle is at p to the bulkhead above it."""
    p = V(*p)
    K.mat("zinc")
    rbox(K, (p[0], p[1], p[2] / 2 + 0.01), (0.028, 0.028, 0.02 - p[2]), 0.003)
    rbox(K, p, (0.034, 0.034, 2 * r + 0.012), 0.004)
    head(K, p - Z * (r + 0.006), -Z, 0.014)


def bolted_cover(K, p, r, bolts):
    """Round cover under the bulkhead: dark seal, flange with bolts, dished middle, two grips."""
    p = V(*p)
    K.mat("rust")
    turn(K, [(0, r + 0.014), (0.006, r + 0.014), (0.006, 0.5 * r)], p, -Z, 32)
    K.mat("steel")
    prof = [(0.006, r), (0.016, r), (0.018, r - 0.004), (0.018, r * 0.80), (0.012, r * 0.76)]
    turn(K, [*prof, (0.026, r * 0.40), (0.028, 0.001)], p, -Z, 32)
    K.mat("zinc")
    for i in range(bolts):
        t = 2 * math.pi * i / bolts
        head(K, p + V(r * 0.90 * math.cos(t), r * 0.90 * math.sin(t), -0.018), -Z, 0.018)
    K.mat("tubing")
    for s in (-1, 1):
        y = s * r * 0.45
        grip = [(-0.05, y, -0.01), (-0.05, y, -0.055), (0.05, y, -0.055), (0.05, y, -0.01)]
        bent(K, [p + V(*q) for q in grip], 0.006, 0.015, 6, 3)


def feed_flange(K, p, bolts=10):
    """Flange where an engine's methane line enters the bulkhead."""
    K.mat("boSheet")
    turn(K, [(0, 0.155), (0.012, 0.155), (0.014, 0.115), (0.034, 0.11), (0.036, 0.080)], p, -Z, 28)
    K.mat("zinc")
    for i in range(bolts):
        t = 2 * math.pi * i / bolts
        head(K, p + V(0.134 * math.cos(t), 0.134 * math.sin(t), -0.013), -Z, 0.018)


def joint(K, a, b, w=0.044):
    """Flat strip over a joint between two panels, from a to b."""
    s = unit(np.cross(Z, b - a)) * w / 2
    K.hexa([q + e + Z * z for z in (-0.006, 0.004) for q, e in ((a, -s), (b, -s), (b, s), (a, s))])


@part
def bulkhead_bay(K):
    """Eighteen degrees of the bulkhead's outer part: plate with panel joints, bolted round cover, flange
    of an outer engine's methane line, rivets and slot holes, raised heat-shield panels, hold-down socket,
    clipped tubes."""
    K.mat("steelD")
    arc(K, [(2.68, 0), (4.45, 0), (4.45, 0.02), (2.68, 0.02)], -9, 9, 8)
    taken = [
        (on(0, 3.08), 0.33),
        (on(0, 3.79), 0.19),
        (on(0, 4.34), 0.36),
        (on(9, 4.2), 0.14),
        (on(-9, 4.2), 0.14),
    ]
    bolted_cover(K, on(0, 3.08), 0.278, 20)
    feed_flange(K, on(0, 3.79))
    K.mat("boTint")
    a, b = on(9, 2.72), on(9, 4.05)
    joint(K, a, b)
    arc(K, [(3.395, -0.005), (3.435, -0.005), (3.435, 0.002), (3.395, 0.002)], -9, 9, 8)
    K.mat("zinc")
    heads(K, a - Z * 0.006, b - Z * 0.006, -Z, 16, 0.013)
    for s in (-1, 1):  # heat-shield panels between the engines
        K.mat("boBlack")
        plan = ((4.6, 3.55), (8.3, 3.50), (8.3, 3.98), (5.6, 4.0))
        K.hexa([on(s * q, r, z) for z in (-0.014, 0.0) for q, r in plan])
        K.mat("zinc")
        for q, r in ((5.0, 3.59), (7.9, 3.54), (7.9, 3.94), (5.95, 3.96)):
            head(K, on(s * q, r, -0.014), -Z, 0.018)
    for k in range(10, 17):  # rivets on rings, and slot holes near the edge
        r = 0.42 + 0.23 * k
        n = max(1, round(2 * math.pi * r / 20 / 0.24))
        for i in range(n):
            c = on(-9 + 18 * (i + 0.5 * (k % 2)) / n + 0.01, r)
            if any(np.linalg.norm(c - t) < clear for t, clear in taken):
                continue
            if r > 3.95:
                K.mat("black")
                rbox(K, c, (0.05, 0.022, 0.006), 0.001)
            else:
                K.mat("alu")
                head(K, c, -Z, 0.036, 0.3)
    p = on(9, 4.2)  # hold-down socket
    K.mat("taupe").beam(p - Z * 0.035, p, 0.18, 0.18, up=on(9, 1))
    K.mat("alu")
    turn(K, [(0.035, 0.078), (0.05, 0.075), (0.05, 0.05), (0.036, 0.045), (0.036, 0.001)], p, -Z, 20)
    K.mat("zinc")
    for i in range(4):
        q = math.radians(54 + 90 * i)
        head(K, p + V(0.102 * math.cos(q), 0.102 * math.sin(q), -0.035), -Z, 0.018)
    # tubes: one that weaves past the engines, a jumper from engine to engine, a cable
    z = -0.05
    K.mat("tubing")
    path = [(-9, 3.42), (-5.85, 3.42), (-4.05, 3.58), (4.05, 3.58), (5.85, 3.42), (9, 3.42)]
    bent(K, [on(q, r, z) for q, r in path], 0.018, 0.08, 8, 4)
    path = [(2.6, 3.95), (6, 3.95), (7.5, 3.8), (10.5, 3.8), (12, 3.95), (15.4, 3.95)]
    bent(K, [on(q, r, z - 0.012) for q, r in path], 0.014, 0.07, 8, 4)
    for q in (2.6, 15.4):
        turn(K, [(0, 0.024), (0.05, 0.024), (0.056, 0.016)], on(q, 3.95, z - 0.02), Z, 6)
    K.mat("rubber")
    bent(K, [on(-9 + 3 * i, 3.70 - 0.02 * (i % 2), z + 0.012) for i in range(7)], 0.009, 0.10, 6, 3)
    for q, r in ((-7.4, 3.42), (-2.2, 3.58), (2.2, 3.58), (7.4, 3.42), (9, 3.8)):
        tube_clip(K, on(q, r, z))


@part
def bulkhead_core(K):
    """Middle of the bulkhead inside 2.7 m, dark: panel joints, wells and feed flanges of the 13 engines
    that steer, round covers, rivets, and tubes that weave between the engines. x points to the middle fin."""
    o = V(0, 0, 0)
    K.mat("black")
    turn(K, [(0, 2.69), (0, 0.02)], o, Z, 80)
    engines = [(120 * i, 0.94) for i in range(3)] + [(18 + 36 * i, 2.57) for i in range(10)]
    taken = [(o, 0.30)]
    for a in (-126, -90, -18, 18, 90, 126):
        bolted_cover(K, on(a, 1.53), 0.278, 16)
        taken.append((on(a, 1.53), 0.33))
    for a, r in engines:
        p, pump = on(a, r), on(a, r - 0.55)
        taken += [(p, 0.40), (pump, 0.19)]
        K.mat("boTint")
        turn(K, [(0, 0.375), (0.012, 0.375), (0.014, 0.33)], p, -Z, 32)
        K.mat("zinc")
        for i in range(18):
            t = math.pi * i / 9
            head(K, p + V(0.355 * math.cos(t), 0.355 * math.sin(t), -0.013), -Z, 0.018)
        feed_flange(K, pump, 8)
    K.mat("boBlack")
    for a in range(0, 360, 36):
        joint(K, on(a, 1.15), on(a, 2.68))
    arc(K, [(2.04, -0.006), (2.08, -0.006), (2.08, 0.002), (2.04, 0.002)], 0, 360, 72)
    K.mat("alu")
    for k in range(10):
        r = 0.42 + 0.23 * k
        n = 20 * max(1, round(2 * math.pi * r / 20 / 0.24))
        for i in range(n):
            c = on(360 * (i + 0.5 * (k % 2)) / n, r)
            if all(np.linalg.norm(c - t) > clear for t, clear in taken):
                head(K, c, -Z, 0.034, 0.3)
    K.mat("boSheet")  # hub in the middle
    prof = [(0, 0.25), (0.045, 0.25), (0.05, 0.245), (0.05, 0.17), (0.09, 0.16), (0.10, 0.15), (0.10, 0.001)]
    turn(K, prof, o, -Z, 36)
    K.mat("zinc")
    for i in range(12):
        t = math.pi * i / 6
        head(K, (0.21 * math.cos(t), 0.21 * math.sin(t), -0.05), -Z, 0.026)
    turn(K, [(0.10, 0.05), (0.125, 0.05), (0.13, 0.04), (0.13, 0.001)], o, -Z, 6)
    z = -0.05
    path = []
    for i in range(10):
        weave = ((-0.45, 1.86), (0.45, 1.86), (0.65, 1.72), (1.35, 1.72))
        path += [on(18 + 36 * i + 18 * u, r, z) for u, r in weave]
    K.mat("tubing")
    bent(K, [*path, path[0]], 0.018, 0.08, 8, 4)
    for a in (36, 180, -36):
        run = [(a, 0.3), (a, 1.5), (a + 4, 1.72), (a, 2.0), (a, 2.9), (a - 1.5, 3.3)]
        K.mat("tubing")
        bent(K, [on(q, r, z - 0.03) for q, r in run], 0.020, 0.08, 8, 4)
        for r in (0.8, 2.2):
            tube_clip(K, on(a, r, z - 0.03), 0.02)
    for i in range(10):
        a = 36 * i + 3
        K.mat("boCopper")
        path = [(a, 1.86, z), (a, 2.12, z), (a + 2.5, 2.2, z), (a + 2.5, 2.42, z), (a + 2.5, 2.42, 0.01)]
        bent(K, [on(*p) for p in path], 0.010, 0.04, 6, 3)
        tube_clip(K, on(18 + 36 * i, 1.86, z))
        tube_clip(K, on(36 * i + 0.01, 1.72, z))


@part
def seam_chain(K):
    """Short piece of a ring seam closed with a chain of small diamond welds, 0.62 m long, z = 0 at the
    seam."""
    K.mat("boSheet")
    arc(K, [(R - 0.002, -0.052), (R + 0.007, -0.052), (R + 0.007, 0.052), (R - 0.002, 0.052)], -4.0, 4.0, 8)
    K.mat("steelD")
    for s in (-1, 1):
        pts = [(-3.8 + 0.38 * i, s * 0.022 + (0.018 if i % 2 else -0.018) * s) for i in range(21)]
        ridge(K, [on(a, R + 0.008, z) for a, z in pts], [on(a, 1) for a, _ in pts], 0.012, 0.005)


@part
def long_cover(K, length=4.6):
    """Slim cover over the cables beside the riser near its upper end, z = 0 at its lower end: half round, in
    short lengths with bands over the joints, a long pointed nose, a screwed flange, two rows of small dark
    vents. From ground-level photos of 2026; what it covers is not visible."""
    n, w, depth, nose = 12, 0.21, 0.20, 1.25
    body = length - nose

    def section(z, k, lift=0.0):
        out = [V(R - 0.01, -w * k - lift, z)]
        for i in range(n + 1):
            t = math.pi * i / n
            out.append(V(R + 0.02 * k + (depth * k + lift) * math.sin(t), -(w * k + lift) * math.cos(t), z))
        return [*out, V(R - 0.01, w * k + lift, z)]

    m = n + 3
    K.mat("boSheet")
    rows = [
        (0.0, 0.62),
        (0.03, 0.80),
        (0.10, 0.94),
        (0.20, 1.0),
        *[(z, 1.0) for z in np.linspace(0.45, body, 9)],
    ]
    rows += [
        (body + nose * u, k)
        for u, k in ((0.2, 0.92), (0.4, 0.78), (0.6, 0.58), (0.8, 0.34), (0.95, 0.13), (1.0, 0.03))
    ]
    v = [p for z, k in rows for p in section(z, k)]
    tone = [0.35 + 0.3 * ((j * 7) % 3) / 2 for j in range(len(rows)) for _ in range(m)]
    K.add(v, [*loops(len(rows), m, False), tuple(range(m))], tone)
    K.mat("boTint")
    for z in np.linspace(0.30, body, 11):  # bands over the joints
        v = [
            p
            for h, lift in ((-0.022, 0.0), (-0.020, 0.005), (0.020, 0.005), (0.022, 0.0))
            for p in section(z + h, 1.0, lift)
        ]
        K.add(v, loops(4, m, False))
    K.mat("label")
    v = [
        p
        for h, lift in ((-0.05, 0.001), (-0.05, 0.007), (0.05, 0.007), (0.05, 0.001))
        for p in section(body - 0.18, 1.0, lift)
    ]
    K.add(v, loops(4, m, False))
    for s in (-1, 1):
        K.mat("boSheet")
        rbox(K, (R + 0.003, s * (w + 0.028), 0.5 * body), (0.014, 0.075, body - 0.10), 0.003)
        K.mat("zinc")
        heads(K, (R + 0.010, s * (w + 0.042), 0.12), (R + 0.010, s * (w + 0.042), body - 0.12), X, 34, 0.013)
        K.mat("boBlack")
        t = math.radians(58)
        out = unit(V(math.sin(t) * w, s * math.cos(t) * depth, 0))
        for i in range(9):
            z = 1.2 + 0.085 * i
            turn(
                K,
                [(0, 0.016), (0.004, 0.016), (0.004, 0.001)],
                (R + 0.02 + depth * math.sin(t), s * w * math.cos(t), z),
                out,
                8,
            )
    K.mat("tubing")
    turn(K, [(0, 0.022), (0.03, 0.022), (0.034, 0.014), (0.07, 0.014)], (R + 0.09, 0, 0.002), -Z, 6)


@part
def fork_cover(K, box=0):
    """Plate over the pocket and between the prongs of a strut foot; with box=1 a light housing on it. Two or
    three of the twenty feet have one in photos of a sister booster; which of ours do is a guess."""
    K.mat("boBlack")
    v = [
        (x, y, z)
        for x in (R + 0.02, R + 0.088)
        for y, z in ((-0.125, 0.0), (-0.125, -0.70), (0.125, -0.70), (0.125, 0.0))
    ]
    K.hexa(v)
    K.mat("zinc")
    for s in (-1, 1):
        heads(K, (R + 0.088, s * 0.10, -0.06), (R + 0.088, s * 0.10, -0.64), X, 6, 0.018)
    if box:
        K.mat("label")
        rbox(K, (R + 0.115, -0.015, -0.36), (0.07, 0.13, 0.50), 0.012)
        K.mat("steelD")
        rbox(K, (R + 0.152, -0.015, -0.20), (0.008, 0.10, 0.10), 0.003)
        K.mat("rubber")
        bent(
            K,
            [(R + 0.12, -0.015, -0.61), (R + 0.12, -0.015, -0.69), (R - 0.01, 0.0, -0.76)],
            0.012,
            0.05,
            8,
            5,
        )


@part
def rim_lug(K):
    """Lifting lug on top of the rim, z = 0 there: upright plate with a hole on a bolted foot, two short rows
    of bolts on each side; on the rim's face the plate behind it with five holes."""
    r = 4.445
    K.mat("alu")
    v = [
        (r + x, y, z)
        for x in (-0.016, 0.016)
        for y, z in (
            (-0.12, 0.012),
            (0.12, 0.012),
            (0.075, 0.105),
            (0.035, 0.125),
            (-0.035, 0.125),
            (-0.075, 0.105),
        )
    ]
    K.add(v, loops(2, 6) + caps(2, 6))
    rbox(K, (r, 0, 0.008), (0.13, 0.32, 0.016), 0.004)
    K.mat("black")
    turn(K, [(-0.0168, 0.026), (0.0168, 0.026)], (r, 0, 0.078), X, 16)
    for s in (-1, 1):
        K.add(
            [
                (r + s * 0.0168, 0.026 * math.cos(t), 0.078 + 0.026 * math.sin(t))
                for t in np.arange(0, 6.2, math.pi / 8)
            ],
            [tuple(range(16))],
        )
    K.mat("zinc")
    for s in (-1, 1):
        for y in (0.13, 0.26, 0.31, 0.36):
            for x in (-0.045, 0.045):
                head(K, (r + x, s * y, 0.016 if y < 0.2 else 0.0), Z, 0.026)
    K.mat("steelD")
    face, mid = 4.531, -0.5 * (RIM[1] - RIM[0])
    ridge(
        K,
        [
            on(a, face, mid + z)
            for a, z in ((-2.6, -0.12), (2.6, -0.12), (2.6, 0.12), (-2.6, 0.12), (-2.6, -0.12), (2.6, -0.12))
        ],
        [X] * 6,
        0.008,
        0.004,
    )
    ridge(
        K, [on(a, face, mid + z) for a, z in ((-1.4, 0.10), (0, 0.055), (1.4, 0.10))], [X] * 3, 0.008, 0.004
    )
    K.mat("black")
    for a, z in ((0, -0.01), (-0.45, -0.045), (0.45, -0.045), (-0.8, -0.085), (0.8, -0.085)):
        turn(K, [(0, 0.017), (0.003, 0.017), (0.003, 0.001)], on(a, face - 0.001, mid + z), X, 10)


@part
def rim_tube(K):
    """Thin line on the outside of the rim, z = 0 at the rim's top: elbow down at one end, a bright valve body
    in the middle, two clips. From photos of a sister booster."""
    r, z = 4.565, -0.26
    K.mat("tubing")
    bent(
        K,
        [
            on(-6.2, r - 0.02, -0.40),
            on(-6.2, r, z),
            *[on(a, r, z) for a in (-4, -2, 0, 2, 4)],
            on(4.6, 4.50, z),
        ],
        0.016,
        0.05,
        10,
        5,
    )
    d = on(92.4, 1)
    turn(
        K,
        [
            (-0.13, 0.018),
            (-0.12, 0.030),
            (-0.03, 0.030),
            (-0.026, 0.024),
            (0.02, 0.024),
            (0.024, 0.030),
            (0.10, 0.030),
            (0.11, 0.018),
        ],
        on(2.4, r, z),
        d,
        14,
    )
    turn(K, [(-0.18, 0.024), (-0.155, 0.024)], on(2.4, r, z), d, 6)
    turn(K, [(0.125, 0.024), (0.15, 0.024)], on(2.4, r, z), d, 6)
    K.mat("steelD")
    for a in (-4.6, -0.9):
        rbox(K, tuple(on(a, 4.545, z)), (0.04, 0.03, 0.055), 0.004)
        head(K, on(a, 4.565, z + 0.034), X, 0.014)


@part
def cable_coil(K, left=1):
    """Spare cable hung in a coil on the lowest ring pipe with two straps, its plug tied to it; the other end
    runs along the pipe. Such coils are in a photo of a sister booster; where ours hang is a guess."""
    z, r, tube = LOW_PIPES[0]
    x = r + 0.012
    zc = z - tube - 0.075
    for k, (m, w) in enumerate((("grey", 0.009), ("rubber", 0.008), ("grey", 0.009), ("rubber", 0.007))):
        K.mat(m)
        a, b, o = 0.150 + 0.010 * (k % 3), 0.074 + 0.006 * ((k * 2) % 3), 0.017 * (k - 1.5)
        turns = [2 * math.pi * i / 20 for i in range(21)]
        path = [(x + o + 0.004 * math.sin(3 * t + k), a * math.cos(t), zc + b * math.sin(t)) for t in turns]
        bent(K, path, w, 0.05, 7, 2)
    K.mat("grey")
    tail = [(x + 0.02, left * 0.14, zc + 0.03), (r + 0.04, left * 0.21, z - tube + 0.01)]
    tail += [on(left * q, r + tube + 0.008, z + 0.012 * (i % 2)) for i, q in enumerate((3.6, 5.0, 6.4))]
    bent(
        K,
        [*tail, on(left * 7.2, r + 0.02, z + tube + 0.012), on(left * 7.6, R - 0.01, z + tube + 0.05)],
        0.009,
        0.05,
        7,
        3,
    )
    for y in (-0.085, 0.085):  # straps round pipe and coil, with a buckle
        K.mat("boBlack")
        loop = [
            (tube + 0.004) * V(math.cos(t), 0, math.sin(t)) + V(r, y, z)
            for t in np.radians(np.arange(-20, 201, 20))
        ]
        low = [
            V(r - tube - 0.002, y, zc - 0.02),
            V(r - 0.03, y, zc - 0.095),
            V(r + 0.04, y, zc - 0.095),
            V(r + tube + 0.002, y, zc - 0.02),
        ]
        ring = [*loop, *low]
        n = len(ring)
        K.add(
            [p + Y * s * 0.014 for p in ring for s in (-1, 1)],
            [(2 * i, 2 * i + 1, (2 * i + 3) % (2 * n), (2 * i + 2) % (2 * n)) for i in range(n)],
        )
        K.mat("zinc")
        rbox(K, (r + tube + 0.006, y, z - 0.03), (0.010, 0.040, 0.034), 0.003)
    p = V(x + 0.045, -left * 0.10, zc - 0.045)  # plug
    K.mat("tubing")
    turn(
        K,
        [(0, 0.010), (0.004, 0.018), (0.030, 0.018), (0.033, 0.014), (0.055, 0.014), (0.057, 0.001)],
        p,
        (0.2, left, 0.15),
        12,
    )
    K.mat("label")
    rbox(K, (x + 0.05, left * 0.03, zc + 0.070), (0.003, 0.055, 0.032), 0.001)


@part
def hoop_union(K):
    """Joints in the two thin ring pipes: a union of two hexagons and a collar on the lower, a tee with a
    closed stub and a thin sensor line on the upper. Their look is a guess."""
    (z0, r0, t0), (z1, r1, t1) = HIGH_PIPES
    K.mat("steelD")
    prof = [(-0.075, t0), (-0.075, 0.056), (-0.040, 0.060), (-0.036, 0.066), (-0.012, 0.066), (-0.010, 0.058)]
    turn(
        K,
        [*prof, (0.010, 0.058), (0.012, 0.066), (0.036, 0.066), (0.040, 0.060), (0.075, 0.056), (0.075, t0)],
        (r0, 0, z0),
        Y,
        6,
    )
    K.mat("tubing")
    turn(K, [(-0.010, 0.0665), (0.010, 0.0665)], (r0, 0, z0), Y, 18)
    K.mat("boPipe")
    for s in (-1, 1):
        turn(
            K,
            [(-0.012, t1), (-0.008, t1 + 0.007), (0.008, t1 + 0.007), (0.012, t1)],
            (r1, s * 0.085, z1),
            Y,
            16,
        )
    turn(K, [(0.03, 0.036), (0.085, 0.036), (0.087, 0.048), (0.100, 0.048)], (r1, 0, z1), Z, 16)
    K.mat("alu")
    turn(K, [(0.102, 0.048), (0.114, 0.048), (0.116, 0.044), (0.116, 0.001)], (r1, 0, z1), Z, 16)
    studs(K, (r1, 0, z1 + 0.116), Z, 0.036, 6, 0.008, 0.012)
    K.mat("tubing")
    turn(K, [(0.116, 0.010), (0.136, 0.010), (0.138, 0.006)], (r1, 0, z1), Z, 6)
    line = [(r1, 0, z1 + 0.135), (r1, 0, z1 + 0.19), (r1, 0.10, z1 + 0.19), (R + 0.012, 0.10, z1 + 0.19)]
    bent(K, [*line, (R + 0.012, 0.10, z1 + 0.33), (R - 0.01, 0.10, z1 + 0.35)], 0.005, 0.02, 6, 3)


@part
def wire_box(K, plugs=4):
    """Wiring box on the hull above the thin ring pipes: base with four feet, screwed lid with a small plate,
    a row of plugs below from which cables run down to the harness between the pipes. A guess."""
    w, h, d = 0.10 + 0.055 * plugs, 0.24, 0.085
    K.mat("steelD")
    rbox(K, (R + 0.006, 0, 0), (0.020, w + 0.02, h + 0.02), 0.004)
    for s in (-1, 1):
        for u in (-1, 1):
            rbox(K, (R + 0.006, s * (w / 2 + 0.03), u * (h / 2 - 0.035)), (0.012, 0.06, 0.045), 0.003)
    K.mat("grey")
    rbox(K, (R + d / 2, 0, 0), (d, w, h), 0.012)
    rbox(K, (R + d + 0.004, 0, 0), (0.012, w - 0.02, h - 0.02), 0.004)
    face = R + d + 0.010
    K.mat("zinc")
    for s in (-1, 1):
        heads(
            K,
            (face, s * (w / 2 - 0.026), -h / 2 + 0.026),
            (face, s * (w / 2 - 0.026), h / 2 - 0.026),
            X,
            3,
            0.014,
        )
        for u in (-1, 1):
            head(K, (R + 0.012, s * (w / 2 + 0.04), u * (h / 2 - 0.035)), X, 0.018)
    K.mat("label")
    rbox(K, (face + 0.001, -0.02, 0.045), (0.004, 0.08, 0.045), 0.001)
    K.mat("steelD")
    rbox(K, (face + 0.004, w / 2 - 0.02, -0.02), (0.012, 0.020, 0.05), 0.003)
    for i in range(plugs):
        y = 0.055 * (i - (plugs - 1) / 2)
        K.mat("tubing")
        turn(
            K,
            [
                (0, 0.021),
                (0.008, 0.021),
                (0.010, 0.016),
                (0.028, 0.016),
                (0.031, 0.019),
                (0.055, 0.019),
                (0.060, 0.011),
                (0.08, 0.009),
            ],
            (R + 0.045, y, -h / 2),
            -Z,
            12,
        )
        K.mat("rubber" if i % 2 else "boOrange" if i == 0 else "grey")
        q = 0.5 * y + 0.02 * (i % 2)
        path = [(R + 0.045, y, -h / 2 - 0.07), (R + 0.045, y, -h / 2 - 0.13), (R + 0.022, q, -h / 2 - 0.20)]
        bent(
            K,
            [*path, (R + 0.022, q, -0.60), (R + 0.030, q + (0.16 if i % 2 else -0.16), -0.66)],
            0.008,
            0.04,
            7,
            4,
        )
    K.mat("zinc")
    rbox(K, (R + 0.020, 0.0, -0.40), (0.044, 0.06 + 0.028 * plugs, 0.022), 0.003)
