"""The propellant pump farm east of the building: two pump rows, pipes, heat exchangers and storage tanks.

Sources, in order of trust:
- target video, frames 1, 150 and 300 (12 Dec 2026): row direction, spacing, lamp posts, frosted units
- RGV flyover "Production Ramping QUICK!!" (youtube.com/watch?v=Rt7zBN98VUQ):
  1230 s and 1243 s show 30 Nov 2026, 1250 s shows 7 Dec 2026
- NOAA aerial, early 2026: plan position of the rows, vessels, valve skids, tall tanks and storage tanks
- aerial photos of 7 and 13 December 2026, cameras solved from tanks and motors: finned towers, storage tanks,
  east yard, racks along the tanks, shed, road wall
- ground pictures of 5 November 2026: raised slab, heights along the road, shape of towers, racks and walls
- RGV flyovers of 17, 18 and 25 Nov 2026 (wQ3-ZPiHuYA 1022 s, krYBoA7eAMc 777 s, 1vtpp_c4-l0 907 and 1020 s):
  storage tanks that still stand, their north ends, the rack along them
- late 2026 aerial photos from the north, the east and the south-west, three cameras solved together:
  exchanger groups, racks, pipe routes and heights, tall white tanks, vaporisers, discharge headers, shed.
  Parts seen from two sides fit within about 0.1 m near the middle of the farm and 0.3 m at its east end.
Guessed: pipe routes below about 2.5 m, rack levels under 6.2 m, where branches join hidden pipes, heights on
the north rack more than 84 m east of the first pump, pipe supports, insides of the valve skids, the south
ends of the vaporiser manifolds, and what the heater tower and the white cabinets are for.
The camera of the 1230 s still was solved together with the other two; repeated parts agree within about
3 px in a 2912 px wide frame.

30 Nov: the nitrogen supply pipe of the booster heat exchanger was out and its exhaust manifold in pieces.
7 Dec: everything was back, with four new capped flanges on the manifold. That state is modelled here."""

import math

import numpy as np

from kit import COL, Kit, V, unit
from pad1 import height as ground

PAD = 1.3  # top of the concrete pad
Z_HIGH, Z_LOW = 6.3, 4.2  # discharge (south) deck and suction (north) deck
Z_SUCTION, Z_DISCHARGE = 5.12, 7.1  # pipe centres
NORTH, SOUTH = (106.7, 150.8), (109.0, 117.7)  # motor of the west-most unit of each pump row
YAW = 11.9  # south row, storage tanks and racks all share this direction
# Parts given in site coordinates were measured with SOUTH at (109.74, 121.21) and YAW 13.86. The NOAA aerial,
# fitted to the video on the Pad 2 farm, turns the whole pump farm by 2 degrees (+-0.4): K.frame(*PLAN).
PLAN = (-4.82, 0.31, 0), -1.96
COLOURS = {
    "tankseam": (0.74, 0.74, 0.73),  # thin weld lines in white paint
    # paint of the storage tanks: sunlit sides in the aerial of 13 December 2026, against the white ones
    "ivory": (0.88, 0.83, 0.77),  # first three
    "beige": (0.86, 0.79, 0.70),  # next five, and the banded pair
    "linen": (0.83, 0.74, 0.63),  # next four
    "fins": (0.44, 0.44, 0.41),  # weathered aluminium fins of the vaporisers
    # northern exchanger group, late 2026 aerial photo: sunlit cladding and heater panels against the pad
    "cladding": (0.62, 0.59, 0.54),
    "buffpanel": (0.52, 0.45, 0.37),
    "shelltan": (0.57, 0.51, 0.44),  # brown exchanger shells
    "bareline": (0.44, 0.41, 0.37),  # dull stainless of the pump stands and the lines beside them
    "flangegrey": (0.53, 0.53, 0.52),
    "shedgrey": (0.45, 0.44, 0.43),
    "unitgrey": (0.56, 0.56, 0.55),
    "weathered": (0.62, 0.58, 0.53),  # bare stainless headers, paler than "taupe"
}
COL.update(COLOURS)


def flange(K, p, q, r, n=14):
    """Bolted flange pair where a pipe of radius r crosses from p to q (two points close together)."""
    p, q = V(*p), V(*q)
    for a, b in ((0, 0.42), (0.58, 1)):
        K.tube(p + (q - p) * a, p + (q - p) * b, r * 1.5, n)
    K.bolts((p + q) / 2, q - p, r * 1.3, max(8, 2 * round(r * 20)), np.linalg.norm(q - p) / 2 + 0.03)


def blind(K, p, d, r):
    """Capped pipe end at p; d points out of the pipe."""
    p, d = V(*p), unit(V(*d))
    K.tube(p - d * 0.16, p, r * 1.45, 16)
    K.tube(p + d * 0.02, p + d * 0.14, r * 1.45, 16)
    K.bolts(p, d, r * 1.27, max(8, 2 * round(r * 20)), 0.18)


def swept(K, pts, r, bend, n=14, steps=6):
    """Round pipe along a polyline whose corners are true circular elbows of centre-line radius bend."""
    P = [V(*p) for p in pts]
    line = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, w = unit(b - a), unit(c - b)
        turn = math.acos(max(-1.0, min(1.0, float(u @ w))))
        if turn < 0.02:
            continue
        half = math.tan(turn / 2)
        cut = min(bend * half, 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b))
        side = unit(w - u * (u @ w))
        for i in range(steps + 1):
            t = turn * i / steps
            line.append(b - u * cut + (u * math.sin(t) + side * (1 - math.cos(t))) * cut / half)
    line.append(P[-1])
    v, f, a = [], [], None
    for i, p in enumerate(line):
        t = unit(line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)])
        a = K._fr(p, p + t)[1] if a is None else unit(a - t * (a @ t))
        b = np.cross(t, a)
        v += [p + (a * math.cos(w) + b * math.sin(w)) * r for w in np.linspace(0, 2 * math.pi, n, False)]
    for j in range(len(line) - 1):
        for i in range(n):
            k = (i + 1) % n
            f.append((j * n + i, j * n + k, (j + 1) * n + k, (j + 1) * n + i))
    K.add(v, [*f, tuple(range(n - 1, -1, -1)), tuple((len(line) - 1) * n + i for i in range(n))])


def sector(K, c, r, z0, z1, a0, a1, t=0.02, n=4):
    """Piece of an upright round wall about c = (x, y), from angle a0 to a1 (degrees), t thick inwards."""
    v, f = [], []
    for a in np.radians(np.linspace(a0, a1, n + 1)):
        for q, z in ((r, z0), (r, z1), (r - t, z1), (r - t, z0)):
            v.append((c[0] + q * math.cos(a), c[1] + q * math.sin(a), z))
    for i in range(n):
        f += [(4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k, 4 * i + k) for k in range(4)]
    K.add(v, [*f, (0, 1, 2, 3), (4 * n + 3, 4 * n + 2, 4 * n + 1, 4 * n)])


def side_box(K, c, a, dist, z, size):
    """Upright box on the side of a round body: a = compass angle in degrees, size = across, outwards, up."""
    o = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
    p, h = V(*c, z) + o * dist, V(0, 0, size[2] / 2)
    K.beam(p - h, p + h, size[0], size[1], up=o)


def actuator(K, a, e, ra, length, foot):
    """Red valve drive at a: plain cylinder along e, ribbed spring drum behind it, steel stand down to foot.

    Shapes and proportions: ground picture of June 2025; they still look like this on 30 November."""
    s, up = V(-e[1], e[0], 0), V(0, 0, 1)
    K.mat("steel").tube(V(a[0], a[1], foot), a - up * (ra + 0.3), 0.09, 12)
    for w in (ra + 0.3, ra + 0.12):
        K.beam(a - up * (w + 0.02), a - up * (w - 0.02), 0.4, 0.34)
    for i in (-0.13, 0.13):
        K.beam(a + s * i - up * (ra + 0.3), a + s * i - up * (ra + 0.1), 0.05, 0.28)
    K.tube(a - up * (ra + 0.1), a - up * ra * 0.6, 0.13, 12)
    K.tube(a + up * ra * 0.7, a + up * (ra + 0.1), 0.07, 10)
    K.mat("red").beam(a - e * 0.14, a + e * 0.24, ra * 1.25, ra * 1.45)
    K.tube(a + e * 0.22, a + e * length, ra, 18)
    K.beam(a + e * length + s * ra * 0.5, a + e * length - s * ra * 0.5, 0.045, 0.05)
    K.beam(a + e * length * 0.62 + up * ra * 0.9, a + e * length * 0.62 + up * (ra + 0.08), 0.02, 0.07)
    R, long = ra * 1.38, ra * 3.1
    near, far = a - e * 0.14, a - e * (0.14 + long)
    prof = [(0, R * 1.1), (0.06, R * 1.1), (0.06, R), (0.92, R), (0.92, R * 1.1), (1, R * 1.1)]
    K.lathe(near, far, prof, 18)
    for t in np.linspace(0, 2 * math.pi, 10, False):
        o = (s * math.cos(t) + up * math.sin(t)) * R * 1.03
        K.beam(near + o, far + o, 0.03, 0.03, up=o)
    # solenoid valve and its tubing on the side of the housing
    K.mat("steel").cbox(a + s * ra * 0.95 + up * 0.02, (0.13, 0.13, 0.17))
    for lift, back in ((0.55, 0.55), (-0.35, 0.8)):
        p, q = a + s * ra * 1.05 + up * ra * lift, e * (0.14 + long * back)
        K.pipe([p, p + s * 0.14, p + s * 0.14 - q, p - q], 0.012, 6)


def actuated_valve(K, c, d, r, length=2.3, ra=0.2, side=0.42, up=0.5, back=False):
    """Butterfly valve at c on a pipe along d; its red pneumatic drive lies beside or above the pipe."""
    c, d = V(*c), unit(V(*d))
    s = V(d[1], -d[0], 0)
    K.mat("flangegrey").tube(c - d * 0.2, c + d * 0.2, r * 1.3, 18)
    for t in (-0.27, 0.27):
        K.tube(c + d * (t - 0.05), c + d * (t + 0.05), r * 1.6, 20)
        K.bolts(c + d * t, d, r * 1.42, max(8, 2 * round(r * 24)), 0.07)
    a = c + s * side + V(0, 0, up)
    foot = c[2] + r * 1.2
    if side > 0.2:  # the drive hangs beside the pipe: short arm from the valve's neck
        foot = a[2] - ra - 0.32
        K.mat("steelD").tube(c + V(0, 0, r), c + V(0, 0, max(up - ra - 0.28, r + 0.1)), 0.08, 12)
        K.beam(c + V(0, 0, up - ra - 0.3), a - V(0, 0, ra + 0.3), 0.3, 0.05)
    actuator(K, a, d if back else -d, ra, length - 0.14 - ra * 3.1, min(foot, a[2] - ra - 0.31))


def jacketed(K, pts, r, pitch=1.35, body="black"):
    """Cold pipe in a black jacket with bright clamp bands, or in a brown one with dark bands."""
    K.mat(body).pipe(pts, r, 14)
    K.mat("steel" if body == "black" else "dark")
    for a, b in zip(pts, pts[1:]):
        a, b = V(*a), V(*b)
        length = np.linalg.norm(b - a)
        d = (b - a) / length
        for t in np.arange(0.7, length - 0.4, pitch):
            K.lathe(a + d * (t - 0.09), a + d * (t + 0.09), [(0, r * 1.07), (1, r * 1.07)], 14, False)


def deck(K, x0, x1, y0, y1, z, depth=0.4, holes=(), middle=None):
    """Steel deck of ribbed planks along x on a frame of beams; no supports.

    The ribs show in the sun in the 30 November still, about 7 cm apart; drawn twice as wide here.
    holes: openings (x from, x to, y from, y to); middle: place of the middle beam."""
    K.mat("steelD")
    m = max(1, round((y1 - y0) / 0.3))
    w = (y1 - y0) / m
    for i in range(m):
        y = y0 + (i + 0.5) * w
        ends = [x0, *sorted(q for a, b, c, d in holes if c < y < d for q in (a, b)), x1]
        for a, b in zip(ends[::2], ends[1::2]):
            K.box((a, y - w / 2 + 0.01, z - 0.06), (b, y + w / 2 - 0.01, z - 0.02))
            for e in (-w / 4, w / 4):
                K.box((a, y + e - 0.035, z - 0.02), (b, y + e + 0.035, z))
    K.mat("black")
    mid = z - 0.06 - depth / 2
    for y in (y0 + 0.1, middle or (y0 + y1) / 2, y1 - 0.1):
        K.ibeam((x0, y, mid), (x1, y, mid), 0.2, depth)
    for x in np.linspace(x0 + 0.1, x1 - 0.1, max(2, round((x1 - x0) / 4) + 1)):
        K.ibeam((x, y0, mid), (x, y1, mid), 0.2, depth)


def cross(K, a, b, z0, z1, w=0.12):
    """X brace between two upright legs standing at a and b."""
    K.beam((*a, z0), (*b, z1), w)
    K.beam((*b, z0), (*a, z1), w)


def big_motor(K, x, z0, z1, light):
    """Upright motor of the north row on its open lantern, 1.6 m wide.

    Ground picture of June 2025 (nearest unit, 144 px per metre): seam, band of holes, air intake, boxes and
    their angles, conduit, lantern with four windows. The top is seen in the 30 November still."""
    c, r, up = (x, 0), 0.8, V(0, 0, 1)
    K.mat("grey" if light else "steelD")
    seam, sill, head = z1 - 1.0, z0 + 0.42, z0 + 1.5
    K.lathe((x, 0, z0), (x, 0, sill), [(0, 0.62), (0.12, r), (1, r)], 32)
    sector(K, c, r, sill, head, 130, 442, 0.06, 26)
    K.tube((x, 0, head), (x, 0, seam), r, 32)
    K.tube((x, 0, seam), (x, 0, z1 - 0.36), r - 0.02, 32)
    K.tube((x, 0, z1 - 0.1), (x, 0, z1), r, 32)
    # air intake: flat back wall and its two cheeks
    u, w = (V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0) for a in (82, 130))
    mid = unit(u + w)
    for q in (u, w):
        p = V(x, 0, 0) + q * r * 0.97 - mid * 0.12
        K.beam(p + up * sill, p + up * head, 0.03, 0.24, up=mid)
    back = V(x, 0, 0) + (u + w) * r * 0.485 - mid * 0.25
    K.beam(back + up * sill, back + up * head, 0.68, 0.03, up=mid)
    K.mat("steel").tube((x, 0, z1 - 0.36), (x, 0, z1 - 0.1), r - 0.035, 32)
    K.mat("grey").tube((x, 0, z1), (x, 0, z1 + 0.012), r * 0.96, 32)
    K.tube((x, 0, z1 + 0.012), (x, 0, z1 + 0.04), r * 0.6, 24)
    K.mat("dark").tube((x, 0, z1 + 0.04), (x, 0, z1 + 0.09), 0.05, 8)
    # terminal box with its conduit to the deck, small control box, sensor head
    side_box(K, c, 48, 0.98, z1 - 1.35, (0.48, 0.34, 0.7))
    side_box(K, c, 210, 0.9, z0 + 0.42, (0.36, 0.22, 0.42))
    side_box(K, c, 122, 0.82, z0 + 0.3, (0.14, 0.1, 0.13))

    def at(a, d, z):
        return V(x + d * math.cos(math.radians(a)), d * math.sin(math.radians(a)), z)

    K.pipe(
        [at(48, 1.0, z1 - 1.7), at(48, 1.0, z1 - 2.5), at(50, 1.12, z1 - 3.2), at(50, 1.12, 7.45)], 0.065, 10
    )
    K.pipe([at(210, 0.92, z0 + 0.22), at(212, 0.95, z0 - 0.05), at(215, 0.72, z0 - 0.35)], 0.025, 6)
    K.pipe(
        [at(228, 0.78, z1 - 0.55), at(228, 1, z1 - 0.48), at(224, 1.02, z1 - 0.85), at(212, 0.84, z1 - 1.1)],
        0.014,
        6,
    )
    K.pipe([at(212, 0.82, z1 - 1.1), at(210, 0.84, z0 + 0.63)], 0.014, 6)
    K.mat("steel").tube(at(50, 1.12, Z_HIGH), at(50, 1.12, 7.45), 0.05, 10)
    side_box(K, c, 203, 0.802, z1 - 1.32, (0.12, 0.01, 0.16))  # two plates
    side_box(K, c, 203, 0.802, z1 - 1.5, (0.14, 0.01, 0.07))
    # open ring under the motor, then the lantern: four walls, windows, guards, lifting plates
    top, low = z0 - 0.14, 7.42
    K.mat("black").tube((x, 0, top), (x, 0, z0 + 0.02), 0.36, 16)
    for k in range(8):
        K.beam(at(45 * k, 0.33, z0 - 0.06), at(45 * k, 0.56, z0 - 0.06), 0.05, 0.14)
    K.tube((x, 0, low), (x, 0, top), 0.16, 10)
    K.mat("steel").tube((x, 0, top - 0.07), (x, 0, top), 0.6, 24)
    K.tube((x, 0, low - 0.08), (x, 0, low), 0.62, 24)
    for k in range(4):
        a = 90 * k + 25
        K.mat("steel")
        sector(K, c, 0.57, low, top - 0.07, a - 29, a + 29, 0.025, 5)
        for e in (-29, 29):
            K.beam(at(a + e, 0.56, low), at(a + e, 0.56, top - 0.07), 0.05)
        side_box(K, c, a, 0.62, (low + top) / 2 + 0.1, (0.025, 0.12, top - low - 0.4))
        K.mat("steelD")
        sector(K, c, 0.555, low, low + 0.42, a + 30, a + 60, 0.01, 2)
    K.mat("steel").bolts((x, 0, top - 0.02), (0, 0, 1), 0.52, 12, 0.06)


def slim_motor(K, x, z0, z1):
    """Thin black motor of the south row."""
    r = 0.4
    K.mat("flangegrey")
    for z in (Z_HIGH + 0.85, z0 - 0.14):
        K.tube((x, 0, z - 0.07), (x, 0, z + 0.07), 0.49, 20)
        K.bolts((x, 0, z), (0, 0, 1), 0.44, 12, 0.08)
    prof = [(0, 0.86), (0.03, 1), (0.7, 1), (0.7, 1.04), (0.73, 1.04), (0.73, 1), (0.95, 0.99), (1, 0.93)]
    K.mat("black").lathe((x, 0, z0), (x, 0, z1), [(u, r * v) for u, v in prof], 24)
    K.mat("flangegrey").tube((x, 0, z1), (x, 0, z1 + 0.05), r * 0.88, 20)
    K.tube((x, 0, z1 + 0.05), (x, 0, z1 + 0.13), 0.07, 10)
    K.mat("dark").cbox((x + 0.25, -r - 0.14, z0 + 0.95), (0.5, 0.34, 0.9))
    K.pipe([(x + 0.25, -r - 0.14, z0 + 0.6), (x + 0.25, -r - 0.14, Z_HIGH)], 0.05, 10)


def deck_lamp(K, x, y):
    """Lamp post beside a pump: cross arm with two flat LED lights, long side along the row."""
    top = 11.9
    K.mat("black").beam((x, y, Z_HIGH), (x, y, top), 0.13)
    K.beam((x, y - 0.55, top - 0.1), (x, y + 0.55, top - 0.1), 0.07)
    for e in (-0.45, 0.45):
        n = (0, -e * 0.6, 1)
        K.mat("grey").beam((x - 0.52, y + e, top), (x + 0.52, y + e, top), 0.32, 0.07, up=n)
        K.mat("white").beam((x - 0.48, y + e, top - 0.045), (x + 0.48, y + e, top - 0.045), 0.26, 0.02, up=n)


def pump_unit(K, x, big, cold, light=False):
    """One pump and its lines. y = 0 at the motor; the suction side is +y (north), the discharge side is -y.

    big: wide grey motors (north row); the south row has thin black ones. cold: frosted in the video.
    Places along y and heights were read off three units of the 30 November still and, for the strainer, also
    off the April 2026 aerial; the pipe is taken as 20 inch."""
    line = "frost" if cold else "bareline"
    zs, zd = Z_SUCTION, Z_DISCHARGE
    # suction: long elbow standing on the low deck, actuated valve, strainer, S-bend up to the pump
    K.mat("concL").box((x - 0.6, 7.95, Z_LOW), (x + 0.6, 9.1, Z_LOW + 0.03))
    K.mat("taupe")
    swept(K, [(x, 8.5, Z_LOW), (x, 8.5, zs), (x, 5.5, zs)], 0.254, 0.8, 16, 8)
    K.mat("flangegrey")
    flange(K, (x, 8.5, Z_LOW + 0.04), (x, 8.5, Z_LOW + 0.2), 0.254, 20)
    actuated_valve(K, (x, 6.95, zs), (0, -1, 0), 0.254, 2.4, 0.21, 0, 1.28)
    flange(K, (x, 6.22, zs), (x, 6.06, zs), 0.254, 20)
    K.mat("flangegrey").lathe(
        (x, 5.45, Z_LOW + 0.06), (x, 5.45, zs + 0.36), [(0, 0.3), (0.06, 0.44), (1, 0.44)], 24
    )
    for z in (zs + 0.36, zs + 0.48):
        K.tube((x, 5.45, z), (x, 5.45, z + 0.1), 0.57, 28)
    K.bolts((x, 5.45, zs + 0.47), (0, 0, 1), 0.5, 20, 0.14, 0.06)
    K.tube((x, 5.45, zs + 0.58), (x, 5.45, zs + 0.7), 0.09, 12)
    K.tube((x, 5.45, zs + 0.7), (x, 5.45, zs + 0.77), 0.17, 14)
    for y in (7.72, 6.52, 4.9):  # stands with a height screw
        for u in (0.02, zs - 0.3 - Z_LOW):
            K.cbox((x, y, Z_LOW + u), (0.28, 0.24, 0.035))
        K.tube((x, y, Z_LOW), (x, y, zs - 0.24), 0.045, 10)
    K.mat("taupe")
    swept(K, [(x, 5.1, zs), (x, 3.65, zs), (x, 3.65, zd), (x, 0.4, zd)], 0.254, 0.78, 16, 8)
    K.mat("flangegrey")
    flange(K, (x, 4.72, zs), (x, 4.52, zs), 0.254, 20)
    flange(K, (x, 1.05, zd), (x, 0.85, zd), 0.254, 20)
    K.mat("black").tube((x, 3.65, 5.98), (x, 3.65, 6.24), 0.3, 18)
    K.mat("flangegrey").ibeam((x - 0.55, 2.42, zd + 0.36), (x + 0.55, 2.42, zd + 0.36), 0.16, 0.18)
    K.mat("black")
    for a in (-0.42, 0.42):
        K.beam((x + a, 2.3, Z_HIGH), (x + a, 2.42, zd + 0.3), 0.09)
    # pump: base plate over the opening in the deck, discharge head, motor
    K.mat("rust").box((x - 0.9, -0.95, Z_HIGH), (x + 0.9, 0.95, Z_HIGH + 0.12))
    K.mat("black")
    K.rail([(x - 1.0, 1.05, Z_HIGH), (x - 1.0, -1.1, Z_HIGH)], 1.0, 0.03, 1.1)
    if big:
        K.mat(line).tube((x, 0, Z_HIGH + 0.12), (x, 0, 7.36), 0.54, 24)
        K.tube((x, 0, Z_HIGH + 0.12), (x, 0, Z_HIGH + 0.24), 0.74, 24)
        K.mat("flangegrey").bolts((x, 0, Z_HIGH + 0.2), (0, 0, 1), 0.66, 16, 0.07, 0.06)
        big_motor(K, x, 8.55, 11.3, light)
    else:
        K.mat(line).tube((x, 0, Z_HIGH + 0.12), (x, 0, 8.4), 0.36, 20)
        K.mat("flangegrey").tube((x, 0, Z_HIGH + 0.12), (x, 0, Z_HIGH + 0.24), 0.5, 20)
        K.bolts((x, 0, Z_HIGH + 0.2), (0, 0, 1), 0.44, 12, 0.07)
        slim_motor(K, x, 8.5, 11.12)
    # discharge: actuated valve, spool, check valve with a bolted cover, tee into the header
    K.mat(line).tube((x, -0.3, zd), (x, -6.2, zd), 0.24, 18)
    K.tube((x, -3.4, zd), (x, -5.0, zd), 0.31, 18)
    flange(K, (x, -0.68, zd), (x, -0.86, zd), 0.24, 18)
    actuated_valve(K, (x, -1.75, zd), (0, 1, 0), 0.24, 1.6, 0.16, 0, 0.82)
    K.mat("flangegrey")
    flange(K, (x, -3.08, zd), (x, -3.28, zd), 0.25, 18)
    flange(K, (x, -5.08, zd), (x, -5.26, zd), 0.25, 18)
    K.tube((x, -5.74, zd - 0.42), (x, -5.74, zd + 0.3), 0.36, 20)
    K.tube((x, -5.74, zd + 0.3), (x, -5.74, zd + 0.42), 0.45, 24)
    K.bolts((x, -5.74, zd + 0.4), (0, 0, 1), 0.4, 20, 0.05, 0.06)
    K.beam((x - 0.16, -5.74, zd + 0.46), (x + 0.16, -5.74, zd + 0.46), 0.05, 0.08)
    flange(K, (x, -6.16, zd), (x, -6.32, zd), 0.24, 18)
    K.mat("black").tube((x, -6.3, zd), (x, -6.9 if x > 14 else -7.6, zd), 0.25, 18)
    K.mat(line).pipe(
        [(x + 0.5, -0.9, zd), (x + 0.62, -1.3, zd), (x + 0.62, -5.0, zd), (x + 0.2, -5.4, zd)], 0.09, 10
    )
    K.mat("steelD").pipe(
        [(x - 0.55, 0.6, zd + 0.3), (x - 0.55, -4.6, zd + 0.3), (x - 0.55, -4.6, Z_HIGH)], 0.04, 10
    )
    for y in (-2.6, -4.6):
        K.mat("black").beam((x, y, Z_HIGH), (x, y, zd - 0.2), 0.12)
        K.beam((x - 0.35, y, zd - 0.32), (x + 0.75, y, zd - 0.32), 0.1)
    # lamp post and the open frame beside it
    deck_lamp(K, x + 1.49, -1.76)
    K.mat("black")
    for y in (-3.3, -4.5):
        K.beam((x + 1.7, y, Z_HIGH), (x + 1.7, y, Z_HIGH + 1.25), 0.09)
    for u in (0.6, 1.25):
        K.beam((x + 1.7, -3.3, Z_HIGH + u), (x + 1.7, -4.5, Z_HIGH + u), 0.09)


def header(K, pts, r, tees=(), pitch=1.8):
    """Discharge header: black jacket with bright collars. At a pump (tees: places along x) a bare tee
    1.2 m long with a collar 1 m to either side; elsewhere a collar every 1.8 m (30 November still)."""
    K.mat("black").pipe(pts, r, 18)
    K.mat("taupe")
    for a, b in zip(pts, pts[1:]):
        a, b = V(*a), V(*b)
        length = np.linalg.norm(b - a)
        d = (b - a) / length
        near = [(x - a[0]) / d[0] for x in tees if min(a[0], b[0]) + 0.4 < x < max(a[0], b[0]) - 0.4]
        spots = [(t, 0.6, 1.16) for t in near] + [(t + e, 0.11, 1.06) for t in near for e in (-1.07, 1.07)]
        if not near:
            spots = [(t, 0.1, 1.06) for t in np.arange(0.9, length - 0.4, pitch)]
        for t, half, fat in spots:
            if half < t < length - half:
                K.tube(a + d * (t - half), a + d * (t + half), r * fat, 18)


def pump_row(K, o, yaw, n, pitch, big, stop, joined):
    """One row of n pumps. o = motor of the west-most unit, x runs east along the row, z is absolute.
    stop = x where the discharge headers end in a flange; joined = suction headers that go on to a rack."""
    K.frame((*o, 0), yaw)
    xe = (n - 1) * pitch + 3.0
    mid = 3.5 * pitch  # units 0-3 feed the west header, the rest the east one
    # two stairwells in the low deck: railed openings in the April 2026 aerial; their slope is a guess
    wells = [(x, x + 0.85, 5.6, 9.4) for x in (1.9, (n - 1) * pitch - 2.7)]
    deck(K, -1.7, xe, 2.0, 10.2, Z_LOW, holes=wells, middle=5.3)
    for a, b, c, d in wells:
        K.mat("black").rail([(a, d, Z_LOW), (a, c, Z_LOW), (b, c, Z_LOW), (b, d, Z_LOW)], 1.1, 0.03, 1.3)
        K.mat("steelD").stair(((a + b) / 2, c + 0.1, PAD), ((a + b) / 2, d - 0.05, Z_LOW), b - a - 0.1)
    deck(K, -1.4, xe, -2.1, 2.3, Z_HIGH)
    deck(K, -2.1, xe, -8.55, -2.1, Z_HIGH, holes=[(13.8, 14.6, -8.1, -7.3), (17.85, 18.65, -8.2, -7.4)])
    K.mat("black")
    K.rail([(-1.7, 2.6, Z_LOW), (-1.7, 10.15, Z_LOW), (xe, 10.15, Z_LOW), (xe, 2.6, Z_LOW)], 1.1, 0.03, 2)
    K.rail(
        [(xe, 2.25, Z_HIGH), (-1.35, 2.25, Z_HIGH), (-1.35, -2.1, Z_HIGH), (-2.05, -2.1, Z_HIGH)],
        1.1,
        0.03,
        2,
    )
    K.rail(
        [(-2.05, -2.1, Z_HIGH), (-2.05, -8.5, Z_HIGH), (xe, -8.5, Z_HIGH), (xe, 2.25, Z_HIGH)],
        1.1,
        0.025,
        2,
    )
    # discharge headers: the outer one dips through the deck in the middle of the row, passes under the blind
    # end of the inner one and comes up again; aerial photos of late 2026 from the south-west and the east
    zh, low = Z_DISCHARGE, 3.3
    down, rise = 14.2, 18.25
    tees = [i * pitch + 0.6 for i in range(n)]
    header(K, [(-1.3, -7.7, zh), (down - 0.75, -7.7, zh)], 0.3, [x for x in tees if x < down - 1])
    header(K, [(rise + 1.35, -7.8, zh), (stop, -7.8, zh)], 0.3)
    header(K, [(15.0, -6.9, zh), (stop, -6.9, zh)], 0.3, [x for x in tees if x > mid])
    K.mat("weathered")
    swept(K, [(down - 0.85, -7.7, zh), (down, -7.7, zh), (down, -7.7, 6.05)], 0.31, 0.75, 22, 10)
    swept(K, [(rise, -7.8, 6.05), (rise, -7.8, zh), (rise + 1.0, -7.8, zh)], 0.31, 0.75, 22, 10)
    swept(K, [(down, -7.7, 4.3), (down, -7.7, low), (down + 1.0, -7.71, low)], 0.31, 0.75, 22, 10)
    swept(K, [(rise - 1.0, -7.79, low), (rise, -7.8, low), (rise, -7.8, 4.7)], 0.31, 0.75, 22, 10)
    K.mat("black")
    K.tube((down, -7.7, 6.1), (down, -7.7, 4.25), 0.3, 22)
    K.tube((rise, -7.8, 6.1), (rise, -7.8, 4.65), 0.3, 22)
    K.tube((down + 0.9, -7.71, low), (rise - 0.9, -7.79, low), 0.3, 22)
    K.mat("weathered").tube((16.1, -7.74, low), (17.0, -7.76, low), 0.32, 22)
    K.mat("flangegrey")
    flange(K, (rise + 1.1, -7.8, zh), (rise + 1.3, -7.8, zh), 0.3, 22)
    # pipe stands under the headers, one beside every collar
    for x in np.arange(-0.5, stop - 0.5, pitch / 2):
        for y in (-7.7 if x < down - 0.8 else -7.8, -6.9):
            if (y == -6.9 and x < 15.2) or (y != -6.9 and down - 0.8 < x < rise + 0.7):
                continue
            K.mat("flangegrey").tube((x, y, Z_HIGH), (x, y, zh - 0.36), 0.055, 12)
            K.cbox((x, y, Z_HIGH + 0.015), (0.3, 0.26, 0.03))
            K.cbox((x, y, zh - 0.34), (0.2, 0.42, 0.04))
            K.pipe(
                [(x, y - 0.32, zh - 0.32)]
                + [(x, y - 0.32 * math.cos(a), zh + 0.32 * math.sin(a)) for a in np.linspace(0, math.pi, 9)]
                + [(x, y + 0.32, zh - 0.32)],
                0.014,
                6,
            )
    K.mat("flangegrey")
    blind(K, (-1.36, -7.7, zh), (-1, 0, 0), 0.3)
    blind(K, (14.95, -6.9, zh), (-1, 0, 0), 0.3)
    for y in (-7.8, -6.9):
        flange(K, (stop - 0.02, y, zh), (stop + 0.16, y, zh), 0.3, 20)
    K.mat("black")
    for i in range(n):
        x = i * pitch
        pump_unit(K, x, big, i >= 4, big and i == 1)
        # trestle under the discharge deck: pairs of legs with X bracing, straight from the 1230 s still
        a, b = x - 1.37, x + 0.75
        K.mat("black")
        ys = (1.35, -0.75, -2.5, -8.4)
        top = Z_HIGH - 0.45
        for u in (a, b):
            for y in ys:
                K.beam((u, y, PAD), (u, y, top), 0.2 if y < 0 else 0.32)
                K.cbox(
                    (u, y, PAD + (0.52 if y == ys[-1] else 0.04)),
                    (0.34, 0.34, 0.06) if y == ys[-1] else (0.42, 0.42, 0.06),
                )
        for y in (1.35, -8.4):
            cross(K, (a, y), (b, y), PAD + 0.55, top - 0.2, 0.09)
            K.beam((a, y, 3.75), (b, y, 3.75), 0.13)
        cross(K, (a, -2.5), (a, -8.4), PAD + 0.3, top - 0.2, 0.13)
        cross(K, (a, 1.35), (a, -0.75), PAD + 0.3, top - 0.2, 0.14)
        K.beam((a, -2.5, 3.75), (a, -8.4, 3.75), 0.13)
        if i < n - 1:
            K.beam((b + 0.1, ys[-1], top - 0.2), (b + pitch - 2.25, ys[-1], PAD + 0.6), 0.12)
        K.mat("concL")
        for u in (a, b):
            K.box((u - 0.22, ys[-1] - 0.22, PAD), (u + 0.22, ys[-1] + 0.22, PAD + 0.49))
        # low deck: a braced steel frame under each pump, seen before the pipes went in (delivery picture of
        # 2025): posts 1.8 m apart, one diagonal in each frame and one the other way between two frames
        K.mat("black")
        for y in (9.9, 5.6):
            for u in (x - 0.9, x + 0.9):
                K.ibeam((u, y, PAD), (u, y, Z_LOW - 0.45), 0.24, 0.24)
                K.cbox((u, y, PAD + 0.02), (0.36, 0.36, 0.04))
            K.ibeam((x - 0.9, y, PAD + 0.32), (x + 0.9, y, PAD + 0.32), 0.16, 0.2)
            K.beam((x - 0.8, y, Z_LOW - 0.6), (x + 0.8, y, PAD + 0.5), 0.12)
            if i < n - 1:
                K.beam((x + 1.0, y, PAD + 0.4), (x + pitch - 1.0, y, Z_LOW - 0.6), 0.12)
        for u in (x - 0.9, x + 0.9):
            K.ibeam((u, 9.9, PAD + 0.32), (u, 5.6, PAD + 0.32), 0.16, 0.2)
        # suction branch: long elbow under the deck, flanges, straight to the header
        K.mat("flangegrey")
        swept(K, [(x, 8.5, Z_LOW), (x, 8.5, 2.4), (x, 2.6, 2.4)], 0.254, 1.15, 16, 8)
        flange(K, (x, 8.5, Z_LOW - 0.3), (x, 8.5, Z_LOW - 0.12), 0.254, 18)
        flange(K, (x, 7.0, 2.4), (x, 6.82, 2.4), 0.254, 18)
    K.mat("flangegrey")
    # suction headers, blind ends seen at the west end
    for i, (y, z, r) in enumerate(((2.1, 2.2, 0.36), (3.4, 3.1, 0.3))):
        end = xe + (0 if i < joined else 1.2)
        K.pipe([(-1.3, y, z), (end, y, z)], r, 14)
        blind(K, (-1.35, y, z), (-1, 0, 0), r)
        if i < joined:
            flange(K, (end - 0.02, y, z), (end + 0.16, y, z), r, 20)
        else:
            blind(K, (end + 0.05, y, z), (1, 0, 0), r)
    K.frame(*PLAN)


def cabinet_stand(K, x, y):
    """Five white cabinets side by side on a low stand south of the south row, with a grey panel beside them.

    Place, number and size: late 2026 aerial photo from the south-west. Their purpose is not known."""
    K.mat("steelD")
    for u in np.linspace(0, 1.95, 5):
        for v in (0, 0.42):
            K.beam((x + u, y + v, PAD), (x + u, y + v, 1.95), 0.05)
    for v in (0, 0.42):
        for z in (1.4, 1.95):
            K.beam((x - 0.06, y + v, z), (x + 2.01, y + v, z), 0.05)
    for i in range(5):
        a = x + 0.01 + 0.39 * i
        K.mat("white").box((a, y - 0.02, 1.98), (a + 0.37, y + 0.44, 2.82))
        K.box((a - 0.01, y - 0.05, 2.82), (a + 0.38, y + 0.47, 2.85))
        K.box((a + 0.02, y - 0.04, 2.01), (a + 0.35, y - 0.02, 2.79))
        K.mat("steelD").cbox((a + 0.32, y - 0.055, 2.4), (0.025, 0.03, 0.12))
        for u in (0.1, 0.25):
            K.pipe([(a + u, y + 0.2, 1.98), (a + u, y + 0.2, 1.5), (a + u, y + 0.34, 1.42)], 0.022, 8)
    K.pipe([(x, y + 0.34, 1.42), (x + 1.95, y + 0.34, 1.42), (x + 1.95, y + 0.34, PAD)], 0.04, 8)
    c = x + 2.45
    for u in (-0.2, 0.2):
        K.beam((c + u, y + 0.1, PAD), (c + u, y + 0.1, 2.6), 0.05)
    K.mat("grey").box((c - 0.3, y - 0.02, 1.95), (c + 0.3, y + 0.07, 2.65))


def saddle(K, c, r, wide=0.3):
    """Black steel saddle under a round shell along y with its axis at c, down to the pad."""
    x, y, z = c
    angles = np.radians(np.linspace(-150, -30, 9))
    arc = [(x + r * math.cos(a), z + r * math.sin(a)) for a in angles]
    K.mat("black")
    for (u0, w0), (u1, w1) in zip(arc, arc[1:]):
        for y0, y1 in ((y - wide / 2, y - wide / 2 + 0.03), (y + wide / 2 - 0.03, y + wide / 2)):
            foot = [(u0, y0, PAD), (u1, y0, PAD), (u1, y1, PAD), (u0, y1, PAD)]
            K.hexa([*foot, (u0, y0, w0), (u1, y0, w1), (u1, y1, w1), (u0, y1, w0)])
        n = V((u0 + u1) / 2 - x, 0, (w0 + w1) / 2 - z)
        a, b = V(u0, y, w0) + unit(n) * 0.015, V(u1, y, w1) + unit(n) * 0.015
        K.beam(a, b, wide + 0.1, 0.03, up=n)
    for u in (arc[0][0], x, arc[-1][0]):
        K.box((u - 0.02, y - wide / 2, PAD), (u + 0.02, y + wide / 2, z - r - 0.02 if u == x else arc[0][1]))
    K.box((arc[0][0] - 0.15, y - wide / 2 - 0.08, PAD), (arc[-1][0] + 0.15, y + wide / 2 + 0.08, PAD + 0.05))


def clad_vessel(K, x, y0, y1, z, r, seams, nozzles, top, mat="cladding"):
    """Insulated pressure vessel along y between the tips y0 and y1, in sheet-metal courses with dark bands.

    nozzles: places along y of the flanged necks that carry the header at height top."""
    K.mat(mat).tank((x, y0, z), (x, y1, z), r, 0.62, 36)
    a, b = y0 + 0.66 * r, y1 - 0.66 * r
    m = round((b - a) / 0.42)
    for i in range(0, m, 2):  # every other course laps over its neighbours
        t = (b - a) / m
        lap = [(0, r), (0.03, r + 0.012), (0.97, r + 0.012), (1, r)]
        K.lathe((x, a + i * t, z), (x, a + (i + 1) * t, z), lap, 36, False)
    K.mat("dark")
    for y in seams:
        K.lathe((x, y - 0.03, z), (x, y + 0.03, z), [(0, r + 0.02), (1, r + 0.02)], 36, False)
    for y in (y0 + 2.1, y1 - 2.1):
        saddle(K, (x, y, z), r + 0.02)
    for y in nozzles:
        K.mat(mat).lathe((x, y, z + r - 0.08), (x, y, z + r + 0.09), [(0, 0.36), (0.6, 0.34), (1, 0.27)], 20)
        K.mat("weathered").lathe((x, y, z + r), (x, y, top), [(0, 0.22), (0.5, 0.22), (1, 0.27)], 18)
        K.mat("flangegrey")
        flange(K, (x, y, z + r + 0.13), (x, y, z + r + 0.31), 0.22, 18)


def weld(K, c, d, r):
    """Girth weld of a bare pipe: a thin darker ring at c round the direction d."""
    c, d = V(*c), unit(V(*d))
    K.mat("steelD").lathe(c - d * 0.012, c + d * 0.012, [(0, r * 1.012), (1, r * 1.012)], 20, False)


def big_header(K, pts, r, bend, welds=()):
    """Bare stainless header with wide elbows; welds: (leg number, distance from its start)."""
    K.mat("weathered")
    swept(K, pts, r, bend, 24, 10)
    P = [V(*p) for p in pts]
    for a, b, c in zip(P, P[1:], P[2:]):  # an elbow is welded in at both ends
        for q in (a, c):
            weld(K, b + unit(q - b) * min(bend, 0.49 * np.linalg.norm(q - b)), q - b, r)
    for i, t in welds:
        d = unit(P[i + 1] - P[i])
        weld(K, P[i] + d * t, d, r)


def open_stack(K, c, r, z0, z1):
    """Upright end of a header, open at the top."""
    K.mat("weathered").lathe((*c, z0), (*c, z1), [(0, r), (1, r), (1, r - 0.02), (0, r - 0.02)], 24, False)
    K.mat("dark").tube((*c, z0 + 0.02), (*c, z0 + 0.05), r - 0.01, 20)


def lattice_tower(K, x, y, top, half=0.42):
    """Slim laced tower under a header, on four angle legs, with a cradle on top."""
    K.mat("black")
    feet = [(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)]
    for f in feet:
        K.beam((*f, PAD), (*f, top - 0.12), 0.11)
        K.cbox((*f, PAD + 0.02), (0.26, 0.26, 0.04))
    levels = np.linspace(PAD + 0.15, top - 0.2, 8)
    for p, q in zip(feet, feet[1:] + feet[:1]):
        for lo, hi in zip(levels, levels[1:]):
            cross(K, p, q, lo, hi, 0.05)
        for z in (levels[0], levels[-1]):
            K.beam((*p, z), (*q, z), 0.09)
    for e in (-half, half):
        K.beam((x - half - 0.1, y + e, top - 0.06), (x + half + 0.1, y + e, top - 0.06), 0.12)


def t_post(K, x, y, under, wide=0.5, along="x"):
    """Post with a foot plate, a cross head and two U-bolts' worth of guide plates under a pipe."""
    K.mat("black").ibeam((x, y, PAD + 0.03), (x, y, under - 0.1), 0.15, 0.15)
    K.cbox((x, y, PAD + 0.02), (0.32, 0.32, 0.04))
    e = V(wide / 2, 0, 0) if along == "x" else V(0, wide / 2, 0)
    c = V(x, y, under - 0.05)
    K.beam(c - e, c + e, 0.14, 0.1)
    for s in (-1, 1):
        K.beam(c + e * s * 0.92, c + e * s * 0.92 + V(0, 0, 0.16), 0.1, 0.02)


def black_run(K, pts, r, bend=0.0, pitch=5.6, first=1.0):
    """Cold pipe in a black jacket; narrow tan collars where the jacket sections meet."""
    K.mat("black")
    swept(K, pts, r, bend or 3 * r, 18, 8)
    K.mat("tan")
    for a, b in zip(pts, pts[1:]):
        a, b = V(*a), V(*b)
        length = np.linalg.norm(b - a)
        d = (b - a) / length
        for t in np.arange(first, length - 0.3, pitch):
            K.lathe(a + d * (t - 0.06), a + d * (t + 0.06), [(0, r * 1.05), (1, r * 1.05)], 18, False)


def clad_run(K, pts, r, bend=0.0):
    """Insulated pipe in bright sheet metal; the elbows are made of segments with visible seams."""
    K.mat("alu")
    swept(K, pts, r, bend or 2.6 * r, 18, 7)
    P = [V(*p) for p in pts]
    for a, b in zip(P, P[1:]):
        length = np.linalg.norm(b - a)
        if length > 1.2:
            d = (b - a) / length
            for t in np.arange(0.6, length - 0.5, 0.9):
                K.lathe(a + d * t, a + d * (t + 0.05), [(0, r * 1.025), (1, r * 1.025)], 18, False)


def tube_bank(K, first, y0, y1, nozzles, ends):
    """Four parallel exchanger shells along y; each has its own header pipe on four flanged necks.

    first: x of the west-most shell; y0, y1: tips of the shells; ends: blind and open end of the headers."""
    z, r, zh = 4.6, 0.92, 6.17
    for x in (first + 2.1 * i for i in range(4)):
        K.mat("shelltan").tank((x, y0, z), (x, y1, z), r, 0.55, 32)
        for y in (y0 + 0.75, (y0 + y1) / 2, y1 - 0.75):  # girth seams
            K.lathe((x, y - 0.02, z), (x, y + 0.02, z), [(0, r + 0.012), (1, r + 0.012)], 32, False)
        for y in (y0 + 1.7, y1 - 1.7):
            saddle(K, (x, y, z), r + 0.01)
        for y in nozzles:
            K.mat("weathered").lathe(
                (x, y, z + r - 0.05), (x, y, zh - 0.1), [(0, 0.13), (0.4, 0.13), (1, 0.17)], 14
            )
            K.mat("flangegrey")
            flange(K, (x, y, z + r + 0.1), (x, y, z + r + 0.24), 0.14, 16)
        blind_y, open_y = ends
        s = 1 if blind_y > open_y else -1
        K.mat("weathered").tube((x, blind_y, zh), (x, open_y, zh), 0.23, 20)
        blind(K, (x, blind_y + s * 0.08, zh), (0, s, 0), 0.23)
        K.mat("flangegrey")
        flange(K, (x, open_y - s * 0.09, zh), (x, open_y + s * 0.09, zh), 0.23, 20)


def exchanger_banks(K):
    """Two banks of four shells: north of the pipe rack and between the booster vessel and the spine."""
    # northern bank: each header rises through an elbow into the bare header above its south end
    tube_bank(K, 41.7, 36.0, 42.95, (37.3, 38.85, 40.4, 41.95), (42.45, 36.75))
    for i in range(4):
        x = 41.7 + 2.1 * i
        K.mat("weathered")
        swept(K, [(x, 36.75, 6.17), (x, 35.5, 6.17), (x, 35.5, 7.4)], 0.23, 0.6, 20, 8)
        K.lathe((x, 35.5, 7.2), (x, 35.5, 7.5), [(0, 0.23), (1, 0.27)], 20)
    # southern bank: the headers drop with a slight offset into the south heads; a collector runs above them
    tube_bank(K, 48.7, 1.5, 9.05, (3.47, 5.0, 6.55, 8.06), (8.6, 3.1))
    for i in range(4):
        x = 48.7 + 2.1 * i
        K.mat("weathered")
        swept(
            K,
            [(x, 3.1, 6.17), (x, 2.45, 5.95), (x, 1.15, 5.95), (x, 1.15, 4.6), (x, 1.7, 4.6)],
            0.23,
            0.55,
            20,
            8,
        )
        for q, d in (((x, 2.45, 5.95), (0, 1, 0)), ((x, 1.15, 5.38), (0, 0, 1))):
            weld(K, q, d, 0.23)
    z, y = 6.33, -0.15
    K.mat("weathered")
    swept(K, [(55.75, y, z), (46.9, y, z), (46.9, y, 4.4), (46.9, 6.5, 4.4)], 0.2, 0.62, 20, 8)
    blind(K, (55.85, y, z), (1, 0, 0), 0.2)
    K.mat("flangegrey")
    flange(K, (48.2, y, z), (48.36, y, z), 0.2, 18)
    flange(K, (46.9, 1.4, 4.4), (46.9, 1.56, 4.4), 0.2, 18)
    for x in (47.7, 51.9, 55.4):
        t_post(K, x, y, z - 0.2, 0.5, "y")
    # open riser at the north end of that line
    open_stack(K, (46.9, 6.55), 0.32, 4.0, 6.95)
    weld(K, (46.9, 6.55, 6.2), (0, 0, 1), 0.32)
    for q in ((46.9, 3.4), (46.9, 6.55)):
        t_post(K, *q, 4.4 - (0.2 if q[1] < 6 else 0.4), 0.6)


def exchangers(K):
    """Heat exchangers north and east of the south row.

    The northern group was measured on three aerial photos of late 2026, whose
    cameras were solved together: vessels, headers, loops and the heater tower agree within about 0.2 m in all
    three; the two tube banks were measured the same way."""
    K.frame((*SOUTH, 0), YAW)
    exchanger_banks(K)
    north_vessels(K)
    heater_tower(K)
    exchanger_lines(K)
    K.frame(*PLAN)


XA, XB = 42.6, 57.3  # axes of the two grey vessels of the northern group, in the row frame
Z_HEAD = 7.43  # their headers


def north_vessels(K):
    """Two clad vessels with a bare header each, which ends in an open stack beside the heater tower."""
    spots = (18.0, 19.85, 22.45, 24.4)
    for x in (XA, XB):
        clad_vessel(K, x, 16.1, 26.3, 4.75, 1.4, (19.0, 21.3, 23.5), spots, Z_HEAD - 0.36)
    r, z = 0.41, Z_HEAD
    # short header: south over vessel A, round in a wide U to its stack
    big_header(
        K,
        [(XA, 25.1, z), (XA, 16.2, z), (39.06, 16.2, z), (39.06, 18.42, z), (39.06, 18.42, 8.95)],
        r,
        1.05,
        ((0, 1.9), (0, 4.6)),
    )
    open_stack(K, (39.06, 18.42), r, 8.93, 9.85)
    # long one: over vessel B, west across the yard on lattice towers, round to the second stack
    big_header(
        K,
        [(XB, 25.2, z), (XB, 14.9, z), (37.74, 14.9, z), (37.74, 18.42, z), (37.74, 18.42, 8.95)],
        r,
        1.15,
        ((0, 2.2), (0, 6.0), (1, 6.6), (1, 12.4)),
    )
    open_stack(K, (37.74, 18.42), r, 8.93, 9.85)
    K.mat("weathered")
    blind(K, (XA, 25.2, z), (0, 1, 0), r)
    blind(K, (XB, 25.3, z), (0, 1, 0), r)
    K.mat("flangegrey")
    flange(K, (41.15, 16.2, z), (40.95, 16.2, z), r, 24)
    flange(K, (39.75, 14.9, z), (39.55, 14.9, z), r, 24)
    flange(K, (55.65, 14.9, z), (55.45, 14.9, z), r, 24)
    for x in (39.9, 47.4, 53.3):
        lattice_tower(K, x, 14.95, z - r)
    # small valves on the flanges of the U-bends: red butterfly drives and their tubing
    for x, y, s in ((41.05, 16.2, 1), (39.65, 14.9, -1)):
        K.mat("steel").tube((x, y, z + r), (x, y, z + r + 0.42), 0.06, 12)
        flange(K, (x, y, z + r + 0.2), (x, y, z + r + 0.28), 0.06, 10)
        actuated_valve(K, (x, y, z + r + 0.55), (0, s, 0), 0.06, 0.62, 0.09, 0, 0.3)
        K.mat("steel").pipe(
            [
                (x, y, z + r + 0.45),
                (x, y + s * 0.75, z + r + 0.45),
                (x - 0.9, y + s * 0.75, z + r + 0.45),
                (x - 0.9, y, z + r + 0.45),
                (x - 0.9, y, z + r - 0.05),
            ],
            0.05,
            10,
        )
    for y in (18.75, 19.35):  # relief valves standing on the short header
        K.mat("steel").tube((XA - 0.16, y, z + r - 0.05), (XA - 0.16, y, z + r + 0.25), 0.07, 12)
        flange(K, (XA - 0.16, y, z + r + 0.1), (XA - 0.16, y, z + r + 0.18), 0.07, 10)
        K.lathe(
            (XA - 0.16, y, z + r + 0.25),
            (XA - 0.16, y, z + r + 0.95),
            [(0, 0.08), (0.2, 0.13), (0.35, 0.13), (0.45, 0.09), (0.85, 0.08), (1, 0.05)],
            14,
        )
    # header of the northern tube bank: straight past the pumps' end, down and round over the bank
    z = 8.7
    big_header(
        K,
        [(39.08, 20.45, z), (39.08, 35.5, z), (40.6, 35.5, 7.65), (48.7, 35.5, 7.65)],
        0.35,
        1.0,
        ((0, 1.9), (0, 3.1), (0, 11.2)),
    )
    open_stack(K, (39.08, 20.55), 0.35, z - 0.35, 9.75)
    K.mat("flangegrey")
    flange(K, (39.08, 26.2, z), (39.08, 26.4, z), 0.35, 22)
    flange(K, (39.08, 34.0, z), (39.08, 34.2, z), 0.35, 22)
    flange(K, (44.4, 35.5, 7.65), (44.6, 35.5, 7.65), 0.35, 22)
    blind(K, (48.8, 35.5, 7.65), (1, 0, 0), 0.35)
    for y in (24.35, 29.6):
        K.mat("rust").ibeam((38.2, y, z - 0.47), (42.6, y, z - 0.47), 0.2, 0.24)
        for x in (38.4, 42.4):
            K.mat("black").ibeam((x, y, PAD), (x, y, z - 0.6), 0.22, 0.22)
            K.cbox((x, y, PAD + 0.02), (0.4, 0.4, 0.04))
    # small bare line beside it, with a flanged spool at the heater tower
    small = [
        (40.95, 17.7, PAD),
        (40.95, 17.7, 7.3),
        (40.95, 21.35, 7.3),
        (40.95, 21.35, 8.32),
        (40.95, 31.95, 8.32),
        (40.95, 31.95, 9.0),
        (40.95, 32.65, 9.0),
        (40.95, 32.65, 8.32),
        (40.95, 33.35, 8.32),
        (42.0, 33.35, 8.32),
        (42.0, 33.35, PAD),
    ]
    K.mat("weathered")
    swept(K, small, 0.09, 0.25, 12, 6)
    swept(K, [(40.95, 31.6, 8.32), (41.9, 31.6, 8.32), (41.9, 31.6, PAD)], 0.08, 0.22, 12, 6)
    K.mat("flangegrey")
    for y in (18.7, 19.3, 20.3, 20.9):
        flange(K, (40.95, y - 0.05, 7.3), (40.95, y + 0.05, 7.3), 0.09, 12)
    flange(K, (40.95, 26.7, 8.32), (40.95, 26.8, 8.32), 0.09, 12)
    K.tube((40.95, 19.8, 7.3), (39.9, 19.8, 7.3), 0.12, 14)
    flange(K, (40.45, 19.8, 7.3), (40.35, 19.8, 7.3), 0.12, 12)
    # black insulated line on slim posts along the south side of the long header; its east end climbs over
    # the spine and comes down on the thin pipe at the far edge
    over = Z_TOP + 0.62
    K.mat("black")
    swept(
        K,
        [
            (39.2, 14.6, 7.05),
            (39.2, 13.8, 7.05),
            (56.8, 13.8, 7.05),
            (58.3, 13.9, over),
            (59.3, 14.15, over),
            (61.5, 15.2, over),
        ],
        0.11,
        0.3,
        14,
        6,
    )
    K.mat("taupe")
    swept(K, [(61.4, 15.15, over), (62.28, 15.57, over), (62.28, 15.57, Z_TOP)], 0.105, 0.28, 14, 6)
    flange(K, (62.28, 15.57, Z_TOP + 0.12), (62.28, 15.57, Z_TOP + 0.24), 0.105, 14)
    K.mat("steel")
    for x in (42.1, 45.2, 48.4, 51.6, 54.8):
        K.lathe((x - 0.09, 13.8, 7.05), (x + 0.09, 13.8, 7.05), [(0, 0.125), (1, 0.125)], 14, False)
        t_post(K, x + 0.7, 13.8, 6.94, 0.3, "y")


def heater_tower(K):
    """Upright heater with panelled sides, an open top, a fan at either end and a hood arm in the north.

    What it heats and how is a guess; the shapes are those of the late 2026 aerial photos."""
    x0, x1, y0, y1, foot, top = 37.0, 39.85, 18.95, 21.1, 1.75, 9.8
    K.mat("conc").box((36.5, 17.2, PAD - 0.02), (40.4, 22.8, foot))
    # frame: corner posts and a flat bar every 0.76 m; tan panels between them
    bars = [9.68 - 0.76 * i for i in range(11)]
    K.mat("black")
    for x in (x0, x1):
        for y in (y0, y1):
            K.ibeam((x, y, foot), (x, y, top), 0.24, 0.24)
    for z in bars:
        for x in (x0 - 0.02, x1 + 0.02):
            K.beam((x, y0, z), (x, y1, z), 0.16, 0.16)
        for y in (y0 - 0.02, y1 + 0.02):
            K.beam((x0, y, z), (x1, y, z), 0.16, 0.16)
    for x in (x0 + 0.08, x1 - 0.08):  # pale top edge
        K.mat("concL").beam((x, y0, top), (x, y1, top), 0.1, 0.05)
    K.mat("buffpanel")
    for hi, lo in zip(bars, bars[1:]):
        a, b = lo + 0.09, hi - 0.09
        for x in (x0 + 0.05, x1 - 0.05):
            for k in range(4):  # ribbed sheet
                w = (y1 - y0 - 0.24) / 4
                y = y0 + 0.12 + w * k
                K.box((x - 0.03, y + 0.01, a), (x + 0.03, y + w - 0.01, b))
        for y in (y0 + 0.05, y1 - 0.05):
            if y < 20 or hi < 8.2 or hi > 9.4:  # the bank's header passes through the north side
                K.box((x0 + 0.12, y - 0.03, a), (x1 - 0.12, y + 0.03, b))
    K.mat("dark").box((x0 + 0.1, y0 + 0.1, 6.6), (x1 - 0.1, y1 - 0.1, 6.7))
    # round lamp or gauge on the west side
    K.mat("white").lathe((36.7, 20.0, 7.12), (36.9, 20.0, 7.12), [(0, 0.15), (0.25, 0.2), (1, 0.2)], 20)
    K.mat("steelD").beam((36.8, 20.0, 7.12), (36.8, 19.55, 7.2), 0.06)
    # hood arm over the northern fan
    K.mat("black")
    for x in (x0, 37.9):
        K.beam((x, y1, 8.3), (x, 22.6, 8.3), 0.16, 0.24)
        K.beam((x, 22.5, 8.2), (x, y1 + 0.05, 6.5), 0.13, 0.16)
    K.beam((x0 - 0.35, 22.6, 8.3), (38.1, 22.6, 8.3), 0.16, 0.24)
    # fans: black transition box, ribbed blue casing on a blue frame, dished light cover with a rim
    xc, zc = 38.4, 3.12
    for s, face in ((-1, y0), (1, y1)):
        a, b, c = (face + s * t for t in (0.1, 1.35, 2.95))
        K.mat("black").box((37.15, min(a, b), foot), (39.65, max(a, b), 4.35))
        for z in (foot + 0.06, 4.3):
            K.box((37.08, min(b, b + s * 0.1), z - 0.06), (39.72, max(b, b + s * 0.1), z + 0.06))
        K.mat("blue").lathe((xc, b, zc), (xc, c, zc), [(0, 1.2), (0.12, 1.24), (1, 1.24)], 36)
        for t in (0.08, 0.3, 0.52, 0.74, 0.97):
            y = b + (c - b) * t
            K.lathe((xc, y - 0.03, zc), (xc, y + 0.03, zc), [(0, 1.32), (1, 1.32)], 36)
        for x in (xc - 0.95, xc + 0.95):
            K.beam((x, b, 1.45 if s < 0 else foot + 0.1), (x, c, 1.45 if s < 0 else foot + 0.1), 0.2, 0.26)
            for y in (b + s * 0.35, c - s * 0.25):
                K.beam((x, y, PAD), (x, y, zc - 0.75), 0.16)
        K.mat("white").box(
            (xc - 1.27, min(b + s * 0.7, b + s * 1.1), 2.9), (xc - 1.24, max(b + s * 0.7, b + s * 1.1), 3.3)
        )
        K.mat("concL").lathe(
            (xc, c, zc),
            (xc, c + s * 0.34, zc),
            [(0, 1.44), (0.25, 1.44), (0.25, 1.36), (0.6, 1.05), (0.9, 0.5), (1, 0.12)],
            36,
        )
        K.mat("steel").bolts((xc, c + s * 0.05, zc), (0, 1, 0), 1.4, 28, 0.06, 0.05)


def exchanger_lines(K):
    """Pipes round the two grey vessels, in the row frame, from the same three photos.

    What the photos leave open: where the lines go below about 2 m, and most of the supports."""
    south, north = 14.7, 27.5
    for x, s in ((XA, 1), (XB, -1)):
        run = x + s * 3.7
        for z in (5.12, 4.12):
            # bright clad bends from the heads, black jackets on the straight run between them
            for y, tip, e in ((south, 16.6, -1), (north, 25.8, 1)):
                clad_run(K, [(x, tip, z), (x, y, z), (run, y, z), (run, y - e * 1.5, z)], 0.25, 0.72)
                K.mat("flangegrey")
                f = tip + e * 0.75
                flange(K, (x, f, z), (x, f + e * 0.16, z), 0.22, 18)
                flange(K, (run, y - e * 1.4, z), (run, y - e * 1.56, z), 0.25, 18)
            black_run(K, [(run, south + 1.6, z), (run, north - 1.6, z)], 0.29, pitch=9)
        for y in (17.0, 20.0, 25.2):  # two-storey frames under both runs
            K.mat("black")
            for e in (-0.5, 0.5):
                K.ibeam((run + e, y, PAD), (run + e, y, 5.0), 0.16, 0.16)
                K.cbox((run + e, y, PAD + 0.02), (0.32, 0.32, 0.04))
            for z in (4.12, 5.12):
                K.beam((run - 0.6, y, z - 0.37), (run + 0.6, y, z - 0.37), 0.14, 0.14)
            cross(K, (run - 0.5, y), (run + 0.5, y), PAD + 0.3, 3.6, 0.08)
        # side nozzle: flange, elbow, then black along the vessel and down
        a = x + s * 2.9
        clad_run(K, [(x + s * 1.3, 21.2, 4.95), (a, 21.2, 4.95), (a, 19.9, 4.95)], 0.25, 0.75)
        black_run(K, [(a, 20.0, 4.95), (a, 17.7, 4.95), (a, 17.7, PAD)], 0.23, 0.5, first=0.5)
        K.mat("flangegrey")
        flange(K, (x + s * 1.55, 21.2, 4.95), (x + s * 1.71, 21.2, 4.95), 0.25, 18)
    # tees on the upper runs and their branches, which cross above the valve lines and dive to the ground
    for x, y, s, pts in (
        (XA + 3.7, 22.7, 1, [(50.05, 22.7, 5.15), (49.85, 19.9, 2.4), (49.85, 19.6, PAD)]),
        (XB - 3.7, 22.9, -1, [(50.95, 22.75, 4.9), (51.2, 21.3, 3.3), (51.2, 21.2, PAD)]),
    ):
        z = 5.12
        r = 0.25
        K.mat("weathered").tube((x, y - 0.45, z), (x, y + 0.45, z), 0.31, 20)
        K.mat("flangegrey")
        flange(K, (x, y - 0.62, z), (x, y - 0.45, z), 0.3, 20)
        clad_run(K, [(x + s * 0.2, y, z), *pts], r, 0.85)
        K.mat("flangegrey")
        flange(K, (x + s * 0.5, y, z), (x + s * 0.66, y, z), r, 18)
        q = V(*pts[0]) + (V(*pts[1]) - V(*pts[0])) * 0.86
        d = unit(V(*pts[1]) - V(*pts[0]))
        K.mat("black").lathe(q - d * 0.3, q + d * 0.3, [(0, r * 1.06), (1, r * 1.06)], 18, False)
    # tees on the lower runs: these branches run north with a red valve each
    for x, y, s, lane, zl in ((XA + 3.7, 20.3, 1, 48.45, 4.2), (XB - 3.7, 20.6, -1, 52.0, 4.1)):
        K.mat("weathered").tube((x, y - 0.4, 4.12), (x, y + 0.4, 4.12), 0.31, 20)
        clad_run(K, [(x + s * 0.2, y, 4.12), (lane, y, zl), (lane, 24.3, zl)], 0.23, 0.7)
        K.mat("flangegrey")
        flange(K, (x + s * 0.5, y, 4.13), (x + s * 0.66, y, 4.14), 0.23, 18)
        actuated_valve(K, (lane, 25.0, zl), (0, 1, 0), 0.2, 1.2, 0.16, 0.1, 0.6)
        clad_run(
            K, [(lane, 24.2, zl), (lane, 26.8, zl), (lane, 27.3, zl - 0.6), (lane, 27.3, PAD)], 0.19, 0.4
        )
        K.mat("flangegrey")
        for v in (24.2, 25.95):
            flange(K, (lane, v - 0.08, zl), (lane, v + 0.08, zl), 0.2, 16)
        t_post(K, lane, 22.6, zl - 0.23, 0.6)
        t_post(K, lane, 26.4, zl - 0.2, 0.5)
    # between them a thinner line with two hand valves, and the wide collector under a gooseneck
    x, z = 50.25, 3.9
    clad_run(K, [(x, 22.3, PAD), (x, 22.3, z), (x, 26.9, z), (x, 26.9, PAD)], 0.17, 0.42)
    for y in (24.5, 25.5):
        hand_valve(K, (x, y, z), (0, 1, 0), 0.17)
    t_post(K, x, 23.4, z - 0.17, 0.5)
    z = 3.55
    K.mat("weathered").tube((49.3, 24.2, z), (49.3, 28.2, z), 0.25, 20)
    K.tube((49.3, 26.9, z), (48.6, 27.3, z), 0.19, 16)
    blind(K, (49.3, 24.05, z), (0, -1, 0), 0.25)
    K.mat("flangegrey")
    flange(K, (49.3, 27.75, z), (49.3, 27.93, z), 0.25, 18)
    clad_run(K, [(49.3, 28.1, z), (49.3, 29.1, z), (48.6, 29.1, z), (48.6, 29.1, 4.3)], 0.25, 0.4)
    for y in (24.9, 27.2):
        t_post(K, 49.3, y, z - 0.25, 0.6)
    # two lines from vessel to vessel under the loops: a black one and a thinner bright one, hand valves
    # at the east ends
    y, z = 18.4, 3.0
    black_run(K, [(46.9, y, PAD), (46.9, y, z), (55.6, y, z), (55.6, y, PAD)], 0.2, 0.5, 4.2, 1.6)
    hand_valve(K, (54.6, y, z), (1, 0, 0), 0.2)
    clad_run(K, [(47.6, y, z), (47.6, 17.5, z), (50.2, 17.5, z)], 0.14, 0.38)
    clad_run(K, [(50.1, 17.5, z), (55.6, 17.5, z), (55.6, 17.5, PAD)], 0.14, 0.38)
    hand_valve(K, (54.6, 17.5, z), (1, 0, 0), 0.15)
    for x in (48.6, 52.4):
        t_post(K, x, 17.95, z - 0.2, 1.4, "y")


def booster_exchanger(K, o, yaw):
    """Booster heat exchanger and its exhaust pressure-control manifold, in the frame of the south row.

    State of 13 December; the riser at the manifold was shorter a few weeks before. The vessel is a
    sister of the two grey ones, in tan cladding."""
    K.frame((*o, 0), yaw)
    x, z = 42.5, 4.75
    clad_vessel(
        K, x, -2.9, 6.1, z, 1.35, (-0.45, 1.84, 3.95), (-1.13, 0.09, 1.34, 3.85), Z_HEAD - 0.25, "shelltan"
    )
    # manway: level, at half height of the east side
    K.mat("shelltan").tube((x + 1.2, 2.25, z), (x + 1.66, 2.25, z), 0.25, 20)
    K.mat("flangegrey")
    blind(K, (x + 1.7, 2.25, z), (1, 0, 0), 0.245)
    K.beam((x + 1.86, 2.1, z + 0.18), (x + 1.86, 2.4, z - 0.18), 0.03)
    # header: north over the vessel, west, straight down to the manifold
    r = 0.29
    big_header(
        K,
        [(x, -1.95, Z_HEAD), (x, 5.45, Z_HEAD), (37.8, 5.45, Z_HEAD), (37.8, 5.45, 4.6)],
        r,
        0.85,
        ((0, 1.0), (0, 2.2), (0, 3.1), (0, 4.6), (2, 1.6)),
    )
    K.mat("weathered")
    blind(K, (x, -2.05, Z_HEAD), (0, -1, 0), r)
    K.mat("flangegrey")
    flange(K, (41.25, 5.45, Z_HEAD), (41.05, 5.45, Z_HEAD), r, 22)
    K.tube((41.15, 5.45, Z_HEAD + r), (41.15, 5.45, Z_HEAD + r + 0.35), 0.05, 10)
    # manifold: two lines side by side; the header feeds one, an open riser stands at the end of the other
    zm, ys, yn = 2.85, 5.75, 7.6
    big_header(
        K,
        [(37.8, 5.45, 4.7), (37.8, ys, zm), (31.4, ys, zm), (31.4, 4.6, zm), (31.4, 4.6, PAD)],
        0.3,
        0.75,
        ((1, 1.6),),
    )
    big_header(
        K,
        [(37.8, yn, 6.0), (37.8, yn, zm), (31.0, yn, zm), (31.0, 8.7, zm), (31.0, 8.7, PAD)],
        0.3,
        0.75,
        ((1, 2.9),),
    )
    open_stack(K, (37.8, yn), 0.36, 5.4, 7.1)
    K.mat("weathered").lathe((37.8, yn, 5.1), (37.8, yn, 5.42), [(0, 0.3), (1, 0.36)], 24)
    for y in (ys, yn):
        K.mat("flangegrey")
        for u in (36.55, 32.5):
            flange(K, (u, y, zm), (u + 0.2, y, zm), 0.3, 22)
        for u in (36.0, 33.4):
            K.mat("black").ibeam((u, y, PAD + 0.03), (u, y, zm - 0.36), 0.2, 0.2)
            K.cbox((u, y, PAD + 0.02), (0.45, 0.45, 0.04))
            K.beam((u, y - 0.4, zm - 0.33), (u, y + 0.4, zm - 0.33), 0.2, 0.06)
        for u in (34.2, 35.3):  # flanged branches on top, closed with blinds
            K.mat("weathered").tube((u, y, zm + 0.2), (u, y, zm + 0.62), 0.16, 16)
            blind(K, (u, y, zm + 0.7), (0, 0, 1), 0.16)
    K.mat("weathered").tube((33.0, ys, zm), (33.0, yn, zm), 0.24, 20)  # crossover
    K.mat("flangegrey")
    for y in (ys + 0.55, yn - 0.55):
        flange(K, (33.0, y - 0.08, zm), (33.0, y + 0.08, zm), 0.24, 20)
    for u in (34.7, 35.8):  # small control valves with their tubing between the lines
        ym = (ys + yn) / 2
        K.mat("steel").tube((u, ys, zm), (u, yn, zm), 0.08, 12)
        actuated_valve(K, (u, ym, zm), (0, 1, 0), 0.08, 0.7, 0.1, 0, 0.36)
        K.mat("steel").pipe(
            [
                (u, ym + 0.2, zm + 0.45),
                (u, yn - 0.45, zm + 0.75),
                (u - 0.5, yn - 0.45, zm + 0.75),
                (u - 0.5, yn, zm + 0.28),
            ],
            0.03,
            8,
        )
    # two loops from head to head west of the vessel, of bare pipe
    run, south, north = 39.2, -3.95, 6.85
    for zl in (5.25, 4.25):
        for y, tip, e in ((south, -2.5, -1), (north, 5.7, 1)):
            K.mat("weathered")
            swept(K, [(x, tip, zl), (x, y, zl), (run, y, zl), (run, y - e * 1.4, zl)], 0.22, 0.62, 20, 8)
            K.mat("flangegrey")
            f = tip + e * 0.62
            flange(K, (x, f, zl), (x, f + e * 0.15, zl), 0.21, 18)
        K.mat("weathered").tube((run, south + 1.3, zl), (run, north - 1.3, zl), 0.25, 20)
        for y in (-1.95, 2.5, 3.6):
            weld(K, (run, y, zl), (0, 1, 0), 0.25)
    K.mat("flangegrey")
    flange(K, (run, 4.45, 5.25), (run, 4.6, 5.25), 0.25, 20)
    for y in (-2.3, 1.6, 4.9):
        K.mat("black")
        for e in (-0.45, 0.45):
            K.ibeam((run + e, y, PAD), (run + e, y, 5.0), 0.15, 0.15)
            K.cbox((run + e, y, PAD + 0.02), (0.3, 0.3, 0.04))
        for zl in (4.25, 5.25):
            K.beam((run - 0.55, y, zl - 0.33), (run + 0.55, y, zl - 0.33), 0.14, 0.14)
    # the upper run's tee: a gooseneck that arches over to the west and goes down
    clad_run(
        K,
        [(run - 0.2, 3.0, 5.25), (37.3, 3.1, 6.1), (36.1, 3.9, 5.9), (35.9, 4.1, 3.6), (35.9, 4.1, PAD)],
        0.26,
        0.7,
    )
    K.mat("flangegrey")
    flange(K, (38.75, 3.03, 5.45), (38.6, 3.04, 5.52), 0.26, 18)
    # small two-valve skid north of the shell
    valve_pair(K, (42.35, 8.9))
    # long bare pipe along the east side of the shell, from the low line at its south end
    K.mat("weathered")
    swept(
        K,
        [(45.03, -7.0, 4.6), (45.03, -5.6, 3.93), (45.03, 7.2, 3.93), (44.15, 7.2, 3.93), (44.15, 8.35, 2.9)],
        0.18,
        0.5,
        20,
        8,
    )
    K.mat("flangegrey")
    for y in (-4.6, 5.9):
        flange(K, (45.03, y, 3.93), (45.03, y + 0.15, 3.93), 0.18, 18)
    for y in (-3.6, 1.0, 5.2):
        t_post(K, 45.03, y, 3.75, 0.5)
    K.frame(*PLAN)


def valve_pair(K, o):
    x, y = o
    K.mat("black").box((x - 2.2, y - 1.3, PAD + 0.1), (x + 2.2, y + 1.3, PAD + 0.35))
    for k in (-0.55, 0.55):
        K.mat("weathered").pipe(
            [
                (x - 1.8, y + k, PAD + 0.4),
                (x - 1.8, y + k, 2.9),
                (x + 1.8, y + k, 2.9),
                (x + 1.8, y + k, PAD + 0.4),
            ],
            0.2,
            10,
        )
        actuated_valve(K, (x - 0.2, y + k, 2.9), (1, 0, 0), 0.2, 1.7, 0.17, 0.05, 0.6)


def hand_valve(K, c, d, r):
    """Gate valve with bolted bonnet, yoke and handwheel at c on a pipe along d."""
    c, d = V(*c), unit(V(*d))
    up = V(0, 0, 1)
    K.mat("flangegrey").tube(c - d * r * 1.1, c + d * r * 1.1, r * 1.25, 12)
    for s in (-1, 1):
        K.tube(c + d * s * r * 1.1, c + d * s * (r * 1.1 + 0.1), r * 1.7, 12)
    K.tube(c, c + up * r * 2.4, r * 0.8, 10)
    K.tube(c + up * r * 2.4, c + up * (r * 2.4 + 0.1), r * 1.25, 10)
    K.mat("steelD").tube(c + up * r * 2.4, c + up * (r * 2.4 + 0.55), 0.05, 6)
    w = r * 1.5
    a = c + up * (r * 2.4 + 0.5)
    K.lathe(a, a + up * 0.05, [(0, w * 0.82), (0, w), (1, w), (1, w * 0.82), (0, w * 0.82)], 12, False)
    K.beam(a - d * w, a + d * w, 0.04)


def instrument_stand(K, p, tubes):
    """Post with a transmitter box; thin steel tubing runs from it to each point in tubes."""
    x, y, z = p
    K.mat("black").beam((x, y, z), (x, y, z + 1.3), 0.07)
    K.mat("steelD").cbox((x, y, z + 1.35), (0.34, 0.2, 0.42))
    K.mat("steel")
    for k, q in enumerate(tubes):
        o = 0.08 * (k - (len(tubes) - 1) / 2)
        a = (x + o, y, z + 1.55)
        K.pipe([a, (x + o, y, max(z + 1.8, q[2] + 0.25)), (*q[:2], max(z + 1.8, q[2] + 0.25)), q], 0.025, 5)


def skid_base(K, x0, x1, y0, y1):
    """Black steel skid frame on the pad."""
    K.mat("black")
    for y in (y0, y1):
        K.beam((x0, y, PAD + 0.17), (x1, y, PAD + 0.17), 0.24, 0.34)
    for x in np.linspace(x0 + 0.12, x1 - 0.12, max(3, round((x1 - x0) / 2.2) + 1)):
        K.beam((x, y0, PAD + 0.17), (x, y1, PAD + 0.17), 0.2, 0.3)


def basket_strainer(K, x, y, z0, z1):
    """Upright strainer with a wide bolted lid, on three legs."""
    K.mat("flangegrey").lathe(
        (x, y, z0), (x, y, z1), [(0, 0.2), (0.12, 0.5), (0.86, 0.5), (0.86, 0.72), (1, 0.72)], 20
    )
    K.tube((x, y, z1), (x, y, z1 + 0.22), 0.14, 10)
    for k in range(12):
        a = k * math.pi / 6
        K.cbox((x + 0.63 * math.cos(a), y + 0.63 * math.sin(a), z1 + 0.04), (0.08, 0.08, 0.1))
    K.mat("black")
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.5
        u, v = x + 0.42 * math.cos(a), y + 0.42 * math.sin(a)
        K.beam((u, v, PAD), (u, v, z0 + 0.6), 0.1)


def valve_train(K, x0, west, y_supply):
    """Valve skid between the south row and the blast wall, in the frame of the south row.

    There are two of the same build, 13.4 m apart. x0 = strainer. The parts were measured in the 1230 s still:
    strainer, five red actuators, orange valve, outer line, the bare supply pipe and the black one.
    west = x where the outer line turns south; y_supply = place of the supply pipe on the wall rack."""
    zl, zm = 2.5, 3.0  # small lines, outer line
    skid_base(K, x0 - 9.6, x0 + 1.4, -18.7, -12.2)
    basket_strainer(K, x0, -15.1, 1.9, 4.1)
    K.mat("black").box((x0 + 0.1, -13.9, 2.7), (x0 + 1.3, -12.9, 2.78))
    K.rail([(x0 + 0.1, -12.95, 2.78), (x0 + 1.25, -12.95, 2.78), (x0 + 1.25, -13.9, 2.78)], 1.0, 0.025, 1)
    for u in (0.15, 1.25):
        K.beam((x0 + u, -12.95, PAD), (x0 + u, -12.95, 2.7), 0.08)
    # supply: big bare pipe from the wall rack, down, reducer, valve A, strainer
    xr = x0 + 1.3
    K.mat("taupe")
    z = Z_WALL
    swept(
        K, [(xr + 1.4, y_supply, z), (xr, y_supply, z), (xr, -17.9, z), (xr, -17.9, 5.2)], 0.33, 0.95, 18, 8
    )
    K.mat("weathered")
    K.lathe((xr, -17.9, 5.2), (xr, -17.9, 4.6), [(0, 0.33), (1, 0.27)], 16, False)
    K.pipe([(xr, -17.9, 4.6), (xr, -17.9, 3.4), (x0, -17.9, 3.4), (x0, -15.5, 3.4)], 0.27, 12, 1.6)
    flange(K, (xr, -17.9, 4.3), (xr, -17.9, 4.08), 0.27)
    flange(K, (x0, -15.86, 3.4), (x0, -15.64, 3.4), 0.27)
    actuated_valve(K, (x0, -16.75, 3.4), (0, -1, 0), 0.27, 2.0, 0.2, 0.45, 0.6, True)
    # valve B, then the outer line round the north side
    xb = x0 - 0.55
    turn = [(west, -12.4, zm), (west, -13.6, zm), (west, -13.6, PAD)]
    K.mat("weathered").pipe([(x0 - 0.3, -16.0, zm), (xb, -16.0, zm), (xb, -12.4, zm), *turn], 0.27, 12, 1.8)
    for y in (-15.7, -13.3):
        flange(K, (xb, y, zm), (xb, y + 0.22, zm), 0.27)
    actuated_valve(K, (xb, -14.5, zm), (0, -1, 0), 0.27, 2.1, 0.2, 0.4, 0.6)
    for x in np.arange(x0 - 3.2, west + 0.8, -3.1):
        K.mat("weathered")
        flange(K, (x - 0.8, -12.4, zm), (x - 1.02, -12.4, zm), 0.27)
        K.mat("black").beam((x, -12.4, PAD), (x, -12.4, zm - 0.27), 0.14)
        K.cbox((x, -12.4, PAD + 0.05), (0.42, 0.42, 0.1))
    # orange ball valve on the outer line, with its tubing
    K.mat("weathered").tube((x0 - 5.7, -12.4, zm), (x0 - 6.3, -12.4, zm), 0.36, 14)
    K.mat("steelD").tube((x0 - 6.0, -12.4, zm + 0.3), (x0 - 6.0, -12.4, zm + 0.6), 0.1, 8)
    K.mat("orange").tube((x0 - 6.28, -12.5, zm + 0.75), (x0 - 5.72, -12.5, zm + 0.75), 0.24, 12)
    K.lathe((x0 - 6.0, -12.5, zm + 0.85), (x0 - 6.0, -12.5, zm + 1.2), [(0, 0.22), (0.6, 0.2), (1, 0.05)], 12)
    # black supply line: drop, low header with two hand valves
    x1 = x0 - 2.05
    jacketed(K, [(x0 + 0.5, -21.0, 6.22), (x0 + 0.5, -18.5, 6.22), (x0 + 0.5, -18.5, zl + 0.3)], 0.27, 1.6)
    K.mat("weathered").pipe(
        [(x0 + 0.5, -18.5, zl + 0.3), (x0 + 0.5, -18.5, zl), (x1, -18.5, zl), (x1, -14.4, zl)], 0.24, 12
    )
    for y in (-17.4, -15.9):
        hand_valve(K, (x1, y, zl), (0, 1, 0), 0.24)
    # three branches to the west, each with a red actuator
    for y, xa, length, ra, xe in (
        (-17.1, -4.3, 2.45, 0.2, -8.2),
        (-16.1, -5.6, 2.45, 0.2, -11.0),
        (-14.6, -5.2, 1.4, 0.18, -10.4),
    ):
        K.mat("weathered").pipe([(x1, y, zl), (x0 + xe, y, zl), (x0 + xe, y, PAD)], 0.2, 12)
        for x in (x0 - 2.9, x0 + xa - 0.75, x0 + xe + 0.7):
            flange(K, (x, y, zl), (x - 0.2, y, zl), 0.2, 12)
        actuated_valve(K, (x0 + xa + 0.2, y, zl), (-1, 0, 0), 0.2, length, ra, 0.05, 0.55, True)
        K.mat("black").beam((x0 + xa - 1.3, y, PAD), (x0 + xa - 1.3, y, zl - 0.2), 0.12)
    instrument_stand(
        K, (x0 - 3.2, -13.4, PAD), [(x0 - 0.2, -13.9, 3.6), (x0 - 4.5, -14.6, 3.1), (x0 - 5.9, -12.6, 3.7)]
    )
    instrument_stand(K, (x0 - 8.8, -18.2, PAD), [(x0 - 4.6, -17.1, 3.1), (x0 - 5.8, -16.1, 3.1)])


def tank_skid(K):
    """Skid between the west tall tank and the strainer of the east valve skid: two orange actuators, a loop
    of bare pipe, a small platform with steps, and a manifold of hand valves behind it (1230 s still)."""
    skid_base(K, 32.0, 37.0, -15.7, -13.0)
    z = 2.7
    K.mat("weathered")
    K.pipe([(36.4, -15.1, z), (36.4, -13.4, z), (32.2, -13.4, z), (32.2, -14.4, z)], 0.27, 12, 1.6)
    K.pipe([(36.4, -15.1, z), (32.2, -15.1, z), (31.9, -15.1, 3.4), (28.5, -15.1, 3.4)], 0.27, 12, 1.6)
    K.pipe([(36.4, -14.2, z), (32.2, -14.2, z), (32.2, -15.1, z)], 0.24, 12)
    for x in (31.6, 29.4):
        flange(K, (x, -15.1, 3.4), (x - 0.22, -15.1, 3.4), 0.27)
    for y in (-15.1, -14.2):
        for x in (35.9, 32.9):
            flange(K, (x, y, z), (x - 0.2, y, z), 0.25)
        c = V(34.6, y, z)
        K.mat("weathered").tube(c - V(0.2, 0, 0), c + V(0.2, 0, 0), 0.36, 14)
        K.mat("steelD").beam(c + V(0, 0, 0.25), c + V(0, 0, 0.55), 0.14)
        K.mat("orange").tube((35.45, y, z + 0.72), (33.75, y, z + 0.72), 0.23, 12)
        K.tube((33.75, y, z + 0.72), (33.6, y, z + 0.72), 0.27, 12)
        K.cbox((34.6, y, z + 0.72), (0.5, 0.5, 0.55))
    # black line from the tank, over the skid and down
    jacketed(K, [(41.0, -15.7, 6.5), (33.4, -15.7, 6.5), (33.4, -15.7, z + 0.3)], 0.27, 1.6)
    K.mat("black")
    for x in (38.4, 35.2):
        K.beam((x, -15.7, PAD), (x, -15.7, 6.2), 0.18)
        K.beam((x, -16.2, 6.15), (x, -15.2, 6.15), 0.16)
    K.box((37.2, -14.9, 2.7), (38.6, -13.3, 2.78))
    K.rail([(38.6, -13.3, 2.78), (38.6, -14.9, 2.78), (37.2, -14.9, 2.78)], 1.1, 0.025, 1)
    for x in (37.25, 38.55):
        for y in (-14.85, -13.35):
            K.beam((x, y, PAD), (x, y, 2.7), 0.08)
    K.mat("white").stair((37.9, -12.2, PAD), (37.9, -13.3, 2.75), 0.7)
    # manifold with hand valves, in the shade south of the skid
    z = 2.3
    for y, xs in ((-17.3, (33.3, 35.2)), (-19.4, (34.6, 36.2, 37.4))):
        K.mat("weathered").pipe([(31.8, y, PAD), (31.8, y, z), (38.6, y, z), (38.6, y, PAD)], 0.17, 10)
        for x in xs:
            hand_valve(K, (x, y, z), (1, 0, 0), 0.17)
        K.mat("black")
        for x in (32.5, 38.0):
            K.beam((x, y, PAD), (x, y, z - 0.17), 0.1)
    for x in (32.4, 38.1):
        K.mat("weathered").pipe([(x, -17.3, z), (x, -19.4, z)], 0.14, 10)


def tall_tank(K, x, y, r, base, top, colour="white", dome=0.45):
    """Plain upright tank; top = shoulder, dome = rise of the head as a share of the radius."""
    rise = r * dome
    K.mat(colour).lathe(
        (x, y, base),
        (x, y, top + rise),
        [(0, r)]
        + [
            ((top - base + rise * math.sin(a)) / (top - base + rise), max(r * math.cos(a), 0.02))
            for a in np.linspace(0, math.pi / 2, 9)
        ],
        44,
    )
    K.mat("tankseam")
    for z in np.arange(top - 0.2, base + 1, -3.0):
        K.lathe((x, y, z - 0.012), (x, y, z + 0.012), [(0, r + 0.006), (1, r + 0.006)], 44, False)
    K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, base))


def twin_tank(K, x, y):
    """One of the two tall white tanks at the west end of the south pump row, in the row frame.

    Place, radius, roof, rail, nozzles, the pipe over the roof with its loop at the foot, lugs and stubs:
    late 2026 aerial photos from the north and the east, to about 0.3 m. Guessed: everything on the
    shell below 4 m except the opening in the skirt, and which nozzle is a vent."""
    r = 2.2
    K.mat("white").lathe(
        (x, y, PAD),
        (x, y, 23.2),
        [(0, r)]
        + [((z - PAD) / (23.2 - PAD), q) for z, q in ((22.4, r), (22.7, 2.16), (22.9, 2.08), (23.03, 1.96))]
        + [((23.1 - PAD) / (23.2 - PAD), 1.7), (1, 0.02)],
        48,
    )
    K.mat("tankseam")
    for z in np.arange(4.4, 22, 3.0):
        K.lathe((x, y, z - 0.012), (x, y, z + 0.012), [(0, r + 0.006), (1, r + 0.006)], 48, False)

    def at(a, d, z):
        return V(x + d * math.cos(math.radians(a)), y + d * math.sin(math.radians(a)), z)

    # light rail round the roof with a gap on the south side
    turn = np.linspace(284, 624, 25)
    K.mat("white")
    for z in (23.55, 24.05):
        K.pipe([at(a, 1.93, z) for a in turn], 0.022, 8)
    for a in turn[::3]:
        K.tube(at(a, 1.93, 23.0), at(a, 1.93, 24.05), 0.02, 8)
    # bare nozzles: the feed, the big capped one, two small ones, and a white lamp housing
    K.mat("taupe")
    n1, n2 = V(x - 0.2, y - 1.1, 0), V(x - 0.5, y + 0.1, 0)
    for c, w, h, cap in (
        (n1, 0.33, 23.95, 0.2),
        (n2, 0.4, 23.85, 0.36),
        (V(x - 0.2, y + 0.8, 0), 0.24, 23.6, 0.2),
    ):
        up = V(0, 0, 1)
        K.lathe(c + up * 23.05, c + up * h, [(0, w * 1.1), (0.55, w), (0.8, cap * 1.1), (1, cap)], 22)
    flange(K, n1 + V(0, 0, 23.95), n1 + V(0, 0, 24.1), 0.18, 18)
    K.lathe(n2 + V(0, 0, 23.83), n2 + V(0, 0, 24.15), [(0, 0.36), (0.1, 0.4), (0.9, 0.4), (1, 0.37)], 22)
    K.bolts(n2 + V(0, 0, 24.1), (0, 0, 1), 0.32, 12, 0.08)
    K.mat("steelD").tube(V(x - 1.05, y - 0.1, 23.1), V(x - 1.05, y - 0.1, 23.65), 0.09, 12)
    K.mat("white").tube(V(x - 1.2, y + 1.05, 23.35), V(x - 0.75, y + 1.2, 23.35), 0.17, 14)
    # the pipe: up from the feed nozzle, round over the roof, down the east side, a flat loop at the foot
    e, s, n = x + 2.55, y - 1.05, y + 3.0
    K.mat("taupe")
    swept(
        K,
        [
            n1 + V(0, 0, 24.1),
            (n1[0], n1[1], 25.05),
            (n1[0], y + 0.9, 25.05),
            (e, y + 0.9, 25.05),
            (e, s, 25.05),
            (e, s, 8.3),
            (e, n, 8.3),
            (e, n, 5.85),
            (e, s, 5.85),
            (e, s, 4.15),
        ],
        0.19,
        0.55,
        20,
        8,
    )
    K.mat("flangegrey")
    for z in (20.2, 9.65, 4.2):
        flange(K, (e, s, z - 0.08), (e, s, z + 0.08), 0.19, 18)
    # black clamps that hold it off the shell, and the two posts through the loop
    K.mat("black")
    side = math.sqrt(r * r - 1.05**2)
    for z in (21.5, 17.6, 13.1):
        for dy in (-0.27, 0.27):
            K.beam((x + side - 0.12, s + dy, z), (e + 0.24, s + dy, z), 0.09, 0.12)
        for dx in (-0.24, 0.24):
            K.beam((e + dx, s - 0.31, z), (e + dx, s + 0.31, z), 0.07, 0.1)
        K.cbox((x + side + 0.02, s, z), (0.05, 0.75, 0.4))
    for y1 in (y + 0.62, y + 1.32):
        K.ibeam((e + 0.28, y1, 4.7), (e + 0.28, y1, 9.8), 0.12, 0.12)
        reach = math.sqrt(r * r - (y1 - y) ** 2)
        for z in (4.8, 9.6):
            K.beam((x + reach - 0.05, y1, z), (e + 0.3, y1, z), 0.09, 0.12)
        for z in (5.85, 8.3):
            K.pipe(
                [
                    (e + 0.22, y1, z - 0.22),
                    (e - 0.22, y1, z - 0.22),
                    (e - 0.22, y1, z + 0.22),
                    (e + 0.22, y1, z + 0.22),
                ],
                0.018,
                6,
            )
    for z in (4.8, 9.6):
        K.beam((e + 0.28, y + 0.62, z), (e + 0.28, y + 1.32, z), 0.08, 0.1)
    # thin conduit with clips, down from the rail
    K.mat("steelD").pipe(
        [at(17, 1.93, 23.6), at(17, r + 0.06, 22.9), at(5, r + 0.06, 22.2), at(4, r + 0.06, 3.0)], 0.025, 8
    )
    for z in np.arange(4.0, 22, 1.5):
        K.cbox(at(4, r + 0.03, z), (0.08, 0.14, 0.05))
    # welded lugs: pairs on the east side, two dark columns on the south side
    for z in (21.6, 20.95, 17.5, 13.4):
        for a in (16.5, 36.5):
            c = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
            w = V(-c[1], c[0], 0)
            o = V(x, y, z)
            K.mat("white").hexa(
                [
                    o + c * d + w * q + V(0, 0, h)
                    for h in (-0.16, 0.16)
                    for d, q in ((r - 0.03, -0.16), (r + 0.24, -0.16), (r + 0.24, 0.16), (r - 0.03, 0.16))
                ]
            )
    K.mat("steelD")
    for z in np.arange(8.0, 21.5, 1.45):
        for a in (243, 258):
            K.tube(at(a, r - 0.02, z), at(a, r + 0.07, z), 0.05, 10)
    # flanged stub on the south side, the small pipe loop on the north side
    K.mat("white").tube(at(270, r - 0.1, 21.3), at(270, r + 0.35, 21.3), 0.17, 18)
    blind(K, at(270, r + 0.4, 21.3), (0, -1, 0), 0.17)
    K.mat("taupe")
    swept(
        K,
        [
            (x - 0.35, y + 2.1, 10.5),
            (x - 0.35, y + 3.1, 10.5),
            (x - 0.35, y + 3.1, 8.3),
            (x - 0.35, y + 2.1, 8.3),
        ],
        0.19,
        0.5,
        20,
        8,
    )
    # skirt: opening on the north-east side, outlet elbow on the north-west, manhole towards the lay-by
    K.mat("dark").tube(at(42, r - 0.12, 1.95), at(42, r + 0.03, 1.95), 0.3, 24)
    K.mat("flangegrey").tube(at(151, r - 0.1, PAD + 1.3), at(151, r + 0.05, PAD + 1.3), 0.62, 24)
    K.mat("dark").tube(at(151, r - 0.1, PAD + 1.3), at(151, r + 0.07, PAD + 1.3), 0.5, 24)
    K.mat("taupe")
    swept(K, [at(115, r - 0.2, 2.9), at(115, r + 0.75, 2.9), at(115, r + 0.75, PAD)], 0.24, 0.6, 20, 8)


def twin_tanks(K):
    """The two tall white tanks and the slim open riser between the east one and the rack."""
    twin_tank(K, 42.78, -16.93)
    twin_tank(K, 48.36, -16.85)
    c = (51.35, -19.47)
    open_stack(K, c, 0.2, 10.5, 16.6)
    K.mat("flangegrey")
    flange(K, (*c, 10.3), (*c, 10.5), 0.2, 18)
    black_run(K, [(*c, 10.3), (*c, PAD)], 0.22)
    K.mat("black")
    for z in (4.0, 9.0):
        K.beam((c[0] - 0.3, c[1], z), (c[0] - 0.3, c[1] - 1.6, z), 0.1)
        K.beam((c[0] - 0.3, c[1], z), (c[0] + 0.3, c[1], z), 0.1)


def tank_lines(K):
    """Lines from the two tall tanks to the pair of valve skids beside the spine, in the row frame.

    Seen in the late 2026 aerial photos and solved from two of them to about 0.3 m: both headers, the frame
    over them, the pipes that cross to the southern header, the handwheel and the paired upright bodies.
    Guessed: that these bodies are strainers, everything below 2.5 m, and the posts."""
    # header of the east tank, then the one of the west tank past the east tank's north side
    e, w = (50.91, -17.9), (45.33, -17.98)
    ends = ((54.25, -14.0, 3.79, 0.2), (57.05, -13.55, 3.72, 0.18))
    K.mat("taupe")
    K.tube((*e, 4.15), (*e, 3.79), 0.19, 20)
    x, y, z, r = ends[0]
    swept(
        K,
        [(e[0], -19.3, 2.9), (e[0], -19.3, z), (e[0], y, z), (x, y, z), (x, y, 2.3), (x, -16.6, 2.3)],
        r,
        0.42,
        20,
        8,
    )
    black_run(K, [(e[0], -19.3, 2.9), (e[0], -19.3, PAD)], r + 0.02)
    x, y, z, r = ends[1]
    K.mat("taupe")
    swept(K, [(*w, 4.15), (*w, z), (w[0], y, z), (x, y, z), (x, y, 2.3), (x, -16.6, 2.3)], r, 0.42, 20, 8)
    K.mat("flangegrey")
    for p, q in (
        ((e[0], -17.2, 3.79), (e[0], -17.05, 3.79)),
        ((w[0], -16.9, 3.72), (w[0], -16.75, 3.72)),
        ((52.45, -14.0, 3.79), (52.6, -14.0, 3.79)),
        ((55.1, -13.55, 3.72), (55.25, -13.55, 3.72)),
        ((e[0], -19.3, 2.8), (e[0], -19.3, 2.95)),
    ):
        flange(K, p, q, 0.19, 18)
    # two crossing pipes drop under the headers and join them from below; their south ends share a header
    south, up = -19.5, 3.8
    K.mat("taupe")
    swept(
        K,
        [
            (57.35, south, up),
            (52.7, south, up),
            (52.7, -15.45, up),
            (52.7, -14.8, 3.05),
            (52.7, -14.0, 3.05),
            (52.7, -14.0, 3.65),
        ],
        0.18,
        0.4,
        20,
        8,
    )
    swept(
        K,
        [
            (55.35, south, up),
            (55.35, -15.1, up),
            (55.35, -14.4, 3.0),
            (55.35, -13.55, 3.0),
            (55.35, -13.55, 3.6),
        ],
        0.17,
        0.4,
        20,
        8,
    )
    blind(K, (57.5, south, up), (1, 0, 0), 0.18)
    K.mat("flangegrey")
    for x1 in (52.7, 55.35):
        for y1 in (-18.3, -16.0):
            flange(K, (x1, y1, up), (x1, y1 + 0.14, up), 0.17, 18)
    for x1 in (54.6, 56.2):
        flange(K, (x1, south, up), (x1 + 0.14, south, up), 0.18, 18)
    black_run(
        K,
        [(51.95, -18.85, PAD), (51.95, -18.85, 3.3), (57.7, -18.85, 3.3), (57.7, -18.85, PAD)],
        0.11,
        0.3,
        2.6,
    )
    for x1, y1, top in ((52.7, -17.3, up), (55.35, -17.3, up)):
        t_post(K, x1, y1, top - 0.18, 0.5)
    for x1, y1, top in (
        (53.9, south, up - 0.18),
        (56.7, south, up - 0.18),
        (46.6, -13.55, 3.54),
        (49.6, -13.55, 3.54),
    ):
        t_post(K, x1, y1, top, 0.5, "y")
    # each skid: gate valve on the line from the header, then two upright bodies side by side, and an outlet
    for x, *_ in ends:
        skid_base(K, x - 1.15, x + 0.4, -18.4, -14.7)
        hand_valve(K, (x, -15.35, 2.3), (0, 1, 0), 0.19)
        for x1 in (x - 0.1, x - 0.85):
            K.mat("flangegrey").lathe(
                (x1, -16.6, 1.62),
                (x1, -16.6, 3.12),
                [
                    (0, 0.05),
                    (0.04, 0.17),
                    (0.12, 0.25),
                    (0.72, 0.25),
                    (0.74, 0.33),
                    (0.83, 0.33),
                    (0.85, 0.25),
                    (0.95, 0.17),
                    (1, 0.03),
                ],
                28,
            )
            K.bolts((x1, -16.6, 2.8), (0, 0, 1), 0.295, 12, 0.1)
            K.mat("taupe")
            swept(K, [(x1, -16.6, 2.1), (x1, -17.5, 2.1)], 0.15, 0.3, 18)
            K.mat("flangegrey")
            flange(K, (x1, -17.1, 2.1), (x1, -16.97, 2.1), 0.15, 16)
            K.mat("black")
            for dx, dy in ((-0.2, -0.16), (0.2, -0.16), (0.2, 0.16), (-0.2, 0.16)):
                K.beam((x1 + dx, -16.6 + dy, PAD + 0.2), (x1 + dx, -16.6 + dy, 1.95), 0.05)
        K.mat("taupe")
        swept(K, [(x - 0.1, -17.5, 2.1), (x - 0.85, -17.5, 2.1)], 0.16, 0.3, 18)
        K.tube((x - 0.1, -16.35, 2.3), (x - 0.85, -16.35, 2.3), 0.15, 18)
        swept(K, [(x - 0.48, -17.5, 2.1), (x - 0.48, -18.15, 2.1), (x - 0.48, -18.15, PAD)], 0.16, 0.3, 18)
    # frame that both headers hang from
    K.mat("black")
    for y1 in (-14.5, -12.95):
        K.ibeam((51.75, y1, PAD), (51.75, y1, 4.25), 0.15, 0.15)
        K.cbox((51.75, y1, PAD + 0.02), (0.3, 0.3, 0.04))
    K.beam((51.75, -14.65, 4.32), (51.75, -12.8, 4.32), 0.15, 0.15)
    for _, y1, z, r in ends:
        a = r + 0.02
        K.pipe(
            [
                (51.75, y1 - a, 4.3),
                (51.75, y1 - a, z),
                (51.75, y1, z - a),
                (51.75, y1 + a, z),
                (51.75, y1 + a, 4.3),
            ],
            0.018,
            6,
        )


def head_rack_arches(K):
    """Two bare bends over the south edge of the head rack, and the branch on its upper pipe.

    Place and height from two late 2026 aerial photos, to about 0.2 m; where the legs end is a guess."""
    for x, top in ((55.75, 6.75), (56.6, 6.9)):
        K.mat("taupe")
        swept(K, [(x, -9.25, 4.9), (x, -9.25, top), (x, -7.82, top), (x, -7.82, 5.5)], 0.17, 0.62, 20, 10)
        K.mat("flangegrey")
        flange(K, (x, -7.82, 5.36), (x, -7.82, 5.5), 0.17, 18)
        flange(K, (x, -9.25, 4.76), (x, -9.25, 4.9), 0.17, 18)
        black_run(K, [(x, -7.82, 5.36), (x, -7.82, PAD)], 0.19)
        black_run(K, [(x, -9.25, 4.76), (x, -9.25, PAD)], 0.19)
    x, z = 50.3, Z_TOP
    tee(K, (x, -6.1, z), (1, 0, 0), 0.33)
    K.mat("taupe")
    swept(K, [(x, -6.1, z), (x, -4.15, z), (x, -4.15, 7.7)], 0.24, 0.6, 20, 8)
    K.mat("flangegrey")
    flange(K, (x, -4.15, 7.56), (x, -4.15, 7.72), 0.24, 18)
    black_run(K, [(x, -4.15, 7.56), (x, -4.15, PAD)], 0.26)


def vaporiser(K, u, v, wide, deep, top, braced=4, tubes=11, foot=2.0, rails=()):
    """Ambient vaporiser: a bundle of upright finned tubes in a light braced frame, top at height top.

    wide and deep are the frame's sides along x and y; braced = number of frame panels with crossed braces,
    counted from the foot (0 for the plain single units); foot = lower end of the fins; rails = heights of the
    cross rails where they are not evenly spaced. Legs, comb rails, panels and the low bent tubes on
    top: ground pictures of 5 November 2026."""
    base = 0.35
    K.mat("concL").box(
        (u - wide / 2 - 0.3, v - deep / 2 - 0.3, 0), (u + wide / 2 + 0.3, v + deep / 2 + 0.3, base)
    )
    K.mat("fins")
    a, b = wide / 2 - 0.12, deep / 2 - 0.12
    m = max(4, round(2 * b / 0.27))
    for i in range(tubes):
        for j in range(m):
            if 0 < i < tubes - 1 and 0 < j < m - 1 and (i + j) % 2:
                continue  # hidden inside the bundle
            x, y = u - a + 2 * a * (i + 0.5) / tubes, v - b + 2 * b * (j + 0.5) / m
            K.beam((x, y, foot), (x, y, top - 0.35), 0.21, 0.025)
            K.beam((x, y, foot), (x, y, top - 0.35), 0.025, 0.21)
    K.mat("alu")
    for i in range(tubes):  # each row of tubes is joined over the top by a bent pipe, and below the fins
        x = u - a + 2 * a * (i + 0.5) / tubes
        for z, k in ((top - 0.4, 0.32), (foot, -0.3)):
            K.pipe(
                [(x, v - b, z), (x, v - b + 0.25, z + k), (x, v + b - 0.25, z + k), (x, v + b, z)], 0.05, 8
            )
    legs = [(u + sx * wide / 2, v + sy * deep / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for q in legs:
        K.beam((*q, base), (*q, top - 0.3), 0.15)
        K.cbox((*q, base + 0.02), (0.34, 0.34, 0.04))
    levels = [foot, *rails, top - 0.3] if rails else np.linspace(foot, top - 0.3, 5)
    for i, z in enumerate(levels):
        if not braced and i in (1, 3):
            continue
        for k in range(4):
            p, q = legs[k], legs[(k + 1) % 4]
            K.beam((*p, z), (*q, z), 0.1, 0.22 if i in (0, 2) else 0.12)
            if i < min(braced, 4):
                cross(K, p, q, z, levels[i + 1], 0.09)
            if i in (0, 2):  # comb of short plates that holds the fins
                n = 9
                for j in range(n):
                    c = V(*p, z - 0.19) + (V(*q, 0) - V(*p, 0)) * (j + 0.5) / n
                    K.cbox(c, (0.09, 0.09, 0.2))
    for k in range(4):  # raking struts between the legs
        p, q = V(*legs[k], 0), V(*legs[(k + 1) % 4], 0)
        for a0, b0 in ((p, q), (q, p)):
            c = a0 + (b0 - a0) * 0.42
            K.beam((*a0[:2], base + 0.15), (*c[:2], foot - 0.1), 0.1)


def vent_silencer(K, u, v):
    """Upright vent with a plate collar inside a black guard frame."""
    K.mat("concD").lathe(
        (u, v, 0.2), (u, v, 4.9), [(0, 0.24), (0.5, 0.24), (0.5, 0.33), (0.97, 0.33), (1, 0.27)], 20
    )
    K.mat("concL").cbox((u, v, 4.0), (1.65, 1.2, 0.06))
    K.mat("black")
    for x in (u - 0.7, u + 0.7):
        for y in (v - 0.5, v + 0.5):
            K.beam((x, y, 0), (x, y, 3.97), 0.11)
        for z in (1.2, 3.92):
            K.beam((x, v - 0.5, z), (x, v + 0.5, z), 0.09)
    for y in (v - 0.5, v + 0.5):
        K.beam((u - 0.7, y, 3.92), (u + 0.7, y, 3.92), 0.09)


def vaporisers(K):
    """Finned vaporisers and the tall tanks between them, in the frame of the south pump row.

    Places, tops and the bare pipes along the outer feet: aerial photos of late 2026 from the north and the
    east, solved together, to about 0.4 m. Shapes: ground pictures of 5 November 2026. The low unit behind
    the single one shows only its top edge. The vents' height was not measured again, so their place is
    right to about 1 m. Where the pipes go at their south ends is a guess."""
    K.frame((*SOUTH, FLOOR), YAW)
    west, east = (54.65, 58.55, 62.45), (94.6, 98.5, 102.4, 106.3)
    for u in west:  # the outer row has two tall crossed panels and plain fins above them
        vaporiser(K, u, 37.65, 2.5, 2.25, 14.7, tubes=10, foot=2.6)
        vaporiser(K, u, 41.5, 2.5, 2.25, 14.7, 2, tubes=10, foot=2.7, rails=(6.2, 10.9))
    for u in east:
        for v in (36.95, 40.75):
            vaporiser(K, u, v, 2.5, 2.25, 13.7, tubes=10, foot=2.5)
    vaporiser(K, 78.1, 39.2, 2.4, 2.2, 9.55, 0, tubes=6)
    K.mat("alu").tube((76.6, 39.4, 9.75), (79.45, 39.4, 9.75), 0.08, 12)
    vaporiser(K, 78.2, 36.4, 2.3, 2.2, 7.5, 0, tubes=8)
    for u, v in ((75.4, 40.0), (81.1, 40.2)):
        vent_silencer(K, u, v)
    # bare manifold along the outer feet of each group, round an elbow at the east end and back to the rack
    # on a black frame; from it an elbow into every unit
    z = 2.75
    for units, v, turn in ((west, 43.1, 64.45), (east, 42.95, 108.65)):
        a = units[0] - 2.2
        K.mat("taupe")
        swept(K, [(a, v, z), (turn, v, z), (turn, 33.9, z), (turn, 33.9, 0)], 0.21, 0.55, 20, 8)
        blind(K, (a - 0.05, v, z), (-1, 0, 0), 0.2)
        swept(
            K,
            [
                (a + 0.55, v, z),
                (a + 0.55, v, z + 0.65),
                (a + 1.35, v, z + 0.65),
                (a + 1.35, v - 0.6, z + 0.65),
            ],
            0.08,
            0.25,
            14,
        )
        K.mat("flangegrey")
        for y in (35.0, 41.3):
            flange(K, (turn, y - 0.08, z), (turn, y + 0.08, z), 0.21, 18)
        for u in units:
            K.mat("flangegrey")
            flange(K, (u - 1.0, v, z), (u - 0.8, v, z), 0.21, 18)
            K.mat("taupe")
            swept(K, [(u + 0.7, v, z), (u + 0.7, v, 1.75), (u + 0.7, v - 0.75, 1.75)], 0.12, 0.3, 14)
        for x in (*(u - 1.7 for u in units), units[-1] + 1.5):
            t_post(K, x, v, z - 0.21, 0.7, "y")
        for y in (35.6, 38.6):
            t_post(K, turn, y, z - 0.21, 0.7)
        K.mat("black")
        corners = [(turn + dx, v - dy) for dx, dy in ((-0.65, 0.4), (0.85, 0.4), (0.85, 1.7), (-0.65, 1.7))]
        for p, q in zip(corners, corners[1:] + corners[:1]):
            K.ibeam((*p, 0), (*p, z - 0.21), 0.14, 0.14)
            K.beam((*p, z - 0.28), (*q, z - 0.28), 0.12, 0.14)
        K.beam((*corners[0], 0.5), (*corners[1], z - 0.4), 0.09)
        K.beam((*corners[2], 0.5), (*corners[1], z - 0.4), 0.09)
    tall_tank(K, 70.61, 37.54, 1.67, 0.35, 18.55, dome=0.12)
    tall_tank(K, 85.5, 36.98, 1.76, 0.35, 15.9)
    # level marks and a thin line down the road side of the white tank, a conduit box at its east edge
    x, y, r = 70.61, 37.54, 1.67

    def at(a, d, z):
        return (x + d * math.cos(math.radians(a)), y + d * math.sin(math.radians(a)), z)

    K.mat("dark")
    for h in np.arange(3.5, 17.5, 1.42):
        K.beam(at(62, r + 0.02, h), at(73, r + 0.02, h), 0.04, 0.06)
    K.mat("steelD").tube(at(66, r + 0.05, 2.2), at(66, r + 0.05, 9.0), 0.04, 10)
    K.mat("white").beam(at(48, r + 0.05, 2.6), at(48, r + 0.05, 18.3), 0.16, 0.1)
    for h in (5.5, 9.5, 13.5):
        K.cbox(at(48, r + 0.07, h), (0.2, 0.2, 0.3))
    K.frame((*SOUTH, 0), YAW)  # heights of the shed are absolute, the eastern group stands down on the lane
    shed(K)
    for k in range(6):
        vaporiser(K, 171.5 - 3.95 * k, 39.6, 2.9, 2.5, 13.6)
    vaporiser(K, 174.9, 36.4, 2.6, 2.4, 9.6, 0, tubes=10)
    tall_tank(K, 180.6, 39.9, 1.95, 0.35, 16.2, "ivory")


def wall_unit(K, x, y, d):
    """Air-conditioning unit on an end wall of the shed: two fans in a sloping top, louvres, cabinet below.

    x: wall face; d: 1 outwards to the east, -1 to the west. Late 2026 aerial photos from the east and the
    south-west; what holds it on the wall is guessed."""
    w, out, top, eave, low = 1.12, 1.7, 5.98, 5.42, 3.62
    prof = [(0, low), (out, low), (out, eave), (0.8, top - 0.03), (0, top)]
    prof = [(x + d * u, z) for u, z in prof]
    K.mat("unitgrey").extr(prof if d > 0 else prof[::-1], y - w, y + w, "y")
    slope = V(d * (out - 0.8), 0, eave - top + 0.03)
    slope /= np.linalg.norm(slope)
    up = V(-slope[2] * d, 0, slope[0] * d)
    for e in (-0.6, 0.6):
        c = V(x + d * 1.23, y + e, top - 0.03 + (eave - top + 0.03) * 0.43 / 0.9) + up * 0.005
        K.mat("dark").tube(c, c + up * 0.012, 0.36, 24)
        K.mat("unitgrey").pipe(
            [
                c + up * 0.03 + 0.37 * (slope * math.cos(a) + V(0, math.sin(a), 0))
                for a in np.linspace(0, 2 * math.pi, 25)
            ],
            0.025,
            6,
        )
        K.mat("grey").tube(c + up * 0.01, c + up * 0.06, 0.09, 14)
        for k in range(5):
            a = 2 * math.pi * k / 5
            t = slope * math.cos(a) + V(0, math.sin(a), 0)
            K.beam(c + up * 0.03 + t * 0.08, c + up * 0.03 + t * 0.33, 0.16, 0.012, up=up)
        K.mat("steelD")
        for r in (0.12, 0.2, 0.28):
            K.pipe(
                [
                    c + up * 0.07 + r * (slope * math.cos(a) + V(0, math.sin(a), 0))
                    for a in np.linspace(0, 2 * math.pi, 17)
                ],
                0.004,
                4,
            )
    f = x + d * out
    K.mat("dark").cbox((f + d * 0.004, y, 4.8), (0.008, 2 * w - 0.16, 1.16))
    K.mat("unitgrey")
    for z in np.arange(4.27, 5.36, 0.12):
        K.beam(
            (f + d * 0.03, y - w + 0.08, z), (f + d * 0.03, y + w - 0.08, z), 0.02, 0.1, up=(d * 0.6, 0, 1)
        )
    for e in (-w + 0.04, 0, w - 0.04):
        K.cbox((f + d * 0.03, y + e, 4.8), (0.06, 0.07, 1.2))
    for e in (-0.55, 0.55):
        K.cbox((f + d * 0.012, y + e, 3.92), (0.024, 1.04, 0.5))
        K.mat("steelD").cbox((f + d * 0.04, y + e * 0.2, 3.92), (0.03, 0.03, 0.16))
        K.mat("unitgrey")
    K.mat("steelD")
    for e in (-w + 0.15, w - 0.15):
        K.beam((x, y + e, low - 0.05), (f - d * 0.1, y + e, low - 0.05), 0.1)


def steps(K, foot, head, wide):
    """Steel stair with open treads about 16 cm apart in height; the rails are drawn by the caller."""
    a, b = V(*foot), V(*head)
    run = V(b[0] - a[0], b[1] - a[1], 0)
    side = V(-run[1], run[0], 0) / np.linalg.norm(run) * wide / 2
    K.mat("black")
    for q in (-side, side):
        K.beam(a + q + V(0, 0, 0.1), b + q - V(0, 0, 0.05), 0.05, 0.24)
    K.mat("steelD")
    m = max(2, round((b[2] - a[2]) / 0.16))
    for i in range(1, m):
        p = a + (b - a) * i / m
        K.beam(p - side, p + side, 0.26, 0.03, up=(0, 0, 1))


def double_door(K, x, y, along, out, w=1.95):
    """Two door leaves with frame, rain bar, light and floor bar; (x, y): middle of the sill on the wall."""
    a, n = V(*along, 0), V(*out, 0)
    c = V(x, y, 3.0)
    h = 2.3
    for e in (-1, 1):
        q = c + a * e * w / 4
        K.mat("shedgrey").beam(q + n * 0.03, q + n * 0.03 + V(0, 0, h), w / 2 - 0.03, 0.05, up=n)
        K.mat("black").beam(
            q + n * 0.08 + V(0, 0, 1) - a * 0.3, q + n * 0.08 + V(0, 0, 1) + a * 0.3, 0.05, 0.05
        )
        K.mat("steelD")
        for z in (0.25, 1.15, 2.05):
            K.cbox(c + a * e * (w / 2 - 0.02) + n * 0.07 + V(0, 0, z), (0.05, 0.05, 0.14))
        K.beam(c + a * e * w / 2 + n * 0.04, c + a * e * w / 2 + n * 0.04 + V(0, 0, h), 0.07)
    K.mat("alu").beam(c + n * 0.065, c + n * 0.065 + V(0, 0, h), 0.05, 0.03, up=n)
    K.beam(
        c - a * (w / 2 + 0.12) + n * 0.07 + V(0, 0, h + 0.05),
        c + a * (w / 2 + 0.12) + n * 0.07 + V(0, 0, h + 0.05),
        0.1,
        0.12,
    )
    K.beam(c - a * w / 2 + n * 0.07, c + a * w / 2 + n * 0.07, 0.08, 0.05)
    p = c + n * 0.08 + V(0, 0, h + 0.36)
    K.mat("white").beam(p - a * 0.2, p + a * 0.2, 0.14, 0.2)


def shed(K):
    """Long shed along the road wall: ribbed roof, doors, landings, stairs and three wall units.

    Roof corners solved from the late 2026 aerial photos from the east and the north, to about 0.1 m at the
    west end and 0.3 m at the east end. The north wall is hidden; posts and braces under the landings are
    guessed."""
    x0, x1, s, n, top = 56.0, 84.35, 51.3, 57.35, 6.7
    K.mat("shedgrey").box((x0, s, PAD), (x1, n, top - 0.08))
    for x in np.arange(x0 + 0.6, x1 - 0.3, 1.2):
        K.box((x - 0.02, s - 0.025, PAD + 0.1), (x + 0.02, s, top - 0.1))
        K.box((x - 0.02, n, PAD + 0.1), (x + 0.02, n + 0.025, top - 0.1))
    K.mat("unitgrey").box((x0 - 0.1, s - 0.1, top - 0.08), (x1 + 0.05, n + 0.1, top))
    ribs = round((x1 - x0) / 0.3)
    for i in range(ribs):
        x = x0 + (i + 0.5) * (x1 - x0) / ribs
        K.box((x - 0.05, s - 0.08, top), (x + 0.05, n + 0.08, top + 0.025))
    for y in (s - 0.1, n + 0.1):
        K.box((x0 - 0.1, y - 0.03, top - 0.2), (x1 + 0.05, y + 0.03, top + 0.04))
    wall_unit(K, x1, 56.05, 1)
    wall_unit(K, x0, 55.95, -1)
    wall_unit(K, x0, 52.9, -1)
    double_door(K, x1, 52.47, (0, 1), (1, 0), 2.2)
    double_door(K, 61.0, s, (1, 0), (0, -1))
    # single door near the south-west corner with its light
    K.mat("steelD").box((57.35, s - 0.05, 2.98), (58.4, s - 0.01, 5.3))
    K.mat("shedgrey").box((57.42, s - 0.075, 3.02), (58.33, s - 0.05, 5.23))
    K.mat("steelD").cbox((58.2, s - 0.1, 4.05), (0.14, 0.05, 0.05))
    K.mat("white").cbox((57.8, s - 0.1, 5.68), (0.4, 0.16, 0.2))
    # east landing, stair down to the north
    e = 88.1
    K.mat("steelD").box((x1, 51.2, 2.9), (e, 53.75, 2.95))
    K.mat("black")
    for y in (51.25, 53.7):
        K.beam((x1, y, 2.82), (e, y, 2.82), 0.1, 0.16)
    for x in (x1 + 0.1, (x1 + e) / 2, e - 0.05):
        K.beam((x, 51.2, 2.82), (x, 53.75, 2.82), 0.1, 0.16)
    for x in (86.0, e - 0.1):
        for y in (51.3, 53.65):
            K.beam((x, y, PAD), (x, y, 2.75), 0.12)
            K.cbox((x, y, PAD + 0.02), (0.3, 0.3, 0.03))
        K.beam((x, 51.3, PAD + 0.2), (x, 53.65, 2.65), 0.07)
        K.beam((x, 53.65, PAD + 0.2), (x, 51.3, 2.65), 0.07)
    K.rail([(x1 + 0.05, 51.25, 2.95), (e - 0.05, 51.25, 2.95), (e - 0.05, 53.7, 2.95)], 1.07, 0.025, 1.3)
    K.rail([(x1 + 0.05, 53.7, 2.95), (e - 1.1, 53.7, 2.95)], 1.07, 0.025, 1.3)
    steps(K, (e - 0.55, 56.9, PAD), (e - 0.55, 53.75, 2.93), 1.0)
    K.mat("black")
    for x in (e - 1.05, e - 0.05):
        K.rail([(x, 53.75, 2.95), (x, 56.9, PAD + 0.1)], 1.0, 0.025, 1.1)
    # south landing in front of both doors, stair down to the east
    a, b, y0 = 56.9, 62.15, 49.8
    K.mat("steelD")
    for y in np.arange(y0 + 0.06, s - 0.02, 0.1):
        K.box((a, y - 0.012, 2.86), (b, y + 0.012, 2.9))
    K.mat("black")
    for y in (y0, s - 0.08):
        K.beam((a, y, 2.8), (b, y, 2.8), 0.08, 0.16)
    for x in np.linspace(a, b, 5):
        K.beam((x, y0, 2.8), (x, s - 0.05, 2.8), 0.08, 0.14)
        K.beam((x, y0, PAD), (x, y0, 2.75), 0.1)
        K.cbox((x, y0, PAD + 0.02), (0.25, 0.25, 0.03))
    K.rail([(a, s - 0.05, 2.9), (a, y0, 2.9), (b, y0, 2.9)], 1.07, 0.025, 1.3)
    steps(K, (66.0, 50.5, PAD), (b, 50.5, 2.88), 0.95)
    K.mat("black")
    for y in (y0 + 0.18, 51.0):
        K.rail([(b, y, 2.9), (66.0, y, PAD + 0.1)], 1.0, 0.025, 1.3)


def road_wall(K):
    """Concrete wall along the road, dark on the road side, with an opening in front of the filling bay.

    Line and opening: aerials of 7 and 13 December 2026; height from the side view of 21 May 2026; joints:
    24 September 2026."""
    h = 4.3
    for line, n in (
        (((10.7, 62.0), (98.6, 62.0)), 12),
        (((122.9, 62.1), (128, 62.1)), 1),
        (((128, 62.1), (170, 62.4)), 6),
        (((170, 62.4), (209, 63.95)), 5),
    ):
        a, b = (V(*q, 0) for q in line)
        d = unit(b - a)
        out = V(-d[1], d[0], 0)  # towards the road
        up = V(0, 0, 1)
        K.mat("concL").beam(a + up * (h / 2 - 0.15), b + up * (h / 2 - 0.15), 0.4, h + 0.3)
        K.mat("dark").beam(a + out * 0.22 + up * h / 2, b + out * 0.22 + up * h / 2, 0.04, h - 0.07)
        for i in range(1, n + 1):
            c = a + (b - a) * i / n
            K.mat("black").beam(
                c + out * 0.23 + up * 0.05, c + out * 0.23 + up * (h - 0.02), 0.06, 0.05, up=out
            )
            K.mat("concD").beam(c - out * 0.2, c - out * 0.2 + up * h, 0.04, 0.03, up=out)


def cold_line(K, pts, r, bare=(), pitch=5.7, first=2.8, n=18):
    """Cold pipe through the racks: black jacket on the straight parts, bare elbows, pale collars in pairs.

    bare: numbers of the legs that have no jacket."""
    P = [V(*p) for p in pts]
    way = [unit(b - a) for a, b in zip(P, P[1:])]
    long = [np.linalg.norm(b - a) for a, b in zip(P, P[1:])]
    cuts = [0.0]
    for i in range(1, len(P) - 1):
        turn = math.acos(max(-1.0, min(1.0, float(way[i - 1] @ way[i]))))
        cuts.append(min(2.8 * r * math.tan(turn / 2), 0.46 * long[i - 1], 0.46 * long[i]))
        K.mat("taupe")
        half = math.tan(max(turn, 0.02) / 2)
        reach = [min(cuts[i] + 0.7 * r, 0.49 * long[j]) for j in (i - 1, i)]
        if turn > 0.02:
            ends = P[i] - way[i - 1] * reach[0], P[i] + way[i] * reach[1]
            swept(K, [ends[0], P[i], ends[1]], r * 0.98, cuts[i] / half, n, 8)
    cuts.append(0.0)

    def collar(p, d):
        K.mat("tan")
        for t in (-0.09, 0.09):
            K.lathe(p + d * (t - 0.05), p + d * (t + 0.05), [(0, r * 1.05), (1, r * 1.05)], n, False)

    for i, d in enumerate(way):
        t0 = cuts[i] + (0.7 * r if i else 0)
        t1 = long[i] - cuts[i + 1] - (0.7 * r if i + 1 < len(way) else 0)
        if t1 - t0 < 0.05:
            continue
        K.mat("taupe" if i in bare else "black").tube(P[i] + d * t0, P[i] + d * t1, r, n)
        if i in bare:
            continue
        if t1 - t0 > 0.6:
            if i:
                collar(P[i] + d * (t0 + 0.05), d)
            if i + 1 < len(way):
                collar(P[i] + d * (t1 - 0.05), d)
        for t in np.arange(t0 + first, t1 - 1.0, pitch):
            collar(P[i] + d * t, d)


def tee(K, c, d, r):
    """Bare piece of a jacketed pipe where a branch goes off; c = middle, d = direction of the pipe."""
    c, d = V(*c), unit(V(*d))
    K.mat("taupe").tube(c - d * 1.7 * r, c + d * 1.7 * r, r * 1.02, 18)
    K.mat("tan")
    for s in (-1, 1):
        q = c + d * s * 1.75 * r
        K.lathe(q - d * 0.05, q + d * 0.05, [(0, r * 1.06), (1, r * 1.06)], 18, False)


def pipe_rack(K, p, q, w, posts, levels, trays=(), cap=None, rust=(), base=PAD):
    """Overhead rack from p to q. posts: places of the leg pairs, levels: tops of the cross beams.

    trays: (offset to the left of the axis, height, half width) of the cable trays; cap: height of the cap
    plates; rust: numbers of the levels whose long beams are bare rusty steel; base: height of the ground."""
    p, q = V(*p, 0), V(*q, 0)
    d = unit(q - p)
    s = V(-d[1], d[0], 0)
    up = V(0, 0, 1)
    head = cap or levels[-1] + 0.6
    for i, t in enumerate(posts):
        c = p + d * t
        for e in (-w / 2, w / 2):
            foot = c + s * e
            K.mat("black").ibeam(foot + up * base, foot + up * head, 0.28, 0.28)
            K.cbox(foot + up * (base + 0.02), (0.55, 0.55, 0.04))
            K.mat("steel")
            for a in (-0.2, 0.2):
                for b in (-0.2, 0.2):
                    K.tube(foot + V(a, b, base + 0.04), foot + V(a, b, base + 0.09), 0.03, 6)
            if head > 8.5:  # bolted joints half way up the tall posts
                for z in (6.54, 7.74):
                    for h in (-0.03, 0.03):
                        K.mat("black").cbox(foot + up * (z + h), (0.4, 0.4, 0.04))
                    K.mat("steel")
                    for a in (-0.16, 0.16):
                        for b in (-0.16, 0.16):
                            K.tube(foot + V(a, b, z - 0.08), foot + V(a, b, z + 0.08), 0.026, 6)
        K.mat("black")
        for z in levels:
            K.ibeam(c - s * w / 2 + up * (z - 0.15), c + s * w / 2 + up * (z - 0.15), 0.22, 0.3)
        if i + 1 < len(posts) and posts[i + 1] - t < 3.4:  # the short bays are the braced ones
            g = p + d * posts[i + 1]
            for e in (-w / 2, w / 2):
                a, b = c + s * e, g + s * e
                K.beam(a + up * (base + 0.3), b + up * (levels[0] - 0.4), 0.12)
                K.beam(b + up * (base + 0.3), a + up * (levels[0] - 0.4), 0.12)
        K.mat("concL")  # pale cap plates
        for e in (-w / 2, w / 2):
            K.cbox(c + s * e + up * (head + 0.02), (0.46, 0.46, 0.04))
    for i, z in enumerate(levels):
        K.mat("rust" if i in rust else "black")
        for e in (-w / 2, w / 2):
            K.ibeam(
                p + d * posts[0] + s * e + up * (z - 0.15),
                p + d * posts[-1] + s * e + up * (z - 0.15),
                0.16,
                0.28,
            )
    for off, z, r in trays:
        a, b = p + d * posts[0] + s * off + up * z, p + d * posts[-1] + s * off + up * z
        K.mat("steelD").beam(a, b, 2 * r, 0.03)
        for e in (-r, r):
            K.beam(a + s * e + up * 0.06, b + s * e + up * 0.06, 0.03, 0.14)
        K.mat("black").beam(a + up * 0.05, b + up * 0.05, 1.5 * r, 0.07)


def bays(a, b, avoid=()):
    """Leg positions with alternating bays of 3.2, 3.2 and 6.1 m as on the wall rack, clear of pipes that
    pass between the legs (avoid)."""
    out, t, k = [], a, 0
    while t <= b:
        near = [x for x in avoid if abs(x - t) < 0.6]
        out.append(near[0] - 0.6 if near and t < near[0] else near[0] + 0.6 if near else t)
        t += (3.2, 3.2, 6.1)[k % 3]
        k += 1
    return out


# Heights of the pipes in the racks: the lower one along the wall and in the feed rack, the upper one from
# the end of the south row along the spine and the tanks' north ends.
Z_WALL, Z_TOP = 7.78, 9.0
STEP = ((82.6, 0.0), (84.4, -0.45))  # both layers move 0.45 m south here


def north_lane(y, z, end):
    """Points of a pipe along the tanks' north ends, from the spine to x = end; y counts west of the step."""
    return [*((x, y + e, z) for x, e in STEP), (end, y - 0.45, z)]


def racks(K):
    """Overhead pipe racks, in the frame of the south pump row (x east along the row, y north).

    Posts, heights, the thick pipes and their corners: late 2026 aerial photos, solved
    together, to about 0.2 m west of x = 84; from there on along the tanks only the sideways places are
    measured and the heights are carried on. What lies on the lower levels is partly hidden: the two pipes at
    6.2 m, the small lines and trays, and where the branches join, are a guess."""
    lv = (4.4, 5.95, 7.45)
    tall = (4.4, 5.95, 7.45, 8.66)
    # along the blast wall
    x = (14.4, 17.6, 23.0, 28.3, 31.5, 39.5, 42.7, 46.0, 52.1, 55.3, 58.5)
    pipe_rack(K, (0, -22.02), (60, -22.02), 3.15, x, lv, [(1.3, 4.45, 0.22)], 8.05)
    # the spine starts as low as the wall rack and goes on 1.1 m higher from the head rack
    pipe_rack(K, (61.92, 0), (61.92, 1), 3.15, (-19.8, -16.7, -13.6), lv, [(1.2, 4.45, 0.22)], 8.05)
    y = (-8.95, -5.1, -1.9, 3.2, 9.6, 14.45, 20.8, 23.05, 29.25)
    pipe_rack(K, (61.7, 0), (61.35, 30), 3.15, y, tall, [(1.2, 4.45, 0.22)], 9.15, (1, 3))
    # head rack over the end of the south row, with a bay to the north for the suction pipes
    x = (31.55, 33.75, 36.0, 40.0, 43.0, 48.3, 51.5, 54.6)
    pipe_rack(K, (0, -7.0), (60, -7.0), 3.2, x, tall, (), 9.15)
    K.mat("black")
    for z in (7.3, 8.5):
        for x in (31.55, 33.75):
            K.beam((x, -5.4, z), (x, -2.25, z), 0.2, 0.28)
        K.beam((31.55, -2.25, z), (33.75, -2.25, z), 0.2, 0.28)
        for y in (-8.6, -5.4):
            K.beam((54.6, y, z), (60.2, y, z), 0.2, 0.28)
    for x in (31.55, 33.75):
        K.mat("black").ibeam((x, -2.25, PAD), (x, -2.25, 9.15), 0.28, 0.28)
        K.cbox((x, -2.25, PAD + 0.02), (0.55, 0.55, 0.04))
        K.mat("concL").cbox((x, -2.25, 9.17), (0.46, 0.46, 0.04))
    # feed rack from the north row to the spine
    x = (44.3, 47.3, 50.35, 53.9, 58.7)
    pipe_rack(K, (0, 31.66), (60, 31.66), 3.22, x, lv, [(0.9, 4.45, 0.2)], 8.15, (2,))
    # along the north ends of the storage tanks
    arms = [x + e for x in STORAGE for e in (0, 0.8)]
    x = bays(65.6, 82.5, arms)
    pipe_rack(K, (0, 32.4), (1, 32.4), 3.2, x, tall, [(0.7, 4.45, 0.3)], 9.15, (1, 3))
    x = bays(85.4, 147.0, arms)
    pipe_rack(K, (0, 31.95), (1, 31.95), 3.2, x, tall, [(0.7, 4.45, 0.3)], 9.15, (1, 3))
    rack_pipes(K)


def rack_pipes(K):
    """The pipes on the racks, each from end to end; see racks() for what is measured."""
    r, z, top = 0.33, Z_WALL, Z_TOP
    # suction of the south row: from the tanks along the spine, over a hump to the row's end and down
    cold_line(
        K,
        [
            (31.1, 2.1, 2.2),
            (33.15, 2.1, 2.2),
            (33.15, 2.1, top),
            (33.15, -6.1, top),
            (52.2, -6.1, top),
            (53.3, -6.1, top + 0.75),
            (54.1, -6.1, top + 0.75),
            (55.2, -6.1, top),
            (61.2, -6.1, top),
            (60.75, 33.5, top),
            *north_lane(33.5, top, 147.1),
            (147.1, 43.18, 8.0),
            (149.9, 43.18, 8.0),
        ],
        r,
        (0, 4, 5, 6, 10),
    )
    # its second suction pipe branches off the thick pipe of the spine
    cold_line(
        K,
        [
            (31.1, 3.4, 3.1),
            (32.35, 3.4, 3.1),
            (32.35, 3.4, z),
            (32.35, -6.35, z),
            (62.6, -6.35, z),
        ],
        0.3,
        (0,),
    )
    tee(K, (62.6, -6.35, z), (0, 1, 0), r)
    # discharge of the south row: up from the inner header, round to the wall and west to the second skid
    cold_line(
        K,
        [
            (31.7, -6.9, Z_DISCHARGE),
            (32.4, -6.9, Z_DISCHARGE),
            (33.6, -7.35, z),
            (61.25, -7.35, z),
            (61.4, -20.95, z),
            (30.8, -20.95, z),
        ],
        r,
        (0, 1),
    )
    # two overhead bends south of the row's end: one from the outer header, one from the discharge pipe
    cold_line(
        K,
        [
            (31.7, -7.8, Z_DISCHARGE),
            (33.0, -7.8, Z_DISCHARGE),
            (34.2, -7.8, 6.72),
            (36.8, -7.8, 6.72),
            (36.8, -9.4, 6.72),
            (36.8, -9.4, 2.4),
            (33.9, -9.4, 2.4),
            (33.9, -9.4, PAD),
        ],
        0.29,
        (0, 1, 3),
    )
    cold_line(
        K,
        [(38.7, -7.35, z), (38.7, -9.4, z), (38.7, -9.4, 1.95), (35.6, -9.4, 1.95), (35.6, -9.4, PAD)],
        0.29,
        (0,),
    )
    tee(K, (38.7, -7.35, z), (1, 0, 0), r)
    K.mat("flangegrey")
    for p, q in (
        ((33.15, -0.8, top), (33.15, -0.55, top)),
        ((55.7, -6.1, top), (55.95, -6.1, top)),
        ((36.8, -9.4, 5.45), (36.8, -9.4, 5.25)),
        ((38.7, -9.4, 6.1), (38.7, -9.4, 5.9)),
    ):
        flange(K, p, q, r, 20)
    # wall to spine to tanks: the outer pipe in the upper layer and one in the layer below it
    cold_line(
        K,
        [
            (17.4, -22.6, z),
            (62.75, -22.6, z),
            (62.4, 32.0, z),
            *north_lane(32.0, z, 144.6),
        ],
        r,
        (3,),
    )
    low = 6.28
    cold_line(
        K,
        [
            (13.4, -22.5, PAD),
            (13.4, -22.5, low),
            (62.3, -22.5, low),
            (61.95, 32.3, low),
            *north_lane(32.3, low, 147.0),
            (147.0, 42.8, 5.9),
        ],
        r,
        (4,),
    )
    # supply of the valve skids, on to the tanks
    cold_line(
        K,
        [
            (15.2, -21.0, low - 0.06),
            (61.0, -21.0, low - 0.06),
            (60.7, 33.45, low - 0.06),
            *north_lane(33.45, low - 0.06, 145.6),
            (145.6, 31.85, low - 0.06),
        ],
        0.27,
        (3,),
    )
    tee(K, (145.6, 31.85, low), (1, 0, 0), r)
    # two thinner pipes come up beside the first tank and run on the top of the spine
    thin = top - 0.11
    for x, y, lane, end in ((61.98, -6.45, 32.28, 148.5), (62.53, -5.6, 31.43, 142.4)):
        last = [(143.7, 31.55, z)] if end < 147 else [(148.5, 42.37, 8.0), (149.5, 42.37, 8.0)]
        pts = [
            (64.95, y, PAD),
            (64.95, y, thin),
            (x, y, thin),
            (x - 0.43, lane, thin),
            *north_lane(lane, thin, end),
            *last,
        ]
        cold_line(K, pts, 0.22, (5,), first=3.6)
        K.mat("flangegrey")
        flange(K, (x + 1.1, y, thin), (x + 1.3, y, thin), 0.22, 18)
    K.mat("taupe").lathe((149.4, 42.37, 8.0), (149.9, 42.37, 8.0), [(0, 0.22), (0.9, 0.37), (1, 0.37)], 20)
    tee(K, (143.7, 31.55, z), (1, 0, 0), r)
    feed_pipes(K)
    small_lines(K)


def feed_pipes(K):
    """North row to spine: suction, and the discharge headers that join it. The west part of the discharge
    pipe and its two bends over the exchangers: late 2026 aerial photos."""
    z, r = Z_WALL, 0.3
    cold_line(
        K,
        [
            (39.9, 34.96, 2.2),
            (40.55, 34.96, 2.2),
            (40.55, 31.9, 2.2),
            (40.55, 31.9, z),
            (60.7, 31.9, z),
            (60.7, 31.9, 6.22),
        ],
        0.33,
        (0, 1),
    )
    tee(K, (60.7, 31.9, 6.22), (0, 1, 0), 0.27)
    y0 = 25.96
    cold_line(
        K,
        [
            (38.3, y0, Z_DISCHARGE),
            (39.4, y0, Z_DISCHARGE),
            (40.25, 27.2, z),
            (40.25, 30.93, z),
            (48.6, 30.93, z),
            (48.6, 29.1, 7.2),
            (48.6, 29.1, 3.55),
        ],
        r,
        (0, 4),
    )
    y0 = 25.06
    cold_line(
        K,
        [
            (38.3, y0, Z_DISCHARGE),
            (39.6, y0, Z_DISCHARGE),
            (41.2, 26.3, z),
            (41.2, 27.3, z),
            (41.85, 28.2, z),
            (41.85, 30.93, z),
        ],
        r * 0.98,
        (0, 3),
    )
    tee(K, (41.85, 30.93, z), (1, 0, 0), r)
    cold_line(
        K,
        [
            (61.95, 30.93, low := 6.28),
            (61.95, 30.93, z),
            (50.5, 30.93, z),
            (49.75, 30.2, z),
            (49.75, 28.95, z),
            (49.75, 28.95, 1.8),
            (49.75, 27.9, 1.8),
            (49.75, 27.9, PAD),
        ],
        r,
        (0, 2, 3),
    )
    tee(K, (61.95, 30.93, low), (0, 1, 0), 0.33)
    K.mat("flangegrey")
    for p, q in (
        ((41.1, 30.93, z), (41.3, 30.93, z)),
        ((48.6, 29.1, 6.3), (48.6, 29.1, 6.1)),
        ((49.75, 28.95, 6.95), (49.75, 28.95, 6.75)),
        ((49.75, 28.95, 3.7), (49.75, 28.95, 3.5)),
    ):
        flange(K, p, q, r, 20)
    for x, y in ((40.25, 28.4), (41.2, 26.8)):
        t_post(K, x, y, z - r, 0.6)


def small_lines(K):
    """Bare lines on the lowest level of the racks (a guess, like everything down there)."""
    z = 4.6
    for pts, r, colour in (
        (
            [
                (16.6, -21.75, PAD),
                (16.6, -21.75, z),
                (61.3, -21.75, z),
                (60.95, 33.2, z),
                *north_lane(33.2, z, 146.4),
                (146.4, 32.75, FLOOR),
            ],
            0.2,
            "steel",
        ),
        (
            [
                (61.95, -18.9, FLOOR),
                (61.95, -18.9, z - 0.05),
                (61.6, 32.6, z - 0.05),
                *north_lane(32.6, z - 0.05, 145.7),
                (145.7, 32.15, FLOOR),
            ],
            0.15,
            "white",
        ),
        ([(34.7, -7.0, PAD), (34.7, -7.0, z), (61.2, -7.0, z)], 0.2, "steel"),
        ([(43.4, 31.3, PAD), (43.4, 31.3, z), (60.97, 31.3, z)], 0.2, "steel"),
    ):
        K.mat(colour)
        swept(K, pts, r, 3 * r, 14, 6)
        if colour == "white":
            continue
        K.mat("steel")
        for a, b in zip(pts, pts[1:]):
            a, b = V(*a), V(*b)
            length = np.linalg.norm(b - a)
            d = (b - a) / length
            for t in np.arange(3.0, length - 2.0, 12.6):
                flange(K, a + d * (t - 0.1), a + d * (t + 0.1), r, 12)


def rack_east(K):
    """The rack along the tanks' north ends steps north round the tower group and runs on past the east tanks.

    Line, ends and the heights of the three thick pipes: aerials of 7 and 13 December 2026, solved together.
    Frames, thin pipes and their order from top to bottom: ground pictures of 5 November 2026, scaled by the
    thick pipe, to about 0.2 m."""
    p, q = V(149.8, 42.77, 0), V(284.8, 44.71, 0)
    d = unit(q - p)
    s, up = V(-d[1], d[0], 0), V(0, 0, 1)
    length = np.linalg.norm(q - p)
    for off, z, r, kind in (
        (0.4, 8.0, 0.37, "black"),
        (-0.4, 8.0, 0.37, "black"),
        (0, 5.9, 0.48, "black"),
        (-1.15, 6.4, 0.13, "black"),
        (1.0, 5.15, 0.09, "taupe"),
        (0.72, 4.9, 0.07, "taupe"),
        (0.4, 4.9, 0.09, "taupe"),
        (0.95, 4.25, 0.18, "black"),
        (0.2, 4.25, 0.12, "taupe"),
    ):
        a, b = p + s * off + up * z, q + s * off + up * z
        if r == 0.48:
            b = b - d * 7.1  # farm1.py goes on from here
        K.mat(kind).tube(a, b, r, 20 if r > 0.3 else 12)
        if r == 0.37:
            K.mat("taupe").lathe(b, b + d * 0.3, [(0, r), (0.5, r * 0.85), (1, 0.05)], 20)
        for x in np.arange(
            2.6 + r, length - (7.5 if r == 0.48 else 0.5), 6.1
        ):  # bare weld collars on the jackets
            if kind == "black":
                K.mat("taupe").lathe(
                    a + d * (x - 0.2), a + d * (x + 0.2), [(0, r + 0.012), (1, r + 0.012)], 20, False
                )
                if r == 0.48 and int(x) % 2:
                    flange(K, a + d * (x + 0.3), a + d * (x + 0.55), r * 0.86, 24)
    a = p - s * 0.75 + up * 4.22
    K.mat("steelD").beam(a, a + d * length, 0.5, 0.04)
    for e in (-0.25, 0.25):
        K.beam(a + s * e + up * 0.06, a + s * e + up * 0.06 + d * length, 0.03, 0.14)
    w = 1.55
    for x in np.arange(1.0, length - 2, 12.0):
        c = p + d * x
        K.mat("black")
        for e in (-w, w):
            top = 8.7 if e > 0 else 7.8
            for k in (0, 2.0):
                f = c + d * k + s * e
                K.beam(f, f + up * top, 0.2)
                K.cbox(f + up * 0.05, (0.5, 0.5, 0.06))
                K.beam(
                    f + up * 0.35, c + d * 1.0 + s * e + up * 3.8, 0.14
                )  # the two braces meet in the middle
            for z in (3.9, 4.7, 6.15, 7.45):
                K.beam(c + s * e + up * z, c + s * e + up * z + d * 2.0, 0.14, 0.2)
        for k in (0, 2.0):
            for z, h in ((3.92, 0.3), (4.7, 0.2), (5.28, 0.24), (7.48, 0.28)):
                K.ibeam(c + d * k - s * w + up * z, c + d * k + s * w + up * z, 0.2, h)
            K.beam(c + d * k - s * w + up * 6.18, c + d * k - s * 0.7 + up * 6.18, 0.14)
    # the step north from the rack in front of the west tanks; its pipes are in rack_pipes()
    K.mat("black").tube((147.0, 42.8, 5.9), (150.0, 42.8, 5.9), 0.48, 20)
    for y, top in ((38.0, 8.1), (41.0, 7.83)):
        for x in (146.2, 149.4):
            K.ibeam((x, y, FLOOR), (x, y, 9.1), 0.22, 0.22)
        for z in (5.45, top):
            K.ibeam((146.2, y, z - 0.15), (149.4, y, z - 0.15), 0.2, 0.3)
    # bundle of cable trays that comes down on the road side: ground picture and 13 December aerial
    for i in range(5):
        x = 136.9 + 0.62 * i
        path = [V(x, 33.7, 5.5), V(x, 38.1, 5.5), V(x, 38.8, 4.8), V(x, 38.8, FLOOR)]
        for a, b in zip(path, path[1:]):
            n = unit(V(0, a[2] - b[2], b[1] - a[1]))
            K.mat("steelD")
            for e in (-0.22, 0.22):
                K.beam(a + V(e, 0, 0), b + V(e, 0, 0), 0.03, 0.12, up=n)
            K.mat("black").beam(a - n * 0.02, b - n * 0.02, 0.36, 0.06, up=n)


# middle of each big storage tank, metres east of the south row's west-most motor along the row direction
STORAGE = [68.55, 75.38, 82.08, 91.25, 97.78, 104.33, 111.03, 117.73, 125.48, 132.03, 138.73, 145.43]
STORAGE += [151.74, 157.91]
STACKS = [188.86, 195.0, 201.15, 207.3]  # white tanks with a vent stack at the north end
BANDED = [213.5, 219.7]  # beige, with stiffening rings; not connected to anything
ARMS = [225.79, 231.98, 238.15, 244.26]  # white tanks fed from the rack by an arm
AXIS = 6.7  # height of every long tank's middle line
FLOOR = 1.3  # the tanks stand on a raised slab, level with the pump pad


def long_tank(K, x, n, colour="white", rings=False, south=None):
    """Storage tank 6.1 m wide and 48.9 m long, north tip at y = n, on two pairs of pedestals.

    Length, supports and height: aerial of 7 December 2026 (its camera was solved from ten tanks, about 1 px
    left over). Lifting brackets and round covers: aerial of 13 December 2026. The frame's origin has to lie
    on the slab the tank stands on."""
    r, z, s = 3.05, AXIS - FLOOR, n - 48.9 if south is None else south  # the frame lies on the slab
    K.mat(colour).tank((x, n, z), (x, s, z), r, 0.45, 40)
    for i in range(6):  # round caps in an arc on the north head: ground pictures of 5 November 2026
        a = math.radians(-34 + 13.6 * i)
        q = V(x + 2.05 * math.sin(a), n - 1.37 * (1 - math.sqrt(1 - (2.05 / r) ** 2)), z + 2.05 * math.cos(a))
        K.tube(q - V(0, 0.15, 0), q + V(0, 0.12, 0), 0.18, 16)
    for y in (n - 10.9, n - 37.5):
        K.mat(colour).lathe((x, y - 0.04, z), (x, y + 0.04, z), [(0, r + 0.012), (1, r + 0.012)], 40, False)
        for e in (-1, 1):
            K.mat(colour).beam(
                (x + e * 1.75, y, z - 3.5), (x + e * 2.32, y, z - 1.75), 0.2, 0.95, up=(e, 0, 0)
            )
            K.cbox((x + e * 1.75, y, z - 3.5), (0.8, 1.05, 0.06))
            K.mat("dark").tube((x + e * 1.75, y, 0.1), (x + e * 1.75, y, z - 3.52), 0.36, 18)
            K.cbox((x + e * 1.75, y, 0.05), (1.05, 1.05, 0.1))
            K.bolts((x + e * 1.75, y, 0.08), (0, 0, 1), 0.44, 8, 0.05, 0.06)
            out, up = V(e * 0.76, 0, 0.65), V(-e * 0.65, 0, 0.76)  # bracket on the shoulder, 40 deg up
            c = V(x, y, z) + out * r
            K.mat("steelD").beam(c - up * 0.3, c + up * 0.12, 0.05, 0.5, up=out)
            K.beam(c - out * 0.02, c + out * 0.34, 0.34, 0.06, up=up)
            K.beam(c + out * 0.3 - V(0, 0.25, 0), c + out * 0.3 + V(0, 0.25, 0), 0.12, 0.05, up=out)
            c = V(x, y - 0.35, z) + V(e * 0.5, 0, 0.866) * r
            K.mat(colour).tube(c, c + V(e * 0.5, 0, 0.866) * 0.05, 0.24, 16)
    if rings:
        for i in range(16):
            y = s + 4.2 + 2.68 * i
            K.mat("dark").lathe((x, y - 0.05, z), (x, y + 0.05, z), [(0, r + 0.05), (1, r + 0.05)], 40, False)
        for v in (-9.57, -3.46, 1.81, 9.86, 16.75, 22.09, 28.07):
            K.mat("rust").box((x - 0.24, v - 0.22, z + r - 0.03), (x + 0.24, v + 0.22, z + r + 0.32))
        for u, h in ((-1.6, 3.2), (-0.9, 3.8), (0, 3.1), (0.5, 4.4), (1.2, 3.5), (1.8, 3.9)):  # capped stubs
            K.mat("steel").tube((x + u, n - 0.5, h), (x + u, n + 0.45, h), 0.07, 10)
            K.tube((x + u, n + 0.45, h), (x + u, n + 0.52, h), 0.13, 10)


def head_pipes(K, x, n):
    """Thin pipes out of the lower half of a north head, down into a low black rack of valves and pipes."""
    end = n + 1.1
    K.mat("steel")
    for i in range(8):
        u = -1.75 + 0.5 * i
        h = AXIS - FLOOR - math.sqrt(max(2.75**2 - u * u, 0.5)) + 0.35
        swept(
            K, [(x + u, n - 0.6, h), (x + u, end + 0.06 * (i % 3), h), (x + u, end, 1.3)], 0.06, 0.45, 10, 4
        )
        K.tube((x + u, n - 0.02, h), (x + u, n + 0.06, h), 0.12, 10)
    K.mat("black")
    for u in (-2.2, 0, 2.2):
        for y in (end - 0.35, end + 1.5):
            K.beam((x + u, y, 0), (x + u, y, 1.9), 0.12)
        for z in (0.4, 1.9):
            K.beam((x + u, end - 0.35, z), (x + u, end + 1.5, z), 0.1)
    for y, z, r in (
        (end, 1.25, 0.13),
        (end + 0.55, 1.0, 0.18),
        (end + 1.1, 1.3, 0.13),
        (end + 0.5, 0.55, 0.15),
    ):
        K.tube((x - 2.3, y, z), (x + 2.3, y, z), r, 14)
    for i in range(7):  # hand valves and actuators, too dense to tell apart in the pictures
        u = -1.8 + 0.6 * i
        K.tube((x + u, end + 0.1, 1.05), (x + u, end + 1.25, 1.2), 0.06, 10)
        K.cbox((x + u, end + 0.75 + 0.2 * (i % 2), 1.55), (0.2, 0.24, 0.34))


def container(K, x, y, length, top):
    """Freight container 2.44 m wide along y, with its corner at (x, y) and a ribbed roof."""
    w, z = 2.44, top - 2.6
    K.mat("ivory").box((x + 0.03, y + 0.03, z + 0.1), (x + w - 0.03, y + length - 0.03, top - 0.05))
    for i in range(round(length / 0.28) - 1):
        v = y + 0.28 * (i + 1)
        K.box((x + 0.1, v - 0.07, top - 0.05), (x + w - 0.1, v + 0.07, top - 0.01))
        for u in (x, x + w - 0.03):
            K.box((u, v - 0.07, z + 0.2), (u + 0.03, v + 0.07, top - 0.15))
    for u in (x + 0.06, x + w - 0.06):
        K.beam((u, y, top - 0.06), (u, y + length, top - 0.06), 0.12)
        K.beam((u, y, z + 0.08), (u, y + length, z + 0.08), 0.12, 0.16)
        for v in (y + 0.08, y + length - 0.08):
            K.beam((u, v, 0), (u, v, top), 0.16)


def storage(K):
    """The fourteen long tanks next to the pumps, in the frame of the south pump row.

    Places: early 2026 public aerial for the first twelve, aerial of 7 December 2026 for the last two; the
    spacing agrees with the aerial of 13 December 2026 to about 2 %. Colours, arms, vent posts and the things
    in the gap after the third tank: 13 December. The number of thin pipes per head is right to about two."""
    K.frame((*SOUTH, FLOOR), YAW)  # everything here is measured from the slab
    for i, x in enumerate(STORAGE):
        n = 27.3
        paint = "ivory" if i < 3 else "beige" if i < 8 else "linen" if i < 12 else "white"
        long_tank(K, x, n, paint)
        # arm from the rack: jacketed pipe, bare elbow and riser down to the pipes under the head
        y, z = 32.0 if x < 83 else 31.55, Z_WALL - FLOOR
        jacketed(K, [(x, y, z), (x, 29.6, z)], 0.24, 1.0)
        tee(K, (x, y, z), (1, 0, 0), 0.33)
        K.mat("steel")
        swept(K, [(x, 29.6, z), (x, 28.95, z), (x, 28.95, 1.0)], 0.24, 0.6, 16)
        flange(K, (x, 28.95, 2.7), (x, 28.95, 2.48), 0.22, 14)
        z = 6.28 - FLOOR
        swept(K, [(x + 0.8, y + 0.3, z), (x + 0.8, 29.3, z), (x + 0.8, 29.3, 1.2)], 0.1, 0.3, 12)
        head_pipes(K, x, n)
        hand_valve(K, (x + 1.25, 29.6, 0.7), (1, 0, 0), 0.14)
        K.mat("black").tube((x - 2.6, 28.5, 0), (x - 2.6, 28.5, 7.4), 0.09, 12)  # vent post beside the head
        K.tube((x - 2.6, 28.5, 7.4), (x - 2.6, 28.5, 7.5), 0.15, 12)
    # in the gap: a 20 foot container, two upright vessels, a 40 foot unit with three fans and a long cabinet
    container(K, 84.9, -1.85, 5.9, 2.7)
    for x, y in ((86.0, 5.7), (87.0, 7.5)):
        K.mat("ivory").lathe(
            (x, y, 0.7), (x, y, 5.1), [(0, 0.05), (0.07, 0.6), (0.9, 0.6), (0.97, 0.4), (1, 0.02)], 24
        )
        K.mat("steelD")
        for i in range(3):
            q = (x + 0.45 * math.cos(2.1 * i + 0.4), y + 0.45 * math.sin(2.1 * i + 0.4))
            K.beam((*q, 0), (*q, 1.2), 0.1)
        K.mat("steel").pipe([(x, y, 5.05), (x, y, 5.35), (x + 0.85, y, 5.35), (x + 0.85, y, 0.6)], 0.05, 10)
    container(K, 85.1, 11.2, 12.1, 2.9)
    for y in (12.5, 13.9, 15.25):
        K.mat("alu").box((85.65, y - 0.6, 2.9), (86.8, y + 0.6, 3.35))
        K.mat("dark").tube((86.2, y, 3.35), (86.2, y, 3.45), 0.5, 24)
        K.mat("steel").tube((86.2, y, 3.45), (86.2, y, 3.5), 0.14, 14)
        for i in range(5):
            q = V(math.cos(1.257 * i), math.sin(1.257 * i), 0)
            K.beam(V(86.2, y, 3.47) + q * 0.12, V(86.2, y, 3.47) + q * 0.46, 0.14, 0.02, up=(0, 0, 1))
    K.mat("grey").box((85.7, 18.9, 2.9), (86.85, 23.1, 4.15))
    for i in range(1, 6):
        K.mat("dark").box((85.69, 18.88 + 0.7 * i, 2.9), (86.86, 18.92 + 0.7 * i, 4.16))
    K.frame((*SOUTH, 0), YAW)


def lane(K, us, vs):
    """Concrete at the level of the road lane; it lies on the sloping ground sheet of pad1.py."""
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    points = [
        (u, v, max(0.02, 0.06 + ground(SOUTH[0] + u * c - v * s, SOUTH[1] + u * s + v * c)))
        for v in vs
        for u in us
    ]
    n = len(us)
    quads = [(i, i + 1, i + n + 1, i + n) for i in range(len(points) - n) if i % n < n - 1]
    K.mat("pad").add(points, quads)


def precast_wall(K, p, q, h):
    """Row of cast wall panels, thick at the foot, with bare steel strips over the joints.

    Shape: ground pictures of 5 November 2026."""
    p, q = V(*p, 0), V(*q, 0)
    d = unit(q - p)
    s, up = V(-d[1], d[0], 0), V(0, 0, 1)
    n = round(np.linalg.norm(q - p) / 2.45)
    for i in range(n):
        a, b = p + (q - p) * i / n + d * 0.02, p + (q - p) * (i + 1) / n - d * 0.02
        ends = [[c - s * 0.45, c + s * 0.45, c + s * 0.15 + up * h, c - s * 0.15 + up * h] for c in (a, b)]
        K.mat("concL").add(
            ends[0] + ends[1],
            [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)],
        )
        if i:
            K.mat("steel")
            for e in (-1, 1):
                c = p + (q - p) * i / n
                K.beam(c + s * 0.455 * e + up * 0.05, c + s * 0.155 * e + up * (h - 0.05), 0.12, 0.02, up=s)


def east_yard(K):
    """Everything east of the big gap (x > 180) and its ground, in the frame of the south pump row.

    Aerial of 7 December 2026, checked with the one of 13 December. Heights of the kerb and the posts and the
    feet of the wide tanks are a guess; parked skids, lifts and containers are left out."""
    rack_east(K)
    K.frame((*SOUTH, FLOOR), YAW)  # tanks and everything between them stand on the raised slab
    for x in STACKS + ARMS + BANDED:
        long_tank(K, x, 34.1, "beige" if x in BANDED else "white", x in BANDED)
    for x in STACKS:  # vent stack on a black frame, sloping pipe to the rack
        head_pipes(K, x, 34.1)
        K.mat("steel").lathe((x, 39.9, 5.7), (x, 39.9, 9.4), [(0, 0.2), (0.93, 0.2), (1, 0.07)], 14)
        swept(
            K, [(x, 39.9, 5.75), (x - 0.1, 40.6, 5.5), (x - 0.5, 42.0, 4.6), (x - 0.5, 42.7, 4.6)], 0.17, 0.6
        )
        flange(K, (x, 39.9, 6.0), (x, 39.9, 6.16), 0.2, 14)
        K.mat("black")
        legs = [(x + a, 39.9 + b) for a, b in ((-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4))]
        for i, q in enumerate(legs):
            K.beam((*q, 0), (*q, 5.6), 0.1)
            for z in (0.5, 2.2, 3.9, 5.55):
                K.beam((*q, z), (*legs[(i + 1) % 4], z), 0.08)
        for z in (1.3, 2.9, 4.6):
            K.tube((x - 0.75, 39.9, z), (x + 0.75, 39.9, z), 0.13, 12)
            hand_valve(K, (x + 0.55, 39.9, z), (1, 0, 0), 0.1)
        for u in (-1.6, 2.1):  # low valve skids between the stacks, thin pipes over them
            K.mat("black").box((x + u - 0.7, 37.3, 0.15), (x + u + 0.7, 38.7, 0.35))
            K.tube((x + u - 0.6, 38, 0.95), (x + u + 0.6, 38, 0.95), 0.26, 14)
            K.beam((x + u, 38, 0.3), (x + u, 38, 0.8), 0.2)
            K.mat("steel").pipe([(x + u, 38.7, 5.1), (x + u, 41.4, 5.1), (x + u, 41.4, 1.2)], 0.055, 10)
    for x in ARMS:
        head_pipes(K, x, 34.1)
        K.mat("steel")
        swept(K, [(x, 43.0, 6.7), (x, 39.1, 6.7), (x, 39.1, 3.2)], 0.2, 0.65, 14)
        flange(K, (x, 42.2, 6.7), (x, 42.04, 6.7), 0.2, 14)
        K.mat("black").tube((x, 39.1, 0.9), (x, 39.1, 3.25), 0.24, 14)
        K.tube((x, 39.1, 0.9), (x, 36.2, 0.9), 0.2, 14)
        K.beam((x + 0.45, 41.2, 0), (x + 0.45, 41.2, 6.4), 0.14)
        K.beam((x - 0.4, 41.2, 6.4), (x + 0.6, 41.2, 6.4), 0.14)
    for u0, u1 in (
        (STACKS[0] - 3, STACKS[-1] + 3),
        (ARMS[0] - 3, ARMS[-1] + 3),
    ):  # two thin headers over the ends
        for y in (38.7, 39.3):
            K.mat("black").tube((u0, y, 5.1), (u1, y, 5.1), 0.08, 12)
        for x in np.arange(u0 + 1.2, u1, 3.1):
            K.beam((x, 38.5, 0), (x, 38.5, 5.0), 0.1)
            K.beam((x, 38.4, 4.95), (x, 39.6, 4.95), 0.1)
    # two wide tanks and a small one at the east end; the feet are a guess
    z = AXIS + 1.8 - FLOOR
    for x in (264.1, 272.6):
        K.mat("ivory").tank((x, 37.0, z), (x, 4.9, z), 3.9, 0.55, 44)
        for y in (11, 20.3, 29.6):
            K.lathe((x, y - 0.12, z), (x, y + 0.12, z), [(0, 3.95), (1, 3.95)], 44, False)
            K.mat("dark").box((x - 2.6, y - 0.4, 0), (x + 2.6, y + 0.4, z - 2.85))
            K.mat("ivory")
    K.mat("white").tank((281.9, 25.1, 2.0), (281.9, 13.4, 2.0), 1.6, 0.5, 32)
    for y in (15.8, 22.7):
        K.mat("dark").box((280.7, y - 0.2, 0), (283.1, y + 0.2, 1.1))
    for y in np.arange(-3, 21.6, 1.45):
        if not 7.9 < y < 10.8:
            K.mat("white").tube((247, y, 0), (247, y, 1.35), 0.07, 12)
    K.mat("steelD").rail([(161.2, 18.15, 0), (185.1, 18.15, 0)], 1.1, 0.025, 2.4)
    K.frame((*SOUTH, 0), YAW)
    # raised slab; farm1.py builds the walls along its edge from (185.2, 18.4) north and east
    K.mat("pad").prism(
        [(151.5, -23), (161.2, -23), (161.2, -5.5), (249.5, -5.5), (249.5, 2), (289, 2)]
        + [(289, 43.1), (185.2, 42.2), (185.2, 18.4), (161, 18.4), (161, 36.6), (151.5, 36.6)],
        -1.5,
        FLOOR,
    )
    lane(K, (150, 155, 161, 167, 173, 179, 185, 195, 289), (36.5, 40, 44, 47, 50, 53, 56, 58.9))
    lane(K, (161, 167, 173, 179, 185.2), (18.4, 24, 30, 36.5))
    K.mat("concL").box((160.8, 18.3, -0.2), (185.4, 18.6, FLOOR + 0.08))  # holds the slab back in the gap
    K.box((160.8, 18.3, -0.2), (161.1, 36.6, FLOOR + 0.08))
    precast_wall(K, (174.9, 46.3), (212.5, 47.1), 2.9)
    for x, y in ((213.3, 46.6), (213.3, 47.6), (213.3, 48.6)):
        K.mat("yellow").tube((x, y, 0), (x, y, 1.1), 0.1, 14)


def tube_skid(K, x0, x1, y):
    """Rack of twelve long gas tubes in a white frame, on the pad between the west ends of the pump rows.

    Seen in the target video; place, length and width: aerial of 13 December 2026, solved from sixteen motors,
    to about 0.3 m. Height from both, 1.6 to 1.8 m; the number of layers and the end frame are a guess. A
    second one further east is hidden in the video and not there on 7 December, so it is left out."""
    z, w = PAD, 1.2
    body = [(0, 0.05), (0.01, 0.17), (0.03, 0.245), (0.97, 0.245), (1, 0.1)]
    K.mat("white")
    for i in range(4):
        for k in range(3):
            c = (y + (i - 1.5) * 0.57, z + 0.42 + 0.5 * k)
            K.lathe((x0 + 0.12, *c), (x1 - 0.75, *c), body, 16)
            K.tube((x1 - 0.75, *c), (x1 - 0.5, *c), 0.05, 10)
    for x in (x0, x0 + 3.7, x0 + 7.4, x1 - 0.8, x1):
        for e in (-w, w):
            K.beam((x, y + e, z), (x, y + e, z + 1.72), 0.09)
        for h in (0.1, 1.68):
            K.beam((x, y - w, z + h), (x, y + w, z + h), 0.09, 0.12)
    for e in (-w, w):
        for h in (0.1, 1.68):
            K.beam((x0, y + e, z + h), (x1, y + e, z + h), 0.09, 0.14)
        K.beam((x1, y - e, z + 0.15), (x1, y + e, z + 1.6), 0.07)
    K.mat("steel").tube((x1 - 0.48, y - 1.0, z + 0.95), (x1 - 0.48, y + 1.0, z + 0.95), 0.04, 10)
    for i in range(4):
        q = y + (i - 1.5) * 0.57
        K.tube((x1 - 0.48, q, z + 0.4), (x1 - 0.48, q, z + 1.45), 0.03, 10)


def build():
    K = Kit("GRP_rackfield")
    np.random.default_rng(11)
    up = V(0, 0, 1)
    g = [(101.5, 107.5), (166, 121), (158, 180), (94, 167)]
    o = [(96, 101), (171, 115), (163, 186), (88, 173)]
    K.frame(*PLAN)
    K.mat("pad").add(
        [(*p, 1.3) for p in g] + [(*p, -0.03) for p in o],
        [(0, 1, 2, 3)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
    )
    pump_row(K, NORTH, YAW, 9, 4.033, True, 33.73, 1)
    pump_row(K, SOUTH, YAW, 8, 4.004, False, 31.6, 2)
    exchangers(K)
    booster_exchanger(K, SOUTH, YAW)
    K.frame((*SOUTH, 0), YAW)
    cabinet_stand(K, 10.45, -9.45)
    valve_train(K, 14.7, 0.2, -22.6)
    valve_train(K, 28.1, 19.2, -20.95)
    tank_skid(K)
    K.frame(*PLAN)
    K.frame((*SOUTH, 0), YAW)
    racks(K)
    vaporisers(K)
    road_wall(K)
    storage(K)
    east_yard(K)
    # the raised slab goes on from the pumps under the storage tanks and out to the road wall in the west;
    # farm1.py builds the walls that hold it back along the lay-by
    K.mat("pad").box((50, -24.5, -1.5), (151.5, 36.6, FLOOR - 0.005))
    K.box((50, 36.5, -1.5), (150, 45.1, FLOOR - 0.005))
    K.box((98.8, 45, -1.5), (112, 46.2, FLOOR - 0.005))
    K.box((10.7, 45, -1.5), (98.9, 61.8, FLOOR - 0.005))
    K.prism([(4.7, 45), (10.7, 45), (10.7, 61.8), (4.7, 61.8)], -1.5, [-0.03, 1.29, 1.29, -0.03])
    K.box((3, -24.6, 0), (62, -9, PAD - 0.01))  # the pad runs on flat to the blast wall (1230 s still)
    K.frame(*PLAN)
    # blast wall, west return leg
    # straight on along the storage tanks: NOAA aerial and the 907 s overview
    W = [(110, 101.8), (111.6, 98.2), (114.2, 97.8), (142, 103.55), (262.5, 133.3)]
    K.mat("conc")
    for a, b in zip(W, W[1:]):
        a, b = V(*a, 0), V(*b, 0)
        L = np.linalg.norm(b - a)
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        K.beam(a + up * 4.15, b + up * 4.15, 0.7, 8.3)
        K.mat("concL").panels(
            [
                a + o * 0.36 + up * 0.1,
                b + o * 0.36 + up * 0.1,
                b + o * 0.36 + up * 8.32,
                a + o * 0.36 + up * 8.32,
            ],
            1,
            max(1, round(L / 3)),
            0.1,
            0.035,
            0.03,
            3,
        )
        K.mat("conc")
    K.frame((*SOUTH, 0), YAW)
    twin_tanks(K)
    tank_lines(K)
    head_rack_arches(K)
    tube_skid(K, -2.85, 9.05, 15.8)
    return K.done()
