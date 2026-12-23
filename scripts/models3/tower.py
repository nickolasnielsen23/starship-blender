"""Pad 2 tower.

Local frame: origin (-16.7,17.8,0), yaw -7.5, square to the launch mount (south face y'=0, x' -6.35..6.35,
north +y'). Fitted to 320 panel-joint points and 142 column edges in video f1, f150, f300, f500 and f700
(0.5 px). The dark strip east of the tower in the video is the shaded east face, not a cable tray.
Base, corner posts, top platform, carriage, catch arms and the shape of the arm's hinge and tip: measured in
aerial photos of 7 and 13 December 2026, with cameras solved from the tower's own joints (1 to 5 px); each
function says how well. Where the video shows a part, the video decides its place.
Quick-disconnect arm: deck and gallery lines fitted in the same five frames, shape from a SpaceX still of
11 Dec 2026, top side from RGV Aerial (25 Nov 2026). East face and risers:
RGV Aerial (25 Nov and 16 Dec 2026). Height of the carriage: its shadow on the flats in f700.
"""

import numpy as np

import armparts
import parts
import steelwork
import tower_inside
from kit import COL, Kit, V, unit

COL.update({"postgrey": (0.67, 0.665, 0.66)})  # corner columns, neutral grey in video f300 and f700

W, DP, P0, PITCH, CW = 6.35, 12.4, 13.14, 5.383, 2.0
ORIGIN, YAW = (-16.7, 17.8, 0), -7.5
SW, SE = -4.2, 4.05  # south opening between the columns
ES, EN = 2.23, 10.44  # east opening
XE = 5.62  # x' of the east cladding, set back between the corner posts
WS, WN, NW, NE = 1.2, 9.65, -3.6, 4.95  # west opening (y') and north opening (x')
PANEL = 1.165  # width of a cladding panel
CLAD_S = {9: -2.45, 10: -1.29, 11: -0.14}  # stair-stepped top: level -> x' of the west edge
CLAD_E = {9: 8.7, 10: 7.3, 11: 6.15, 12: 5.0}  # level -> y' of the north edge


def railing(K, pts, h=1.05, post=1.3, r=0.03):
    K.rail(pts, h, r, post, 2)


def bolt_heads(K, points, n, w=0.055):
    """Hexagonal bolt heads standing on a plate. n = outward normal of the plate."""
    n = unit(V(*n))
    for p in points:
        K.tube(V(*p), V(*p) + n * 0.7 * w, w / 2 * 1.15, 6)


def brace(K, p, q, n):
    """Wide-flange brace from p to q, flanges parallel to the face with normal n."""
    for s in (-1, 1):
        K.beam(p + n * 0.15 * s, q + n * 0.15 * s, 0.42, 0.035, up=n)
    K.beam(p, q, 0.03, 0.28, up=n)


def cladding(K, k, a, b, z0, z1, s0, s1):
    """One level of south or east cladding: panels, backing sheet, dark clips along the joint."""
    n = max(1, round((s1 - s0) / PANEL))
    out = V(*b) - V(*a)
    out = V(out[1], -out[0], 0)

    def P(t, o, z):
        c = V(*a, 0) + (V(*b, 0) - V(*a, 0)) * t + out * o
        return (c[0], c[1], z)

    K.mat("steel" if k % 3 else "grey").panels(
        [P(s0, 0, z0 + 0.08), P(s1, 0, z0 + 0.08), P(s1, 0, z1 - 0.05), P(s0, 0, z1 - 0.05)],
        1,
        n,
        0.12,
        0.035,
        0.05,
        seed=k + 9,
    )
    K.mat("grey").beam(
        P(s0 + 0.05, -0.22, (z0 + z1) / 2), P(s1 - 0.05, -0.22, (z0 + z1) / 2), 0.16, z1 - z0 - 0.1
    )
    K.mat("dark")
    for t in np.arange(s0 + 0.25, s1, 0.573):
        for o in (-0.085, 0.085):
            K.beam(P(t + o - 0.03, 0.05, z0 - 0.03), P(t + o + 0.03, 0.05, z0 - 0.03), 0.07, 0.34)
    for t in np.arange(s0 + 0.55, s1 - 0.2, 1.165):  # lifting lugs above the joint
        lug = [
            P(t - 0.09, 0.05, z0 + 0.42),
            P(t + 0.09, 0.05, z0 + 0.42),
            P(t, 0.05, z0 + 0.62),
            P(t, 0.17, z0 + 0.42),
        ]
        K.add(lug, [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)])


def carriage_rings(K, dz):
    """The two truss rings of the catch-arm carriage round the south-west, south-east and north-east posts,
    with what stands on them. Measured with the carriage lowered (dz = 0) in aerial photos of 7 and 13
    December 2026 (0.2 m); the two halves mirror each other about the tower's diagonal."""

    def m(q):
        return (5.6 - q[1], 5.6 - q[0], *q[2:])

    up = V(0, 0, 1)
    box = (
        [(-7.65, 2.4), (-7.65, -0.25), (-5.65, -2.65), (-3.0, -2.96)],
        [(-6.75, 2.4), (-6.75, 0.15), (-5.3, -1.65), (-3.0, -1.95)],
    )
    span = ([(-2.8, -3.5), (3.9, -3.1), (6.2, -3.1)], [(-2.8, -2.1), (3.9, -1.8), (5.4, -1.8)])
    levels = ((13.9 + dz, 15.2 + dz), (30.7 + dz, 32.0 + dz))
    for half in (tuple, m):
        for z0, z1 in levels:
            for outer, inner in (box, span):
                o, i = [half(q) for q in outer], [half(q) for q in inner]
                for a, b, c, d in zip(o, o[1:], i, i[1:]):
                    n = max(1, round(np.hypot(b[0] - a[0], b[1] - a[1]) / 1.35))
                    K.mat("black").truss(
                        ((*a, z1), (*b, z1)),
                        ((*c, z1), (*d, z1)),
                        ((*a, z0), (*b, z0)),
                        ((*c, z0), (*d, z0)),
                        n,
                        0.2,
                        0.12,
                    )
            # end plates with round lightening holes
            for a, b in ((box[0][0], box[1][0]), (box[0][-1], box[1][-1]), (span[0][0], span[1][0])):
                a, b = V(*half(a), 0), V(*half(b), 0)
                d = unit(b - a)
                n = V(-d[1], d[0], 0)
                c = (a + b) / 2 + up * (z0 + z1) / 2
                w = np.linalg.norm(b - a) / 2
                K.mat("black").beam(c - d * w, c + d * w, 0.06, z1 - z0)
                K.mat("dark")
                for u in (-0.5, 0.5):
                    for h, r in ((0.3, 0.17), (-0.3, 0.2)):
                        q = c + d * u * w + up * h
                        K.tube(q - n * 0.036, q + n * 0.036, r, 16)
        # rollers on the rails, in forks on the inner chords
        for z0, z1 in levels:
            for q, e in (((-4.87, -0.9), (-4.87, -1.75)), ((4.35, -0.9), (4.35, -1.85))):
                a, b = V(*half(q), 0), V(*half(e), 0)
                d = unit(b - a)
                n = V(-d[1], d[0], 0)
                c = a + up * (z0 + z1) / 2
                armparts.bogie(K, c, -d)
                for o in (-0.31, 0.31):
                    K.mat("black").beam(c + n * o + d * 0.2, b + n * o + up * c[2], 0.06, 0.44)
        # upper ring: grating, timber along its outer edge, railings
        z = levels[1][1] + 0.1
        for outer, inner in (box, span):
            o, i = [half(q) for q in outer], [half(q) for q in inner]
            K.mat("steelD")
            for a, b, c, d in zip(o, o[1:], i, i[1:]):
                q = [a, b, d, c] if half is tuple else [c, d, b, a]
                K.prism(q, z, z + 0.05)
            K.mat("tan")
            for a, b, c, d in zip(o, o[1:], i, i[1:]):
                a, b, c, d = (V(*q, z + 0.075) for q in (a, b, c, d))
                K.beam(a + (c - a) * 0.12, b + (d - b) * 0.12, 0.2, 0.04)
        K.mat("black")
        railing(K, [(*half(q), z + 0.05) for q in span[0]], 1.1, 1.15, 0.028)
        railing(K, [(*half(q), z + 0.05) for q in span[1][:2]], 1.1, 1.15, 0.028)
        railing(K, [(*half(q), z + 0.05) for q in box[0][2:]], 1.1, 1.15, 0.028)
        railing(K, [(*half(q), z + 0.05) for q in (box[1][0], box[0][0], box[0][1])], 1.1, 1.15, 0.028)
    # screen on the south-west corner: a plate on seven slanting brackets
    zu = levels[1][1]
    a, b = V(-7.7, -0.27, 0), V(-5.64, -2.62, 0)
    d = unit(b - a)
    n = V(d[1], -d[0], 0)
    K.mat("steel").slab(
        [
            a + up * (zu - 0.1),
            b + up * (zu - 0.1),
            b + n * 0.12 + up * (zu + 1.1),
            a + n * 0.12 + up * (zu + 1.1),
        ],
        0.04,
    )
    for h, o, w in ((1.1, 0.16, 0.12), (-0.1, 0.05, 0.1), (-0.3, 0.42, 0.1), (-1.3, 0.5, 0.12)):
        K.beam(a + n * o + up * (zu + h), b + n * o + up * (zu + h), w)
    for t in np.linspace(0.02, 0.98, 7):
        q = a + (b - a) * t
        K.beam(q + n * 0.2 + up * (zu + 1.12), q + n * 0.44 + up * (zu - 0.3), 0.07, 0.13, up=n)
        K.beam(q + n * 0.44 + up * (zu - 0.3), q + n * 0.5 + up * (zu - 1.3), 0.07, 0.13, up=n)
        K.beam(q + up * (zu - 1.1), q + n * 0.5 + up * (zu - 1.27), 0.07)
    # manifold with red caps on the west end, its hoses bunched against the screen
    K.mat("concL").box((-7.5, 0.1, zu + 0.35), (-7.15, 2.25, zu + 0.85))
    K.mat("steelD").box((-7.45, 0.15, zu + 0.15), (-7.2, 2.2, zu + 0.35))
    for i in range(5):
        for h in (0.48, 0.7):
            c = V(-7.5, 0.35 + 0.42 * i, zu + h)
            K.mat("steel").tube(c, c - V(0.06, 0, 0), 0.09, 14)
            K.mat("red" if (i + (h > 0.5)) % 2 else "dark").tube(
                c - V(0.06, 0, 0), c - V(0.1, 0, 0), 0.07, 14
            )
    K.mat("black")
    for i in range(9):
        y = 0.25 + 0.2 * i
        h = 0.5 + 0.09 * (i % 4)
        K.pipe(
            [
                (-7.3, y, zu + 0.85),
                (-7.3, y - 0.1, zu + 0.9 + h),
                (-7.25 + 0.05 * i, -0.2, zu + 0.75 + h),
                (-7.1 + 0.09 * i, -0.45 - 0.09 * i, zu + 0.1),
            ],
            0.035,
            12,
            6,
        )
    # long pale unit on the east side: a sloping plate with ribs, a bank of pipes in front, two bottles
    z = zu + 0.15
    K.mat("white").slab(
        [(7.75, 1.6, z + 0.45), (7.75, 5.9, z + 0.45), (7.4, 5.9, z + 1.1), (7.4, 1.6, z + 1.1)], 0.05
    )
    K.mat("dark")
    for y in np.linspace(1.65, 5.85, 9):
        K.beam((7.8, y, z + 0.4), (7.42, y, z + 1.14), 0.05, 0.12)
        K.beam((7.45, y, z), (7.45, y, z + 1.0), 0.07)
        K.beam((7.75, y, z), (8.35, y, z), 0.06, 0.08)
    K.mat("steel")
    for i in range(5):
        x, h = 7.85 + 0.11 * i, z + 0.09
        K.pipe(
            [(x, 5.9 - 0.05 * i, h), (x, 1.2 + 0.1 * i, h), (x - 0.6, 0.5 + 0.1 * i, h), (x - 0.6, 0.1, h)],
            0.035,
            12,
            4,
        )
    K.mat("white")
    for x, y in ((7.35, 0.25), (7.6, 0.0)):
        K.tank((x, y, z), (x, y, z + 0.95), 0.12, 0.6, 16)
        K.mat("steelD").tube((x, y, z + 0.95), (x, y, z + 1.08), 0.035, 12)
        K.mat("white")
    # stair hung under the south ring: a small landing, one flight down, a railed platform
    z2, z3 = 28.4 + dz, 25.1 + dz
    zr = levels[1][0]
    K.mat("steel")
    for x0, x1, y0, y1, z in ((0.5, 1.6, -2.7, -1.75, z2), (4.95, 6.2, -2.75, -1.1, z3)):
        K.box((x0, y0, z - 0.1), (x1, y1, z))
        for x in (x0 + 0.05, x1 - 0.05):
            for y in (y0 + 0.05, y1 - 0.05):
                if (x, y) != (6.2 - 0.05, -2.75 + 0.05):  # there the arm's cylinder is in the way
                    K.beam((x, y, z), (x, y, zr), 0.08)
    railing(K, [(1.6, -2.7, z2), (0.5, -2.7, z2), (0.5, -1.75, z2)], 1.1, 0.9)
    railing(K, [(5.0, -2.75, z3), (6.2, -2.75, z3)], 1.1, 0.9)
    railing(K, [(6.2, -1.75, z3), (6.2, -1.1, z3), (4.95, -1.1, z3)], 1.1, 0.9)
    K.stair((1.6, -2.25, z2), (4.95, -2.25, z3), 0.8)
    K.ladder((0.7, -2.6, z2), zr - z2, 0.45)
    for y in (-2.62, -1.88):  # lattice under the flight
        a, b = V(1.6, y, z2 - 0.75), V(4.95, y, z3 - 0.6)
        K.beam(a, b, 0.08)
        for i in range(7):
            q, r = a + (b - a) * i / 7, a + (b - a) * (i + 1) / 7
            K.beam(q, q + up * 0.65, 0.05)
            K.beam(q + up * 0.65, r, 0.05)


def hoist(K, dz):
    """Lower pulley block of the carriage's hoist in the tower's diagonal plane, its braced seat and railed
    platform, and the two groups of four ropes up to the top platform. Place measured in aerial photos of 7
    and 13 December 2026; the number of grooves and the seat's beams are read off, their sizes estimated."""
    up = V(0, 0, 1)
    c = V(7.45, -1.75, 33.9 + dz)
    a, e = V(1, 1, 0) / 2**0.5, V(1, -1, 0) / 2**0.5  # along the axle, across it
    prof = [(0, 0.8)]
    for i in range(8):
        t = (i + 0.5) / 8
        prof += [(t - 0.05, 0.8), (t - 0.03, 0.7), (t + 0.03, 0.7), (t + 0.05, 0.8)]
    K.mat("steelD").lathe(c - a * 0.5, c + a * 0.5, [*prof, (1, 0.8)], 28)
    # cheeks: round at the top, tapering to the pin
    an = np.radians(np.arange(-25, 206, 15.4))
    edge = [e * 0.9 * np.cos(t) + up * 0.9 * np.sin(t) for t in an] + [
        -e * 0.42 - up * 1.85,
        e * 0.42 - up * 1.85,
    ]
    m = len(edge)
    K.mat("black")
    for s in (-1, 1):
        o = c + a * s * 0.55
        K.add(
            [o + q - a * 0.03 for q in edge] + [o + q + a * 0.03 for q in edge],
            [tuple(range(m)), tuple(range(2 * m - 1, m - 1, -1))]
            + [(i, (i + 1) % m, (i + 1) % m + m, i + m) for i in range(m)],
        )
        K.mat("steelD").tube(o, o + a * s * 0.1, 0.27, 20)
        K.tube(o + a * s * 0.1, o + a * s * 0.16, 0.12, 14)
        K.bolts(o + a * s * 0.07, a, 0.21, 8, 0.04, 0.045)
        bolt_heads(K, [o + a * s * 0.03 + q * 0.92 for q in edge[1:-3:3]], a * s, 0.06)
        K.mat("black")
    pin = c - up * 1.7
    K.tube(pin - a * 0.85, pin + a * 0.85, 0.16, 16)
    # seat: two frames either side of the block
    z = 32.1 + dz
    for s in (-1, 1):
        o = V(c[0], c[1], z) + a * s * 0.85
        K.beam(o - e * 1.35 + up * 0.75, o + e * 1.35 + up * 0.75, 0.2, 0.26)
        for t in (-1, 1):
            K.beam(o + e * t * 1.25 + up * 0.7, o + e * t * 0.35 - up * 0.7, 0.16)
            K.beam(o + e * t * 1.25 + up * 0.7, o + e * t * 1.25, 0.18)
        K.beam(o + up * 0.2 - e * 0.4, o + up * 0.2 + e * 0.4, 0.14, 0.5)
    # platform round it: grating, timber edge, railing
    q = [V(*r, z) for r in ((4.75, -1.0), (7.57, -3.72), (9.32, -1.97), (6.6, 0.85))]
    mid = sum(q) / 4
    for i in range(3):
        g, h = q[i], q[i + 1]
        g1, h1 = g + (mid - g) * (0.12 if i == 0 else 0.42), h + (mid - h) * (0.12 if i == 2 else 0.42)
        K.mat("steelD").slab([g, h, h1, g1], 0.05)
        K.mat("tan").beam(g + up * 0.03, h + up * 0.03, 0.18, 0.05)
    K.mat("black")
    railing(K, q, 1.1, 1.1, 0.028)
    for g, h in zip(q, q[1:]):
        K.beam(g - up * 0.14, h - up * 0.14, 0.12, 0.22)
    # ropes
    K.mat("dark")
    for s in (-1, 1):
        for o in (-0.37, -0.12, 0.12, 0.37):
            r = c + e * s * 0.72 + a * o
            K.tube(r, V(r[0], r[1], 136.6), 0.028, 8)


HINGE = (8.3, -1.5)  # plan of the post both catch arms turn on, in the tower's frame
ARMS = {-1: -93.0, 1: 4.0}  # heading of the south and the north catch arm, degrees from the tower's x'


def carriage(K, dz, arms=ARMS):
    """Catch-arm carriage and arms. dz lifts everything from where it was measured to where its shadow falls
    in video f700. Both arms turn on one post at the tower's south-east corner. Headings: the north arm stands
    3 to 5 deg north of the tower's x' in three aerial photos; the south arm lies beside it when the carriage
    is down (7 December 2026) and was swung out to -93 deg on 13 December. The shadow on the flats in video
    f300, f320 and f330 shows that second position: the ground a closed south arm would shade is sunlit, the
    north arm's is dark. Between -75 and -110 deg the shadow cannot tell. Joints: triangulated in aerial
    photos of 7 and 13 December 2026 (0.1 m; the lower chords 0.3 m); tube sizes are read off, the ties
    between the chords are partly guessed."""
    up = V(0, 0, 1)
    carriage_rings(K, dz)
    hoist(K, dz)
    post = V(*HINGE, dz)
    K.mat("black").tube(post + up * 13.3, post + up * 31.2, 0.45, 24)
    for z in (13.6, 14.5, 28.12, 31.3):
        armparts.post_bearing(K, post + up * z, unit(V(1, -1, 0)))
    # brackets from the rings to the post, lattice between the rings beside it
    for z in (14.5, 31.1):
        for q in ((6.2, -3.0), (5.5, -1.8), (8.6, 0.2), (7.4, 0.2)):
            K.beam((*q, z + dz), post + up * z, 0.3, 0.5)
    # lattice post on the lower ring, below the south arm's cylinder, with a railed platform on top
    lat = [V(x, y, dz) for x, y in ((6.3, -3.0), (7.7, -3.0), (7.7, -1.9), (6.3, -1.9))]
    h = 9.7
    for i in range(4):
        a, b = lat[i], lat[(i + 1) % 4]
        K.beam(a + up * 15.2, a + up * (15.2 + h), 0.14)
        for j in range(6):
            z = 15.2 + h * j / 6
            p, q = (a, b) if j % 2 else (b, a)
            K.beam(p + up * z, q + up * (z + h / 6), 0.09)
            K.beam(a + up * z, b + up * z, 0.09)
        K.beam(a + up * (15.1 + h), b + up * (15.1 + h), 0.12, 0.16)
    K.mat("steel")
    for x in (6.27, 6.93):
        steelwork.grating(K, (x, -3.26, 25.11 + dz), a=0.65, b=1.5)
    edge = [V(*q, 25.05 + dz) for q in ((6.25, -3.27), (7.6, -3.27), (7.6, -1.75), (6.25, -1.75))]
    K.mat("steel")
    for a, b in zip(edge, [*edge[1:], edge[0]]):
        K.beam(a, b, 0.05, 0.12)
    way = [V(6.25, -2.75, 25.05 + dz), *edge, V(6.25, -1.8, 25.05 + dz)]
    railing(K, [q + up * 0.05 for q in way], 1.1, 0.8)
    for s, heading in arms.items():
        K.frame(tower_to_world(V(*HINGE, 0)), YAW + heading)
        catch_arm(K, s, dz)
        K.frame(ORIGIN, YAW)
        swing_cylinder(K, s, dz, heading)


def catch_arm(K, s, dz):
    """One catch arm in its own frame: origin at the hinge post, x along the arm. s = -1 the south arm, 1 the
    north one, its mirror image. x is counted as in the tower's frame while the arm points along x'."""

    def P(x, off, z):
        return V(x - HINGE[0], s * off, z + dz)

    def T(a, b, r, n=16):
        """Tube with its doublers and girth welds; which tubes have a doubler, and where, is a guess."""
        a, b = P(*a), P(*b)
        K.tube(a, b, r, n)
        long = np.linalg.norm(b - a)
        for t in (0.24, 0.66) if long > 12 else (0.36,) if long > 5 else ():
            armparts.tongue_sleeve(K, a + (b - a) * t, b - a, k=r / 0.36)
        for t in (0.42, 0.84) if long > 12 else (0.68,) if long > 5 else ():
            armparts.ring_weld(K, a + (b - a) * t, b - a, k=r / 0.36)

    K.mat("black")
    foot, head = (8.3, 0.0, 13.7), (8.3, 0.0, 30.4)
    hub, west = (12.1, 1.7, 30.6), (10.3, 4.6, 30.7)
    bend, east, tip = (14.3, 8.2, 30.6), (27.0, 8.3, 30.6), (30.4, 5.0, 30.4)
    inner = (16.4, 4.9, 30.3)
    b1, b2, b3, b4 = (14.7, 5.5, 22.5), (17.2, 5.45, 24.0), (21.9, 5.4, 23.9), (27.1, 5.3, 23.6)
    # root: from the post to the hub and to the outer chord
    for a, b, r in (
        (head, hub, 0.38),
        (head, west, 0.36),
        (foot, hub, 0.42),
        (foot, west, 0.42),
        (hub, inner, 0.38),
        (hub, (12.9, 6.9, 30.6), 0.34),
        (hub, b1, 0.36),
    ):
        T(a, b, r, 18)
    # hinge ears above and below the upper root tubes; the arms' ears share the post, hence the 4 mm
    for z in (-0.42, 0.42):
        q = P(head[0], head[1], head[2] + z * (1.01 if s > 0 else 1))
        armparts.root_plate(K, q, (np.cos(np.pi / 4), s * np.sin(np.pi / 4), 0.054))
    # chords
    K.pipe([P(*q) for q in (west, bend, east, tip)], 0.36, 18, 1.5)
    for x in (16.0, 19.2, 22.3, 25.4):
        armparts.ring_weld(K, P(x, 8.2 + 0.1 * (x - 14.3) / 12.7, 30.6), k=1.0)
    for x in (18.5, 20.6, 23.8, 25.6):
        t = (x - b2[0]) / (b3[0] - b2[0]) if x < b3[0] else (x - b3[0]) / (b4[0] - b3[0])
        p, q = (b2, b3) if x < b3[0] else (b3, b4)
        armparts.ring_weld(K, P(*(V(*p) + (V(*q) - V(*p)) * t)), P(*q) - P(*p), k=0.38 / 0.36)
    T(inner, tip, 0.34, 18)
    K.pipe([P(*q) for q in (foot, b1, b2, b3, b4)], 0.38, 18, 1.5)
    # web: posts up to both chords, diagonals falling outwards
    for a, b, r in (
        (b1, (12.4, 6.5, 30.6), 0.3),
        (b1, (14.6, 8.2, 30.6), 0.27),
        (b1, (15.2, 4.0, 30.4), 0.27),
        (b2, (17.2, 8.2, 30.6), 0.27),
        (b2, (17.2, 4.9, 30.3), 0.3),
        (b2, (14.9, 8.2, 30.6), 0.25),
        (b2, (14.9, 3.8, 30.4), 0.28),
        (b3, (21.7, 8.2, 30.6), 0.25),
        (b3, (21.9, 4.9, 30.3), 0.3),
        (b3, (17.9, 4.9, 30.3), 0.28),
        (b3, (18.0, 8.2, 30.6), 0.25),
        (b4, (26.9, 8.3, 30.6), 0.25),
        (b4, (27.0, 4.9, 30.3), 0.3),
        (b4, (22.6, 4.9, 30.3), 0.28),
        (b4, (22.6, 8.2, 30.6), 0.25),
        (b4, tip, 0.27),
        ((17.4, 4.9, 30.3), (20.8, 8.2, 30.6), 0.22),
        ((22.3, 4.9, 30.3), (25.8, 8.2, 30.6), 0.22),
    ):
        T(a, b, r)
    for x in np.arange(12.4, 27, 2.05):
        K.beam(P(x, 4.9 if x > 14 else 4.4, 30.95), P(x, 8.0 if x > 14 else 6.2, 30.95), 0.16, 0.2)
    catch_rail(K, P)
    arm_walkway(K, P)
    arm_trays(K, P, s)
    # post hanging under the end of the arm, held back by a strut under the lower chord
    K.mat("black").beam(P(26.85, 5.3, 23.9), P(26.85, 5.3, 18.6), 0.4)
    K.beam(P(26.8, 5.3, 20.7), P(26.8, 5.3, 19.7), 0.5, 0.52)
    K.tube(P(27.0, 5.3, 18.75), P(27.5, 5.3, 18.75), 0.09, 14)
    K.tube(P(27.42, 5.3, 18.75), P(27.5, 5.3, 18.75), 0.14, 14)
    a, b = P(20.1, 5.4, 23.25), P(26.55, 5.3, 19.95)
    d = unit(b - a)
    for q in (a, b):
        K.beam(q - d * 0.22, q + d * 0.22, 0.3, 0.3)
        K.mat("steelD").tube(q - V(0, 0.2, 0), q + V(0, 0.2, 0), 0.07, 12)
        K.mat("black")
    for o in (-0.19, 0.19):  # lugs that carry it under the lower chord
        K.beam(P(20.1, 5.4 + o, 23.1), P(20.1, 5.4 + o, 23.75), 0.05, 0.34, up=P(1, 0, 0) - P(0, 0, 0))
    K.tube(a + d * 0.2, a + d * 3.2, 0.13, 18)
    K.tube(a + d * 3.2, b - d * 0.2, 0.09, 16)
    if s > 0:  # pale collars, seen on the north arm only
        K.mat("white")
        for t in (1.2, 1.6, 2.0):
            K.tube(a + d * t, a + d * (t + 0.22), 0.17, 18)
    # half of the tie between the two hubs, with its flange; the halves meet when both arms are closed
    K.mat("black").tube(P(*hub), P(12.1, 0.01, 30.6), 0.32, 18)
    K.tube(P(12.1, 0.1, 30.6), P(12.1, 0.01, 30.6), 0.4, 18)


def catch_rail(K, P):
    """Rail the vehicle is caught on, along the inner edge of an arm, and its end piece with a cylinder."""
    K.mat("black")
    fwd = P(1, 0, 0) - P(0, 0, 0)
    out = P(0, 1, 0) - P(0, 0, 0)
    face = V(out[1], -out[0], 0)  # x of the parts whose -y looks at the vehicle
    for i in range(7):
        armparts.rail_unit(K, P(17.78 + 1.5 * i, 4.7, 30.87), face)
    K.beam(P(27.85, 4.75, 30.8), P(30.9, 4.75, 30.8), 0.55, 0.85)
    armparts.tooth_fender(K, P(30.9, 4.75, 30.8), fwd)
    for x in (18.2, 20.2, 22.8, 24.9):  # shock absorbers under the rail's inner side
        lo, hi = P(x, 4.42, 29.93), P(x + 1.12, 4.42, 30.29)
        armparts.rail_damper(K, lo, hi - lo)
        K.mat("black").beam(lo - V(0, 0, 0.02) + out * 0.07, P(x, 4.85, 30.12), 0.16, 0.16)
        K.beam(hi - V(0, 0, 0.08), hi + V(0, 0, 0.12), 0.14, 0.2, up=out)
    K.mat("black")
    K.tube(P(27.5, 4.7, 30.85), P(27.9, 4.7, 30.85), 0.2, 16)
    for x in (17.3, 21.9, 26.9):
        for o in (-0.25, 0.25):
            K.beam(P(x + o, 4.7, 29.6), P(x + o, 4.7, 30.4), 0.08, 0.5)
            bolt_heads(
                K,
                [P(x + o + 0.04, 4.7 + e, z) for e in (-0.15, 0.15) for z in (29.8, 30.1)],
                P(1, 0, 0) - P(0, 0, 0),
            )
    # cylinder above the end piece, ribbed cover beside it, end block with a pale piece and two fittings
    armparts.tip_ram(K, P(27.85, 5.25, 31.7), fwd)
    K.mat("black")
    K.beam(P(27.9, 5.85, 31.2), P(29.95, 5.85, 31.2), 0.56, 0.7)
    K.beam(P(30.2, 5.55, 31.2), P(30.85, 5.55, 31.2), 0.8, 1.2)
    for x in (27.95, 29.8):
        K.beam(P(x, 5.25, 31.35), P(x, 5.25, 31.2), 0.12, 0.5)
    K.mat("steelD")
    for x in np.arange(28.0, 29.9, 0.09):
        K.beam(P(x, 5.6, 31.56), P(x, 6.1, 31.56), 0.035, 0.03)
    K.mat("steel")
    for x in (28.0, 29.85):
        K.beam(P(x, 5.56, 31.6), P(x, 6.14, 31.6), 0.05, 0.03)
    for x in (30.4, 30.65):
        K.beam(P(x, 5.75, 30.62), P(x, 5.75, 30.3), 0.17, 0.12)
    K.mat("white").tube(P(30.12, 5.72, 31.66), P(30.6, 5.72, 31.66), 0.16, 18)


def deck_plate(K, corners, z, P):
    """Ribbed deck plate on two bearers; corners = (x, off) counter-clockwise or clockwise."""
    a, b, c, d = (P(*q, z) for q in corners)
    K.mat("steelD").beam((a + d) / 2, (b + c) / 2, np.linalg.norm(a - d), 0.05)
    n = max(4, round(np.linalg.norm(a - d) / 0.11))
    for i in range(n):
        t = (i + 0.5) / n
        K.beam(a + (d - a) * t + V(0, 0, 0.035), b + (c - b) * t + V(0, 0, 0.035), 0.03, 0.03)
    K.mat("black")
    for t in (0.2, 0.8):
        K.beam(a + (b - a) * t - V(0, 0, 0.08), d + (c - d) * t - V(0, 0, 0.08), 0.08, 0.12)


def arm_walkway(K, P):
    """Way along an arm: two ribbed plates from the pulley platform, grating beside the rail, a plank floor
    with one gap, cross planks at the end, and the odd deck plates between the chords."""
    deck_plate(K, [(8.95, 2.1), (10.3, 4.45), (10.85, 4.1), (9.5, 1.75)], 31.25, P)
    deck_plate(K, [(10.6, 4.25), (12.3, 5.85), (12.75, 5.35), (11.05, 3.75)], 31.2, P)
    K.mat("black")
    for q in ((10.9, 3.8), (12.6, 5.25), (12.15, 5.8)):  # posts with a wire at the bends of the way
        K.beam(P(*q, 31.1), P(*q, 32.3), 0.07)
    K.mat("steel").tube(P(10.9, 3.8, 32.25), P(12.6, 5.25, 32.25), 0.012, 12)
    K.mat("steelD").beam(P(12.3, 5.9, 31.15), P(25.2, 5.9, 31.15), 0.78, 0.05)
    for o in np.arange(5.56, 6.3, 0.09):
        K.beam(P(12.3, o, 31.19), P(25.2, o, 31.19), 0.02, 0.035)
    for o, m in ((5.5, "steelD"), (6.93, "steel")):
        K.mat(m).beam(P(12.4, o, 31.14), P(25.2, o, 31.14), 0.05, 0.14)
    K.mat("tan")
    for i, x in enumerate(np.arange(12.72, 24.5, 0.15)):
        if abs(x - 22.2) > 0.3:
            h = 0.012 * ((i * 7) % 5) / 5  # planks never lie quite level
            K.beam(P(x, 6.31, 31.2 + h), P(x, 6.9, 31.2 + h), 0.135, 0.05)
    for i, o in enumerate(np.arange(6.4, 8.25, 0.15)):
        h = 0.012 * ((i * 3) % 5) / 5
        K.beam(P(25.25, o, 31.22 + h), P(25.85, o, 31.22 + h), 0.135, 0.05)
    deck_plate(K, [(24.62, 7.1), (24.62, 8.1), (25.2, 8.1), (25.2, 7.1)], 31.12, P)
    deck_plate(K, [(15.95, 7.0), (16.2, 7.95), (16.95, 7.7), (16.65, 6.75)], 31.1, P)
    deck_plate(K, [(21.8, 6.98), (21.75, 7.9), (22.3, 7.9), (22.4, 6.98)], 31.1, P)
    # four pipes under the planks, out again at the end and along the cover at the tip
    K.mat("steel")
    for i in range(4):
        o = 6.4 + 0.13 * i
        z = 31.04 - 0.01 * i
        end = [P(26.3, o, z), P(26.7, 6.2 + 0.07 * i, 31.25), P(30.0, 6.2 + 0.07 * i, 31.3)]
        end.append(P(30.4 + 0.07 * i, 5.9, 31.3))  # into the block at the arm's end
        K.pipe([P(12.4, o, z), *end], 0.028, 12, 4)
    K.mat("black").beam(P(26.4, 5.9, 31.12), P(26.4, 7.0, 31.12), 0.35, 0.1)
    # small railed platform hung close under the outer chord
    K.mat("steel").beam(P(21.85, 8.55, 29.85), P(24.1, 8.55, 29.85), 0.6, 0.05)
    for o in (8.27, 8.83):
        K.beam(P(21.8, o, 29.83), P(24.15, o, 29.83), 0.06, 0.12)
    for x in (21.85, 23.0, 24.1):
        K.beam(P(x, 8.83, 29.8), P(x, 8.83, 30.5), 0.06)
        K.beam(P(x, 8.3, 29.8), P(x, 8.3, 30.3), 0.06)
    K.beam(P(21.85, 8.83, 30.47), P(24.1, 8.83, 30.47), 0.05)


BARS = (14.6, 15.3, 16.1, 16.9, 17.5, 18.2, 19.0, 19.7, 20.6, 21.4, 21.9, 22.5, 23.1, 23.7, 24.2, 24.7)


def arm_trays(K, P, s):
    """Cable tray along an arm's outer chord, two trays hanging from it to the lower chord, the hoses to the
    hanging post, and two camera posts. The bars across the tray are placed one by one; the number of cables
    and the fittings on the posts are read off only roughly."""
    up = V(0, 0, 1)

    def tray(line, across, n, w, bars, reach, normal, side=None, cable="dark"):
        """n cables side by side along line, over a black web, held by angle bars across them."""
        for p, q, a, b in zip(line, line[1:], across, across[1:]):
            m = unit(a + b)
            K.mat("black").beam(p - normal * 0.05, q - normal * 0.05, w, 0.03, up=normal)
            for e in (-1, 1):
                K.beam(p + m * e * w / 2, q + m * e * w / 2, 0.04, 0.1, up=normal)
        K.mat(cable)
        for o in np.linspace(-w / 2 + 0.06, w / 2 - 0.06, n):
            K.pipe([p + a * o for p, a in zip(line, across)], 0.032, 12, 6)
        K.mat("steel")
        for p, a in bars:
            c = p + normal * 0.055
            K.beam(c - a * reach[0], c + a * reach[1], 0.06, 0.02, up=normal)
            K.beam(c - a * reach[0] - normal * 0.03, c + a * reach[1] - normal * 0.03, 0.012, 0.06, up=normal)
        if side:
            o = side * (w / 2 + 0.04)
            K.beam(line[0] + across[0] * o, line[-1] + across[-1] * o, 0.05, 0.12, up=normal)

    out = unit(P(0, 1, 0) - P(0, 0, 0))
    top = [P(10.3, 5.0, 31.08), P(14.3, 8.4, 31.08), P(26.6, 8.45, 31.08)]
    leg = unit(np.cross(up, top[1] - top[0]))
    leg = leg if leg @ out > 0 else -leg
    miter = unit(leg + out) / (unit(leg + out) @ out)
    bars = [(P(x, 8.45, 31.08), out) for x in BARS]
    bars += [(top[0] + (top[1] - top[0]) * t, leg) for t in np.arange(0.12, 0.96, 0.125)]
    tray(top, [leg, miter, out], 7, 0.5, bars, (0.36, 0.34), up, cable="steelD")
    along = unit(P(1, 0, 0) - P(0, 0, 0))
    for x0, x1, side in ((21.4, 21.65, 1), (26.1, 26.45, 1)):
        a, b = P(x0, 8.75, 30.95), P(x1, 5.85, 23.75)
        normal = unit(np.cross(along, b - a))
        normal = normal if normal @ out > 0 else -normal
        rungs = [(a + (b - a) * (i + 0.5) / 10, along) for i in range(10)]
        tray([a, b], [along, along], 6, 0.46, rungs, (0.42, 0.28), normal, side)
        K.mat("dark")  # bend from the chord's tray into the hanging one
        for o in np.linspace(-0.17, 0.17, 6):
            K.pipe(
                [P(x0 + o - 0.5, 8.3, 31.09), P(x0 + o, 8.6, 31.1), a + along * o + (b - a) * 0.03],
                0.032,
                12,
                5,
            )
    # hoses from the second tray across to the hanging post, clamped to its outer face
    for i in range(5):
        x = 26.3 + 0.06 * i
        e = 26.7 + 0.075 * i
        K.mat("steel" if i == 3 else "dark")
        K.pipe(
            [P(x, 5.95, 23.9), P(x + 0.05, 6.1, 23.2), P(e, 5.54, 22.7), P(e, 5.54, 19.2)],
            0.03,
            12,
            7,
        )
    K.mat("steel")
    for z in np.arange(19.1, 22.7, 0.45):
        K.beam(P(26.62, 5.58, z), P(27.1, 5.58, z), 0.05, 0.05)
    # boxes the hanging trays, the hoses on the post and the pipes by the pulley platform end in
    K.mat("steelD")
    for x in (21.65, 26.45):
        K.beam(P(x - 0.32, 5.8, 23.75), P(x + 0.32, 5.8, 23.75), 0.34, 0.36)
    K.beam(P(26.62, 5.58, 19.1), P(27.1, 5.58, 19.1), 0.2, 0.34)
    K.beam(P(8.72, 2.8, 31.3), P(9.08, 2.4, 31.3), 0.2, 0.26)
    # frame on the chord's end
    K.beam(P(25.6, 8.95, 31.25), P(27.0, 8.95, 31.25), 0.06)
    for x in (25.65, 26.3, 26.95):
        K.beam(P(x, 8.4, 30.95), P(x, 8.95, 31.25), 0.05)
    # pipes from the clamp by the pulley platform to the planks
    K.mat("steelD").beam(P(9.95, 4.75, 31.35), P(10.45, 5.15, 31.35), 0.55, 0.3)
    K.mat("steel")
    for i in range(5):
        e = V(0.055, -0.062) * (i - 2)
        K.tube(P(9.95 + e[0], 4.75 + e[1], 31.5), P(9.95 + e[0], 4.75 + e[1], 31.62), 0.05, 12)
        K.pipe(
            [
                P(8.9 + e[0], 2.6 + e[1], 31.2),
                P(9.7 + e[0], 4.45 + e[1], 31.36),
                P(10.5 + e[0], 5.1 + e[1], 31.36),
                P(12.0 + e[0], 6.5 + e[1], 31.3),
                P(12.7, 6.4 + 0.1 * i, 31.05),
            ],
            0.03,
            12,
            6,
        )
    if s < 0:  # pale capped tube on the web post, seen on the south arm only
        a, b = P(22.05, 7.9, 29.3), P(22.1, 6.95, 26.8)
        K.mat("white").lathe(a, b, [(0, 0.05), (0.02, 0.13), (0.97, 0.13), (1, 0.06)], 16)
    # camera posts: square post clamped to the chord, cameras and a small box on top
    for x in (16.5, 25.05):
        K.mat("steel").beam(P(x, 8.72, 30.2), P(x, 8.72, 32.2), 0.09)
        for z in (30.35, 30.85):
            K.beam(P(x - 0.14, 8.66, z), P(x + 0.14, 8.66, z), 0.12, 0.05)
        K.beam(P(x - 0.2, 8.72, 32.1), P(x + 0.2, 8.72, 32.1), 0.05)
        for o, h, d in (
            (-0.2, 32.2, V(-0.5, -1, -0.45)),
            (0.2, 32.2, V(0.6, -1, -0.45)),
            (0.0, 32.42, V(0.1, -1, -0.6)),
        ):
            d = unit(P(*d) - P(0, 0, 0))
            c = P(x + o, 8.7, h)
            K.mat("white").lathe(c - d * 0.16, c + d * 0.16, [(0, 0.05), (0.08, 0.07), (1, 0.07)], 14)
            K.beam(c - d * 0.1 + up * 0.08, c + d * 0.24 + up * 0.08, 0.15, 0.015)
            K.mat("dark").tube(c + d * 0.155, c + d * 0.17, 0.055, 14)
            K.mat("steel").tube(c - up * 0.11, c - up * 0.06, 0.03, 12)
        K.beam(P(x, 8.72, 32.1), P(x, 8.72, 32.36), 0.05)
        K.mat("steelD").beam(P(x, 8.82, 31.5), P(x, 8.82, 31.8), 0.2, 0.12)


def swing_cylinder(K, s, dz, heading):
    """Hydraulic cylinder that turns a catch arm, below the walkways: from a lug on the hinge post to one on
    the arm's first web post, with its hoses, valve block and the hard lines down the hinge post. Shape from
    ground-level photos of 2026 (armparts.py); where the lines go below the hoses is a guess."""
    up = V(0, 0, 1)
    c, t = np.cos(np.radians(heading)), np.sin(np.radians(heading))

    def arm(x, off, z):
        u, v = x - HINGE[0], s * off
        return V(HINGE[0] + c * u - t * v, HINGE[1] + t * u + c * v, z + dz)

    # its pin on the post's lug; the north one stands so that the barrel clears the arm's root tube
    root = V(7.49, -2.34, 29.1 + dz) if s < 0 else V(8.75, -0.47, 29.1 + dz)
    web = arm(12.77, 6.34, 29.3)  # axis of the web post
    d = unit(web - root)
    end = web - d * 0.6
    armparts.catch_head(K, root, d)
    armparts.catch_barrel(K, root, d)
    armparts.catch_rod(K, root, d, length=round(float(np.linalg.norm(end - root)), 3))
    armparts.pin_lug(K, end, d, reach=0.6)
    post = V(*HINGE, root[2])
    out = unit(root - post)
    armparts.pin_lug(K, root, -out)
    side = np.cross(up, d)
    along = np.cross(-out, up)
    order = 1 if along @ side > 0 else -1
    block = post + out * 0.44 - up * 1.75
    armparts.post_manifold(K, block, along)
    for i in range(3):
        armparts.post_lines(K, block - up * (0.42 + 2.6 * (i + 1)), along, length=2.6)
    foot = block + out * 0.06 - up * 8.35  # closed box they end in, above the root tubes
    K.mat("steelD").beam(foot - along * 0.31, foot + along * 0.31, 0.13, 0.3)
    head = unit(np.cross(d, np.cross(up, d)))
    for i in range(4):
        a = root - d * 0.1 + side * (-0.42 + 0.145 * i) - head * 0.74
        b = block + out * 0.2 + along * order * (-0.24 + 0.12 * i) - up * 0.16
        low = (a + b) / 2 - up * (0.62 + 0.05 * i) + out * 0.2
        m = "sleeve" if i % 2 else "braid"
        path = [a, a - d * 0.12 - up * 0.04, low + out * 0.12, b - up * 0.32, b]
        armparts.hose(K, path, 0.032, m, weave=False)


# u of the front and rear posts and of the chords' ends, depth between the two faces
ARM_POSTS, ARM_D = ((-0.7, 5.14, 10.99, 16.06), (-0.7, 5.14, 10.99, 17.6)), 2.5
ARM_O, ARM_YAW = (-8.55, -3.09), -9.7  # front west corner and heading in the tower frame
TIP_O, TIP_YAW = (9.675, -4.365), -56.3  # middle of the platform's root and its heading


def arm_point(u, v, z):
    """Point of the arm in the tower's frame"""
    c, s = np.cos(np.radians(ARM_YAW)), np.sin(np.radians(ARM_YAW))
    return V(ARM_O[0] + c * u - s * v, ARM_O[1] + s * u + c * v, z)


def arm_to_tip(u, v, z):
    """The same point in the frame of the platform at the arm's end"""
    p = arm_point(u, v, z) - V(*TIP_O, 0)
    c, s = np.cos(np.radians(TIP_YAW)), np.sin(np.radians(TIP_YAW))
    return V(c * p[0] + s * p[1], c * p[1] - s * p[0], z)


def tower_to_world(p):
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return V(ORIGIN[0] + c * p[0] - s * p[1], ORIGIN[1] + s * p[0] + c * p[1], p[2])


def arm_truss(K):
    """Main truss in its own frame: u along it to the east, v = 0 the front face. Round tubes, one lower
    chord and three falling diagonals on each side. Place, heading and posts solved from aerial photos of
    7 and 13 December 2026 (0.2 m); the lower chord's heights agree with video f300 and f700. The rear face
    is mostly hidden: its depth is what fits between the walkway and the corner post."""
    zt = 82.68
    K.mat("black")
    faces = []
    lows = ((75.6, 77.4, 79.1, 80.25), (74.35, 75.95, 77.85, 80.2))
    for v, posts, low, end in zip((0, ARM_D), ARM_POSTS, lows, (16.9, 18.1)):
        top = [V(u, v, zt) for u in posts]
        foot = [V(u, v, z) for u, z in zip(posts, low)]
        faces.append((top, foot))
        K.beam((posts[0], v, zt), (end, v, zt), 0.3)
        K.pipe(foot, 0.22, 18, 1.5)
        K.tube(foot[0], top[0], 0.24, 18)
        for i in (1, 2, 3):
            K.tube(foot[i], top[i], 0.19, 16)
            K.tube(top[i - 1], foot[i], 0.19, 16)
            K.lathe(
                foot[i] - V(0, 0, 0.3),
                foot[i] + V(0, 0, 0.3),
                [(0, 0.1), (0.25, 0.25), (0.75, 0.25), (1, 0.1)],
                16,
            )
    (t0, f0), (t1, f1) = faces
    for i in range(4):  # ties and bracing between the two faces
        K.beam(t0[i], t1[i], 0.28)
        K.tube(f0[i], f1[i], 0.15, 14)
        K.tube(t0[i], f1[i], 0.1, 12)
        if i < 3:
            K.tube(f0[i], f1[i + 1], 0.11, 12)
    arm_walks(K)
    arm_lines(K)
    # utility gallery hung inside the front face: white beam, rail, cable ladders, cabinets
    g = 0.68
    K.mat("white").beam((0.1, g, 80.5), (15.6, g, 80.5), 0.3, 0.4)
    K.beam((0.1, g, 81.6), (15.6, g, 81.6), 0.09, 0.14)
    for u in (1.39, 5.86, 6.9, 13.66, 13.89):
        K.beam((u, g, 80.6), (u, g, 82.4), 0.13)
    for a, b, n in (
        (1.73, 2.51, 6),
        (2.91, 3.69, 5),
        (4.28, 4.93, 6),
        (7.25, 7.61, 4),
        (7.61, 8.28, 4),
        (11.04, 11.66, 5),
        (14.19, 14.71, 3),
        (14.71, 15.22, 3),
    ):
        for u in (a, b):
            K.beam((u, g, 80.6), (u, g, 82.4), 0.13)
        for i in range(n):
            z = 80.85 + 1.5 * i / (n - 1)
            K.beam((a, g, z), (b, g, z), 0.09)
    K.box((5.05, g - 0.1, 81.0), (5.65, g + 0.5, 82.35))
    K.box((8.45, g + 0.05, 80.8), (8.9, g + 0.4, 82.2))
    K.box((9.04, g - 0.1, 80.5), (10.33, g + 0.6, 82.4))
    K.mat("dark")
    for u in (9.12, 9.71):
        for z in (80.72, 81.52):
            K.box((u, g - 0.14, z), (u + 0.52, g - 0.09, z + 0.7))
    # thin white tubes that follow three posts from the gallery to the lower chord
    K.mat("white")
    for u, z in ((-0.7, 75.95), (5.14, 77.7), (10.99, 79.35)):
        K.pipe([(u + 0.34, 0.1, z), (u + 0.34, 0.1, 80.7), (u + 0.9, g - 0.1, 80.7)], 0.05, 12)


def arm_walks(K):
    """Walkway along the arm's front, the open frame over the pipes and the narrow walkway along its back"""
    walk, zf = 82.88, 84.0  # floor of the walkway, top of the open frame
    K.mat("white").box((0.28, 0.09, 82.72), (16.85, 0.25, 83.02))
    railing(K, [(0.28, 0.17, walk), (16.81, 0.17, walk)], 1.12, 1.3, 0.035)
    K.mat("steelD").box((0.28, 0.25, walk - 0.06), (16.85, 0.96, walk))
    # inner railing, whose every second post is the leg of an arch over the pipes
    K.mat("white").beam((0.3, 0.96, zf + 0.03), (17.9, 0.96, zf + 0.03), 0.09)
    K.beam((0.3, 0.96, 83.5), (17.9, 0.96, 83.5), 0.05)
    K.beam((1.0, 2.68, zf), (18.3, 2.68, zf), 0.12, 0.16)
    for i in range(27):
        u = 0.9 + 0.6525 * i
        arch = i % 2 == 1
        K.beam((u, 0.96, walk - 0.05), (u, 0.96, zf), 0.12 if arch else 0.06)
        if arch:
            K.beam((u, 0.96, zf - 0.02), (u, 2.68, zf - 0.02), 0.14, 0.12)
            K.beam((u, 2.68, 82.7), (u, 2.68, zf), 0.12)
    # slanting hood where the pipes come in from the hinge
    for o in (0.0, 0.17):
        K.beam((0.02 + o, 0.76, zf + 0.06), (0.86 + o, 2.86, zf + 0.06), 0.1, 0.05)
    for u, v in ((0.05, 0.8), (0.88, 2.8)):
        K.beam((u, v, 82.75), (u, v, zf + 0.06), 0.09)
    # back walkway: starts east of the corner post, in front of which only its railing goes on
    K.mat("steelD").box((4.0, 2.76, 83.04), (13.4, 3.35, 83.1))
    K.mat("white")
    railing(K, [(4.0, 3.33, 83.1), (10.1, 3.33, 83.1)], 1.1, 1.3, 0.035)
    railing(K, [(10.35, 3.33, 83.1), (13.37, 3.33, 83.1), (13.37, 2.75, 83.1)], 1.1, 1.3, 0.035)
    railing(K, [(1.7, 2.72, zf), (4.0, 2.72, zf)], 0.85, 1.2, 0.035)
    K.mat("black")
    for u in np.arange(4.3, 13.4, 1.8):
        K.beam((u, ARM_D, 82.75), (u, 3.33, 82.98), 0.1, 0.12)


def valve(K, p, d, r):
    """Flanged ball valve in a pipe of radius r along d, with its air drive on top"""
    d, k, drive = unit(V(*d)), r / 0.1, 0.3 + 1.7 * r
    parts.ball_body(K, p, x=d, k=k)
    c = V(*p) - d * 0.045 * k + V(0, 0, 0.2 * k + 0.27 * drive)
    parts.rack_drive(K, c, x=d, k=drive, m="castG")


def arm_lines(K):
    """Pipes inside the open frame, from the photos of 7 December: insulated ones with valves half-way, two
    bare tubes above them that turn down, three yellow labels on the pipe nearest the booster"""
    K.mat("black")
    for v, z, r in ((1.38, 82.98, 0.16), (1.92, 83.25, 0.25), (2.42, 83.3, 0.14)):
        K.tube((-0.5, v, z), (12.9, v, z), r, 18)
    for v, z, r in ((1.25, 83.2, 0.14), (1.65, 83.35, 0.2), (2.28, 83.4, 0.2)):
        K.tube((13.2, v, z), (17.6, v, z), r, 18)
    K.tube((12.9, 1.92, 83.25), (13.2, 2.28, 83.4), 0.2, 16)
    K.tube((12.9, 1.38, 82.98), (13.2, 1.65, 83.35), 0.16, 16)
    K.mat("steel")
    for v in (2.1, 2.24):
        K.pipe(
            [(1.0, v, 83.72), (13.15 + (v - 2.1), v, 83.78), (13.15, 1.42, 83.78), (13.15, 1.4, 83.2)],
            0.045,
            12,
        )
    for a, v, b in ((12.85, 2.54, 1.36), (13.93, 1.74, 1.42)):
        K.pipe([(17.9, v, 83.86), (a, v, 83.86), (a, b, 83.86), (a, b, 83.2)], 0.055, 12)
    for p, r in (
        ((7.1, 2.42, 83.3), 0.13),
        ((7.85, 2.42, 83.3), 0.13),
        ((7.55, 1.92, 83.3), 0.2),
        ((13.5, 2.28, 83.4), 0.16),
    ):
        valve(K, p, (1, 0, 0), r)
    for u, v, z in ((5.64, 1.92, 83.5), (8.9, 1.6, 83.35), (10.85, 1.6, 83.35), (15.1, 1.5, 83.4)):
        K.mat("steel").tube((u, v, z - 0.1), (u, v, z + 0.18), 0.05, 12)
        K.lathe(
            (u - 0.12, v, z + 0.18),
            (u + 0.12, v, z + 0.18),
            [(0, 0.05), (0.2, 0.08), (0.8, 0.08), (1, 0.05)],
            12,
        )
    for u in (14.15, 15.5, 16.83):
        K.mat("yellow").box((u - 0.18, 2.18, 83.595), (u + 0.18, 2.38, 83.615))
        K.mat("dark").box((u - 0.12, 2.25, 83.613), (u + 0.12, 2.31, 83.62))


def slope_rail(K, pts):
    """Inner handrail of the platform: level beside the cage, then down to the deck"""
    a, b, c = (V(*p) for p in pts)
    up = V(0, 0, 1)
    for f in (0.5, 1.0):
        K.beam(a + up * 1.07 * f, b + up * 1.07 * f, 0.06)
        K.beam(b + up * 1.07 * f, c + (a - b) * 0.12 * (1 - f) * 2 + up * 0.03, 0.06)
    for p in (a, (a + b) / 2, b):
        K.beam(p, p + up * 1.07, 0.06)
    m = (b + c) / 2
    K.beam(m, m + up * 0.53, 0.06)


def connector(K, zd):
    """Equipment on the platform, in the platform's own frame: pipe frame with valves, cage with racks of
    tubes, hoses over their frame into the plate at the tip. Plan from aerial photos of 7 and 13 December 2026
    (0.2 m), heights from the photos of 7 December and video f300 to f700. The number of hoses is a guess."""

    def bar(a, b, w, h=None):
        K.beam((a[0], a[1], zd + a[2]), (b[0], b[1], zd + b[2]), w, h)

    def rod(a, b, r, n=12):
        K.tube((a[0], a[1], zd + a[2]), (b[0], b[1], zd + b[2]), r, n)

    # pipe frame between the arm and the cage
    K.mat("steel")
    for v, u0 in ((-0.84, 0.5), (0.84, -0.5)):
        bar((u0, v, 1.1), (2.68, v, 1.1), 0.12, 0.16)
        for u in np.linspace(u0, 1.95, 3):
            bar((u, v, -0.05), (u, v, 1.05), 0.08)
        bar((u0, v, 0.55), (2.68, v, 0.55), 0.05)
    bar((0.5, -0.84, 1.1), (-0.5, 0.84, 1.1), 0.16, 0.12)
    bar((1.95, -0.84, 1.1), (1.95, 0.84, 1.1), 0.08)
    for m, r, a, v, z in (
        ("black", 0.13, (17.4, 1.25, 83.2), -0.62, 0.5),
        ("black", 0.17, (17.4, 1.65, 83.35), -0.28, 0.72),
        ("black", 0.17, (17.4, 2.28, 83.4), 0.16, 0.72),
        ("steel", 0.055, (17.7, 1.74, 83.86), 0.42, 1.0),
        ("steel", 0.055, (17.7, 2.54, 83.86), 0.62, 1.0),
    ):
        K.mat(m).pipe([arm_to_tip(*a), (0.12, v, zd + z), (3.0, v, zd + z)], r, 16, 1.6)
    for u, v, z, r in ((0.55, -0.28, 0.72, 0.15), (1.3, -0.62, 0.5, 0.12), (1.45, 0.16, 0.72, 0.15)):
        valve(K, (u, v, zd + z), (1, 0, 0), r)
    K.mat("yellow").box((1.86, 0.06, zd + 0.885), (2.2, 0.26, zd + 0.905))
    # cage: racks of short tubes, corrugated hoses, small cabinets
    u0, u1, v0, v1, h = 2.68, 4.22, -0.8, 1.0, 1.72
    K.mat("steel")
    for u in (u0, 3.06, u1):
        for v in (v0, v1):
            bar((u, v, 0), (u, v, h), 0.09)
        bar((u, v0, h), (u, v1, h), 0.1)
    for v in (v0, v1):
        for z in (0.5, 1.15, h):
            bar((u0, v, z), (u1, v, z), 0.07)
        for u in np.linspace(3.18, u1 - 0.12, 8):
            bar((u, v, 0.5), (u, v, h), 0.03)
    # panel the hoses are bolted to
    K.mat("black")
    parts.rbox(K, (u1 + 0.02, 0.1, zd + 0.98), (0.04, 1.86, 0.98), 0.006)
    K.mat("zinc")
    for v in np.linspace(v0 + 0.02, v1 - 0.02, 12):
        for z in (0.54, 1.42):
            parts.nut(K, (u1 + 0.04, v, zd + z), (1, 0, 0), 0.03, 0.4)
    K.mat("steelD")
    for v in np.arange(v0 + 0.1, v1, 0.1):  # two rows of short tubes between the first two bars
        for u in (2.8, 2.93):
            rod((u, v, h - 0.3), (u, v, h + 0.12), 0.03, 10)
    K.mat("steel")
    for z in (h - 0.26, h + 0.06):
        bar((2.87, v0, z), (2.87, v1, z), 0.05, 0.03)
    for g in (-0.42, 0.52):
        for i in range(5):
            v = g + 0.085 * (i - 2)
            K.pipe(
                [
                    (3.1, v, zd + 1.05),
                    (3.24, v, zd + 1.62),
                    (3.5, v + 0.1, zd + 1.74),
                    (3.78, v - 0.08, zd + 1.7),
                    (4.0, v, zd + 1.45),
                    (4.19, v, zd + 1.3),
                ],
                0.034,
                12,
                4,
            )
    for i, v in enumerate((-0.5, 0.05, 0.6)):
        K.mat("grey").cbox((3.6, v, zd + 0.6), (0.6, 0.42, 1.0 - 0.12 * i))
    # raised walkways beside the cage, two pale steps down to the deck, inner handrails
    for v, w in ((-1.2, 0.62), (1.32, 0.52)):
        K.mat("steelD")
        bar((0.75, v, 0.4), (3.3, v, 0.4), w, 0.06)
        K.mat("white")
        for i in range(2):
            bar((3.5 + 0.34 * i, v, 0.28 - 0.13 * i), (3.82 + 0.34 * i, v, 0.28 - 0.13 * i), w, 0.05)
    K.mat("steel")
    slope_rail(K, ((4.3, 1.06, zd), (5.6, 1.12, zd), (7.45, 1.4, zd)))
    slope_rail(K, ((4.3, -0.92, zd), (5.3, -0.96, zd), (7.2, -1.12, zd)))
    # frame that carries the hoses: two crossbars on struts, three curved saddles over them
    uf = 6.16
    K.mat("black")
    for u, z in ((uf, 0.86), (uf + 0.88, 0.86)):
        bar((u, -0.86, z), (u, 1.1, z), 0.12, 0.13)
    for v, foot in ((-0.8, -0.98), (1.04, 1.16)):
        bar((uf - 0.75, foot, 0), (uf, v, 0.86), 0.13)
        bar((uf + 1.2, foot, 0), (uf + 0.88, v, 0.86), 0.13)
        bar((uf + 0.88, foot, 0.02), (uf, v, 0.84), 0.09)
    for v in (-0.8, 0.13, 1.02):
        armparts.rocker(K, (uf + 0.44, v, zd + 0.55), k=0.66 / 0.72)
        K.mat("black")
        for s in (-0.44, 0.44):
            bar((uf + 0.44 + s, v, 0.86), (uf + 0.44 + s * 0.97, v, 0.98), 0.1, 0.05)
    head = (9.88, 0.1, zd + 1.0)
    hoses(K, zd, uf + 0.44, u1 + 0.04, head)
    # sled: rails on the well's edge with rollers, cross plate, struts to the head
    for v in (-0.86, 1.06):
        K.mat("black")
        parts.rbox(K, (8.87, v, zd + 0.03), (1.95, 0.2, 0.03), 0.004)
        parts.rbox(K, (8.87, v, zd + 0.12), (1.95, 0.03, 0.18), 0.004)
        parts.rbox(K, (8.87, v, zd + 0.215), (1.95, 0.13, 0.025), 0.004)
        for u in (8.75, 9.55):
            for s in (-1, 1):
                parts.rbox(K, (u, v + s * 0.1, zd + 0.28), (0.24, 0.02, 0.22), 0.01)
            K.mat("tubing").tube((u, v - 0.075, zd + 0.275), (u, v + 0.075, zd + 0.275), 0.045, 20)
            K.tube((u, v - 0.13, zd + 0.275), (u, v + 0.13, zd + 0.275), 0.018, 12)
            K.mat("zinc")
            for s in (-1, 1):
                parts.nut(K, (u, v + s * 0.11, zd + 0.275), (0, s, 0), 0.034, 0.3)
            K.mat("black")
        K.mat("zinc")
        for u in np.linspace(8.0, 9.75, 8):
            for s in (-0.07, 0.07):
                parts.nut(K, (u, v + s, zd + 0.045), (0, 0, 1), 0.026, 0.5)
    K.mat("black")
    parts.rbox(K, (9.2, 0.1, zd + 0.375), (0.98, 1.98, 0.03), 0.006)
    for v in (-0.62, 0.1, 0.82):
        parts.rbox(K, (9.2, v, zd + 0.42), (0.9, 0.03, 0.07), 0.004)
        bar((9.74, v, 0.46), (9.8, v, 1.0), 0.1, 0.05)
        bar((8.85, v, 0.42), (9.76, v, 1.28), 0.07)
        K.mat("zinc")
        for u in (8.8, 8.95, 9.6):
            parts.nut(K, (u, v + 0.05, zd + 0.39), (0, 0, 1), 0.03, 0.5)
        K.mat("black")
    armparts.coupling_head(K, head)
    # two floodlights at the edge of the well
    for u, v in ((7.98, -1.06), (7.62, 1.66)):
        K.mat("steelD")
        bar((u, v, 0), (u, v, 0.28), 0.06)
        bar((u - 0.1, v, 0.36), (u + 0.08, v, 0.36), 0.3, 0.22)
        K.mat("white")
        bar((u + 0.08, v, 0.36), (u + 0.1, v, 0.36), 0.26, 0.18)


def hoses(K, zd, us, up, head):
    """Hoses of the connector: from the cage's panel (face at u = up) down through the well in a deep bow, up
    over the saddles (their middle at us) and into the back of the head. Two large ones and five of middle
    size from ground-level photos of 2026; the eight thin ones are clamped side by side above them."""
    R, zs, back = 0.66, zd + 0.55, head[0] - 0.1
    runs = (
        # v in the bow, height on the panel, radius, place on the head (across, up), lowest point, wraps
        (-0.42, 0.82, 0.105, (-0.36, 0.0), 80.95, (("sleeve", 0.2, 0.34), ("foil", 0.86, 0.94))),
        (
            0.50,
            0.82,
            0.105,
            (0.36, 0.0),
            80.9,
            (("foil", 0.2, 0.25), ("foil", 0.72, 0.79), ("foil", 0.88, 0.93)),
        ),
        (-0.68, 1.12, 0.06, (-0.60, 0.17), 81.2, (("foil", 0.8, 0.86),)),
        (-0.20, 1.10, 0.06, (-0.09, 0.19), 81.05, ()),
        (0.03, 0.78, 0.06, (-0.09, -0.19), 81.3, (("sleeve", 0.3, 0.42),)),
        (0.25, 1.10, 0.06, (0.09, 0.19), 81.0, (("foil", 0.84, 0.9),)),
        (0.78, 1.12, 0.06, (0.60, 0.17), 81.2, ()),
    )
    for v, z, r, (y, h), low, wraps in runs:
        nose = 2 * r  # length of the end fitting
        o, y = R + r, head[1] + y
        path = [
            (up + nose, v, zd + z),
            (up + nose + 0.12, v, zd + z - 0.02),
            (4.86, v, zd + 0.1),
            (4.93, v, zd - 0.9),
            (5.08, v, low + 0.32),
            (5.4, v, low),
            (5.72, v, low + 0.32),
            (5.84, v, zd - 0.9),
            (us - o, v, zs - 0.15),
            (us - 0.7 * o, v, zs + 0.71 * o),
            (us, v, zs + o),
            (us + 0.8, v * 0.8 + y * 0.2, zd + 1.22),
            (us + 1.9, v * 0.3 + y * 0.7, zd + 1.02 + 0.6 * h),
            (back - nose - 0.35, y, head[2] + h),
            (back - nose, y, head[2] + h),
        ]
        armparts.hose(K, path, r, "braid", wraps)
    for g, (c, y) in enumerate(((-0.34, -0.42), (0.42, 0.18))):
        for i in range(4):
            r, e = 0.028, 0.0644 * (i - 1.5)
            o, v, y1 = R + 0.27, c + e, head[1] + y + e * 1.5
            path = [
                (up + 0.056, v * 1.6, zd + 1.34),
                (up + 0.2, v * 1.6, zd + 1.3),
                (4.72 + 0.03 * i, v * 1.3, zd + 0.7),
                (4.95, v, zd - 0.45),
                (5.4, v, zd - 1.05 + 0.05 * i),
                (5.72, v, zd - 0.3),
                (us - o, v, zs + 0.05),
                (us - 0.7 * o, v, zs + 0.71 * o),
                (us, v, zs + o),
                (us + 0.95, v, zd + 1.5),
                (us + 1.9, v, zd + 1.5),
                (back - 0.3, y1, zd + 1.5),
                (back - 0.005, y1, head[2] + 0.5),
            ]
            armparts.hose(K, path, r, "sleeve" if (i + g) % 4 == 1 else "braid")
        for u, z in ((us, zs + R + 0.27), (us + 0.95, zd + 1.5), (us + 1.9, zd + 1.5)):
            armparts.hose_clamp(K, (u, c, z), n=4, r=0.028)


def tip_apron(K, zd):
    """Shelf of mesh in front of the connector, on white brackets that lean out from the deck. Its outer edge
    bends inwards to follow the booster. Corners solved from four aerial photos of December 2026 (0.2 m)."""
    up = V(0, 0, 1)
    z = zd + 1.12
    out = [V(11.13, -1.37, z), V(11.05, -0.5, z), V(10.92, 0.33, z), V(10.97, 1.2, z), V(11.03, 2.06, z)]
    inn = [V(10.6, -1.38, z), V(10.59, -0.5, z), V(10.57, 0.33, z), V(10.54, 1.2, z), V(10.5, 2.0, z)]
    low = [V(10.45, v, zd + 0.1) for v in (-1.35, -0.5, 0.33, 1.2, 2.03)]
    K.mat("steelD")
    for i in range(4):
        K.slab([inn[i], out[i], out[i + 1], inn[i + 1]], 0.02)
    K.mat("dark")
    for i in range(4):  # bracing under the mesh
        a, b = (inn[i], out[i + 1]) if i % 2 else (out[i], inn[i + 1])
        K.beam(a - up * 0.05, b - up * 0.05, 0.05)
    K.mat("white")
    for row, w in ((out, 0.09), (inn, 0.05), (low, 0.09)):
        for a, b in zip(row, row[1:]):
            K.beam(a, b, w)
    for i in range(5):
        K.beam(out[i], inn[i], 0.05)
        K.beam(low[i], inn[i], 0.06)
        K.beam(low[i], (out[i] + inn[i]) / 2 + up * (-0.03), 0.06)
        K.beam(V(9.95, low[i][1], zd - 0.02), low[i], 0.08, 0.1)
    for i in range(4):  # zigzag between the lower tube and the outer edge
        m = (low[i] + low[i + 1]) / 2
        K.beam(out[i], m, 0.05)
        K.beam(m, out[i + 1], 0.05)
    # small guard at each end, sloping down to the platform's railing
    for a, b, c, e in (
        (inn[0], out[0], V(11.09, -0.92, z), V(9.98, -1.44, z)),
        (inn[-1], out[-1], V(11.0, 1.6, z), V(9.98, 2.1, z)),
    ):
        for h in (0.45, 0.9):
            K.beam(a + up * h, b + up * h, 0.05)
            K.beam(b + up * h, c + up * h, 0.05)
            K.beam(a + up * h, e + up * (h - 0.92), 0.05)
        for p in (a, b, c):
            K.beam(p, p + up * 0.9, 0.06)


def boom(K):
    """Platform at the arm's end, in its own frame: u towards the booster, v to the north-east. Plan solved
    from aerial photos of 7 and 13 December 2026, which agree to 0.3 m; heading and heights as in video f300
    to f700. In the video it seems some 3 m further south: the video camera's error at this height."""
    up, zd = V(0, 0, 1), 82.88
    # truss under the deck: posts and falling diagonals, a plated floor with zigzag ribs beneath, two
    # handrails and a toe strip along each side
    e, s0, s1 = 9.1, -1.2, 1.8

    def zb(u):  # top of the floor
        return 79.55 + 1.1 * u / e

    posts = (0, 1.85, 3.7, 5.5, 7.3, e)
    for v, o in ((s0, -0.13), (s1, 0.13)):
        K.mat("black").beam((0, v, zd - 0.32), (e + 0.15, v, zd - 0.32), 0.26, 0.3)
        K.beam((-0.1, v, zb(0) - 0.15), (e + 0.28, v, zb(e) - 0.15), 0.26, 0.32)
        for u in posts:
            K.beam((u, v, zb(u)), (u, v, zd - 0.4), 0.24)
        for a0, b0 in zip(posts, posts[1:]):
            K.beam((a0 + 0.1, v, zd - 0.45), (b0 - 0.1, v, zb(b0) + 0.05), 0.2, 0.22)
        for h in (0.72, 1.3):
            K.beam((0, v + o, zb(0) + h), (e, v + o, zb(e) + h), 0.05, 0.08)
        K.mat("steelD").beam((0, v + o, zb(0) + 0.12), (e, v + o, zb(e) + 0.12), 0.02, 0.2)
    K.mat("black").slab(
        [
            (-0.1, s0 + 0.05, zb(0) - 0.12),
            (e + 0.28, s0 + 0.05, zb(e) - 0.12),
            (e + 0.28, s1 - 0.05, zb(e) - 0.12),
            (-0.1, s1 - 0.05, zb(0) - 0.12),
        ],
        0.06,
    )
    for u in posts:
        for z in (zb(u) - 0.2, zd - 0.32):
            K.beam((u, s0, z), (u, s1, z), 0.2, 0.24)
    K.mat("steelD")
    zig = np.linspace(0, e, 9)
    for i, (a0, b0) in enumerate(zip(zig, zig[1:])):
        a, b = (s1 - 0.1, s0 + 0.1) if i % 2 else (s0 + 0.1, s1 - 0.1)
        K.beam((a0, a, zb(a0) - 0.33), (b0, b, zb(b0) - 0.33), 0.2, 0.08)
    # joints of the posts on the chords, brackets of the deck, survey targets, banks of tubes along both sides
    rise = 1.1 / e
    for v, s in ((s0, 1), (s1, -1)):
        for u in posts:
            low = max(u, 0.2)
            armparts.truss_node(K, (low, v - s * 0.133, zb(low) - 0.15), x=(s, 0, s * rise))
            armparts.truss_node(K, (low, v - s * 0.133, zd - 0.32), x=(-s, 0, 0), z=(0, 0, -1), k=0.94)
        for u in (0.9, 1.85, 3.0, 4.2, 5.5, 6.7, 7.9, 8.9):
            armparts.deck_bracket(K, (u, v, zd - 0.17), x=(s, 0, 0))
        for u in posts[2:5]:
            armparts.target(K, (u, v - s * 0.12, zb(u) + 1.5), x=(s, 0, 0))
        for i in range(5):
            a = 0.12 + 1.8 * i if s > 0 else e - 1.8 * i
            armparts.tube_bank(K, (a, v + s * 0.22, zb(a) + 0.3), x=(s, 0, s * rise))
    for u, w, h in ((3.4, 0.5, 0.8), (4.3, 0.7, 0.6), (6.6, 0.5, 0.8), (7.9, 0.7, 0.6)):
        for v, s in ((s0 + 0.62, 1), (s1 - 0.62, -1)):
            if s < 0 and u < 4:
                continue
            K.mat("black")
            for o in (-0.3 * w, 0.3 * w):
                K.beam((u + o, v + s * 0.025, zb(u) - 0.1), (u + o, v + s * 0.025, zd - 0.35), 0.05, 0.05)
            armparts.cabinet(K, (u, v, zb(u) + 1.45), x=(s, 0, 0), w=w, h=h)
    # end plate with four small connectors
    ve = s0 - 0.05
    K.mat("black").beam((e + 0.12, ve, zb(e) + 0.05), (e + 0.12, ve, zd - 0.45), 0.34, 0.06)
    for i, h in enumerate((0.45, 0.75, 1.0, 1.55)):
        c = V(e + 0.24, ve, zb(e) + h)
        K.mat("castG")
        parts.rbox(K, c, (0.18, 0.17, 0.2), 0.012)
        K.mat("zinc")
        parts.corner_screws(K, c + (0.09, 0, 0), (0, 0.065, 0), (0, 0, 0.08), (1, 0, 0), 0.016)
        armparts.plug(K, c + (0.09, 0, 0), k=1.8, m="red" if i % 2 else "label")
    # stair on the south-west side down to a small railed platform
    K.mat("black").stair((0.35, -2.1, zd + 0.02), (3.2, -2.1, zb(3.2) + 0.1), 0.75)
    f = [(u, v, zb(3.4) + 0.1) for u, v in ((3.15, -2.6), (4.35, -2.6), (4.35, -1.33), (3.15, -1.33))]
    K.mat("steelD").slab(f, 0.12)
    K.mat("black")
    railing(K, [f[0], f[1], f[2]], 1.1, 0.8, 0.03)
    for u in (3.2, 4.3):
        K.beam((u, -2.55, zb(3.4) - 0.1), (u, s0, zb(3.4) - 0.25), 0.14, 0.2)
    # inside: rack of bottles
    for i in range(5):
        a0, b0 = V(0.45 + 0.27 * i, -0.65, zb(1) + 0.15), V(0.45 + 0.27 * i, -0.65, zb(1) + 1.5)
        K.mat("white").tank(a0, b0, 0.11, 0.6, 16)
        K.mat("steelD").tube(b0, b0 + up * 0.12, 0.03, 12)
    for h in (0.4, 1.1):
        K.beam((0.3, -0.53, zb(1) + h), (1.7, -0.53, zb(1) + h), 0.05, 0.08)
    # deck round the open well under the pipes and hoses; the well is wider near the tip
    K.mat("steelD")
    for poly in (
        ((0.3, -2.18), (0.6, -2.18), (0.6, -0.9), (0.43, -0.79), (-0.33, -1.59)),
        ((0.6, -1.6), (3.3, -1.55), (3.3, -0.9), (0.6, -0.9)),
        ((3.3, -1.55), (5.5, -1.92), (5.5, -0.9), (3.3, -0.9)),
        ((5.5, -1.92), (9.1, -1.92), (9.3, -1.82), (9.3, -0.9), (5.5, -0.9)),
        ((9.3, -1.82), (9.95, -1.47), (9.95, 2.13), (9.3, 2.44)),
        ((7.6, 1.66), (9.3, 1.66), (9.3, 2.44), (9.0, 2.57), (7.6, 2.57)),
        ((5.5, 1.05), (7.6, 1.32), (7.6, 2.57), (5.5, 2.57)),
        ((3.4, 0.95), (5.5, 1.05), (5.5, 2.57), (3.4, 1.65)),
        ((-0.6, 0.9), (3.4, 0.95), (3.4, 1.65), (-0.6, 1.62)),
    ):
        K.prism(poly, zd - 0.1, zd)
    K.mat("steel")
    for a, b in (
        ((0.6, -1.58), (3.3, -1.53)),
        ((3.3, -1.53), (5.5, -1.9)),
        ((5.5, -1.9), (9.1, -1.9)),
        ((9.1, -1.9), (9.97, -1.45)),
        ((-0.6, 1.6), (3.4, 1.63)),
        ((3.4, 1.63), (5.5, 2.55)),
        ((5.5, 2.55), (9.0, 2.55)),
        ((9.0, 2.55), (9.97, 2.1)),
        ((5.7, -0.9), (9.3, -0.9)),
        ((7.6, 1.66), (9.3, 1.66)),
        ((8.85, 0.4), (9.2, 1.6)),
        ((7.4, 0.9), (7.6, 1.6)),
    ):
        K.beam((*a, zd - 0.02), (*b, zd - 0.02), 0.1, 0.24)
    # railings in three parts a side: the middle one, between double posts, comes out
    for part in (
        ((0.6, -1.58), (3.3, -1.53), (5.5, -1.9), (7.65, -1.9)),
        ((7.75, -1.9), (8.28, -1.9)),
        ((8.38, -1.9), (9.1, -1.9), (9.97, -1.43)),
        ((-0.6, 0.92), (-0.6, 1.6), (3.4, 1.63), (5.5, 2.55), (7.68, 2.55)),
        ((7.78, 2.55), (8.26, 2.55)),
        ((8.36, 2.55), (9.0, 2.55), (9.97, 2.1)),
    ):
        railing(K, [(*p, zd) for p in part], 1.12, 1.2, 0.03)
    tip_apron(K, zd)
    connector(K, zd)


def arm_hinge(K):
    """Frame of round tubes that carries the arm on the tower's west side, its three brackets, and the lines
    across the hinge. Heights from video f1 to f700; front node, shape, tube sizes and the run of the pipes
    from aerial photos of 7 and 13 December 2026 (0.3 m). The rear end lies in shadow in all of them: it
    keeps the distance to the front node that the video gives."""
    up = V(0, 0, 1)
    y, low = (-2.97, 1.4, 5.8), (75.6, 73.85, 72.35)
    top = 82.95
    K.mat("black")
    rows = []
    for x0, x1 in ((-9.24, -8.88), (-7.25, -7.18)):
        t = [V(x0 + (x1 - x0) * i / 2, y[i], top) for i in range(3)]
        b = [V(q[0], q[1], h) for q, h in zip(t, low)]
        mid = V(t[2][0], 4.9, 78.9)  # knee of the hinge post
        rows.append((t, b, mid))
        tubes = [
            (t[2], t[1], 0.27),
            (t[2], mid, 0.27),
            (mid, b[2], 0.27),
            (b[2], b[1], 0.27),
            (t[1], t[1] - up * 1.9, 0.2),
        ]
        if x0 < -8:  # only the outer row reaches the front
            tubes += [(t[1], t[0], 0.27), (mid, t[0], 0.25), (mid, b[0], 0.25), (b[1], b[0], 0.27)]
            tubes += [(t[0], b[0], 0.25), (t[0], b[1], 0.23)]
        for p, q, r in tubes:
            K.tube(p, q, r, 18)
        for q in (*t, *b, mid) if x0 < -8 else (*t[1:], *b[1:], mid):  # ball of weld metal at the nodes
            K.lathe(
                q - up * 0.3, q + up * 0.3, [(0, 0.12), (0.2, 0.27), (0.5, 0.31), (0.8, 0.27), (1, 0.12)], 18
            )
    (t, b, mid), (t1, b1, mid1) = rows
    for p, q, r in (
        (t[1], t1[1], 0.2),
        (t[2], t1[2], 0.2),
        (b[1], b1[1], 0.2),
        (b[2], b1[2], 0.2),
        (mid, mid1, 0.2),
        (t[2], b1[2], 0.16),
        (t1[1], b1[1], 0.23),
        (t[0], t1[1], 0.2),
        (b[0], b1[1], 0.2),
    ):
        K.tube(p, q, r, 16)
    # hinge post on the tower's side, with three pinned brackets from the north-west post
    h = V(-8.05, 6.45, 0)
    K.mat("black").tube(h + up * 72.0, h + up * 83.7, 0.24, 18)
    for z in (72.9, 78.2, 83.0):
        for q in ((-8.88, 5.8), (-7.18, 5.8)):
            K.mat("black").beam(h + up * z, V(*q, z), 0.3, 0.3)
    for z in (72.4, 77.75, 83.45):
        K.mat("grey")
        arm = [(-6.45, 11.2), (-8.5, 7.0), (-8.55, 6.3), (-8.05, 5.9), (-7.55, 6.3), (-6.45, 8.6)]
        for o in (-0.27, 0.22):
            K.prism(arm, z + o, z + o + 0.05)
        for p, q in ((arm[0], arm[1]), (arm[5], arm[4]), ((-6.45, 9.9), (-7.95, 7.3))):
            K.beam((*p, z), (*q, z), 0.05, 0.46)
        K.beam((-7.6, 7.1, z - 0.02), (-5.9, 8.0, z - 0.02), 0.3, 0.4)
        K.mat("steelD")
        for o in (-0.42, 0.29):
            K.tube(h + up * (z + o), h + up * (z + o + 0.13), 0.44, 20)
        K.bolts(h + up * (z + 0.42), up, 0.34, 10, 0.03, 0.05)
        # bolts where the bracket meets the post
        bolt_heads(
            K, [(-6.62, 9.6 + 0.18 * i, z + o) for i in range(8) for o in (-0.45, 0.45)], (-1, 0, 0), 0.06
        )
        K.mat("grey").box((-6.6, 9.45, z - 0.6), (-6.43, 11.1, z + 0.6))
    # swing cylinder between the post and the knee: clamps, black bellows, rod and clevis
    a, e = V(-6.95, 9.2, 78.9), mid + V(0.25, 0.35, 0)
    d = unit(e - a)
    armparts.swing_ram(K, a, x=d, k=np.linalg.norm(e - a) / 4.3)
    K.mat("grey").beam(a + V(0.5, 0.15, 0), a, 0.5, 0.6)
    for o in (-0.24, 0.24):
        K.mat("black").beam(e + up * o - d * 0.35, mid + up * o, 0.5, 0.07)

    def flange(c, n, r):
        parts.flange(K, c, x=n, k=r / 0.25, m="bareplate")

    def bellows(c0, c1, r):
        """metal bellows in a pipe, a bolted flange at each end, tie rods between them"""
        c0, c1 = V(*c0), V(*c1)
        w = [(0, r)]
        for i in range(9):
            w += [((i + 0.3) / 9, r * 1.17), ((i + 0.7) / 9, r * 1.17), ((i + 0.99) / 9, r)]
        K.mat("tubing").lathe(c0, c1, w, 32)
        flange(c0, c1 - c0, r)
        flange(c1, c1 - c0, r)
        K.mat("zinc")
        for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            o = V(x, y, 0) * r * 1.62
            K.tube(c0 + o - (c1 - c0) * 0.12, c1 + o + (c1 - c0) * 0.12, 0.013, 8)
            for c, n in ((c0, c0 - c1), (c1, c1 - c0)):
                parts.rbox(
                    K, c + V(x, y, 0) * r * 1.52, (0.05 + 0.05 * abs(x), 0.05 + 0.05 * abs(y), 0.03), 0.004
                )
                parts.nut(K, c + o + unit(n) * 0.015, n, 0.032, 0.5)

    # upper line: insulated in sheet metal on the tower, bellows at the hinge, black along the frame's top
    xh, xf = -8.7, -9.65  # beside the hinge post, outside the frame
    K.mat("black").tube((-6.9, 7.0, 79.8), (-6.9, 7.0, 80.75), 0.25, 18)
    K.mat("alu").pipe(
        [(-6.9, 7.0, 80.7), (-6.9, 7.0, 81.75), (-8.4, 7.2, 81.75), (xh, 6.7, 81.2), (xh, 6.7, 81.65)],
        0.28,
        18,
        2,
    )
    bellows((xh, 6.7, 81.65), (xh, 6.7, 82.35), 0.24)
    K.mat("taupe").pipe(
        [
            (xh, 6.7, 82.4),
            (xh, 6.6, 82.9),
            (xh - 0.4, 5.7, 83.3),
            (xh - 0.4, 5.4, 84.0),
            (xf + 0.3, 4.4, 84.05),
        ],
        0.2,
        18,
        2,
    )
    K.mat("black").pipe([(xf + 0.3, 4.4, 84.05), (xf + 0.35, 1.7, 83.95), (xf + 0.75, -1.5, 83.6)], 0.24, 18)
    # lower line: along the tower, bellows, black across, up the outside of the frame
    K.mat("alu").pipe(
        [(-6.8, 8.6, 73.6), (-6.95, 7.6, 73.35), (-8.45, 7.25, 73.3), (xh, 6.7, 73.4), (xh, 6.7, 74.35)],
        0.28,
        18,
        2,
    )
    bellows((xh, 6.7, 74.35), (xh, 6.7, 75.1), 0.24)
    K.mat("taupe").pipe([(xh, 6.7, 75.15), (xh, 6.7, 75.9), (xf, 5.6, 75.95)], 0.2, 18, 2)
    K.mat("black").tube((xf, 5.3, 75.95), (xf, 3.3, 75.95), 0.24, 18)
    K.mat("taupe").pipe(
        [(xf, 5.6, 75.95), (xf, 2.8, 75.95), (xf, 2.8, 84.1), (xf + 0.4, 2.2, 84.15)], 0.2, 18, 2.4
    )
    for z0, z1 in ((76.7, 77.8), (78.5, 79.9), (80.4, 83.3)):  # insulated lengths of the riser
        K.mat("black").tube((xf, 2.8, z0), (xf, 2.8, z1), 0.24, 18)
    for z in (78.25, 80.15, 83.55):
        armparts.pipe_fork(K, (xf, 2.8, z))
    # small line with a rotary flange
    xs = xh - 0.55
    K.mat("black").pipe(
        [(-6.9, 6.1, 73.8), (-6.9, 6.1, 76.1), (-6.9, 7.8, 76.1), (xs, 7.6, 76.1), (xs, 7.1, 76.1)],
        0.09,
        14,
        3,
    )
    K.mat("taupe").pipe([(xs, 7.2, 76.1), (xs, 6.65, 76.1), (xs, 6.65, 77.0)], 0.08, 14, 2)
    flange((xs, 6.65, 77.1), up, 0.13)
    K.mat("taupe").pipe(
        [
            (xs, 6.65, 77.1),
            (xs, 6.65, 77.5),
            (xf, 5.7, 78.0),
            (xf, 5.7, 82.2),
            (xf, 4.3, 82.2),
            (xf, 4.2, 84.0),
        ],
        0.08,
        14,
        2,
    )
    K.mat("black").tube((xf, 5.7, 79.0), (xf, 5.7, 81.2), 0.1, 14)
    K.tube((xf, 5.4, 82.2), (xf, 4.6, 82.2), 0.1, 14)
    # flexible hoses between two upright plates over the hinge, straight tubes behind them
    for yp, zp in ((6.95, 85.0), (5.3, 84.7)):
        for x in (-8.77, -8.13):  # uprights and the bars that hold the hoses between them
            K.mat("grey").beam((x, yp, zp - 1.25), (x, yp, zp + 1.05), 0.12)
        for i in range(8):
            K.beam((-8.77, yp, zp + 0.68 - 0.27 * i), (-8.13, yp, zp + 0.68 - 0.27 * i), 0.05)
    for i in range(8):
        z = 85.75 - 0.27 * i
        x = -8.7 + 0.5 * (i % 2)
        K.mat("steel").tube((-6.3, 8.3, z + 0.1), (x, 7.3, z), 0.055, 12)
        armparts.hose(
            K,
            [
                (x, 7.3, z),
                (x, 6.9, z),
                (x - 0.05, 6.1, z - 0.12),
                (x, 5.3, z - 0.2),
                (x - 0.1, 4.7, z - 0.4),
                (x - 0.2, 3.9, 83.95),
                (x - 0.25, 1.6, 83.75),
                arm_point(-0.4, 1.1 + 0.2 * i, 83.4),
            ],
            0.062,
            "taupe",
            weave=False,
        )
        for y, h in ((6.95, z), (5.3, z - 0.2)):  # clamps on the two uprights
            armparts.hose_clamp(K, (x, y, h), x=(0, 1, 0), n=1, r=0.062)
    # bank of thin tubes sagging behind the frame
    K.mat("steelD").beam((-7.6, 8.1, 79.4), (-7.6, 8.1, 81.4), 0.1, 0.5)
    K.beam((-7.6, 0.1, 79.0), (-7.6, 0.1, 80.9), 0.1, 0.5)
    for i in range(14):
        z = 81.2 - 0.12 * i
        K.mat("red" if i < 2 else "steel").pipe(
            [(-7.6, 8.1, z), (-7.65, 5.9, z - 0.22), (-7.65, 2.9, z - 0.35), (-7.6, 0.1, z - 0.4)],
            0.022,
            8,
            20,
        )
        for y, h in ((7.4, z - 0.07), (4.4, z - 0.285), (1.5, z - 0.375)):  # clamp blocks on the combs
            K.mat("bareplate")
            parts.rbox(K, (-7.645, y, h), (0.07, 0.05, 0.1), 0.006)
            K.mat("zinc")
            parts.nut(K, (-7.61, y, h + 0.03), (1, 0, 0), 0.02, 0.4)
    K.mat("castG")
    for y, h in ((7.4, 80.35), (4.4, 80.13), (1.5, 80.04)):
        parts.rbox(K, (-7.7, y, h), (0.05, 0.05, 2.0), 0.004)


def qd_arm(K):
    arm_hinge(K)
    o = tower_to_world(V(*ARM_O, 0))
    K.frame(o, YAW + ARM_YAW)
    arm_truss(K)
    K.frame(tower_to_world(V(*TIP_O, 0)), YAW + TIP_YAW)
    boom(K)
    K.frame(ORIGIN, YAW)


def hung_panel(K, o, d, w, z0, z1, t=0.45):
    """Galvanised box panel hung on the outside of a wall: bevelled head and foot, two lifting lugs.
    o = its first corner on the wall (plan), d = direction along the wall; it stands out to the right of d."""
    d = unit(V(*d, 0))
    n = V(d[1], -d[0], 0)
    a, b = V(*o, 0), V(*o, 0) + d * w
    prof = [(0, z0), (t, z0 + 0.4), (t, z1 - 0.4), (0, z1)]
    v = [c + n * u + V(0, 0, z) for c in (a, b) for u, z in prof]
    K.mat("grey").add(
        v, [(3, 2, 1, 0), (4, 5, 6, 7)] + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)]
    )
    for u in (0.25, w - 0.25):
        c = a + d * u + n * (t * 0.55)
        K.beam(c + V(0, 0, z1 - 0.3), c + V(0, 0, z1 - 0.02), 0.12, 0.03, up=n)


def hung_row(K, o, d, n, w, z0, z1, narrow=0.0):
    """n panels of width w side by side, then a narrow one"""
    d = unit(V(*d))
    o = V(*o)
    for i in range(n + (narrow > 0)):
        hung_panel(K, o + d * w * i, d, (w if i < n else narrow) - 0.03, z0, z1)


def base_building(K):
    """Two-storey steel building the tower stands on, measured in aerial photos of 7 and 13
    December 2026: symmetric about the diagonal through the tower, plate walls to the south and east, roofs
    falling from the tower's foot to eaves 8.2 m high in the west and north, galvanised panels hung in front
    of the open west and north sides. A guess: the thickness of walls and roof, the columns behind the
    panels, the inner walls, and that everything reaches down to z 0 (the ground there is higher than the
    pad)."""
    top, eave, floor = 12.4, 8.2, 5.4

    def m(p):  # mirror image about the diagonal
        return (5.6 - p[1], 5.6 - p[0], *p[2:])

    p1, p2 = (-11.84, 0.38), (-10.42, -1.13)
    r1, r2 = (-6.9, 0.4), (-5.4, -1.13)  # ends of the hip at the tower
    s1, e1 = (4.83, -1.13), (6.73, 0.77)  # chamfer in the south-east
    n1, n2 = (-11.84, 16.5), (-10.95, 17.44)
    ridge = (-6.9, 12.5)
    # plate walls: south, south-east, east, and the two short diagonal ends
    K.mat("conc")
    ring = [
        (*p1, eave),
        (*p2, eave),
        (*r2, top),
        (*s1, top),
        (*e1, top),
        m((*r2, top)),
        m((*p2, eave)),
        m((*p1, eave)),
    ]
    for a, b in zip(ring, ring[1:]):
        a, b = V(*a), V(*b)
        g0, g1 = V(a[0], a[1], 0), V(b[0], b[1], 0)
        n = unit(np.cross(b - a, V(0, 0, 1)))
        K.add(
            [g0, g1, b, a, g0 - n * 0.3, g1 - n * 0.3, b - n * 0.3, a - n * 0.3],
            [(0, 1, 2, 3), (7, 6, 5, 4), (2, 6, 7, 3), (0, 3, 7, 4), (1, 5, 6, 2)],
        )
    # joints of the wall plates, a hand's breadth of shadow, with bolts beside the upright ones
    K.mat("concD")
    y = p2[1] - 0.012
    rows = (4.0, 6.25, 8.53, 10.7)

    def left(z):  # x' where the sloping edge of the south wall is at height z
        return p2[0] + max(0, (z - eave) / (top - eave)) * (r2[0] - p2[0])

    def joint(a, b):
        for q in ((a, b), (m(a), m(b))):
            K.beam(*q, 0.035, 0.03)

    for z in rows:
        joint((left(z), y, z), (s1[0], y, z))
        K.beam((*s1, z), (*e1, z), 0.05, 0.03)
    for x in (-6.2, -5.5, -4.13, 3.5):
        joint((x, y, 0), (x, y, min(top, eave + (x - p2[0]) / (r2[0] - p2[0]) * (top - eave))))
    K.beam((e1[0] + 0.012, 6.9, 0), (e1[0] + 0.012, 6.9, top), 0.035, 0.03)
    # roofs
    K.mat("concD")
    q = [(*p1, eave), (*r1, top), (*ridge, top), (*n1, eave)]
    faces = [
        [(*n1, eave), (*p1, eave), (*r1, top), (*ridge, top)],
        [m((*p1, eave)), (*n2, eave), (*ridge, top), m((*r1, top))],
        [(*p1, eave), (*p2, eave), (*r2, top), (*r1, top)],
        [m((*p2, eave)), m((*p1, eave)), m((*r1, top)), m((*r2, top))],
    ]
    for q in faces:
        K.slab(q, 0.22)
    K.add([(*n1, eave), (*ridge, top), (*n2, eave)], [(0, 2, 1)])
    deck = [r1, r2, s1, e1, m(r2), m(r1), ridge]
    tower_inside.plate(K, deck, [tower_inside.SHAFT, tower_inside.STAIRWELL], top - 0.22, top)
    # folded edge along the eaves and capping along the hips, with bolts in pairs
    K.beam((*p1, eave - 0.05), (*n1, eave - 0.05), 0.16, 0.26)
    K.beam((*n1, eave - 0.05), (*n2, eave - 0.05), 0.16, 0.26)
    K.beam((*n2, eave - 0.05), m((*p1, eave - 0.05)), 0.16, 0.26)
    K.mat("steelD")
    hips = [
        ((*p1, eave), (*r1, top)),
        ((*p2, eave), (*r2, top)),
        ((*n1, eave), (*ridge, top)),
        ((*n2, eave), (*ridge, top)),
    ]
    hips += [(m(a), m(b)) for a, b in hips[:2]]
    for a, b in hips:
        a, b = V(*a), V(*b)
        c = unit(b - a)
        w = unit(np.cross(c, V(0, 0, 1)))
        for i in range(1, 6):
            q = a + (b - a) * i / 6
            bolt_heads(K, [q + w * o + V(0, 0, 0.01) for o in (-0.16, 0.16)], (0, 0, 1), 0.09)
    for i in range(4):  # rows of paired bolts on the west and north roofs
        for f in (0.25, 0.7):
            a = V(*p1, eave) * (1 - f) + V(*r1, top) * f
            q = a + V(0, 2.0 + 3.7 * i, 0)
            for o in (-0.14, 0.14):
                for c in (q + V(0, o, 0), V(*m(q + V(0, o, 0)))):
                    if c[0] > -10:
                        bolt_heads(K, [c + V(0, 0, 0.01)], (0, 0, 1), 0.08)
    # west side: panels, the open upper bay with its railing, columns and floor edge
    K.mat("conc")
    for y0, y1, z1 in ((0.4, 0.75, eave), (5.0, 6.0, 7.75), (15.9, 16.4, eave)):
        K.box((-11.6, y0, 0 if y1 - y0 < 0.9 else floor), (-11.2, y1, z1 - 0.2))
    K.box((-11.7, 0.4, 7.72), (-11.15, 16.4, eave - 0.12))
    K.box((-11.7, 0.4, floor - 0.9), (-7, 16.6, floor))
    K.box((-11.0, 12.6, floor - 0.9), (5.1, 17.2, floor))
    hung_row(K, (-11.72, 16.4), (0, -1), 7, 1.13, 4.3, 8.2, 0.58)
    hung_row(K, (-11.72, 5.65), (0, -1), 4, 1.12, 0, 4.2, 0.47)
    K.mat("white")
    railing(K, [(-11.5, 7.85, floor), (-11.5, 0.75, floor)], 1.0, 1.4)
    for y0 in (1.3, 2.9, 6.3):  # wooden crates on the upper floor
        K.mat("tan").box((-10.7, y0, floor + 0.1), (-9.4, y0 + 1.25, floor + 1.15))
        for o in (0.0, 0.58, 1.13):
            K.box((-10.74, y0 + o, floor), (-9.36, y0 + o + 0.12, floor + 1.2))
    # north side
    K.mat("conc")
    for x, y in ((-10.9, 16.75), (-5.6, 13), (-0.3, 13), (4.6, 16.75)):
        K.box((x, y, 0), (x + 0.4, y + 0.4, eave - 0.15))
    K.box((-10.9, 16.7, 7.72), (5.1, 17.2, eave - 0.12))
    hung_row(K, (4.95, 17.32), (-1, 0), 13, 1.22, 4.2, 8.2)
    hung_row(K, (4.9, 17.32), (-1, 0), 4, 1.26, 0, 4.15)
    # inner walls under the tower's own faces, dark behind the openings
    # (the west one, with the entrance, is in tower_inside.py)
    K.mat("concD").box((-6.7, 12.0, 0), (6.4, 12.3, top - 0.25))
    # roof fittings: hatch frames, hose, nozzle at the eave

    def west(x):  # height of the west roof
        return top + (x - r1[0]) / (r1[0] - p1[0]) * (top - eave)

    def frame(c, material):
        z = [V(*q) for q in c]
        K.mat(material).add([q + V(0, 0, 0.05) for q in z], [(0, 1, 2, 3)])
        K.mat("steelD")
        for a, b in zip(z, z[1:] + z[:1]):
            K.beam(a + V(0, 0, 0.08), b + V(0, 0, 0.08), 0.1)

    frame([(x, y, west(x)) for x, y in ((-10.35, 7.9), (-9.1, 7.9), (-9.1, 9.4), (-10.35, 9.4))], "concD")
    frame(
        [(x, y, west(5.6 - y)) for x, y in ((-1.55, 14.05), (1.2, 14.05), (1.2, 14.75), (-1.55, 14.75))],
        "dark",
    )
    K.mat("red").pipe(
        [
            (x, y, west(min(x, r1[0])) + 0.06)
            for x, y in ((-5.8, 4.6), (-6.9, 5.9), (-7.5, 7.2), (-8.6, 8.4), (-9.3, 8.3))
        ],
        0.045,
        12,
        5,
    )
    K.mat("steelD").tube((-11.7, 5.85, eave), (-12.15, 5.85, eave + 0.18), 0.07, 12)
    K.tube((-12.15, 5.85, eave + 0.18), (-12.25, 5.85, eave + 0.22), 0.11, 12)


DECK_Z = 143.4
DECK = [(-5.5, 0.7), (7.45, -3.15), (9.4, -1.28), (5.0, 11.0), (-5.5, 11.2)]  # SW, S, E, NE, NW


def top_deck(K):
    """Five-sided platform on top of the tower. Corners, plate joints, mast and hatches triangulated from
    aerial photos of 7 and 13 December 2026 (0.3 m); so is the sheeting below its
    south and east fronts."""
    up = V(0, 0, 1)
    c = [V(*p, 0) for p in DECK]
    K.mat("concD")
    tower_inside.plate(K, DECK, [tower_inside.HATCH], DECK_Z - 0.12, DECK_Z)
    # joints of the plates, dashed weld strips and square pads
    K.mat("concL")
    z = DECK_Z + 0.006

    def strip(a, b, w=0.035):
        K.beam((*a, z), (*b, z), w, 0.02)

    def east(y):  # x' of the deck's east edge
        return 9.4 + (y + 1.28) / 12.28 * (5.0 - 9.4)

    ys = [1.25 + 2.5 * i for i in range(4)]
    strip((-0.2, 1.25), (-0.2, 11.0))
    strip((4.95, -2.4), (4.95, 11.0))
    strip((4.95, 1.3), (8.2, 1.25), 0.22)
    strip((4.95, -2.4), (8.2, 1.25))
    strip((7.4, -2.9), (4.95, 1.3))
    for y in ys:
        strip((-5.4, y), (4.95 if y < 2 else east(y) - 0.1, y))
    for x in (-3.4, 1.0, 2.0, 3.0, 4.0):
        strip((x, 0.9 - (x + 5.5) * 0.297), (x, 1.2), 0.035)
    for y in ys:
        for o in (0.83, 1.66):
            for a, b in ((-5.2, -0.5), (0.1, 4.7), (5.3, east(y + o) - 0.4)):
                n = max(1, round((b - a) / 1.15))
                for i in range(n):
                    t = (b - a) / n
                    if 9 < y + o < 10 and 1.3 < a + t * i < 4.6:  # the open hatch
                        continue
                    strip((a + t * i, y + o), (a + t * (i + 0.8), y + o), 0.05)
    rg = np.random.default_rng(5)
    for x, y in (
        (-3.0, 1.9),
        (-2.1, 4.6),
        (0.6, 3.4),
        (2.2, 2.1),
        (3.1, 6.6),
        (1.1, 8.1),
        (-3.6, 7.4),
        (6.0, 3.0),
        (6.3, 5.2),
        (5.6, -0.4),
        (2.4, 0.2),
        (3.4, -0.3),
        (0.9, 0.4),
        (-1.4, 9.7),
    ):
        K.cbox((x, y, z), (rg.uniform(0.25, 0.45), rg.uniform(0.25, 0.4), 0.02))
    # edge girders
    for a, b in zip(c, c[1:] + c[:1]):
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        K.mat("grey").ibeam(a - n * 0.2 + up * (DECK_Z - 0.67), b - n * 0.2 + up * (DECK_Z - 0.67), 0.4, 1.05)
        K.beam(a + up * (DECK_Z - 0.02), b + up * (DECK_Z - 0.02), 0.1, 0.2)
        for t in (1 / 3, 2 / 3):
            p = a + (b - a) * t + up * (DECK_Z - 0.67)
            K.beam(p - up * 0.46, p + up * 0.46, 0.38, 0.03, up=d)
    K.mat("steel")
    for i in range(5):  # joists
        y = 0.9 + 2.5 * i
        K.ibeam((-5.4, y, DECK_Z - 0.45), (east(y) - 0.2, y, DECK_Z - 0.45), 0.3, 0.62)
    # sheeting on the slanting south and east fronts and the narrow end between them
    z1, z0 = DECK_Z - 1.65, DECK_Z - 7.4

    def front(a, b, n, seed):
        d = unit(b - a)
        o = V(d[1], -d[0], 0) * -0.12
        a, b = a + o, b + o
        K.mat("grey").panels(
            [a + up * z0, b + up * z0, b + up * z1, a + up * z1], 1, n, 0.12, 0.05, 0.03, seed
        )
        w = np.linalg.norm(b - a)
        K.mat("steelD")
        for z in (z0, z1):
            K.beam(a - o * 0.5 + up * z, b - o * 0.5 + up * z, 0.14, 0.1)
            for s in np.arange(0.3, w, 0.55):  # upright angles at head and foot
                p = a + d * s - o * 1.25
                K.beam(p + up * (z - 0.17), p + up * (z + 0.17), 0.03, 0.26, up=V(-d[1], d[0], 0))
        K.mat("dark")
        for i in range(2 * n):  # lifting lugs
            p = a + d * w * (i + 0.35 + 0.3 * (i % 2)) / (2 * n) - o * 0.25 + up * (z1 - 0.75)
            K.beam(p, p + up * 0.14, 0.05, 0.14, up=d)
        return a, b, d, V(d[1], -d[0], 0)

    a, b, d, n = front(c[0] + unit(c[1] - c[0]) * 1.3, c[1], 4, 4)
    lamp = [(a - d * 0.35 + n * 0.25 + up * (z0 + 0.55), n)]
    front(c[2], c[3] - unit(c[3] - c[2]) * 0.6, 4, 6)
    d = unit(c[2] - c[1])
    n = V(d[1], -d[0], 0)
    a, b = c[1] - n * 0.12, c[2] - n * 0.12
    K.mat("white").panels(
        [a + up * z0, b + up * z0, b + up * (z1 + 0.55), a + up * (z1 + 0.55)], 3, 3, 0.1, 0.06, 0.03, 8
    )
    w = np.linalg.norm(b - a)
    K.mat("dark")
    for s in (0.3, w - 0.3):
        for z in (z1 - 1.05, z1 - 2.1):
            p = a + d * s + n * 0.03 + up * z
            K.beam(p - up * 0.25, p + up * 0.25, 0.42, 0.04, up=n)
            lamp.append((p + n * 0.05, n))
    for p, n in lamp:  # floodlights: round housing with cooling rings on a bracket
        q = p + n * 0.42 - up * 0.1
        K.mat("steel").lathe(
            p + n * 0.06,
            q,
            [
                (0, 0.09),
                (0.25, 0.15),
                (0.3, 0.19),
                (0.45, 0.19),
                (0.46, 0.15),
                (0.6, 0.15),
                (0.61, 0.2),
                (1, 0.21),
            ],
            16,
        )
        K.mat("white").tube(q, q + n * 0.02, 0.17, 16)
        K.mat("steelD").beam(p, p + n * 0.1, 0.1)
    # railing with every fourth post higher
    K.mat("white")
    inset = [p + unit(V(1.2, 4.5, 0) - p) * 0.1 for p in c]
    for a, b in zip(inset, inset[1:] + inset[:1]):
        railing(K, [a + up * DECK_Z, b + up * DECK_Z], 1.1, 1.0, 0.03)
        n = round(np.linalg.norm(b - a))
        for i in range(0, n, 4):
            p = a + (b - a) * i / n + up * DECK_Z
            K.beam(p, p + up * 1.55, 0.09)
    # small balconies outside the south-west and north-east corners, mirror images of each other
    zb = DECK_Z - 0.55
    for p, m in ((c[0], lambda a, b: (a, b)), (c[3], lambda a, b: (-b, -a))):
        for y0, y1, dz in ((-1.35, 0, -0.35), (0, 1.35, 0)):
            q = [(p + V(*m(x, y), 0))[:2] for x, y in ((0, y0), (0, y1), (-1.3, y1), (-1.3, y0))]
            q = q if m(1, 2) == (1, 2) else q[::-1]
            K.mat("steel").prism(q, zb + dz - 0.12, zb + dz)
            K.mat("white").rail([(*r, zb + dz) for r in q + q[:1]], 1.1, 0.03, 0.7, 2)
        r = p + V(*m(-1.15, -1.2), zb + 0.75)
        K.mat("steel").tube(r, r + up * 0.2, 0.08, 14)
        K.mat("orange").tube(r + up * 0.2, r + up * 0.34, 0.065, 14)
    # hatches: a railed one in the north-east, a small one with two round fittings in the south-west
    # (the stairs come up through the railed one, whose west end is left open)
    K.mat("white").rail(
        [(x, y, DECK_Z) for x, y in ((2.2, 8.9), (4.7, 8.9), (4.7, 10.1), (2.2, 10.1))],
        1.1,
        0.03,
        0.85,
    )
    K.mat("black").box((-5.1, 1.75, DECK_Z + 0.004), (-3.95, 2.35, DECK_Z + 0.012))
    for x in (-4.75, -4.3):
        K.mat("steelD").tube((x, 2.02, DECK_Z), (x, 2.02, DECK_Z + 0.2), 0.17, 16)
        K.mat("dark").tube((x, 2.02, DECK_Z + 0.2), (x, 2.02, DECK_Z + 0.22), 0.12, 16)
    K.mat("white").rail([(-5.1, 2.5, DECK_Z), (-3.95, 2.5, DECK_Z)], 1.0, 0.03, 1.2)
    K.box((-3.3, 1.85, DECK_Z), (-2.85, 2.5, DECK_Z + 0.02))
    # short mast
    K.cbox((-0.2, 6.27, DECK_Z + 0.05), (0.42, 0.42, 0.1))
    K.tube((-0.2, 6.27, DECK_Z), (-0.2, 6.27, DECK_Z + 1.65), 0.09, 14)
    K.cbox((-0.2, 6.27, DECK_Z + 1.68), (0.2, 0.28, 0.1))


def corner_posts(K, base, top, lev):
    """The four corner columns: heavy sections whose outer corner is a flat diagonal face, with a flange on
    either side of it. Edges triangulated in aerial photos of 7 and 13 December 2026; the outline from
    the south agrees with the video. The inner sides are guesses."""
    # plan of each post, anticlockwise from the start of its diagonal face
    posts = {
        "sw": [
            (-6.43, 0.31),
            (-5.39, -0.73),
            (-5.04, -0.73),
            (-5.04, -0.2),
            (-4.55, -0.2),
            (-4.55, 1.12),
            (-5.95, 1.12),
            (-5.95, 0.66),
            (-6.43, 0.66),
        ],
        "se": [
            (4.92, -0.73),
            (6.35, 0.72),
            (6.35, 1.66),
            (5.7, 1.66),
            (5.7, 2.15),
            (4.3, 2.15),
            (4.3, 0),
            (4.6, 0),
            (4.6, -0.73),
        ],
        "ne": [
            (6.35, 11.4),
            (5.3, 12.42),
            (4.95, 12.42),
            (4.95, 11.9),
            (4.3, 11.9),
            (4.3, 10.5),
            (5.6, 10.5),
            (5.6, 11.02),
            (6.35, 11.02),
        ],
        "nw": [
            (-6.43, 11.3),
            (-6.43, 9.65),
            (-5.4, 9.65),
            (-5.4, 10.4),
            (-3.6, 10.4),
            (-3.6, 11.72),
            (-6.1, 11.72),
            (-6.1, 11.3),
        ],
    }
    up = V(0, 0, 1)
    for q in posts.values():
        K.mat("postgrey").prism(q, base, top)
        a, b = V(*q[0], 0), V(*q[1], 0)
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        w = np.linalg.norm(b - a)
        for z in np.arange(base + 1.6, top, 1.1):  # weld seams across the diagonal face
            K.beam(a + d * 0.03 + up * z, b - d * 0.03 + up * z, 0.02, 0.03)
        # splices: a joint with a row of bolts above and below it
        for i in (3, 6, 9, 12, 15, 18, 20, 22):
            z = lev[i] + 1.45
            K.mat("rust").beam(a + n * 0.004 + up * z, b + n * 0.004 + up * z, 0.03, 0.05)
            K.mat("steelD")
            m = round(w / 0.13)
            bolt_heads(
                K,
                [a + d * w * (j + 0.5) / m + up * (z + o) for j in range(m) for o in (-0.16, 0.16)],
                n,
                0.05,
            )
        # stepped foot with stiffeners
        c = sum((V(*p, 0) for p in q), V(0, 0, 0)) / len(q)
        K.mat("steelD")
        for f, h in ((1.22, 0.3), (1.1, 0.75)):
            K.prism([tuple((c + (V(*p, 0) - c) * f)[:2]) for p in q], base - 0.15, base + h)
        for t in (0.15, 0.5, 0.85):
            p = a + d * w * t + n * 0.12
            K.beam(p + up * (base + 0.2), p + up * (base + 1.35), 0.24, 0.05, up=d)
    # ladder in the open corner of the north-west post, a deep edge plate behind it
    K.mat("postgrey").box((-6.1, 11.72, base), (-5.98, 12.4, top))
    K.mat("steel").ladder((-6.4, 11.78, base + 0.8), 128, 0.46, (0, 1))
    for z in lev[:24]:
        for y in (11.57, 11.99):
            K.beam((-6.38, y, z + 0.5), (-6.08, y, z + 0.5), 0.05)


def rails(K, base):
    """Rails of the catch-arm carriage beside the corner posts: dark brown plates about 1.9 m long, bolted
    on, with shadowed recesses next to the south ones (aerial photos of 7 and 13 December 2026)."""
    z0, z1 = base + 0.2, 136
    # plan of each rail: x0, x1, y0, y1 and its outward normal
    for x0, x1, y0, y1, n in (
        (-5.04, -4.7, -0.58, -0.2, (0, -1, 0)),
        (4.09, 4.6, -0.58, 0, (0, -1, 0)),
        (-6.12, -5.9, 0.66, 1.07, (-1, 0, 0)),
        (5.7, 6.2, 1.68, 2.19, (1, 0, 0)),
        (5.6, 5.95, 10.6, 11.02, (1, 0, 0)),
        (4.5, 4.93, 11.9, 12.06, (0, 1, 0)),
    ):
        K.mat("rust").box((x0, y0, z0), (x1, y1, z1))
        side = V(abs(n[1]), abs(n[0]), 0)
        c = V((x0 + x1) / 2, (y0 + y1) / 2, 0) + V(*n) * abs((x1 - x0) * n[0] + (y1 - y0) * n[1]) / 2
        h = abs((x1 - x0) * n[1] + (y1 - y0) * n[0]) / 2
        K.mat("dark")
        for z in np.arange(z0 + 1.9, z1, 1.9):
            K.beam(c - side * h + V(0, 0, z), c + side * h + V(0, 0, z), 0.02, 0.03)
            for o in (-0.25, 0.25):
                p = c + side * (h * 0.55) + V(0, 0, z + o)
                K.tube(p, p + V(*n) * 0.02, 0.035, 8)
    K.mat("dark").box((-4.7, -0.06, z0), (-4.2, 0.3, z1))


def cable_runs(K, lev):
    """Cables outside the frame, seen in aerial photos of 7 and 13 December 2026. West face: the carriage's
    drag chain beside the south-west post, its fixed half on a pale plate held by slanting arms. With the
    carriage lowered the loop hangs just below its upper ring; where it hangs with the carriage up follows
    from that. North face: a wide cable tray on the north-west post that turns into the tower at both ends."""
    x, y0, y1 = -6.36, 1.42, 3.0  # plane of the chain, its moving and fixed halves
    zl, fixed, ring = 79.2, 82.0, 129.9  # loop, upper end of the fixed half, end at the carriage
    r = (y1 - y0) / 2
    K.mat("grey")
    K.add(
        [
            (-6.02, y, z)
            for y, z in ((1.55, 28.9), (2.9, 28.9), (3.2, 29.7), (3.2, 82.4), (1.25, 82.4), (1.25, 29.7))
        ]
        + [
            (-6.06, y, z)
            for y, z in ((1.55, 28.9), (2.9, 28.9), (3.2, 29.7), (3.2, 82.4), (1.25, 82.4), (1.25, 29.7))
        ],
        [(0, 1, 2, 3, 4, 5), (11, 10, 9, 8, 7, 6)]
        + [(i, i + 6, (i + 1) % 6 + 6, (i + 1) % 6) for i in range(6)],
    )
    for z in lev[4:13]:  # joints of the plate and the arms that carry it
        K.mat("concD").beam((-6.065, 1.25, z + 0.2), (-6.065, 3.2, z + 0.2), 0.03, 0.03)
        K.mat("steel")
        for y in (1.5, 2.95):
            K.beam((-5.85, y, z - 0.6), (-6.04, y, z + 0.5), 0.14)
        K.beam((-6.12, 1.3, z + 0.5), (-6.12, 3.15, z + 0.5), 0.12)

    def chain(path):
        """links of a cable chain along path (y, z), each a dark box with a paler hinge"""
        for (ya, za), (yb, zb) in zip(path, path[1:]):
            a, b = V(x, ya, za), V(x, yb, zb)
            m = (b - a) * 0.06
            K.mat("black").beam(a + m, b - m, 0.36, 0.34, up=(1, 0, 0))
            K.mat("steelD").tube(b - V(0.2, 0, 0), b + V(0.2, 0, 0), 0.07, 8)

    step = 0.42
    up = [(y0, z) for z in np.arange(zl + r + 0.1, ring, step)]
    down = [(y1, z) for z in np.arange(zl + r + 0.1, fixed, step)]
    arc = [(y0 + r - r * np.cos(t), zl + r - r * np.sin(t)) for t in np.linspace(0, np.pi, 8)]
    chain(up[::-1] + arc[1:-1] + down)
    K.mat("steelD").box((-6.6, y1 - 0.4, fixed), (-6.0, y1 + 0.4, fixed + 0.35))
    K.beam((x, y0, ring), (x, y0, ring + 0.6), 0.5, 0.4)
    # thin pipes and two pale risers behind the west bracing
    for i in range(10):
        y = 1.35 + 0.29 * i
        K.mat("steel" if i % 3 else "taupe").tube((-5.35, y, 12.6), (-5.35, y, 74 + 3.1 * (i % 4)), 0.045, 12)
    for y in (4.5, 5.3):
        K.mat("grey").tube((-4.7, y, 12.6), (-4.7, y, 72.4), 0.24, 14)
    K.mat("steelD")
    for z in lev[:12]:
        K.beam((-5.42, 1.2, z + 1.2), (-5.42, 4.2, z + 1.2), 0.05, 0.1)
        K.beam((-5.0, 4.1, z + 1.2), (-5.0, 5.7, z + 1.2), 0.12)
        for y in (4.5, 5.3):
            K.tube((-4.7, y, z + 1.1), (-4.7, y, z + 1.3), 0.28, 14)
    # north tray: cables side by side between two flanges
    K.mat("steelD")
    for x0 in (-5.92, -5.08):
        K.box((x0 - 0.02, 11.72, 16.2), (x0 + 0.02, 12.1, 88))
    K.box((-5.92, 11.72, 16.2), (-5.08, 11.76, 88))
    K.mat("steel").box((-5.03, 11.72, 12.8), (-4.55, 12.16, 142))
    for i in range(7):
        x = -5.83 + 0.11 * i
        K.mat("black").pipe(
            [
                (x + 1.9, 11.2, 17.6 + 0.1 * i),
                (x + 0.8, 11.5, 16.2 + 0.07 * i),
                (x, 11.9, 17.4),
                (x, 11.9, 88),
            ],
            0.05,
            12,
            12,
        )
        if i > 3:  # the thinner upper band
            K.pipe(
                [
                    (x, 11.9, 88),
                    (x, 11.9, 95.2 + 0.1 * i),
                    (x + 0.8, 11.7, 97.2 + 0.1 * i),
                    (x + 2.6, 11.2, 97.6 + 0.1 * i),
                ],
                0.05,
                12,
                12,
            )
    K.mat("steelD")
    for z in np.arange(18, 88, 1.8):
        K.box((-5.94, 11.95, z), (-5.06, 11.99, z + 0.08))
    K.box((-6.0, 11.7, 15.3), (-4.5, 12.3, 15.5))


def build():
    K = Kit("GRP_tower")
    K.frame(ORIGIN, YAW)
    np.random.default_rng(3)
    top = 143.0
    base = 12.55
    lev = [P0 + PITCH * i for i in range(25)]
    corner_posts(K, base, top - 0.4, lev)
    rails(K, base)
    K.mat("white")
    for z in lev[:23]:
        for x, y in ((-4.38, -0.12), (4.35, -0.64)):
            K.box((x - 0.07, y, z - 0.45), (x + 0.07, y + 0.17, z + 0.3))

    def face(a, b, z0, z1, k, inner):
        """V bracing with gussets between plan points a,b"""
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        m = (a + b) / 2
        up = V(0, 0, 1)
        t = n * 0.12
        K.mat("steel").ibeam(a + up * z1, b + up * z1, 0.45, 0.62)
        for e, s in ((a, 1), (b, -1)):
            p, q = e + d * s * 0.55 + up * (z1 - 1.0), m - d * s * 0.35 + up * (z0 + 0.75)
            brace(K, p, q, n)
            # splice plates over both ends of the brace, with their bolts, on the outer side
            c = unit(q - p)
            w = np.cross(n, c)
            for g, far in ((p + c * 0.55, 0.95), (q - c * 0.75, 0.85)):
                K.beam(g - c * far / 2 + n * 0.185, g + c * far / 2 + n * 0.185, 0.36, 0.03, up=n)
                rows = [
                    g + c * (i - 2) * far / 5.4 + w * j * 0.11 + n * 0.2 for i in range(5) for j in (-1, 1)
                ]
                bolt_heads(K, rows, n)
            K.mat("white")
            q = [
                e + up * (z1 - 0.3),
                e + d * s * 0.95 + up * (z1 - 0.3),
                e + d * s * 0.95 + up * (z1 - 1.35),
                e + d * s * 0.45 + up * (z1 - 2.1),
                e + up * (z1 - 2.1),
            ]
            K.add(
                [p + t for p in q] + [p - t for p in q],
                [(0, 1, 2, 3, 4), (9, 8, 7, 6, 5)]
                + [(i, i + 5, (i + 1) % 5 + 5, (i + 1) % 5) for i in range(5)],
            )
            # bolts of the gusset: a column beside the tower column and a row under the floor beam
            rows = [e + d * s * 0.12 + up * (z1 - 0.75 - 0.2 * i) + t for i in range(7)]
            rows += [e + d * s * (0.3 + 0.16 * i) + up * (z1 - 0.42) + t for i in range(4)]
            bolt_heads(K, rows, n)
            K.mat("steel")
        K.mat("white")
        q = [
            m - d * 1.3 + up * (z0 + 0.3),
            m + d * 1.3 + up * (z0 + 0.3),
            m + d * 0.6 + up * (z0 + 1.3),
            m - d * 0.6 + up * (z0 + 1.3),
        ]
        K.add(
            [p + t for p in q] + [p - t for p in q],
            [(0, 1, 2, 3), (7, 6, 5, 4)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
        )
        bolt_heads(K, [m + d * (i - 6) * 0.19 + up * (z0 + 0.42) + t for i in range(13)], n)
        K.mat("steel")

    def edge(a, b, z):
        """Handrail along an open side of a floor, and the upright tabs on its edge beam (RGV, 25 Nov)"""
        a, b = V(*a, z), V(*b, z)
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        K.mat("steel")
        railing(K, [a - n * 0.5 + V(0, 0, 0.33), b - n * 0.5 + V(0, 0, 0.33)], post=1.45)
        for s in np.arange(0.3, np.linalg.norm(b - a) - 0.1, 0.573):
            c = a + d * s + n * 0.12
            K.beam(c + V(0, 0, 0.28), c + V(0, 0, 0.6), 0.14, 0.03, up=d)

    for k in range(0, 24):
        z0 = base if k < 0 else lev[k]
        z1 = lev[k + 1]
        if k >= 0:
            if 9 <= k < 23:
                face((SW, 0.45), (SE, 0.45), z0, z1, k, 0)
                edge((SW, 0.45), (CLAD_S.get(k, SE), 0.45), z0)
            if 9 <= k < 23:
                face((XE - 0.42, ES), (XE - 0.42, EN), z0, z1, k, 1)
                edge((XE - 0.42, CLAD_E.get(k, ES)), (XE - 0.42, EN), z0)
            face((-W + 0.5, WN), (-W + 0.5, WS), z0, z1, k, 1)
            face((NE, DP - 0.45), (NW, DP - 0.45), z0, z1, k, 1)
        if k < 9 or k in CLAD_S:
            cladding(K, k, (0, 0), (1, 0), z0, z1, CLAD_S.get(k, SW), SE)
        if k < 9 or k in CLAD_E:
            cladding(K, k, (XE, 0), (XE, 1), z0, z1, ES, CLAD_E.get(k, EN))
    # lattice mast in the middle of the tower (video f1, f300)
    K.mat("dark")
    for x in (-0.38, 0.38):
        for y in (4.62, 5.38):
            K.beam((x, y, 0), (x, y, 136), 0.14)
    for z in np.arange(0.3, 135, 1.35):
        for y in (4.62, 5.38):
            K.beam((-0.38, y, z), (0.38, y, z), 0.09)
            K.beam((-0.38, y, z), (0.38, y, z + 1.35), 0.07)
    # two large insulated risers in the north-east corner, turning west to the arm's hinge near level 12
    # (RGV, 25 Nov; the run through the tower is a guess)
    for x, y, r, zr in ((4.5, 8.95, 0.31, 73.6), (4.3, 9.9, 0.36, 79.0)):
        K.mat("grey").pipe(
            [(x, y, base - 0.2), (x, y, zr), (-4.4, y, zr), (-4.4, 3.6, zr), (-6.9, 3.6, zr)], r, 14
        )
        K.mat("steelD")
        for z in lev[:12]:
            if z + 1 < zr:
                K.tube((x, y, z + 0.75), (x, y, z + 0.95), r + 0.07, 14)
                K.beam((x, y, z + 0.6), (XE - 0.5, y, z + 0.6), 0.16)
    K.mat("white").tube((4.3, 9.9, lev[12] - 1.2), (4.3, 9.9, lev[12] - 0.4), 0.42, 14)
    cable_runs(K, lev)
    carriage(K, 99.4)
    qd_arm(K)
    base_building(K)
    top_deck(K)
    tower_inside.interior(K, lev, 12.4, DECK_Z)
    return K.done()
