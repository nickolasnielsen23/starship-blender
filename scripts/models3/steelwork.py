"""Detailed steelwork of pipe racks and frames, and ambient vaporisers, for use like parts.py (same
rules).

Members themselves are still drawn with Kit.beam and Kit.ibeam; these are what joins and carries them:
feet, end plates, gussets, splices, hangers, trays, gratings. All shapes are the usual ones of such
steelwork; where a picture shows a joint of this site, scale or choose to match it."""

import math

import numpy as np

from kit import COL, V, unit
from parts import X, Y, Z, bent, corner_screws, nut, part, plate, rbox, screws, torus, turn

COL["fins"] = (0.45, 0.43, 0.385)  # weathered aluminium fins of the vaporisers


def angle(K, p, q, w=0.08, t=0.008, a=None):
    """Angle section (L) from p to q: legs of width w; its heel lies on the line, one leg along a."""
    p, q = V(*p), V(*q)
    d = unit(q - p)
    a = K._fr(p, q)[1] if a is None else unit(V(*a) - d * (V(*a) @ d))
    b = np.cross(d, a)
    s = [(0, 0), (w, 0), (w, t), (t, t), (t, w), (0, w)]
    v = [e + a * i + b * j for e in (p, q) for i, j in s]
    n = len(s)
    K.add(
        v,
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )


# ---- joints of racks


@part
def column_foot(K, m="black", w=0.46):
    """Foot of a column: grout, base plate w wide, stiffeners, four anchor bolts with double nuts and washers.
    Origin on top of the concrete, column along z in the middle (a section of about 0.3 m)."""
    K.mat("concL")
    rbox(K, (0, 0, 0.0), (w + 0.06, w + 0.06, 0.06), 0.02)
    K.mat(m)
    rbox(K, (0, 0, 0.043), (w, w, 0.026), 0.003)
    for s in (-1, 1):
        for x in (-0.08, 0.08):
            K.add(
                [
                    (x + dx, s * y, z)
                    for dx in (-0.006, 0.006)
                    for y, z in (
                        (0.14, 0.055),
                        (w / 2 - 0.02, 0.055),
                        (w / 2 - 0.02, 0.085),
                        (0.16, 0.27),
                        (0.14, 0.27),
                    )
                ],
                [
                    (0, 1, 2, 3, 4),
                    (5, 6, 7, 8, 9),
                    *((i, (i + 1) % 5, 5 + (i + 1) % 5, 5 + i) for i in range(5)),
                ],
            )
    K.mat("zinc")
    r = w / 2 - 0.055
    for x in (-r, r):
        for y in (-r, r):
            rbox(K, (x, y, 0.061), (0.075, 0.075, 0.01), 0.002)
            nut(K, (x, y, 0.066), Z, 0.044, 0)
            nut(K, (x, y, 0.102), Z, 0.044, 1.1)


@part
def end_plate(K, m="black", w=0.2, h=0.36, rows=4):
    """Bolted end-plate joint of a beam (width w, height h) to the face it meets. Origin on that face in
    the middle of the beam, x = back along the beam."""
    K.mat(m)
    rbox(K, (0.012, 0, 0), (0.022, w + 0.04, h + 0.12), 0.003)
    for s in (-1, 1):
        K.add(
            [
                (x, y, z)
                for y in (-0.005, 0.005)
                for x, z in ((0.02, s * h / 2), (0.14, s * h / 2), (0.02, s * (h / 2 + 0.055)))
            ],
            [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
        )
    K.mat("zinc")
    for i in range(rows):
        z = (i / (rows - 1) - 0.5) * (h + 0.04)
        for y in (-w * 0.33, w * 0.33):
            nut(K, (0.023, y, z), X, 0.036, 0.45)


@part
def gusset(K, m="black", w=0.34):
    """Gusset for a brace: origin where the brace's line meets the corner, x = along the brace, y across;
    the plate lies in the x-y plane and is bolted to the brace by four bolts."""
    K.mat(m)
    v = [
        (-0.02, -w / 2),
        (w * 0.55, -w / 2),
        (w * 1.5, -0.09),
        (w * 1.5, 0.09),
        (w * 0.55, w / 2),
        (-0.02, w / 2),
    ]
    n = len(v)
    K.add(
        [(x, y, z) for z in (-0.007, 0.007) for x, y in v],
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )
    K.mat("zinc")
    for i in range(4):
        p = (w * 0.62 + i * 0.085, 0.03 * (-1) ** i, 0)
        for s in (-1, 1):
            nut(K, V(*p) + Z * 0.007 * s, Z * s, 0.034, 0.5 if s > 0 else 0.1)


@part
def splice(K, m="black", w=0.2, h=0.3):
    """Bolted splice of a beam along x: plates on both flanges and both sides of the web."""
    K.mat(m)
    for s in (-1, 1):
        rbox(K, (0, 0, s * (h / 2 + 0.008)), (0.62, w, 0.014), 0.002)
        rbox(K, (0, s * (w * 0.06 + 0.008), 0), (0.4, 0.012, h * 0.68), 0.002)
    K.mat("zinc")
    for x in (-0.25, -0.17, -0.09, 0.09, 0.17, 0.25):
        for y in (-w * 0.3, w * 0.3):
            for s in (-1, 1):
                nut(K, (x, y, s * (h / 2 + 0.015)), Z * s, 0.034, 0.4)
    for x in (-0.14, -0.06, 0.06, 0.14):
        for z in (-h * 0.22, 0, h * 0.22):
            for s in (-1, 1):
                nut(K, (x, s * (w * 0.06 + 0.014), z), Y * s, 0.034, 0.3)


@part
def roller(K, m="black"):
    """Roller support under a pipe of radius R = 0.25: hour-glass roll on a pin between two cheeks."""
    R = 0.25
    K.mat("steel")
    turn(
        K,
        [(-0.13, 0.062), (-0.12, 0.066), (-0.05, 0.046), (0.05, 0.046), (0.12, 0.066), (0.13, 0.062)],
        (0, 0, -R - 0.046),
        Y,
        24,
    )
    K.mat(m)
    for s in (-1, 1):
        rbox(K, (0, s * 0.155, -R - 0.075), (0.11, 0.014, 0.15), 0.004)
    rbox(K, (0, 0, -R - 0.146), (0.26, 0.42, 0.016), 0.003)
    K.mat("zinc")
    K.tube((0, -0.19, -R - 0.046), (0, 0.19, -R - 0.046), 0.013, 10)
    for s in (-1, 1):
        nut(K, (0, s * 0.163, -R - 0.046), Y * s, 0.034, 0.4)
    corner_screws(K, (0, 0, -R - 0.138), X * 0.1, Y * 0.18, Z, 0.026)


@part
def spring_hanger(K, drop=0.7, m="blue"):
    """Spring hanger that carries a pipe of radius R = 0.15: beam clamp at z = drop, rod, spring can,
    turnbuckle, two-bolt pipe clamp."""
    R = 0.15
    K.mat("steel")
    for s in (-1, 1):
        torus(K, (0, 0, 0), X, R + 0.005, 0.006, 30, 6)
        rbox(K, (0, 0, s * (R + 0.05)), (0.05, 0.028, 0.1), 0.003)
    K.mat("zinc")
    for s in (-1, 1):
        nut(K, (0.0, 0.014, s * (R + 0.055)), Y, 0.026, 0.4)
        nut(K, (0.0, -0.014, s * (R + 0.055)), -Y, 0.026, 0.4)
    K.tube((0, 0, R + 0.08), (0, 0, drop), 0.009, 10)
    for y in (-0.018, 0.018):
        K.tube((0, y, R + 0.12), (0, y, R + 0.24), 0.007, 8)
    for z in (R + 0.12, R + 0.24):
        turn(K, [(-0.015, 0.026), (0.015, 0.026)], (0, 0, z), Z, 6)
    K.mat(m)
    a = drop - 0.32
    turn(
        K,
        [
            (a, 0.03),
            (a + 0.004, 0.062),
            (a + 0.012, 0.066),
            (a + 0.21, 0.066),
            (a + 0.218, 0.062),
            (a + 0.222, 0.02),
        ],
        d=Z,
        n=24,
    )
    K.mat("label")
    rbox(K, (0.066, 0, a + 0.11), (0.004, 0.03, 0.12), 0.001)
    K.mat("steel")
    rbox(K, (0, 0, drop + 0.006), (0.1, 0.12, 0.014), 0.003)
    K.mat("zinc")
    nut(K, (0, 0, drop + 0.013), Z, 0.026, 0.5)


@part
def cable_tray(K, length=3.0, w=0.45, m="alu"):
    """Ladder cable tray along x from 0 to length: flanged side rails, rungs, joint plates, and a load of
    cables."""
    K.mat(m)
    for s in (-1, 1):
        y = s * w / 2
        rbox(K, (length / 2, y, 0.05), (length, 0.006, 0.1), 0.001)
        for z in (0.0, 0.1):
            rbox(K, (length / 2, y - s * 0.012, z), (length, 0.028, 0.005), 0.001)
        rbox(K, (0.0, y + s * 0.006, 0.05), (0.2, 0.005, 0.07), 0.001)
    for x in np.arange(0.15, length, 0.3):
        rbox(K, (x, 0, 0.012), (0.035, w, 0.018), 0.003)
    K.mat("zinc")
    for s in (-1, 1):
        for x in (-0.07, -0.03, 0.03, 0.07):
            turn(K, [(0, 0.009), (0.008, 0.009)], (x, s * (w / 2 + 0.008), 0.05), Y * s, 6)
    K.mat("rubber")
    rg = np.random.default_rng(5)
    y, i = -w / 2 + 0.04, 0
    while y < w / 2 - 0.04:
        r = float(rg.choice((0.009, 0.012, 0.016, 0.022)))
        y += r
        t = np.linspace(0, length, 7)
        side = rg.uniform(-0.006, 0.006, 7)
        side[0] = side[-1] = 0
        lift = 0.022 + r + (0.02 if i % 4 == 3 else 0)
        bent(K, [(x, y + e, lift) for x, e in zip(t, side)], r, r, 7, 1)
        y += r + 0.003
        i += 1


@part
def grating(K, a=1.0, b=1.0, m="steel"):
    """Bar grating a x b with its top at z = 0: bearing bars along y, twisted cross rods, banded edges,
    clips."""
    K.mat(m)
    n = round(a / 0.034)
    for i in range(n + 1):
        K.beam((i * a / n, 0, -0.016), (i * a / n, b, -0.016), 0.004, 0.032, up=Z)
    for j in range(1, round(b / 0.1)):
        K.beam((0, j * 0.1, -0.004), (a, j * 0.1, -0.004), 0.006, 0.006)
    for y in (0, b):
        K.beam((0, y, -0.016), (a, y, -0.016), 0.005, 0.034, up=Z)
    K.mat("zinc")
    for x in (0.12, a - 0.12):
        for y in (0.06, b - 0.06):
            rbox(K, (x, y, 0.002), (0.07, 0.04, 0.005), 0.001)
            turn(K, [(0.004, 0.010), (0.013, 0.010)], (x, y, 0), Z, 6)


# ---- vaporisers


def plain_nut(K, p, d, w):
    """Nut with the end of its bolt as one stepped block: for bolts that are used by the hundred."""
    turn(K, [(0, w * 0.58), (w * 0.8, w * 0.58), (w * 0.82, w * 0.3), (w * 1.2, w * 0.3)], p, d, 6)


@part
def vaporiser(K, w=2.5, d=2.25, h=14.7, foot=2.6, nx=10, ny=9, braced=4):
    """Ambient vaporiser: nx rows of ny upright finned tubes in a bolted angle frame. Origin on the ground
    in the middle, w along x, d along y, top at h, fins from foot up. Each row is one serpentine along y
    with return bends above and below; the rows start at a cold header on the -y side and end at a warm
    header on the +y side, both flanged towards +x. braced = how many of the three tall panels of each side
    have crossed braces, from below."""
    base = 0.35
    K.mat("concL")
    rbox(K, (0, 0, base / 2 - 0.05), (w + 0.7, d + 0.7, base + 0.1), 0.03)
    px, py = (w - 0.26) / nx, (d - 0.26) / ny
    xs = [-w / 2 + 0.13 + px * (i + 0.5) for i in range(nx)]
    ys = [-d / 2 + 0.13 + py * (j + 0.5) for j in range(ny)]
    top = h - 0.42
    # finned tubes: a star of eight fins, drawn as one outline
    tip, half, root = min(px, py) * 0.44, 0.004, 0.03
    star = []
    for i in range(8):
        a = math.pi * i / 4
        e, f = V(math.cos(a), math.sin(a)), V(-math.sin(a), math.cos(a))
        rr = tip * (1.0 if i % 2 == 0 else 1.08)
        g = V(math.cos(a + math.pi / 8), math.sin(a + math.pi / 8))
        star += [e * rr - f * half, e * rr + f * half, g * root]  # two fins share the point between them
    n = len(star)
    K.mat("fins")
    for x in xs:
        for y in ys:
            K.add(
                [(x + q[0], y + q[1], z) for z in (foot, top) for q in star],
                [
                    *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
                    tuple(range(n)),
                    tuple(range(n, 2 * n)),
                ],
            )
    # return bends and tails, with a weld collar on each tube
    K.mat("tubing")
    for x in xs:
        for j in range(ny - 1):
            up = j % 2 == 0
            z, s = (top, 1) if up else (foot, -1)
            y0, y1, r = ys[j], ys[j + 1], py / 2
            arc = [
                (x, (y0 + y1) / 2 - r * math.cos(t), z + s * (0.10 + r * math.sin(t)))
                for t in np.linspace(0, math.pi, 6)
            ]
            bent(K, [(x, y0, z - s * 0.02), *arc, (x, y1, z - s * 0.02)], 0.026, 0.026, 6, 1)
            for y in (y0, y1):
                turn(K, [(0.0, 0.036), (0.05, 0.036), (0.052, 0.026)], (x, y, z), Z * s, 6)
        cold, warm = foot - 0.38, (foot - 0.38 if ny % 2 == 0 else top + 0.22)
        bent(
            K,
            [
                (x, ys[0], foot),
                (x, ys[0], cold + 0.09),
                (x, -d / 2 - 0.12, cold + 0.09),
                (x, -d / 2 - 0.12, cold),
            ],
            0.024,
            0.07,
            8,
            4,
        )
        e = top if ny % 2 else foot
        bent(K, [(x, ys[-1], e), (x, ys[-1], warm), (x, d / 2 + 0.12, warm)], 0.024, 0.07, 8, 4)
    for y, z in ((-d / 2 - 0.12, foot - 0.40), (d / 2 + 0.12, warm)):  # headers with caps and flanges
        turn(
            K,
            [(-w / 2 + 0.02, 0.03), (-w / 2 + 0.05, 0.07), (-w / 2 + 0.09, 0.084), (w / 2 + 0.22, 0.084)],
            (0, y, z),
            X,
            20,
        )
        turn(
            K,
            [(w / 2 + 0.14, 0.084), (w / 2 + 0.2, 0.1), (w / 2 + 0.2, 0.15), (w / 2 + 0.226, 0.15)],
            (0, y, z),
            X,
            24,
        )
        turn(
            K,
            [(w / 2 + 0.23, 0.15), (w / 2 + 0.256, 0.15), (w / 2 + 0.256, 0.1), (w / 2 + 0.31, 0.084)],
            (0, y, z),
            X,
            24,
        )
        K.mat("zinc")
        for i in range(8):
            a = math.pi * (i + 0.5) / 4
            for s in (-1, 1):
                plain_nut(
                    K,
                    (w / 2 + 0.228 + s * 0.028, y + 0.125 * math.cos(a), z + 0.125 * math.sin(a)),
                    X * s,
                    0.028,
                )
        K.mat("steel")
        for x in (-w * 0.3, w * 0.3):  # U-bolts on brackets
            torus(K, (x, y, z), X, 0.092, 0.007, 16, 5)
            rbox(K, (x, y - math.copysign(0.08, y), z - 0.1), (0.07, 0.24, 0.012), 0.002)
        K.mat("tubing")
    # frame: angle legs on feet, rails, crossed braces bolted where they meet, comb plates that hold the fins
    K.mat("alu")
    c = [(sx * w / 2, sy * d / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for x, y in c:
        a = V(-math.copysign(1, x), 0, 0) if x * y > 0 else V(0, -math.copysign(1, y), 0)
        angle(K, (x, y, base + 0.03), (x, y, h - 0.2), 0.13, 0.012, a)
        rbox(K, (x * 0.985, y * 0.985, base + 0.045), (0.3, 0.3, 0.025), 0.003)
    levels = np.linspace(foot + 0.12, h - 0.32, 4)
    for k in range(4):
        p, q = V(*c[k], 0), V(*c[(k + 1) % 4], 0)
        e = unit(q - p)
        o = V(e[1], -e[0], 0)  # outwards
        L = np.linalg.norm(q - p)
        for i, z in enumerate(levels):
            angle(K, p + o * 0.004 + Z * z, q + o * 0.004 + Z * z, 0.09, 0.009, -Z)
            m = nx if abs(e[0]) > 0.5 else ny
            for j in range(m + 1):  # comb plates
                s = p + e * (0.13 + (L - 0.26) * j / m) - o * 0.05 + Z * z
                K.beam(s - Z * 0.09, s + Z * 0.05, 0.008, 0.09, up=o)
            if i < min(braced, 3):
                z1 = levels[i + 1]
                for a, b, off in ((p, q, 0.014), (q, p, 0.026)):
                    angle(
                        K,
                        a + e * 0.0 + o * off + Z * (z - 0.02),
                        b + o * off + Z * (z1 - 0.05),
                        0.065,
                        0.007,
                        o,
                    )
                K.mat("zinc")
                plain_nut(K, (p + q) / 2 + o * 0.036 + Z * ((z + z1) / 2 - 0.035), o, 0.036)
                K.mat("alu")
        for a, b in ((p, q), (q, p)):  # raking struts below the fins
            angle(
                K,
                a + o * 0.01 + Z * (base + 0.25),
                a + (b - a) * 0.42 + o * 0.01 + Z * (levels[0] - 0.03),
                0.08,
                0.008,
                o,
            )
        for z in (*levels, base + 0.27):  # gussets with bolts at the legs
            for s, r in ((1, p), (-1, q)):
                g = r + e * s * 0.13 + o * 0.012 + Z * z
                K.hexa(
                    [
                        g + e * i * 0.12 + Z * j * 0.13 + o * t
                        for t in (0, 0.009)
                        for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                    ]
                )
                K.mat("zinc")
                for i, j in ((-0.07, -0.08), (-0.07, 0.08), (0.06, 0.0)):
                    plain_nut(K, g + e * s * i + Z * j + o * 0.009, o, 0.032)
                K.mat("alu")
    for x, y in c:  # lifting eyes on the legs
        rbox(K, (x * 0.97, y * 0.97, h - 0.12), (0.014, 0.12, 0.2), 0.003)
        torus(K, (x * 0.97, y * 0.97, h - 0.07), X, 0.034, 0.011, 16, 6)
    K.mat("zinc")
    for x, y in c:
        for i, j in ((-0.1, 0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, -0.1)):
            plain_nut(K, (x * 0.985 + i, y * 0.985 + j, base + 0.058), Z, 0.04)
    K.mat("tubing")
    plate(K, (w * 0.22, -d / 2 - 0.03, 1.75), X * 0.16, Z * 0.11, -Y, 0.004)
    K.mat("zinc")
    screws(K, (w * 0.22, -d / 2 - 0.034, 1.75), -Y, 0.12, 4, 0.012)


@part
def frost(K, r=0.1, length=0.6):
    """Rime on a cold bare pipe of radius r along x: a lumpy white sleeve."""
    K.mat("label")
    rg = np.random.default_rng(3)
    n = 14
    turn(
        K,
        [(0, r), *((length * (i + 0.5) / n, r * rg.uniform(1.05, 1.22)) for i in range(n)), (length, r)],
        n=18,
    )
