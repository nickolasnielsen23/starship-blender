"""Shared library of plumbing parts, rich enough to stand next to: valves, drives, flanges, instruments.

Every function is a part. Call it with the kit, where it goes and how it lies:
    parts.spring_drive(K, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0, m="red")
at = the part's origin, x and z = where its own axes point, k = scale; the rest is its look. All copies of one
look share their meshes (Kit.place), so detail costs little however often a part is used. Use few looks.

In its own frame a part on a pipe has its origin on the pipe's axis, x along the pipe and z towards the drive.
Parts that fit a pipe are drawn for a pipe of radius R (their docstring says which): use k = r / R.
Shapes from a ground-level picture of the pump farm, June 2025, and from makers' drawings of such parts in
general; no maker's name or logo is shown."""

import functools
import math

import numpy as np

import materials
from kit import COL, V, unit

COL.update(
    {
        "tubing": (0.74, 0.75, 0.76),  # bright instrument tubing and fittings
        "zinc": (0.62, 0.63, 0.63),  # nuts, studs, washers
        "castG": (0.50, 0.51, 0.51),  # bare cast steel of valve bodies
        "rubber": (0.035, 0.036, 0.04),  # cables and coils
        "label": (0.86, 0.86, 0.84),
        "dial": (0.93, 0.93, 0.91),
    }
)
materials.SURF.update(
    {
        "tubing": materials.surf(0.26, 1.0, (0.04, 0.04, 0.04), 0.06, metal=0.9),
        "zinc": materials.surf(0.42, 0.6, (0.08, 0.08, 0.07), 0.10, metal=0.6, part=(0.12, 0.03)),
        "castG": materials.surf(
            0.62, 0.8, (0.10, 0.10, 0.10), 0.10, metal=0.3, streak=0.08, part=(0.08, 0.03)
        ),
        "rubber": materials.surf(0.60, 1.0, (0.1, 0.1, 0.1), 0.08),
        "label": materials.surf(0.40, 1.0, (0.03, 0.03, 0.03), 0.05),
        "dial": materials.surf(0.20, 1.0, (0.01, 0.01, 0.01), 0.02),
    }
)
X, Y, Z = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)


def part(build):
    @functools.wraps(build)
    def placed(K, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0, **look):
        K.place(build, look, at, x, z, k)

    placed.draw = build  # draws it straight into a kit, for parts made of parts
    return placed


# ---- strokes the parts are drawn with


def turn(K, prof, o=(0, 0, 0), d=(1, 0, 0), n=24):
    """Turned body about the axis d through o. prof: (distance along d, radius)."""
    o, d = V(*o), unit(V(*d))
    a, b = prof[0][0], prof[-1][0]
    if abs(b - a) < 1e-6:
        b = a + 1e-6
    K.lathe(o + d * a, o + d * b, [((u - a) / (b - a), max(r, 1e-4)) for u, r in prof], n)


def rbox(K, c, size, b=0.008):
    """Box with chamfered edges. c = centre."""
    h = [q / 2 for q in size]
    b = min(b, *(0.45 * q for q in size))
    v, at = [], {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                s = (sx, sy, sz)
                for ax in range(3):
                    at[(*s, ax)] = len(v)
                    v.append([c[i] + s[i] * (h[i] - (0 if i == ax else b)) for i in range(3)])
    f = []
    for ax in range(3):
        i, j = [q for q in range(3) if q != ax]
        for s in (-1, 1):
            ring = []
            for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                k = [0, 0, 0]
                k[ax], k[i], k[j] = s, p, q
                ring.append(at[(*k, ax)])
            f.append(tuple(ring))
        for p in (-1, 1):  # edges along ax
            for q in (-1, 1):
                k0, k1 = [0, 0, 0], [0, 0, 0]
                k0[ax], k1[ax] = -1, 1
                k0[i] = k1[i] = p
                k0[j] = k1[j] = q
                f.append((at[(*k0, i)], at[(*k1, i)], at[(*k1, j)], at[(*k0, j)]))
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                f.append(tuple(at[(sx, sy, sz, ax)] for ax in range(3)))
    K.add(v, f)


def bent(K, pts, r, bend=None, n=10, steps=5):
    """Tube along a polyline with true round elbows. bend = radius of their centre line, 3 r if not given."""
    P = [V(*p) for p in pts]
    bend = bend or 3 * r
    line = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, w = unit(b - a), unit(c - b)
        ang = math.acos(max(-1.0, min(1.0, float(u @ w))))
        if ang < 0.02:
            continue
        half = math.tan(ang / 2)
        cut = min(bend * half, 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b))
        side = unit(w - u * (u @ w))
        for i in range(steps + 1):
            t = ang * i / steps
            line.append(b - u * cut + (u * math.sin(t) + side * (1 - math.cos(t))) * cut / half)
    line.append(P[-1])
    v, f, a = [], [], None
    for i, p in enumerate(line):
        t = unit(line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)])
        a = K._fr(p, p + t)[1] if a is None else unit(a - t * (a @ t))
        b = np.cross(t, a)
        v += [p + (a * math.cos(w) + b * math.sin(w)) * r for w in np.linspace(0, 2 * math.pi, n, False)]
    for j in range(len(line) - 1):
        f += [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for i in range(n)]
    K.add(v, [*f, tuple(range(n - 1, -1, -1)), tuple((len(line) - 1) * n + i for i in range(n))])


def cable(K, a, b, sag, r=0.008, n=8, steps=10, out=(0, 0, 0)):
    """Hanging cable from a to b, sag deep in the middle; out = how far its middle bulges sideways."""
    a, b, out = V(*a), V(*b), V(*out)
    t = np.linspace(0, 1, steps + 1)
    bent(K, [a + (b - a) * u + (out - Z * sag) * 4 * u * (1 - u) for u in t], r, r, n, 1)


def torus(K, c, d, R, r, n=28, m=8, a0=0.0, a1=360.0):
    """Ring of radius R and thickness r about the axis d; an arc of it if a0, a1 are given (degrees)."""
    c, d = V(*c), unit(V(*d))
    _, a, b = K._fr(c, c + d)
    whole = a1 - a0 >= 360
    ang = np.radians(np.linspace(a0, a1, n + 1)[: n if whole else n + 1])
    v = []
    for w in ang:
        q = a * math.cos(w) + b * math.sin(w)
        v += [
            c + q * (R + r * math.cos(u)) + d * r * math.sin(u) for u in np.linspace(0, 2 * np.pi, m, False)
        ]
    f = []
    for i in range(n):
        j = (i + 1) % len(ang)
        f += [(i * m + k, i * m + (k + 1) % m, j * m + (k + 1) % m, j * m + k) for k in range(m)]
    if not whole:
        f += [tuple(range(m)), tuple(n * m + k for k in range(m))]
    K.add(v, f)


def nut(K, p, d, w, stick=0.6):
    """Hexagon nut on a washer with the end of its stud. w = width over the flats, d = outwards."""
    p, d = V(*p), unit(V(*d))
    turn(K, [(0, w * 0.68), (w * 0.12, w * 0.68)], p, d, 12)
    turn(K, [(w * 0.12, w * 0.58), (w * 0.82, w * 0.58), (w * 0.92, w * 0.48)], p, d, 6)
    if stick:
        turn(K, [(w * 0.9, w * 0.32), (w * (0.9 + stick), w * 0.32), (w * (0.98 + stick), w * 0.24)], p, d, 8)


def studs(K, c, d, r, n, half, w, stick=0.6, turned=0.5, both=True):
    """n studs with nuts on a bolt circle of radius r about the axis d; half = half the grip."""
    c, d = V(*c), unit(V(*d))
    _, a, b = K._fr(c, c + d)
    for i in range(n):
        t = 2 * math.pi * (i + turned) / n
        p = c + (a * math.cos(t) + b * math.sin(t)) * r
        turn(K, [(-half, w * 0.32), (half, w * 0.32)], p, d, 6)
        nut(K, p + d * half, d, w, stick)
        if both:
            nut(K, p - d * half, -d, w, stick)


def screws(K, c, d, r, n, w, turned=0.5):
    """n hexagon heads on a circle of radius r on a face whose normal is d."""
    c, d = V(*c), unit(V(*d))
    _, a, b = K._fr(c, c + d)
    for i in range(n):
        t = 2 * math.pi * (i + turned) / n
        turn(
            K,
            [(0, w * 0.58), (w * 0.5, w * 0.58), (w * 0.6, w * 0.48)],
            c + (a * math.cos(t) + b * math.sin(t)) * r,
            d,
            6,
        )


def corner_screws(K, c, u, v, d, w, inset=0.0):
    """Four hexagon heads at c +- u +- v on a face whose normal is d."""
    c, u, v = V(*c), V(*u), V(*v)
    for i in (-1, 1):
        for j in (-1, 1):
            turn(K, [(0, w * 0.58), (w * 0.5, w * 0.58), (w * 0.6, w * 0.48)], c + u * i + v * j, d, 6)


def fitting(K, p, d, r):
    """Tube fitting at p: hexagon body and nut on a tube of radius r that leaves along d."""
    p, d = V(*p), unit(V(*d))
    turn(K, [(0, r * 1.5), (r * 1.2, r * 1.5), (r * 1.2, r * 1.9), (r * 2.6, r * 1.9)], p, d, 6)
    turn(K, [(r * 2.7, r * 1.75), (r * 4.6, r * 1.75), (r * 5.0, r * 1.2)], p, d, 6)


def line(K, pts, r, bend=None, n=8, ends=(True, True)):
    """Instrument tube with a fitting at each end."""
    P = [V(*p) for p in pts]
    bent(K, P, r, bend or 4 * r, n)
    if ends[0]:
        fitting(K, P[0], P[1] - P[0], r)
    if ends[1]:
        fitting(K, P[-1], P[-2] - P[-1], r)


def plate(K, c, u, v, d, t=0.003):
    """Thin plate, for labels: half sides u and v from c, normal d."""
    c, u, v, d = V(*c), V(*u), V(*v), unit(V(*d))
    K.hexa(
        [
            c - u - v,
            c + u - v,
            c + u + v,
            c - u + v,
            *(q + d * t for q in (c - u - v, c + u - v, c + u + v, c - u + v)),
        ]
    )


# ---- joints


@part
def flange(K, m="steel", bolts=12):
    """Weld-neck flange pair on a pipe of radius R = 0.25: necks, raised faces, gasket, studs with nuts."""
    R = 0.25
    K.mat(m)
    for s in (-1, 1):
        turn(
            K,
            [(0.004, 1.22 * R), (0.012, 1.22 * R), (0.012, 1.5 * R), (0.052, 1.5 * R), (0.056, 1.485 * R)]
            + [(0.056, 1.17 * R), (0.10, 1.06 * R), (0.135, 1.015 * R), (0.142, 1.03 * R), (0.152, 1.03 * R)]
            + [(0.158, 1.0 * R)],
            d=X * s,
            n=36,
        )
    K.mat("tubing").tube(X * -0.004, X * 0.004, 1.27 * R, 36)
    K.mat("zinc")
    studs(K, (0, 0, 0), X, 1.345 * R, bolts, 0.056, {8: 0.055, 12: 0.047, 16: 0.042}.get(bolts, 0.036))


@part
def blind(K, m="steel", bolts=12):
    """Closed end of a pipe of radius R = 0.25: flange, thick cover, studs, jack screw, lifting eye. x =
    out."""
    R = 0.25
    K.mat(m)
    turn(
        K,
        [(-0.158, R), (-0.152, 1.03 * R), (-0.142, 1.03 * R), (-0.135, 1.015 * R), (-0.10, 1.06 * R)]
        + [(-0.056, 1.17 * R), (-0.056, 1.485 * R), (-0.052, 1.5 * R), (-0.012, 1.5 * R), (-0.012, 1.22 * R)]
        + [(-0.004, 1.22 * R)],
        n=36,
    )
    turn(
        K,
        [(0.004, 1.22 * R), (0.012, 1.22 * R), (0.012, 1.5 * R), (0.058, 1.5 * R), (0.062, 1.485 * R)],
        n=36,
    )
    turn(K, [(0.062, 0.9 * R), (0.068, 0.88 * R)], n=36)
    K.mat("zinc")
    studs(K, (0.003, 0, 0), X, 1.345 * R, bolts, 0.059, {8: 0.055, 12: 0.047, 16: 0.042}.get(bolts, 0.036))
    torus(K, (0.10, 0, 0.12), Y, 0.032, 0.009, 16, 6)
    turn(K, [(0.068, 0.022), (0.075, 0.022)], (0, 0, 0.12), n=10)


@part
def clamp_band(K, m="tubing"):
    """Band clamp round a clad pipe of radius R = 0.25, with its toggle and screw on top."""
    R = 0.25
    K.mat(m)
    turn(K, [(-0.02, R + 0.002), (-0.02, R + 0.006), (0.02, R + 0.006), (0.02, R + 0.002)], n=36)
    K.mat("zinc")
    rbox(K, (0, 0, R + 0.018), (0.034, 0.07, 0.024), 0.004)
    K.tube((0, -0.06, R + 0.02), (0, 0.06, R + 0.02), 0.006, 8)
    turn(K, [(0, 0.012), (0.014, 0.012)], (0, 0.05, R + 0.02), Y, 6)


@part
def u_bolt(K, m="zinc"):
    """U-bolt with saddle plate and nuts that holds a pipe of radius R = 0.1 down on a beam below it."""
    R = 0.1
    K.mat(m)
    arc = [(0, (R + 0.009) * math.cos(w), (R + 0.009) * math.sin(w)) for w in np.linspace(0, math.pi, 17)]
    bent(K, arc, 0.008, 0.008, 8, 1)
    for s in (-1, 1):
        K.tube((0, s * (R + 0.009), 0), (0, s * (R + 0.009), -R - 0.05), 0.008, 8)
        nut(K, (0, s * (R + 0.009), -R - 0.022), -Z, 0.026, 0.5)
    K.mat("steelD")
    rbox(K, (0, 0, -R - 0.011), (0.07, 2 * R + 0.09, 0.02), 0.003)


@part
def shoe(K, m="black"):
    """Welded pipe shoe under a pipe of radius R = 0.25: saddle, web, gussets, base with slide plate and
    guides."""
    R = 0.25
    K.mat(m)
    v, f, n = [], [], 10
    for i in range(n + 1):
        w = math.radians(-90 - 62 + 124 * i / n)
        for rr in (R + 0.001, R + 0.014):
            for x in (-0.17, 0.17):
                v.append((x, rr * math.cos(w), rr * math.sin(w)))
    for i in range(n):
        a, b = 4 * i, 4 * i + 4
        f += [
            (a, a + 1, b + 1, b),
            (a + 2, a + 3, b + 3, b + 2),
            (a, a + 2, b + 2, b),
            (a + 1, a + 3, b + 3, b + 1),
        ]
    K.add(v, [*f, (0, 1, 3, 2), (4 * n, 4 * n + 1, 4 * n + 3, 4 * n + 2)])
    rbox(K, (0, 0, -R - 0.075), (0.32, 0.014, 0.13), 0.002)
    for x in (-0.13, 0, 0.13):
        rbox(K, (x, 0, -R - 0.07), (0.012, 0.24, 0.14), 0.002)
    rbox(K, (0, 0, -R - 0.146), (0.36, 0.3, 0.016), 0.003)
    K.mat("tubing")
    rbox(K, (0, 0, -R - 0.157), (0.40, 0.34, 0.006), 0.001)
    K.mat(m)
    for s in (-1, 1):
        rbox(K, (0, s * 0.172, -R - 0.135), (0.22, 0.02, 0.05), 0.003)
        rbox(K, (0, s * 0.158, -R - 0.118), (0.22, 0.045, 0.012), 0.002)


# ---- big quarter-turn valves


@part
def butterfly(K, m="castG", bolts=16):
    """Lugged butterfly valve between its flanges on a pipe of radius R = 0.25, without a drive. The
    flange for
    the drive's stand is at z = 0.56."""
    R = 0.25
    K.mat(m)
    for s in (-1, 1):
        turn(
            K,
            [(0.09, 1.2 * R), (0.10, 1.5 * R), (0.142, 1.5 * R), (0.146, 1.485 * R), (0.146, 1.17 * R)]
            + [(0.19, 1.06 * R), (0.225, 1.015 * R), (0.232, 1.03 * R), (0.242, 1.03 * R), (0.248, R)],
            d=X * s,
            n=36,
        )
    turn(K, [(-0.09, 1.26 * R), (-0.082, 1.38 * R), (0.082, 1.38 * R), (0.09, 1.26 * R)], n=36)
    for i in range(bolts):  # lugs
        w = 2 * math.pi * (i + 0.5) / bolts
        q = V(0, math.cos(w), math.sin(w)) * 1.345 * R
        turn(K, [(-0.075, 0.042), (0.075, 0.042)], q, n=10)
    # neck with ribs, gland and its flange; bottom cover
    turn(K, [(1.3 * R, 0.085), (0.42, 0.075), (0.50, 0.072), (0.53, 0.085)], d=Z, n=20)
    for s in (-1, 1):
        rbox(K, (0, s * 0.08, 0.42), (0.02, 0.06, 0.2), 0.004)
        rbox(K, (s * 0.075, 0, 0.42), (0.05, 0.02, 0.2), 0.004)
    turn(K, [(0.53, 0.135), (0.555, 0.135), (0.56, 0.13)], d=Z, n=28)
    turn(K, [(1.3 * R, 0.09), (0.40, 0.09), (0.405, 0.12), (0.43, 0.12), (0.434, 0.115)], d=-Z, n=24)
    K.mat("zinc")
    studs(K, (0, 0, 0), X, 1.345 * R, bolts, 0.146, 0.044)
    screws(K, (0, 0, -0.434), -Z, 0.095, 8, 0.022)
    K.mat("label")
    plate(K, (0.02, -1.385 * R, 0.0), X * 0.03, Z * 0.02, -Y)


@part
def stand(K, h=0.45, m="castG"):
    """Stand between a valve's top flange (z = 0) and a drive (z = h): two flanges, open bracket, stem,
    coupling."""
    K.mat(m)
    turn(K, [(0.0, 0.17), (0.024, 0.17), (0.028, 0.165)], d=Z, n=28)
    turn(K, [(h - 0.028, 0.145), (h - 0.024, 0.15), (h, 0.15)], d=Z, n=28)
    top = h - 0.028
    foot = max(0.028, top - 0.26)
    if foot > 0.03:
        rbox(K, (0, 0, (0.028 + foot) / 2), (0.15, 0.15, foot - 0.028), 0.012)
        rbox(K, (0, 0, foot), (0.25, 0.22, 0.02), 0.004)
    for s in (-1, 1):
        rbox(K, (0, s * 0.098, (foot + top) / 2), (0.2, 0.014, top - foot), 0.003)
        rbox(K, (0, s * 0.075, top - 0.014), (0.2, 0.05, 0.02), 0.003)
    K.mat("tubing").tube((0, 0, foot), (0, 0, top), 0.026, 14)
    turn(
        K, [(0.0, 0.042), (0.01, 0.046), (0.10, 0.046), (0.11, 0.042)], (0, 0, (foot + top) / 2 - 0.05), Z, 16
    )
    K.mat("zinc")
    for w in (0.4, 1.97, 3.54, 5.11):
        turn(K, [(0.04, 0.009), (0.056, 0.009)], (0, 0, (foot + top) / 2), (math.cos(w), math.sin(w), 0), 6)
    studs(K, (0, 0, 0.004), Z, 0.142, 8, 0.024, 0.026, 0.4)
    screws(K, (0, 0, h - 0.03), -Z, 0.125, 8, 0.024)


@part
def spring_drive(K, m="red"):
    """Pneumatic scotch-yoke drive with spring return. Origin on the stem's axis at the height of the
    cylinder's
    axis; its foot flange is at z = -0.2. x points along the long plain spring can (1.32 m), the ribbed air
    cylinder lies behind (-0.80 m); the solenoid manifold and its tubing are on the +y side."""
    K.mat(m)
    # spring can: end plates, welded seam, lifting lug, stop screw cover
    turn(
        K,
        [
            (0.19, 0.12),
            (0.19, 0.222),
            (0.212, 0.222),
            (0.212, 0.2),
            (1.295, 0.2),
            (1.295, 0.206),
            (1.31, 0.206),
        ]
        + [(1.316, 0.2), (1.316, 0.05)],
        n=40,
    )
    K.beam((0.215, 0, -0.2), (1.295, 0, -0.2), 0.012, 0.008)
    K.beam((1.316, -0.055, 0.02), (1.375, -0.055, 0.02), 0.03, 0.03)
    turn(K, [(1.31, 0.03), (1.34, 0.03), (1.345, 0.025)], n=12)
    rbox(K, (0.78, 0, 0.215), (0.09, 0.016, 0.05), 0.004)
    torus(K, (0.78, 0, 0.25), Y, 0.028, 0.01, 18, 8)
    # yoke housing: ribbed box, bolted cover, bearing bosses, stop bolts
    rbox(K, (0.02, 0, 0), (0.36, 0.27, 0.29), 0.018)
    for x in (-0.09, 0.02, 0.13):
        rbox(K, (x, 0, 0), (0.016, 0.3, 0.315), 0.004)
    rbox(K, (0.02, 0, 0.155), (0.33, 0.25, 0.022), 0.004)
    turn(K, [(0.166, 0.085), (0.18, 0.085), (0.19, 0.075)], d=Z, n=24)
    turn(K, [(0.145, 0.105), (0.18, 0.1), (0.182, 0.145), (0.2, 0.145)], d=-Z, n=28)
    # air cylinder: core, end rings, ribs, domed back
    turn(K, [(0.16, 0.2), (0.16, 0.298), (0.19, 0.298), (0.19, 0.262), (0.735, 0.262)], d=-X, n=40)
    turn(
        K,
        [
            (0.735, 0.26),
            (0.735, 0.298),
            (0.765, 0.298),
            (0.77, 0.29),
            (0.77, 0.2),
            (0.79, 0.15),
            (0.797, 0.05),
        ],
        d=-X,
        n=40,
    )
    for i in range(12):
        w = 2 * math.pi * (i + 0.5) / 12
        q = V(0, math.cos(w), math.sin(w))
        K.beam(q * 0.276 - X * 0.19, q * 0.276 - X * 0.735, 0.014, 0.034, up=q)
    torus(K, (-0.46, 0, 0.315), Y, 0.028, 0.01, 18, 8)
    rbox(K, (-0.46, 0, 0.28), (0.09, 0.016, 0.05), 0.004)
    K.mat("zinc")
    screws(K, (-0.77, 0, 0), -X, 0.27, 12, 0.026, 0)
    screws(K, (0.212, 0, 0), X, 0.211, 12, 0.016)
    for i in (-1, 1):
        for x in (-0.12, -0.025, 0.065, 0.16):
            turn(K, [(0, 0.011), (0.011, 0.011)], (x, i * 0.108, 0.166), Z, 6)
    # position indicator and switch box on the stem
    K.mat("steel")
    turn(
        K,
        [(0.19, 0.05), (0.215, 0.05), (0.215, 0.062), (0.262, 0.062), (0.27, 0.055), (0.285, 0.03)],
        d=Z,
        n=24,
    )
    K.mat("yellow").beam((-0.05, 0, 0.287), (0.05, 0, 0.287), 0.014, 0.006)
    K.mat("steel")
    rbox(K, (0.02, -0.165, 0.09), (0.15, 0.06, 0.13), 0.008)
    # labels
    K.mat("label")
    for i in range(3):
        w = 0.55 + 0.17 * i
        plate(
            K,
            (0.32, 0.201 * math.cos(w), 0.201 * math.sin(w)),
            X * 0.022,
            V(0, -math.sin(w), math.cos(w)) * 0.012,
            V(0, math.cos(w), math.sin(w)),
        )
    plate(K, (0.27, 0.2, -0.03), X * 0.03, Z * 0.022, Y)
    q = V(0, math.cos(-0.05), math.sin(-0.05))
    plate(K, q * 0.264 - X * 0.45, X * 0.06, V(0, 0.05, 1) * 0.036, q)
    # solenoid manifold: block, two coils, filter, exhausts
    K.mat("tubing")
    rbox(K, (0.03, 0.165, 0.02), (0.15, 0.055, 0.11), 0.005)
    rbox(K, (0.03, 0.2, 0.045), (0.12, 0.05, 0.05), 0.005)
    for x in (-0.01, 0.07):
        turn(K, [(0, 0.012), (0.02, 0.012), (0.02, 0.018), (0.034, 0.018)], (x, 0.165, 0.075), Z, 6)
        K.mat("rubber")
        rbox(K, (x, 0.165, 0.137), (0.05, 0.05, 0.062), 0.008)
        K.mat("tubing")
        turn(K, [(0.168, 0.009), (0.182, 0.009)], (x, 0.165, 0), Z, 6)
    turn(K, [(0.035, 0.024), (0.05, 0.027), (0.10, 0.027), (0.112, 0.018)], (0.03, 0.2, 0.02), -Z, 14)
    r = 0.0075
    line(
        K,
        [
            (0.1, 0.2, 0.05),
            (0.19, 0.2, 0.05),
            (0.19, 0.245, 0.12),
            (0.06, 0.26, 0.21),
            (-0.12, 0.24, 0.215),
            (-0.12, 0.262, 0.08),
            (-0.2, 0.262, 0.08),
            (-0.2, 0.2, 0.17),
        ],
        r,
    )
    line(
        K,
        [
            (-0.03, 0.2, 0.05),
            (-0.09, 0.2, 0.05),
            (-0.09, 0.3, 0.05),
            (-0.09, 0.33, 0.24),
            (-0.70, 0.33, 0.24),
            (-0.70, 0.2, 0.24),
            (-0.70, 0.17, 0.205),
        ],
        r,
    )
    line(
        K,
        [
            (0.0, 0.2, 0.02),
            (0.0, 0.2, -0.13),
            (0.0, 0.27, -0.2),
            (-0.5, 0.33, -0.2),
            (-0.86, 0.33, -0.2),
            (-0.86, 0.1, -0.1),
            (-0.79, 0.03, -0.03),
        ],
        r,
    )
    line(
        K,
        [(0.06, 0.2, 0.02), (0.06, 0.235, -0.09), (0.06, 0.235, -0.2), (0.06, 0.235, -0.36)],
        r,
        ends=(True, False),
    )
    K.mat("rubber")
    cable(K, (-0.01, 0.195, 0.14), (0.0, 0.03, 0.24), -0.05, 0.007)
    cable(K, (0.07, 0.195, 0.14), (0.05, -0.14, 0.15), -0.12, 0.007)


@part
def rack_drive(K, m="orange"):
    """Compact rack-and-pinion drive. Origin on the stem's axis in the middle of its body (0.62 m along
    x); the foot flange of its bracket is at z = -0.27. Solenoid valve on the +y side, switch box with a
    dome on top."""
    K.mat(m)
    a, b, c = 0.095, 0.105, 0.03  # half height, half width, chamfer
    prof = [
        (-b, -a + c),
        (-b + c, -a),
        (b - c, -a),
        (b, -a + c),
        (b, -0.03),
        (b - 0.012, -0.022),
        (b - 0.012, 0.022),
    ]
    prof += [
        (b, 0.03),
        (b, a - c),
        (b - c, a),
        (-b + c, a),
        (-b, a - c),
        (-b, 0.03),
        (-b + 0.012, 0.022),
        (-b + 0.012, -0.022),
        (-b, -0.03),
    ]
    v = [(x, y, z) for x in (-0.23, 0.23) for y, z in prof]
    n = len(prof)
    K.add(
        v,
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )
    for s in (-1, 1):
        rbox(K, (s * 0.262, 0, 0), (0.06, 0.222, 0.202), 0.022)
        turn(K, [(0.29, 0.075), (0.305, 0.07), (0.31, 0.055)], d=X * s, n=20)
        K.mat("zinc")
        corner_screws(K, (s * 0.292, 0, 0), Y * 0.082, Z * 0.072, X * s, 0.02)
        turn(K, [(0.308, 0.012), (0.335, 0.012)], d=X * s, n=8)
        nut(K, (s * 0.31, 0, 0), X * s, 0.024, 0)
        K.mat(m)
    K.mat("label")
    plate(K, (-0.12, -b, 0.05), X * 0.06, Z * 0.012, -Y, 0.002)
    plate(K, (0.1, 0, a), X * 0.05, Y * 0.02, Z, 0.002)
    # top: bracket, switch box, dome
    K.mat("steel")
    for s in (-1, 1):
        rbox(K, (0, s * 0.045, a + 0.015), (0.11, 0.012, 0.03), 0.002)
    rbox(K, (0, 0, a + 0.034), (0.11, 0.1, 0.006), 0.001)
    K.mat("dark")
    rbox(K, (0, 0, a + 0.075), (0.125, 0.115, 0.076), 0.014)
    turn(K, [(a + 0.112, 0.036), (a + 0.132, 0.036), (a + 0.148, 0.026), (a + 0.153, 0.008)], d=Z, n=20)
    K.mat("yellow")
    for w in (0, 1.57, 3.14, 4.71):
        rbox(K, (0.0355 * math.cos(w), 0.0355 * math.sin(w), a + 0.122), (0.008, 0.008, 0.014), 0.001)
    K.mat("zinc")
    corner_screws(K, (0, 0, a + 0.113), X * 0.05, Y * 0.045, Z, 0.011)
    turn(K, [(0.06, 0.013), (0.075, 0.013), (0.075, 0.016), (0.095, 0.016)], (0, 0, a + 0.07), X, 6)
    # solenoid valve
    K.mat("tubing")
    rbox(K, (0.0, b + 0.022, 0.0), (0.11, 0.044, 0.07), 0.005)
    turn(K, [(0.055, 0.016), (0.075, 0.016)], (0, b + 0.024, 0), X, 12)
    for x in (-0.03, 0.03):
        turn(K, [(0.035, 0.010), (0.05, 0.010), (0.05, 0.013), (0.062, 0.013)], (x, b + 0.022, 0), -Z, 6)
    K.mat("rubber")
    rbox(K, (0.107, b + 0.024, 0), (0.062, 0.046, 0.046), 0.006)
    rbox(K, (0.107, b + 0.06, 0), (0.036, 0.034, 0.036), 0.005)
    cable(K, (0.107, b + 0.077, 0.0), (0.095, 0.0, a + 0.07), 0.0, 0.006, out=(0.10, 0.09, -0.02))
    K.mat("tubing")
    line(
        K,
        [
            (-0.03, b + 0.022, -0.06),
            (-0.03, b + 0.022, -0.13),
            (-0.16, b + 0.03, -0.13),
            (-0.262, b + 0.03, -0.13),
            (-0.262, b + 0.03, -0.04),
            (-0.262, 0.105, -0.04),
        ],
        0.006,
    )
    # bracket, stem, foot flange
    K.mat("steel")
    for s in (-1, 1):
        rbox(K, (0, s * 0.062, -a - 0.082), (0.13, 0.010, 0.15), 0.002)
    rbox(K, (0, 0, -a - 0.007), (0.13, 0.134, 0.012), 0.002)
    turn(K, [(0.252, 0.085), (0.27, 0.085)], d=-Z, n=20)
    K.mat("tubing").tube((0, 0, -a), (0, 0, -0.26), 0.017, 12)
    turn(K, [(0, 0.028), (0.06, 0.028)], (0, 0, -0.21), Z, 6)
    K.mat("zinc")
    screws(K, (0, 0, -0.252), Z, 0.068, 4, 0.02)


@part
def ball_body(K, m="castG", bolts=8):
    """Two-piece flanged ball valve on a pipe of radius R = 0.1, 0.42 m long; the pad for its drive is
    at z = 0.2."""
    K.mat(m)
    turn(
        K,
        [(-0.21, 0.13), (-0.206, 0.172), (-0.184, 0.172), (-0.18, 0.168), (-0.18, 0.118), (-0.13, 0.125)]
        + [(-0.09, 0.152), (-0.04, 0.166), (0.0, 0.168)],
        n=32,
    )
    turn(
        K,
        [(0.0, 0.198), (0.024, 0.198), (0.024, 0.16), (0.09, 0.145), (0.13, 0.122), (0.18, 0.115)]
        + [(0.18, 0.168), (0.184, 0.172), (0.206, 0.172), (0.21, 0.13)],
        n=32,
    )
    turn(K, [(-0.026, 0.168), (-0.026, 0.198), (-0.002, 0.198), (-0.002, 0.168)], n=32)
    turn(K, [(0.12, 0.05), (0.18, 0.046), (0.182, 0.075), (0.2, 0.075)], (-0.045, 0, 0), Z, 20)
    turn(K, [(0.14, 0.035), (0.178, 0.035), (0.182, 0.03)], (-0.045, 0, 0), -Z, 12)
    for s in (-1, 1):
        turn(
            K,
            [
                (0.21, 0.13),
                (0.214, 0.172),
                (0.236, 0.172),
                (0.24, 0.168),
                (0.24, 0.118),
                (0.27, 0.107),
                (0.29, 0.1),
            ],
            d=X * s,
            n=32,
        )
    K.mat("zinc")
    studs(K, (-0.001, 0, 0), X, 0.182, 10, 0.025, 0.022, 0.4)
    for s in (-1, 1):
        studs(K, (0.21 * s, 0, 0), X, 0.147, bolts, 0.03, 0.028)
    K.mat("label")
    plate(K, (-0.06, -0.166, 0), X * 0.025, Z * 0.015, -Y)


# ---- hand and control valves


def handwheel(K, c, R, r, spokes=5, m="red"):
    """Handwheel about z: ribbed rim, dished spokes, hub and nut."""
    c = V(*c)
    K.mat(m)
    torus(K, c, Z, R, r, 32, 8)
    for i in range(spokes):
        w = 2 * math.pi * i / spokes
        q = V(math.cos(w), math.sin(w), 0)
        bent(
            K,
            [c + q * R * 0.97, c + q * R * 0.6 - Z * r * 0.6, c + q * R * 0.16 - Z * r * 1.4],
            r * 0.62,
            r,
            7,
            3,
        )
    turn(K, [(-3.0 * r, 0.19 * R), (0.2 * r, 0.19 * R), (0.8 * r, 0.14 * R)], c, Z, 14)
    K.mat("zinc")
    nut(K, c + Z * r * 0.8, Z, 0.2 * R, 0.5)


@part
def gate_valve(K, m="castG", wheel="red", bolts=8):
    """Rising-stem gate valve on a pipe of radius R = 0.1, 0.4 m long, 0.78 m high to the wheel."""
    K.mat(m)
    turn(
        K,
        [(-0.2, 0.128), (-0.196, 0.172), (-0.172, 0.172), (-0.168, 0.168), (-0.168, 0.118), (-0.11, 0.122)]
        + [(-0.07, 0.15), (0.07, 0.15), (0.11, 0.122), (0.168, 0.118), (0.168, 0.168), (0.172, 0.172)]
        + [(0.196, 0.172), (0.2, 0.128)],
        n=32,
    )
    for s in (-1, 1):
        turn(
            K,
            [
                (0.2, 0.128),
                (0.204, 0.172),
                (0.228, 0.172),
                (0.232, 0.168),
                (0.232, 0.118),
                (0.26, 0.107),
                (0.28, 0.1),
            ],
            d=X * s,
            n=32,
        )
    # body rises to an oval bonnet joint; bonnet, gland, yoke arms, yoke nut
    rbox(K, (0, 0, 0.11), (0.13, 0.25, 0.17), 0.035)
    rbox(K, (0, 0, 0.2), (0.2, 0.31, 0.026), 0.012)
    rbox(K, (0, 0, 0.23), (0.2, 0.31, 0.026), 0.012)
    turn(
        K,
        [(0.243, 0.085), (0.29, 0.06), (0.36, 0.045), (0.375, 0.045), (0.375, 0.062), (0.39, 0.062)],
        d=Z,
        n=20,
    )
    for s in (-1, 1):
        bent(
            K,
            [(0, s * 0.09, 0.24), (0, s * 0.105, 0.34), (0, s * 0.09, 0.56), (0, s * 0.045, 0.62)],
            0.016,
            0.06,
            8,
        )
    turn(K, [(0.6, 0.055), (0.65, 0.055), (0.66, 0.04), (0.69, 0.04)], d=Z, n=16)
    K.mat("tubing").tube((0, 0, 0.36), (0, 0, 0.9), 0.014, 12)
    for z in np.arange(0.725, 0.89, 0.012):
        torus(K, (0, 0, z), Z, 0.0135, 0.003, 10, 4)
    turn(K, [(0.39, 0.032), (0.415, 0.032), (0.42, 0.025)], d=Z, n=6)
    K.mat("zinc")
    for x in (-0.075, 0.0, 0.075):
        for y in (-0.13, 0.13):
            p = (x, y, 0.215)
            nut(K, V(*p) + Z * 0.028, Z, 0.022, 0.5)
            nut(K, V(*p) - Z * 0.028, -Z, 0.022, 0.4)
    for y in (-0.052, 0.052):
        K.tube((0, y, 0.37), (0, y, 0.44), 0.006, 6)
        nut(K, (0, y, 0.39), Z, 0.016, 0)
    for s in (-1, 1):
        studs(K, (0.2 * s, 0, 0), X, 0.147, bolts, 0.032, 0.028)
    handwheel(K, (0, 0, 0.70), 0.17, 0.012, 5, wheel)


@part
def control_valve(K, m="castG", top="blue", bolts=8):
    """Globe control valve on a pipe of radius R = 0.1 with a spring-and-diaphragm drive, positioner,
    gauges and
    air tubing; 1.15 m high."""
    K.mat(m)
    turn(
        K,
        [(-0.24, 0.128), (-0.236, 0.172), (-0.212, 0.172), (-0.208, 0.168), (-0.208, 0.115), (-0.15, 0.12)]
        + [(-0.09, 0.155), (0.0, 0.17), (0.09, 0.155), (0.15, 0.12), (0.208, 0.115), (0.208, 0.168)]
        + [(0.212, 0.172), (0.236, 0.172), (0.24, 0.128)],
        n=32,
    )
    for s in (-1, 1):
        turn(
            K,
            [
                (0.24, 0.128),
                (0.244, 0.172),
                (0.268, 0.172),
                (0.272, 0.168),
                (0.272, 0.118),
                (0.30, 0.107),
                (0.32, 0.1),
            ],
            d=X * s,
            n=32,
        )
    turn(
        K,
        [(0.1, 0.115), (0.19, 0.115), (0.19, 0.15), (0.215, 0.15), (0.217, 0.15), (0.245, 0.15), (0.25, 0.09)]
        + [(0.31, 0.055), (0.37, 0.05), (0.37, 0.07), (0.39, 0.07)],
        d=Z,
        n=28,
    )
    turn(K, [(0.13, 0.1), (0.185, 0.1), (0.19, 0.09)], d=-Z, n=20)
    K.mat("tubing").tube((0, 0, 0.36), (0, 0, 0.72), 0.013, 12)
    rbox(K, (0, 0, 0.545), (0.05, 0.06, 0.05), 0.006)
    K.mat(top)
    for s in (-1, 1):
        rbox(K, (0, s * 0.085, 0.55), (0.06, 0.02, 0.34), 0.006)
    turn(
        K,
        [(0.70, 0.11), (0.725, 0.115), (0.73, 0.12), (0.78, 0.215), (0.80, 0.235), (0.812, 0.235)],
        d=Z,
        n=36,
    )
    turn(
        K,
        [
            (0.814, 0.235),
            (0.826, 0.235),
            (0.85, 0.21),
            (0.90, 0.125),
            (0.905, 0.1),
            (1.08, 0.1),
            (1.095, 0.085),
        ]
        + [(1.10, 0.03), (1.13, 0.03), (1.135, 0.02)],
        d=Z,
        n=36,
    )
    K.mat("zinc")
    studs(K, (0, 0, 0.813), Z, 0.223, 16, 0.013, 0.018, 0.4)
    studs(K, (0, 0, 0.216), Z, 0.132, 8, 0.029, 0.024, 0.5)
    for s in (-1, 1):
        studs(K, (0.24 * s, 0, 0), X, 0.147, bolts, 0.032, 0.028)
    K.mat("label")
    rbox(K, (0.032, 0.02, 0.55), (0.004, 0.03, 0.14), 0.001)
    # positioner with two gauges, on the x side of the yoke
    K.mat("dark")
    rbox(K, (0.115, 0.0, 0.56), (0.12, 0.15, 0.17), 0.014)
    rbox(K, (0.18, 0.0, 0.565), (0.016, 0.13, 0.13), 0.006)
    K.mat("zinc")
    corner_screws(K, (0.188, 0, 0.565), Y * 0.055, Z * 0.055, X, 0.012)
    for y in (-0.035, 0.035):
        small_gauge(K, (0.115, y, 0.655), Z, X, 0.026)
    K.mat("tubing")
    line(K, [(0.115, 0.075, 0.6), (0.115, 0.15, 0.6), (0.115, 0.15, 0.74), (0.12, 0.13, 0.765)], 0.006)
    line(
        K,
        [
            (0.115, -0.075, 0.54),
            (0.115, -0.16, 0.54),
            (0.115, -0.16, 0.38),
            (0.115, -0.24, 0.38),
            (0.115, -0.24, 0.02),
        ],
        0.006,
        ends=(True, False),
    )
    rbox(K, (0.115, -0.19, 0.38), (0.05, 0.05, 0.06), 0.006)
    turn(K, [(0.03, 0.02), (0.04, 0.024), (0.10, 0.024), (0.11, 0.012)], (0.115, -0.19, 0.38), -Z, 14)
    K.mat("rubber")
    bent(
        K,
        [
            (0.1, 0.075, 0.51),
            (0.1, 0.15, 0.51),
            (0.09, 0.19, 0.40),
            (0.02, 0.17, 0.26),
            (0.0, 0.2, 0.1),
            (0.0, 0.24, -0.1),
        ],
        0.007,
        0.05,
        8,
    )


@part
def lever_valve(K, m="tubing", grip="blue"):
    """Small screwed ball valve with a lever, on a line of radius R = 0.02; 0.11 m long."""
    K.mat(m)
    for s in (-1, 1):
        turn(K, [(0.022, 0.026), (0.055, 0.026), (0.058, 0.023)], d=X * s, n=6)
    turn(K, [(-0.026, 0.024), (-0.018, 0.031), (0.018, 0.031), (0.026, 0.024)], n=20)
    turn(K, [(0.02, 0.013), (0.045, 0.013)], d=Z, n=12)
    K.mat("zinc")
    nut(K, (0, 0, 0.05), Z, 0.018, 0.3)
    bent(K, [(0, 0, 0.048), (0.03, 0, 0.048), (0.05, 0, 0.062), (0.15, 0, 0.066)], 0.006, 0.02, 6)
    K.mat(grip)
    rbox(K, (0.105, 0, 0.0655), (0.1, 0.02, 0.013), 0.005)


@part
def relief_valve(K, m="castG", cap="tubing"):
    """Spring safety valve: inlet flange at z = 0 for a pipe of radius R = 0.05, outlet along +x at z =
    0.16."""
    K.mat(m)
    turn(
        K,
        [
            (0.0, 0.065),
            (0.003, 0.095),
            (0.022, 0.095),
            (0.024, 0.06),
            (0.08, 0.055),
            (0.11, 0.09),
            (0.20, 0.09),
        ]
        + [
            (0.225, 0.07),
            (0.225, 0.095),
            (0.24, 0.095),
            (0.241, 0.095),
            (0.256, 0.095),
            (0.26, 0.055),
            (0.42, 0.05),
        ]
        + [(0.44, 0.04)],
        d=Z,
        n=28,
    )
    turn(
        K,
        [(0.05, 0.07), (0.115, 0.068), (0.115, 0.115), (0.137, 0.115), (0.14, 0.11), (0.14, 0.085)],
        (0, 0, 0.16),
        X,
        28,
    )
    K.mat(cap)
    turn(K, [(0.43, 0.033), (0.52, 0.033), (0.53, 0.028), (0.535, 0.01)], d=Z, n=20)
    bent(K, [(0, 0, 0.50), (-0.06, 0, 0.52), (-0.085, 0, 0.42), (-0.085, 0, 0.32)], 0.007, 0.03, 6)
    K.mat("zinc")
    screws(K, (0, 0, 0.022), Z, 0.08, 4, 0.024)
    studs(K, (0, 0, 0.2405), Z, 0.082, 6, 0.0155, 0.018, 0.4)
    screws(K, (0.115, 0, 0.16), -X, 0.095, 8, 0.02)
    K.mat("label")
    plate(K, (0, -0.0905, 0.16), X * 0.02, Z * 0.014, -Y)
    K.mat("red")
    torus(K, (0.0, -0.036, 0.46), X, 0.012, 0.0015, 12, 4)


# ---- instruments and boxes


def small_gauge(K, p, d, face, R=0.05):
    """Dial gauge on a stem from p along d, looking towards face."""
    p, d, face = V(*p), unit(V(*d)), unit(V(*face))
    c = p + d * R * 2.0
    K.mat("tubing")
    turn(
        K,
        [(0, R * 0.22), (R * 0.5, R * 0.22), (R * 0.5, R * 0.3), (R * 0.9, R * 0.3), (R * 1.05, R * 0.2)],
        p,
        d,
        6,
    )
    turn(
        K,
        [
            (-R * 0.35, R * 0.9),
            (-R * 0.3, R),
            (R * 0.22, R),
            (R * 0.26, R * 1.08),
            (R * 0.36, R * 1.08),
            (R * 0.36, R * 0.95),
            (R * 0.26, R * 0.94),
        ],
        c,
        face,
        28,
    )
    K.mat("dial")
    turn(K, [(R * 0.27, R * 0.94), (R * 0.28, R * 0.94)], c, face, 28)
    K.mat("rubber")
    u = unit(np.cross(face, d))
    q = c + face * R * 0.3
    K.beam(q - (u + d) * R * 0.15, q + (u + d) * R * 0.5, R * 0.05, R * 0.02, up=face)
    for i in range(9):
        w = math.radians(-135 + 270 * i / 8)
        e = d * math.cos(w) + u * math.sin(w)
        K.beam(q + e * R * 0.74, q + e * R * 0.88, R * 0.04, R * 0.02, up=face)


@part
def gauge(K):
    """Pressure gauge of 0.1 m on a needle valve: stands on z = 0, looks along +x, 0.3 m high."""
    K.mat("tubing")
    turn(K, [(0, 0.016), (0.02, 0.016), (0.02, 0.012), (0.05, 0.012)], d=Z, n=12)
    rbox(K, (0, 0, 0.075), (0.036, 0.036, 0.055), 0.004)
    turn(K, [(0.018, 0.010), (0.045, 0.010), (0.045, 0.007), (0.075, 0.007)], (0, 0, 0.078), Y, 10)
    K.beam((-0.024, 0.075, 0.078), (0.024, 0.075, 0.078), 0.008, 0.008)
    small_gauge(K, (0, 0, 0.103), Z, X, 0.055)


@part
def transmitter(K, m="blue"):
    """Pressure transmitter on a five-valve manifold: origin at the foot of its pipe post's clamp, front
    to +x,
    0.4 m high. Two impulse tubes leave downwards at y = +-0.027."""
    K.mat("tubing")
    rbox(K, (0.05, 0, 0.06), (0.05, 0.13, 0.075), 0.005)
    for y in (-0.045, 0.0, 0.045):
        turn(
            K,
            [(0.02, 0.010), (0.045, 0.010), (0.045, 0.006), (0.075, 0.006)],
            (0.055, y, 0.07 - abs(y) * 0.4),
            X,
            8,
        )
        K.beam((0.13, y - 0.018, 0.07 - abs(y) * 0.4), (0.13, y + 0.018, 0.07 - abs(y) * 0.4), 0.006, 0.006)
    for s in (-1, 1):
        turn(K, [(0.0, 0.05), (0.022, 0.05), (0.024, 0.046)], (0.05, s * 0.008, 0.145), Y * s, 20)
        line(K, [(0.05, s * 0.027, 0.02), (0.05, s * 0.027, -0.12)], 0.006, ends=(True, False))
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            K.tube(
                (0.05 + i * 0.034, -0.045, 0.145 + j * 0.034),
                (0.05 + i * 0.034, 0.045, 0.145 + j * 0.034),
                0.005,
                6,
            )
            nut(K, (0.05 + i * 0.034, 0.034, 0.145 + j * 0.034), Y, 0.014, 0.4)
    # housing: a drum across x with two screwed covers, glass, conduit bosses
    K.mat(m)
    turn(K, [(0.19, 0.022), (0.23, 0.026), (0.26, 0.04)], (0.05, 0, 0), Z, 16)
    turn(
        K,
        [
            (-0.075, 0.05),
            (-0.07, 0.056),
            (-0.03, 0.056),
            (-0.028, 0.05),
            (0.028, 0.05),
            (0.03, 0.057),
            (0.075, 0.057),
        ]
        + [(0.08, 0.051), (0.08, 0.04)],
        (0.05, 0, 0.3),
        X,
        28,
    )
    for i in range(14):
        w = 2 * math.pi * i / 14
        for x in (-0.052, 0.052):
            K.beam(
                (0.05 + x - 0.016, 0.0575 * math.cos(w), 0.3 + 0.0575 * math.sin(w)),
                (0.05 + x + 0.016, 0.0575 * math.cos(w), 0.3 + 0.0575 * math.sin(w)),
                0.006,
                0.004,
            )
    for s in (-1, 1):
        turn(K, [(0.045, 0.02), (0.075, 0.018)], (0.05, 0, 0.3), Y * s, 12)
    K.mat("glass")
    turn(K, [(0.079, 0.04), (0.082, 0.04)], (0.05, 0, 0.3), X, 24)
    K.mat("label")
    plate(K, (0.05, 0, 0.357), X * 0.022, Y * 0.012, Z, 0.002)
    K.mat("zinc")
    turn(K, [(0.075, 0.015), (0.09, 0.015)], (0.05, 0, 0.3), -Y, 6)
    turn(K, [(0.075, 0.017), (0.09, 0.017), (0.09, 0.013), (0.105, 0.013)], (0.05, 0, 0.3), Y, 6)
    K.mat("rubber")
    bent(
        K,
        [
            (0.05, 0.1, 0.3),
            (0.05, 0.15, 0.3),
            (0.02, 0.17, 0.2),
            (-0.01, 0.14, 0.05),
            (-0.01, 0.05, -0.05),
            (-0.01, 0.03, -0.12),
        ],
        0.0085,
        0.05,
        8,
    )
    # U-bolt and bracket to the post behind it
    K.mat("steel")
    rbox(K, (0.012, 0, 0.06), (0.008, 0.1, 0.12), 0.002)
    for z in (0.03, 0.09):
        torus(K, (-0.018, 0, z), Z, 0.032, 0.005, 16, 6)


@part
def junction_box(K, m="steel", glands=3):
    """Wall box 0.4 x 0.5 x 0.2 m with its back on the plane x = 0: door with gasket gap, hinges,
    latches, label,
    drip edge and cable glands with conduits below."""
    K.mat(m)
    rbox(K, (0.09, 0, 0), (0.18, 0.4, 0.5), 0.008)
    rbox(K, (0.192, 0, 0), (0.018, 0.412, 0.512), 0.006)
    rbox(K, (0.105, 0, 0.262), (0.24, 0.43, 0.008), 0.002)
    K.mat("rubber")
    rbox(K, (0.1815, 0, 0), (0.005, 0.39, 0.49), 0.001)
    K.mat("zinc")
    for z in (-0.17, 0.17):
        K.tube((0.188, -0.212, z - 0.03), (0.188, -0.212, z + 0.03), 0.008, 10)
        rbox(K, (0.196, 0.2, z), (0.02, 0.03, 0.05), 0.003)
        turn(K, [(0.2, 0.012), (0.212, 0.012)], (0, 0.175, z), X, 12)
    K.mat("label")
    plate(K, (0.201, 0, 0.14), Y * 0.07, Z * 0.025, X)
    K.mat("yellow")
    plate(K, (0.201, -0.02, 0.02), Y * 0.03, Z * 0.03, X)
    for i in range(glands):
        y = (i - (glands - 1) / 2) * 0.32 / max(glands, 2)
        K.mat("zinc")
        turn(
            K,
            [(0.25, 0.022), (0.262, 0.022), (0.262, 0.018), (0.285, 0.018), (0.29, 0.013)],
            (0.09, y, 0),
            -Z,
            6,
        )
        K.mat("rubber").tube((0.09, y, -0.28), (0.09, y, -0.42), 0.011, 8)


# ---- on tanks: origin on the shell, z = outwards, x along the tank


@part
def manway(K, m="white", bolts=20):
    """Manway of 0.6 m: reinforcing pad, neck, flange with studs, cover with handle and davit arm; 0.42 m
    high."""
    K.mat(m)
    turn(
        K,
        [(-0.12, 0.52), (0.012, 0.52), (0.02, 0.51), (0.02, 0.33), (0.034, 0.318), (0.24, 0.318)],
        d=Z,
        n=40,
    )
    turn(K, [(0.24, 0.318), (0.24, 0.42), (0.28, 0.42), (0.284, 0.415), (0.284, 0.34)], d=Z, n=40)
    turn(K, [(0.29, 0.34), (0.29, 0.42), (0.33, 0.42), (0.334, 0.415), (0.334, 0.3), (0.34, 0.29)], d=Z, n=40)
    bent(K, [(-0.12, 0.1, 0.33), (-0.12, 0.1, 0.40), (0.12, 0.1, 0.40), (0.12, 0.1, 0.33)], 0.010, 0.03, 8)
    # davit: socket on the neck, post, arm over the middle, eye bolt
    for z in (0.08, 0.2):
        rbox(K, (0, -0.38, z), (0.07, 0.14, 0.012), 0.002)
    K.tube((0, -0.47, 0.04), (0, -0.47, 0.24), 0.032, 14)
    bent(K, [(0, -0.47, 0.1), (0, -0.47, 0.56), (0, 0.0, 0.56)], 0.021, 0.12, 12)
    turn(K, [(-0.04, 0.028), (0.04, 0.028)], (0, 0, 0.56), Y, 12)
    K.mat("zinc")
    K.tube((0, 0, 0.38), (0, 0, 0.6), 0.010, 8)
    nut(K, (0, 0, 0.582), Z, 0.03, 0.3)
    torus(K, (0, 0, 0.365), Y, 0.024, 0.008, 16, 6)
    studs(K, (0, 0, 0.287), Z, 0.382, bolts, 0.047, 0.036)


@part
def nozzle(K, m="white", bolts=8, joint="steel"):
    """Nozzle on a tank for a pipe of radius R = 0.1: pad with its weep hole, weld, neck; the joint is at
    z = 0.3."""
    R = 0.1
    K.mat(m)
    turn(
        K,
        [(-0.06, 0.2), (0.010, 0.2), (0.016, 0.194), (0.016, 0.122), (0.034, 0.104), (0.26, 0.1)],
        d=Z,
        n=32,
    )
    turn(K, [(0.0, 0.007), (0.018, 0.007), (0.018, 0.004)], (0.16, 0, 0), Z, 8)
    K.mat(joint)
    turn(
        K,
        [
            (0.20, R),
            (0.24, 1.08 * R),
            (0.268, 1.2 * R),
            (0.268, 1.68 * R),
            (0.294, 1.68 * R),
            (0.298, 1.3 * R),
        ],
        d=Z,
        n=32,
    )
    turn(
        K,
        [
            (0.302, 1.3 * R),
            (0.306, 1.68 * R),
            (0.332, 1.68 * R),
            (0.332, 1.2 * R),
            (0.36, 1.08 * R),
            (0.40, R),
        ],
        d=Z,
        n=32,
    )
    K.mat("zinc")
    studs(K, (0, 0, 0.3), Z, 1.45 * R, bolts, 0.032, 0.028)


@part
def lifting_lug(K, m="white"):
    """Lifting lug: pad, plate along x with an eye and cheek rings; 0.24 m high."""
    K.mat(m)
    rbox(K, (0, 0, 0.004), (0.36, 0.2, 0.024), 0.006)
    v = [
        (-0.13, 0.016),
        (0.13, 0.016),
        (0.075, 0.17),
        (0.05, 0.215),
        (0.0, 0.235),
        (-0.05, 0.215),
        (-0.075, 0.17),
    ]
    n = len(v)
    K.add(
        [(x, y, z) for y in (-0.014, 0.014) for x, z in v],
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )
    for s in (-1, 1):
        torus(K, (0, s * 0.017, 0.155), Y, 0.038, 0.009, 20, 6)
        rbox(K, (0, s * 0.04, 0.05), (0.014, 0.055, 0.07), 0.003)
    K.mat("rubber")
    turn(K, [(-0.0155, 0.030), (0.0155, 0.030)], (0, 0, 0.155), Y, 18)


@part
def nameplate(K, m="white"):
    """Maker's plate on a bracket: 0.3 x 0.2 m, two posts, embossed lines; z = outwards, x to the right."""
    K.mat(m)
    for s in (-1, 1):
        rbox(K, (s * 0.12, 0, 0.03), (0.02, 0.14, 0.06), 0.003)
    rbox(K, (0, 0, 0.063), (0.32, 0.22, 0.006), 0.002)
    K.mat("tubing")
    rbox(K, (0, 0, 0.0675), (0.3, 0.2, 0.003), 0.001)
    K.mat("rubber")
    for i, w in enumerate((0.2, 0.24, 0.12, 0.24, 0.18, 0.22)):
        plate(K, (-0.13 + w / 2, 0.07 - 0.026 * i, 0.069), X * w / 2, Y * 0.006, Z, 0.0012)
    K.mat("zinc")
    corner_screws(K, (0, 0, 0.069), X * 0.138, Y * 0.09, Z, 0.012)


@part
def level_gauge(K, h=1.6):
    """Magnetic level gauge beside a tank: chamber along z on two flanged arms from the shell (y = 0 plane
    at -0.35)."""
    K.mat("tubing")
    turn(K, [(-0.1, 0.02), (-0.08, 0.045), (h + 0.08, 0.045), (h + 0.1, 0.02)], d=Z, n=18)
    for z in (0.12, h - 0.12):
        K.tube((0, -0.35, z), (0, 0, z), 0.024, 12)
        turn(K, [(0, 0.06), (0.016, 0.06), (0.02, 0.06), (0.036, 0.06)], (0, -0.2, z), Y, 20)
    turn(K, [(0, 0.075), (0.018, 0.075), (0.022, 0.075), (0.04, 0.075)], (0, 0, -0.12), Z, 20)
    K.mat("label")
    rbox(K, (0.055, 0, h / 2), (0.018, 0.05, h - 0.1), 0.003)
    K.mat("red")
    rbox(K, (0.066, 0, h * 0.3), (0.004, 0.022, h * 0.5), 0.001)
    K.mat("rubber")
    for z in np.arange(0.1, h - 0.05, 0.1):
        plate(K, (0.0645, 0.018, z), Y * 0.006, Z * 0.002, X, 0.001)
    K.mat("zinc")
    for z in (0.12, h - 0.12):
        studs(K, (0, -0.182, z), Y, 0.048, 4, 0.018, 0.014, 0.4)
