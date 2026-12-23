"""Parts of the ship's quick-disconnect arm, for use like parts.py (same rules).

Shapes from ground-level photos of 2026: the coupling head with its two boxes of bent plate and four pusher
cylinders, braided hoses with foil wraps and end fittings, tube banks and the joints of the arm's truss.
Sizes are judged against the platform's railing; no maker's name is shown."""

import math

import numpy as np

import materials
import parts
from kit import COL, V, unit
from parts import X, Y, Z, bent, corner_screws, line, nut, part, plate, rbox, screws, torus, turn

COL.update(
    {
        "bareplate": (0.62, 0.585, 0.54),  # bare bent plate of the coupling head, browned by the engines
        "braid": (0.55, 0.54, 0.52),  # stainless braid of the hoses
        "foil": (0.84, 0.85, 0.86),  # foil tape round the hoses
        "sleeve": (0.55, 0.12, 0.07),  # red fire sleeve
    }
)
materials.SURF.update(
    {
        "bareplate": materials.surf(
            0.36, 0.7, (0.14, 0.16, 0.20), 0.12, metal=0.75, streak=0.18, part=(0.08, 0.03)
        ),
        "braid": materials.surf(0.40, 0.3, (0.12, 0.12, 0.12), 0.08, metal=0.55, part=(0.42, 0.0)),
        "foil": materials.surf(0.26, 0.15, (0.10, 0.10, 0.10), 0.14, metal=0.85),
        "sleeve": materials.surf(0.62, 0.5, (0.12, 0.12, 0.12), 0.08),
    }
)


# ---- hoses


def smooth(pts, step):
    """Points about step apart on a smooth curve through pts."""
    P = [V(*p) for p in pts]
    P = [2 * P[0] - P[1], *P, 2 * P[-1] - P[-2]]
    out = []
    for a, b, c, d in zip(P, P[1:], P[2:], P[3:]):
        for t in np.linspace(0, 1, 16, False):
            out.append(
                b
                + (c - a) * t / 2
                + (2 * a - 5 * b + 4 * c - d) * t**2 / 2
                + (3 * b - a - 3 * c + d) * t**3 / 2
            )
    out = np.array([*out, P[-2]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))]
    q = np.linspace(0, s[-1], max(4, round(s[-1] / step)) + 1)
    return np.stack([np.interp(q, s, out[:, i]) for i in range(3)], 1)


def skin(K, path, radius, n, woven=False):
    """Tube round a dense path; radius(i, k) = its radius at ring i and corner k.
    woven: light and dark corners in turn, like the strands of a braid."""
    v, f, a = [], [], None
    for i, p in enumerate(path):
        t = unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
        a = K._fr(p, p + t)[1] if a is None else unit(a - t * (a @ t))
        b = np.cross(t, a)
        for k in range(n):
            w = 2 * math.pi * k / n
            v.append(p + (a * math.cos(w) + b * math.sin(w)) * radius(i, k))
    for j in range(len(path) - 1):
        for i in range(n):
            q = (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            if not woven:
                f.append(q)
            elif (i + j) % 2:  # split along the raised corners: strands that cross both ways
                f += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            else:
                f += [(q[0], q[1], q[3]), (q[1], q[2], q[3])]
    tone = [float((i + k) % 2) for i in range(len(path)) for k in range(n)] if woven else None
    K.add(v, [*f, tuple(range(n - 1, -1, -1)), tuple((len(path) - 1) * n + i for i in range(n))], tone)


def hose(K, pts, r, m="braid", wraps=(), ends=(True, True), weave=True):
    """Braided hose through pts with an end fitting at either end. wraps = (colour, from, to) in fractions of
    its length: foil is crinkled, a fire sleeve is held by bands. weave = False: a smooth tube."""
    big = weave and r > 0.045
    path = smooth(pts, r * 0.42 if big else 0.06 if r < 0.04 else 0.1)
    n = 20 if r > 0.08 else 14 if r > 0.04 else 10
    K.mat(m)
    skin(K, path, (lambda i, k: r * (0.97 + 0.08 * ((i + k) % 2))) if big else (lambda i, k: r), n, big)
    rg = np.random.default_rng(int(abs(pts[0][1]) * 997) + 3)
    for wm, a, b in wraps:
        q = path[round(a * (len(path) - 1)) : round(b * (len(path) - 1)) + 1]
        if wm == "foil":
            bump = rg.uniform(1.07, 1.17, (len(q), n))
            K.mat(wm)
            skin(K, q, lambda i, k, bump=bump: r * bump[i, k], n)
        else:
            K.mat(wm)
            skin(K, q, lambda i, k: r * 1.13, n)
            K.mat("tubing")
            for j in range(1, len(q) - 1, max(1, round(0.13 / np.linalg.norm(q[1] - q[0])))):
                d = unit(q[j + 1] - q[j])
                turn(
                    K,
                    [(-0.009, r * 1.12), (-0.009, r * 1.17), (0.009, r * 1.17), (0.009, r * 1.12)],
                    q[j],
                    d,
                    n,
                )
    end = hose_neck if r > 0.08 else hose_end
    R = 0.1 if r > 0.08 else 0.05
    if ends[0]:
        end(K, path[0], path[0] - path[1], k=r / R)
    if ends[1]:
        end(K, path[-1], path[-1] - path[-2], k=r / R)


@part
def hose_end(K):
    """Crimped end of a hose of radius R = 0.05: ribbed ferrule, hexagon, swivel nut. x = out of the hose;
    the hose ends at the origin, the nut's face is at x = 0.1."""
    R = 0.05
    K.mat("tubing")
    prof = [(-0.13, 1.06 * R), (-0.127, 1.24 * R)]
    for i in range(4):
        x = -0.105 + 0.026 * i
        prof += [(x, 1.24 * R), (x + 0.003, 1.15 * R), (x + 0.007, 1.15 * R), (x + 0.010, 1.24 * R)]
    turn(K, [*prof, (0.0, 1.24 * R), (0.006, 1.1 * R), (0.012, 0.9 * R)], n=18)
    K.mat("zinc")
    turn(K, [(0.008, 1.2 * R), (0.012, 1.34 * R), (0.036, 1.34 * R), (0.040, 1.2 * R)], n=6)
    turn(K, [(0.044, 1.35 * R), (0.048, 1.5 * R), (0.092, 1.5 * R), (0.097, 1.36 * R), (0.1, 1.2 * R)], n=6)


@part
def hose_neck(K):
    """End of a large braided hose of radius R = 0.1: band over the braid, smooth collar, neck and bolted
    flange. x = out of the hose, whose end is at the origin; the flange's face is at x = 0.2."""
    R = 0.1
    K.mat("tubing")
    turn(K, [(-0.03, 1.05 * R), (-0.03, 1.14 * R), (0.0, 1.14 * R), (0.0, 1.07 * R)], n=28)
    K.mat("bareplate")
    turn(
        K,
        [(0.0, 1.07 * R), (0.10, 1.07 * R), (0.103, 1.1 * R), (0.111, 1.1 * R), (0.114, 1.06 * R)]
        + [(0.15, 0.94 * R), (0.165, 0.94 * R), (0.165, 1.5 * R), (0.196, 1.5 * R), (0.2, 1.46 * R)],
        n=28,
    )
    K.mat("zinc")
    for i in range(8):
        w = math.pi * (i + 0.5) / 4
        nut(K, (0.165, 1.24 * R * math.cos(w), 1.24 * R * math.sin(w)), -X, 0.026, 0.5)


@part
def hose_clamp(K, n=4, r=0.045):
    """Black split block that holds n hoses of radius r side by side along y, bolted through on top.
    x = along the hoses."""
    p = 2.3 * r
    w = p * n + 0.05
    K.mat("black")
    for s in (-1, 1):
        rbox(K, (0, 0, s * (r * 0.62 + 0.004)), (0.075, w, r * 1.2), 0.008)
    rbox(K, (0, 0, -r * 1.3 - 0.01), (0.05, w + 0.06, 0.02), 0.003)
    K.mat("rubber")
    for i in range(n):
        y = (i - (n - 1) / 2) * p
        turn(K, [(-0.045, r * 1.12), (0.045, r * 1.12)], (0, y, 0), n=16)
    K.mat("zinc")
    for i in range(n + 1):
        nut(K, (0, (i - n / 2) * p, r * 1.22 + 0.004), Z, 0.02, 0.8)


# ---- coupling head


@part
def pusher(K):
    """Pneumatic cylinder that pushes the head off the ship: tie-rod cylinder between two black end blocks,
    long bright pin, open bracket, ports with tubing. x = where the pin points, z = towards the head, whose
    face is at z = 0.27. Origin on the cylinder's axis."""
    K.mat("black")
    rbox(K, (-0.215, 0, 0), (0.035, 0.16, 0.15), 0.02)
    rbox(K, (0.165, 0, 0), (0.09, 0.16, 0.16), 0.02)
    for y in (-1, 1):  # lobes for the tie rods
        for z in (-1, 1):
            turn(K, [(-0.235, 0.024), (-0.195, 0.024)], (0, y * 0.066, z * 0.062), n=12)
            turn(K, [(0.12, 0.026), (0.212, 0.026)], (0, y * 0.066, z * 0.062), n=12)
    turn(K, [(0.2, 0.058), (0.232, 0.058), (0.24, 0.048), (0.24, 0.03)], n=22)
    for y in (-0.076, 0.076):  # bracket: rails with posts and rakes between, so that light falls through
        K.beam((-0.235, y, 0.093), (0.21, y, 0.093), 0.018, 0.034)
        K.beam((-0.15, y, 0.235), (0.2, y, 0.235), 0.018, 0.03)
        K.beam((-0.225, y, 0.095), (-0.14, y, 0.235), 0.018, 0.034)
        K.beam((0.195, y, 0.09), (0.195, y, 0.24), 0.018, 0.034)
        for a, b in ((-0.13, -0.03), (-0.03, 0.07), (0.17, 0.07)):
            K.beam((a, y, 0.1), (b, y, 0.23), 0.014, 0.02)
    rbox(K, (0.02, 0, 0.258), (0.4, 0.21, 0.024), 0.004)
    rbox(K, (0.02, 0, 0.1), (0.05, 0.16, 0.012), 0.002)
    K.mat("castG")
    turn(K, [(-0.2, 0.062), (-0.195, 0.066), (0.115, 0.066), (0.12, 0.062)], n=28)
    K.beam((-0.2, -0.09, -0.02), (0.15, -0.09, 0.075), 0.008, 0.024)
    K.mat("zinc")
    for y in (-1, 1):
        for z in (-1, 1):
            q = (0, y * 0.066, z * 0.062)
            K.tube((-0.2, *q[1:]), (0.13, *q[1:]), 0.007, 8)
            nut(K, (-0.235, *q[1:]), -X, 0.022, 0.5)
            nut(K, (0.212, *q[1:]), X, 0.022, 0.2)
    corner_screws(K, (0.02, 0, 0.246), X * 0.17, Y * 0.09, -Z, 0.022)
    K.mat("tubing")
    turn(K, [(0.2, 0.025), (0.43, 0.025), (0.44, 0.02)], n=18)
    line(K, [(-0.215, 0.08, 0.0), (-0.215, 0.12, 0.0), (-0.215, 0.12, 0.17), (-0.05, 0.12, 0.2)], 0.0055)
    line(K, [(0.15, 0.08, 0.02), (0.15, 0.135, 0.02), (0.15, 0.135, 0.19), (0.0, 0.135, 0.22)], 0.0055)
    K.mat("label")
    plate(K, (-0.04, 0, -0.066), X * 0.03, Y * 0.014, -Z, 0.002)


@part
def port_box(K):
    """One of the head's two boxes of bent plate with its couplings: rolled edges, slots along the sides,
    bolted face, a large and a small coupling with poppets, hexagon stand-offs, slanting guide plate. x = out;
    0.6 wide (y), 0.8 high (z), its back at x = 0."""
    K.mat("black")
    rbox(K, (0.008, 0, 0), (0.03, 0.66, 0.86), 0.006)
    K.mat("bareplate")
    rbox(K, (0.11, 0, 0), (0.2, 0.6, 0.8), 0.028)
    rbox(K, (0.213, 0.0, 0), (0.012, 0.53, 0.72), 0.003)
    for s in (-1, 1):  # folded corners of the plate and a cap at each of them
        rbox(K, (0.19, s * 0.27, 0.37), (0.06, 0.07, 0.07), 0.012)
        rbox(K, (0.19, s * 0.27, -0.37), (0.06, 0.07, 0.07), 0.012)
    K.mat("dark")
    for s in (-1, 1):
        for i in range(6):
            rbox(K, (0.10 + 0.05 * (i % 2), s * 0.3, -0.3 + 0.12 * i), (0.006, 0.004, 0.06), 0.001)
        for i in range(4):
            rbox(K, (0.10, -0.2 + 0.13 * i, s * 0.4), (0.006, 0.06, 0.004), 0.001)
    # couplings
    for y, z, r, n in ((0.07, 0.15, 0.115, 16), (0.11, -0.2, 0.062, 10), (-0.09, -0.24, 0.04, 8)):
        K.mat("tubing")
        turn(
            K,
            [(0.215, 1.5 * r), (0.227, 1.5 * r), (0.23, 1.45 * r), (0.23, 1.12 * r), (0.268, 1.08 * r)]
            + [(0.272, 1.02 * r), (0.272, 0.9 * r), (0.232, 0.86 * r), (0.232, 0.62 * r)]
            + [(0.255, 0.55 * r), (0.262, 0.4 * r), (0.262, 0.12 * r)],
            (0, y, z),
            n=32,
        )
        K.mat("rubber")
        torus(K, (0.27, y, z), X, 0.96 * r, 0.05 * r + 0.002, 28, 6)
        K.mat("zinc")
        screws(K, (0.228, y, z), X, 1.31 * r, n, 0.014 + 0.05 * r)
        turn(K, [(0.262, 0.16 * r), (0.274, 0.16 * r)], (0, y, z), n=6)
    K.mat("zinc")
    for i in range(6):  # rows of small bolts in the face
        for y in (-0.235, 0.245):
            turn(K, [(0.219, 0.009), (0.228, 0.009)], (0, y, -0.32 + 0.128 * i), X, 6)
    for i in range(4):
        for z in (-0.335, 0.335):
            turn(K, [(0.219, 0.009), (0.228, 0.009)], (0, -0.13 + 0.09 * i, z), X, 6)
    for i in range(12):
        turn(K, [(0.219, 0.007), (0.226, 0.007)], (0, -0.2 + 0.045 * (i % 3), 0.27 - 0.05 * (i // 3)), X, 6)
    for y, z, h in ((-0.18, 0.31, 0.09), (0.23, 0.31, 0.07), (0.235, -0.07, 0.10), (0.235, -0.13, 0.12)):
        turn(K, [(0.219, 0.017), (0.219 + h, 0.017)], (0, y, z), n=6)
        nut(K, (0.219 + h, y, z), X, 0.026, 0.7)
    # guide plate: a slanting sheet with a turned lip, on two ribs
    K.mat("bareplate")
    a, b = V(0.22, -0.27, 0.41), V(0.22, -0.16, -0.40)
    o, lip = V(0.13, 0.035, 0), V(0.03, -0.055, 0)
    K.slab([a, b, b + o, a + o], 0.006)
    K.slab([a + o, b + o, b + o + lip, a + o + lip], 0.006)
    K.slab([b, b + V(0, 0.2, -0.03), b + V(0.11, 0.21, -0.05), b + o], 0.006)
    for t in (0.25, 0.6):
        q = a + (b - a) * t
        K.add(
            [q + e for e in (V(0, 0, 0), V(0, -0.05, 0), o * 0.8)]
            + [q + e - Z * 0.006 for e in (V(0, 0, 0), V(0, -0.05, 0), o * 0.8)],
            [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
        )


@part
def knuckle(K):
    """Floating mount at the head's side: a stack of round-ended bare plates that slide between each other
    on an upright pin with black end caps. x = towards the head, which they reach at x = 0.3."""
    K.mat("bareplate")
    for i in range(6):
        z = -0.10 + 0.04 * i
        reach = 0.3 if i % 2 else 0.26
        turn(K, [(z - 0.004, 0.066), (z + 0.004, 0.066)], d=Z, n=24)
        rbox(K, (reach / 2, 0, z), (reach, 0.1, 0.008), 0.002)
    rbox(K, (0.27, 0.052, 0), (0.09, 0.006, 0.24), 0.002)
    K.mat("tubing").tube((0, 0, -0.15), (0, 0, 0.15), 0.022, 16)
    K.mat("black")
    for s in (-1, 1):
        turn(K, [(0.125, 0.05), (0.13, 0.055), (0.155, 0.055), (0.16, 0.05)], d=Z * s, n=8)
    K.mat("zinc")
    for s in (-1, 1):
        nut(K, (0, 0, s * 0.16), Z * s, 0.032, 0.4)
        for x in (0.15, 0.2):
            nut(K, (x, 0.0, s * 0.112), Z * s, 0.018, 0.3)


@part
def eye(K, stem=0.28):
    """Round camera or lamp in a cast housing on a bent tube with couplings. x = where it looks; the tube's
    foot is stem below the housing's axis and 0.16 behind it."""
    K.mat("castG")
    turn(
        K,
        [(-0.10, 0.03), (-0.095, 0.05), (-0.05, 0.056), (-0.05, 0.064), (-0.03, 0.064), (-0.03, 0.058)]
        + [(0.035, 0.058), (0.035, 0.068), (0.07, 0.068), (0.075, 0.062), (0.075, 0.048), (0.06, 0.046)],
        n=26,
    )
    for i in range(10):
        w = 2 * math.pi * i / 10
        q = V(0, math.cos(w), math.sin(w))
        K.beam(q * 0.066 + X * 0.036, q * 0.066 + X * 0.068, 0.012, 0.01, up=q)
    turn(K, [(0.03, 0.022), (0.075, 0.022)], (-0.01, 0, 0), -Z, 12)
    K.mat("glass").tube((0.055, 0, 0), (0.064, 0, 0), 0.047, 24)
    K.mat("zinc")
    turn(K, [(0.075, 0.026), (0.10, 0.026)], (-0.01, 0, 0), -Z, 6)
    K.mat("bareplate")
    bent(
        K,
        [(-0.01, 0, -0.09), (-0.01, 0, -0.15), (-0.16, 0, -stem + 0.02), (-0.16, 0, -stem)],
        0.014,
        0.06,
        10,
    )
    K.mat("zinc")
    turn(K, [(0, 0.026), (0.03, 0.026)], (-0.16, 0, -stem), Z, 6)


@part
def plug(K, m="label"):
    """Round electrical connector with its cap and a cable that leaves in a loop. x = out of the wall."""
    K.mat("zinc")
    turn(K, [(0, 0.036), (0.008, 0.036), (0.008, 0.024), (0.02, 0.024)], n=6)
    K.mat("castG")
    turn(K, [(0.02, 0.028), (0.045, 0.028), (0.045, 0.034), (0.06, 0.034)], n=18)
    K.mat(m)
    turn(K, [(0.06, 0.036), (0.085, 0.036), (0.098, 0.026), (0.102, 0.01)], n=18)
    K.mat("rubber")
    bent(
        K,
        [(0.05, 0, -0.03), (0.05, 0, -0.08), (0.02, 0.05, -0.15), (-0.06, 0.08, -0.12), (-0.09, 0.08, 0)],
        0.008,
        0.05,
        8,
    )


def coupling_head(K, c):
    """The ship's coupling head on its sled, looking along +x of the kit's frame; c = middle of its frame.
    The shut-off lines behind it are drawn by the hoses that come in."""
    c = V(*c)

    def at(x, y, z):
        return c + V(x, y, z)

    # frame: black uprights and rear bars, bare beams across the front with their bolts
    K.mat("black")
    for y in (-0.72, 0.0, 0.72):
        rbox(K, at(-0.02, y, 0), (0.13, 0.11, 0.98), 0.012)
    for z in (-0.33, 0.33):
        rbox(K, at(-0.06, 0, z), (0.09, 1.5, 0.11), 0.01)
    K.mat("bareplate")
    rbox(K, at(0.04, 0.02, -0.52), (0.17, 1.86, 0.15), 0.014)
    rbox(K, at(0.02, -0.12, 0.5), (0.15, 1.42, 0.13), 0.014)
    for y in (-0.36, 0.36):  # plates between the uprights that the hoses are bolted to
        rbox(K, at(-0.09, y, 0), (0.02, 0.61, 0.56), 0.003)
    K.mat("zinc")
    for i in range(12):
        y = -0.82 + 0.15 * i
        nut(K, at(0.127, y, -0.565), X, 0.026, 0.4)
        nut(K, at(0.04 + 0.05 * (-1) ** i, y, -0.596), -Z, 0.022, 0.4)
        if i < 10:
            nut(K, at(0.02 + 0.045 * (-1) ** i, y + 0.05, 0.566), Z, 0.022, 0.4)
    for y in (-0.72, 0.0, 0.72):
        for z in (-0.41, -0.25, 0.25, 0.41):
            nut(K, at(-0.106, y + 0.028 * (1 if z > 0 else -1), z), -X, 0.026, 0.5)
    port_box(K, at(0.06, -0.37, 0.0))
    port_box(K, at(0.06, 0.38, -0.03), z=-Z)
    for z in (-0.22, 0.22):
        knuckle(K, at(0.02, -1.0, z), x=Y, z=Z)
        knuckle(K, at(0.02, 1.0, z), x=-Y, z=Z)
    # four pushers at the corners, their brackets on the frame
    for p, up in (
        ((0.02, -0.52, 0.565 + 0.27), -Z),
        ((-0.02, -0.68, -0.60 - 0.27), Z),
        ((0.02, 0.58, 0.565 + 0.27), -Z),
        ((0.02, 0.72, -0.60 - 0.27), Z),
    ):
        pusher(K, at(*p), z=up)
    for p, x, h in (
        ((0.16, -0.14, 0.72), (1, 0.15, -0.35), 0.28),
        ((0.16, 0.24, 0.72), (1, -0.2, -0.3), 0.28),
    ):
        eye(K, at(*p), x=x, stem=h)
    for i, (y, z) in enumerate(((-0.86, 0.06), (-0.86, -0.06), (0.86, 0.05), (0.86, -0.07))):
        plug(K, at(-0.06, y, z), x=(-1, 0, 0), m="label" if i % 2 else "red")
        K.mat("black")
        rbox(K, at(-0.045, y * 0.97, z), (0.03, 0.12, 0.1), 0.004)
    parts.junction_box(K, at(-0.1, -0.125, 0.62), x=(0, 1, 0), z=(0, 0, 1), k=0.7)
    # small tubes along the back of the frame, clipped to the uprights
    K.mat("tubing")
    for i in range(5):
        z = 0.40 - 0.022 * i
        bent(
            K,
            [
                at(-0.1, -0.62 + 0.02 * i, 0.60),
                at(-0.125, -0.62 + 0.02 * i, z),
                at(-0.125, 0.55 - 0.03 * i, z),
            ]
            + [at(-0.125, 0.55 - 0.03 * i, -0.44), at(-0.05, 0.62, -0.62)],
            0.006,
            0.04,
            8,
            4,
        )
    K.mat("black")
    for y in (-0.4, -0.05, 0.3):
        rbox(K, at(-0.125, y, 0.356), (0.024, 0.03, 0.13), 0.003)


# ---- truss of the arm's end


@part
def truss_node(K, h=0.3):
    """Joint of a post on a chord of the arm's end, seen from outside: gusset with cut corners, hole, bolts
    and its weld seam. The plate lies in x-z with its back at y = 0 and faces -y; z = along the post."""
    K.mat("black")
    v = [(-0.30, -h / 2), (0.30, -h / 2), (0.30, h / 2 - 0.02), (0.15, h / 2 + 0.17), (-0.15, h / 2 + 0.17)]
    v.append((-0.30, h / 2 - 0.02))
    n = len(v)
    K.add(
        [(x, y, z) for y in (-0.016, 0.0) for x, z in v],
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )
    loop = [V(x, -0.002, z) for x, z in v]
    for a, b in zip(loop, [*loop[1:], loop[0]]):
        K.tube(a, b, 0.009, 6)
    K.mat("dark").tube((0, -0.018, 0), (0, -0.01, 0), 0.036, 18)
    K.mat("steelD")
    torus(K, (0, -0.017, 0), Y, 0.038, 0.004, 18, 6)
    K.mat("zinc")
    for x in (-0.23, -0.12, 0.12, 0.23):
        for z in (-h / 2 + 0.05, h / 2 - 0.05):
            nut(K, (x, -0.016, z), -Y, 0.032, 0.5)
    for x in (-0.07, 0.07):
        nut(K, (x, -0.016, h / 2 + 0.11), -Y, 0.032, 0.5)


@part
def deck_bracket(K):
    """White cross beam's end under the deck, on its pad on the chord: two bolts with stacked washers either
    side. Origin on top of the chord, x = along the chord, y = inwards."""
    K.mat("white")
    rbox(K, (0, 0, 0.012), (0.34, 0.2, 0.022), 0.003)
    rbox(K, (0, 0, 0.09), (0.014, 0.2, 0.14), 0.002)
    for x in (-0.05, 0.05):
        rbox(K, (x, 0, 0.16), (0.09, 0.2, 0.012), 0.002)
    K.mat("zinc")
    for x in (-0.12, 0.12):
        turn(K, [(0.022, 0.034), (0.03, 0.034)], (x, 0, 0), Z, 14)
        nut(K, (x, 0, 0.03), Z, 0.042, 0.8)
        nut(K, (x, 0, -0.0), -Z, 0.042, 0.8)


@part
def target(K):
    """White survey target with a red dot, on a small bolted plate. Faces -y."""
    K.mat("label")
    rbox(K, (0, -0.004, 0), (0.13, 0.008, 0.13), 0.002)
    K.mat("red").tube((0, -0.008, 0), (0, -0.011, 0), 0.028, 18)
    K.mat("zinc")
    corner_screws(K, (0, -0.008, 0), X * 0.052, Z * 0.052, -Y, 0.012)


@part
def tube_bank(K, length=1.8, n=12, step=0.05):
    """Bank of n thin tubes one above the other along x from 0 to length, clamped to an upright slotted
    channel at the start; the lower ones are thicker and have unions. z = 0 is the lowest tube."""
    h = step * (n - 1)
    K.mat("castG")
    for y in (0.045,):
        rbox(K, (0.0, y, h / 2), (0.045, 0.006, h + 0.24), 0.001)
        for s in (-1, 1):
            rbox(K, (s * 0.021, y + 0.018, h / 2), (0.004, 0.04, h + 0.24), 0.001)
    K.mat("dark")
    for i in range(int((h + 0.2) / 0.08)):
        rbox(K, (0, 0.0415, -0.09 + 0.08 * i), (0.014, 0.002, 0.035), 0.0005)
    rg = np.random.default_rng(4)
    for i in range(n):
        z = step * i
        r = 0.013 if i < 3 else 0.008
        K.mat("tubing" if i % 4 else "bareplate").tube((0, 0.022, z), (length, 0.022, z), r, 8)
        K.mat("rubber")
        rbox(K, (0, 0.022, z), (0.03, 0.036, step * 0.82), 0.004)
        K.mat("zinc")
        turn(K, [(0, 0.008), (0.007, 0.008)], (0, 0.004, z), -Y, 6)
        if i < 3 or rg.random() < 0.3:
            x = rg.uniform(0.3, length - 0.3)
            turn(
                K,
                [(-0.03, r * 1.7), (-0.008, r * 1.7), (-0.008, r * 2.1), (0.014, r * 2.1)],
                (x, 0.022, z),
                n=6,
            )
            turn(K, [(0.016, r * 1.8), (0.034, r * 1.8), (0.036, r * 1.3)], (x, 0.022, z), n=6)


@part
def cabinet(K, w=0.5, h=0.8, d=0.26, m="castG"):
    """Stainless control cabinet: door with rolled edge, hinges, two quarter-turn locks, label, cable glands
    below with cables. Back at y = 0, door faces -y, origin in the middle."""
    K.mat(m)
    rbox(K, (0, -d / 2, 0), (w, d, h), 0.012)
    rbox(K, (0, -d - 0.008, 0), (w - 0.03, 0.018, h - 0.03), 0.006)
    for s in (-1, 1):
        rbox(K, (s * w * 0.3, -0.01, h / 2 + 0.03), (0.05, 0.012, 0.09), 0.003)
        rbox(K, (s * w * 0.3, -0.01, -h / 2 - 0.03), (0.05, 0.012, 0.09), 0.003)
    K.mat("zinc")
    for z in (-h * 0.33, 0, h * 0.33):
        K.tube((-w / 2 - 0.004, -d - 0.006, z - 0.04), (-w / 2 - 0.004, -d - 0.006, z + 0.04), 0.009, 10)
    for z in (-h * 0.25, h * 0.25):
        turn(K, [(0, 0.016), (0.01, 0.016), (0.012, 0.012)], (w / 2 - 0.045, -d - 0.017, z), -Y, 14)
    K.mat("label")
    plate(K, (0, -d - 0.017, h * 0.36), X * w * 0.2, Z * 0.028, -Y, 0.002)
    plate(K, (-w * 0.2, -d - 0.017, -h * 0.05), X * 0.035, Z * 0.05, -Y, 0.002)
    K.mat("dark")
    plate(K, (0, -d - 0.019, h * 0.36), X * w * 0.15, Z * 0.008, -Y, 0.002)
    K.mat("zinc")
    n = max(3, int(w / 0.12))
    for i in range(n):
        x = (i + 0.5) * w / n - w / 2
        turn(K, [(0, 0.02), (0.014, 0.02), (0.014, 0.016), (0.03, 0.016)], (x, -d / 2, -h / 2), -Z, 6)
    K.mat("rubber")
    for i in range(n):
        x = (i + 0.5) * w / n - w / 2
        bent(
            K,
            [(x, -d / 2, -h / 2 - 0.03), (x, -d / 2, -h / 2 - 0.12), (x * 0.8, 0.0, -h / 2 - 0.24)],
            0.009,
            0.06,
            8,
        )


@part
def rocker(K, R=0.72, w=0.16):
    """Curved black saddle plate the hoses bend over: outer and inner rim with webs between them, so that
    it is pierced by a row of holes. It lies in x-z, the arc's middle at the origin, opening downwards."""
    K.mat("black")
    a = np.radians(np.linspace(20, 160, 21))
    for rr, t in ((R, 0.03), (R - w, 0.03)):
        for p, q in zip(a, a[1:]):
            u, v = V(math.cos(p), 0, math.sin(p)), V(math.cos(q), 0, math.sin(q))
            K.beam(u * rr, v * rr, 0.03, t, up=u + v)
    for p in a[::2]:
        u = V(math.cos(p), 0, math.sin(p))
        K.beam(u * (R - w), u * R, 0.024, 0.05)
    K.mat("zinc")
    for p in a[1::4]:
        u = V(math.cos(p), 0, math.sin(p)) * (R - w / 2)
        for s in (-1, 1):
            nut(K, u + Y * 0.012 * s, Y * s, 0.028, 0.3)


# ---- root of the arm


@part
def swing_ram(K, length=4.3):
    """Cylinder that swings the ship's arm: barrel with bolted ends and six clamps that hold a tube along its
    top, folded bellows over the rod, fork ends with pins. x from the pin at the tower (0) to the arm's."""
    K.mat("black")
    turn(
        K,
        [(0.24, 0.2), (0.24, 0.37), (0.245, 0.38), (0.315, 0.38), (0.32, 0.37), (0.32, 0.33), (2.38, 0.33)]
        + [(2.38, 0.38), (2.385, 0.39), (2.455, 0.39), (2.46, 0.38), (2.46, 0.2)],
        n=40,
    )
    for y in (-0.13, 0.13):  # fork at the tower
        rbox(K, (0.1, y, 0), (0.36, 0.07, 0.34), 0.03)
    turn(K, [(0.2, 0.24), (0.245, 0.27)], n=28)
    end = length - 0.62
    folds = 17
    path = [V(2.46 + (end - 2.46) * i / (2 * folds), 0, 0) for i in range(2 * folds + 1)]
    K.mat("dark")
    skin(K, path, lambda i, k: 0.245 * (1 + 0.05 * ((k + i // 2) % 2)) if i % 2 else 0.17, 18)
    K.mat("bareplate")
    turn(K, [(end - 0.05, 0.12), (end - 0.05, 0.2), (end + 0.03, 0.2), (end + 0.04, 0.12)], n=24)
    for u in (0.5, 0.83, 1.16, 1.49, 1.82, 2.15):
        turn(K, [(-0.035, 0.332), (-0.035, 0.352), (0.035, 0.352), (0.035, 0.332)], (u, 0, 0), n=40)
        for s in (-1, 1):
            rbox(K, (u, s * 0.022, 0.39), (0.07, 0.014, 0.09), 0.003)
            rbox(K, (u, s * 0.022, -0.385), (0.07, 0.014, 0.07), 0.003)
        rbox(K, (u, 0, 0.435), (0.05, 0.1, 0.012), 0.002)
        torus(K, (u, 0, 0.462), X, 0.028, 0.006, 16, 6)
    bent(K, [(0.36, 0, 0.32), (0.36, 0, 0.462), (2.3, 0, 0.462), (2.3, 0, 0.32)], 0.022, 0.08, 12)
    K.mat("tubing")
    turn(K, [(end, 0.105), (length - 0.24, 0.105)], n=24)
    K.mat("zinc")
    screws(K, (0.24, 0, 0), -X, 0.315, 18, 0.036)
    screws(K, (2.46, 0, 0), X, 0.325, 20, 0.036)
    for u in (0.5, 0.83, 1.16, 1.49, 1.82, 2.15):
        for z in (0.385, -0.39):
            for s in (-1, 1):
                nut(K, (u, s * 0.029, z), Y * s, 0.028, 0.5)
    K.mat("black")
    turn(K, [(length - 0.3, 0.15), (length - 0.28, 0.17), (length - 0.2, 0.17), (length - 0.15, 0.12)], n=20)
    rbox(K, (length - 0.06, 0, 0), (0.34, 0.2, 0.3), 0.05)
    for x in (0.0, length):  # pins with keeper plates
        K.mat("tubing").tube((x, 0, -0.27), (x, 0, 0.27), 0.075, 20)
        K.mat("zinc")
        for s in (-1, 1):
            rbox(K, (x + 0.05, 0, s * 0.255), (0.16, 0.05, 0.014), 0.003)
            nut(K, (x + 0.105, 0, s * 0.262), Z * s, 0.028, 0.4)


@part
def pipe_fork(K):
    """Bracket that holds an upright pipe of radius R = 0.2 off the arm's tubes: two pale plates with cut
    corners, ribs between, a bolted band round the pipe. z = along the pipe, x = towards the arm."""
    R = 0.2
    K.mat("white")
    v = [(-0.33, -0.2), (-0.2, -0.42), (0.72, -0.42), (0.72, -0.28), (0.3, -0.24), (0.3, 0.24), (0.72, 0.28)]
    v += [(0.72, 0.42), (-0.2, 0.42), (-0.33, 0.2)]
    n = len(v)
    for z in (-0.07, 0.05):
        K.add(
            [(x, y, h) for h in (z, z + 0.02) for x, y in v],
            [*((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))]
            + [(0, 1, 8, 9), (1, 4, 5, 8), (1, 2, 3, 4), (5, 6, 7, 8)]
            + [(n, n + 9, n + 8, n + 1), (n + 1, n + 8, n + 5, n + 4), (n + 1, n + 4, n + 3, n + 2)]
            + [(n + 5, n + 8, n + 7, n + 6)],
        )
    for y in (-0.36, 0.36):
        for x in (-0.1, 0.2, 0.55):
            rbox(K, (x, y, 0), (0.014, 0.1, 0.12), 0.002)
    K.mat("bareplate")
    for z in (-0.12, 0.12):
        turn(
            K,
            [(-0.025, R + 0.003), (-0.025, R + 0.02), (0.025, R + 0.02), (0.025, R + 0.003)],
            (0, 0, z),
            Z,
            30,
        )
        for s in (-1, 1):
            rbox(K, (-0.01, s * (R + 0.045), z), (0.05, 0.07, 0.05), 0.004)
    K.mat("zinc")
    for z in (-0.12, 0.12):
        for s in (-1, 1):
            nut(K, (-0.036, s * (R + 0.05), z), -X, 0.03, 0.6)
    for y in (-0.35, 0.35):
        for x in (0.05, 0.4, 0.65):
            nut(K, (x, y, 0.07), Z, 0.03, 0.4)
