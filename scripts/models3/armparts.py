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


# ---- cylinders that swing the catch arms
#
# Shapes from ground-level photos of 2026: a black head with a fork and an upright pin, a white eight-sided
# cover of screwed plates with round hatches, a black barrel with bolted flanges, a thick bright rod, hard
# tubes to the head's lower box and hose loops in red and grey. Sizes are judged against a mechanic beside it.


def ear(a, eye, end, w):
    """Outline of a plate with a round eye of radius eye at the origin, 2 w wide at x = end."""
    t = np.linspace(a, 2 * math.pi - a, 15)
    return [(eye * math.cos(q), eye * math.sin(q)) for q in t] + [(end, -w), (end, w)]


@part
def catch_head(K):
    """Root of the cylinder that swings a catch arm. Origin on its upright pin, x = towards the arm; the
    barrel starts at x = 1.85. The machinery under the white cover is not seen in any photo."""
    K.mat("black")
    for s in (-1, 1):  # fork
        K.prism(ear(0.9, 0.25, 0.36, 0.27), s * 0.25 - 0.055, s * 0.25 + 0.055)
    prof = [(0.30, 0.1), (0.30, 0.36), (0.37, 0.36), (0.37, 0.31), (0.42, 0.31), (0.42, 0.42), (0.49, 0.42)]
    turn(K, [*prof, (0.49, 0.36), (0.56, 0.36), (0.60, 0.46), (0.62, 0.46)], n=32)
    turn(K, [(0.62, 0.70), (0.64, 0.73), (0.95, 0.73)], n=8)
    for i in range(8):  # round housings on the back of the head
        w = math.pi * (i + 0.5) / 4
        o = V(0, math.cos(w) * 0.56, math.sin(w) * 0.56)
        turn(K, [(0.62, 0.085), (0.56, 0.085), (0.55, 0.075), (0.55, 0.045), (0.53, 0.04)], o, X, 14)
    K.mat("zinc")
    screws(K, (0.42, 0, 0), -X, 0.385, 20, 0.034)
    for i in range(8):
        w = math.pi * (i + 0.5) / 4
        screws(K, (0.62, math.cos(w) * 0.56, math.sin(w) * 0.56), -X, 0.105, 4, 0.02)
    # pin with a stacked washer, a keeper plate and its screws at either end
    K.mat("bareplate").tube((0, 0, -0.42), (0, 0, 0.42), 0.12, 20)
    for s in (-1, 1):
        turn(K, [(0.305, 0.18), (0.36, 0.18), (0.365, 0.165), (0.41, 0.165), (0.42, 0.15)], d=Z * s, n=20)
        K.mat("zinc")
        screws(K, (0, 0, s * 0.42), Z * s, 0.085, 6, 0.03)
        K.mat("bareplate")
    # white cover: eight sides, each a screwed plate with a round hatch, and a cone of plates to the barrel
    r, half = 0.79, 0.79 * math.tan(math.pi / 8)
    K.mat("white")
    turn8(K, [(0.95, 0.6), (0.95, r), (1.60, r), (1.86, 0.53), (1.86, 0.4)])
    for i in range(8):
        w = math.pi * i / 4
        d, u = V(0, math.cos(w), math.sin(w)), V(0, -math.sin(w), math.cos(w))
        c = X * 1.275 + d * r
        K.mat("white")
        plate(K, c, X * 0.305, u * (half - 0.025), d, 0.012)
        turn(K, [(0.012, 0.2), (0.02, 0.2), (0.024, 0.19)], c, d, 24)
        bent(K, [c + X * 0.09 + d * q for q in (0.02, 0.07)] + [c - X * 0.09 + d * 0.07], 0.009, 0.02, 6)
        K.tube(c - X * 0.09 + d * 0.07, c - X * 0.09 + d * 0.02, 0.009, 6)
        K.mat("dark")
        turn(K, [(0.012, 0.035), (0.016, 0.035)], c + X * 0.2 + u * half * 0.55, d, 12)
        K.mat("zinc")
        screws(K, c + d * 0.02, d, 0.175, 6, 0.018)
        for e in (-1, 1):
            for a in (-0.27, 0, 0.27):
                turn(K, [(0.012, 0.016), (0.024, 0.016)], c + X * a + u * e * (half - 0.06), d, 6)
            turn(K, [(0, 0.016), (0.012, 0.016)], X * 1.72 + d * 0.672 + u * e * 0.17, d + X, 6)
    # box under the cover where the hydraulic lines go in
    K.mat("white")
    q = [(0.97, -0.72), (1.58, -0.72), (1.40, -1.06), (0.97, -1.06)]
    v = [V(x, y, z) for y in (-0.5, 0.12) for x, z in q]
    K.hexa([v[3], v[2], v[6], v[7], v[0], v[1], v[5], v[4]])
    K.mat("zinc")
    for x in (1.04, 1.2, 1.34):
        for z in (-0.84, -1.01):
            for y, d in ((-0.5, -Y), (0.12, Y)):
                turn(K, [(0, 0.016), (0.012, 0.016)], (x, y, z), d, 6)
    # hard lines from the box back to a bulkhead with unions
    for i in range(4):
        y = -0.42 + 0.145 * i
        K.mat("tubing")
        bent(K, [(0.97, y, -0.93), (0.6, y, -0.93), (0.28, y, -0.74), (-0.1, y, -0.74)], 0.03, 0.14, 10, 4)
        turn(K, [(0, 0.05), (0.05, 0.05)], (0.97, y, -0.93), -X, 6)
        for x in (0.16, 0.0):
            turn(K, [(-0.045, 0.045), (-0.005, 0.05), (0.005, 0.05), (0.045, 0.045)], (x, y, -0.74), X, 6)
    K.mat("black")
    rbox(K, (0.08, -0.2, -0.74), (0.03, 0.68, 0.16), 0.004)
    for y in (-0.5, 0.1):
        K.beam((0.08, y, -0.7), (0.62, y, -0.5), 0.05, 0.012)


def turn8(K, prof):
    """Eight-sided body about x with flat top and sides. prof: (x, distance of its flats from the axis)."""
    k = 1 / math.cos(math.pi / 8)
    v = [
        (x, r * k * math.cos(math.pi * (i + 0.5) / 4), r * k * math.sin(math.pi * (i + 0.5) / 4))
        for x, r in prof
        for i in range(8)
    ]
    f = [
        (j * 8 + i, j * 8 + (i + 1) % 8, j * 8 + 8 + (i + 1) % 8, j * 8 + 8 + i)
        for j in range(len(prof) - 1)
        for i in range(8)
    ]
    K.add(v, [*f, tuple(range(8)), tuple(8 * len(prof) - 8 + i for i in range(8))])


@part
def catch_barrel(K):
    """Barrel of the same cylinder from x = 1.85 to its gland at x = 4.45: flanged tube with weld rings,
    short fins below, bleed ports with a hard line between them, name plate."""
    R = 0.34
    K.mat("black")
    prof = [(1.80, 0.3), (1.80, 0.47), (1.87, 0.47), (1.875, 0.46), (1.875, 0.45), (1.94, 0.45), (1.95, 0.44)]
    prof += [(1.95, 0.37), (2.0, R), (2.7, R), (2.705, R + 0.008), (2.725, R + 0.008), (2.73, R), (3.86, R)]
    prof += [(3.92, 0.37), (3.92, 0.475), (3.93, 0.485), (4.02, 0.485), (4.02, 0.47), (4.03, 0.47)]
    prof += [(4.03, 0.485), (4.11, 0.485), (4.12, 0.475), (4.12, 0.40), (4.36, 0.40), (4.38, 0.385)]
    turn(K, [*prof, (4.45, 0.385), (4.46, 0.37), (4.46, 0.28)], n=40)
    for x in (2.95, 3.15, 3.35, 3.55, 3.75):
        rbox(K, (x, 0, -R - 0.05), (0.016, 0.2, 0.14), 0.002)
    for x in (2.12, 3.78):  # ports
        rbox(K, (x, -0.12, R + 0.015), (0.13, 0.13, 0.09), 0.008)
    K.mat("zinc")
    for x, d, r, n in (
        (1.80, -X, 0.43, 20),
        (1.945, X, 0.41, 20),
        (3.92, -X, 0.43, 28),
        (4.12, X, 0.443, 28),
    ):
        screws(K, (x, 0, 0), d, r, n, 0.038)
    screws(K, (4.46, 0, 0), X, 0.33, 14, 0.026)
    for x in (2.12, 3.78):
        corner_screws(K, (x, -0.12, R + 0.06), X * 0.045, Y * 0.045, Z, 0.018)
    K.mat("tubing")
    line(K, [(2.12, -0.12, 0.4), (2.12, -0.12, 0.47), (3.78, -0.12, 0.47), (3.78, -0.12, 0.4)], 0.016)
    K.mat("zinc")
    for x in (2.55, 2.95, 3.35):  # clips on small posts
        K.beam((x, -0.12, R - 0.02), (x, -0.12, 0.445), 0.03, 0.03)
        rbox(K, (x, -0.12, 0.47), (0.04, 0.07, 0.045), 0.005)
    K.mat("label")
    w = math.radians(-155)
    for a in (-1, 1):
        d = V(0, math.cos(w) * -a, math.sin(-w))
        plate(K, X * 2.4 + d * (R - 0.001), X * 0.11, V(0, d[2], -d[1]) * 0.06, d, 0.004)


@part
def catch_rod(K, length=6.4):
    """Bright rod of the same cylinder from the gland at x = 4.4 to its upright pin at x = length: wiper
    ring, end collar with bolts, fork, pin with keeper plates."""
    K.mat("rubber")
    turn(K, [(4.45, 0.33), (4.47, 0.33), (4.50, 0.29), (4.50, 0.27)], n=32)
    K.mat("tubing")
    turn(K, [(4.4, 0.27), (length - 0.5, 0.27)], n=40)
    K.mat("black")
    prof = [(length - 0.54, 0.25), (length - 0.54, 0.36), (length - 0.53, 0.37), (length - 0.45, 0.37)]
    turn(K, [*prof, (length - 0.44, 0.36), (length - 0.44, 0.3), (length - 0.32, 0.25)], n=32)
    for s in (-1, 1):
        v = [(length - x, y) for x, y in ear(0.9, 0.2, 0.36, 0.24)]
        K.prism(v[::-1], s * 0.2 - 0.05, s * 0.2 + 0.05)
    K.mat("zinc")
    screws(K, (length - 0.54, 0, 0), -X, 0.32, 16, 0.032)
    K.mat("bareplate").tube((length, 0, -0.35), (length, 0, 0.35), 0.1, 18)
    for s in (-1, 1):
        turn(K, [(0.25, 0.15), (0.30, 0.15), (0.31, 0.135)], (length, 0, 0), Z * s, 18)
        K.mat("zinc")
        screws(K, (length, 0, s * 0.35), Z * s, 0.065, 4, 0.03)
        K.mat("bareplate")


@part
def pin_lug(K, reach=1.15):
    """Lug between the ears of a fork: thick plate round the pin at the origin, two stiffening plates and a
    foot welded to the post or tube whose axis is at x = reach."""
    K.mat("black")
    K.prism(ear(0.8, 0.24, reach - 0.1, 0.36), -0.13, 0.13)
    for z in (-0.16, 0.16):
        turn(K, [(-0.03, 0.17), (0.03, 0.17)], (0, 0, z), Z, 20)
    if reach > 0.8:
        for s in (-1, 1):
            v = [V(0.36, s * 0.17, 0.12), V(reach, s * 0.17, 0.12), V(reach, s * 0.17, 0.55)]
            for k in (1, -1):
                p = [V(q[0], q[1], q[2] * k) for q in v]
                o = Y * 0.018
                K.add(
                    [*(q - o for q in p), *(q + o for q in p)],
                    [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
                )


@part
def post_manifold(K):
    """Hydraulic block on the post beside a cylinder's root: ported block, two valves with coils, gauge
    port, bolted back plate. Back at y = 0, faces -y; the hoses come in at the bottom, x = -0.24 to 0.24,
    y = -0.2, z = -0.16. What it looks like is a guess: photos show only where the hoses go."""
    K.mat("black")
    rbox(K, (0, -0.02, 0), (0.76, 0.04, 0.5), 0.004)
    K.mat("castG")
    rbox(K, (0, -0.15, 0), (0.62, 0.22, 0.22), 0.01)
    K.mat("zinc")
    corner_screws(K, (0, -0.04, 0), X * 0.33, Z * 0.2, -Y, 0.036)
    corner_screws(K, (0, -0.26, 0), X * 0.27, Z * 0.08, -Y, 0.024)
    for i in range(5):
        x = -0.24 + 0.12 * i
        turn(K, [(0.105, 0.045), (0.16, 0.045), (0.165, 0.04)], (x, -0.2, 0), -Z, 6)
    for x in (-0.15, 0.13):
        K.mat("tubing")
        rbox(K, (x, -0.31, 0.0), (0.09, 0.1, 0.1), 0.008)
        K.mat("dark")
        turn(K, [(0.1, 0.045), (0.105, 0.05), (0.21, 0.05), (0.215, 0.042)], (x - 0.05, -0.31, 0), X, 14)
        rbox(K, (x + 0.09, -0.31, 0.065), (0.05, 0.05, 0.04), 0.006)
    K.mat("tubing")
    for i in range(4):  # hard lines on down the post, behind the hoses
        line(K, [(-0.21 + 0.14 * i, -0.07, -0.1), (-0.21 + 0.14 * i, -0.07, -0.42)], 0.018)


@part
def post_lines(K, length=2.6):
    """Four hard lines up a post with two clamps, a stretch that is repeated. The post's skin is at y = 0,
    the lines run along z from 0 to length at y = -0.07."""
    K.mat("tubing")
    for i in range(4):
        K.tube((-0.21 + 0.14 * i, -0.07, 0), (-0.21 + 0.14 * i, -0.07, length), 0.018, 10)
        turn(K, [(0, 0.032), (0.05, 0.032)], (-0.21 + 0.14 * i, -0.07, 0.4 + 0.12 * (i % 2)), Z, 6)
    for z in (length * 0.25, length * 0.75):
        K.mat("black")
        rbox(K, (0, -0.005, z), (0.6, 0.05, 0.07), 0.003)
        K.mat("rubber")
        for i in range(4):
            rbox(K, (-0.21 + 0.14 * i, -0.07, z), (0.075, 0.075, 0.05), 0.006)
        K.mat("zinc")
        rbox(K, (0, -0.112, z), (0.56, 0.008, 0.045), 0.002)
        for x in (-0.14, 0, 0.14):
            nut(K, (x, -0.116, z), -Y, 0.024, 0.4)


# ---- tubes, hinge and rail of the catch arms


@part
def tongue_sleeve(K, tongues=4):
    """Doubler welded round a tube of radius 0.36: half shells whose ends are cut into round tongues, with
    the weld bead that follows them (ground-level photos of 2026). x = along the tube, middle at 0."""
    R, t, n = 0.36, 0.012, 14 * tongues
    v, f = [], []
    edge = []
    for i in range(n):
        w = 2 * math.pi * i / n
        c = math.cos(tongues * w)
        e = 0.62 + 0.17 * math.copysign(abs(c) ** 0.45, c)
        edge.append(e)
        for x, r in ((-e, R - 0.004), (-e, R + t), (e, R + t), (e, R - 0.004)):
            v.append((x, r * math.cos(w), r * math.sin(w)))
    for i in range(n):
        j = (i + 1) % n
        f += [(4 * i + k, 4 * i + k + 1, 4 * j + k + 1, 4 * j + k) for k in range(3)]
    K.mat("black").add(v, f)
    for s in (-1, 1):  # bead: three-sided, along the cut edge
        v, f = [], []
        for i in range(n):
            w = 2 * math.pi * i / n
            q = V(0, math.cos(w), math.sin(w))
            for x, r in (
                (edge[i] - 0.012, R + t + 0.008),
                (edge[i] + 0.016, R + t),
                (edge[i] + 0.022, R - 0.003),
            ):
                v.append(X * x * s + q * r)
        for i in range(n):
            j = (i + 1) % n
            f += [(3 * i + k, 3 * i + k + 1, 3 * j + k + 1, 3 * j + k) for k in range(2)]
        K.add(v, f)
    for y in (-1, 1):  # seams between the half shells
        K.beam((-0.44, y * (R + t), 0), (0.44, y * (R + t), 0), 0.026, 0.014, up=Y)


@part
def ring_weld(K):
    """Girth weld of a tube of radius 0.36."""
    K.mat("black")
    turn(K, [(-0.02, 0.358), (-0.008, 0.369), (0.008, 0.369), (0.02, 0.358)], n=28)


@part
def post_bearing(K):
    """Bearing block round the hinge post (radius 0.45, axis z): split housing with bolted ears, seal rings,
    bolted cover rings above and below, grease nipples with a common line."""
    K.mat("black")
    prof = [(-0.36, 0.44), (-0.36, 0.50), (-0.33, 0.52), (-0.29, 0.52), (-0.29, 0.66), (-0.28, 0.67)]
    prof += [(-0.21, 0.67), (-0.21, 0.61), (-0.18, 0.60), (0.18, 0.60), (0.21, 0.61), (0.21, 0.67)]
    turn(
        K,
        [*prof, (0.28, 0.67), (0.29, 0.66), (0.29, 0.52), (0.33, 0.52), (0.36, 0.5), (0.36, 0.44)],
        d=Z,
        n=36,
    )
    for s in (-1, 1):
        for e in (-1, 1):
            rbox(K, (s * 0.69, e * 0.045, 0), (0.22, 0.07, 0.38), 0.01)
    for i in range(12):
        w = 2 * math.pi * (i + 0.5) / 12
        q = V(math.cos(w), math.sin(w), 0)
        if abs(q[1]) > 0.3:
            K.beam(q * 0.59 - Z * 0.2, q * 0.59 + Z * 0.2, 0.024, 0.11, up=q)
    K.mat("rubber")
    for s in (-1, 1):
        turn(K, [(0.33, 0.47), (0.35, 0.485), (0.37, 0.47)], d=Z * s, n=28)
    K.mat("zinc")
    for s in (-1, 1):
        screws(K, (0, 0, s * 0.29), Z * s, 0.59, 20, 0.05)
        for z in (-0.12, 0, 0.12):
            for e in (-1, 1):
                nut(K, (s * 0.75, e * 0.08, z), Y * e, 0.05, 0.5)
    K.mat("tubing")
    ring = [(0.64 * math.cos(w), 0.64 * math.sin(w), 0.03) for w in np.linspace(0.5, 2.6, 13)]
    bent(K, ring, 0.008, 0.02, 6, 1)
    for w in (0.55, 1.05, 1.57, 2.1, 2.55):
        q = V(math.cos(w), math.sin(w), 0)
        turn(K, [(0.6, 0.016), (0.655, 0.016), (0.66, 0.01), (0.675, 0.01)], (0, 0, 0.03), q, 6)


@part
def root_plate(K):
    """Hinge ear of an arm: plate with an eye on the post (radius 0.45, axis z) that spreads over the two root
    tubes 42 degrees apart, its rim plate, hole and bolts. Middle plane at z = 0, x = halfway between the
    tubes. The holes and bolts are a guess."""
    w = math.radians(21)
    eye, reach = 0.76, 2.7
    q = np.linspace(w + 1.35, 2 * math.pi - w - 1.35, 15)
    v = [(eye * math.cos(a), eye * math.sin(a)) for a in q]
    e, u = V(math.cos(w), -math.sin(w), 0), V(math.sin(w), math.cos(w), 0)
    far = [e * reach - u * 0.30, e * (reach + 0.12), e * reach + u * 0.3, e * (reach - 0.7) + u * 0.38]
    v += [(p[0], p[1]) for p in far] + [(p[0], -p[1]) for p in far[::-1]]
    K.mat("black").prism(v, -0.03, 0.03)
    turn(K, [(-0.07, 0.66), (-0.06, 0.68), (0.06, 0.68), (0.07, 0.66)], d=Z, n=32)
    K.mat("dark").tube((1.32, 0, -0.033), (1.32, 0, 0.033), 0.17, 20)
    K.mat("black")
    torus(K, (1.32, 0, 0), Z, 0.18, 0.04, 20, 6)
    K.mat("zinc")
    for s in (-1, 1):
        screws(K, (0, 0, s * 0.07), Z * s, 0.575, 16, 0.05)
        for i in range(5):
            for k in (-1, 1):
                p = V(1, 1, 0) * e * (1.45 + 0.27 * i) + u * 0.21 * k
                p = V(p[0], p[1] * s, s * 0.03)
                turn(K, [(0, 0.032), (0.026, 0.032), (0.03, 0.026)], p, Z * s, 6)
                turn(K, [(0, 0.032), (0.026, 0.032), (0.03, 0.026)], V(p[0], -p[1], p[2]), Z * s, 6)


@part
def bogie(K):
    """Pair of steel wheels of the carriage, one above the other, that run on a rail of the tower: rocker of
    two plates with cut-outs, wheels with treads, axles with keeper plates, wiper brush. The rail is in the
    plane x = 0.30 (wheels touch it), z = up, y = along the axles. The rocker is a guess."""
    for z in (-0.36, 0.36):
        K.mat("bareplate")
        prof = [(-0.13, 0.12), (-0.13, 0.27), (-0.11, 0.30), (0.11, 0.30), (0.13, 0.27), (0.13, 0.12)]
        turn(K, prof, (0, 0, z), Y, 28)
        K.mat("black")
        turn(K, [(-0.24, 0.085), (0.24, 0.085)], (0, 0, z), Y, 14)
        for s in (-1, 1):
            turn(K, [(0.135, 0.13), (0.15, 0.13)], (0, 0, z), Y * s, 18)
        K.mat("zinc")
        for s in (-1, 1):
            rbox(K, (-0.06, s * 0.235, z), (0.05, 0.012, 0.2), 0.003)
            for e in (-0.075, 0.075):
                nut(K, (-0.06, s * 0.241, z + e), Y * s, 0.028, 0.3)
    K.mat("black")
    out = [(0.12, -0.56), (0.14, 0.56), (-0.14, 0.56), (-0.44, 0.2), (-0.44, -0.2), (-0.14, -0.56)]
    for s in (-1, 1):
        a, b = sorted((s * 0.165, s * 0.205))
        n = len(out)
        K.add(
            [(x, y, z) for y in (a, b) for x, z in out],
            [
                *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
                tuple(range(n)),
                tuple(range(n, 2 * n)),
            ],
        )
    K.tube((-0.32, -0.26, 0), (-0.32, 0.26, 0), 0.1, 18)
    rbox(K, (-0.12, 0, 0), (0.1, 0.36, 0.1), 0.008)
    K.mat("bareplate")
    for s in (-1, 1):
        turn(K, [(0.26, 0.075), (0.285, 0.075), (0.29, 0.065)], (-0.32, 0, 0), Y * s, 16)
        K.mat("zinc")
        screws(K, (-0.32, s * 0.29, 0), Y * s, 0.045, 4, 0.02)
        K.mat("bareplate")
    K.mat("rubber")
    for s in (-1, 1):
        rbox(K, (0.2, 0, s * 0.68), (0.16, 0.24, 0.05), 0.006)
    K.mat("black")
    for s in (-1, 1):
        K.beam((0.13, 0.17, s * 0.68), (0.04, 0.17, s * 0.5), 0.05, 0.02)
        K.beam((0.13, -0.17, s * 0.68), (0.04, -0.17, s * 0.5), 0.05, 0.02)
        rbox(K, (0.13, 0, s * 0.68), (0.03, 0.38, 0.07), 0.004)


@part
def rail_unit(K):
    """1.5 m of the rail a vehicle is caught on: box girder with stiffeners and round holes, bearing strip
    with sunk screws on top, two rubber bumpers on the side of the vehicle (-y), bolted splice at x = 0.75.
    Origin in its middle, x = along it, top at z = 0.485. Bumpers and holes are a guess."""
    K.mat("black")
    rbox(K, (0, 0, 0), (1.496, 0.34, 0.9), 0.004)
    for z in (-0.455, 0.44):
        rbox(K, (0, 0, z), (1.498, 0.48, 0.04), 0.005)
    for s in (-1, 1):
        for x in (-0.5, 0, 0.5):
            rbox(K, (x, s * 0.2, -0.008), (0.022, 0.07, 0.86), 0.002)
        for x in (-0.25, 0.25):
            torus(K, (x, s * 0.17, -0.16), Y, 0.125, 0.014, 20, 6)
        rbox(K, (0.75, s * 0.18, -0.02), (0.4, 0.024, 0.66), 0.003)
        rbox(K, (0.75, s * 0.1, -0.485), (0.4, 0.17, 0.022), 0.003)
    K.mat("dark")
    for s in (-1, 1):
        for x in (-0.25, 0.25):
            K.tube((x, s * 0.168, -0.16), (x, s * 0.173, -0.16), 0.12, 20)
    K.mat("zinc")
    for s in (-1, 1):
        for x in (0.6, 0.68, 0.82, 0.9):
            for z in (-0.29, -0.17, -0.05, 0.07, 0.19):
                turn(K, [(0, 0.026), (0.02, 0.026), (0.024, 0.02)], (x, s * 0.192, z), Y * s, 6)
            turn(K, [(0, 0.026), (0.02, 0.026), (0.024, 0.02)], (x, s * 0.1, -0.496), -Z, 6)
    K.mat("steelD")
    rbox(K, (0, 0, 0.472), (1.494, 0.36, 0.026), 0.006)
    K.mat("dark")
    for i in range(6):
        for s in (-1, 1):
            K.tube((-0.625 + 0.25 * i, s * 0.14, 0.484), (-0.625 + 0.25 * i, s * 0.14, 0.4865), 0.018, 8)
    for x in (-0.25, 0.25):
        K.mat("bareplate")
        rbox(K, (x, -0.21, 0.2), (0.42, 0.09, 0.2), 0.004)
        K.mat("rubber")
        rbox(K, (x, -0.29, 0.2), (0.38, 0.1, 0.15), 0.03)
        K.mat("zinc")
        corner_screws(K, (x, -0.255, 0.2), X * 0.195, Z * 0.085, -Y, 0.022)


@part
def rail_damper(K):
    """Shock absorber between an arm's chord and the rail, x from pin to pin (1.2 m): barrel with gas bottle,
    bright rod, rubber gaiter, eyes with pins along y. That the rail has such dampers is known, their form
    and number are a guess."""
    K.mat("steelD")
    turn(K, [(0.1, 0.05), (0.1, 0.09), (0.12, 0.1), (0.17, 0.1), (0.17, 0.085), (0.66, 0.085)], n=22)
    turn(K, [(0.66, 0.085), (0.66, 0.1), (0.72, 0.1), (0.73, 0.09), (0.73, 0.04)], n=22)
    K.mat("tubing")
    turn(K, [(0.73, 0.038), (1.12, 0.038)], n=16)
    turn(K, [(0.2, 0.02), (0.21, 0.04), (0.23, 0.045), (0.56, 0.045), (0.59, 0.03)], (0, 0, -0.14), n=14)
    K.mat("rubber")
    prof = [(0.74 + 0.018 * i, 0.075 if i % 2 else 0.055) for i in range(16)]
    turn(K, prof, n=16)
    K.mat("black")
    for x in (0.0, 1.2):
        turn(K, [(-0.05, 0.075), (0.05, 0.075)], (x, 0, 0), Y, 18)
        for s in (-1, 1):
            rbox(K, (x, s * 0.075, 0), (0.17, 0.03, 0.19), 0.02)
    K.tube((0.05, 0, 0), (0.12, 0, 0), 0.055, 14)
    K.tube((1.03, 0, 0), (1.15, 0, 0), 0.05, 14)
    for x in (0.28, 0.5):
        rbox(K, (x, 0, -0.09), (0.035, 0.06, 0.07), 0.004)
    K.mat("zinc")
    for x in (0.0, 1.2):
        for s in (-1, 1):
            nut(K, (x, s * 0.09, 0), Y * s, 0.06, 0.4)
    screws(K, (0.72, 0, 0), X, 0.075, 8, 0.016)


@part
def tip_ram(K, length=2.3):
    """Cylinder on top of an arm's end that moves the end piece of the rail: barrel between square heads
    held by eight tie rods, ports, two saddles, a hose loop. x from its back, z = up. The tie rods and what
    it drives are a guess; its size and place are from aerial photos of December 2026."""
    K.mat("black")
    turn(K, [(0.12, 0.27), (length - 0.16, 0.27)], n=32)
    turn(K, [(0.0, 0.2), (0.0, 0.33), (0.01, 0.34), (0.11, 0.34), (0.12, 0.33), (0.12, 0.27)], n=32)
    a, b = length - 0.18, length
    turn(K, [(a, 0.27), (a, 0.34), (a + 0.01, 0.35), (b - 0.01, 0.35), (b, 0.34), (b, 0.15)], n=32)
    for x in (0.7, 1.5):
        turn(K, [(x - 0.04, 0.27), (x - 0.04, 0.29), (x + 0.04, 0.29), (x + 0.04, 0.27)], n=32)
        rbox(K, (x, 0, -0.36), (0.16, 0.5, 0.2), 0.01)
    K.mat("steelD")
    for i in range(8):
        w = math.pi * (i + 0.5) / 4
        q = V(0, math.cos(w), math.sin(w)) * 0.305
        K.tube(q + X * 0.1, q + X * (length - 0.16), 0.014, 8)
    K.mat("zinc")
    screws(K, (0, 0, 0), -X, 0.305, 8, 0.05)
    screws(K, (length, 0, 0), X, 0.305, 8, 0.05)
    for x in (0.7, 1.5):
        for y in (-0.21, 0.21):
            nut(K, (x, y, -0.27), Z, 0.04, 0.5)
    for x in (0.28, length - 0.34):
        K.mat("castG")
        rbox(K, (x, 0, 0.29), (0.12, 0.12, 0.08), 0.008)
        K.mat("tubing")
        line(K, [(x, 0, 0.33), (x, 0, 0.42), (x, 0.36, 0.42), (x, 0.36, -0.3)], 0.018, 0.07)
    K.mat("label")
    plate(K, (1.1, -0.2, 0.183), X * 0.12, V(0, 0.68, 0.73) * 0.05, V(0, -0.73, 0.68), 0.004)


@part
def tooth_fender(K, h=0.85, w=0.55):
    """Black toothed rubber fender on the end of an arm, with its bolted frame. Its back is at x = 0."""
    K.mat("black")
    rbox(K, (0.02, 0, 0), (0.04, w, h), 0.004)
    K.mat("rubber")
    rbox(K, (0.075, 0, 0), (0.07, w - 0.12, h - 0.06), 0.01)
    n = 8
    for i in range(n):
        z = (i - (n - 1) / 2) * (h - 0.08) / n
        rbox(K, (0.14, 0, z), (0.08, w - 0.12, (h - 0.08) / n * 0.62), 0.02)
    K.mat("zinc")
    for i in range(5):
        for s in (-1, 1):
            nut(K, (0.04, s * (w / 2 - 0.03), (i - 2) * (h - 0.12) / 4), X, 0.032, 0.5)


@part
def conduit_drop(K, length=3.0):
    """Three cable conduits along x that turn down at the end through elbow boxes with covers: clips on two
    strut brackets, couplings. The surface they are fixed to is y = 0, they run at y = -0.07."""
    for i in range(3):
        z = 0.12 * i
        K.mat("zinc")
        K.tube((0, -0.07, z), (length - 0.12 * i, -0.07, z), 0.024, 10)
        turn(K, [(-0.05, 0.03), (0.05, 0.03)], (length * 0.4 + 0.1 * i, -0.07, z), X, 10)
        x = length - 0.12 * i
        K.tube((x, -0.07, z - 0.05), (x, -0.07, -0.7), 0.024, 10)
        turn(K, [(0, 0.034), (0.05, 0.034)], (x, -0.07, z - 0.12), -Z, 6)
        turn(K, [(0, 0.034), (0.05, 0.034)], (x - 0.12, -0.07, z), -X, 6)
        K.mat("steel")
        rbox(K, (x - 0.02, -0.075, z), (0.16, 0.075, 0.075), 0.02)
        rbox(K, (x, -0.07, z - 0.05), (0.075, 0.07, 0.1), 0.02)
        K.mat("zinc")
        for q in (-0.06, 0.03):
            turn(K, [(0, 0.008), (0.006, 0.008)], (x + q, -0.1125, z), -Y, 6)
    for x in (length * 0.15, length * 0.65):
        K.mat("steelD")
        rbox(K, (x, -0.02, 0.12), (0.045, 0.045, 0.42), 0.003)
        K.mat("zinc")
        for i in range(3):
            torus(K, (x, -0.07, 0.12 * i), X, 0.028, 0.006, 10, 5, -90, 90)
