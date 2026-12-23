"""Detailed parts of the tank farm, for use like parts.py (same rules): small joints and valves, lagging,
drives with coloured caps, supports, vent stacks and whole skids.

FarmKit is the kit farm.py draws with: its pipes have true elbows with a weld at each end of every bend.
Shapes follow ground-level pictures of this farm and of its neighbours; no names or logos are shown, plates
and labels are blank or carry bars."""

import math

import numpy as np

import materials
import parts
from kit import COL, Kit, V, unit
from parts import X, Y, Z, bent, line, nut, part, plate, rbox, small_gauge, torus, turn

COL.update(
    {
        "jointF": (0.65, 0.635, 0.605),  # machined stainless flanges, a little brighter than the pipes
        "tintF": (0.40, 0.31, 0.235),  # heat tint beside a weld
        "foamF": (0.74, 0.59, 0.32),  # cut face of the insulation
        "jacketF": (0.76, 0.725, 0.65),  # cream sleeves over the elbows of insulated pipes
        "sleeveF": (0.56, 0.21, 0.14),  # red-brown fire sleeves of cables and hoses
        "braidF": (0.56, 0.55, 0.53),  # woven steel hoses
        "driveF": (0.43, 0.45, 0.47),  # grey bodies of small drives, switch boxes
        "tagF": (0.82, 0.63, 0.08),  # yellow tags
    }
)
materials.SURF.update(
    {
        "jointF": materials.surf(
            0.40, 0.8, (0.07, 0.07, 0.07), 0.10, metal=0.55, streak=0.08, part=(0.10, 0.03)
        ),
        "tintF": materials.surf(0.48, 0.3, (0.20, 0.17, 0.14), 0.10, metal=0.4, part=(0.16, 0.05)),
        "foamF": materials.surf(0.92, 0.2, (0.12, 0.12, 0.14), 0.04, part=(0.10, 0.04)),
        "jacketF": materials.surf(0.60, 1.5, (0.07, 0.08, 0.09), 0.08, streak=0.16, part=(0.06, 0.02)),
        "sleeveF": materials.surf(0.66, 0.5, (0.14, 0.14, 0.14), 0.10, part=(0.12, 0.04)),
        "braidF": materials.surf(0.44, 0.3, (0.10, 0.10, 0.10), 0.10, metal=0.6, part=(0.08, 0.02)),
        "driveF": materials.surf(0.46, 1.0, (0.06, 0.06, 0.06), 0.08, metal=0.2, part=(0.06, 0.02)),
        "tagF": materials.surf(0.5, 1.0, (0.05, 0.05, 0.05), 0.05),
    }
)


def inset(K, piece, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0, **look):
    """Draws a part inside another part; the arguments are those of a placed part."""
    keep, colour = K.T, K.cur
    x = unit(V(*x))
    z = V(*z) - x * (V(*z) @ x)
    if np.linalg.norm(z) < 0.02:
        z = K._fr(V(0, 0, 0), x)[2]
    z = unit(z)
    M = np.eye(4)
    M[:3, :3] = np.array([x, np.cross(z, x), z]).T * k
    M[:3, 3] = at
    K.T = keep @ M
    piece.draw(K, **look)
    K.T, K.cur = keep, colour


def through(K, c, d, r, n, half, w, turned=0.5):
    """n studs through a small joint with a nut at each end; lighter than parts.studs."""
    c, d = V(*c), unit(V(*d))
    _, a, b = K._fr(c, c + d)
    for i in range(n):
        t = 2 * math.pi * (i + turned) / n
        p = c + (a * math.cos(t) + b * math.sin(t)) * r
        turn(K, [(-half - w * 1.3, w * 0.3), (half + w * 1.3, w * 0.3)], p, d, 6)
        for s in (-1, 1):
            turn(K, [(half, w * 0.58), (half + w * 0.85, w * 0.58)], p, d * s, 6)


# ---- joints, welds, elbows


@part
def joint(K, m="jointF", bolts=4):
    """Small flange pair on a pipe of radius R = 0.05."""
    K.mat(m)
    for s in (-1, 1):
        turn(
            K,
            [(0.002, 0.07), (0.003, 0.094), (0.016, 0.095), (0.018, 0.092), (0.018, 0.066), (0.036, 0.0535)]
            + [(0.043, 0.05)],
            d=X * s,
            n=20,
        )
    K.mat("tubing").tube(X * -0.002, X * 0.002, 0.073, 20)
    K.mat("zinc")
    through(K, (0, 0, 0), X, 0.08, bolts, 0.018, 0.018 if bolts < 8 else 0.0145)


@part
def cap_joint(K, m="jointF", bolts=4):
    """Closed end of a small pipe of radius R = 0.05: flange, cover with a bar label, studs. x = out."""
    K.mat(m)
    turn(
        K,
        [(-0.043, 0.05), (-0.036, 0.0535), (-0.018, 0.066), (-0.018, 0.092), (-0.016, 0.095)]
        + [(-0.003, 0.094), (-0.002, 0.07)],
        n=20,
    )
    turn(K, [(0.002, 0.07), (0.003, 0.094), (0.019, 0.095), (0.021, 0.092)], n=20)
    turn(K, [(0.021, 0.05), (0.023, 0.048)], n=20)
    K.mat("zinc")
    through(K, (0.001, 0, 0), X, 0.08, bolts, 0.019, 0.018 if bolts < 8 else 0.0145)
    K.mat("label")
    plate(K, (0.023, 0, 0.012), Y * 0.024, Z * 0.012, X, 0.001)


@part
def weld_ring(K, tint=True, m="castG"):
    """Weld bead round a pipe of radius R = 0.1, with the brown heat tint on both sides of it."""
    turn(K.mat(m), [(-0.007, 0.1005), (-0.004, 0.1035), (0.004, 0.1035), (0.007, 0.1005)], n=30)
    if tint:
        K.mat("tintF")
        for s in (-1, 1):
            turn(K, [(0.006, 0.1019), (0.024, 0.1019), (0.026, 0.099)], d=X * s, n=30)


def elbows(pts, r, bend):
    """Where the bends of a pipe begin and end: (point, direction, angle), as parts.bent draws them."""
    P = [V(*p) for p in pts]
    out = []
    for a, b, c in zip(P, P[1:], P[2:]):
        u, w = unit(b - a), unit(c - b)
        ang = math.acos(max(-1.0, min(1.0, float(u @ w))))
        if ang < 0.02:
            continue
        half = math.tan(ang / 2)
        cut = min(bend * half, 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b))
        out.append((b - u * cut, b + w * cut, u, w, ang))
    return out


def sides(r):
    return 10 if r < 0.045 else 14 if r < 0.09 else 18 if r < 0.16 else 24 if r < 0.3 else 32


BARE = {"bareF", "pipeB", "taupe", "taupeG", "taupeB", "alu"}


class FarmKit(Kit):
    """Kit whose pipes are plumber's pipes: round elbows of one and a half diameters, welded at both ends;
    elbows of insulated (black) pipes are covered by cream sleeves in narrow segments."""

    def mat(s, m):
        s.now = m
        return super().mat(m)

    def pipe(s, pts, r, n=8, bend=2.2):
        if r < 0.033 or (s.now not in BARE and s.now != "white" and not (s.now == "black" and r >= 0.1)):
            bent(s, pts, r, max(bend, 2.6) * r, max(n, 8), 5)
            return
        m = s.now
        R = 3 * r if r < 0.45 else max(bend, 2.4) * r
        bent(s, pts, r, R, max(n, sides(r)), 7)
        for p, q, u, w, ang in elbows(pts, r, R):
            if ang < 0.3:
                continue
            if m == "black":
                s.mat("jacketF")
                sleeve(s, p, q, u, w, ang, r)
                s.mat(m)
            else:
                for c, d in ((p, u), (q, w)):
                    weld_ring(s, c, d, k=r / 0.1, **({} if m != "white" else {"tint": False, "m": "white"}))


def sleeve(K, p, q, u, w, ang, r):
    """Cream sleeve over an insulated elbow: straight segments with a strap at every mitre."""
    n = max(3, round(ang / 0.27))
    side = unit(w - u * (u @ w))
    R = np.linalg.norm(q - p) / (2 * math.sin(ang / 2))
    pts = [p - u * 0.06]
    pts += [
        p + (u * math.sin(ang * i / n) + side * (1 - math.cos(ang * i / n))) * R for i in np.arange(n) + 0.5
    ]
    pts.append(q + w * 0.06)
    for a, b in zip(pts, pts[1:]):
        K.tube(a, b, r + 0.012, sides(r))
    K.mat("tubing")
    for c, d in zip(pts[1:-1], [unit(b - a) for a, b in zip(pts, pts[2:])]):
        K.tube(c - d * 0.006, c + d * 0.006, r + 0.017, sides(r))


def lagging(K, a, b, core, r, pitch=0.3, m="black"):
    """Insulation round a pipe from a to b: black jacket wound with a fine seam, cut square, foam showing at
    the ends. core = radius of the pipe, r = of the jacket."""
    a, b = V(*a), V(*b)
    d, L, n = unit(b - a), np.linalg.norm(b - a), sides(r)
    prof = [(0.0, r - 0.007), (0.0, r - 0.001), (0.004, r)]
    k = max(1, round(L / pitch))
    for i in range(1, k):
        u = L * i / k
        prof += [(u - 0.004, r), (u, r + 0.0035), (u + 0.004, r)]
    prof += [(L - 0.004, r), (L, r - 0.001), (L, r - 0.007)]
    K.mat(m).lathe(a, b, [(u / L, q) for u, q in prof], n, False)
    K.mat("foamF")
    for e, s in ((a, 1), (b, -1)):
        o = e + d * s * 0.012
        K.lathe(
            o - d * s * 0.01,
            o + d * s * 0.05,
            [(0.55, core * 0.99), (0.0, core + 0.006), (0.12, r - 0.002)],
            n,
            False,
        )
        K.lathe(o - d * s * 0.075, o, [(0, core + 0.002), (1, core + 0.004)], n, False)  # rest of the foam


@part
def pipe_label(K, w=0.3):
    """Marker on a pipe of radius R = 0.1: band with bars and an arrow; x along the pipe, on the +z side."""
    n = 8
    for m, rr, w0, w1, x0, x1 in (
        ("label", 0.1025, -24, 24, -w / 2, w / 2),
        ("rubber", 0.1035, 4, 14, -w * 0.4, w * 0.12),
        ("rubber", 0.1035, -13, -4, -w * 0.4, w * 0.02),
        ("rubber", 0.1035, -9, 9, w * 0.26, w * 0.4),
    ):
        v = []
        for i in range(n + 1):
            t = math.radians(w0 + (w1 - w0) * i / n)
            v += [(x, rr * math.sin(t), rr * math.cos(t)) for x in (x0, x1)]
        K.mat(m).add(v, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n)])


# ---- small valves on tubing and thin lines, for a line of radius R = 0.03: x along the line, z = stem


@part
def needle_valve(K, m="tubing"):
    """Bar-stock needle valve with a T handle and a tube fitting at each end."""
    K.mat(m)
    rbox(K, (0, 0, 0), (0.10, 0.052, 0.056), 0.005)
    for s in (-1, 1):
        turn(K, [(0.05, 0.022), (0.062, 0.022), (0.062, 0.030), (0.085, 0.030)], d=X * s, n=6)
        turn(K, [(0.085, 0.027), (0.098, 0.027), (0.103, 0.018)], d=X * s, n=6)
    turn(K, [(0.028, 0.021), (0.052, 0.021), (0.052, 0.017), (0.066, 0.017)], d=Z, n=6)
    turn(K, [(0.066, 0.009), (0.112, 0.009)], d=Z, n=8)
    K.mat("zinc")
    K.beam((0, -0.05, 0.106), (0, 0.05, 0.106), 0.012, 0.012)
    K.mat("tagF")
    plate(K, (0.0, -0.027, 0.0), X * 0.032, Z * 0.012, -Y, 0.001)


@part
def air_valve(K, m="orange"):
    """Small three-piece ball valve turned by an air drive that lies across the line: grey body, coloured
    end caps, a switch box with its round cover, a solenoid block and a sleeved cable."""
    K.mat("castG")
    turn(K, [(-0.03, 0.03), (-0.026, 0.044), (0.026, 0.044), (0.03, 0.03)], n=16)
    for s in (-1, 1):
        turn(K, [(0.03, 0.05), (0.044, 0.05), (0.046, 0.036), (0.085, 0.034), (0.088, 0.03)], d=X * s, n=16)
    K.mat("zinc")
    through(K, (0, 0, 0), X, 0.042, 4, 0.044, 0.011)
    K.mat("driveF")
    rbox(K, (0, 0, 0.066), (0.046, 0.05, 0.042), 0.004)
    K.mat("tubing").tube((0, 0, 0.04), (0, 0, 0.10), 0.009, 8)
    K.mat("driveF")
    rbox(K, (0, 0, 0.125), (0.074, 0.15, 0.072), 0.012)
    for s in (-1, 1):
        rbox(K, (s * 0.034, 0, 0.125), (0.014, 0.15, 0.018), 0.003)
    K.mat(m)
    for s in (-1, 1):
        rbox(K, (0, s * 0.085, 0.125), (0.082, 0.022, 0.08), 0.012)
        turn(K, [(0.096, 0.034), (0.106, 0.033), (0.112, 0.024)], (0, 0, 0.125), Y * s, 16)
    K.mat("zinc")
    for s in (-1, 1):
        for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            turn(K, [(0.096, 0.006), (0.101, 0.006)], (i * 0.033, 0, 0.125 + j * 0.032), Y * s, 6)
    K.mat("driveF")
    rbox(K, (0, 0, 0.175), (0.052, 0.062, 0.028), 0.005)
    turn(K, [(0.188, 0.022), (0.205, 0.022), (0.207, 0.029), (0.226, 0.027), (0.23, 0.022)], d=Z, n=16)
    K.mat("tubing")
    rbox(K, (0.058, 0.0, 0.125), (0.034, 0.06, 0.044), 0.004)
    line(
        K, [(0.058, 0.02, 0.148), (0.058, 0.02, 0.17), (0.05, 0.085, 0.172), (0.03, 0.085, 0.163)], 0.004, n=6
    )
    K.mat("sleeveF")
    bent(
        K,
        [(0.026, 0.0, 0.178), (0.075, -0.012, 0.185), (0.095, -0.03, 0.15), (0.07, -0.025, 0.125)],
        0.007,
        0.03,
        6,
    )


@part
def regulator(K, m="castG"):
    """Dome-loaded pressure regulator with its hand knob and a gauge on the side."""
    K.mat(m)
    turn(K, [(-0.05, 0.026), (-0.045, 0.034), (0.02, 0.036), (0.022, 0.052), (0.034, 0.052)], d=Z, n=18)
    turn(K, [(0.035, 0.052), (0.047, 0.052), (0.052, 0.04), (0.10, 0.026), (0.108, 0.026)], d=Z, n=18)
    K.mat("zinc")
    through(K, (0, 0, 0.0345), Z, 0.045, 6, 0.0125, 0.010)
    K.mat("rubber")
    turn(K, [(0.108, 0.028), (0.112, 0.031), (0.132, 0.031), (0.136, 0.027)], d=Z, n=10)
    K.mat("tubing")
    for s in (-1, 1):
        turn(K, [(0.03, 0.02), (0.05, 0.02), (0.05, 0.029), (0.072, 0.029), (0.085, 0.026)], d=X * s, n=6)
    small_gauge(K, (0, -0.034, -0.01), -Y + Z * 0.25, X * 0.25 - Y, 0.032)


# ---- drives and the parts between them and a valve


@part
def cap_drive(K, m="orange"):
    """Rack-and-pinion drive of the usual look here: grey ribbed body, coloured round end caps, grey switch
    box with a domed cover, sleeved cable. Frame of parts.rack_drive: stem along z, body along x, foot
    flange at z = -0.27."""
    K.mat("driveF")
    rbox(K, (0, 0, 0), (0.44, 0.19, 0.18), 0.03)
    for s in (-1, 1):
        for z in (-0.045, 0, 0.045):
            rbox(K, (0, s * 0.097, z), (0.42, 0.014, 0.022), 0.004)
        rbox(K, (0, s * 0.055, 0.093), (0.42, 0.016, 0.014), 0.003)
        K.mat(m)
        rbox(K, (s * 0.235, 0, 0), (0.05, 0.215, 0.205), 0.035)
        turn(K, [(0.255, 0.1), (0.285, 0.098), (0.305, 0.085), (0.312, 0.05), (0.305, 0.03)], d=X * s, n=28)
        K.mat("zinc")
        parts.corner_screws(K, (s * 0.26, 0, 0), Y * 0.09, Z * 0.085, X * s, 0.02)
        turn(K, [(0.305, 0.014), (0.325, 0.014), (0.325, 0.009), (0.345, 0.009)], d=X * s, n=8)
        K.mat("driveF")
    K.mat("tagF")
    plate(K, (0.11, -0.105, 0.02), X * 0.05, Z * 0.016, -Y, 0.002)
    K.mat("label")
    plate(K, (-0.1, -0.105, 0.0), X * 0.06, Z * 0.024, -Y, 0.002)
    # switch box and its round cover
    K.mat("steel")
    for s in (-1, 1):
        rbox(K, (0, s * 0.045, 0.112), (0.1, 0.010, 0.045), 0.002)
    K.mat("driveF")
    rbox(K, (0, 0, 0.165), (0.13, 0.12, 0.065), 0.014)
    turn(
        K,
        [(0.195, 0.05), (0.225, 0.05), (0.228, 0.062), (0.262, 0.06), (0.272, 0.05), (0.276, 0.02)],
        d=Z,
        n=24,
    )
    for i in range(10):
        w = 2 * math.pi * i / 10
        rbox(K, (0.061 * math.cos(w), 0.061 * math.sin(w), 0.243), (0.010, 0.010, 0.026), 0.002)
    turn(K, [(0.06, 0.016), (0.085, 0.016)], (0, 0, 0.165), -Y, 6)
    # solenoid valve and tubes to both ends
    K.mat("tubing")
    rbox(K, (0.02, 0.125, 0.0), (0.12, 0.045, 0.07), 0.005)
    rbox(K, (0.02, 0.152, -0.01), (0.05, 0.02, 0.04), 0.003)
    line(K, [(-0.02, 0.13, 0.035), (-0.02, 0.13, 0.08), (-0.225, 0.13, 0.08), (-0.235, 0.10, 0.08)], 0.006)
    line(K, [(0.05, 0.13, 0.035), (0.05, 0.13, 0.065), (0.225, 0.13, 0.065), (0.235, 0.10, 0.065)], 0.006)
    K.mat("rubber")
    rbox(K, (0.10, 0.125, 0.0), (0.05, 0.044, 0.05), 0.006)
    K.mat("sleeveF")
    bent(
        K,
        [(0, -0.085, 0.165), (0.02, -0.15, 0.17), (0.14, -0.17, 0.11), (0.21, -0.12, 0.13), (0.2, 0.05, 0.13)]
        + [(0.13, 0.13, 0.05), (0.11, 0.13, 0.02)],
        0.011,
        0.06,
        8,
        4,
    )
    # bracket, stem, foot flange
    K.mat("steel")
    for s in (-1, 1):
        rbox(K, (0, s * 0.06, -0.17), (0.12, 0.010, 0.17), 0.002)
    rbox(K, (0, 0, -0.095), (0.13, 0.13, 0.012), 0.002)
    turn(K, [(0.252, 0.085), (0.27, 0.085)], d=-Z, n=20)
    K.mat("tubing").tube((0, 0, -0.09), (0, 0, -0.26), 0.017, 12)
    turn(K, [(0, 0.028), (0.06, 0.028)], (0, 0, -0.21), Z, 6)
    K.mat("zinc")
    parts.screws(K, (0, 0, -0.252), Z, 0.068, 4, 0.02)


# ---- feet, splices, props


@part
def foot(K, m="steelD"):
    """Base plate of a light post, 0.3 m square, on grout with four anchors."""
    K.mat("concL")
    rbox(K, (0, 0, 0.004), (0.34, 0.34, 0.024), 0.008)
    K.mat(m)
    rbox(K, (0, 0, 0.022), (0.3, 0.3, 0.016), 0.002)
    for s in (-1, 1):  # weld fillets round the post
        K.beam((-0.055, s * 0.055, 0.033), (0.055, s * 0.055, 0.033), 0.016, 0.012)
        K.beam((s * 0.055, -0.055, 0.033), (s * 0.055, 0.055, 0.033), 0.016, 0.012)
    K.mat("zinc")
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = V(0.115 * i, 0.115 * j, 0.03)
        rbox(K, p + Z * 0.003, (0.044, 0.044, 0.006), 0.001)
        turn(K, [(0.006, 0.0165), (0.026, 0.0165), (0.029, 0.013)], p, Z, 6)
        turn(K, [(0.0, 0.009), (0.05, 0.009), (0.053, 0.006)], p, Z, 8)


@part
def splice_plate(K, m="black", w=0.3):
    """Bolted splice of a post: two plates with four long bolts that stand out on both sides; z = post."""
    K.mat(m)
    for s in (-1, 1):
        rbox(K, (0, 0, s * 0.012), (w, w, 0.022), 0.003)
    K.mat("zinc")
    r = w / 2 - 0.035
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        for s in (-1, 1):
            nut(K, (i * r, j * r, s * 0.023), Z * s, 0.034, 0.9)


@part
def eye_nut(K):
    """Lifting eye on top of a post."""
    K.mat("zinc")
    turn(K, [(0, 0.022), (0.012, 0.022), (0.016, 0.012), (0.03, 0.012)], d=Z, n=12)
    torus(K, (0, 0, 0.052), Y, 0.026, 0.008, 18, 6)


def post(K, p, z0, z1, w=0.1, m="black", h=None):
    """Upright post from z0 to z1 at p with its base plate."""
    p = V(p[0], p[1], 0)
    K.mat(m).beam(p + Z * z0, p + Z * z1, w, h or w)
    foot(K, p + Z * z0, k=max(0.6, min(1.3, 0.55 + w * 4)))


def prop(K, p, d, r, ground, m="black", w=None):
    """Support of a pipe of radius r whose axis passes p along d: post with a cap and a U-bolt, or a welded
    shoe on a stub column under the large ones."""
    p, d = V(*p), unit(V(*d) * V(1, 1, 0))
    side = V(-d[1], d[0], 0)
    if r < 0.2:
        w = w or (0.07 if r < 0.05 else 0.09 if r < 0.12 else 0.12)
        top = p[2] - 1.21 * r - 0.05
        post(K, p, ground, top, w, m)
        half = max(1.75 * r, 0.75 * w)
        K.mat(m).beam(
            p * V(1, 1, 0) - side * half + Z * (top + 0.025),
            p * V(1, 1, 0) + side * half + Z * (top + 0.025),
            max(0.07, 0.9 * r),
            0.05,
        )
        parts.u_bolt(K, p, d, k=r / 0.1)
        return
    top = p[2] - 1.64 * r
    parts.shoe(K, p, d, k=r / 0.25, m="steelD")
    q = p * V(1, 1, 0)
    K.mat(m)
    K.beam(q + Z * (top - 0.012), q + Z * top, 1.5 * r, 1.7 * r, up=side)
    K.ibeam(q + Z * ground, q + Z * (top - 0.012), 0.75 * r, 0.8 * r)
    foot(K, q + Z * ground, d, k=1.5 * r / 0.25)


# ---- fittings by size: the same calls for a 6 cm tube and a 1.4 m pipe

LOOK = {"steel": "jointF"}


def flange(K, c, d, r, bolts=None, m="steel"):
    """Bolted flange pair on a pipe of radius r; c = centre, d = direction."""
    K.mat(m)
    m = LOOK.get(m, m)
    if r < 0.095:
        joint(K, c, d, k=r / 0.05, m=m, bolts=4 if r < 0.06 else 8)
    else:
        n = bolts if bolts and bolts > 20 else 8 if r < 0.14 else 12 if r < 0.25 else 20
        parts.flange(K, c, d, k=r / 0.25, m=m, bolts=n)


def blind(K, c, d, r, bolts=20, m="steel"):
    """Closed pipe end; d points out of the pipe."""
    K.mat("steel")
    m = LOOK.get(m, m)
    if r < 0.095:
        cap_joint(K, c, d, k=r / 0.05, m=m, bolts=4 if r < 0.06 else 8)
    else:
        n = bolts if bolts > 20 else 8 if r < 0.14 else 12 if r < 0.25 else 20
        parts.blind(K, c, d, k=r / 0.25, m=m, bolts=n)


def weld(K, c, d, r, n=16):
    """Weld round a pipe or tank of radius r, with heat tint where the metal is bare."""
    if r > 0.45:
        c, d = V(*c), unit(V(*d))
        K.tube(c - d * 0.014, c + d * 0.014, r + 0.007, n)
        return
    m = K.now
    bare = m in BARE or m in ("steel", "steelD", "wallJoint")
    weld_ring(K, c, d, k=r / 0.1, **({} if bare else {"tint": False, "m": m}))


def across(d):
    """Direction of a valve's stem on a line along d: up, or towards the walkway on an upright line."""
    return (0, 0, 1) if abs(unit(V(*d))[2]) < 0.9 else (0, -1, 0)


def hand_valve(K, c, d, r, m="red"):
    """Valve worked by hand: ball valve with a lever on thin lines, gate valve with a wheel on larger ones."""
    K.mat("steel")
    if r < 0.05:
        parts.lever_valve(K, c, d, across(d), k=r / 0.02, grip="blue" if m == "steelD" else m)
    else:
        parts.gate_valve(K, c, d, across(d), k=r / 0.1, wheel=m)


def small_valve(K, c, d, r, m):
    """Small line valve. The colour tells what works it: grey = lever, red or blue = air drive, bare = needle
    valve, black = pressure regulator."""
    K.mat(m)
    z = across(d)
    if m == "steelD":
        parts.lever_valve(K, c, d, z, k=max(r, 0.03) / 0.02)
    elif m == "steel":
        needle_valve(K, c, d, z, k=max(r, 0.03) / 0.03)
    elif m == "black":
        regulator(K, c, d, z, k=max(r, 0.03) / 0.03)
    else:
        air_valve(K, c, d, z, k=max(r, 0.03) / 0.03, m=m)


@part
def loose_flange(K, m="jointF", bolts=8, t=0.35, rim=1.4):
    """One flange with its bolt heads on a pipe of radius R = 0.1; t = half its thickness / R."""
    h, a = 0.1 * t, 0.1 * rim
    prof = [(-h, 0.1), (-h, a - 0.004), (-h + 0.005, a), (h - 0.005, a), (h, a - 0.004), (h, 0.1)]
    turn(K.mat(m), prof, n=28)
    if bolts:
        K.mat("zinc")
        w = min(0.036, 1.5 * a / bolts)
        for s in (-1, 1):
            parts.screws(K, X * s * h, X * s, 0.5 * (0.1 + a) + 0.002, bolts, w)


def ring(K, c, d, r, bolts, m="steel", t=0.035, rim=1.38):
    """One loose flange with its bolt heads."""
    K.mat(m)
    n = 0 if not bolts else 4 if bolts < 6 else 8 if bolts < 11 else 12
    step = 0.2 if t / r < 1 else 0.5
    look = {"m": LOOK.get(m, m), "bolts": n, "t": max(step, round(t / r / step) * step), "rim": round(rim, 1)}
    loose_flange(K, c, d, k=r / 0.1, **look)


# ---- plates


def rib(K, foot, out, up, w, h, t=0.012, top=0.02):
    """Triangular stiffener: foot = the inner lower corner, w along out, h along up."""
    foot, out, up = V(*foot), unit(V(*out)), unit(V(*up))
    n = np.cross(out, up) * t / 2
    q = [foot, foot + out * w, foot + out * w + up * top, foot + out * top + up * h, foot + up * h]
    k = len(q)
    K.add(
        [p + n for p in q] + [p - n for p in q],
        [tuple(range(k)), tuple(range(2 * k - 1, k - 1, -1))]
        + [(i, i + k, (i + 1) % k + k, (i + 1) % k) for i in range(k)],
    )


def base(K, c, r, w, m="steelD", t=0.03, gussets=4, grout=0.05):
    """Foot of an upright pipe of radius r: grout, plate, stiffeners, anchors with double nuts. c = on the
    ground."""
    c = V(*c)
    K.mat("concL")
    rbox(K, c + Z * (grout / 2), (w + 0.1, w + 0.1, grout), 0.01)
    K.mat(m)
    rbox(K, c + Z * (grout + t / 2), (w, w, t), 0.003)
    z = grout + t
    turn(K, [(z, r + 0.012), (z + 0.012, r)], c, Z, 28)
    for i in range(gussets):
        a = 2 * math.pi * i / gussets
        d = V(math.cos(a), math.sin(a), 0)
        rib(K, c + d * (r - 0.004) + Z * z, d, Z, w / 2 - r, 0.16)
    K.mat("zinc")
    q = w / 2 - 0.05
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = c + V(i * q, j * q, z)
        nut(K, p, Z, 0.036, 0.4)
        turn(K, [(0.026, 0.017), (0.045, 0.017), (0.045, 0.01), (0.08, 0.01)], p, Z, 6)


def clip(K, p, d, r, to):
    """Clip that holds a thin tube at p (running along d) to something at the point `to`."""
    p, d, to = V(*p), unit(V(*d)), V(*to)
    out = unit(to - p)
    K.mat("zinc")
    K.beam(p - out * r * 1.3, to, 0.022, 0.006, up=np.cross(out, d))
    turn(K, [(-0.012, r * 1.35), (0.012, r * 1.35)], p, d, 8)


# ---- vent skids


@part
def vent_line(K, valve=1.0, stack=2.45, header=0.36):
    """Vent from a header (axis at the origin, 1.0 m above the ground) along x: welded branch, tap with a
    gauge, butterfly valve on a prop, flange pair, open stack with a drain; supply tube and cable of the
    valve's drive."""
    r, g = 0.19, -1.0
    K.mat("pipeB")
    turn(K, [(header * 0.9, 0.25), (header + 0.02, 0.245), (header + 0.05, 0.215), (header + 0.075, r)], n=28)
    K.tube((header, 0, 0), (valve - 0.17, 0, 0), r, 28)
    K.tube((valve + 0.17, 0, 0), (stack, 0, 0), r, 28)
    turn(
        K,
        [(g + 0.08, r), (0.53, r), (0.536, r - 0.004), (0.536, r - 0.012), (0.30, r - 0.014)],
        (stack, 0, 0),
        Z,
        32,
    )
    turn(K, [(0.36, r), (0.362, r + 0.018), (0.41, r + 0.018), (0.412, r)], (stack, 0, 0), Z, 32)
    turn(K, [(-0.235, 0.235), (-0.21, 0.225), (-0.195, r)], (stack, 0, 0), X, 28)
    K.mat("black").tube((stack, 0, 0.30), (stack, 0, 0.31), r - 0.012, 24)
    for c, d in (((header + 0.09, 0, 0), X), ((valve + 0.22, 0, 0), X), ((stack - 0.255, 0, 0), X)):
        inset(K, weld_ring, c, d, k=1.9)
    inset(K, weld_ring, (stack, 0, -0.45), Z, X, k=1.9)
    inset(K, parts.butterfly, (valve, 0, 0), k=0.76, bolts=12)
    if stack - valve > 1.2:
        inset(K, parts.flange, (stack - 0.5, 0, 0), k=0.76, m="jointF", bolts=12)
    # prop under the valve
    K.mat("steelD")
    K.ibeam((valve, 0, g + 0.07), (valve, 0, -0.375), 0.14, 0.14)
    rbox(K, (valve, 0, -0.362), (0.22, 0.24, 0.022), 0.003)
    for s in (-1, 1):
        rib(K, (valve, s * 0.012, -0.374), Y * s, -Z, 0.09, 0.1)
    base(K, (valve, 0, g), 0.07, 0.28, gussets=0, t=0.02)
    base(K, (stack, 0, g), r, 0.52)
    # tap on the branch: isolating valve, gauge
    x = header + 0.24
    K.mat("tubing")
    turn(K, [(r - 0.005, 0.035), (r + 0.03, 0.03), (r + 0.035, 0.014), (r + 0.16, 0.014)], (x, 0, 0), Z, 14)
    inset(K, needle_valve, (x, 0, r + 0.11), Z, -Y, k=0.8)
    small_gauge(K, (x, 0, r + 0.18), Z, -Y + Z * 0.15 + X * 0.3, 0.05)
    # drain of the stack
    K.mat("pipeB")
    turn(K, [(r - 0.01, 0.04), (r + 0.03, 0.034), (r + 0.034, 0.021)], (stack, 0, -0.74), X, 14)
    bent(
        K,
        [(stack + r, 0, -0.74), (stack + r + 0.17, 0, -0.74), (stack + r + 0.17, 0, -0.86)],
        0.02,
        0.045,
        10,
    )
    inset(K, parts.lever_valve, (stack + r + 0.075, 0, -0.74), X, -Y, grip="yellow")
    inset(K, pipe_label, (stack, 0, 0.18), Z, (0.5, -1, 0), k=1.9, w=0.15)
    # supply tube of the drive: down from it, along the branch, to the air line behind the stack
    K.mat("tubing")
    end, y = stack + 0.47, -0.30
    pts = [(valve - 0.066, -0.26, 0.45), (valve - 0.066, -0.26, 0.36), (valve + 0.3, y, 0.36), (end, y, 0.36)]
    line(K, [*pts, (end, y, -0.44)], 0.008, 0.05)
    inset(K, needle_valve, (end, y, -0.33), Z, X, k=0.62)
    clip(K, (stack - 0.5, y, 0.36), X, 0.008, (stack - 0.5, -0.16, 0.24))
    clip(K, (stack, y, 0.36), X, 0.008, (stack, -r, 0.39))
    # cable of its switches in a red-brown sleeve, to the conduit on the skid's edge
    K.mat("sleeveF")
    pts = [(valve - 0.02, 0.14, 0.90), (valve - 0.02, 0.27, 0.86), (valve + 0.1, 0.33, 0.42)]
    pts += [(valve + 0.5, 0.28, 0.22), (stack - 0.2, 0.27, 0.2), (stack + 0.35, 0.27, 0.17)]
    bent(K, [*pts, (stack + 0.35, 0.27, g + 0.14)], 0.013, 0.12, 9, 4)
    K.mat("tubing")
    turn(K, [(0, 0.022), (0.05, 0.022), (0.05, 0.028), (0.09, 0.028)], (stack + 0.35, 0.27, g + 0.12), Z, 6)
    clip(K, (stack - 0.5, 0.273, 0.21), X, 0.013, (stack - 0.5, 0.18, 0.2))
    # earth strap from the stack to its foot
    K.mat("rubber")
    K.pipe(
        [(stack - 0.12, r - 0.03, -0.62), (stack - 0.16, r + 0.05, -0.7), (stack - 0.22, 0.2, -0.9)], 0.008, 6
    )


def drive(K, x, y, z, m):
    """Drive on the butterfly valve of a vent whose pipe axis passes (x, y, z) along local x."""
    top = z + 0.426
    if m == "steel":  # short grey one
        cap_drive(K, (x, y, top + 0.405), (-1, 0, 0), k=1.5, m="driveF")
        return
    parts.stand(K, (x, y, top), k=0.76, h=0.25)
    k = 1.1 if m == "red" else 0.97
    parts.spring_drive(K, (x, y, top + 0.19 + 0.2 * k), (-1, 0, 0), k=k, m=m)


@part
def air_post(K, h=0.5):
    """Post of the instrument-air line (radius 0.028, axis at height h along y) with its foot and clamp."""
    K.mat("steelD")
    K.beam((0, 0, 0.02), (0, 0, h - 0.05), 0.05)
    rbox(K, (0, 0, h - 0.042), (0.06, 0.13, 0.014), 0.002)
    rbox(K, (0, 0, 0.012), (0.16, 0.16, 0.016), 0.002)
    inset(K, parts.u_bolt, (0, 0, h), Y, k=0.28)
    K.mat("zinc")
    for i, j in ((-1, -1), (1, 1)):
        nut(K, (0.055 * i, 0.055 * j, 0.02), Z, 0.022, 0.8)


@part
def air_station(K):
    """Regulating station at the head of an air line (axis along y through the origin): filter with a glass
    bowl, regulator, ball valve, relief valve and gauge."""
    K.mat("tubing").tube((0, -0.46, 0), (0, 0.46, 0), 0.028, 14)
    inset(K, parts.lever_valve, (0, 0.34, 0), Y, k=1.4)
    inset(K, regulator, (0, 0.10, 0), Y, k=1.15)
    K.mat("castG")
    turn(K, [(-0.03, 0.04), (-0.026, 0.05), (0.04, 0.05), (0.045, 0.042)], (0, -0.14, 0), Z, 18)
    K.mat("glass")
    turn(K, [(0.03, 0.038), (0.16, 0.038), (0.175, 0.025), (0.178, 0.005)], (0, -0.14, 0), -Z, 16)
    K.mat("tubing")
    turn(K, [(0.176, 0.01), (0.2, 0.01)], (0, -0.14, 0), -Z, 8)
    turn(K, [(0.0, 0.016), (0.10, 0.016)], (0, -0.32, 0), Z, 12)
    inset(K, parts.relief_valve, (0, -0.32, 0.10), (1, 0, 0), k=0.36)
    small_gauge(K, (0, -0.22, 0.028), Z, (1, 0, 0.1), 0.06)


def air_line(K, x, y0, y1, taps, ground, supply=()):
    """Instrument-air line along y on posts: from its station at y0 to the closed end at y1.

    taps = where the valves' tubes come down on it, supply = points (x, y) from the gas bottle to y0."""
    z = ground + 0.5
    s = 1 if y1 > y0 else -1
    K.mat("tubing").tube((x, y0, z), (x, y1, z), 0.028, 14)
    cap_joint(K, (x, y1, z), (0, s, 0), k=0.56, bolts=4)
    n = max(2, round(abs(y1 - y0) / 0.85))
    for i in range(n):
        air_post(K, (x, y0 + (y1 - y0) * (i + 0.5) / n, ground))
    for y in taps:
        K.mat("tubing")
        turn(K, [(-0.045, 0.036), (0.045, 0.036)], (x, y, z), Y, 14)
        turn(K, [(0.02, 0.022), (0.05, 0.022), (0.055, 0.012)], (x, y, z), Z, 6)
    air_station(K, (x, y0 - s * 0.45, z), (1, 0, 0) if s < 0 else (-1, 0, 0))
    end = V(x, y0 - s * 0.9, z)
    K.mat("tubing")
    if supply:
        bent(K, [*(V(*q, z) for q in supply), end], 0.028, 0.09, 12)
    else:
        bent(K, [end, end + V(0, -s * 0.12, 0), end + V(0, -s * 0.12, -0.5)], 0.028, 0.08, 12)


def edge(K, x0, x1, y0, y1, ground):
    """Low channel frame round a skid: corner plates, anchors, cable conduit along the outer side."""
    z = ground + 0.05
    K.mat("steelD")
    for y in (y0, y1):
        K.beam((x0, y, z), (x1, y, z), 0.05, 0.1)
        for t in (-0.045, 0.045):
            K.beam((x0, y, z + t), (x1, y, z + t), 0.1, 0.009)
    for x in (x0, x1):
        K.beam((x, y0, z), (x, y1, z), 0.05, 0.1)
        for t in (-0.045, 0.045):
            K.beam((x, y0, z + t), (x, y1, z + t), 0.1, 0.009)
    for x, i in ((x0, 1), (x1, -1)):
        for y, j in ((y0, 1), (y1, -1)):
            K.mat("steelD")
            rbox(K, (x + i * 0.07, y + j * 0.07, ground + 0.008), (0.3, 0.3, 0.016), 0.003)
            rbox(K, (x, y, z + 0.054), (0.16, 0.16, 0.01), 0.002)
            K.mat("zinc")
            for a, b in ((0.17, 0.09), (0.09, 0.17)):
                nut(K, (x + i * a, y + j * b, ground + 0.016), Z, 0.032, 1.0)
    K.mat("zinc").tube((x1, y0 + 0.05, z + 0.072), (x1, y1 - 0.05, z + 0.072), 0.02, 10)


# ---- bottles and cabinets


@part
def bottle_top(K):
    """Head piping of an upright gas bottle: nozzle, cross with relief valve and gauge, isolating valve, and
    the start of the down tube at x = 0.55. The origin is the top of the dome."""
    K.mat("castG")
    turn(K, [(-0.03, 0.075), (0.02, 0.07), (0.025, 0.045), (0.10, 0.045)], d=Z, n=18)
    inset(K, joint, (0, 0, 0.11), Z, k=0.8)
    K.mat("tubing")
    rbox(K, (0, 0, 0.19), (0.09, 0.09, 0.09), 0.01)
    inset(K, parts.relief_valve, (0, 0, 0.235), (-1, 0, 0), k=0.42)
    small_gauge(K, (0, -0.045, 0.19), -Y, (0.25, -1, 0.1), 0.055)
    K.mat("tubing").tube((0.04, 0, 0.19), (0.3, 0, 0.19), 0.018, 10)
    inset(K, parts.lever_valve, (0.17, 0, 0.19), X, grip="blue")
    line(K, [(0.28, 0, 0.19), (0.55, 0, 0.19), (0.55, 0, -0.25)], 0.014, 0.07, 10)


def bottle(K, x, y, h, r, ground):
    """Upright gas bottle: shell with weld seams, skirt with a port, anchored ring, lugs, head piping, down
    tube on a post with its own valve."""
    c = V(x, y, ground)
    K.mat("steelD")
    top = h - 0.02
    arc = np.linspace(math.pi / 2, 0.05, 9)
    dome = [(top - 0.55 * r * (1 - math.cos(a)), r * math.sin(a)) for a in arc]
    turn(K, [(0.32, r), *dome], c, Z, 40)
    turn(K, [(0.03, r * 0.9), (0.33, r * 0.9), (0.345, r)], c, Z, 36)
    low, high = 0.42, top - 0.08 - 0.55 * r
    for z in (low, (low + high) / 2, high):
        turn(K, [(-0.011, r), (-0.006, r + 0.005), (0.006, r + 0.005), (0.011, r)], c + Z * z, Z, 40)
    turn(K, [(0.0, r * 1.14), (0.028, r * 1.14), (0.03, r * 0.88)], c, Z, 32)
    for i in range(8):
        a = math.pi * (i + 0.5) / 4
        d = V(math.cos(a), math.sin(a), 0)
        if i % 2:
            K.mat("steelD")
            rib(K, c + d * r * 0.88 + Z * 0.03, d, Z, r * 0.22, 0.12)
        else:
            K.mat("zinc")
            nut(K, c + d * r * 1.03 + Z * 0.03, Z, 0.034, 1.0)
    K.mat("black")
    band = [(-0.03, r + 0.002), (-0.03, r + 0.006), (0.03, r + 0.006), (0.03, r + 0.002)]
    turn(K, band, c + Z * (high - 0.08), Z, 40)
    d = unit(V(0.35, -1, 0))
    turn(K, [(r * 0.86, 0.05), (r * 0.915, 0.05), (r * 0.915, 0.04)], c + Z * 0.2, d, 16)  # port in the skirt
    for s in (-1, 1):
        parts.lifting_lug(K, c + V(0, s * r * 0.62, top - 0.13 * r), (1, 0, 0), k=0.45, m="steelD")
    parts.nameplate(K, c + d * r + Z * (h * 0.52), d, k=0.9, m="steelD")
    bottle_top(K, c + Z * top)
    q = c + V(0.55, 0, 0)
    K.mat("tubing").tube(q + Z * 0.35, q + Z * (h - 0.25), 0.014, 10)
    parts.lever_valve(K, q + Z * 1.1, Z, (0, -1, 0), k=0.8)
    regulator(K, q + Z * 0.75, Z, (0, -1, 0), k=0.8)
    line(K, [q + Z * 0.4, q + Z * 0.06, q + V(0.14, 0.05, 0.06)], 0.014, 0.06, 10)
    post(K, q + V(0.09, 0, 0), ground, ground + 1.5, 0.05, "black")
    for z in (0.5, 0.95, 1.35):
        clip(K, q + Z * z, Z, 0.014, q + V(0.07, 0, z))


@part
def cabinet_body(K, w=0.8, d=0.7, h=1.45, m="black"):
    """Control cabinet, door towards -y: plinth, door with hinges, handle, louvres and a window, sun roof,
    conduits out of its back."""
    K.mat("steelD")
    rbox(K, (0, 0, 0.06), (w - 0.04, d - 0.04, 0.12), 0.004)
    K.mat(m)
    rbox(K, (0, 0, 0.12 + (h - 0.12) / 2), (w, d, h - 0.12), 0.012)
    y = -d / 2
    rbox(K, (0, y - 0.012, 0.12 + (h - 0.12) / 2), (w - 0.05, 0.022, h - 0.2), 0.006)
    for i in range(5):
        rbox(K, (0, y - 0.026, 0.28 + 0.035 * i), (w * 0.45, 0.014, 0.012), 0.003)
        for s in (-1, 1):
            rbox(K, (s * (w / 2 + 0.004), 0, h - 0.2 - 0.035 * i), (0.014, d * 0.45, 0.012), 0.003)
    K.mat("glass")
    rbox(K, (0, y - 0.025, h * 0.74), (w * 0.4, 0.01, h * 0.16), 0.003)
    K.mat("zinc")
    parts.corner_screws(K, (0, y - 0.022, h * 0.74), X * (w * 0.23), Z * (h * 0.1), -Y, 0.014)
    for z in (0.3, h * 0.55, h - 0.2):
        K.tube((-w / 2 + 0.03, y - 0.024, z - 0.04), (-w / 2 + 0.03, y - 0.024, z + 0.04), 0.011, 8)
    rbox(K, (w * 0.36, y - 0.034, h * 0.5), (0.03, 0.02, 0.16), 0.005)
    K.beam((w * 0.36, y - 0.052, h * 0.5 - 0.02), (w * 0.36, y - 0.052, h * 0.5 + 0.1), 0.018, 0.014)
    K.mat("label")
    plate(K, (-w * 0.1, y - 0.024, h - 0.13), X * 0.1, Z * 0.022, -Y)
    K.mat("yellow")
    plate(K, (w * 0.22, y - 0.024, h * 0.58), X * 0.035, Z * 0.035, -Y)
    K.mat("grey")  # sun roof on spacers
    rbox(K, (0, -0.02, h + 0.035), (w + 0.1, d + 0.12, 0.014), 0.004)
    K.mat("zinc")
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        K.tube((i * w * 0.4, j * d * 0.4, h - 0.005), (i * w * 0.4, j * d * 0.4, h + 0.03), 0.014, 8)
        nut(K, (i * w * 0.4, j * d * 0.4, h + 0.042), Z, 0.02, 0.3)
    for i in range(4):  # conduits from the back into the ground
        x = -w * 0.3 + i * w * 0.2
        z = h * (0.5 if i % 2 else 0.68)
        bent(K, [(x, d / 2 - 0.01, z), (x, d / 2 + 0.09, z), (x, d / 2 + 0.09, 0)], 0.017, 0.06, 10)
        turn(K, [(0, 0.027), (0.02, 0.027), (0.02, 0.022), (0.04, 0.022)], (x, d / 2, z), Y, 6)
        rbox(K, (x, d / 2 + 0.094, h * 0.3), (0.05, 0.05, 0.03), 0.008)
    rbox(K, (0, d / 2 + 0.062, h * 0.3), (w * 0.8, 0.02, 0.04), 0.003)
    for s in (-1, 1):
        rbox(K, (s * w * 0.38, d / 2 + 0.028, h * 0.3), (0.03, 0.06, 0.03), 0.003)


@part
def tube_panel(K, n=4, h=1.45):
    """Tubing panel, its plate on x = 0 and facing x: rows of tubes with small valves, gauges on top, a
    manifold block below."""
    w = 0.16 * n + 0.04
    K.mat("steel")
    rbox(K, (0.006, 0, h * 0.55), (0.012, w, h * 0.78), 0.003)
    K.mat("zinc")
    parts.corner_screws(K, (0.012, 0, h * 0.55), Y * (w / 2 - 0.03), Z * (h * 0.36), X, 0.018)
    K.mat("tubing")
    rbox(K, (0.04, 0, 0.27), (0.07, w - 0.06, 0.06), 0.005)
    for i in range(n):
        y = (i - (n - 1) / 2) * 0.16
        K.mat("tubing")
        line(K, [(0.06, y, 0.30), (0.06, y, h * 0.84)], 0.01, n=8)
        inset(
            K, (air_valve if i % 2 else needle_valve), (0.06, y, h * (0.42 if i % 2 else 0.5)), Z, X, k=0.45
        )
        inset(K, regulator, (0.06, y, h * (0.66 if i % 2 else 0.7)), Z, X, k=0.5)
        small_gauge(K, (0.06, y, h * 0.83), Z, X, 0.045)
        K.mat("tubing")
        line(K, [(0.06, y, 0.24), (0.06, y, 0.16), (0.2, y, 0.08), (0.2, y, 0.0)], 0.01, ends=(True, False))
        clip(K, (0.06, y, h * 0.57), Z, 0.01, (0.01, y, h * 0.57))
    K.mat("label")
    for i in range(n):
        plate(K, (0.0125, (i - (n - 1) / 2) * 0.16 + 0.055, h * 0.58), Y * 0.022, Z * 0.01, X, 0.001)
