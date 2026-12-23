"""Detailed parts of the tank farm, for use like parts.py (same rules): small joints and valves, lagging,
drives with coloured caps, supports, vent stacks and whole skids.

FarmKit is the kit farm.py draws with: its pipes have true elbows with a weld at each end of every bend.
Shapes follow ground-level pictures of this farm and of its neighbours; no names or logos are shown, plates
and labels are blank or carry bars."""

import math

import numpy as np

import materials
import parts
import steelwork
from kit import COL, Kit, V, unit
from parts import X, Y, Z, bent, line, nut, part, plate, rbox, small_gauge, studs, torus, turn

COL.update(
    {
        "bareF": (0.64, 0.61, 0.57),  # bare stainless pipe of the farm, bright under the weathering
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
    turn(K.mat(m), [(-0.007, 0.1005), (-0.004, 0.1035), (0.004, 0.1035), (0.007, 0.1005)], n=24)
    if tint:
        K.mat("tintF")
        for s in (-1, 1):
            turn(K, [(0.006, 0.1019), (0.024, 0.1019), (0.026, 0.099)], d=X * s, n=24)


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
def air_valve(K, m="orange", along=False):
    """Small three-piece ball valve turned by an air drive that lies across the line: grey body, coloured
    end caps, a switch box with its round cover, a solenoid block and a sleeved cable. along = the drive
    lies along the line."""
    K.mat("castG")
    turn(K, [(-0.03, 0.03), (-0.026, 0.044), (0.026, 0.044), (0.03, 0.03)], n=16)
    for s in (-1, 1):
        turn(K, [(0.03, 0.05), (0.044, 0.05), (0.046, 0.036), (0.085, 0.034), (0.088, 0.03)], d=X * s, n=16)
    K.mat("zinc")
    through(K, (0, 0, 0), X, 0.042, 4, 0.044, 0.011)
    K.mat("driveF")
    rbox(K, (0, 0, 0.066), (0.046, 0.05, 0.042), 0.004)
    K.mat("tubing").tube((0, 0, 0.04), (0, 0, 0.10), 0.009, 8)
    keep = K.T
    if along:
        K.T = keep @ np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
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
    K.T = keep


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
def splice_plate(K, m="black", w=0.3, long=False):
    """Bolted splice of a post: two plates with four bolts; long = studs that stand far out on both sides.
    z = post."""
    K.mat(m)
    for s in (-1, 1):
        rbox(K, (0, 0, s * 0.012), (w, w, 0.022), 0.003)
    K.mat("zinc")
    r = w / 2 - 0.035
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        for s in (-1, 1):
            nut(K, (i * r, j * r, s * 0.023), Z * s, 0.034 if w < 0.4 else 0.042, 1.9 if long else 0.9)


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
        pipe_clamp(K, p, d, k=r / 0.1)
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
    inset(K, pipe_clamp, (0, 0, h), Y, k=0.28)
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


# ---- strut, hoses, insulated lines


def strut(K, p, q, out, w=0.041):
    """Slotted channel from p to q, the slotted back towards `out`."""
    p, q = V(*p), V(*q)
    d, L = unit(q - p), np.linalg.norm(q - p)
    out = unit(V(*out) - d * (V(*out) @ d))
    side = np.cross(d, out)
    K.mat("zinc")
    K.beam(p, q, w, 0.004, up=out)
    for t in (-1, 1):
        o = side * t * (w / 2 - 0.002) - out * w / 2
        K.beam(p + o, q + o, 0.004, w, up=out)
    K.mat("black")
    n = max(1, int(L / 0.05))
    for i in range(n):
        plate(K, p + d * L * (i + 0.5) / n + out * 0.0022, d * 0.014, side * 0.006, out, 0.0004)


def hose(K, pts, r, bend=0.12, m="braidF"):
    """Woven steel hose with a pressed sleeve and a hexagon nut at each end."""
    P = [V(*p) for p in pts]
    K.mat(m)
    bent(K, P, r, bend, 12, 5)
    K.mat("tubing")
    for a, b in ((P[0], P[1]), (P[-1], P[-2])):
        d = unit(b - a)
        turn(K, [(-0.002, r * 1.45), (r * 1.6, r * 1.45)], a, d, 6)
        turn(K, [(r * 1.6, r * 1.22), (r * 5, r * 1.22), (r * 5.2, r)], a, d, 12)


def insulated(K, pts, core, r, bend):
    """Insulated pipe through pts: jacket cut square at the ends, elbows under cream sleeves."""
    P = [V(*p) for p in pts]
    K.mat("black")
    corners = elbows(P, r, bend)
    bent(K, P, core, bend, sides(core), 6)
    stops = [P[0], *(q for c in corners for q in c[:2]), P[-1]]
    for i in range(0, len(stops) - 1, 2):
        lagging(K, stops[i], stops[i + 1], core, r, 0.35)
    for p, q, u, w, ang in corners:
        K.mat("jacketF")
        sleeve(K, p, q, u, w, ang, r)


def dial(K, c, d):
    """Round transmitter housing with a white dial towards d and a cable gland below."""
    c, d = V(*c), unit(V(*d))
    K.mat("driveF")
    body = [(-0.055, 0.03), (-0.05, 0.044), (0.03, 0.046), (0.034, 0.05), (0.052, 0.05), (0.055, 0.046)]
    turn(K, [*body, (0.051, 0.036), (0.049, 0.036)], c, d, 22)
    K.mat("label")
    turn(K, [(0.045, 0.034), (0.0505, 0.034)], c, d, 22)
    K.mat("rubber")
    _, a, b = K._fr(c, c + d)
    plate(K, c + d * 0.0507 + b * 0.008, a * 0.014, b * 0.005, d, 0.0006)
    K.mat("driveF")
    rbox(K, c - Z * 0.052, (0.045, 0.045, 0.03), 0.004)


# ---- control skid


@part
def control_skid(K, beside=True):
    """Skid that feeds one gas generator: channel base with fork pockets and gratings, black frame with bolted
    splices, main line with a control valve and a ball valve, two lines with a row of small drives, tubing
    side, valve row, cable trays, instrument panel. x = across, the south end is at y = -3.2, z = 0 on the
    ground."""
    x0, x1, y0, y1 = -0.88, 0.88, -3.2, -0.15
    f0, f1, s, n, top = -0.85, 0.2 if beside else 0.3, -2.65, -0.7, 2.1
    # base
    K.mat("grey")
    for u, i in ((x0, 1), (x1, -1)):
        K.beam((u, y0, 0.09), (u, y1, 0.09), 0.012, 0.17)
        for z in (0.011, 0.169):
            K.beam((u + i * 0.035, y0, z), (u + i * 0.035, y1, z), 0.08, 0.012)
    for v in (y0, -2.4, -1.65, -0.9, y1):
        K.beam((x0, v, 0.085), (x1, v, 0.085), 0.06, 0.15)
    for u in (0.12, 0.48):
        K.beam((u, y0, 0.08), (u, y1, 0.08), 0.05, 0.13)
    K.mat("black")
    for v in (-2.05, -1.28):  # fork pockets
        for u in (x0 - 0.007, x1 + 0.007):
            rbox(K, (u, v, 0.09), (0.006, 0.22, 0.09), 0.002)
    for u, i in ((x0 - 0.05, -1), (x1 + 0.05, 1)):
        for v in (y0 + 0.12, -1.65, y1 - 0.12):
            K.mat("steelD")
            rbox(K, (u, v, 0.012), (0.13, 0.16, 0.016), 0.002)
            K.mat("zinc")
            nut(K, (u + i * 0.02, v, 0.02), Z, 0.03, 1.2)
    for v in (-2.68, -1.66, -0.64):
        inset(K, steelwork.grating, (0.50, v, 0.205), a=0.72, b=1.0)
    K.mat("dark")
    rbox(K, (-0.36, -1.67, 0.18), (0.95, 2.95, 0.012), 0.004)  # drip tray
    # frame
    K.mat("black")
    for u in (f0, f1):
        for v in (s, n):
            K.beam((u, v, 0.17), (u, v, top), 0.08)
            inset(K, splice_plate, (u, v, 1.18), k=0.55)
            inset(K, eye_nut, (u, v, top), k=0.9)
            rbox(K, (u, v, 0.18), (0.17, 0.17, 0.014), 0.002)
        K.beam((u, s, top - 0.035), (u, n, top - 0.035), 0.07)
        K.beam((u, s, 1.05), (u, n, 1.05), 0.05)
        for v, j in ((s, 1), (n, -1)):
            K.beam((u, v + j * 0.03, 0.42), (u, v + j * 0.42, 0.18), 0.05)
            rib(K, (u, v + j * 0.04, top - 0.07), (0, j, 0), -Z, 0.14, 0.14)
    for v in (s, n):
        K.beam((f0, v, top - 0.035), (f1, v, top - 0.035), 0.07)
        K.beam((f0, v, 1.05), (f1, v, 1.05), 0.05)
        for u, j in ((f0, 1), (f1, -1)):
            rib(K, (u + j * 0.04, v, top - 0.07), (j, 0, 0), -Z, 0.14, 0.14)
    # main line: end caps, control valve, ball valve with a blue drive, strainer
    x, z, r = -0.08, 0.72, 0.07
    K.mat("bareF").tube((x, 0.10, z), (x, -2.53, z), r, 20)
    inset(K, cap_joint, (x, 0.12, z), Y, k=1.4, bolts=8)
    inset(K, cap_joint, (x, -2.55, z), -Y, k=1.4, bolts=8)
    inset(K, parts.control_valve, (x, -0.58, z), Y, k=0.7)
    inset(K, joint, (x, -1.06, z), Y, k=1.4, bolts=8)
    inset(K, parts.ball_body, (x, -1.58, z), Y, k=0.7)
    inset(K, cap_drive, (x, -1.58, z + 0.14 + 0.216), Y, k=0.8, m="blue")
    K.mat("castG")
    turn(K, [(-0.15, r), (-0.14, 0.09), (0.14, 0.09), (0.15, r)], (x, -2.12, z), Y, 20)
    turn(K, [(0, 0.07), (0.17, 0.07), (0.17, 0.10), (0.20, 0.10)], (x, -2.12, z), (0, -0.7, -0.75), 18)
    for v in (-0.98, -1.90, -2.36, -0.18):
        inset(K, weld_ring, (x, v, z), Y, k=0.7)
    for v in (-0.26, -1.22, -2.42):
        K.mat("black")
        K.beam((x, v, 0.17), (x, v, z - 0.115), 0.06)
        rbox(K, (x, v, z - 0.105), (0.24, 0.07, 0.012), 0.002)
        inset(K, pipe_clamp, (x, v, z), Y, k=0.7)
    # west side: two lines with three small valves each; they drop to a cross pipe that rises to the main line
    west = ((-0.4, -0.26, ("blue", "orange", "blue")), (-0.61, -0.36, ("blue", "blue", "driveF")))
    for o, first, colours in west:
        K.mat("bareF")
        bent(K, [(o, 0.14, 0.98), (o, -1.45, 0.98), (o, -1.45, 0.42)], 0.045, 0.12, 16)
        for i, m in enumerate(colours):
            v = first - 0.40 * i
            inset(K, air_valve, (o, v, 0.98), Y, k=1.45, m=m, along=True)
            inset(K, joint, (o, v - 0.2, 0.98), Y, k=0.9)
        inset(K, weld_ring, (o, -1.45, 0.82), Z, k=0.45)
    K.mat("bareF")
    bent(K, [(-0.74, -1.45, 0.42), (x, -1.45, 0.42), (x, -1.45, 0.68)], 0.05, 0.12, 16)
    inset(K, cap_joint, (-0.76, -1.45, 0.42), -X)
    for v in (-0.10, -1.30):
        strut(K, (-0.76, v, 0.915), (-0.28, v, 0.915), Z)
        for u, i in ((-0.74, 1), (-0.30, -1)):
            strut(K, (u, v, 0.02 if v > -0.15 else 0.18), (u, v, 0.90), X * i)
        for o in (-0.4, -0.61):
            inset(K, pipe_clamp, (o, v, 0.98), Y, k=0.45)
    # cable ladder along the west rail; a sleeved cable from every drive loops up to it
    inset(K, steelwork.cable_tray, (f0 + 0.10, s + 0.03, 1.56), Y, length=1.88, w=0.15)
    K.mat("black")
    for v in (s, n):
        K.beam((f0 + 0.02, v, 1.52), (f0 + 0.22, v, 1.52), 0.04)
    K.mat("sleeveF")
    for o, first, colours in west:
        for i in range(len(colours)):
            v = first - 0.40 * i
            w = min(v + 0.05, n - 0.06)
            pts = [(o, v, 1.31), (o + 0.02, v + 0.03, 1.45), (o - 0.05, w + 0.03, 1.68), (f0 + 0.1, w, 1.68)]
            bent(K, [*pts, (f0 + 0.1, w - 0.10, 1.59)], 0.011, 0.07, 8, 4)
    pts = [(x, -1.58, 1.29), (x, -1.62, 1.45), (-0.45, -1.8, 1.5), (-0.6, -1.85, 1.68), (f0 + 0.1, -1.9, 1.6)]
    bent(K, pts, 0.011, 0.09, 8, 4)
    # low line on the east side with two orange drives
    K.mat("bareF").tube((0.36, -0.32, 0.42), (0.36, -2.42, 0.42), 0.04, 16)
    inset(K, cap_joint, (0.36, -0.30, 0.42), Y, k=0.8)
    inset(K, cap_joint, (0.36, -2.44, 0.42), -Y, k=0.8)
    for v in (-0.95, -1.85):
        inset(K, air_valve, (0.36, v, 0.42), Y, k=1.35, m="orange", along=True)
        inset(K, joint, (0.36, v - 0.3, 0.42), Y, k=0.8)
    for v in (-0.55, -1.5, -2.25):
        K.mat("black").beam((0.36, v, 0.2), (0.36, v, 0.345), 0.05)
        inset(K, pipe_clamp, (0.36, v, 0.42), Y, k=0.4)
    K.mat("bareF")
    bent(K, [(0.36, -1.35, 0.42), (0.36, -1.35, 0.72), (x + 0.04, -1.35, 0.72)], 0.03, 0.08, 14)
    # tubing side: a line with valves, relief valve and gauges, four thin tubes on slotted brackets
    K.mat("tubing")
    line(K, [(0.67, 0.14, 1.0), (0.67, -2.55, 1.0)], 0.02)
    inset(K, parts.lever_valve, (0.67, -0.33, 1.0), Y, k=1.15)
    inset(K, needle_valve, (0.67, -0.62, 1.0), Y, k=0.95)
    inset(K, regulator, (0.67, -1.30, 1.0), Y, k=0.95)
    inset(K, air_valve, (0.67, -2.05, 1.0), Y, k=0.9, m="blue", along=True)
    K.mat("tubing").tube((0.67, -1.02, 1.0), (0.67, -1.02, 1.08), 0.012, 10)
    inset(K, parts.relief_valve, (0.67, -1.02, 1.08), X, k=0.3)
    for v in (-0.80, -1.62, -2.28):
        small_gauge(K, (0.67, v, 1.02), Z, (1, -0.2, 0.2), 0.045)
    K.mat("tubing")
    for i, o in enumerate((0.60, 0.565, 0.53, 0.495)):
        w = -2.05 - 0.13 * i
        line(K, [(o, 0.12, 0.965), (o, w, 0.965), (o, w, 0.44)], 0.008, 0.04)
    bent(
        K, [(0.43, -2.5, 0.97), (0.43, 0.06, 0.97), (-0.08, 0.06, 0.97), (-0.08, 0.06, 0.78)], 0.012, 0.05, 8
    )
    rbox(K, (0.545, -2.24, 0.42), (0.16, 0.5, 0.05), 0.005)  # manifold block under them
    K.mat("black").beam((0.545, -2.24, 0.2), (0.545, -2.24, 0.4), 0.05)
    for v in (-0.06, -0.9, -1.75, -2.5):
        strut(K, (0.40, v, 0.948), (0.75, v, 0.948), Z)
        strut(K, (0.74, v, 0.02 if v > -0.1 else 0.2), (0.74, v, 0.91), -X)
        K.mat("zinc")
        rbox(K, (0.67, v, 0.985), (0.05, 0.024, 0.07), 0.003)
        for o in (0.60, 0.565, 0.53, 0.495, 0.43):
            rbox(K, (o, v, 0.965), (0.026, 0.024, 0.028), 0.003)
    # valve row across the north end with hoses down to a distributor, cable tray in front
    K.mat("bareF").tube((-0.76, 0.14, 0.98), (0.47, 0.14, 0.98), 0.03, 14)
    for o, d in ((-0.76, -X), (0.47, X)):
        inset(K, cap_joint, (o, 0.14, 0.98), d, k=0.6)
    K.mat("tubing")
    rbox(K, (-0.12, 0.31, 0.27), (1.15, 0.06, 0.07), 0.005)
    for i, o in enumerate((-0.52, -0.30, -0.16, 0.02, 0.18, 0.34)):
        if i % 2:
            inset(K, needle_valve, (o, 0.14, 0.98), X)
        else:
            inset(K, air_valve, (o, 0.14, 0.98), X, m="red" if i == 2 else "blue")
        q = o + 0.09
        hose(K, [(q, 0.16, 0.98), (q, 0.29, 0.98), (q, 0.31, 0.72), (q, 0.31, 0.31)], 0.011, 0.09)
    inset(K, steelwork.cable_tray, (-0.94, 0.45, 0.76), X, length=1.88, w=0.15)
    for o in (-0.8, 0.8):
        strut(K, (o, 0.45, 0.02), (o, 0.45, 0.76), Y)
        K.mat("steelD")
        rbox(K, (o, 0.45, 0.01), (0.14, 0.14, 0.016), 0.002)
        K.beam((o, 0.30, 0.27), (o, 0.45, 0.27), 0.03)
        K.beam((o * 0.5, 0.31, 0.27), (o * 1.02, 0.31, 0.27), 0.03)
    inset(K, parts.junction_box, (0.35, 0.56, 0.95), Y, k=0.5, m="grey")
    for u in (0.25, 0.45):
        strut(K, (u, 0.558, 0.72), (u, 0.558, 1.08), Y)
    # instrument panel on the frame's south side: gauges, regulators, valves, bulkhead below
    c, y = f1 - 0.19, s - 0.055
    K.mat("steel")
    rbox(K, (c, y, 1.66), (0.42, 0.012, 0.6), 0.003)
    K.mat("zinc")
    parts.corner_screws(K, (c, y - 0.006, 1.66), X * 0.19, Z * 0.28, -Y, 0.018)
    for i in range(3):
        u = c - 0.13 + 0.13 * i
        K.mat("tubing")
        line(K, [(u, y - 0.045, 1.88), (u, y - 0.045, 1.24)], 0.008, 0.03)
        small_gauge(K, (u, y - 0.045, 1.87), Z, -Y, 0.042)
        inset(K, needle_valve, (u, y - 0.045, 1.74), Z, -Y, k=0.5)
        inset(K, regulator, (u, y - 0.045, 1.58), Z, -Y, k=0.55)
        clip(K, (u, y - 0.045, 1.44), Z, 0.008, (u, y, 1.44))
        K.mat("label")
        plate(K, (u + 0.045, y - 0.0065, 1.66), X * 0.02, Z * 0.008, -Y, 0.001)
    K.mat("tubing")
    rbox(K, (c, y - 0.045, 1.22), (0.36, 0.05, 0.05), 0.004)
    K.mat("black").beam((c, y - 0.03, 1.2), (c, s, 1.06), 0.04)
    # woven hoses from a block on the south rail over to a block on a post
    K.mat("tubing")
    rbox(K, (-0.47, s, 1.10), (0.42, 0.05, 0.05), 0.004)
    rbox(K, (-0.47, s + 0.30, 0.86), (0.42, 0.05, 0.05), 0.004)
    K.mat("black").beam((-0.62, s + 0.30, 0.18), (-0.62, s + 0.30, 0.84), 0.05)
    for i in range(3):
        u, h = -0.33 - 0.13 * i, 1.38 + 0.05 * i
        hose(K, [(u, s, 1.12), (u, s, h), (u, s + 0.30, h), (u, s + 0.30, 0.88)], 0.016, 0.14)


@part
def feed_lines(K):
    """South end of a control skid that serves a generator: five cross lines on slanting combs, each with its
    valve; and the five supply tubes from the pipe rack to the north end. Frame of control_skid."""
    dy, dz = -0.1, 0.15
    up = unit(V(0, dy, dz))
    out = V(0, -up[2], up[1])  # away from the plane of the lines: to the south and down
    lines = (
        (0.05, "bareF", "red", False),
        (0.07, "black", "blue", True),
        (0.045, "bareF", "orange", True),
        (0.06, "black", "steelD", False),
        (0.04, "bareF", "blue", True),
    )
    for i, (r, m, cap, driven) in enumerate(lines):
        c = V(0, -2.72 + dy * i, 0.42 + dz * i)
        q = c + X * (-0.18 + 0.12 * (i % 3))
        core = 0.62 * r if m == "black" else r
        K.mat("bareF").tube(c - X * 0.9, c + X * 0.52, core, 16)
        if m == "black":  # insulated on both sides of the valve
            lagging(K, c - X * 0.83, q - X * 0.17, core, r)
            lagging(K, q + X * 0.17, c + X * 0.45, core, r)
        inset(K, cap_joint, c + X * 0.54, X, k=core / 0.05)
        inset(K, cap_joint, c - X * 0.92, -X, k=core / 0.05)
        if driven:
            inset(K, air_valve, q, X, out, k=max(1.1, core / 0.03), m=cap)
        elif cap == "red":
            inset(K, parts.gate_valve, q, X, out, k=core / 0.1, wheel="red")
        else:
            inset(K, parts.lever_valve, q, X, out, k=core / 0.02)
        for u in (-0.62, 0.40):
            K.mat("zinc")
            turn(K, [(-0.015, r + 0.006), (0.015, r + 0.006)], c + X * u, X, 18)
    a = V(0, -2.72, 0.42) - up * 0.22 - out * 0.09
    for u in (-0.62, 0.40):  # combs
        K.mat("black")
        K.beam(a + X * u, a + X * u + up * 1.12, 0.05, 0.05, up=out)
        K.beam(a + X * u + up * 0.1, (u, a[1] - 0.05, 0.0), 0.05)
        K.beam(a + X * u + up * 0.95, (u, a[1] - 0.53, 0.0), 0.05)
        K.beam((u, a[1] - 0.05, 0.10), (u, a[1] - 0.53, 0.10), 0.04)
        for v in (-0.05, -0.53):
            rbox(K, (u, a[1] + v, 0.008), (0.14, 0.14, 0.016), 0.002)
    for j, u in enumerate((-0.6, -0.44, 0.0, 0.16, 0.55)):  # supply tubes
        r = 0.022 + 0.012 * (j % 2)
        path = [(u, 1.05, 3.45), (u, 0.75, 3.1), (u, 0.7, 2.4), (u, -0.28, 2.2), (u, -0.28, 0.55)]
        K.mat("bareF")
        bent(K, [*path, (u, -0.62, 0.55)], r, 0.10, 12)
        for v, z in ((0.7, 2.66), (-0.28, 1.72)):
            inset(K, joint, (u, v, z), Z, k=r / 0.05)
        if j % 2 == 0:
            inset(K, parts.lever_valve, (u, -0.28, 1.35), Z, Y, k=r / 0.02)
        else:
            inset(K, needle_valve, (u, -0.28, 1.35), Z, Y, k=1.13)
        inset(K, cap_joint, (u, -0.64, 0.55), -Y, k=r / 0.05)
        K.mat("zinc")
        for z in (0.80, 2.02):
            turn(K, [(-0.014, r + 0.005), (0.014, r + 0.005)], (u, -0.28, z), Z, 12)
    for z in (0.80, 2.02):
        strut(K, (-0.86, -0.325, z), (0.62, -0.325, z), Y)
        K.mat("zinc")
        for u in (-0.82, 0.18):
            K.beam((u, -0.34, z), (u, -0.70, z), 0.03, 0.03)


# ---- gas generator

HEAD = 1.4  # centre of a generator's head above the manifold axis


def ray(a, z=0.0):
    """Unit vector at the angle a round the z axis, with an upward part."""
    return V(math.cos(a), math.sin(a), z)


def generator_body(K):
    """Nozzle, body, ring manifold and head of the generator."""
    K.mat("pipeB")
    turn(K, [(0.22, 0.335), (0.372, 0.328), (0.392, 0.30), (0.395, 0.215), (0.41, 0.205)], d=Z, n=36)
    K.tube((0, 0, 0.36), (0, 0, 0.58), 0.205, 32)
    inset(K, weld_ring, (0, 0, 0.425), Z, k=2.05)
    inset(K, parts.flange, (0, 0, 0.60), Z, k=0.82, m="jointF", bolts=12)
    K.mat("bareF")
    f, v = 0.70, 1.155  # foot, axis of the ring manifold
    low = [
        (f, 0.205),
        (f + 0.02, 0.215),
        (f + 0.06, 0.205),
        (f + 0.12, 0.186),
        (f + 0.26, 0.186),
        (f + 0.30, 0.2),
    ]
    turn(K, [*low, (f + 0.50, 0.2), (f + 0.56, 0.166), (f + 0.70, 0.166)], d=Z, n=40)
    torus(K, (0, 0, v), Z, 0.19, 0.083, 44, 16)
    for z, k in ((f + 0.10, 1.9), (f + 0.225, 1.87), (f + 0.59, 1.665), (f + 0.665, 1.665)):
        inset(K, weld_ring, (0, 0, z), Z, k=k)
    K.mat("tintF")
    turn(K, [(f + 0.60, 0.1672), (f + 0.655, 0.1672)], d=Z, n=40)
    K.mat("tubing")  # cooling jacket: thin ribs round the lower body
    for i in range(28):
        d = ray(2 * math.pi * i / 28)
        K.beam(d * 0.187 + Z * (f + 0.14), d * 0.187 + Z * (f + 0.195), 0.010, 0.010, up=d)
    for a in (0.9, 2.3, 3.9, 5.4):  # plugged ports on the ring
        K.mat("bareF")
        turn(K, [(0.262, 0.04), (0.278, 0.036), (0.30, 0.034)], (0, 0, v), ray(a), 16)
        K.mat("tubing")
        turn(K, [(0.30, 0.042), (0.325, 0.042), (0.325, 0.028), (0.345, 0.028)], (0, 0, v), ray(a), 6)
    # head: flange pair with long studs, drilled block, cover with a bow handle
    h = f + 0.70
    K.mat("jointF")
    turn(K, [(h, 0.166), (h, 0.222), (h + 0.004, 0.226), (h + 0.034, 0.226), (h + 0.038, 0.17)], d=Z, n=40)
    turn(K, [(h + 0.042, 0.17), (h + 0.042, 0.222), (h + 0.076, 0.226), (h + 0.08, 0.15)], d=Z, n=40)
    K.mat("zinc")
    studs(K, (0, 0, h + 0.04), Z, 0.200, 16, 0.04, 0.026)
    K.mat("castG")
    turn(K, [(h + 0.08, 0.128), (h + 0.15, 0.125), (h + 0.154, 0.108), (h + 0.20, 0.108)], d=Z, n=32)
    turn(K, [(h + 0.20, 0.13), (h + 0.204, 0.134), (h + 0.226, 0.134), (h + 0.23, 0.13)], d=Z, n=32)
    K.mat("jointF")
    turn(K, [(h + 0.23, 0.09), (h + 0.25, 0.085), (h + 0.262, 0.05)], d=Z, n=28)
    K.mat("zinc")
    parts.screws(K, (0, 0, h + 0.23), Z, 0.113, 12, 0.02)
    K.mat("tubing")
    w = h + 0.33
    bent(K, [(-0.05, 0, h + 0.25), (-0.05, 0, w), (0.05, 0, w), (0.05, 0, h + 0.25)], 0.01, 0.03, 8)
    # two transmitters with white dials on the west side, bright igniter behind them
    for dz, a in ((0.115, 3.7), (0.215, 3.35)):
        K.mat("tubing")
        neck = [(0.10, 0.02), (0.15, 0.02), (0.15, 0.014), (0.17, 0.014), (0.17, 0.022), (0.205, 0.022)]
        turn(K, neck, (0, 0, h + dz), ray(a), 10)
        dial(K, ray(a) * 0.245 + Z * (h + dz), (-0.35, -1, 0.05))
    K.mat("tubing")
    can = [(0.10, 0.028), (0.20, 0.028), (0.205, 0.04), (0.23, 0.04), (0.235, 0.03), (0.27, 0.052)]
    turn(K, [*can, (0.33, 0.058), (0.37, 0.05), (0.39, 0.02)], (0, 0, h + 0.15), unit(V(-1, 0.55, 0.06)), 24)
    # propellant inlets on the east side: elbows with flanges, small drives, woven hoses to the lower body
    for a, m in ((-0.5, "blue"), (0.55, "red")):
        d, z = ray(a), h + 0.115
        K.mat("bareF")
        bent(K, [d * 0.11 + Z * z, d * 0.42 + Z * z, d * 0.42 + Z * (h - 0.42)], 0.024, 0.07, 14)
        inset(K, joint, d * 0.19 + Z * z, d, k=0.5)
        inset(K, air_valve, d * 0.42 + Z * (h - 0.16), Z, d, k=0.82, m=m)
        inset(K, joint, d * 0.42 + Z * (h - 0.33), Z, k=0.5)
        hose(K, [d * 0.42 + Z * (h - 0.41), d * 0.42 + Z * (h - 0.55), d * 0.24 + Z * (h - 0.62)], 0.02, 0.08)
        K.mat("bareF")
        turn(K, [(0.18, 0.036), (0.225, 0.034), (0.25, 0.026)], (0, 0, h - 0.62), d, 14)
    # hooked thin tubes over the head, a loop of sleeved cables and one of tubing round it
    K.mat("tubing")
    for i, a in enumerate((0.1, 0.9, 1.7, 2.4, 4.3, 5.2)):
        d, t = ray(a), h + 0.40 + 0.05 * (i % 3)
        e = d * (0.30 + 0.02 * (i % 2)) + Z * (h - 0.05)
        line(
            K, [d * 0.09 + Z * (h + 0.225), d * 0.09 + Z * t, d * 0.29 + Z * t, e, e - Z * 0.35], 0.007, 0.05
        )
    for q, dz, m, w in (
        (0.285, 0.05, "sleeveF", 0.013),
        (0.30, 0.30, "sleeveF", 0.011),
        (0.315, -0.10, "tubing", 0.009),
    ):
        turns = np.linspace(0.3, 6.3, 14)
        pts = [ray(t) * q + Z * (h + dz + 0.03 * math.sin(3 * t + dz * 9)) for t in turns]
        K.mat(m)
        bent(K, pts, w, 0.07, 8, 3)
        K.mat("zinc")
        for p in pts[1::4]:
            K.beam(p, V(p[0] * 0.5, p[1] * 0.5, min(p[2], h + 0.21)), 0.014, 0.004)


def nitrogen_line(K, v):
    """Line to the ring manifold at height v: reducer, bellows between flanges, then insulated up to the
    rack."""
    K.mat("bareF")
    turn(K, [(0.245, 0.10), (0.30, 0.092), (0.33, 0.085), (0.54, 0.085)], (0, 0, v), Y, 26)
    K.tube((0, 0.83, v), (0, 1.38, v), 0.085, 26)
    folds = [(0.52, 0.09), (0.545, 0.09)]
    for i in range(9):
        folds += [(0.555 + 0.028 * i, 0.088), (0.562 + 0.028 * i, 0.112), (0.572 + 0.028 * i, 0.112)]
    turn(K.mat("tubing"), [*folds, (0.81, 0.088), (0.815, 0.092), (0.845, 0.09)], (0, 0, v), Y, 28)
    for y in (0.42, 1.18):
        inset(K, parts.flange, (0, y, v), Y, k=0.34, m="jointF", bolts=8)
    for a in (0.6, 2.7, 4.8):  # tie rods across the bellows
        d = V(math.cos(a), 0, math.sin(a)) * 0.150
        K.mat("zinc").tube(d + V(0, 0.36, v), d + V(0, 1.24, v), 0.007, 8)
        for y, w in ((0.36, -1), (1.24, 1)):
            nut(K, d + V(0, y, v), (0, w, 0), 0.022, 0.2)
            K.beam(d * 0.55 + V(0, y, v), d * 1.12 + V(0, y, v), 0.03, 0.01, up=Y)
    insulated(K, [(0, 1.36, v), (0, 4.25, v), (0, 4.25, 2.28), (0, 6.6, 2.28)], 0.085, 0.115, 0.30)
    inset(K, parts.clamp_band, (0, 2.4, v), Y, k=0.47)
    inset(K, pipe_label, (0, 1.95, v), Y, (-1, 0, 0.5), k=1.18)


def generator_stand(K, g):
    """Black stand with clamps for the ring manifold, two grey boxes on its front rail and their cables."""
    top = 0.84
    K.mat("black")
    for s in (-1, 1):
        low, knee, back = V(s * 0.38, -1.03, g + 0.1), V(s * 0.31, -0.68, top), V(s * 0.31, 0.5, top)
        K.beam(low, knee, 0.12, 0.12)
        K.beam(knee - V(0, 0.06, 0), back + V(0, 0.05, 0), 0.09, 0.13)
        K.beam(back, (s * 0.38, 0.55, g + 0.1), 0.10)
        K.beam(low - V(0, 0.12, 0.04), (s * 0.38, 0.72, g + 0.06), 0.12, 0.1)
        K.beam((low + knee) / 2, knee + V(0, 0.45, 0), 0.07)
        for p, d in ((knee, 1), (back, -1)):
            rib(K, p + V(0, 0.05 * d, -0.065), (0, d, 0), -Z, 0.18, 0.18)
        for y in (-1.08, 0.62):
            K.mat("steelD")
            rbox(K, (s * 0.38, y, g + 0.01), (0.26, 0.24, 0.02), 0.003)
            K.mat("zinc")
            for w in (-1, 1):
                nut(K, (s * 0.38 + w * 0.095, y, g + 0.02), Z, 0.036, 1.1)
        K.mat("black")  # clamp of the ring manifold on the rail
        rbox(K, (s * 0.27, 0, top + 0.09), (0.16, 0.14, 0.05), 0.006)
        rbox(K, (s * 0.31, 0, top + 0.16), (0.03, 0.12, 0.24), 0.004)
        rbox(K, (s * 0.27, 0, top + 0.39), (0.12, 0.12, 0.03), 0.004)
        rbox(K, (s * 0.31, 0, top + 0.33), (0.03, 0.12, 0.14), 0.004)
        K.mat("zinc")
        for y in (-0.04, 0.04):
            nut(K, (s * 0.325, y, top + 0.14), (s, 0, 0), 0.026, 0.8)
        K.mat("black")
    for y, z, w in ((-0.68, top + 0.02, 0.11), (-0.98, g + 0.5, 0.07), (0.42, top, 0.08)):
        K.beam((-0.36, y, z), (0.36, y, z), w)
    for s in (-0.19, 0.18):
        inset(K, parts.junction_box, (s, -0.735, top + 0.03), -Y, k=0.6, m="grey")
        K.mat("sleeveF" if s < 0 else "rubber")
        for w in (-0.05, 0.03):
            path = [(s + w, -0.80, top - 0.12), (s + w, -0.80, top - 0.30), (s * 0.6 + w, -0.45, top - 0.32)]
            bent(K, [*path, (s * 0.75 + w, -0.28, top + 0.1), (s * 0.9 + w, -0.27, 1.42)], 0.011, 0.09, 8, 4)


def control_boxes(K, g):
    """Two control boxes on two posts with a cable ladder, west of the generator."""
    x, y = -0.84, -0.47
    K.mat("black")
    for s in (-0.32, 0.32):
        K.beam((x + s, y, g + 0.09), (x + s, y, g + 2.5), 0.08)
        K.beam((x + s, y - 0.45, g + 0.05), (x + s, y + 0.45, g + 0.05), 0.1)
        for w in (-0.4, 0.4):
            K.mat("black").beam((x + s, y + w, g + 0.08), (x + s, y, g + 0.6), 0.05)
            K.mat("zinc")
            nut(K, (x + s, y + w * 1.06, g + 0.1), Z, 0.03, 1.0)
        K.mat("black")
    for z in (0.7, 1.78, 2.40):
        K.beam((x - 0.32, y, g + z), (x + 0.32, y, g + z), 0.06)
    for s in (-0.2, 0.2):
        q = V(x + s, y + 0.10, g + 1.68)
        K.mat("dark")
        rbox(K, q + V(0, 0.12, 0.43), (0.38, 0.25, 0.85), 0.012)
        rbox(K, q + V(0, 0.255, 0.43), (0.35, 0.02, 0.80), 0.006)
        rbox(K, q + V(0, 0.13, 0.862), (0.42, 0.31, 0.014), 0.003)
        K.beam(q + V(0, -0.03, 0.05), q + V(0, -0.03, 0.78), 0.2, 0.08)
        K.mat("zinc")
        for z in (0.12, 0.43, 0.74):
            K.tube(q + V(-0.165, 0.27, z - 0.03), q + V(-0.165, 0.27, z + 0.03), 0.010, 8)
        rbox(K, q + V(0.13, 0.275, 0.43), (0.03, 0.02, 0.13), 0.004)
        K.mat("label")
        plate(K, q + V(-0.02, 0.2655, 0.70), X * 0.07, Z * 0.018, Y, 0.001)
        K.mat("yellow")
        plate(K, q + V(0.02, 0.2655, 0.55), X * 0.025, Z * 0.025, Y, 0.001)
        for w in (-0.1, 0.0, 0.1):
            K.mat("tubing")
            turn(K, [(0, 0.02), (0.02, 0.02), (0.02, 0.016), (0.045, 0.016)], q + V(w, 0.1, 0), -Z, 6)
            K.mat("rubber")
            u = w * 0.8 - s * 0.45
            path = [q + V(w, 0.1, -0.03), q + V(w, 0.1, -0.16), q + V(u, -0.13, -0.3), q + V(u, -0.13, -1.5)]
            bent(K, path, 0.011, 0.08, 7, 4)
    inset(K, steelwork.cable_tray, (x, y - 0.07, g + 0.08), Z, (0, -1, 0), length=1.6, w=0.4)


@part
def generator(K):
    """Methalox gas generator on its nozzle, with the nitrogen line, the black stand, boxes and two control
    boxes. Origin on the axis of the gas manifold (radius 0.37), 0.75 m above the ground; z up, y north.

    Outline from pictures of a bare generator on a trailer and of a head at close range: flared foot, thick
    ring manifold with a flanged inlet and plugged ports, neck with heat tint, bolted head with two round
    transmitters, an igniter with a bright round end, white hose. The order of the small parts is a guess."""
    g = -0.75
    generator_body(K)
    c = V(0, 0, HEAD)  # white hose with a flange at its free end, on the east side
    path = [c + V(0.13, 0.0, 0.16), c + V(0.36, -0.22, 0.10), c + V(0.45, -0.62, -0.25)]
    hose(K, [*path, c + V(0.54, -1.02, -0.52), c + V(0.55, -1.1, -0.75)], 0.036, 0.2, "white")
    inset(K, joint, c + V(0.55, -1.1, -0.78), Z, k=0.72)
    nitrogen_line(K, 1.155)
    generator_stand(K, g)
    control_boxes(K, g)


# ---- pipe racks


@part
def pipe_clamp(K, m="zinc"):
    """Light U-bolt over a pipe of radius R = 0.1 with its saddle plate and nuts; x = pipe, the beam is
    below."""
    q = 0.108
    K.mat(m)
    arc = [(0, q * math.cos(w), q * math.sin(w)) for w in np.linspace(0, math.pi, 10)]
    bent(K, [(0, q, -0.145), *arc, (0, -q, -0.145)], 0.0075, 0.001, 5, 1)
    for s in (-1, 1):
        for z in (-0.106, -0.142):
            turn(K, [(0, 0.017), (0.016, 0.017)], (0, s * q, z), Z, 6)
    K.mat("steelD")
    K.cbox((0, 0, -0.114), (0.065, 0.29, 0.014))


def bow(K, r0, r1, lo, hi, w, n):
    """Bent plate round the x axis: radii r0 to r1, angles lo to hi (degrees from +y), half width w."""
    v, f = [], []
    for i in range(n + 1):
        a = math.radians(lo + (hi - lo) * i / n)
        v += [(x, q * math.cos(a), q * math.sin(a)) for q in (r0, r1) for x in (-w, w)]
    for i in range(n):
        a, b = 4 * i, 4 * i + 4
        f += [(a, a + 1, b + 1, b), (a + 2, a + 3, b + 3, b + 2)]
        f += [(a, a + 2, b + 2, b), (a + 1, a + 3, b + 3, b + 1)]
    K.add(v, [*f, (0, 1, 3, 2), (4 * n, 4 * n + 1, 4 * n + 3, 4 * n + 2)])


@part
def cradle(K, h=0.36, m="black"):
    """Cradle of an insulated pipe of radius R = 0.25 on a beam whose top is h below the axis: bent plate,
    web, foot with bolts, flat steel band with lugs. x = along the pipe."""
    R = 0.25
    K.mat(m)
    bow(K, R + 0.002, R + 0.012, -145, -35, 0.16, 8)
    K.cbox((0, 0, (-h - R) / 2), (0.28, 0.02, h - R + 0.01))
    for x in (-0.11, 0.11):
        K.cbox((x, 0, (-h - R) / 2 + 0.01), (0.012, 0.24, h - R))
    rbox(K, (0, 0, -h + 0.007), (0.32, 0.36, 0.014), 0.002)
    K.mat("zinc")
    bow(K, R + 0.003, R + 0.007, -36, 216, 0.03, 18)
    for s in (-1, 1):
        p = V(0, s * (R + 0.025) * math.cos(0.62), -(R + 0.025) * math.sin(0.62))
        rbox(K, p, (0.06, 0.05, 0.014), 0.002)
        turn(K, [(-0.03, 0.007), (0.03, 0.007)], p, Z, 6)
        turn(K, [(0.007, 0.014), (0.02, 0.014)], p, Z, 6)
        for x in (-0.12, 0.12):
            nut(K, (x, s * 0.15, -h + 0.014), Z, 0.03, 0.5)


@part
def stool(K, h=0.3, m="black"):
    """Stool that lifts a bare pipe of radius R = 0.1 to h above a beam: foot, short channel, clamp."""
    K.mat(m)
    top = -0.121
    rbox(K, (0, 0, -h + 0.007), (0.16, 0.30, 0.014), 0.002)
    K.beam((0, 0, -h + 0.01), (0, 0, top - 0.012), 0.10, 0.012, up=Y)
    for s in (-1, 1):
        K.beam((s * 0.045, 0, -h + 0.01), (s * 0.045, 0, top - 0.012), 0.012, 0.12, up=Y)
    rbox(K, (0, 0, top - 0.007), (0.14, 0.31, 0.014), 0.002)
    inset(K, pipe_clamp, (0, 0, 0))
    K.mat("zinc")
    for s in (-1, 1):
        nut(K, (0, s * 0.115, -h + 0.014), Z, 0.03, 0.5)


@part
def node_plate(K, w=0.42, h=0.46, m="black"):
    """Octagonal gusset at a node of a truss, welded on; it lies in the x-z plane."""
    c = 0.13
    q = [(-w / 2, -h / 2 + c), (-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c)]
    q += [(-x, -z) for x, z in q]
    rims = [(i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i) for i in range(8)]
    v = [(x, y, z) for y in (-0.008, 0.008) for x, z in q]
    K.mat(m).add(v, [tuple(range(8)), tuple(range(8, 16)), *rims])


@part
def rack_truss(K, L=6.58, w=2.62, h=1.43):
    """One box truss of the main rack: chords, posts, cross beams, braces with their gussets, end plates,
    bolted joints, lifting eyes, stencilled mark. x = along it from the west end, y = to the north, z = 0 is
    the axis of the lower chords."""
    front = (((1.35, 0.2), (1.95, 3.15), (4.6, 3.4), (5.15, 6.4)), (1.5, L - 1.6))
    rear = (((1.6, 0.2), (1.75, 3.2), (4.75, 3.4), (4.9, 6.4)), ())
    for y, s, (braces, posts) in ((0, -1, front), (w, 1, rear)):
        K.mat("black")
        for z in (0, h):
            K.beam((0, y, z), (L, y, z), 0.22, 0.24)
        for x in (0, L):
            K.beam((x, y, 0), (x, y, h), 0.2)
        for x in posts:
            K.beam((x, y, 0), (x, y, h), 0.16)
        for p, q in braces:
            K.beam((p, y, h - 0.1), (q, y, 0.1), 0.13, 0.13)
        out = s * 0.088
        for x, z in ((0.20, 0.24), (3.28, 0.22), (L - 0.20, 0.24)):  # nodes on the lower chord
            inset(K, node_plate, (x, y + out, z), w=0.72 if 1 < x < 5 else 0.42)
        for x in ((braces[0][0] + braces[1][0]) / 2, (braces[2][0] + braces[3][0]) / 2):
            inset(K, node_plate, (x, y + out, h - 0.22), w=0.86 if s < 0 else 0.62)
        for x, i in ((0, -1), (L, 1)):  # end plates of the chords, stiffeners in the corners
            for z in (0, h):
                K.mat("black")
                rbox(K, (x + i * 0.106, y, z), (0.016, 0.26, 0.30), 0.002)
                K.mat("zinc")
                for a in (-0.07, 0.07):
                    nut(K, (x + i * 0.114, y + a, z), X * i, 0.034, 0.6)
            K.mat("zinc")
            for a in (-0.05, 0.05):
                for z in (h - 0.27, h - 0.37):
                    nut(K, (x + a, y + s * 0.1, z), Y * s, 0.032, 0.5)
        for x in (0.75, L - 0.75):
            inset(K, eye_nut, (x, y, h + 0.12), k=1.3)
    for i in range(4):  # cross beams: open sections between bolted cleats
        x = L * i / 3
        for z, b in ((h - 0.01, 0.2), (0, 0.18)):
            K.mat("black").beam((x, 0.1, z), (x, w - 0.1, z), 0.012, 0.2)
            for t in (-0.094, 0.094):
                K.beam((x, 0.1, z + t), (x, w - 0.1, z + t), b, 0.012)
            if 0 < i < 3:
                for y, s in ((0.11, 1), (w - 0.11, -1)):
                    K.mat("black")
                    rbox(K, (x, y + s * 0.007, z), (0.20, 0.014, 0.17), 0.002)
                    K.mat("zinc")
                    for a in (-0.06, 0.06):
                        nut(K, (x + a, y + s * 0.014, z), Y * s, 0.03, 0.4)
    K.mat("label")
    for i in range(7):  # stencilled part number, as bars
        plate(K, (2.3 + 0.07 * i, -0.1112, h + 0.01), X * (0.022 if i % 3 else 0.012), Z * 0.03, -Y, 0.0004)


@part
def rack_post(K, h=3.1):
    """Column of the main rack: pedestal, anchored foot, I section with a bolted splice, stiffened head plate,
    yellow mark, conduit with a box, earth strap. z = 0 on the ground; the front faces -y."""
    K.mat("concL")
    rbox(K, (0, 0, 0.01), (0.75, 0.75, 0.22), 0.025)
    inset(K, steelwork.column_foot, (0, 0, 0.12), k=0.95)
    K.mat("black").ibeam((0, 0, 0.15), (0, 0, h - 0.02), 0.3, 0.3)
    inset(K, splice_plate, (0, 0, 1.45), w=0.42, long=True)
    K.mat("black")
    rbox(K, (0, 0, h - 0.012), (0.36, 0.36, 0.024), 0.003)
    for s in (-1, 1):
        K.mat("black")
        rib(K, (0, s * 0.02, h - 0.024), Y * s, -Z, 0.12, 0.22)
        K.mat("zinc")
        for a in (-0.11, 0.11):
            nut(K, (a, s * 0.165, h - 0.024), -Z, 0.03, 0.5)
    K.mat("yellow")
    rbox(K, (0, -0.151, 0.95), (0.302, 0.004, 0.36), 0.001)
    K.mat("zinc").tube((0.09, -0.172, 0.13), (0.09, -0.172, h - 0.1), 0.016, 8)
    for z in (0.6, 1.70, 2.6):
        rbox(K, (0.09, -0.162, z), (0.07, 0.024, 0.025), 0.002)
    inset(K, parts.junction_box, (0.05, -0.152, 2.05), -Y, k=0.42, m="grey", glands=2)
    K.mat("rubber")
    K.pipe([(-0.12, 0.155, 0.32), (-0.16, 0.24, 0.26), (-0.22, 0.32, 0.12)], 0.008, 6)


@part
def tier_bracket(K):
    """Bracket of the front tier: arm with a bolted end plate, knee, stop plate, clamps for one pipe of
    radius 0.11 at y = -0.66 and two of 0.03. Origin on the chord's axis at the height of the big pipe's
    axis; y = north."""
    K.mat("black")
    K.beam((0, -0.11, -0.17), (0, -1.2, -0.17), 0.09, 0.09)
    K.beam((0, -0.10, -0.46), (0, -0.82, -0.2), 0.06)
    rbox(K, (0, -0.118, -0.17), (0.20, 0.016, 0.24), 0.002)
    rbox(K, (0, -0.118, -0.47), (0.14, 0.016, 0.14), 0.002)
    rbox(K, (0, -1.2, -0.15), (0.10, 0.012, 0.16), 0.002)
    rib(K, (0, -0.126, -0.125), -Y, Z, 0.10, 0.07)
    K.mat("zinc")
    for a in (-0.07, 0.07):
        for z in (-0.08, -0.25):
            nut(K, (a, -0.126, z), -Y, 0.026, 0.6)
    inset(K, pipe_clamp, (0, -0.66, 0), k=1.1)
    for y in (-0.85, -1.07):
        K.mat("black").cbox((0, y, -0.095), (0.05, 0.12, 0.065))
        inset(K, pipe_clamp, (0, y, -0.03), k=0.3)


@part
def cap_plate(K, w=0.44, m="black"):
    """Cap on top of a hall column with stiffeners below; z = 0 on the column's end."""
    K.mat(m)
    rbox(K, (0, 0, 0.012), (w, w + 0.02, 0.026), 0.003)
    for d in (1, -1):
        rib(K, (0, d * 0.02, 0), Y * d, -Z, w / 2 - 0.03, 0.16)


# ---- upright valve stations of the pipe hall


@part
def hall_station(K, m="blue", size=1.0):
    """Remote valve in an upright line of radius R = 0.1 (axis z): ball valve between flanges, drive on its
    side towards y, bypass with a needle valve, tap with a gauge. size = drive compared with the pipe."""
    inset(K, parts.ball_body, (0, 0, 0), Z, Y)
    inset(K, cap_drive, (0, 0.2 + 0.27 * size, 0), Z, Y, k=size, m=m)
    for z in (-0.36, 0.36):
        inset(K, weld_ring, (0, 0, z), Z)
    K.mat("tubing")
    line(
        K, [(0.06, -0.05, -0.42), (0.19, -0.13, -0.42), (0.19, -0.13, 0.42), (0.06, -0.05, 0.42)], 0.010, 0.05
    )
    inset(K, needle_valve, (0.19, -0.13, 0.05), Z, (1, -0.6, 0), k=0.8)
    K.mat("tubing")
    turn(K, [(0.095, 0.02), (0.13, 0.018), (0.13, 0.011), (0.17, 0.011)], (0, 0, 0.45), -X, 10)
    small_gauge(K, (-0.16, 0, 0.45), Z, (-0.5, -1, 0.1), 0.05)
