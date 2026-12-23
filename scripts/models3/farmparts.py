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
        "tagG": (0.05, 0.33, 0.28),  # green tags and pilot wires of the gas panels
        "gasRust": (0.50, 0.34, 0.22),  # rusty welds and post edges of the gas store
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
        "tagG": materials.surf(0.5, 1.0, (0.05, 0.05, 0.05), 0.05),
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


def put(K, piece, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0, **look):
    """Places a copy in the farm, or draws the part when K is itself drawing one: copies inside a part are
    lost."""
    if isinstance(K, FarmKit):
        piece(K, at, x, z, k, **look)
    else:
        inset(K, piece, at, x, z, k, **look)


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
    K.mat("yellow")
    plate(K, (-0.0375, 0.0, 0.14), Y * 0.03, Z * 0.008, -X, 0.001)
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
    put(K, foot, p + Z * z0, k=max(0.6, min(1.3, 0.55 + w * 4)))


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
        put(K, pipe_clamp, p, d, k=r / 0.1)
        return
    top = p[2] - 1.64 * r
    put(K, parts.shoe, p, d, k=r / 0.25, m="steelD")
    q = p * V(1, 1, 0)
    K.mat(m)
    K.beam(q + Z * (top - 0.012), q + Z * top, 1.5 * r, 1.7 * r, up=side)
    K.ibeam(q + Z * ground, q + Z * (top - 0.012), 0.75 * r, 0.8 * r)
    put(K, foot, q + Z * ground, d, k=1.5 * r / 0.25)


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
    # supply tubes; three end on the lines of the skid below them, two are capped
    for j, (u, foot) in enumerate(((-0.61, 0.98), (-0.4, 0.98), (-0.08, 0.72), (0.16, None), (0.55, None))):
        r = 0.022 + 0.012 * (j % 2)
        path = [(u, 1.05, 3.45), (u, 0.75, 3.1), (u, 0.7, 2.4), (u, -0.28, 2.2), (u, -0.28, foot or 0.55)]
        K.mat("bareF")
        bent(K, path if foot else [*path, (u, -0.62, 0.55)], r, 0.10, 12)
        for v, z in ((0.7, 2.66), (-0.28, 1.72)):
            inset(K, joint, (u, v, z), Z, k=r / 0.05)
        if j % 2 == 0:
            inset(K, parts.lever_valve, (u, -0.28, 1.35), Z, Y, k=r / 0.02)
        else:
            inset(K, needle_valve, (u, -0.28, 1.35), Z, Y, k=1.13)
        if foot is None:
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
    # purge ring round the neck: hooked thin tubes lead from it over the edge into the head, and its supply
    # comes from the nitrogen line
    ring, q = h - 0.10, 0.315
    K.mat("tubing")
    torus(K, (0, 0, ring), Z, q, 0.009, 44, 8)
    for i, a in enumerate((0.1, 0.9, 1.7, 2.2, 4.3, 5.2)):
        d, t = ray(a), h + 0.40 + 0.05 * (i % 3)
        line(K, [d * 0.09 + Z * (h + 0.225), d * 0.09 + Z * t, d * q + Z * t, d * q + Z * ring], 0.007, 0.05)
        turn(K, [(-0.012, 0.014), (0.02, 0.014), (0.022, 0.011), (0.034, 0.011)], d * q + Z * ring, Z, 6)
    d = ray(1.2) * q + Z * ring
    line(K, [d, d + Z * 0.12, (d[0], 0.95, ring + 0.12), (0, 0.95, ring + 0.12), (0, 0.95, v)], 0.008, 0.05)
    turn(K, [(0.08, 0.022), (0.10, 0.022), (0.102, 0.015), (0.125, 0.015)], (0, 0.95, v), Z, 6)
    K.mat("zinc")
    for a in (0.5, 2.0, 3.55, 5.0):
        K.beam(ray(a) * (q + 0.012) + Z * ring, ray(a) * 0.16 + Z * ring, 0.014, 0.004)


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
    # cables of the boxes: the left one reads the two transmitters, the right one switches the inlet valves
    a, b = top - 0.12, top - 0.30
    for m, path in (
        ("sleeveF", [(-0.16, -0.40, b), (-0.16, -0.36, 1.36), (-0.21, -0.145, 1.36), (-0.208, -0.132, 1.45)]),
        (
            "sleeveF",
            [
                (-0.235, -0.42, b),
                (-0.235, -0.38, 1.3),
                (-0.3, -0.2, 1.42),
                (-0.262, -0.06, 1.44),
                (-0.243, -0.052, 1.55),
            ],
        ),
        ("rubber", [(0.21, -0.40, b), (0.21, -0.34, 1.0), (0.40, -0.27, 1.06), (0.4585, -0.2505, 1.21)]),
        (
            "rubber",
            [
                (0.15, -0.46, b),
                (0.17, -0.44, 0.98),
                (0.47, -0.42, 0.98),
                (0.47, 0.27, 0.98),
                (0.4454, 0.2731, 1.21),
            ],
        ),
    ):
        u = {-0.16: -0.16, -0.235: -0.24, 0.21: 0.21, 0.15: 0.13}[path[0][0]]
        lead(K, [(u, -0.80, a), (u, -0.80, b), *path], 0.011, m=m, bend=0.07)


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


# ---- white return pipes and their valves


@part
def gear_drive(K, m="driveF"):
    """Worm gear box with a handwheel on its side, on a round foot at z = -0.15; the wheel faces -y."""
    K.mat(m)
    turn(K, [(-0.15, 0.13), (-0.125, 0.13), (-0.122, 0.09), (-0.09, 0.09)], d=Z, n=20)
    turn(K, [(-0.09, 0.15), (0.03, 0.15), (0.05, 0.135), (0.055, 0.05), (0.075, 0.045)], d=Z, n=24)
    rbox(K, (0.1, -0.02, -0.03), (0.16, 0.24, 0.12), 0.012)
    turn(K, [(0.12, 0.05), (0.16, 0.05), (0.165, 0.03), (0.2, 0.03)], (0.13, 0, -0.03), -Y, 16)
    K.mat("zinc")
    for i in range(8):
        a = ray(math.pi / 4 * i)
        nut(K, a * 0.112 + Z * -0.125, Z, 0.02, 0.4)
        turn(K, [(0.05, 0.009), (0.058, 0.009)], a * 0.12, Z, 6)
    K.mat("tubing").tube((0.13, -0.19, -0.03), (0.13, -0.33, -0.03), 0.014, 10)
    keep = K.T
    K.T = keep @ np.array([[1, 0, 0, 0.13], [0, 0, -1, -0.31], [0, 1, 0, -0.03], [0, 0, 0, 1.0]])
    parts.handwheel(K, (0, 0, 0), 0.19, 0.012)
    K.T = keep
    K.mat("yellow")
    rbox(K, (0, 0, 0.082), (0.1, 0.022, 0.014), 0.003)
    K.mat("label")
    plate(K, (0.1, -0.1402, -0.01), X * 0.05, Z * 0.02, -Y, 0.001)


@part
def low_saddle(K, R=0.55, h=0.77):
    """Low concrete support of a large pipe of radius R close to the ground: rubber bed, steel strap, anchors.
    x = pipe, z = 0 on the pipe's axis, the ground is at -h."""
    top, y = -0.8 * R, 0.855 * R
    K.mat("concL")
    rbox(K, (0, 0, (top - h - 0.09) / 2), (0.42, 2 * R + 0.26, top + h + 0.09), 0.025)
    K.mat("rubber")
    bow(K, R + 0.001, R + 0.018, -132, -48, 0.17, 8)
    K.mat("zinc")
    bow(K, R + 0.002, R + 0.010, -35, 215, 0.045, 28)
    for s in (-1, 1):
        rbox(K, (0, s * y, (top - 0.53 * R) / 2), (0.09, 0.03, -0.53 * R - top + 0.01), 0.003)
        rbox(K, (0, s * (y + 0.05), top + 0.006), (0.13, 0.16, 0.014), 0.003)
        for x in (-0.04, 0.04):
            nut(K, (x, s * (y + 0.075), top + 0.013), Z, 0.03, 0.9)


@part
def crest_vent(K):
    """Vent valve on top of an arch: flanged nozzle, angle body with a hooded outlet to +x, bolted bonnet,
    blue air cylinder with tie rods, solenoid block and two looped air hoses. z = 0 on the pipe; 0.8 m
    high."""
    K.mat("castG")
    turn(K, [(-0.05, 0.1), (0.05, 0.1), (0.07, 0.115)], d=Z, n=24)
    inset(K, loose_flange, (0, 0, 0.13), Z)
    turn(K, [(0.15, 0.11), (0.2, 0.15), (0.27, 0.165), (0.33, 0.15), (0.345, 0.12)], d=Z, n=28)
    turn(K, [(0.12, 0.075), (0.26, 0.07)], (0, 0, 0.26), X, 20)
    inset(K, joint, (0.29, 0, 0.26), X, k=1.3)
    K.mat("bareF")
    bent(K, [(0.3, 0, 0.26), (0.44, 0, 0.26), (0.44, 0, 0.12)], 0.062, 0.08, 16, 6)
    K.mat("zinc")
    turn(K, [(0, 0.07), (0.03, 0.07)], (0.44, 0, 0.125), -Z, 16)
    K.mat("castG")
    for z in (0.345, 0.372):
        turn(K, [(0, 0.165), (0.022, 0.165)], (0, 0, z), Z, 28)
    K.mat("zinc")
    through(K, (0, 0, 0.37), Z, 0.143, 8, 0.025, 0.02)
    K.mat("tubing").tube((0, 0, 0.39), (0, 0, 0.46), 0.03, 12)
    K.mat("driveF")
    for i in range(4):
        a = ray(math.pi / 4 + math.pi / 2 * i)
        K.tube(a * 0.1 + Z * 0.39, a * 0.1 + Z * 0.45, 0.014, 8)
    K.mat("blue")
    for z in (0.45, 0.735):
        turn(K, [(0, 0.17), (0.004, 0.176), (0.028, 0.176), (0.032, 0.17)], (0, 0, z), Z, 28)
    turn(K, [(0.48, 0.152), (0.737, 0.152)], d=Z, n=28)
    turn(K, [(0.767, 0.07), (0.785, 0.066), (0.79, 0.05)], d=Z, n=20)
    K.mat("zinc")
    for i in range(6):
        a = ray(math.pi / 3 * i + 0.3)
        K.tube(a * 0.163 + Z * 0.46, a * 0.163 + Z * 0.76, 0.007, 6)
        nut(K, a * 0.163 + Z * 0.767, Z, 0.022, 0.4)
    K.mat("tubing")
    rbox(K, (-0.03, -0.185, 0.6), (0.1, 0.05, 0.12), 0.006)
    turn(K, [(0.79, 0.012), (0.83, 0.012)], d=Z, n=8)
    K.mat("rubber")
    rbox(K, (0.055, -0.185, 0.61), (0.06, 0.045, 0.05), 0.006)
    for s in (-1, 1):
        a = [(s * 0.05 - 0.03, -0.205, 0.6 + 0.03 * s), (s * 0.24, -0.28, 0.62), (s * 0.40, -0.25, 0.42)]
        b = [(s * 0.38, -0.2, 0.1), (s * 0.22, -0.12, 0.02), (s * 0.12, -0.06, 0.06)]
        K.mat("sleeveF" if s > 0 else "rubber")
        bent(K, [*a, *b], 0.012, 0.1, 8, 5)
    K.mat("label")
    plate(K, (0, -0.1525, 0.7), X * 0.05, Z * 0.018, -Y, 0.001)


@part
def bridge_valve(K, m="blue", span=0.22):
    """Valve in a small pipe that comes out of the ground and goes back into it. Origin on the ground, x =
    along the pipe, 0.3 m to its axis."""
    z = 0.30
    K.mat("bareF")
    bent(K, [(-span, 0, -0.03), (-span, 0, z), (span, 0, z), (span, 0, -0.03)], 0.035, 0.06, 16, 6)
    inset(K, parts.ball_body, (0, 0, z), k=0.35)
    inset(K, cap_drive, (0, 0, z + 0.07 + 0.135), Y, k=0.5, m=m)
    for x in (-span, span):
        inset(K, joint, (x, 0, 0.11), Z, k=0.7)
        K.mat("concL")
        turn(K, [(-0.02, 0.11), (0.02, 0.1), (0.022, 0.045)], (x, 0, 0), Z, 20)
        K.mat("rubber")
        turn(K, [(0.02, 0.046), (0.034, 0.042), (0.036, 0.035)], (x, 0, 0), Z, 16)


@part
def hairpin(K, span=0.6, h=1.47):
    """Tall loop of a pipe of radius 0.05 out of the ground and back: flanged joint in each leg, brace with
    clamps, vent on top, collars in the ground. Legs at x = 0 and x = span."""
    K.mat("bareF")
    bent(K, [(0, 0, -0.03), (0, 0, h), (span, 0, h), (span, 0, -0.03)], 0.05, 0.11, 18, 7)
    for x in (0, span):
        inset(K, joint, (x, 0, 0.52), Z)
        for z in (0.24, 1.2):
            inset(K, weld_ring, (x, 0, z), Z, k=0.5)
        inset(K, pipe_clamp, (x, 0, 0.9), Z, Y, k=0.5)
        K.mat("concL")
        turn(K, [(-0.02, 0.15), (0.025, 0.14), (0.027, 0.06)], (x, 0, 0), Z, 20)
        K.mat("rubber")
        turn(K, [(0.025, 0.062), (0.04, 0.056), (0.042, 0.05)], (x, 0, 0), Z, 16)
    strut(K, (-0.1, -0.085, 0.9), (span + 0.1, -0.085, 0.9), -Y)
    K.mat("tubing")
    turn(K, [(0.045, 0.02), (0.075, 0.02), (0.077, 0.013), (0.15, 0.013)], (span / 2, 0, h), Z, 10)
    inset(K, needle_valve, (span / 2, 0, h + 0.14), Z, Y, k=0.6)
    turn(K, [(0.17, 0.013), (0.2, 0.013), (0.202, 0.018), (0.225, 0.018)], (span / 2, 0, h), Z, 6)


def header_outlet(K, y, x0, s, i):
    """One outlet of the return manifold: welded boss, tube with a valve and unions, bend down to the drain.
    Returns whether an air drive turns the valve."""
    z = 0.72
    K.mat("castG")
    turn(K, [(0.066, 0.036), (0.088, 0.028), (0.112, 0.024), (0.114, 0.016)], (x0, y, z), X * s, 14)
    K.mat("bareF")
    bent(K, [(x0 + 0.1 * s, y, z), (x0 + 0.5 * s, y, z), (x0 + 0.5 * s, y, 0.2)], 0.016, 0.05, 12, 5)
    K.mat("tubing")
    for x in (0.175, 0.405):
        turn(K, [(-0.014, 0.024), (0.014, 0.024)], (x0 + x * s, y, z), X, 6)
    for q in (0.6, 0.245):
        turn(K, [(-0.014, 0.024), (0.014, 0.024)], (x0 + 0.5 * s, y, q), Z, 6)
    kind = i % 5
    at = (x0 + 0.285 * s, y, z)
    if kind in (0, 3):
        inset(K, air_valve, at, X, k=0.62, m="red" if kind == 0 else "blue", along=True)
    elif kind == 2:
        inset(K, needle_valve, at, X, k=0.72)
    else:
        inset(K, parts.lever_valve, at, X, k=0.95, grip="red" if kind == 1 else "blue")
    return kind in (0, 3)


def return_header(K, x0):
    """Manifold of the return pipes: flanged header on two posts, ten valved outlets over a drain line, relief
    valve, gauge, long tubes on struts and the wireway above the drives."""
    n, s, z = 0.62, -1.835, 0.72
    K.mat("bareF").tube((x0, n - 0.05, z), (x0, s + 0.05, z), 0.075, 24)
    for y, d in ((n - 0.05, Y), (s + 0.05, -Y)):
        inset(K, cap_joint, (x0, y, z), d, k=1.5, bolts=8)
        inset(K, weld_ring, (x0, y - d[1] * 0.13, z), Y, k=0.75)
    inset(K, weld_ring, (x0, -0.79, z), Y, k=0.75)
    for y in (0.19, -1.18):
        prop(K, (x0, y, z), Y, 0.075, 0.0, "black", 0.08)
        strut(K, (x0 - 0.5, y - 0.062, 0.31), (x0 + 0.62, y - 0.062, 0.31), Z)
        strut(K, (x0 + 0.55, y - 0.062, 0.29), (x0 + 0.55, y - 0.062, 0.845), -Y)
        K.mat("zinc")
        for q in (-0.028, 0.028):
            turn(K, [(0, 0.012), (0.01, 0.012)], (x0 + q, y - 0.0825, 0.31), -Y, 6)
        for x, q in ((x0 + 0.35, 0.37), (x0 - 0.42, 0.42)):  # clamps of the long tubes
            K.mat("steelD").cbox((x, y - 0.062, (0.33 + q - 0.03) / 2), (0.045, 0.045, q - 0.36))
            inset(K, pipe_clamp, (x, y - 0.062, q), Y, k=0.25)
        inset(K, pipe_clamp, (x0 + 0.55, y - 0.022, 0.87), Y, k=0.25)
        K.mat("steelD").cbox((x0 + 0.55, y - 0.03, 0.838), (0.07, 0.05, 0.008))
        K.mat("concD")  # pads under the drain line
        rbox(K, (x0 - 0.5, y, 0.05), (0.2, 0.16, 0.12), 0.012)
        inset(K, pipe_clamp, (x0 - 0.5, y, 0.146), Y, k=0.3)
    for x, q in (
        (x0 + 0.35, 0.37),
        (x0 - 0.42, 0.42),
        (x0 + 0.55, 0.87),
    ):  # long tubes, one end in the ground
        K.mat("bareF")
        bent(K, [(x, n - 0.1, q), (x, s + 0.1, q), (x, s + 0.1, -0.02)], 0.025, 0.07, 12, 5)
        inset(K, cap_joint, (x, n - 0.1, q), Y, k=0.5)
        inset(K, joint, (x, -0.75, q), Y, k=0.5)
        K.mat("rubber")
        turn(K, [(-0.01, 0.045), (0.012, 0.04), (0.014, 0.025)], (x, s + 0.1, 0), Z, 14)
    # drain line under the outlets
    x1 = x0 - 0.5
    K.mat("bareF")
    bent(K, [(x1, 0.56, 0.146), (x1, -1.45, 0.146), (x1, -1.45, -0.03)], 0.03, 0.06, 14, 5)
    inset(K, cap_joint, (x1, 0.56, 0.146), Y, k=0.6)
    drives = []
    for i in range(10):
        y = 0.48 - 0.195 * i
        K.mat("castG")
        turn(K, [(0.022, 0.03), (0.05, 0.022), (0.075, 0.018)], (x1, y, 0.146), Z, 12)
        if header_outlet(K, y, x0, -1, i):
            drives.append(y)
    # wireway on two uprights, one cable to each drive
    x2 = x0 - 0.285
    for y in (0.60, -1.40):
        strut(K, (x2, y, 0.012), (x2, y, 1.12), -X)
        inset(K, foot, (x2, y, 0), k=0.5)
    K.mat("zinc")
    rbox(K, (x2, -0.4, 1.15), (0.075, 2.14, 0.06), 0.004)
    for i in range(9):
        rbox(K, (x2, 0.55 - 0.237 * i, 1.151), (0.081, 0.018, 0.066), 0.002)
    for y in drives:
        K.mat("zinc")
        gland = [(0, 0.013), (0.018, 0.013), (0.02, 0.009), (0.035, 0.009)]
        turn(K, gland, (x2, y - 0.05, 1.12), -Z, 6)
        K.mat("rubber")
        drop = [
            (x2, y - 0.05, 1.09),
            (x2, y - 0.055, 0.98),
            (x2 - 0.015, y - 0.03, 0.9),
            (x2, y - 0.01, 0.85),
        ]
        bent(K, drop, 0.006, 0.03, 6)
    inset(K, parts.junction_box, (x2, 0.625, 0.8), Y, k=0.5, m="grey", glands=3)
    K.mat("rubber")
    bent(K, [(x2, 0.67, 0.70), (x2, 0.67, 0.45), (x2 + 0.08, 0.70, -0.02)], 0.011, 0.1, 8)
    # relief valve with its tail pipe, gauge, name plate
    K.mat("castG")
    turn(K, [(0.06, 0.045), (0.09, 0.035), (0.11, 0.035)], (x0, 0.05, z), Z, 14)
    inset(K, parts.relief_valve, (x0, 0.05, z + 0.10), X, k=0.7)
    K.mat("bareF")
    tail = [(x0 + 0.08, 0.05, z + 0.212), (x0 + 0.24, 0.05, z + 0.212), (x0 + 0.24, 0.05, 0.12)]
    bent(K, tail, 0.035, 0.06, 14, 5)
    K.mat("tubing")
    turn(K, [(0.06, 0.03), (0.09, 0.022), (0.092, 0.012), (0.2, 0.012)], (x0, -0.98, z), Z, 12)
    inset(K, needle_valve, (x0, -0.98, z + 0.13), Z, X, k=0.6)
    small_gauge(K, (x0, -0.98, z + 0.19), Z, (1, -0.4, 0.2), 0.07)
    inset(K, parts.nameplate, (x0 + 0.0755, -0.35, z), X, k=0.4)


def instrument_stand(K, x0):
    """Two transmitters on a post beside the header, their four tubes bent in parallel from valves on it."""
    px, py, z = -0.23, 0.42, 0.72
    K.mat("zinc").tube((px, py, 0), (px, py, 1.28), 0.03, 14)
    turn(K, [(1.28, 0.032), (1.295, 0.03), (1.3, 0.02)], (px, py, 0), Z, 14)
    inset(K, foot, (px, py, 0), k=0.6)
    for j, m in enumerate(("blue", "driveF")):
        inset(K, parts.transmitter, (px + 0.03, py, 0.50 + 0.42 * j), X, k=0.8, m=m)
    for i, y in enumerate((-0.10, -0.40, -0.62, -0.88)):
        K.mat("castG")
        turn(K, [(0.066, 0.026), (0.09, 0.02), (0.105, 0.014)], (x0, y, z), X, 12)
        inset(K, needle_valve, (x0 + 0.15, y, z), X, k=0.5)
        x, y1, ty = x0 + 0.26 + 0.026 * i, py - 0.19 - 0.026 * i, py + (0.022 if i % 2 else -0.022)
        low, q = (0.36, 0.52) if i < 2 else (z + 0.05, 0.94)
        K.mat("tubing")
        path = [
            (x0 + 0.1, y, z),
            (x, y, z),
            (x, y1, z),
            (x, y1, low),
            (px + 0.07, ty, low),
            (px + 0.07, ty, q),
        ]
        bent(K, path, 0.006, 0.02, 8, 4)


@part
def return_station(K):
    """Valve station of the white return pipes: a two-bay frame of square tube with two orange-driven valves
    and, west of it, the manifold that feeds them. Origin on the ground at the frame's north-west post, x =
    east, y = north; 1.07 x 1.89 m, 1.17 m high."""
    a, b, x0, z = 1.069, -1.893, -0.747, 0.72
    ys = (0, b / 2, b)
    for y in ys:
        for x in (0, a):
            K.mat("steelD").beam((x, y, 0.02), (x, y, 1.17), 0.06)
            rbox(K, (x, y, 1.172), (0.066, 0.066, 0.008), 0.002)
            inset(K, foot, (x, y, 0), k=0.6)
        K.mat("steelD")
        for q in (1.14, 0.27):
            K.beam((0.03, y, q), (a - 0.03, y, q), 0.05)
    K.mat("steelD")
    for x in (0, a):
        for p, q in zip(ys, ys[1:]):
            for h in (1.14, 0.27, 0.647):
                K.beam((x, p - 0.03, h), (x, q + 0.03, h), 0.05)
    for y, s in ((0, -1), (b, 1)):  # knee plates and a crossed pair of flats at both ends
        K.mat("steelD")
        for x, t in ((0, 1), (a, -1)):
            for q, u in ((1.115, -1), (0.295, 1)):
                rib(K, (x + t * 0.03, y, q), X * t, Z * u, 0.12, 0.12, 0.008)
        K.beam((0.03, y + s * 0.012, 0.30), (a - 0.03, y + s * 0.012, 1.11), 0.04, 0.008)
        K.beam((0.03, y + s * 0.021, 1.11), (a - 0.03, y + s * 0.021, 0.30), 0.04, 0.008)
        K.mat("zinc")
        turn(K, [(-0.006, 0.016), (0.034, 0.016)], (a / 2, y, 0.705), Y * s, 6)
    for x, out in ((0, -1), (a, 1)):
        for y in ys:
            for t in (-0.05, 0.05):
                nut(K, (x + out * 0.03, y, 0.647 + t), X * out, 0.026, 0.5)
    for f in (0.27, 0.77):  # a line through each bay with an orange valve
        y = b * f
        K.mat("castG")
        turn(K, [(0.066, 0.062), (0.1, 0.052), (0.125, 0.046), (0.127, 0.04)], (x0, y, z), X, 18)
        K.mat("bareF").tube((x0 + 0.1, y, z), (1.18, y, z), 0.04, 18)
        inset(K, cap_joint, (1.18, y, z), X, k=0.8)
        for x in (-0.40, 0.17, 0.9):
            inset(K, joint, (x, y, z), X, k=0.8)
        for x in (0, a):
            inset(K, pipe_clamp, (x, y, z), X, k=0.4)
        for x in (0.33, 0.73):
            inset(K, weld_ring, (x, y, z), X, k=0.4)
        inset(K, parts.ball_body, (0.53, y, z), X, k=0.5)
        K.mat("castG")
        yoke = [(0.095, 0.05), (0.108, 0.05), (0.11, 0.03), (0.165, 0.03), (0.167, 0.05), (0.18, 0.05)]
        turn(K, yoke, (0.53, y, z), Z, 16)
        for i in range(4):
            nut(K, V(0.53, y, z + 0.108) + ray(math.pi / 4 + i * math.pi / 2) * 0.04, Z, 0.013, 0.5)
        inset(K, parts.spring_drive, (0.51, y, z + 0.18 + 0.056), X, k=0.28, m="orange")
        # drain with a lever valve, cable of the drive
        K.mat("castG")
        turn(K, [(0.036, 0.02), (0.055, 0.016), (0.075, 0.012)], (0.25, y, z), -Z, 10)
        inset(K, parts.lever_valve, (0.25, y, z - 0.11), Z, -Y, k=0.6)
        K.mat("tubing").tube((0.25, y, z - 0.05), (0.25, y, z - 0.2), 0.009, 8)
        turn(K, [(0, 0.014), (0.022, 0.014)], (0.25, y, z - 0.2), -Z, 6)
        K.mat("rubber")
        t, x = y + 0.10, a - 0.045
        lead = [(0.53, y + 0.05, 1.0), (0.6, t, 1.06), (0.85, t, 0.96), (x, t, 0.80), (x, t, 0.68)]
        bent(K, lead, 0.007, 0.08, 7)
        end = b / 2 + (0.06 if f < 0.5 else -0.06)
        bent(K, [(x, t, 0.69), (x, end, 0.684), (a + 0.07, end, 0.71)], 0.007, 0.05, 6)
    # air line along the east rail, junction box and its cable on the middle post
    x = a - 0.045
    K.mat("tubing")
    line(K, [(x, -0.06, 1.18), (x, b + 0.06, 1.18)], 0.008, 0.03)
    for f in (0.27, 0.77):
        y = b * f - 0.06
        turn(K, [(-0.018, 0.014), (0.018, 0.014)], (x, y, 1.18), Y, 6)
        line(K, [(x, y, 1.18), (0.62, y, 1.18), (0.58, y, 1.02)], 0.005, 0.03)
    for y in (-0.2, -0.75, -1.15, -1.7):
        clip(K, (x, y, 1.18), Y, 0.008, (a - 0.02, y, 1.166))
    inset(K, parts.junction_box, (a + 0.03, b / 2, 0.86), X, k=0.55, m="grey", glands=3)
    K.mat("rubber")
    y = b / 2
    bent(K, [(a + 0.09, y, 0.75), (a + 0.09, y, 0.4), (a + 0.07, y + 0.1, -0.02)], 0.012, 0.1, 8)
    inset(K, parts.nameplate, (0.3, b - 0.0255, 1.14), -Y, k=0.35)
    return_header(K, x0)
    instrument_stand(K, x0)


# ---- canopies of the gas generators


@part
def flood(K):
    """Flood light on a yoke: finned housing, glass front and cable gland. Hangs from z = 0, shines down."""
    K.mat("zinc")
    rbox(K, (0, 0, -0.006), (0.09, 0.09, 0.012), 0.002)
    nut(K, (0, 0, -0.012), -Z, 0.024, 0.4)
    for s in (-1, 1):
        K.beam((s * 0.03, 0, -0.012), (s * 0.165, 0, -0.03), 0.03, 0.005, up=Y)
        K.beam((s * 0.165, 0, -0.027), (s * 0.165, 0, -0.16), 0.03, 0.005, up=Y)
        nut(K, (s * 0.1675, 0, -0.14), X * s, 0.024, 0.4)
    K.mat("driveF")
    rbox(K, (0, 0, -0.155), (0.31, 0.24, 0.05), 0.01)
    for i in range(9):
        rbox(K, ((i - 4) * 0.03, 0, -0.118), (0.007, 0.2, 0.03), 0.002)
    K.mat("glass")
    rbox(K, (0, 0, -0.1815), (0.27, 0.2, 0.006), 0.002)
    K.mat("rubber")
    bent(
        K,
        [(0.05, 0.12, -0.15), (0.05, 0.19, -0.14), (0.02, 0.16, -0.03), (0.02, 0.06, -0.01)],
        0.007,
        0.05,
        6,
    )


@part
def roof_panel(K, w=1.165, d=2.77):
    """Panel of deep-bar grating: bearing bars, cross rods, edge flats, saddle clips with bolts. Top at z =
    0, x to the east from the panel's west edge, y = 0 at its north edge."""
    K.mat("grey")
    n = round(w / 0.05)
    for i in range(n + 1):
        x = 0.006 + (w - 0.012) * i / n
        K.cbox((x, -d / 2, -0.06), (0.008 if 0 < i < n else 0.012, d - 0.02, 0.12))
    for i in range(12):
        y = -d * (i + 0.5) / 12
        K.tube((0.004, y, -0.012), (w - 0.004, y, -0.012), 0.008, 6)
    for y in (-0.006, -d + 0.006):
        K.cbox((w / 2, y, -0.06), (w, 0.012, 0.12))
    K.mat("zinc")
    for x in (0.18, w - 0.18):
        for y in (-0.13, -d / 2, -d + 0.13):
            rbox(K, (x, y, 0.003), (0.11, 0.04, 0.006), 0.001)
            nut(K, (x, y, 0.006), Z, 0.026, 0.6)


@part
def canopy_bent(K, h=3.5):
    """One frame across a generator canopy: two main posts and a front post on bolted feet, roof beam, knee
    braces with gussets, cleats of the long beams, conduit with a box, flood light. Origin on the ground
    below the roof's north edge, the roof's top at h, y to the north."""
    solid, deep = 2.77, 4.3
    for v, w in ((-0.1, 0.22), (-solid, 0.22), (-deep, 0.13)):
        K.mat("black").beam((0, v, 0.02), (0, v, h - 0.12), w)
        if w > 0.2:
            inset(K, steelwork.column_foot, (0, v, 0), k=0.85)
            inset(K, splice_plate, (0, v, h - 0.95), w=0.34)
        else:
            inset(K, foot, (0, v, 0), k=1.1, m="black")
    K.mat("black").beam((0, 0, h - 0.2), (0, -deep, h - 0.2), 0.12, 0.18)
    for v, s in ((-0.21, -1), (-solid + 0.11, 1), (-solid - 0.11, -1)):  # knee braces
        a, b = V(0, v, h - 0.82), V(0, v + s * 0.53, h - 0.29)
        e = unit(b - a)
        K.mat("black").beam(a + e * 0.03, b - e * 0.03, 0.07)
        for p, q in ((a, e), (b, -e)):
            for x in (-0.043, 0.043):
                inset(K, steelwork.gusset, p + X * x, q, X, k=0.55)
    for v, x in ((-0.04, 0.11), (-solid, 0.11), (-deep, 0.065)):  # cleats of the long beams
        for s in (-1, 1):
            inset(K, steelwork.end_plate, (s * x, v, h - 0.19), X * s, w=0.14, h=0.2, rows=2)
    K.mat("zinc")
    for i in range(4):  # bolts of the louvre blades
        nut(K, (0, -solid - 0.32 - 0.31 * i, h - 0.07), Z, 0.03, 0.5)
    for v in np.arange(-0.25, -deep, -0.45):  # and of the joint cover
        for s in (-1, 1):
            nut(K, (s * 0.022, v, h + 0.095), Z, 0.02, 0.4)
    # conduit up the middle post and along the beam to the light
    y = -solid + 0.132
    up = [(0.05, y, 0.03), (0.05, y, h - 0.45), (0.085, y + 0.1, h - 0.3), (0.085, -1.5, h - 0.3)]
    bent(K, up, 0.014, 0.08, 10)
    for z in (0.55, 1.95):
        rbox(K, (0.05, y - 0.006, z), (0.075, 0.03, 0.022), 0.002)
    inset(K, parts.junction_box, (0, -solid + 0.112, 1.35), Y, k=0.45, m="grey", glands=2)
    K.mat("driveF")
    turn(K, [(-0.04, 0.02), (-0.03, 0.035), (0.03, 0.035), (0.04, 0.02)], (0.085, -1.47, h - 0.3), Y, 12)
    inset(K, flood, (0, -1.47, h - 0.29))
    K.mat("yellow")
    rbox(K, (0, -solid, 1.0), (0.226, 0.226, 0.34), 0.002)
    K.mat("rubber")
    bent(K, [(-0.112, -0.15, 0.4), (-0.17, -0.2, 0.3), (-0.26, -0.3, 0.0)], 0.009, 0.1, 6)
    K.mat("zinc")
    nut(K, (-0.112, -0.15, 0.4), -X, 0.024, 0.5)


def lead(K, pts, r, m="rubber", bend=0.16):
    """Cable or hose with a hexagon gland at both ends."""
    P = [V(*p) for p in pts]
    K.mat(m)
    bent(K, P, r, bend, 8, 4)
    K.mat("tubing")
    prof = [(-0.004, r * 1.9), (r * 1.4, r * 1.9), (r * 1.5, r * 1.5), (r * 3.4, r * 1.45), (r * 3.6, r)]
    for a, b in ((P[0], P[1]), (P[-1], P[-2])):
        turn(K, prof, a, unit(b - a), 6)


# ---- gas store


def board(u, v, o=0.055):
    """Point of the gas panel from its place on the reference drawing (1.2 mm a unit), o in front of the
    board."""
    return V((u - 645) * 0.0012, -o, (875 - v) * 0.0012)


def board_tag(K, u, v):
    K.mat("tagG")
    rbox(K, board(u, v, 0.0025), (0.05, 0.003, 0.012), 0.001)


def board_fitting(K, u, v, r, *arms):
    """Cross or tee block with a nut on each arm."""
    K.mat("tubing")
    p = board(u, v)
    rbox(K, p, (r * 3.2, r * 3.2, r * 3.2), r * 0.3)
    prof = [(0.012, r * 1.7), (0.026, r * 1.7), (0.027, r * 2.0), (0.046, r * 2.0), (0.05, r * 1.4)]
    for d in arms:
        turn(K, prof, p, d, 6)


def board_union(K, u, v, d, r):
    """Check valve or filter in a line: hexagon body between two nuts."""
    p, n = board(u, v), 0.042
    K.mat("castG")
    turn(K, [(-n, r * 1.6), (n, r * 1.6)], p, d, 6)
    K.mat("tubing")
    for s in (-1, 1):
        turn(K, [(n, r * 2.0), (n + 0.016, r * 2.0), (n + 0.02, r * 1.4)], p, V(*d) * s, 6)
    board_tag(K, u + 55, v - 25)


def board_meter(K, u, v):
    """Round transmitter on a clamp block in the line, its green wires in a small coil."""
    p = board(u, v)
    K.mat("castG")
    rbox(K, p, (0.13, 0.05, 0.07), 0.008)
    K.mat("driveF")
    turn(
        K,
        [(0.02, 0.045), (0.03, 0.062), (0.095, 0.062), (0.1, 0.066), (0.125, 0.066), (0.13, 0.058)],
        p,
        -Y,
        24,
    )
    K.mat("label")
    turn(K, [(0.1295, 0.047), (0.131, 0.046)], p, -Y, 24)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            nut(K, p + V(i * 0.055, -0.024, j * 0.026), -Y, 0.013, 0.4)
    K.mat("tagG")
    for q in range(3):
        c = board(u + 85, v + 85 + 5 * q, 0.03 + 0.004 * q)
        torus(K, c, (0.1 * q, -1, 0.1), 0.034 - 0.003 * q, 0.0016, 18, 5)
    wire = [board(u + 40, v + 10, 0.09), board(u + 75, v + 20, 0.06), board(u + 85, v + 58, 0.03)]
    bent(K, wire, 0.003, 0.02, 6)
    board_tag(K, u, v + 62)


def board_gauge(K, u, v, R):
    """Large pressure gauge with a front ring, scale and hand."""
    p = board(u, v, 0)
    K.mat("tubing")
    rim = [(0.0, R), (0.03, R), (0.034, R * 1.2), (0.04, R * 1.2), (0.05, R * 1.04), (0.05, R * 0.94)]
    turn(K, rim, p, -Y, 28)
    K.mat("label")
    turn(K, [(0.0502, R * 0.93), (0.0507, 0.004)], p, -Y, 24)
    K.mat("black")
    for i in range(11):
        a = math.radians(-135 + 27 * i)
        d = V(math.sin(a), 0, math.cos(a))
        plate(K, p - Y * 0.0512 + d * R * 0.78, d * R * 0.08, np.cross(d, Y) * R * 0.018, -Y, 0.0004)
    d = V(-0.7, 0, -0.7)
    plate(K, p - Y * 0.052 + d * R * 0.25, d * R * 0.4, np.cross(d, Y) * R * 0.03, -Y, 0.0004)
    board_tag(K, u, v - R / 0.0012 * 1.35)


@part
def dial_box(K):
    """Small round instrument head at the end of a tube: x = out."""
    K.mat("tubing")
    turn(K, [(0, 0.011), (0.03, 0.011), (0.031, 0.016), (0.05, 0.016)], n=6)
    K.mat("driveF")
    turn(
        K, [(0.05, 0.028), (0.055, 0.036), (0.09, 0.036), (0.092, 0.04), (0.108, 0.04), (0.112, 0.034)], n=20
    )


@part
def gas_panel(K, leg=0.75):
    """Pneumatic panel after a ground photo: black board in a galvanised frame with two supply lines,
    crosses and unions, lever valves, round transmitters, gauges, a domed regulator, tags and coiled cables.
    Faces -y; z = 0 at the board's lower edge, 1.42 m wide, 1.12 m high; leg = height above the ground."""
    w, h, thick, thin, P = 1.32, 1.05, 0.0125, 0.0065, board
    K.mat("black")
    rbox(K, (0, 0.006, h / 2), (w, 0.012, h), 0.003)
    K.mat("zinc")
    parts.corner_screws(K, (0, 0, h / 2), X * (w / 2 - 0.04), Z * (h / 2 - 0.04), -Y, 0.018)
    for x in (-w / 2 - 0.02, w / 2 + 0.02):
        K.mat("zinc").beam((x, 0.03, -leg), (x, 0.03, h + 0.05), 0.06)
        inset(K, foot, (x, 0.03, -leg), k=0.55)
    K.mat("zinc")
    for z in (-0.03, h + 0.03):
        K.beam((-w / 2 + 0.01, 0.03, z), (w / 2 - 0.01, 0.03, z), 0.06, 0.05)
    K.mat("label")
    for i, q in enumerate((20, 30, 24, 0, 30, 20, 26, 30, 0, 28, 20, 30)):  # title, as bars
        if q:
            plate(K, V(-0.29 + 0.052 * i, -0.001, h - 0.035), X * q / 1600, Z * 0.008, -Y, 0.0006)
    # lines
    K.mat("tubing")
    bent(K, [P(215, 1040), P(215, 112), P(1085, 112), P(1085, 1040)], thick, 0.075, 12, 6)
    bent(K, [P(215, 417), P(750, 412), P(750, 1040)], thick, 0.06, 12, 5)
    K.tube(P(890, 240), P(890, 1040), thick, 12)
    K.tube(P(890, 240), P(1085, 240), thick, 12)
    K.tube(P(215, 250), P(890, 250), thin, 10)
    bent(K, [P(320, 250), P(320, 344), P(735, 344), P(735, 344, 0.0)], thin, 0.03, 8)
    bent(K, [P(95, 550), P(467, 550), P(467, 875)], thin, 0.04, 8)
    bent(K, [P(215, 690), P(330, 690), P(330, 1040)], thick, 0.05, 12, 5)
    bent(K, [P(690, 262), P(835, 262), P(835, 755), P(880, 800), P(880, 875)], thin, 0.03, 8)
    bent(K, [P(940, 450, 0.0), P(940, 450), P(940, 875)], thin, 0.03, 8)
    K.tube(P(680, 112), P(680, 412), thin * 0.8, 8)
    for u, v, *arms in (
        (215, 250, X, Z, -Z),
        (215, 550, X, -X, Z, -Z),
        (215, 417, X, Z, -Z),
        (215, 690, X, Z, -Z),
        (1085, 240, -X, Z, -Z),
        (890, 240, X, -X, -Z),
    ):
        board_fitting(K, u, v, thick, *arms)
    for u in (320, 685):
        board_fitting(K, u, 250, thin, X, -X, -Z)
    for u, v, d, r in (
        (755, 112, X, thick),
        (630, 250, X, thin),
        (750, 560, Z, thick),
        (467, 640, Z, thin),
        (467, 745, Z, thin),
        (840, 420, Z, thin),
        (940, 640, Z, thin),
        (555, 344, X, thin),
        (750, 670, Z, thick),
        (1085, 310, Z, thick),
    ):
        board_union(K, u, v, d, r)
    for u, v, d, grip, k in (  # lever valves
        (375, 112, X, "red", 0.75),
        (530, 250, X, "red", 0.5),
        (383, 415, X, "red", 0.75),
        (380, 550, X, "red", 0.5),
        (835, 344, Z, "red", 0.5),
        (835, 592, Z, "red", 0.5),
        (940, 755, Z, "yellow", 0.5),
        (890, 560, Z, "blue", 0.75),
    ):
        inset(K, parts.lever_valve, P(u, v), d, -Y, k=k, grip=grip)
        board_tag(K, u, v - 45)
    inset(K, needle_valve, P(320, 300), Z, -Y, k=0.5)
    board_meter(K, 585, 112)
    board_meter(K, 590, 412)
    board_gauge(K, 570, 590, 0.074)
    board_gauge(K, 1010, 555, 0.052)
    # domed regulator at the foot of the right line
    p = P(1085, 680, 0.0)
    K.mat("castG")
    dome = [
        (0.03, 0.05),
        (0.05, 0.07),
        (0.056, 0.074),
        (0.07, 0.074),
        (0.074, 0.06),
        (0.1, 0.034),
        (0.105, 0),
    ]
    turn(K, dome, p, -Y, 28)
    K.mat("zinc")
    for i in range(10):
        a = math.pi / 5 * i
        nut(K, p + V(math.cos(a) * 0.065, -0.07, math.sin(a) * 0.065), -Y, 0.013, 0.5)
    nut(K, p - Y * 0.103, -Y, 0.026, 0.8)
    board_tag(K, 1170, 680)
    # clamps on short slotted channels
    for u, v in ((215, 800), (890, 345), (1085, 390), (750, 740), (1085, 800), (330, 800)):
        strut(K, P(u - 34, v, 0.021), P(u + 34, v, 0.021), -Y)
        inset(K, pipe_clamp, P(u, v), Z, -Y, k=thick / 0.1)
    for u, v, R in ((160, 375, 0.068), (1150, 315, 0.075), (690, 770, 0.06)):  # coiled cable, tied up
        K.mat("rubber")
        for q in range(4):
            c = P(u + 3 * q, v - 2 * q, 0.02 + 0.007 * (q % 2))
            torus(K, c, (0.12 * (q - 1), -1, 0.05 * q), R - 0.003 * q, 0.003, 26, 5)
        K.mat("label")
        rbox(K, P(u, v - R / 0.0012, 0.022), (0.012, 0.018, 0.014), 0.002)
    inset(K, dial_box, P(97, 550), -X)
    # common line below the board, on brackets from the legs
    K.mat("bareF").tube((-w / 2 + 0.05, -0.055, -0.2), (w / 2 - 0.05, -0.055, -0.2), 0.022, 14)
    for s in (-1, 1):
        inset(K, cap_joint, (s * (w / 2 - 0.05), -0.055, -0.2), X * s, k=0.44)
        K.mat("zinc").beam(
            (s * (w / 2 + 0.02), 0.03, -0.246), (s * (w / 2 + 0.02), -0.09, -0.246), 0.041, 0.03
        )
        K.beam((s * (w / 2 + 0.03), -0.055, -0.238), (s * (w / 2 - 0.16), -0.055, -0.238), 0.05, 0.014)
        inset(K, pipe_clamp, (s * (w / 2 - 0.12), -0.055, -0.2), X, k=0.22)
    K.mat("tubing")
    for u in (215, 330, 750, 890, 1085):
        turn(K, [(0.018, 0.022), (0.035, 0.018), (0.036, 0.022), (0.055, 0.022)], P(u, 1042), Z, 6)


TUBES = {  # length of the frame, its posts, first and last x of the tubes
    True: (11.47, (0.05, 0.36, 2.55, 5.35, 8.1, 10.47, 11.42), 0.40, 10.41),
    False: (11.6, (0.05, 0.77, 3.55, 6.3, 9.05, 11.5), 0.89, 11.44),
}


def castings(K, L, B, h):
    """Corner castings of a container frame with their slots, and the locks below them."""
    for x, sx in ((0.089, -1), (L - 0.089, 1)):
        for y, sy in ((0.081, -1), (B - 0.081, 1)):
            for z in (0.059, h - 0.059):
                K.mat("white")
                rbox(K, (x, y, z), (0.178, 0.162, 0.118), 0.008)
                K.mat("black")
                plate(K, (x, y + sy * 0.0812, z), X * 0.034, Z * 0.024, Y * sy, 0.0008)
                plate(K, (x + sx * 0.0892, y, z), Y * 0.03, Z * 0.024, X * sx, 0.0008)
            plate(K, (x, y, h + 0.0002), X * 0.058, Y * 0.03, Z, 0.0008)
            K.mat("steelD").cbox((x, y, -0.015), (0.12, 0.09, 0.034))
            K.beam((x, y + sy * 0.04, -0.015), (x, y + sy * 0.12, -0.02), 0.02, 0.012)


@part
def tube_module(K, bay=True):
    """One layer of a gas store: container frame with corner castings, four gas tubes with rusty girth welds
    in clamps, valves and the header with its hose. bay = open valve bay inside the frame at the east end
    (west store); otherwise the header stands outside (container by the main rack). Origin at the lower
    south-west corner, x along the tubes; 0.76 m high."""
    L, posts, t0, t1 = TUBES[bay]
    B, h, r, zc = 2.44, 0.76, 0.265, 0.39
    n = t1 - t0
    middle = posts[2:-2] if bay else posts[2:-1]
    ys = [0.4 + 0.547 * i for i in range(4)]
    castings(K, L, B, h)
    for y, s in ((0.05, -1), (B - 0.05, 1)):
        K.mat("white")
        for z, q in ((0.05, 0.1), (h - 0.035, 0.07)):
            K.beam((0.1, y, z), (L - 0.1, y, z), 0.08, q)
        for x in posts[1:-1]:
            K.beam((x, y, 0.09), (x, y, h - 0.06), 0.08, 0.09)
            for z, u in ((0.1, Z), (h - 0.07, -Z)):
                for d in (-1, 1):
                    rib(K, (x + d * 0.04, y, z), X * d, u, 0.07, 0.07, 0.008)
        for x in (0.05, L - 0.05):
            K.beam((x, y, 0.1), (x, y, h - 0.1), 0.1, 0.1)
        if bay:
            K.mat("gasRust")
            for x in (0.36, 10.47):  # bare edge of the posts next to the tubes
                K.cbox((x + 0.01, y + s * 0.049, h / 2), (0.075, 0.012, h - 0.14))
        else:
            K.beam((0.1, y, 0.12), (0.72, y, h - 0.08), 0.06)
    K.mat("white")
    for x in posts:
        K.beam((x, 0.09, 0.05), (x, B - 0.09, 0.05), 0.07, 0.09)
        if x < 1 or x > L - 1.2:
            K.beam((x, 0.09, h - 0.04), (x, B - 0.09, h - 0.04), 0.08, 0.07)
    for x in middle:  # clamps: channel below, flat above, long bolts between the tubes
        K.mat("white").beam((x, 0.09, h - 0.05), (x, B - 0.09, h - 0.05), 0.06, 0.012)
        K.mat("zinc")
        for y in (0.127, *(min(q + 0.2735, B - 0.13) for q in ys)):
            K.tube((x, y, 0.09), (x, y, h - 0.02), 0.0075, 6)
            nut(K, (x, y, h - 0.044), Z, 0.024, 0.4)
        for y in ys:
            for m, q, t in (("rubber", 0.036, 0.004), ("steelD", 0.025, 0.0075)):
                K.mat(m)
                turn(K, [(-q, r - 0.001), (-q, r + t), (q, r + t), (q, r - 0.001)], (x, y, zc), X, 28)
    x1 = L - 0.22 if bay else L + 0.2
    ends = [(0, 0.04), (0.02, 0.1), (0.055, 0.17), (0.115, 0.228), (0.2, 0.257), (0.27, r)]
    for i, y in enumerate(ys):
        K.mat("white")
        turn(K, [*ends, *((n - d, q) for d, q in reversed(ends))], (t0, y, zc), X, 28)
        K.mat("gasRust")
        for d in (0.285, n * 0.34, n * 0.67, n - 0.285):
            weldline = [(-0.02, r - 0.001), (-0.012, r + 0.002), (0.012, r + 0.002), (0.02, r - 0.001)]
            turn(K, weldline, (t0 + d, y, zc), X, 28)
        if i in (0, 3):
            inset(K, pipe_label, (t0 + 1.2, y, zc), X, (0, -1 if i == 0 else 1, 0.25), k=r / 0.1, w=0.25)
        K.mat("castG")
        turn(K, [(-0.02, 0.06), (0.03, 0.06), (0.032, 0.045), (0.07, 0.045)], (t1, y, zc), X, 6)
        turn(K, [(-0.03, 0.05), (0.01, 0.05)], (t0, y, zc), -X, 6)
        K.mat("bareF").tube((t1 + 0.06, y, zc), (x1, y, zc), 0.032, 14)
        grip = "red" if i % 2 else "yellow"
        inset(K, parts.lever_valve, (t1 + (0.33 if bay else 0.22), y, zc), X, k=1.6, grip=grip)
        K.mat("castG")
        turn(K, [(0.04, 0.05), (0.07, 0.042), (0.1, 0.032)], (x1, y, zc), -X, 14)
        if bay:
            inset(K, joint, (t1 + 0.6, y, zc), X, k=0.64)
            K.mat("tubing")  # safety plug on the neck
            plug = [(0.028, 0.018), (0.05, 0.018), (0.052, 0.012), (0.08, 0.012), (0.082, 0.02), (0.1, 0.02)]
            turn(K, plug, (t1 + 0.14, y, zc), Z, 8)
    R = 0.045 if bay else 0.055
    K.mat("bareF").tube((x1, 0.16 if bay else -0.5, zc), (x1, B - 0.22, zc), R, 18)
    inset(K, cap_joint, (x1, B - 0.22, zc), Y, k=R / 0.05)
    inset(K, joint, (x1, 0.2 if bay else -0.32, zc), Y, k=R / 0.05)
    if bay:  # hose to the riser outside the frame, second line with a needle valve
        x2 = L + 0.09
        path = [(x1, 0.15, zc), (x1, -0.14, zc), (L - 0.02, -0.28, zc - 0.22), (x2, -0.28, zc - 0.42)]
        hose(K, [*path, (x2, -0.05, zc - 0.42)], 0.034, 0.12)
        K.mat("tubing").tube((x1, 0.42, zc), (x2, 0.42, zc), 0.022, 12)
        inset(K, needle_valve, (L - 0.05, 0.42, zc), X, k=0.7)
        K.mat("grey")  # end plate, set back
        rbox(K, (0.17, B / 2, h / 2 + 0.01), (0.016, B - 0.22, h - 0.2), 0.003)
        K.mat("zinc")
        for i in range(8):
            for z in (0.16, h - 0.14):
                nut(K, (0.162, 0.2 + (B - 0.4) * i / 7, z), -X, 0.028, 0.5)
        K.mat("label")
        for y in (0.5, 1.75):
            plate(K, (0.1605, y, 0.42), Y * 0.12, Z * 0.05, -X, 0.001)
    else:  # tube sheet in two strips with clamped collars round the necks
        K.mat("white")
        for z in (0.2, h - 0.16):
            rbox(K, (L - 0.1, B / 2, z), (0.05, B - 0.2, 0.19), 0.004)
        for y in ys:
            K.mat("steelD")
            turn(K, [(-0.03, 0.05), (-0.03, 0.09), (0.03, 0.09), (0.03, 0.05)], (L - 0.1, y, zc), X, 20)
            K.mat("zinc")
            for z in (0.2, h - 0.16):
                for q in (-0.09, 0.09):
                    nut(K, (L - 0.075, y + q, z), X, 0.026, 0.5)


@part
def post_cabinet(K, w=0.66, d=0.3, h=0.76, up=0.95, m="white", posts=1):
    """Cabinet on one or more posts with a wireway behind it and conduits into the ground. Origin on the
    ground, the door faces -y; up = height of the cabinet's floor."""
    xs = [0.0] if posts == 1 else list(np.linspace(-0.42 * w, 0.42 * w, posts))
    for x in xs:
        post(K, (x, 0, 0), 0.0, up - 0.01, 0.09, "black")
    K.mat("black")
    rbox(K, (0, 0, up - 0.006), (w * (0.6 if posts == 1 else 0.96), d * 0.8, 0.014), 0.002)
    inset(K, cabinet_body, (0, 0, up), w=w, d=d, h=h, m=m)
    y = d / 2 + 0.09
    K.mat("zinc")
    rbox(K, (0, y, up - 0.035), (w * 0.78, 0.075, 0.07), 0.003)
    for x in (-0.24 * w, 0.24 * w):
        turn(K, [(0, 0.028), (0.02, 0.028), (0.022, 0.022), (0.04, 0.022)], (x, y, up - 0.07), -Z, 6)
        K.tube((x, y, up - 0.08), (x, y, -0.02), 0.017, 10)
        turn(K, [(-0.02, 0.022), (0.02, 0.022)], (x, y, up * 0.45), Z, 10)
        rbox(K, (x, y - 0.004, up * 0.3), (0.055, 0.044, 0.025), 0.003)
    strut(K, (-0.42 * w, y - 0.038, up * 0.3), (0.42 * w, y - 0.038, up * 0.3), Y)
    for x in xs:
        K.mat("zinc").beam((x, 0.045, up * 0.3), (x, y - 0.055, up * 0.3), 0.04, 0.03)


@part
def filter_pot(K):
    """Inline gas filter: bright round housing with a clamped cover, drain valve and gauge, 0.38 m long, on
    two tube legs down to a line 0.2 m below."""
    K.mat("tubing")
    body = [
        (-0.2, 0.05),
        (-0.17, 0.088),
        (-0.13, 0.1),
        (0.1, 0.1),
        (0.102, 0.115),
        (0.115, 0.115),
        (0.116, 0.1),
    ]
    turn(K, body, n=26)
    turn(K, [(0.118, 0.1), (0.119, 0.115), (0.132, 0.115), (0.15, 0.1), (0.19, 0.06), (0.2, 0.0)], n=26)
    K.mat("castG")
    turn(K, [(0.098, 0.113), (0.1, 0.125), (0.134, 0.125), (0.136, 0.113)], n=26)
    nut(K, (0.117, 0, 0.12), Z, 0.03, 0.8)
    K.mat("tubing")
    for x in (-0.12, 0.05):
        K.tube((x, 0, -0.09), (x, 0, -0.2), 0.02, 12)
        turn(K, [(0.09, 0.032), (0.12, 0.028)], (x, 0, 0), -Z, 12)
    K.tube((-0.04, 0, -0.09), (-0.04, 0, -0.17), 0.009, 8)
    inset(K, parts.lever_valve, (-0.04, 0, -0.13), Z, -Y, k=0.5, grip="yellow")
    small_gauge(K, (-0.04, 0, 0.095), Z, (0, -1, 0.3), 0.045)
    K.mat("label")
    plate(K, (0.0, -0.1008, 0.0), X * 0.05, Z * 0.018, -Y, 0.001)


@part
def vent_drum(K, h=1.2):
    """Upright drum of radius 0.45 with a bolted cover, lifting eyes, level gauge, drain and a small nozzle
    on top at (0.08, -0.14)."""
    r = 0.45
    K.mat("steelD")
    shell = [
        (0, r + 0.05),
        (0.02, r + 0.05),
        (0.022, r),
        (h - 0.07, r),
        (h - 0.068, r + 0.055),
        (h - 0.045, r + 0.055),
    ]
    turn(K, shell, d=Z, n=40)
    cover = [(h - 0.04, r + 0.055), (h - 0.018, r + 0.055), (h - 0.012, r - 0.05), (h + 0.01, r - 0.12)]
    turn(K, [*cover, (h + 0.02, 0.05)], d=Z, n=40)
    for z in (0.36, 0.7):
        turn(K, [(-0.012, r), (-0.012, r + 0.022), (0.012, r + 0.022), (0.012, r)], (0, 0, z), Z, 40)
    K.mat("zinc")
    for i in range(24):
        a = ray(math.pi / 12 * i)
        nut(K, a * (r + 0.028) + Z * (h - 0.018), Z, 0.028, 0.8)
        nut(K, a * (r + 0.028) + Z * (h - 0.068), -Z, 0.028, 0.4)
    for a in (0.6, 0.6 + math.pi):
        inset(K, eye_nut, ray(a) * 0.25 + Z * (h + 0.005), k=1.6)
    K.mat("castG")
    turn(K, [(h - 0.02, 0.1), (h + 0.05, 0.08), (h + 0.09, 0.066)], (0.08, -0.14, 0), Z, 20)
    inset(K, parts.level_gauge, (r + 0.21, 0, 0.14), -Y, k=0.6, h=1.2)
    K.mat("castG")
    turn(K, [(r - 0.03, 0.05), (r + 0.06, 0.04)], (0, 0, 0.14), -Y, 14)
    K.mat("bareF")
    bent(K, [(0, -r - 0.05, 0.14), (0, -r - 0.34, 0.14), (0, -r - 0.34, -0.02)], 0.03, 0.05, 14)
    inset(K, parts.lever_valve, (0, -r - 0.17, 0.14), Y, k=1.6, grip="yellow")
    inset(K, parts.nameplate, V(0, 0, 0.55) + ray(-1.0) * r, ray(-1.0), k=0.6)


def star(K, c, z0, z1, r=0.1, n=8):
    """Finned aluminium tube standing at c: n thin fins round a core, as one outline."""
    v = []
    for i in range(n):
        a = 2 * math.pi * i / n
        d, t = ray(a) * r, ray(a + math.pi / 2) * 0.0022
        v += [d - t, d + t, ray(a + math.pi / n) * 0.021]
    m, c = len(v), V(c[0], c[1], 0)
    walls = [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)]
    K.add([c + p + Z * z for z in (z0, z1) for p in v], [*walls, tuple(range(m)), tuple(range(m, 2 * m))])


@part
def ambient_panel(K, n=18, h=2.74):
    """Row of n + 1 upright finned tubes as an ambient heater: headers below and above with a boss at each
    tube, bolted rails on both faces, posts with feet, drain and vent valves, name plate. x along the row
    from its first tube, pitch 0.255 m; z = 0 is 0.3 m above the ground."""
    pitch, L = 0.255, 0.255 * n
    K.mat("alu")
    for i in range(n + 1):
        star(K, (pitch * i, 0, 0), 0.24, h - 0.22)
    K.mat("tubing")
    for i in range(n + 1):
        x = pitch * i
        for z0, z1, s in ((0.13, 0.24, 1), (h - 0.03, h - 0.22, -1)):
            K.tube((x, 0, z0), (x, 0, z1), 0.021, 10)
            turn(K, [(0.045, 0.034), (0.06, 0.03), (0.072, 0.022)], (x, 0, 0.1 if s > 0 else h), Z * s, 10)
    for z in (0.1, h):
        K.mat("bareF").tube((-0.14, 0, z), (L + 0.14, 0, z), 0.05, 18)
        inset(K, cap_joint, (-0.14, 0, z), -X)
        for x in (n // 3, 2 * n // 3):
            inset(K, weld_ring, (pitch * (x + 0.5), 0, z), X, k=0.5)
    m = max(2, round(L / 2.3)) + 1
    for i in range(m):  # posts on both faces, tied under the headers
        x = pitch * (round(n * i / (m - 1)) + (0.5 if i < m - 1 else -0.5))
        for s in (-1, 1):
            K.mat("steelD").beam((x, s * 0.17, -0.3), (x, s * 0.17, h - 0.12), 0.06)
            inset(K, foot, (x, s * 0.17, -0.3), k=0.6)
        for z in (0.014, h - 0.15):
            K.mat("steelD").beam((x, -0.17, z), (x, 0.17, z), 0.05)
        inset(K, pipe_clamp, (x, 0, 0.1), X, k=0.5)
    for z in (0.62, 1.37, 2.12):  # angle rails with a bolt between all tubes
        for s in (-1, 1):
            K.mat("steelD")
            K.beam((-0.1, s * 0.109, z), (L + 0.1, s * 0.109, z), 0.006, 0.05)
            K.beam((-0.1, s * 0.125, z - 0.022), (L + 0.1, s * 0.125, z - 0.022), 0.034, 0.006)
            K.mat("zinc")
            for i in range(n):
                nut(K, (pitch * (i + 0.5), s * 0.112, z + 0.004), Y * s, 0.022, 0.5)
        for i in range(n):
            K.tube((pitch * (i + 0.5), -0.11, z + 0.004), (pitch * (i + 0.5), 0.11, z + 0.004), 0.006, 6)
    for z, s in ((0.1, -1), (h, 1)):
        x = pitch * 1.5
        K.mat("castG")
        turn(K, [(0.045, 0.026), (0.065, 0.02), (0.1, 0.014)], (x, 0, z), Z * s, 10)
        K.mat("tubing").tube((x, 0, z + s * 0.09), (x, 0, z + s * 0.23), 0.011, 8)
        inset(K, parts.lever_valve, (x, 0, z + s * 0.14), Z, Y, k=0.7, grip="blue")
    inset(K, parts.nameplate, (pitch * 2.5, -0.1125, 1.375), -Y, k=0.35)
    K.mat("label")
    plate(K, (L * 0.5, -0.1125, 2.12), X * 0.16, Z * 0.018, -Y, 0.001)


# ---- stands, benches and valve groups between the tanks


@part
def line_post(K, h=2.5, box=False):
    """Post for the four small lines beside the tanks: anchored foot, arm with a knee, one clamp a line; box =
    junction box on the arm with its conduit. Ground at z = 0, the lines' undersides at h, x along the arm."""
    post(K, (0, 0, 0), 0.0, h - 0.08, 0.14)
    K.mat("black").beam((-0.62, 0, h - 0.075), (0.56, 0, h - 0.075), 0.1, 0.1)
    for s in (-1, 1):
        rbox(K, (0.59 * s - 0.03, 0, h - 0.075), (0.012, 0.11, 0.12), 0.002)
        K.beam((s * 0.06, 0, h - 0.42), (s * 0.34, 0, h - 0.12), 0.06)
        rib(K, (s * 0.07, 0, h - 0.125), X * s, -Z, 0.12, 0.12)
    for x, r in ((-0.38, 0.085), (-0.14, 0.03), (0.08, 0.045), (0.3, 0.03)):
        inset(K, pipe_clamp, (x, 0, h + r), Y, k=r / 0.1)
    if box:
        inset(K, parts.junction_box, (0.47, -0.055, h - 0.2), -Y, k=0.6, m="grey", glands=3)
        run = [(0.4, -0.08, h - 0.33), (0.4, -0.08, h - 0.5), (0.09, -0.09, h - 0.8), (0.09, -0.09, 0.03)]
        K.mat("zinc")
        bent(K, run, 0.016, 0.1, 10)
        for z in (0.5, 1.4):
            rbox(K, (0.075, -0.082, z), (0.07, 0.035, 0.022), 0.002)
    K.mat("yellow")
    rbox(K, (0, 0, 0.95), (0.144, 0.144, 0.3), 0.002)


@part
def lamp_post(K, h=3.2):
    """Square post with a cross-arm, two flood lights, a switch box and its cable."""
    post(K, (0, 0, 0), 0.0, h, 0.14)
    K.mat("black").beam((-0.42, 0, h - 0.03), (0.42, 0, h - 0.03), 0.07)
    K.mat("steelD")
    rbox(K, (0, 0, h + 0.006), (0.15, 0.15, 0.012), 0.002)
    for x in (-0.3, 0.3):
        inset(K, flood, (x, -0.02, h - 0.065), X, (0, -0.45, 1), k=1.1)
    inset(K, parts.junction_box, (0, -0.072, 1.45), -Y, k=0.55, m="grey", glands=2)
    K.mat("zinc")
    for x in (-0.03, 0.03):
        K.tube((x, -0.085, 1.58), (x, -0.085, h - 0.12), 0.011, 8)
    K.tube((0, -0.085, 0.0), (0, -0.085, 1.28), 0.016, 10)
    for z in (0.4, 1.0, 1.95, 2.6):
        rbox(K, (0, -0.076, z), (0.1, 0.03, 0.022), 0.002)


def tube_place(i):
    """Place of the i-th fitting on a tube bulkhead: along it, and above its lower channel."""
    return -1.0 + 0.125 * i, 0.12 + 0.23 * (i % 3)


@part
def tube_bulkhead(K, n=17):
    """Bulkhead where the thin tubes from the rack reach a control skid: plate on slotted channels, a
    fitting a tube, on the other side tubes down to a wireway on the ground 1.2 m lower. The tubes come from
    +y."""
    for z in (0.0, 0.7):
        strut(K, (-1.12, 0.0, z), (1.12, 0.0, z), -Y)
    K.mat("zinc")
    rbox(K, (0, 0.024, 0.35), (2.16, 0.006, 0.76), 0.002)
    parts.corner_screws(K, (0, 0.027, 0.35), X * 1.04, Z * 0.35, Y, 0.022)
    for i in range(n):
        x, z = tube_place(i)
        K.mat("tubing")
        turn(K, [(-0.03, 0.018), (0.012, 0.018)], (x, 0.024, z), Y, 6)
        bent(K, [(x, 0.0, z), (x, -0.07, z), (x, -0.07, -1.1)], 0.0075, 0.03, 8)
        K.mat("label")
        plate(K, (x, 0.0272, z + 0.032), X * 0.018, Z * 0.006, Y, 0.0004)
    for z in (-0.35, -0.8):
        strut(K, (-1.05, -0.1, z), (1.05, -0.1, z), Y)
        K.mat("zinc")
        for i in range(n):
            rbox(K, (tube_place(i)[0], -0.069, z), (0.03, 0.022, 0.026), 0.002)
    for x in (-1.09, 1.09):
        strut(K, (x, -0.1, -1.2), (x, -0.1, 0.72), X if x > 0 else -X)
        K.mat("zinc")
        for z in (0.0, 0.7):
            K.cbox((x, -0.05, z), (0.041, 0.1, 0.03))
    rbox(K, (0, -0.075, -1.13), (2.24, 0.14, 0.1), 0.004)
    for i in range(6):
        rbox(K, (-1.0 + 0.4 * i, -0.075, -1.129), (0.02, 0.147, 0.106), 0.002)


@part
def row_stand(K, lagged=True):
    """Low stand of the pipe row beside the upright tanks: two posts on feet, cross bars, cradle or stool
    for the row's pipe (axis 0.6 up), clamps for the four thinner lines."""
    post(K, (0, -0.52, 0), 0, 0.85, 0.08)
    post(K, (0, 0.48, 0), 0, 0.35, 0.08)
    K.mat("black")
    K.beam((0, -0.6, 0.34), (0, 0.56, 0.34), 0.08)
    K.beam((0, -0.6, 0.82), (0, -0.2, 0.82), 0.06)
    for y, z, w in ((-0.6, 0.34, 0.09), (0.56, 0.34, 0.09), (-0.6, 0.82, 0.07), (-0.2, 0.82, 0.07)):
        rbox(K, (0, y, z), (w, 0.008, w), 0.002)
    rib(K, (0, -0.48, 0.38), Y, Z, 0.1, 0.1)
    if lagged:
        inset(K, cradle, (0, 0, 0.6), k=0.8, h=0.275)
    else:
        inset(K, stool, (0, 0, 0.6), k=1.2, h=0.183)
    for y, z, r in ((-0.3, 0.91, 0.055), (-0.44, 0.88, 0.03), (0.34, 0.46, 0.08), (0.5, 0.42, 0.025)):
        inset(K, pipe_clamp, (0, y, z), k=r / 0.1)


@part
def row_group(K):
    """Valve group in the row's pipe (radius 0.12, axis z = 0.6): bolted joints, gate valve, control valve
    between reducers, branch with its own valve, relief valve with a tail pipe, drain and gauge. x = along
    the row."""
    z = 0.6
    K.mat("bareF")
    K.tube((-0.9, 0, z), (0.06, 0, z), 0.12, 24)
    K.tube((0.66, 0, z), (0.92, 0, z), 0.12, 24)
    for x in (-0.76, 0.8):
        inset(K, parts.flange, (x, 0, z), k=0.48, bolts=8)
    inset(K, parts.gate_valve, (-0.36, 0, z), k=1.2, m="castG", wheel="red")
    inset(K, parts.control_valve, (0.36, 0, z), k=0.8, top="driveF")
    K.mat("bareF")
    for x, s in ((0.06, 1), (0.66, -1)):  # reducers
        turn(K, [(0, 0.12), (0.02, 0.119), (0.045, 0.105), (0.07, 0.088), (0.11, 0.08)], (x, 0, z), X * s, 24)
    # branch towards the tank
    x = -0.02
    K.mat("castG")
    turn(K, [(0.1, 0.1), (0.135, 0.084), (0.16, 0.074)], (x, 0, z), -Y, 20)
    K.mat("bareF")
    bent(K, [(x, -0.12, z), (x, -0.95, z), (x, -0.95, 0.98), (x, -1.9, 0.98)], 0.07, 0.11, 18, 6)
    for y, h in ((-0.68, z), (-1.72, 0.98)):
        inset(K, joint, (x, y, h), Y, k=1.4, bolts=6)
    inset(K, parts.gate_valve, (x, -1.42, 0.98), Y, k=0.7, wheel="blue")
    prop(K, (x, -1.12, 0.98), Y, 0.07, 0.0)
    # relief valve with its tail pipe and rain hood
    x = 0.86
    K.mat("castG")
    turn(K, [(0.1, 0.05), (0.13, 0.036), (0.16, 0.036)], (x, 0, z), Z, 14)
    inset(K, parts.relief_valve, (x, 0, z + 0.15), Y, k=0.7)
    K.mat("bareF")
    bent(K, [(x, 0.09, z + 0.262), (x, 0.24, z + 0.262), (x, 0.24, z + 1.3)], 0.032, 0.05, 14, 5)
    K.mat("zinc")
    turn(K, [(1.27, 0.05), (1.33, 0.05), (1.36, 0.02)], (x, 0.24, z), Z, 16)
    # drain and gauge
    x = -0.64
    K.mat("castG")
    turn(K, [(0.1, 0.04), (0.14, 0.028)], (x, 0, z), -Z, 12)
    K.mat("tubing")
    bent(K, [(x, 0, z - 0.12), (x, 0, z - 0.33), (x, 0.72, z - 0.33), (x, 0.72, -0.02)], 0.02, 0.06, 12, 5)
    turn(K, [(0.11, 0.024), (0.135, 0.018), (0.137, 0.011), (0.3, 0.011)], (x, 0, z), Z, 10)
    inset(K, parts.lever_valve, (x, 0.2, z - 0.33), Y, k=1.0, grip="yellow")
    inset(K, needle_valve, (x, 0, z + 0.2), Z, -Y, k=0.6)
    small_gauge(K, (x, 0, z + 0.27), Z, (0.2, 1, 0.2), 0.055)
    # instrument tubes from the positioner to the thin line
    K.mat("tubing")
    for i in (0, 1):
        x, y, h = 0.33 + 0.04 * i, -0.24 - 0.02 * i, 1.0 + 0.02 * i
        line(
            K,
            [(x, -0.10, z + 0.42), (x, y, z + 0.42), (x, y, h), (x, -0.44, h), (x, -0.44, 0.91)],
            0.006,
            0.03,
        )


@part
def drain_group(K):
    """Drain manifold under an upright tank: header on two posts with three branches over it, two hand
    valves with red wheels, drains into the ground. x = along the header, 0.62 up."""
    z = 0.62
    K.mat("bareF").tube((-0.75, 0, z), (0.95, 0, z), 0.05, 18)
    for x, d in ((-0.75, -X), (0.95, X)):
        inset(K, cap_joint, (x, 0, z), d)
    for x in (-0.62, 0.8):
        prop(K, (x, 0, z), X, 0.05, 0.0)
    for x, q in ((-0.45, 0.95), (0.05, 0.80), (0.6, 0.95)):
        K.mat("castG")
        turn(K, [(0.035, 0.05), (0.06, 0.04), (0.08, 0.036)], (x, 0, z), Z, 14)
        turn(K, [(0.035, 0.05), (0.06, 0.044)], (x, 0, z), Y, 14)
        K.mat("bareF")
        bent(K, [(x, 0, z + 0.04), (x, 0, q), (x, -0.62, q), (x, -0.62, -0.02)], 0.035, 0.06, 14, 5)
        inset(K, joint, (x, -0.3, q), Y, k=0.7)
        inset(K, joint, (x, -0.62, 0.45), Z, k=0.7)
        K.mat("concL")
        turn(K, [(-0.02, 0.1), (0.02, 0.09), (0.022, 0.045)], (x, -0.62, 0), Z, 18)
    for x in (-0.45, 0.6):
        inset(K, parts.gate_valve, (x, 0.2, z), Y, k=0.5, wheel="red")
        K.mat("bareF").tube((x, 0.05, z), (x, 0.38, z), 0.045, 16)
        inset(K, cap_joint, (x, 0.38, z), Y, k=0.9)
    K.mat("tubing").tube((0.05, 0, z), (0.05, 0.12, z), 0.02, 10)
    inset(K, parts.lever_valve, (0.05, 0.15, z), Y, k=1.0, grip="yellow")
    small_gauge(K, (0.3, 0, z + 0.045), Z, (0.2, 1, 0.2), 0.055)


@part
def valve_bench(K):
    """Low valve bench of the gas front: frame of square tube, four lines with five valves each, clamps on
    cross bars, fire-sleeved hoses between them. Ground at z = 0; x 0.6 to 3.2, y -0.5 to 0.12."""
    ends = (0.62, 1.9, 3.18)
    for x in ends:
        for y in (-0.5, 0.12):
            post(K, (x, y, 0), 0, 1.22, 0.065)
        for z in (0.24, 1.19):
            K.mat("black").beam((x, -0.5, z), (x, 0.12, z), 0.05)
    for y in (-0.5, 0.12):
        K.mat("black")
        for z in (0.24, 1.19):
            K.beam((0.62, y, z), (3.18, y, z), 0.05)
        for x, d in ((0.62, 1), (1.9, -1), (1.9, 1), (3.18, -1)):
            rib(K, (x + d * 0.032, y, 1.165), X * d, -Z, 0.09, 0.09, 0.008)
            rib(K, (x + d * 0.032, y, 0.265), X * d, Z, 0.09, 0.09, 0.008)
    for i, (y, z) in enumerate(((-0.4, 0.42), (-0.18, 0.62), (-0.36, 0.9), (0.02, 0.96))):
        e = 3.65 if i == 0 else 3.42
        K.mat("bareF").tube((0.42, y, z), (e, y, z), 0.03, 16)
        inset(K, cap_joint, (0.42, y, z), -X, k=0.6)
        inset(K, cap_joint, (e, y, z), X, k=0.6)
        for x in ends:  # clamp on a flat bar between the posts
            K.mat("steelD").beam((x + 0.045, -0.53, z - 0.052), (x + 0.045, 0.15, z - 0.052), 0.05, 0.03)
            inset(K, pipe_clamp, (x + 0.045, y, z), k=0.3)
        for j in range(5):
            x, kind = 0.88 + 0.52 * j + 0.05 * (i % 2), (i + 2 * j) % 4
            if kind == 3:
                inset(K, air_valve, (x, y, z), k=1.0, m="red" if i % 2 else "orange", along=True)
            elif kind == 2:
                inset(K, regulator, (x, y, z), k=1.05)
            else:
                inset(K, parts.lever_valve, (x, y, z), k=1.55, grip="blue" if kind else "red")
            if j % 2 == i % 2:
                inset(K, joint, (x + 0.2, y, z), k=0.6)
    for i in range(6):  # hoses from the lowest line over the bench to the rear one
        x = 1.12 + 0.36 * i
        a, b = V(x, -0.4, 0.42), V(x + 0.14, 0.02, 0.96)
        K.mat("castG")
        turn(K, [(0.02, 0.026), (0.055, 0.02)], a, -Y, 12)
        turn(K, [(0.02, 0.026), (0.055, 0.02)], b, Z, 12)
        up = 0.05 * (i % 3)
        over = [V(x, -0.66, 0.62), V(x + 0.05, -0.64, 1.05 + up), V(x + 0.12, -0.25, 1.4 + up)]
        hose(K, [a - Y * 0.05, a - Y * 0.2, *over, b + Z * 0.3, b + Z * 0.05], 0.018, 0.16, "sleeveF")
    strut(K, (0.65, -0.553, 0.75), (3.15, -0.553, 0.75), -Y)
    inset(K, parts.junction_box, (2.95, -0.575, 0.75), -Y, k=0.6, m="grey", glands=4)
    K.mat("rubber")
    for i in range(4):
        x, u = 2.84 + 0.08 * i, 2.8 - 0.1 * i
        bent(K, [(x, -0.62, 0.62), (x, -0.62, 0.45), (u, -0.6, 0.3), (u, -0.55, -0.02)], 0.008, 0.1, 6)
