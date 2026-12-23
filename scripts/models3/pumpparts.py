"""Detailed parts of the pump farm and of the plumbing beside Pad 1, for use like parts.py (same rules).

Shapes: a ground-level picture of the pump rows of June 2025, aerial photos of 7 and 13 December 2026 and
ground-level photos of 5 November 2026. Small fittings that no picture shows, and everything inside the pumps'
lanterns, are drawn the way such machines are usually built. No maker's name or logo is shown."""

import math

import numpy as np

import materials
import parts
import steelwork
from kit import COL, V, unit
from parts import (
    X,
    Y,
    Z,
    bent,
    cable,
    corner_screws,
    line,
    part,
    plate,
    rbox,
    screws,
    small_gauge,
    torus,
    turn,
)

PAD = 1.3  # top of the concrete pad
Z_HIGH, Z_LOW = 6.3, 4.2  # discharge (south) deck and suction (north) deck of the pump rows
Z_SUCTION, Z_DISCHARGE = 5.12, 7.1  # pipe centres
COL.update(
    {
        "bareline": (0.44, 0.41, 0.37),  # dull stainless of the pump stands and the lines beside them
        "flangegrey": (0.53, 0.53, 0.52),
        "weathered": (0.62, 0.58, 0.53),  # bare stainless headers, paler than "taupe"
        "motorgrey": (0.29, 0.31, 0.335),  # paint of the big motors
        "hoseR": (0.52, 0.15, 0.09),  # red braided seal hoses
        "bronzed": (0.47, 0.41, 0.33),  # bare pipe tinted by the heat of its welds
        "driveG": (0.33, 0.37, 0.41),  # grey bodies of the small valve drives
        "driveRed": (0.27, 0.05, 0.06),  # drum drives of Pad 1
        "lampG": (0.10, 0.42, 0.20),  # green signal lamps
        "tag": (0.72, 0.52, 0.08),  # yellow tag plates
        "laminate": (0.20, 0.13, 0.08),  # pressed layers of the pads under the rack
        "jacket": (0.08, 0.083, 0.09),  # black jacket of insulated pipes, streaked by dust and rain
        "foamedge": (0.60, 0.40, 0.12),  # yellow foam at the cut ends of the insulation
        "shelltan": (0.57, 0.51, 0.44),  # brown exchanger shells
        "cladding": (0.62, 0.59, 0.54),  # sheet metal of the northern vessels
        "earthstrap": (0.42, 0.24, 0.15),  # flat copper braid, dulled
        "conduit": (0.25, 0.26, 0.28),  # grey plastic-coated conduit
    }
)
_bare = materials.surf(0.48, 2, (0.10, 0.09, 0.08), 0.12, metal=0.25, streak=0.14, part=(0.08, 0.03))
materials.SURF.update(
    {
        "bareline": _bare,
        "flangegrey": _bare,
        "weathered": _bare,
        "motorgrey": materials.surf(0.34, 3, (0.06, 0.06, 0.06), 0.08, streak=0.08, part=(0.04, 0.0)),
        "bronzed": materials.surf(0.38, 1.5, (0.2, 0.22, 0.25), 0.12, metal=0.6),
        "driveG": materials.surf(0.45, 1.5, (0.08, 0.08, 0.08), 0.08),
        "jacket": materials.surf(0.6, 2, (0.35, 0.30, 0.25), 0.1, streak=0.5, part=(0.25, 0.05)),
        "hoseR": materials.surf(0.55, 0.6, (0.12, 0.12, 0.12), 0.08),
        "conduit": materials.surf(0.55, 1.5, (0.08, 0.08, 0.08), 0.08, streak=0.06),
    }
)


# ---- strokes


def sub(K, what, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0, **look):
    """Draws a part into the part being drawn; arguments as for placing it."""
    x = unit(V(*x))
    z = V(*z) - x * (V(*z) @ x)
    z = unit(z)
    M = np.eye(4)
    M[:3, :3] = np.array([x, np.cross(z, x), z]).T * k
    M[:3, 3] = at
    T, cur = K.T, K.cur
    K.T = T @ M
    what.draw(K, **look)
    K.T, K.cur = T, cur  # the colour in use stays as it was


def hexnut(K, p, d, w, stick=0.5):
    """Plain nut with the end of its stud: a third of the faces of parts.nut."""
    p, d = V(*p), unit(V(*d))
    turn(K, [(0, w * 0.58), (w * 0.8, w * 0.58), (w * 0.9, w * 0.47)], p, d, 6)
    if stick:
        turn(K, [(w * 0.8, w * 0.3), (w * (0.9 + stick), w * 0.3)], p, d, 6)


def bolted(K, c, d, r, n, half, w, stick=0.5, both=True, turned=0.5):
    """Ring of n studs with plain nuts on both sides of a joint; half = half the grip."""
    c, d = V(*c), unit(V(*d))
    _, a, b = K._fr(c, c + d)
    for i in range(n):
        t = 2 * math.pi * (i + turned) / n
        p = c + (a * math.cos(t) + b * math.sin(t)) * r
        hexnut(K, p + d * half, d, w, stick)
        if both:
            hexnut(K, p - d * half, -d, w, stick)


def bead(K, c, d, r, n=22, w=0.011):
    """Weld bead round a pipe of radius r at c, across d."""
    turn(K, [(-w, r * 0.998), (-w * 0.5, r + w * 0.45), (w * 0.5, r + w * 0.45), (w, r * 0.998)], c, d, n)


def band(K, c, d, r, w=0.02, t=0.004, n=24):
    """Flat band of width 2 w round a pipe."""
    turn(K, [(-w, r), (-w, r + t), (w, r + t), (w, r)], c, d, n)


def elbows(pts, bend):
    """(corner, way in, way out, length cut off each leg) of every true corner of a polyline."""
    P = [V(*p) for p in pts]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, w = unit(b - a), unit(c - b)
        ang = math.acos(max(-1.0, min(1.0, float(u @ w))))
        if ang > 0.1:
            legs = 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b)
            yield b, u, w, min(bend * math.tan(ang / 2), *legs)


def piped(K, pts, r, bend=None, n=18, steps=7):
    """Welded pipe: true elbows with a bead at both ends of each. bend = radius of the elbows, else 3 r."""
    bend = bend or 3 * r
    bent(K, pts, r, bend, n, steps)
    for b, u, w, cut in elbows(pts, bend):
        bead(K, b - u * cut, u, r, n)
        bead(K, b + w * cut, w, r, n)


def ribbed(K, pts, r, bend=None, pitch=0.035, n=10):
    """Flexible conduit or bellows hose: a tube with close rings on its straight parts."""
    bend = bend or 5 * r
    bent(K, pts, r, bend, n, 6)
    path = [V(*pts[0])]
    for b, u, w, cut in elbows(pts, bend):
        path += [b - u * cut, b + w * cut]
    path.append(V(*pts[-1]))
    for a, b in zip(path[::2], path[1::2]):
        d = b - a
        m = int(np.linalg.norm(d) / pitch)
        for i in range(1, m):
            turn(K, [(-0.3 * pitch, r), (0, r * 1.13), (0.3 * pitch, r)], a + d * i / m, d, n)


def wall(K, r, z0, z1, a0, a1, t=0.02, n=4):
    """Piece of an upright round wall about z, from angle a0 to a1 (degrees), t thick inwards."""
    v, f = [], []
    for a in np.radians(np.linspace(a0, a1, n + 1)):
        for q, z in ((r, z0), (r, z1), (r - t, z1), (r - t, z0)):
            v.append((q * math.cos(a), q * math.sin(a), z))
    for i in range(n):
        f += [(4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k, 4 * i + k) for k in range(4)]
    K.add(v, [*f, (0, 1, 2, 3), (4 * n + 3, 4 * n + 2, 4 * n + 1, 4 * n)])


def around(a, r, z):
    """Point at compass angle a (degrees), distance r and height z."""
    return V(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), z)


def outline(K, pts, axis, t):
    """Plate of thickness t from a flat outline; axis = its normal (t/2 lies to either side of the outline)."""
    axis = unit(V(*axis))
    p = [V(*q) for q in pts]
    n = len(p)
    K.add(
        [q + axis * s * t / 2 for s in (-1, 1) for q in p],
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )


def side_plate(K, a, r, z, w, h, t=0.006):
    """Flat plate on a round body: angle, radius of its back, height, width, height, thickness."""
    o = around(a, 1, 0)
    plate(K, around(a, r, z), V(-o[1], o[0], 0) * w / 2, Z * h / 2, o, t)


def boxed(K, c, o, size, b=0.01):
    """Chamfered box at c, turned about z so that its second side looks along o."""
    o = unit(V(o[0], o[1], 0))
    M = np.eye(4)
    M[:3, :3] = np.array([V(o[1], -o[0], 0), o, Z]).T
    M[:3, 3] = c
    T = K.T
    K.T = T @ M
    rbox(K, (0, 0, 0), size, b)
    K.T = T


# ---- joints and supports


@part
def joint(K, m="flangegrey", bolts=8):
    """Flange pair for small pipes, drawn for a pipe of radius R = 0.1: parts.flange with less detail."""
    R = 0.1
    K.mat(m)
    for s in (-1, 1):
        turn(
            K,
            [(0.002, 1.3 * R), (0.005, 1.72 * R), (0.029, 1.72 * R), (0.031, 1.68 * R), (0.031, 1.24 * R)]
            + [(0.066, 1.06 * R), (0.074, 1.06 * R), (0.082, R)],
            d=X * s,
            n=22,
        )
    K.mat("tubing").tube(X * -0.002, X * 0.002, 1.3 * R, 22)
    K.mat("zinc")
    bolted(K, (0, 0, 0), X, 1.48 * R, bolts, 0.031, 0.03 if bolts < 10 else 0.024)


@part
def jack_stand(K, h=0.6, m="flangegrey"):
    """Height-adjustable stand under a pipe of radius R = 0.25: cradle, two threaded rods between two plates,
    post and foot plate at z = -h."""
    R = 0.25
    K.mat(m)
    for s in (-1, 1):
        a = [math.radians(-90 + s * q) for q in (4, 20, 36, 52)]
        for p, q in zip(a, a[1:]):
            u, w = (V(0, math.cos(t), math.sin(t)) * (R + 0.008) for t in (p, q))
            K.beam(u, w, 0.2, 0.014, up=(u + w) / 2)
    rbox(K, (0, 0, -R - 0.06), (0.16, 0.012, 0.11), 0.002)
    rbox(K, (0, 0, -R - 0.06), (0.012, 0.16, 0.11), 0.002)
    top, low = -R - 0.12, max(-h + 0.12, -R - 0.25)
    for z in (top, low):
        rbox(K, (0, 0, z), (0.2, 0.3, 0.018), 0.003)
    if low + h > 0.05:
        K.tube((0, 0, -h), (0, 0, low), 0.05, 14)
        for s in (-1, 1):
            rbox(K, (0, s * 0.075, -h + 0.05), (0.01, 0.06, 0.09), 0.002)
    rbox(K, (0, 0, -h + 0.008), (0.26, 0.26, 0.016), 0.003)
    K.mat("zinc")
    for y in (-0.11, 0.11):
        K.tube((0, y, low - 0.05), (0, y, top + 0.05), 0.013, 8)
        for z, d in ((top + 0.009, 1), (top - 0.009, -1), (low + 0.009, 1), (low - 0.009, -1)):
            hexnut(K, (0, y, z), (0, 0, d), 0.036, 0)
    for x in (-0.1, 0.1):
        for y in (-0.1, 0.1):
            hexnut(K, (x, y, -h + 0.016), Z, 0.022, 0.6)


@part
def strap_stand(K, h=0.8, r=0.3, m="flangegrey"):
    """Stand under a jacketed header of radius r: post with ribs, saddle, round strap with nuts; foot plate at
    z = -h."""
    K.mat(m)
    K.tube((0, 0, -h), (0, 0, -r - 0.07), 0.056, 16)
    rbox(K, (0, 0, -h + 0.012), (0.3, 0.26, 0.024), 0.004)
    rbox(K, (0, 0, -r - 0.05), (0.2, 2 * r + 0.14, 0.02), 0.004)
    for s in (-1, 1):
        foot = [(0.05, -h + 0.02), (0.125, -h + 0.02), (0.125, -h + 0.04), (0.05, -h + 0.18)]
        head = [(0.05, -r - 0.06), (r + 0.04, -r - 0.06), (r + 0.02, -r - 0.08), (0.05, -r - 0.24)]
        for rib in (foot, head):
            outline(K, [(0, s * y, z) for y, z in rib], X, 0.01)
        for a in (12, 32):  # saddle
            p, q = (
                V(0, s * math.sin(math.radians(t)), -math.cos(math.radians(t))) * (r + 0.008)
                for t in (a - 10, a + 10)
            )
            K.beam(p, q, 0.18, 0.012, up=(p + q) / 2)
        rbox(K, (0, s * r * 0.36, -r - 0.005), (0.16, 0.012, 0.09), 0.002)
    K.mat("zinc")
    R = r + 0.018
    arc = [(0, R * math.cos(w), R * math.sin(w)) for w in np.linspace(0, math.pi, 15)]
    bent(K, [(0, R, -r - 0.09), *arc, (0, -R, -r - 0.09)], 0.011, 0.011, 8, 1)
    for s in (-1, 1):
        hexnut(K, (0, s * R, -r - 0.04), Z, 0.034, 0)
        hexnut(K, (0, s * R, -r - 0.06), -Z, 0.034, 0.4)
        for x in (-0.11, 0.11):
            hexnut(K, (x, s * 0.095, -h + 0.024), Z, 0.026, 0.5)


@part
def rail_panel(K, length=2.0, h=1.07, kick=True, m="black"):
    """Handrail panel along x from 0 to length: one tube bent down into both end posts, middle rail, inner
    posts, foot plates with bolts, toe board. Stands on z = 0."""
    K.mat(m)
    r = 0.021
    e = 0.035
    bent(K, [(e, 0, 0), (e, 0, h), (length - e, 0, h), (length - e, 0, 0)], r, 0.1, 8, 4)
    K.tube((e, 0, h * 0.52), (length - e, 0, h * 0.52), r * 0.9, 8)
    n = max(1, round(length / 1.5))
    for i in range(1, n):
        K.tube((length * i / n, 0, 0), (length * i / n, 0, h), r, 8)
    if kick:
        rbox(K, (length / 2, 0.024, 0.06), (length - 0.02, 0.006, 0.1), 0.001)
    for i in range(n + 1):
        x = min(max(length * i / n, 0.05), length - 0.05)
        K.mat(m)
        rbox(K, (x, 0, 0.006), (0.095, 0.11, 0.012), 0.002)
        K.mat("zinc")
        for y in (-0.038, 0.038):
            hexnut(K, (x + 0.03, y, 0.012), Z, 0.017, 0.4)


# ---- the big pumps of the north row


def louvre_band(K, r, z0, z1, n, m="steel"):
    """Band of narrow openings round a drum: dark ring behind upright bars and hoops."""
    K.mat("rubber").tube((0, 0, z0), (0, 0, z1), r - 0.02, 40)
    K.mat(m)
    for i in range(n):
        o = around(360 * i / n, 1, 0)
        K.beam(o * (r - 0.006) + Z * z0, o * (r - 0.006) + Z * z1, 0.02, 0.012, up=o)
    for z in np.linspace(z0, z1, 4):
        band(K, (0, 0, z), Z, r - 0.012, 0.007, 0.014, 40)
    for k in range(4):
        side_plate(K, 90 * k + 20, r - 0.004, (z0 + z1) / 2, 0.09, z1 - z0, 0.012)


def terminal_box(K, a, r, z, size, m):
    """Big electric box on brackets beside a drum: door with hinges and screws, rain lid. Returns its middle."""
    w, d, h = size
    o = around(a, 1, 0)
    s = V(-o[1], o[0], 0)
    c = around(a, r, z)
    front = c + o * (d / 2 + 0.019)
    K.mat(m)
    boxed(K, c, o, (w, d, h), 0.012)
    boxed(K, c + o * (d / 2 + 0.011), o, (w + 0.014, 0.016, h + 0.014), 0.004)
    boxed(K, c + Z * (h / 2 + 0.01) + o * 0.02, o, (w + 0.05, d + 0.07, 0.012), 0.003)
    for i in (-1, 1):
        boxed(K, c - o * (d / 2 + 0.04) + Z * i * h * 0.3, o, (w * 0.6, 0.1, 0.05), 0.004)
    K.mat("zinc")
    for i in (-0.36, -0.12, 0.12, 0.36):
        for j in (-1, 1):
            turn(K, [(0, 0.013), (0.012, 0.013)], front + s * j * (w / 2 - 0.025) + Z * i * h, o, 6)
    for i in (-0.3, 0.3):
        q = c + o * d / 2 - s * (w / 2 + 0.012) + Z * i * h
        K.tube(q - Z * 0.05, q + Z * 0.05, 0.011, 8)
    K.mat("label")
    plate(K, front + Z * h * 0.22, s * 0.07, Z * 0.035, o, 0.003)
    K.mat("yellow")
    plate(K, front - Z * h * 0.02, s * 0.045, Z * 0.045, o, 0.003)
    return c


@part
def big_motor(K, m="motorgrey"):
    """Upright motor of the north row, 1.6 m wide, on its open lantern. Origin on the axis at the height of the
    discharge deck; the lantern stands on z = 1.06, the motor's top is at z = 5.0.

    The picture shows the seam, the band of openings, the air intake, the boxes with their conduit, the plates
    and the sensor lead, the lantern's windows, its guards and its ears with an eye."""
    r = 0.8
    low, top, z0, z1 = 1.12, 2.11, 2.25, 5.0
    # lantern: bottom ring, four walls, windows, guards, ears, top ring
    K.mat("weathered")
    for z in (low, top):
        turn(K, [(z - 0.06, 0.5), (z - 0.06, 0.66), (z - 0.004, 0.66), (z, 0.655), (z, 0.45)], d=Z, n=36)
    for k in range(4):
        a = 90 * k + 25
        o = around(a, 1, 0)
        s = V(-o[1], o[0], 0)
        K.mat("weathered")
        wall(K, 0.58, low, top - 0.05, a - 29, a + 29, 0.022, 7)
        for e in (-29, 29):
            q = around(a + e, 0.57, 0)
            K.beam(q + Z * low, q + Z * (top - 0.05), 0.05, 0.05, up=q)
        ear = ((0.57, -0.1), (0.69, -0.1), (0.72, -0.16), (0.72, -0.3), (0.62, -0.88), (0.57, -0.88))
        outline(K, [o * u + Z * (top + w) for u, w in ear], s, 0.024)
        K.mat("rubber")
        turn(K, [(-0.0135, 0.027), (0.0135, 0.027)], o * 0.675 + Z * (top - 0.2), s, 12)
        # guard over the lower half of the window: a sheet with rows of slots
        K.mat("weathered")
        wall(K, 0.566, low + 0.01, low + 0.44, a + 30, a + 60, 0.006, 3)
        K.mat("rubber")
        for i in range(7):
            wall(K, 0.5675, low + 0.12 + 0.03 * i, low + 0.133 + 0.03 * i, a + 37, a + 53, 0.004, 2)
        K.mat("zinc")
        for e in (32, 58):
            for z in (low + 0.05, low + 0.4):
                turn(K, [(0, 0.011), (0.01, 0.011)], around(a + e, 0.566, z), around(a + e, 1, 0), 6)
    # inside: shaft, spacer coupling with bolts, seal housing with its gland plate
    K.mat("tubing").tube((0, 0, low), (0, 0, z0), 0.055, 14)
    K.mat("steelD")
    hub = [(1.52, 0.09), (1.54, 0.17), (1.6, 0.17), (1.6, 0.1), (1.88, 0.1), (1.88, 0.17), (1.94, 0.17)]
    turn(K, [*hub, (1.95, 0.09)], d=Z, n=20)
    seal = [(0, 0.3), (0.1, 0.3), (0.1, 0.2), (0.24, 0.19), (0.27, 0.12)]
    turn(K, [(low + u, w) for u, w in seal], d=Z, n=24)
    K.mat("zinc")
    bolted(K, (0, 0, 1.57), Z, 0.14, 8, 0.03, 0.026, 0.3)
    bolted(K, (0, 0, 1.91), Z, 0.14, 8, 0.03, 0.026, 0.3)
    bolted(K, (0, 0, low + 0.1), Z, 0.25, 8, 0, 0.034, 0.5, False)
    bolted(K, (0, 0, low), Z, 0.622, 20, 0, 0.036, 0.5, False)
    bolted(K, (0, 0, top - 0.03), Z, 0.618, 16, 0.03, 0.032, 0.5)
    # open ring between lantern and motor
    K.mat("black").tube((0, 0, top), (0, 0, z0 + 0.03), 0.4, 20)
    for k in range(12):
        o = around(30 * k + 7, 1, 0)
        K.beam(o * 0.38 + Z * (top + 0.07), o * 0.62 + Z * (top + 0.07), 0.03, 0.14, up=Z)
    # casing: lip, lower drum with the air intake cut out, seam, upper drum, cap
    K.mat(m)
    sill, head, seam, vent = z0 + 0.42, z0 + 1.5, z1 - 1.0, z1 - 0.36
    lip = [(0, 0.45), (0, 0.6), (0.03, 0.74), (0.06, r + 0.008), (0.085, r + 0.008), (0.09, r)]
    turn(K, [*((z0 + u, w) for u, w in lip), (sill, r)], d=Z, n=48)
    wall(K, r, sill, head, 130, 442, 0.05, 39)
    K.tube((0, 0, head), (0, 0, seam), r, 48)
    band(K, (0, 0, seam), Z, r - 0.004, 0.012, 0.012, 48)
    K.tube((0, 0, seam), (0, 0, vent), r - 0.012, 48)
    rim = [(-0.1, r - 0.012), (-0.1, r + 0.006), (-0.012, r + 0.006), (0, r - 0.01), (0.004, r * 0.6)]
    turn(K, [(z1 + u, w) for u, w in rim], d=Z, n=48)
    u, w = around(82, 1, 0), around(130, 1, 0)
    mid = unit(u + w)
    for q in (u, w):
        p = q * r * 0.97 - mid * 0.13
        K.beam(p + Z * sill, p + Z * head, 0.03, 0.27, up=mid)
    back = (u + w) * r * 0.485 - mid * 0.26
    K.beam(back + Z * sill, back + Z * head, 0.68, 0.02, up=mid)
    deep = mid * 0.27
    for z in (sill, head):
        floor = [u * r * 0.985, w * r * 0.985, w * r * 0.97 - deep, u * r * 0.97 - deep]
        outline(K, [q + Z * z for q in floor], Z, 0.012)
    side = V(-mid[1], mid[0], 0)
    K.mat("rubber")
    for i in range(9):  # slits of the filter behind the opening
        plate(K, back + mid * 0.011 + Z * (sill + 0.16 + 0.095 * i), side * 0.26, Z * 0.022, mid, 0.003)
    louvre_band(K, r - 0.012, vent, z1 - 0.1, 96)
    # top: cover, hub, lifting eyes, rim screws
    K.mat("grey")
    lid = [(0, 0.744), (0.012, 0.744), (0.016, 0.496), (0.045, 0.48), (0.05, 0.456), (0.05, 0.1)]
    turn(K, [(z1 + u, w) for u, w in lid], d=Z, n=36)
    K.mat("zinc")
    screws(K, (0, 0, z1 + 0.012), Z, r * 0.86, 24, 0.024)
    screws(K, (0, 0, z1 + 0.046), Z, r * 0.5, 8, 0.03)
    K.mat("steelD")
    turn(K, [(z1 + 0.05, 0.075), (z1 + 0.09, 0.075), (z1 + 0.105, 0.05)], d=Z, n=16)
    for a in (75, 165, 255, 345):
        o = around(a, 1, 0)
        turn(K, [(z1 + 0.012, 0.035), (z1 + 0.03, 0.035)], o * r * 0.76, Z, 10)
        torus(K, o * r * 0.76 + Z * (z1 + 0.075), V(-o[1], o[0], 0), 0.04, 0.013, 16, 6)
    # small things on the casing: plugs, screws along the seams, plates
    for a, z in ((235, z1 - 0.62), (222, z1 - 0.86), (262, z1 - 1.14)):
        o = around(a, 1, 0)
        plug = [(0, 0.05), (0.012, 0.05), (0.016, 0.034), (0.05, 0.03), (0.055, 0.02)]
        turn(K, plug, o * (r - 0.014) + Z * z, o, 14)
    K.mat("zinc")
    screw = [(0, 0.012), (0.012, 0.012), (0.014, 0.009)]
    for i in range(24):
        a = 15 * i + 4
        turn(K, screw, around(a, r - 0.012, seam + 0.035), around(a, 1, 0), 6)
        turn(K, screw, around(a, r, z0 + 0.14), around(a, 1, 0), 6)
    K.mat("tubing")
    side_plate(K, 203, r - 0.002, z1 - 1.32, 0.15, 0.19)
    K.mat("label")
    side_plate(K, 203, r - 0.002, z1 - 1.52, 0.17, 0.075)
    side_plate(K, 14, r - 0.002, z1 - 1.5, 0.2, 0.12)
    K.mat("rubber")
    for i in range(4):
        side_plate(K, 203, r + 0.004, z1 - 1.27 - 0.035 * i, 0.11 - 0.03 * (i % 2), 0.01, 0.002)
        side_plate(K, 14, r + 0.004, z1 - 1.465 - 0.024 * i, 0.15 - 0.04 * (i % 2), 0.007, 0.002)
    # terminal box with its flexible conduit, union and rigid pipe down to the deck
    c = terminal_box(K, 48, 1.03, z1 - 1.35, (0.5, 0.34, 0.74), m)
    K.mat("zinc")
    p = c - Z * 0.37
    turn(K, [(0, 0.085), (0.03, 0.085), (0.03, 0.075), (0.09, 0.075)], p, -Z, 8)
    q = around(50, 1.14, 1.34)
    K.mat("conduit")
    ribbed(K, [p - Z * 0.08, p - Z * 0.8, q + Z * 0.55, q + Z * 0.06], 0.062, 0.6, 0.05, 12)
    K.mat("zinc")
    turn(K, [(-0.05, 0.07), (-0.05, 0.088), (0.06, 0.088), (0.06, 0.07), (0.1, 0.07)], q, Z, 8)
    K.mat("steel").tube(q - Z * 0.04, (q[0], q[1], 0.0), 0.05, 14)
    for z in (0.35, 0.95):
        band(K, (q[0], q[1], z), Z, 0.05, 0.03, 0.012, 14)
    K.mat("black")
    o = around(50, 1, 0)
    q = around(50, 1.23, 0)
    K.beam(q, q + Z * 1.1, 0.05, 0.05, up=o)
    rbox(K, q + Z * 0.006, (0.16, 0.16, 0.012), 0.002)
    # heater box, its glands and looped cable, cast junction head on the lantern, lead into the lantern
    o = around(210, 1, 0)
    s = V(-o[1], o[0], 0)
    c = around(210, r + 0.12, z0 + 0.42)
    K.mat(m)
    boxed(K, c, o, (0.38, 0.22, 0.44), 0.012)
    boxed(K, c + o * 0.118, o, (0.39, 0.014, 0.45), 0.004)
    K.mat("zinc")
    corner_screws(K, c + o * 0.125, s * 0.165, Z * 0.19, o, 0.02)
    K.mat("label")
    plate(K, c + o * 0.126 + Z * 0.06 - s * 0.05, s * 0.055, Z * 0.035, o, 0.003)
    j = around(213, 0.78, low + 0.72)
    K.mat("grey")
    cast = [(-0.05, 0.035), (-0.05, 0.062), (0.03, 0.062), (0.03, 0.07), (0.055, 0.07), (0.06, 0.06)]
    turn(K, cast, j, o, 14)
    K.tube(j - Z * 0.11, j + Z * 0.11, 0.03, 10)
    K.mat("zinc")
    for e in (-1, 1):
        gland = [(0.0, 0.032), (0.03, 0.032), (0.035, 0.024), (0.06, 0.02)]
        turn(K, gland, c + s * e * 0.1 - Z * 0.22, -Z, 6)
        turn(K, [(0.09, 0.036), (0.13, 0.036)], j, Z * e, 6)
    K.mat("steel").tube(j - Z * 0.1, (j[0], j[1], 0), 0.022, 10)
    for z in (0.3, 0.8):
        band(K, (j[0], j[1], z), Z, 0.022, 0.02, 0.008, 10)
    K.mat("rubber")
    end = c + s * 0.1
    bent(K, [end - Z * 0.27, end - Z * 0.42, j + s * 0.02 + Z * 0.3, j + Z * 0.12], 0.019, 0.12, 8, 5)
    end = c - s * 0.1
    lead = [end - Z * 0.27, end - Z * 0.4, around(238, 0.8, low + 0.8), around(252, 0.6, low + 0.76)]
    bent(K, [*lead, around(252, 0.4, low + 0.7)], 0.013, 0.1, 8, 5)
    # sensor arm near the top, its head, the hanging lead with clips
    o = around(228, 1, 0)
    a = around(228, r - 0.02, z1 - 0.62)
    b = a + o * 0.3 + Z * 0.06
    K.mat("steel").tube(a, b, 0.014, 8)
    turn(K, [(-0.02, 0.03), (0.02, 0.03)], a + o * 0.02, o, 10)
    K.mat("grey")
    drum = [(-0.05, 0.028), (-0.04, 0.038), (0.03, 0.038), (0.035, 0.046), (0.055, 0.046), (0.06, 0.036)]
    turn(K, drum, b, Z, 14)
    K.mat("rubber")
    lead = [b - Z * 0.04, b - Z * 0.2 + o * 0.02, around(222, r + 0.16, z1 - 1.1)]
    lead += [around(214, r + 0.02, z1 - 1.32), around(213, r + 0.016, z1 - 1.9), c + Z * 0.22 + s * 0.06]
    bent(K, lead, 0.0115, 0.18, 8, 5)
    K.mat("zinc")
    for z in (z1 - 1.36, z1 - 1.62, z1 - 1.88):
        side_plate(K, 213.4, r - 0.002, z, 0.07, 0.03, 0.03)
    # second head on the lantern's other side: temperature leads of the bearing
    o = around(300, 1, 0)
    j = around(300, 0.68, low + 0.66)
    K.mat("grey")
    cast = [(-0.08, 0.03), (-0.05, 0.05), (0.02, 0.05), (0.02, 0.056), (0.045, 0.056), (0.05, 0.045)]
    turn(K, cast, j, o, 14)
    K.mat("rubber")
    lead = [j + Z * 0.04, j + Z * 0.2, around(300, 0.75, z0 + 0.1), around(300, r + 0.01, z0 + 0.3)]
    bent(K, [*lead, around(300, r + 0.01, z0 + 0.55)], 0.011, 0.08, 7, 4)


@part
def pair(K, m="flangegrey", bolts=16):
    """Flange pair for a pipe of radius R = 0.25 with plain nuts: half the faces of parts.flange, for places
    where many stand close together."""
    R = 0.25
    K.mat(m)
    for s in (-1, 1):
        turn(
            K,
            [(0.003, 1.22 * R), (0.004, 1.49 * R), (0.046, 1.49 * R), (0.05, 1.47 * R), (0.05, 1.18 * R)]
            + [(0.105, 1.045 * R), (0.115, 1.03 * R), (0.123, 1.03 * R), (0.131, R)],
            d=X * s,
            n=30,
        )
    K.mat("tubing").tube(X * -0.004, X * 0.004, 1.22 * R, 30)
    K.mat("zinc")
    bolted(K, (0, 0, 0), X, 1.345 * R, bolts, 0.05, 0.042)


@part
def tied_joint(K, length=1.6, m="flangegrey"):
    """Expansion joint for a pipe of radius R = 0.25: bellows under a smooth cover between two flange pairs, held
    by four tie rods in three-cornered lugs. x along the pipe, origin in the middle."""
    R, h = 0.25, length / 2
    for s in (-1, 1):
        sub(K, pair, X * s * h, m=m)
    K.mat(m)
    turn(
        K,
        [(-h + 0.12, R), (-h + 0.2, R), (-h + 0.24, 1.24 * R), (h - 0.42, 1.24 * R), (h - 0.42, 1.16 * R)],
        n=32,
    )
    rings = [(h - 0.42 + 0.03 * i, R * (1.18 if i % 2 else 1.03)) for i in range(9)]
    K.mat("tubing")
    turn(K, [*rings, (h - 0.17, R)], n=32)
    K.mat(m)
    turn(K, [(h - 0.18, R), (h - 0.18, 1.1 * R), (h - 0.13, 1.1 * R), (h - 0.12, R)], n=32)
    for a in (45, 135, 225, 315):
        o = V(0, math.cos(math.radians(a)), math.sin(math.radians(a)))
        t = np.cross(X, o)
        for s in (-1, 1):
            c = X * s * (h - 0.075)
            lug = [
                o * 1.3 * R + t * 0.15,
                o * 1.3 * R - t * 0.15,
                o * 1.86 * R - t * 0.045,
                o * 1.86 * R + t * 0.045,
            ]
            outline(K, [c + q for q in lug], X, 0.03)
        K.mat("zinc")
        rod = o * 1.68 * R
        K.tube(rod - X * (h + 0.06), rod + X * (h + 0.06), 0.017, 10)
        for s in (-1, 1):
            hexnut(K, rod + X * s * (h - 0.06), X * s, 0.052, 0)
            hexnut(K, rod + X * s * (h - 0.09), X * -s, 0.052, 0)
        K.mat(m)
    K.mat("label")
    plate(K, (0.1, -1.245 * R, 0.02), X * 0.07, Z * 0.045, -Y)


def pipe_stand(K, at, h, r, m="flangegrey"):
    """Jack stand under a pipe of radius r whose axis is h above the foot; the pipe runs along the unit's y."""
    k = r / 0.25
    sub(K, jack_stand, at, (0, 1, 0), k=k, h=h / k, m=m)


def goal_post(K, y, x0, x1, top, foot=0.0, w=0.1):
    """Black support frame across the pipes at y: posts with foot plates and bolts, corner plates, cross beam with
    its top at `top`."""
    K.mat("black").beam((x0 - 0.08, y, top - w / 2), (x1 + 0.08, y, top - w / 2), w, w)
    e, under = w / 2, top - w
    for x, s in ((x0, 1), (x1, -1)):
        K.mat("black").beam((x, y, foot), (x, y, under), w, w)
        rbox(K, (x, y, foot + 0.008), (w + 0.12, w + 0.12, 0.016), 0.003)
        outline(
            K, [(x + s * e, y, under), (x + s * (e + 0.11), y, under), (x + s * e, y, under - 0.11)], Y, 0.01
        )
        K.mat("zinc")
        for a in (-1, 1):
            for b in (-1, 1):
                hexnut(K, (x + a * (e + 0.035), y + b * (e + 0.035), foot + 0.016), Z, 0.022, 0.5)


@part
def pump_head(K, big=True, m="weathered"):
    """Discharge head of a pump: base plate with anchor bolts over the opening of the deck, barrel with its ring
    of large nuts, necks towards both lines, vent and drain with needle valves, seal hoses; the steel can of the
    pump below the deck. Origin on the axis at the deck."""
    r, ring, n = (0.54, 0.74, 16) if big else (0.46, 0.64, 16)
    top = 1.06 if big else 1.08
    z = Z_DISCHARGE - Z_HIGH
    K.mat("rust")
    rbox(K, (0, 0, 0.05), (1.84, 1.94, 0.1), 0.012)
    spots = [(x, y) for x in (-0.82, 0.82) for y in (-0.86, -0.3, 0.3, 0.86)]
    K.mat("steelD")
    for x, y in spots:
        rbox(K, (x, y, 0.108), (0.1, 0.1, 0.012), 0.002)
    K.mat("zinc")
    for x, y in spots:
        hexnut(K, (x, y, 0.114), Z, 0.046, 0.9)
    K.mat(m)
    foot = [
        (0.1, ring - 0.1),
        (0.1, ring),
        (0.205, ring),
        (0.212, ring - 0.008),
        (0.212, r + 0.05),
        (0.27, r),
    ]
    turn(K, foot, d=Z, n=40)
    turn(K, [(0.27, r), (top, r), (top, 0.1)], d=Z, n=40)
    bead(K, (0, 0, 0.36), Z, r, 40)
    for a in np.arange(22.5, 360, 45):  # ribs down to the ring
        o = around(a, 1, 0)
        rib = [o * r + Z * 0.2, o * (r + 0.1) + Z * 0.2, o * (r + 0.1) + Z * 0.25, o * r + Z * 0.52]
        outline(K, rib, V(-o[1], o[0], 0), 0.018)
    for s in (-1, 1):  # necks with their reinforcing pads
        neck = [(r * 0.86, 0.268), (r + 0.03, 0.266), (r + 0.045, 0.252), (r + 0.12, 0.25)]
        turn(K, neck, (0, 0, z), (0, s, 0), 28)
    K.mat("zinc")
    bolted(K, (0, 0, 0.212), Z, ring - 0.075, n, 0, 0.066, 0.7, False, 0)
    if big:
        for i in range(20):  # nuts below the lantern's ring, except where the pipes pass
            o = around(18 * i + 9, 0.622, top)
            if abs(o[0]) > 0.27:
                hexnut(K, o, -Z, 0.036, 0.6)
    # can below the deck, seen between the posts
    K.mat("weathered")
    can = [(0.0, 0.1), (0.0, 0.43), (-0.6, 0.43), (-0.6, 0.45), (-0.66, 0.45), (-0.66, 0.43), (-3.0, 0.43)]
    turn(K, [*can, (-3.06, 0.38), (-3.1, 0.2), (-3.1, 0.02)], d=Z, n=36)
    for h in (-1.35, -2.2):
        bead(K, (0, 0, h), Z, 0.43, 36)
    # vent and drain of the barrel: bent tubes with needle valves
    for a, h, side in ((158, 0.72, 1), (200, 0.5, -1)):
        o = around(a, 1, 0)
        s = V(-o[1], o[0], 0) * side
        p = o * (r - 0.01) + Z * h
        K.mat("tubing")
        turn(K, [(0, 0.03), (0.03, 0.03), (0.03, 0.02), (0.08, 0.02)], p, o, 12)
        q = p + o * 0.24
        down = q + s * 0.12 - Z * (h - 0.16)
        bent(K, [p + o * 0.05, q, q + s * 0.12, down, down + o * 0.2], 0.0105, 0.04, 8, 4)
        sub(K, parts.lever_valve, p + o * 0.14, o, Z, 0.8)
    # braided hoses in loops between the barrel, the seal and the lantern
    r1 = r + 0.02
    for a0, h0, a1, h1, far, low in (
        (35, 0.62, 65, 1.42, 0.6, 0.5),
        (62, 0.62, 20, 1.56, 0.48, 0.62),
        (172, 0.6, 140, 1.4, 0.56, 0.46),
        (330, 0.6, 300, 1.46, 0.54, 0.5),
    ):
        path = [around(a0, r - 0.01, h0), around(a0, r + 0.28, h0), around((a0 + a1) / 2, r + far, low)]
        path += [around(a1, r1 + 0.32, (h1 + low) / 2), around(a1, r1 + 0.16, h1), around(a1, r1 - 0.16, h1)]
        K.mat("hoseR")
        bent(K, path, 0.021, 0.16, 9, 5)
        K.mat("tubing")
        for c, d in ((around(a0, r + 0.05, h0), around(a0, 1, 0)), (around(a1, r1, h1), around(a1, 1, 0))):
            turn(K, [(-0.05, 0.028), (0.03, 0.028), (0.035, 0.024), (0.09, 0.024)], c, d, 6)


@part
def slim_motor(K, m="motorgrey"):
    """Slim upright motor of the south row on its tall lantern. Origin on the axis at the discharge deck; the
    lantern goes on from the pump's head at z = 1.08, the motor's top is at z = 4.82.

    Pictures of April 2026 show the smooth upper drum with its ring of openings, the ribs below it, the two ears,
    the boxes and the plate, and the lantern with four windows, guards and ears."""
    r, low, top = 0.43, 1.08, 2.06
    K.mat("weathered")
    turn(K, [(top - 0.05, 0.3), (top - 0.05, 0.53), (top - 0.004, 0.53), (top, 0.525), (top, 0.2)], d=Z, n=32)
    for k in range(4):
        a = 90 * k + 45
        o = around(a, 1, 0)
        s = V(-o[1], o[0], 0)
        K.mat("weathered")
        wall(K, 0.46, low, top - 0.05, a - 31, a + 31, 0.02, 6)
        for e in (-31, 31):
            q = around(a + e, 0.455, 0)
            K.beam(q + Z * low, q + Z * (top - 0.05), 0.04, 0.05, up=q)
        fin = (
            (0.45, -0.05),
            (0.55, -0.05),
            (0.575, -0.09),
            (0.575, -0.2),
            (0.51, -0.3),
            (0.51, -1.76),
            (0.45, -1.76),
        )
        outline(K, [o * u + Z * (top + w) for u, w in fin], s, 0.022)
        K.mat("rubber")
        turn(K, [(-0.0125, 0.024), (0.0125, 0.024)], o * 0.535 + Z * (top - 0.13), s, 12)
        K.mat("weathered")
        wall(K, 0.462, low, low + 0.34, a + 30, a + 60, 0.006, 3)
        K.mat("rubber")
        for i in range(7):
            wall(K, 0.4635, low + 0.08 + 0.03 * i, low + 0.093 + 0.03 * i, a + 36, a + 54, 0.004, 1)
        K.mat("zinc")
        for e in (32, 58):
            for z in (low + 0.04, low + 0.3):
                turn(K, [(0, 0.01), (0.01, 0.01)], around(a + e, 0.462, z), around(a + e, 1, 0), 6)
    K.mat("tubing").tube((0, 0, low), (0, 0, 2.2), 0.045, 12)
    K.mat("steelD")
    hub = [(1.42, 0.05), (1.42, 0.13), (1.49, 0.13), (1.49, 0.08), (1.7, 0.08), (1.7, 0.13), (1.77, 0.13)]
    turn(K, [*hub, (1.77, 0.05)], d=Z, n=18)
    turn(
        K,
        [(low, 0.24), (low + 0.08, 0.24), (low + 0.08, 0.15), (low + 0.24, 0.14), (low + 0.26, 0.07)],
        d=Z,
        n=20,
    )
    K.mat("zinc")
    bolted(K, (0, 0, low + 0.08), Z, 0.195, 8, 0, 0.03, 0.5, False)
    bolted(K, (0, 0, 1.455), Z, 0.107, 6, 0.035, 0.02, 0.3)
    bolted(K, (0, 0, 1.735), Z, 0.107, 6, 0.035, 0.02, 0.3)
    bolted(K, (0, 0, top - 0.025), Z, 0.49, 12, 0.025, 0.032, 0.5)
    # body: open spacer with ribs, ribbed part, smooth drum, ring of openings, lid
    z0, z1 = 2.2, 4.82
    joint_z, vent = z0 + 1.62, z1 - 0.36
    K.mat(m)
    K.tube((0, 0, top), (0, 0, z0 + 0.02), 0.3, 24)
    for i in range(16):
        o = around(22.5 * i, 1, 0)
        K.beam(o * 0.28 + Z * (top + 0.08), o * 0.44 + Z * (top + 0.08), 0.022, 0.16, up=Z)
    body = [(z0, 0.3), (z0, r + 0.01), (z0 + 0.06, r + 0.01), (z0 + 0.065, r - 0.035), (joint_z, r - 0.035)]
    body += [(joint_z, r + 0.004), (joint_z + 0.06, r + 0.004), (joint_z + 0.065, r), (vent, r)]
    turn(K, body, d=Z, n=40)
    for i in range(72):
        a = 5 * i
        o = around(a, 1, 0)
        if i % 18 in (0, 1, 17):
            if i % 18 == 0:  # flat strips between the ribbed fields
                K.beam(o * (r - 0.02) + Z * (z0 + 0.06), o * (r - 0.02) + Z * joint_z, 0.13, 0.03, up=o)
            continue
        K.beam(o * (r - 0.018) + Z * (z0 + 0.06), o * (r - 0.018) + Z * joint_z, 0.012, 0.04, up=o)
    K.mat("rubber").tube((0, 0, vent), (0, 0, z1 - 0.12), r - 0.035, 32)
    K.mat(m)
    for i in range(10):
        wall(K, r, vent, z1 - 0.12, 36 * i - 5, 36 * i + 5, 0.03, 2)
    lid = [
        (z1 - 0.12, r - 0.05),
        (z1 - 0.12, r),
        (z1 - 0.012, r),
        (z1, r - 0.012),
        (z1, 0.36),
        (z1 + 0.02, 0.34),
    ]
    turn(K, [*lid, (z1 + 0.03, 0.1)], d=Z, n=40)
    for s in (-1, 1):  # ears with an eye, where the two parts of the casing meet
        o = around(90 + 90 * s - 20, 1, 0)
        t = V(-o[1], o[0], 0)
        eye = o * (r + 0.075) + Z * (joint_z - 0.08)
        ring = [eye + (o * math.cos(w) + Z * math.sin(w)) * 0.09 for w in np.radians(range(-60, 121, 30))]
        outline(
            K, [o * (r - 0.02) + Z * (joint_z + 0.03), o * (r - 0.02) + Z * (joint_z - 0.26), *ring], t, 0.035
        )
        K.mat("rubber")
        turn(K, [(-0.019, 0.045), (0.019, 0.045)], o * (r + 0.07) + Z * (joint_z - 0.07), t, 14)
        K.mat(m)
    K.mat("zinc")
    screws(K, (0, 0, z1), Z, r * 0.88, 12, 0.02)
    screws(K, (0, 0, z0 + 0.06), Z, r - 0.006, 12, 0.018)
    turn(K, [(z1 + 0.02, 0.016), (z1 + 0.05, 0.016), (z1 + 0.055, 0.03), (z1 + 0.075, 0.03)], d=Z, n=10)
    # terminal box beside the foot of the ribs, slanting lid, grey conduit
    c = terminal_box(K, 312, r + 0.2, z0 + 0.42, (0.44, 0.3, 0.56), m)
    p = c - Z * 0.28
    K.mat("zinc")
    turn(K, [(0, 0.07), (0.03, 0.07), (0.03, 0.06), (0.08, 0.06)], p, -Z, 8)
    q = around(322, 0.86, 1.05)
    K.mat("conduit")
    ribbed(K, [p - Z * 0.07, p - Z * 0.36, q + Z * 0.42, q + Z * 0.05], 0.048, 0.3, 0.045, 12)
    K.mat("zinc")
    turn(K, [(-0.05, 0.055), (-0.05, 0.07), (0.06, 0.07), (0.06, 0.055)], q, Z, 8)
    K.mat("steel").tube(q, (q[0], q[1], 0), 0.04, 12)
    # small cast box with its gland on the smooth drum, plate with labels on the ribs, blank plate
    o = around(205, 1, 0)
    t = V(-o[1], o[0], 0)
    c = o * (r + 0.07) + Z * (joint_z + 0.2)
    K.mat("grey")
    boxed(K, c, o, (0.15, 0.14, 0.22), 0.012)
    K.tube(c - Z * 0.1, c - Z * 0.17, 0.022, 8)
    K.tube(c - t * 0.07, c - t * 0.17, 0.018, 8)
    turn(K, [(0, 0.028), (0.03, 0.028)], c - t * 0.14, -t, 6)
    K.mat("rubber")
    bent(
        K,
        [
            c - t * 0.17,
            c - t * 0.24,
            c - t * 0.24 - Z * 0.4,
            around(222, r + 0.03, joint_z - 0.8),
            around(222, r + 0.03, z0),
        ],
        0.01,
        0.06,
        7,
        4,
    )
    K.mat("steel")
    side_plate(K, 238, r + 0.002, z0 + 0.95, 0.24, 0.4, 0.012)
    K.mat("label")
    for u, h, w, g in (
        (0, 1.09, 0.17, 0.07),
        (-3, 0.97, 0.08, 0.1),
        (4, 0.95, 0.07, 0.13),
        (-3, 0.82, 0.08, 0.06),
    ):
        side_plate(K, 238 + u, r + 0.014, z0 + h, w, g, 0.003)
    side_plate(K, 268, r, joint_z + 0.3, 0.24, 0.07, 0.004)
    # vibration probe: junction head on a galvanised post beside the lantern, its lead bent over to the motor
    o = around(236, 1, 0)
    j = o * 0.78 + Z * 1.55
    K.mat("grey")
    turn(
        K,
        [(-0.05, 0.035), (-0.05, 0.06), (0.03, 0.06), (0.03, 0.068), (0.055, 0.068), (0.06, 0.055)],
        j,
        o,
        14,
    )
    K.tube(j - Z * 0.11, j + Z * 0.1, 0.028, 10)
    K.mat("steel").tube(j - Z * 0.1, (j[0], j[1], 0), 0.02, 8)
    bent(
        K, [j + Z * 0.08, j + Z * 0.5, around(236, 0.62, 2.3), around(236, r - 0.02, 2.34)], 0.012, 0.14, 8, 5
    )
    K.mat("black")
    q = j + V(-o[1], o[0], 0) * 0.11
    K.beam((q[0], q[1], 0), (q[0], q[1], 1.95), 0.05, 0.05)
    rbox(K, (q[0], q[1], 0.006), (0.16, 0.16, 0.012), 0.002)
    K.mat("zinc")
    for z in (0.35, 0.85, 1.3):
        K.beam(j * V(1, 1, 0) + Z * z - (q - j) * 0.35, q + Z * (z - q[2]), 0.05, 0.03)


@part
def lamp_post(K, h=5.6):
    """Lamp post beside a pump: square post with foot plate, conduit on stand-off clamps with its hood and cable
    loop on top, cross arm along y, two flat LED lights whose long side lies along x."""
    K.mat("black").beam((0, 0, 0), (0, 0, h), 0.13)
    rbox(K, (0, 0, 0.01), (0.34, 0.34, 0.02), 0.003)
    for a in (X, Y):
        for s in (-1, 1):
            rib = ((0.065, 0.02), (0.16, 0.02), (0.16, 0.04), (0.065, 0.18))
            outline(K, [a * s * u + Z * w for u, w in rib], np.cross(a, Z), 0.012)
    K.beam((0, -0.62, h - 0.1), (0, 0.62, h - 0.1), 0.08)
    rbox(K, (0, 0, h + 0.004), (0.15, 0.15, 0.012), 0.002)
    K.mat("zinc")
    for x in (-0.13, 0.13):
        for y in (-0.13, 0.13):
            hexnut(K, (x, y, 0.02), Z, 0.03, 0.8)
    for e in (-0.45, 0.45):
        n = unit(V(0, -e * 0.6, 1))
        c = V(0, e, h + 0.02)
        s = unit(np.cross(n, X))
        K.mat("grey")
        K.beam(c - X * 0.52, c + X * 0.52, 0.33, 0.035, up=n)
        for i in range(-9, 10):  # cooling ribs on the back
            q = c + X * i * 0.053 + n * 0.032
            K.beam(q - s * 0.15, q + s * 0.15, 0.008, 0.035, up=n)
        for i in (-1, 0, 1):
            q = c + X * i * 0.525 - n * 0.004
            K.beam(q - s * 0.165, q + s * 0.165, 0.018, 0.06, up=n)
        rbox(K, c + n * 0.075, (0.26, 0.13, 0.07), 0.01)
        K.mat("white")
        for i in (-1, 1):
            K.beam(
                c + X * (i * 0.265 - 0.22) - n * 0.02,
                c + X * (i * 0.265 + 0.22) - n * 0.02,
                0.24,
                0.012,
                up=n,
            )
        K.mat("zinc")
        for x in (-0.09, 0.09):  # yoke down to the arm
            K.beam((x, e, h - 0.07), c + X * x - n * 0.012, 0.03, 0.008, up=X)
        K.beam((-0.1, e, h - 0.056), (0.1, e, h - 0.056), 0.06, 0.008)
        hexnut(K, (0, e, h - 0.05), Z, 0.026, 0.4)
        K.mat("rubber")
        path = [
            (-0.13, 0, h + 0.2),
            (-0.13, e * 0.2, h + 0.3),
            (0, e * 0.7, h + 0.3),
            (0, e * 0.93, h + 0.16),
        ]
        bent(K, [*path, c + n * 0.09], 0.01, 0.09, 7, 4)
    K.mat("steel").tube((-0.13, 0, 0.05), (-0.13, 0, h + 0.16), 0.019, 10)
    turn(K, [(0, 0.03), (0.05, 0.036), (0.08, 0.05), (0.11, 0.03)], (-0.13, 0, h + 0.13), Z, 12)
    K.mat("zinc")
    for z in np.arange(0.5, h - 0.2, 1.15):
        rbox(K, (-0.105, 0, z), (0.1, 0.055, 0.03), 0.003)
        K.beam((-0.13, -0.045, z), (-0.13, 0.045, z), 0.05, 0.012)
    sub(K, parts.junction_box, (0.065, 0, 1.45), k=0.6, m="grey", glands=2)


# ---- the lines of one pump; y runs along them, y = 0 at the pump, suction towards +y


@part
def strainer(K, m="flangegrey"):
    """Basket strainer in a line of radius 0.254 along y: barrel, two flanged necks, thick double flange with a
    ring of tall studs, blind cover with its own ring of studs and an eye, drain, three legs. Origin on the pipe
    axis; stands on z = -0.92."""
    r = 0.42
    K.mat(m)
    base = [(-0.72, 0.03), (-0.72, 0.16), (-0.66, 0.32), (-0.56, r), (0.36, r), (0.36, 0.2)]
    turn(K, base, d=Z, n=36)
    for h in (-0.56, 0.3):
        bead(K, (0, 0, h), Z, r, 36)
    for h in (0.36, 0.485):  # thick bright double flange
        ring = [(0, 0.3), (0, 0.565), (0.005, 0.57), (0.105, 0.57), (0.11, 0.565), (0.11, 0.3)]
        turn(K, [(h + u, w) for u, w in ring], d=Z, n=44)
    turn(K, [(0.595, 0.4), (0.625, 0.36), (0.625, 0.05)], d=Z, n=32)
    turn(K, [(0.6, 0.13), (0.72, 0.13), (0.72, 0.235), (0.765, 0.235), (0.765, 0.05)], d=Z, n=24)
    turn(K, [(0.772, 0.05), (0.772, 0.235), (0.817, 0.235), (0.822, 0.23), (0.822, 0.05)], d=Z, n=24)
    for s in (-1, 1):
        neck = [(r * 0.8, 0.31), (r + 0.015, 0.305), (r + 0.03, 0.27), (r + 0.09, 0.256), (r + 0.2, 0.254)]
        turn(K, neck, d=Y * s, n=26)
    K.mat("tubing").tube((0, 0, 0.47), (0, 0, 0.485), 0.5, 40)
    torus(K, (0, 0, 0.87), X, 0.045, 0.012, 16, 6)
    K.mat("zinc")
    for i in range(24):  # tall studs with nuts on both faces
        o = around(15 * i + 7.5, 0.505, 0)
        K.tube(o + Z * 0.27, o + Z * 0.72, 0.0165, 6)
        hexnut(K, o + Z * 0.595, Z, 0.046, 0)
        hexnut(K, o + Z * 0.64, Z, 0.042, 0)
        hexnut(K, o + Z * 0.36, -Z, 0.046, 0)
    bolted(K, (0, 0, 0.77), Z, 0.19, 12, 0.052, 0.032, 0.5)
    K.mat(m)
    for a in (30, 150, 270):  # legs
        o = around(a, 1, 0)
        K.beam(o * (r - 0.03) - Z * 0.4, o * (r + 0.04) - Z * 0.91, 0.09, 0.09, up=o)
        rbox(K, o * (r + 0.05) - Z * 0.912, (0.18, 0.18, 0.016), 0.003)
        rbox(K, o * (r + 0.012) - Z * 0.38, (0.05, 0.05, 0.05), 0.004)
    # drain with a valve and a cap, purge valve on the cover, cable round the barrel with orange straps
    K.mat("tubing")
    piped(K, [(0, 0, -0.7), (0, 0, -0.81), (0.34, 0, -0.81)], 0.03, 0.06, 12, 4)
    sub(K, joint, (0.38, 0, -0.81), k=0.3)
    sub(K, parts.ball_body, (0.46, 0, -0.81), k=0.3)
    sub(K, joint, (0.545, 0, -0.81), k=0.3)
    K.mat("tubing").tube((0.55, 0, -0.81), (0.62, 0, -0.81), 0.03, 12)
    bent(K, [(0.1, 0.05, 0.6), (0.1, 0.05, 0.98), (0.1, 0.62, 0.98), (0.1, 0.62, 0.5)], 0.0125, 0.06, 8, 4)
    sub(K, parts.lever_valve, (0.1, 0.05, 0.86), Z, X, 0.8)
    K.mat("rubber")
    for h, sag in ((0.2, 0.05), (0.14, 0.09)):
        ring = [
            around(a, r + 0.014, h - sag * math.sin(math.radians(2 * a)) ** 2) for a in range(100, 441, 20)
        ]
        bent(K, ring, 0.011, 0.02, 6, 1)
    K.mat("orange")
    for a in (110, 160, 200, 340, 25):
        side_plate(K, a, r + 0.002, 0.16, 0.025, 0.2, 0.028)


@part
def suction_set(K, m="taupe"):
    """Suction side of one pump: riser with a long elbow, butterfly valve with its red spring drive, strainer and
    S-bend up to the pump, on jack stands. Origin below the pump's axis on the low deck."""
    r, z, up = 0.254, Z_SUCTION - Z_LOW, Z_DISCHARGE - Z_LOW
    along = (0, 1, 0)
    K.mat("steelD")  # collar where the riser comes through the deck
    turn(K, [(0, 0.27), (0, 0.42), (0.02, 0.42), (0.022, 0.41), (0.022, 0.27)], (0, 8.5, 0), Z, 32)
    K.mat("zinc")
    screws(K, (0, 8.5, 0.022), Z, 0.38, 12, 0.022)
    K.mat(m)
    piped(K, [(0, 8.5, -0.1), (0, 8.5, z), (0, 7.19, z)], r, 0.55, 26, 9)
    piped(K, [(0, 6.71, z), (0, 5.95, z)], r, n=26)
    piped(K, [(0, 4.95, z), (0, 3.65, z), (0, 3.65, up), (0, 0.6, up)], r, 0.62, 26, 9)
    sub(K, pair, (0, 8.5, 0.2), Z, X)
    for y, h in ((6.23, z), (4.68, z), (1.08, up)):
        sub(K, pair, (0, y, h), along)
    for y in (7.4, 6.62, 5.96, 4.92):
        bead(K, (0, y, z), Y, r, 26)
    sub(K, parts.butterfly, (0, 6.95, z), along)
    sub(K, parts.stand, (0, 6.95, z + 0.56), along)
    sub(K, parts.spring_drive, (0, 6.95, z + 1.21), along)
    sub(K, strainer, (0, 5.45, z))
    for y in (7.5, 6.5, 4.42):
        pipe_stand(K, (0, y, z), z, r)
    # sleeve in the edge of the upper deck
    K.mat("black").tube((0, 3.65, 1.72), (0, 3.65, 2.1), 0.3, 26)
    for h in (1.76, 2.06):
        band(K, (0, 3.65, h), Z, 0.3, 0.016, 0.006, 26)
    # beam with two rod hangers over the pipe's upper leg
    top = up + 0.45
    K.mat("black")
    for x in (-0.5, 0.5):
        K.beam((x, 2.42, Z_HIGH - Z_LOW), (x, 2.42, top - 0.09), 0.09, 0.09)
        rbox(K, (x, 2.42, Z_HIGH - Z_LOW - 0.02), (0.18, 0.18, 0.04), 0.003)
    K.mat("flangegrey").ibeam((-0.62, 2.42, top), (0.62, 2.42, top), 0.16, 0.18)
    K.mat("zinc")
    arc = [(0.268 * math.cos(w), 2.42, up - 0.268 * math.sin(w)) for w in np.linspace(0, math.pi, 13)]
    bent(K, [(0.268, 2.42, top + 0.16), *arc, (-0.268, 2.42, top + 0.16)], 0.012, 0.012, 8, 1)
    for x in (-0.268, 0.268):
        hexnut(K, (x, 2.42, top + 0.09), Z, 0.036, 0)
        hexnut(K, (x, 2.42, top - 0.09), -Z, 0.036, 0)
    # thermowell with its head, gauge on a root valve, low-point drain
    K.mat("tubing")
    d = unit(V(1, 0, 0.6))
    p = V(0, 4.3, z) + d * 0.24
    turn(
        K,
        [(0, 0.045), (0.03, 0.04), (0.04, 0.028), (0.12, 0.024), (0.12, 0.034), (0.15, 0.034), (0.17, 0.018)],
        p,
        d,
        14,
    )
    K.mat("grey")
    turn(K, [(-0.05, 0.04), (0.05, 0.04), (0.06, 0.046), (0.08, 0.046), (0.085, 0.036)], p + d * 0.21, Z, 14)
    turn(K, [(0, 0.032), (0.03, 0.026)], p + d * 0.16, d, 10)
    K.mat("rubber")
    q = p + d * 0.21
    bent(
        K,
        [q + X * 0.03, q + X * 0.12, q + X * 0.12 - Z * 0.5, (0.62, 4.3, 0.32), (0.62, 4.3, 0.0)],
        0.011,
        0.08,
        7,
        4,
    )
    K.mat("tubing")
    turn(K, [(0.245, 0.036), (0.29, 0.03), (0.33, 0.02)], (0, 6.52, z), Z, 12)
    sub(K, parts.lever_valve, (0, 6.52, z + 0.37), Z, X, 0.9)
    sub(K, parts.gauge, (0, 6.52, z + 0.42), (1, -0.5, 0))
    piped(K, [(0, 4.2, z - 0.25), (0, 4.2, 0.4), (-0.3, 4.2, 0.4), (-0.3, 4.2, 0.16)], 0.021, 0.05, 10, 4)
    sub(K, parts.lever_valve, (-0.16, 4.2, 0.4), k=1.05)
    # post with a junction box for the drive's cables, clipped black cables with orange straps
    K.mat("black")
    K.beam((0.66, 6.75, 0), (0.66, 6.75, 1.5), 0.06, 0.06)
    rbox(K, (0.66, 6.75, 0.007), (0.18, 0.18, 0.014), 0.002)
    sub(K, parts.junction_box, (0.692, 6.75, 1.2), k=0.7, m="steel", glands=3)
    K.mat("rubber")
    drive = z + 1.21
    for i, (y, h) in enumerate(((6.92, 0.05), (6.98, 0.09), (7.02, 0.02))):
        bent(
            K,
            [
                (0.17, y, drive + h),
                (0.36, y, drive + h - 0.1),
                (0.5 + 0.03 * i, y - 0.1, 1.5),
                (0.6 + 0.03 * i, 6.7, 1.24),
            ],
            0.0105,
            0.14,
            7,
            4,
        )
    K.mat("orange")
    rbox(K, (0.545, 6.87, 1.52), (0.12, 0.03, 0.05), 0.004)
    # air line from the drive's filter down to a header along the deck
    K.mat("tubing")
    bent(
        K,
        [(-0.235, 7.01, drive - 0.36), (-0.235, 7.01, 0.5), (-0.62, 7.01, 0.5), (-0.62, 7.01, 0.05)],
        0.0085,
        0.05,
        7,
        4,
    )
    sub(K, parts.lever_valve, (-0.45, 7.01, 0.5), k=0.6)


@part
def check_valve(K, m="flangegrey"):
    """Swing check valve in a line of radius 0.24 along y: bulged body, bolted cover with ribs and eye, pin
    bosses. Origin on the pipe axis; its flanges are 0.5 m to both sides."""
    K.mat(m)
    r = 0.24
    body = [(-0.44, r), (-0.36, r + 0.02), (-0.2, 0.33), (0.12, 0.35), (0.3, r + 0.03), (0.44, r)]
    turn(K, body, d=Y, n=32)
    turn(K, [(0.1, 0.33), (0.3, 0.33), (0.3, 0.45), (0.36, 0.45), (0.365, 0.44), (0.365, 0.2)], d=Z, n=36)
    turn(
        K,
        [
            (0.373, 0.2),
            (0.373, 0.45),
            (0.43, 0.45),
            (0.436, 0.44),
            (0.436, 0.24),
            (0.455, 0.22),
            (0.455, 0.05),
        ],
        d=Z,
        n=36,
    )
    for a in (0, 90):
        o = around(a, 1, 0)
        K.beam(o * -0.3 + Z * 0.455, o * 0.3 + Z * 0.455, 0.022, 0.05)
    for s in (-1, 1):
        turn(K, [(0.3, 0.075), (0.42, 0.075), (0.42, 0.095), (0.45, 0.095)], (0, -0.1, 0.1), X * s, 18)
    torus(K, (0, 0, 0.51), X, 0.05, 0.014, 18, 6)
    K.mat("tubing").tube((0, 0, 0.365), (0, 0, 0.373), 0.4, 32)
    K.mat("zinc")
    bolted(K, (0, 0, 0.369), Z, 0.4, 20, 0.067, 0.036, 0.7)
    for s in (-1, 1):
        bolted(K, X * s * 0.45 + V(0, -0.1, 0.1), X * s, 0.066, 6, 0, 0.018, 0.3, False)
    K.mat("label")
    plate(K, (0.352, 0.05, 0.0), Y * 0.07, Z * 0.035, X)
    for s in (-1, 1):
        sub(K, pair, (0, s * 0.5, 0), (0, 1, 0), k=0.96, m=m)


@part
def instrument_rack(K):
    """Open frame with two transmitters, a junction box and their tubing: 1.2 m along y from 0, on z = 0."""
    K.mat("black")
    for y in (0, 1.2):
        K.beam((0, y, 0), (0, y, 1.25), 0.08, 0.08)
        rbox(K, (0, y, 0.007), (0.18, 0.18, 0.014), 0.002)
        K.beam((0, y, 0.03), (-0.34, y, 0.03), 0.06, 0.05)
        K.beam((0, y, 0.62), (-0.32, y, 0.05), 0.05, 0.05)
    for z in (0.6, 1.21):
        K.beam((0, 0, z), (0, 1.2, z), 0.08, 0.08)
    K.mat("zinc")
    for y in (0, 1.2):
        for a in (-1, 1):
            for b in (-1, 1):
                hexnut(K, (a * 0.065, y + b * 0.065, 0.014), Z, 0.018, 0.5)
    for y, m in ((0.24, "blue"), (0.56, "blue")):
        K.mat("steel").tube((0, y, 1.22), (0, y, 1.62), 0.024, 10)
        sub(K, parts.transmitter, (0, y, 1.24), k=0.9, m=m)
        K.mat("tubing")
        for s in (-1, 1):
            e = s * 0.024
            path = [
                (0.045, y + e, 1.26),
                (0.045, y + e, 0.9),
                (0.045, 0.1 + 0.1 * y + e, 0.7),
                (0.045, 0.1 + 0.1 * y + e, 0.12),
            ]
            bent(K, [*path, (-0.55, 0.1 + 0.1 * y + e, 0.12)], 0.0075, 0.05, 7, 4)
    K.mat("zinc")
    rbox(K, (0.045, 0.14, 0.62), (0.022, 0.2, 0.03), 0.002)
    sub(K, parts.junction_box, (0.04, 0.93, 0.9), k=0.75, m="steel", glands=3)
    K.mat("steel").tube((0.02, 1.05, 0.62), (0.02, 1.05, 0.0), 0.021, 10)


@part
def discharge_set(K, m="weathered"):
    """Discharge side of one pump up to its check valve: butterfly valve with a red spring drive, tied expansion
    joint, check valve, bypass line with an orange-driven ball valve, conduit, supports. Origin on the upper deck
    below the pump's axis; the last flange is at y = -6.24."""
    r, z = 0.24, Z_DISCHARGE - Z_HIGH
    along = (0, -1, 0)
    K.mat(m)
    for a, b in ((-0.6, -1.52), (-1.98, -3.2), (-5.0, -5.3), (-6.2, -6.34)):
        piped(K, [(0, a, z), (0, b, z)], r, n=26)
    sub(K, pair, (0, -0.86, z), along, k=0.96)
    sub(K, parts.butterfly, (0, -1.75, z), along, k=0.96)
    sub(K, parts.stand, (0, -1.75, z + 0.537), along, k=0.9, h=0.4)
    sub(K, parts.spring_drive, (0, -1.75, z + 1.05), along, k=0.76)
    sub(K, tied_joint, (0, -4.1, z), along, k=0.96, length=1.88)
    sub(K, check_valve, (0, -5.74, z))
    for y in (-1.3, -2.3, -2.86):
        bead(K, (0, y, z), Y, r, 26)
    # bypass round the valve and the check valve
    p, h = 0.08, 0.66
    K.mat(m)
    piped(K, [(0.5, -0.12, z - 0.2), (h, -0.6, z - 0.2), (h, -2.3, z - 0.2)], p, 0.2, 18, 6)
    piped(K, [(h, -2.72, z - 0.2), (h, -5.03, z - 0.2), (0.14, -5.03, z - 0.12)], p, 0.2, 18, 6)
    sub(K, joint, (h, -1.2, z - 0.2), along, k=0.8)
    for y in (-2.33, -2.69):
        sub(K, joint, (h, y, z - 0.2), along, k=0.8)
    sub(K, parts.ball_body, (h, -2.51, z - 0.2), along, k=0.8)
    sub(K, parts.rack_drive, (h + 0.036, -2.51, z + 0.176), along, k=0.8)
    sub(K, joint, (h, -4.4, z - 0.2), along, k=0.8)
    # supports: two frames across both lines, with shoes and U-bolts
    for y in (-2.62, -5.18):
        goal_post(K, y, -0.36, 0.86, z - 0.332)
        if y > -5:
            sub(K, parts.shoe, (0, y, z), along, k=0.96)
        K.mat("black")
        rbox(K, (h, y, z - 0.306), (0.14, 0.1, 0.052), 0.003)
        sub(K, parts.u_bolt, (h, y, z - 0.2), along, k=0.8)
    K.mat("black")
    rbox(K, (0, -5.18, z - 0.29), (0.3, 0.1, 0.085), 0.003)
    # small nozzles: gauge, vent with a valve and a blind flange, relief valve with its tail pipe
    K.mat("tubing")
    turn(K, [(0.225, 0.036), (0.28, 0.03), (0.32, 0.02)], (0, -1.18, z), Z, 12)
    sub(K, parts.lever_valve, (0, -1.18, z + 0.36), Z, X, 0.9)
    sub(K, parts.gauge, (0, -1.18, z + 0.41), (1, 0.3, 0))
    K.mat(m)
    turn(K, [(0.22, 0.075), (0.26, 0.06), (0.3, 0.05), (0.42, 0.05)], (0, -2.95, z), Z, 16)
    sub(K, joint, (0, -2.95, z + 0.44), Z, X, k=0.5)
    sub(K, parts.relief_valve, (0, -2.95, z + 0.46), (-1, 0, 0), k=0.8)
    K.mat("tubing")
    piped(K, [(-0.14, -2.95, z + 0.588), (-0.42, -2.95, z + 0.588), (-0.42, -2.95, 0.12)], 0.034, 0.08, 14, 5)
    # conduit along the unit with unions and clamps, junction box at the valve
    K.mat("steel")
    path = [(-0.6, 0.3, 0), (-0.6, 0.3, z + 0.3), (-0.6, -4.4, z + 0.3), (-0.6, -4.4, 0)]
    bent(K, path, 0.03, 0.16, 12, 5)
    K.mat("zinc")
    for y in (-0.6, -3.6):
        turn(K, [(-0.05, 0.034), (-0.05, 0.044), (0.05, 0.044), (0.05, 0.034)], (-0.6, y, z + 0.3), Y, 8)
    for y in (-1.4, -2.62, -4.1):
        K.mat("black").beam((-0.6, y, 0), (-0.6, y, z + 0.26), 0.05, 0.05)
        rbox(K, (-0.6, y, 0.006), (0.15, 0.15, 0.012), 0.002)
        K.mat("zinc")
        band(K, (-0.6, y, z + 0.3), Y, 0.03, 0.02, 0.006, 12)
    sub(K, parts.junction_box, (-0.575, -1.4, z + 0.05), (1, 0, 0), k=0.62, m="steel", glands=3)
    K.mat("rubber")
    for i, y in enumerate((-1.36, -1.41, -1.46)):
        bent(
            K,
            [
                (-0.52, y, z - 0.12),
                (-0.52, y, z - 0.22),
                (-0.3, y - 0.12, z + 0.1),
                (-0.25, -1.72 - 0.02 * i, z + 0.7),
                (-0.13, -1.72 - 0.02 * i, z + 1.06),
            ],
            0.0095,
            0.1,
            7,
            4,
        )
    # red instrument hoses from the drive down to the deck
    K.mat("hoseR")
    bent(
        K,
        [
            (0.14, -1.95, z + 1.02),
            (0.32, -2.05, z + 0.98),
            (0.44, -2.3, 0.62),
            (0.46, -3.1, 0.3),
            (0.95, -3.3, 0.06),
        ],
        0.013,
        0.2,
        8,
        5,
    )
    bent(
        K,
        [
            (0.14, -1.6, z + 0.98),
            (0.36, -1.5, z + 0.8),
            (0.42, -1.2, 0.72),
            (0.38, -0.9, 0.22),
            (0.95, -0.8, 0.05),
        ],
        0.013,
        0.2,
        8,
        5,
    )


# ---- steel under the pump rows


def braced(K, a, b, w=0.12, plate_w=0.3, m="black"):
    """Brace of square tube from a to b with a bolted gusset at each end."""
    a, b = V(*a), V(*b)
    d = unit(b - a)
    side = np.cross(d, Z)
    flat = np.cross(d, unit(side))
    K.mat(m).beam(a + d * 0.12, b - d * 0.12, w)
    for p, s in ((a, 1), (b, -1)):
        sub(K, steelwork.gusset, p, d * s, side, m=m, w=plate_w)
    return flat


@part
def trestle(K, full=True):
    """Steel under one pump of a row: eight legs with foot plates under the upper deck, X bracing with gussets,
    ties, the slanting braces towards the next pump. Origin on the pad below the pump's axis; top at z = 4.55."""
    a, b, ys = -1.37, 0.75, (1.35, -0.75, -2.5, -8.4)
    top = Z_HIGH - 0.45 - PAD
    for u in (a, b):
        for y in ys:
            w = 0.2 if y < 0 else 0.3
            low = 0.49 if y == ys[-1] else 0
            if low:
                K.mat("concL")
                rbox(K, (u, y, low / 2), (0.44, 0.44, low), 0.03)
            K.mat("black").beam((u, y, low), (u, y, top), w)
            sub(K, steelwork.column_foot, (u, y, low), k=0.8 if low else 0.92)
            K.mat("black")
            rbox(K, (u, y, top - 0.012), (w + 0.12, w + 0.12, 0.024), 0.003)
            K.mat("zinc")
            for i in (-1, 1):
                for j in (-1, 1):
                    hexnut(K, (u + i * (w / 2 + 0.032), y + j * (w / 2 + 0.032), top - 0.024), -Z, 0.024, 0.3)
    for y in (1.35, -8.4):
        s = 0.17 if y > 0 else -0.12
        for p, q in ((a, b), (b, a)):
            e = 0.05 if p == a else 0
            braced(
                K,
                (p + (0.1 if p < q else -0.1), y + s + e, 0.7),
                (q + (0.1 if q < p else -0.1), y + s + e, top - 0.25),
                0.08,
            )
        K.mat("black").beam((a, y, 2.45), (b, y, 2.45), 0.13)
        for u, d in ((a + (0.15 if y > 0 else 0.1), 1), (b - (0.15 if y > 0 else 0.1), -1)):
            sub(K, steelwork.end_plate, (u, y, 2.45), (d, 0, 0), k=0.7, w=0.18, h=0.24, rows=2)
    for y0, y1, w in ((-2.5, -8.4, 0.12), (1.35, -0.75, 0.12)):
        for p, q in ((y0, y1), (y1, y0)):
            e = 0.14 if p == y0 else 0.08
            d = 0.15 if q < p else -0.15
            braced(K, (a - e, p + d, 0.6), (a - e, q - d, top - 0.25), w)
    K.mat("black").beam((a, -2.5, 2.45), (a, -8.4, 2.45), 0.13)
    for y, d in ((-2.6, -1), (-8.3, 1)):
        sub(K, steelwork.end_plate, (a, y, 2.45), (0, d, 0), k=0.7, w=0.18, h=0.24, rows=2)
    if full:  # towards the next pump: down to its leg's foot, and back from its head
        braced(K, (b + 0.1, -8.4, top - 0.2), (b + 1.78, -8.4, 0.62), 0.11)
    # earth strap, small conduit with a box on a leg
    K.mat("earthstrap")
    K.beam((b + 0.112, -2.5, 0.05), (b + 0.112, -2.5, 0.5), 0.03, 0.004, up=X)
    sub(K, parts.junction_box, (b + 0.1, -0.75, 1.3), k=0.7, m="steel", glands=2)
    K.mat("steel").tube((b + 0.13, -0.7, 1.45), (b + 0.13, -0.7, top - 0.03), 0.014, 8)


@part
def low_frame(K, full=True):
    """Braced frame under the low deck at one pump: four posts of H section with foot plates, bottom beams, one
    diagonal in each frame and one the other way towards the next pump. Origin on the pad; top at z = 2.45."""
    top = Z_LOW - 0.45 - PAD
    for y in (9.9, 5.6):
        for u in (-0.9, 0.9):
            K.mat("black").ibeam((u, y, 0), (u, y, top), 0.24, 0.24)
            sub(K, steelwork.column_foot, (u, y, 0), k=0.88)
            K.mat("black")
            rbox(K, (u, y, top - 0.01), (0.32, 0.32, 0.02), 0.003)
        K.mat("black").ibeam((-0.9, y, 0.42), (0.9, y, 0.42), 0.16, 0.2)
        for u, d in ((-0.89, 1), (0.89, -1)):
            sub(K, steelwork.end_plate, (u, y, 0.42), (d, 0, 0), k=0.7, w=0.2, h=0.28, rows=2)
        s = 0.15 if y > 8 else -0.15
        braced(K, (-0.86, y + s, top - 0.12), (0.86, y + s, 0.5), 0.1)
        if full:
            braced(K, (1.0, y + s, 0.45), (3.0, y + s, top - 0.12), 0.1)
    for u in (-0.9, 0.9):
        K.mat("black").ibeam((u, 9.9, 0.42), (u, 5.6, 0.42), 0.16, 0.2)
        for y, d in ((9.77, -1), (5.73, 1)):
            sub(K, steelwork.end_plate, (u, y, 0.42), (0, d, 0), k=0.7, w=0.2, h=0.28, rows=2)


@part
def suction_branch(K, m="flangegrey"):
    """Pipe from a suction header up to the riser of one pump: long elbow under the low deck, flanges, stands,
    drain. Origin on the pad below the pump's axis."""
    r, z = 0.254, 2.4 - PAD
    K.mat(m)
    piped(K, [(0, 2.3, z), (0, 8.5, z), (0, 8.5, Z_LOW - PAD - 0.05)], r, 0.9, 26, 10)
    sub(K, pair, (0, 8.5, 2.6), Z, X)
    sub(K, pair, (0, 6.9, z), (0, 1, 0))
    for y in (4.4, 5.6):
        bead(K, (0, y, z), Y, r, 26)
    for y in (4.3, 7.4):
        pipe_stand(K, (0, y, z), z, r)
    K.mat("tubing")
    piped(K, [(0, 6.2, z - 0.24), (0, 6.2, 0.42), (0.4, 6.2, 0.42), (0.4, 6.2, 0.1)], 0.024, 0.06, 10, 4)
    sub(K, parts.lever_valve, (0.2, 6.2, 0.42), k=1.2)


@part
def deck_edge(K, length=4.0, h=0.4, m="black"):
    """Channel along the edge of a deck, x from 0 to length, face towards -y, top at z = 0: flanges, stiffeners,
    a bolted joint at its end, toe plate."""
    K.mat(m)
    K.beam((0, 0.01, -h / 2), (length, 0.01, -h / 2), 0.02, h, up=Z)
    for z in (-0.012, -h + 0.012):
        K.beam((0, -0.05, z), (length, -0.05, z), 0.12, 0.024)
    for i in range(1, round(length)):
        rbox(K, (i * length / round(length), -0.05, -h / 2), (0.012, 0.1, h - 0.05), 0.001)
    rbox(K, (0, -0.008, -h / 2), (0.36, 0.016, h - 0.09), 0.002)
    K.mat("zinc")
    for x in (-0.13, -0.05, 0.05, 0.13):
        for z in (-0.1, -0.2, -0.3):
            hexnut(K, (x, -0.016, z * h / 0.4), -Y, 0.026, 0.3)


@part
def instrument_post(K):
    """Post of 1.35 m with a transmitter on a five-valve manifold, a small junction box and its conduit. Origin at
    the foot; front to +x, two tubes leave the manifold at z = 1.05."""
    K.mat("black").beam((0, 0, 0), (0, 0, 1.02), 0.07, 0.07)
    rbox(K, (0, 0, 0.007), (0.2, 0.2, 0.014), 0.002)
    K.mat("zinc")
    for a in (-1, 1):
        for b in (-1, 1):
            hexnut(K, (a * 0.074, b * 0.074, 0.014), Z, 0.018, 0.5)
    K.mat("steel").tube((0, 0, 1.0), (0, 0, 1.5), 0.028, 12)
    sub(K, parts.transmitter, (0, 0, 1.08))
    sub(K, parts.junction_box, (-0.036, 0, 0.72), (-1, 0, 0), k=0.45, m="steel", glands=2)
    K.mat("steel").tube((-0.07, 0.035, 0.6), (-0.07, 0.035, 0), 0.012, 8)


# ---- insulated pipe


@part
def jacket(K, length=5.3, r=0.33, m="jacket", spiral=False):
    """Insulated piece of a cold pipe along x from 0 to length: black jacket of radius r with lap seams, or wound
    in a spiral, and the yellow foam round the bare pipe at both ends."""
    K.mat(m)
    n = 24
    prof = [(0, r * 0.86), (0, r)]
    if not spiral:
        seams = max(1, round(length / 1.35))
        for i in range(1, seams):
            t = length * i / seams
            prof += [(t - 0.012, r), (t - 0.01, r + 0.005), (t + 0.03, r + 0.005), (t + 0.032, r)]
    turn(K, [*prof, (length, r), (length, r * 0.86)], n=n)
    if spiral:
        pitch = 0.62 * r
        steps = int((length - 0.05) / pitch * 14)
        v, f = [], []
        for i in range(steps + 1):
            a = 2 * math.pi * i / 14
            x = 0.02 + pitch * i / 14
            for dx, q in ((0, r * 0.985), (0.004, r + 0.0045), (0.022, r + 0.0035), (0.026, r * 0.985)):
                v.append((x + dx, q * math.cos(a), q * math.sin(a)))
        for i in range(steps):
            f += [(4 * i + j, 4 * i + j + 1, 4 * i + j + 5, 4 * i + j + 4) for j in range(3)]
        K.add(v, f)
    K.mat("foamedge")
    for x, s in ((0, -1), (length, 1)):
        turn(K, [(-0.02, r * 0.6), (0.008, r * 0.6), (0.004, r * 0.965), (-0.02, r * 0.965)], X * x, X * s, n)


@part
def strap(K, m="zinc"):
    """Flat strap with two bolted ears that holds a pipe of radius R = 0.25 down on a beam at z = -R; x along the
    pipe."""
    R = 0.25
    K.mat(m)
    p = [(math.cos(a), math.sin(a)) for a in np.radians(np.linspace(-8, 188, 15))]
    for (a, b), (c, d) in zip(p, p[1:]):
        u, w = V(0, a, b) * (R + 0.004), V(0, c, d) * (R + 0.004)
        K.beam(u, w, 0.06, 0.007, up=(u + w) / 2)
    for s in (-1, 1):
        K.beam((0, s * (R + 0.008), 0), (0, s * (R + 0.008), -R + 0.008), 0.06, 0.007, up=Y)
        rbox(K, (0, s * (R + 0.045), -R + 0.008), (0.06, 0.09, 0.012), 0.001)
        hexnut(K, (0, s * (R + 0.055), -R + 0.014), Z, 0.024, 0.5)
    K.mat("black")
    for s in (-1, 1):  # wedges that keep the pipe from rolling
        outline(K, [(0, s * 0.06, -R), (0, s * 0.2, -R), (0, s * 0.2, -R + 0.09)], X, 0.09)


# ---- steel of the racks, posts and towers


def seat(K, c, d, w, h, m="black"):
    """Plate with four nuts where a beam (width w, height h) meets a face at c; d points back along the beam."""
    c, d = V(*c), unit(V(*d))
    s = unit(np.cross(Z, d))
    K.mat(m)
    plate(K, c, s * (w / 2 + 0.02), Z * (h / 2 + 0.05), d, 0.018)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            hexnut(K, c + s * i * (w / 2 - 0.01) + Z * j * (h / 2 + 0.018) + d * 0.018, d, 0.026, 0.3)


@part
def rack_bent(K, w=3.2, levels=(4.65, 6.15, 7.36), head=7.85, spliced=True):
    """Pair of posts of a pipe rack with its cross beams: x along the rack, origin on the ground in the middle.
    levels = tops of the beams, head = height of the pale cap plates."""
    for e in (-w / 2, w / 2):
        K.mat("black").ibeam((0, e, 0), (0, e, head), 0.28, 0.28)
        sub(K, steelwork.column_foot, (0, e, 0), w=0.5)
        for z in (5.24, 6.44) if spliced else ():
            K.mat("black")
            for h in (-0.021, 0.021):
                rbox(K, (0, e, z + h), (0.42, 0.42, 0.038), 0.004)
            K.mat("zinc")
            for a in (-0.165, 0.165):
                for b in (-0.165, 0.165):
                    for s in (-1, 1):
                        hexnut(K, (a, e + b, z + s * 0.04), Z * s, 0.034, 0.4)
        K.mat("concL")
        rbox(K, (0, e, head + 0.02), (0.46, 0.46, 0.04), 0.006)
        K.mat("zinc")
        for a in (-0.17, 0.17):
            for b in (-0.17, 0.17):
                hexnut(K, (a, e + b, head + 0.04), Z, 0.028, 0.5)
        for z in levels:
            for s in (-1, 1):
                seat(K, (s * 0.14, e, z - 0.15), (s, 0, 0), 0.16, 0.28)
    for z in levels:
        K.mat("black").ibeam((0, -w / 2, z - 0.15), (0, w / 2, z - 0.15), 0.22, 0.3)
        for y in (-w / 4, 0, w / 4):
            rbox(K, (0, y, z - 0.15), (0.2, 0.012, 0.27), 0.001)
        for s in (-1, 1):
            seat(K, (0, s * (w / 2 - 0.14), z - 0.15), (0, -s, 0), 0.22, 0.3)
    # conduit up one post with its clamps, a box, an earth strap, a blank sign
    y = w / 2 + 0.17
    K.mat("steel").tube((0.06, y, 0.02), (0.06, y, head - 0.5), 0.02, 8)
    for z in np.arange(0.7, head - 0.6, 1.3):
        rbox(K, (0.06, y - 0.012, z), (0.08, 0.05, 0.03), 0.003)
    sub(K, parts.junction_box, (0, y - 0.03, 1.5), (0, 1, 0), k=0.6, m="grey", glands=2)
    K.mat("earthstrap").beam((-0.08, y - 0.026, 0.05), (-0.08, y - 0.026, 0.55), 0.03, 0.004, up=Y)
    K.mat("label")
    plate(K, (0.0, -y + 0.025, 1.9), X * 0.1, Z * 0.14, -Y, 0.003)


@part
def rack_brace(K, span=3.2, rise=2.5):
    """Crossed braces between two posts of a rack: x along the rack from 0 to span, z from 0 to rise."""
    for z0, z1, y in ((0, rise, -0.05), (rise, 0, 0.05)):
        braced(K, (0.1, y, z0), (span - 0.1, y, z1), 0.09, 0.28)
    K.mat("black")
    rbox(K, (span / 2, 0, rise / 2), (0.34, 0.016, 0.3), 0.002)
    K.mat("zinc")
    for a in (-0.1, 0.1):
        for b in (-0.08, 0.08):
            for s in (-1, 1):
                hexnut(K, (span / 2 + a, s * 0.008, rise / 2 + b), Y * s, 0.024, 0.3)


@part
def pipe_post(K, h=2.5, wide=0.5):
    """Post under a pipe across y: H section, foot plate with anchors, cross head with ribs and two guide plates.
    Origin on the ground; the pipe rests on z = h."""
    K.mat("black").ibeam((0, 0, 0.02), (0, 0, h - 0.1), 0.15, 0.15)
    rbox(K, (0, 0, 0.012), (0.32, 0.32, 0.024), 0.004)
    K.beam((-wide / 2, 0, h - 0.05), (wide / 2, 0, h - 0.05), 0.15, 0.1)
    e = wide / 2
    for s in (-1, 1):
        for u, w, a, b in ((0.075, 0.21, h - 0.1, h - 0.26), (e - 0.02, e + 0.04, h, h + 0.09)):
            outline(K, [(s * u, 0, a), (s * w, 0, a), (s * u, 0, b)], Y, 0.012)
        rbox(K, (s * (e - 0.025), 0, h + 0.055), (0.016, 0.12, 0.11), 0.002)
        outline(K, [(0, s * 0.075, 0.024), (0, s * 0.15, 0.024), (0, s * 0.075, 0.13)], X, 0.01)
    K.mat("zinc")
    for a in (-1, 1):
        for b in (-1, 1):
            hexnut(K, (a * 0.122, b * 0.122, 0.024), Z, 0.026, 0.8)


@part
def lattice_tower(K, h=5.7, half=0.42):
    """Slim laced tower on four legs, with foot plates, gussets and a cradle for a header."""
    K.mat("black")
    feet = [(-half, -half), (half, -half), (half, half), (-half, half)]
    levels = np.linspace(0.16, h - 0.2, round((h - 0.35) / 0.78) + 1)
    for f in feet:
        K.beam((*f, 0.02), (*f, h - 0.12), 0.1, 0.1)
        rbox(K, (*f, 0.012), (0.26, 0.26, 0.024), 0.004)
    for p, q in zip(feet, feet[1:] + feet[:1]):
        a, b = V(*p, 0), V(*q, 0)
        o = unit(a + b)
        for lo, hi in zip(levels, levels[1:]):
            K.beam(a + Z * lo + o * 0.056, b + Z * hi + o * 0.056, 0.05, 0.012, up=o)
            K.beam(b + Z * lo + o * 0.044, a + Z * hi + o * 0.044, 0.05, 0.012, up=o)
        for z in (levels[0], levels[-1]):
            K.beam(a + Z * z, b + Z * z, 0.08, 0.08)
        for z in levels[1:-1]:
            for c in (a, b):
                plate(
                    K, c * 0.93 + (a + b) * 0.035 + Z * z + o * 0.062, unit(b - a) * 0.07, Z * 0.08, o, 0.008
                )
    K.mat("zinc")
    for f in feet:
        for i in (-1, 1):
            hexnut(K, (f[0] + i * 0.09, f[1] - i * 0.09, 0.024), Z, 0.026, 0.8)
    K.mat("black")
    for e in (-half, half):
        K.beam((-half - 0.1, e, h - 0.06), (half + 0.1, e, h - 0.06), 0.12, 0.12)


@part
def saddle(K, r=0.92, h=3.3, m="shelltan"):
    """Saddle under a round shell of radius r along y whose axis is h above the ground: wear plate, web, ribs and
    base plate on a braced steel frame. How it stands is a guess; the pictures show only shell and header."""
    low = -r - 0.2
    arc = [V(r * math.cos(a), 0, r * math.sin(a)) for a in np.radians(np.linspace(-155, -25, 15))]
    K.mat(m)
    for p, q in zip(arc, arc[1:]):
        K.beam(p * 1.006, q * 1.006, 0.42, 0.016, up=(p + q) / 2)
    K.mat("black")
    for p, q in zip(arc[1:], arc[2:-1]):
        outline(K, [p * 1.01, q * 1.01, (q[0], 0, low), (p[0], 0, low)], Y, 0.022)
    for i in (1, 4, 7, 10, 13):
        x, z = arc[i][0], arc[i][2] * 1.01
        rbox(K, (x, 0, (z + low) / 2), (0.018, 0.32, z - low), 0.001)
    wide = 0.92 * r
    rbox(K, (0, 0, low - 0.012), (2 * wide + 0.12, 0.38, 0.026), 0.003)
    top = low - 0.025
    K.ibeam((-wide - 0.1, 0, top - 0.12), (wide + 0.1, 0, top - 0.12), 0.24, 0.24)
    x = 0.78 * r
    for s in (-1, 1):
        K.mat("black").ibeam((s * x, 0, -h), (s * x, 0, top - 0.24), 0.2, 0.2)
        sub(K, steelwork.column_foot, (s * x, 0, -h), k=0.78)
        K.mat("zinc")
        for y in (-0.13, 0.13):
            hexnut(K, (s * (wide - 0.06), y, low), Z, 0.032, 0.7)
            hexnut(K, (s * 0.2, y, low), Z, 0.032, 0.7)
    x -= 0.08
    for a, b, y in ((-x, x, -0.045), (x, -x, 0.045)):
        braced(K, (a, y, -h + 0.32), (b, y, top - 0.36), 0.07, 0.22)


# ---- vessels


def dished(r, a, b, deep=0.55, n=7):
    """Outlines of the two elliptical heads of a shell between the tips a and b."""
    e = deep * r
    q = np.linspace(0, math.pi / 2, n + 1)
    left = [(a + e * (1 - math.sin(t)), max(r * math.cos(t), 0.002)) for t in q[::-1]]
    right = [(b - e * (1 - math.sin(t)), max(r * math.cos(t), 0.002)) for t in q]
    return left, right


@part
def exchanger_shell(K, length=7.0, necks=(1.3, 2.85, 4.4, 5.95), blind_y=6.45, open_y=0.75):
    """Exchanger shell of 1.84 m along y from its tip at 0, with weld seams, a bolted channel head, lugs, drain
    and saddles 3.3 m above the ground, and its own header on four flanged necks 1.57 m above the axis."""
    r, up = 0.92, 1.57
    s = 1 if blind_y > open_y else -1
    left, right = dished(r, 0, length)
    K.mat("shelltan")
    turn(K, [*left, *right], d=Y, n=44)
    for y in (0.55, length * 0.36, length * 0.64, length - 0.55):
        bead(K, (0, y, 0), Y, r, 44, 0.014)
    head = 1.02 if s > 0 else length - 1.02
    for e in (-1, 1):
        ring = [(0.004, r - 0.02), (0.004, r + 0.1), (0.07, r + 0.1), (0.075, r + 0.09), (0.075, r)]
        turn(K, ring, Y * head, Y * e, 44)
    K.mat("zinc")
    bolted(K, Y * head, Y, r + 0.055, 36, 0.075, 0.04, 0.4)
    for y in (1.75, length - 1.7):
        sub(K, saddle, (0, y, 0), h=3.3)
    for y in necks:
        K.mat("shelltan")
        turn(K, [(r - 0.06, 0.3), (r + 0.012, 0.27), (r + 0.02, 0.17), (r + 0.05, 0.142)], (0, y, 0), Z, 24)
        K.mat("weathered")
        turn(K, [(r + 0.02, 0.14), (up - 0.26, 0.14), (up - 0.2, 0.18)], (0, y, 0), Z, 22)
        turn(K, [(0.17, 0.24), (0.225, 0.21), (0.26, 0.145)], (0, y, up), -Z, 24)
        sub(K, pair, (0, y, r + 0.21), Z, X, 0.56, bolts=12)
    K.mat("weathered")
    piped(K, [(0, blind_y, up), (0, open_y, up)], 0.23, n=26)
    for y in np.arange(min(blind_y, open_y) + 0.85, max(blind_y, open_y) - 0.2, 1.55):
        bead(K, (0, y, up), Y, 0.23, 26)
    sub(K, parts.blind, (0, blind_y + s * 0.09, up), (0, s, 0), Z, 0.92, m="weathered", bolts=12)
    sub(K, pair, (0, open_y, up), Y, Z, 0.92)
    for y in (2.0, length - 0.85):
        o = unit(V(0.35, 0, 0.94))
        sub(K, parts.lifting_lug, o * (r - 0.005) + Y * y, Y, o, 0.8, m="shelltan")
    o = unit(V(0.93, 0, 0.1))
    sub(K, parts.nameplate, o * (r - 0.004) + Y * length * 0.5, Y, o, 0.9, m="shelltan")
    # drain with its valve, vent on the header, level gauge on the side
    y, low, e = length / 2, -r - 0.35, blind_y - s * 0.4
    K.mat("tubing")
    piped(K, [(0, y, -r + 0.02), (0, y, low), (0.5, y, low)], 0.03, 0.08, 12, 4)
    K.tube((0.72, y, low), (0.86, y, low), 0.03, 12)
    turn(K, [(0.22, 0.034), (0.27, 0.03), (0.3, 0.02)], (0, e, up), Z, 12)
    sub(K, joint, (0.53, y, low), k=0.3)
    sub(K, parts.gate_valve, (0.62, y, low), k=0.3)
    sub(K, parts.lever_valve, (0, e, up + 0.35), Z, X)
    sub(K, parts.gauge, (0, e, up + 0.4))
    sub(K, parts.level_gauge, (r + 0.306, length * 0.72, -0.4), (0, -1, 0), h=0.8)


@part
def clad_vessel(K, length=10.2, r=1.4, seams=(), necks=(), neck=1.65, m="cladding", stand=3.45):
    """Insulated vessel along y from its tip at 0 in sheet-metal courses with lap joints, screwed seams, dark
    bands with toggles and heads made of gores; flanged necks carry the header at height `neck` above the axis."""
    left, right = dished(r, 0, length, 0.62)
    K.mat(m)
    turn(K, left, d=Y, n=48)
    turn(K, right, d=Y, n=48)
    a, b = 0.62 * r, length - 0.62 * r
    n = 2 * round((b - a) / 0.84) + 1
    t = (b - a) / n
    for i in range(n):  # every other course laps over its neighbours
        q = r + (0.0 if i % 2 else 0.011)
        p0, p1 = a + i * t - 0.02, a + (i + 1) * t + 0.02
        turn(K, [(p0, q - 0.012), (p0, q), (p1, q), (p1, q - 0.012)], d=Y, n=48)
    for y, s, prof in ((a, -1, left), (b, 1, right)):  # seams of the gores, cap in the middle
        for k in range(12):
            w = math.pi * k / 6 + 0.13
            rib = [(V(math.cos(w), 0, math.sin(w)) * (q + 0.003), u) for u, q in prof if q > 0.25]
            for (p, u), (g, v) in zip(rib, rib[1:]):
                K.beam(p + Y * u, g + Y * v, 0.035, 0.008, up=p + Y * (u - y) * 2)
        tip = prof[0][0] + 0.03 if s < 0 else prof[-1][0] - 0.03
        turn(K, [(-0.02, 0.27), (0.012, 0.26), (0.02, 0.05)], Y * tip, Y * s, 24)
    K.mat("zinc")
    for i in range(n):  # screws along the level lap of each course
        for u in (0.25, 0.75):
            for w in (1, -1):
                o = V(w * math.cos(0.42), 0, math.sin(0.42))
                turn(K, [(0, 0.011), (0.007, 0.009)], o * (r + 0.009) + Y * (a + (i + u) * t), o, 6)
    for y in seams:
        K.mat("dark")
        band(K, Y * y, Y, r + 0.01, 0.032, 0.008, 48)
        K.mat("zinc")
        for w in (0.5, 2.64):
            o = V(math.cos(w), 0, math.sin(w)) * (r + 0.03)
            K.beam(Y * (y - 0.03) + o, Y * (y + 0.03) + o, 0.09, 0.025, up=o)
    for y in (2.1, length - 2.1):
        sub(K, saddle, (0, y, 0), h=stand, r=r + 0.02, m=m)
    for y in necks:
        K.mat(m)
        turn(K, [(r - 0.1, 0.37), (r + 0.05, 0.36), (r + 0.1, 0.28), (r + 0.1, 0.2)], (0, y, 0), Z, 28)
        K.mat("dark")
        band(K, (0, y, r + 0.03), Z, 0.362, 0.016, 0.005, 28)
        K.mat("weathered")
        turn(K, [(r, 0.22), (neck - 0.1, 0.22), (neck, 0.27)], (0, y, 0), Z, 26)
        sub(K, pair, (0, y, r + 0.24), Z, X, 0.88)
    # ports with caps, plate, drain with a valve, cabinet with its conduit
    for y, w in ((length * 0.33, 0.3), (length * 0.62, 0.3), (length * 0.47, 2.8)):
        o = V(math.cos(w), 0, math.sin(w))
        K.mat("alu")
        turn(K, [(0, 0.09), (0.05, 0.09), (0.055, 0.1), (0.085, 0.1), (0.095, 0.08)], o * r + Y * y, o, 20)
    o = unit(V(1, 0, -0.12))
    sub(K, parts.nameplate, o * (r + 0.004) + Y * length * 0.42, Y, o, m=m)
    y, low = length * 0.52, -r - 0.4
    K.mat("tubing")
    piped(K, [(0, y, -r + 0.02), (0, y, low), (0.7, y, low)], 0.045, 0.12, 14, 5)
    sub(K, joint, (0.72, y, low), k=0.45)
    sub(K, parts.gate_valve, (0.85, y, low), k=0.45)
    sub(K, parts.blind, (0.96, y, low), k=0.18, bolts=8)
    y = length - 1.6
    c = [V(math.cos(w), 0, math.sin(w)) * (r + 0.03) + Y * y for w in np.radians(range(-40, 81, 15))]
    K.mat("steel")
    bent(K, [(c[0][0], y, -stand), *c], 0.018, 0.05, 8, 2)
    sub(K, parts.junction_box, (c[0][0] + 0.02, y, -1.9), k=0.8, m="steel", glands=2)


@part
def skid(K, length=11.0, wide=6.5):
    """Skid frame on the ground, x from 0 to length, y from 0 to wide, 0.34 m high: channels with stiffeners,
    cross beams with end plates, lifting eyes, grating, earth lug."""
    h = 0.34
    for y in (0, wide):
        K.mat("black").ibeam((0, y, h / 2), (length, y, h / 2), 0.2, h)
    for x in np.linspace(0.1, length - 0.1, max(3, round(length / 1.8) + 1)):
        K.mat("black").ibeam((x, 0, h / 2), (x, wide, h / 2), 0.16, h - 0.06)
        for y, s in ((0.012, 1), (wide - 0.012, -1)):
            seat(K, (x, y, h / 2), (0, s, 0), 0.16, 0.18)
        K.mat("black")
        for y in (-0.055, wide + 0.055):
            rbox(K, (x, y, h / 2), (0.014, 0.09, h - 0.05), 0.001)
    for x in (0.9, length - 0.9):
        for y in (-0.1, wide + 0.1):
            K.mat("black")
            eye = ((-0.13, -0.02), (0.13, -0.02), (0.06, 0.16), (-0.06, 0.16))
            outline(K, [(x + u, y, h + w) for u, w in eye], Y, 0.025)
            K.mat("concL")
            turn(K, [(-0.0135, 0.035), (0.0135, 0.035)], (x, y, h + 0.08), Y, 12)
    K.mat("steelD")
    g = round(length)
    for i in range(g):  # plank grating between the beams
        x0, x1 = length * i / g + 0.01, length * (i + 1) / g - 0.01
        for y in np.arange(0.2, wide - 0.35, 0.3):
            K.box((x0, y, h - 0.028), (x1, y + 0.27, h - 0.012))
            for e in (0.03, 0.12, 0.21):
                K.box((x0, y + e, h - 0.012), (x1, y + e + 0.03, h + 0.004))
    K.mat("earthstrap").beam((length + 0.004, 0.3, 0.02), (length + 0.004, 0.3, 0.25), 0.04, 0.005, up=X)


def sleeve(K, corner, u, w, cut, r, m="weathered", steps=7):
    """Pale sleeve of mitred segments over an elbow of an insulated pipe: corner, way in, way out, length cut off
    each leg, radius. A strap ring lies on every joint of two segments."""
    turned = math.acos(max(-1.0, min(1.0, float(u @ w))))
    half = math.tan(turned / 2)
    side = unit(w - u * (u @ w))
    R = cut / half
    n = 20
    a = np.cross(u, side)
    rings, ways = [], []
    for i in range(steps + 1):
        t = turned * i / steps
        c = corner - u * cut + (u * math.sin(t) + side * (1 - math.cos(t))) * R
        d = u * math.cos(t) + side * math.sin(t)
        b = np.cross(d, a)
        rings.append(
            [c + (a * math.cos(q) + b * math.sin(q)) * r for q in np.linspace(0, 2 * math.pi, n, False)]
        )
        ways.append((c, d))
    K.mat(m)
    for p, q in zip(rings, rings[1:]):  # every segment is its own tube, so that the joints stay sharp
        f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        K.add([*p, *q], f)
    for c, d in (ways[0], ways[-1]):
        turn(K, [(-0.015, r * 0.8), (-0.015, r * 1.012), (0.015, r * 1.012), (0.015, r * 0.8)], c, d, n)
    K.mat("tubing" if m == "alu" else "flangegrey")
    for c, d in ways[1:-1]:
        band(K, c, d, r * 1.002, 0.009, 0.004, n)


@part
def portal(K, wide=1.0, h=2.0):
    """Frame of two posts and a cross beam under pipes: beam along x, origin on the ground in the middle, top at
    z = h; foot plates, corner plates."""
    goal_post(K, 0, -wide / 2 + 0.08, wide / 2 - 0.08, h, 0, 0.11)


@part
def landing(K, wide=1.2, deep=1.0, h=1.1):
    """Small platform on four legs with bar grating and a railing on two sides (x and y far sides). Origin = its
    corner on the ground; h = height of the floor."""
    K.mat("black")
    for x in (0.04, wide - 0.04):
        for y in (0.04, deep - 0.04):
            K.beam((x, y, 0), (x, y, h - 0.03), 0.07, 0.07)
            rbox(K, (x, y, 0.006), (0.16, 0.16, 0.012), 0.002)
    for y in (0.04, deep - 0.04):
        K.beam((0, y, h - 0.09), (wide, y, h - 0.09), 0.06, 0.11)
    for x in (0.03, wide - 0.03):
        K.beam((x, 0, h - 0.09), (x, deep, h - 0.09), 0.06, 0.11)
        K.beam((x, 0.05, 0.12), (x, deep - 0.05, h - 0.2), 0.045, 0.045)
    sub(K, steelwork.grating, (0, 0, h), a=wide, b=deep, m="steelD")
    sub(K, rail_panel, (0, deep - 0.04, h), length=wide)
    sub(K, rail_panel, (wide - 0.04, 0, h), Y, length=deep - 0.1)


@part
def cabinet(K):
    """Free-standing steel cabinet with two doors, a rain roof and conduits below: 0.9 m along x, front to -y,
    1.75 m high, on two legs."""
    K.mat("black")
    for x in (0.08, 0.82):
        K.beam((x, 0.1, 0), (x, 0.1, 1.62), 0.07, 0.07)
        rbox(K, (x, 0.1, 0.007), (0.18, 0.18, 0.014), 0.002)
    K.mat("steel")
    rbox(K, (0.45, -0.07, 1.15), (0.9, 0.28, 1.05), 0.01)
    for x in (0.235, 0.665):
        rbox(K, (x, -0.221, 1.15), (0.415, 0.016, 1.01), 0.004)
    K.beam((-0.03, -0.09, 1.7), (0.93, -0.09, 1.7), 0.36, 0.016, up=V(0, -0.12, 1))
    K.mat("zinc")
    for x, s in ((0.42, -1), (0.48, 1)):
        for z in (0.85, 1.45):
            rbox(K, (x, -0.236, z), (0.03, 0.016, 0.07), 0.003)
        K.tube((x + s * 0.4, -0.232, 0.8), (x + s * 0.4, -0.232, 0.92), 0.009, 8)
        K.tube((x + s * 0.4, -0.232, 1.38), (x + s * 0.4, -0.232, 1.5), 0.009, 8)
    K.mat("label")
    plate(K, (0.235, -0.23, 1.45), X * 0.09, Z * 0.04, -Y, 0.003)
    K.mat("yellow")
    plate(K, (0.665, -0.23, 1.4), X * 0.05, Z * 0.05, -Y, 0.003)
    for i in range(5):
        x = 0.15 + 0.15 * i
        K.mat("zinc")
        turn(K, [(0, 0.028), (0.03, 0.028), (0.035, 0.02)], (x, -0.05, 0.625), -Z, 6)
        K.mat("steel").tube((x, -0.05, 0.62), (x, -0.05, 0), 0.016, 8)


@part
def run_frame(K, half=0.5, tops=(2.45, 3.45), h=3.7):
    """Two-storey frame under two pipes that run above each other along y: posts, cross beams with their tops at
    `tops`, crossed braces, foot plates."""
    for s in (-1, 1):
        K.mat("black").ibeam((s * half, 0, 0), (s * half, 0, h), 0.16, 0.16)
        sub(K, steelwork.column_foot, (s * half, 0, 0), k=0.64)
        K.mat("black")
        rbox(K, (s * half, 0, h + 0.006), (0.2, 0.2, 0.012), 0.002)
    for z in tops:
        K.mat("black").beam((-half - 0.1, 0, z - 0.07), (half + 0.1, 0, z - 0.07), 0.14, 0.14)
        for s in (-1, 1):
            seat(K, (s * (half - 0.08), 0, z - 0.07), (-s, 0, 0), 0.12, 0.1)
    for a, b, y in ((-1, 1, -0.05), (1, -1, 0.05)):
        braced(K, (a * (half - 0.06), y, 0.35), (b * (half - 0.06), y, tops[0] - 0.3), 0.06, 0.2)


# ---- Pad 1: drives, valve units and frames


@part
def cap(K, m="flangegrey", bolts=8):
    """Blind flange for small pipes: frame of parts.blind (pipe of R = 0.25 that ends at x = 0), a fifth of its
    faces."""
    K.mat(m)
    turn(K, [(-0.09, 0.25), (-0.065, 0.31), (-0.06, 0.41), (-0.004, 0.43), (-0.004, 0.3)], n=22)
    turn(
        K,
        [
            (0.004, 0.3),
            (0.004, 0.43),
            (0.055, 0.43),
            (0.065, 0.415),
            (0.066, 0.3),
            (0.074, 0.29),
            (0.074, 0.002),
        ],
        n=22,
    )
    K.mat("zinc")
    bolted(K, (0, 0, 0), X, 0.365, bolts, 0.066, 0.06, 0.4)


@part
def small_ball(K, m="castG"):
    """Flanged ball valve for small pipes: frame and size of parts.ball_body (R = 0.1 along x, pad at z = 0.2),
    with plain nuts."""
    K.mat(m)
    ends = [
        (0.168, 0.1),
        (0.168, 0.17),
        (0.142, 0.17),
        (0.14, 0.118),
        (0.1, 0.125),
        (0.06, 0.15),
        (0.05, 0.172),
        (0.03, 0.172),
    ]
    turn(K, [(-x, r) for x, r in ends] + ends[::-1], n=22)
    turn(K, [(0.1, 0.06), (0.16, 0.05), (0.186, 0.05)], (-0.045, 0, 0), Z, 12)
    rbox(K, (-0.045, 0, 0.193), (0.13, 0.13, 0.014), 0.002)
    K.mat("zinc")
    for s in (-1, 1):
        for i in range(8):
            a = math.pi * (i + 0.5) / 4
            hexnut(K, (s * 0.142, 0.145 * math.cos(a), 0.145 * math.sin(a)), -X * s, 0.03, 0)
            hexnut(K, (s * 0.168, 0.145 * math.cos(a), 0.145 * math.sin(a)), X * s, 0.03, 0)
    K.mat("label")
    plate(K, (0.03, -0.173, 0.0), X * 0.02, Z * 0.014, -Y, 0.002)


@part
def small_gate(K, m="castG", wheel_m="blue"):
    """Flanged gate valve for small pipes: size of parts.gate_valve (R = 0.1, 0.4 m along x, stem along z), with
    plain nuts, yoke, rising stem and handwheel."""
    K.mat(m)
    ends = [(0.2, 0.1), (0.2, 0.17), (0.174, 0.17), (0.172, 0.12), (0.1, 0.118)]
    turn(K, [(-x, r) for x, r in ends] + ends[::-1], n=20)
    turn(
        K,
        [
            (0.0, 0.105),
            (0.12, 0.1),
            (0.15, 0.1),
            (0.152, 0.14),
            (0.196, 0.14),
            (0.2, 0.09),
            (0.25, 0.05),
            (0.27, 0.04),
        ],
        n=18,
        d=Z,
    )
    for s in (-1, 1):
        K.beam((0, s * 0.045, 0.24), (0, s * 0.06, 0.44), 0.035, 0.016)
    rbox(K, (0, 0, 0.45), (0.05, 0.15, 0.03), 0.004)
    K.mat("tubing").tube((0, 0, 0.25), (0, 0, 0.62), 0.013, 8)
    K.mat("zinc")
    for s in (-1, 1):
        for i in range(8):
            a = math.pi * (i + 0.5) / 4
            hexnut(K, (s * 0.2, 0.145 * math.cos(a), 0.145 * math.sin(a)), X * s, 0.03, 0)
    for i in range(6):
        a = math.pi * (i + 0.5) / 3
        hexnut(K, (0.12 * math.cos(a), 0.12 * math.sin(a), 0.196), Z, 0.026, 0.4)
    K.mat(wheel_m)
    parts.torus(K, (0, 0, 0.5), Z, 0.15, 0.011, 20, 6)
    turn(K, [(0.475, 0.03), (0.515, 0.026)], n=10, d=Z)
    for i in range(5):
        a = math.tau * i / 5
        K.tube((0, 0, 0.495), (0.15 * math.cos(a), 0.15 * math.sin(a), 0.5), 0.007, 5)


def sheath(K, pts, r=0.021, bend=0.12):
    """Seal hose in its loose brown-red sheath, with a steel clip and a screwed end at both ends."""
    K.mat("hoseR")
    bent(K, pts, r, bend, 10, 5)
    for a, b in ((pts[0], pts[1]), (pts[-1], pts[-2])):
        d = unit(V(*b) - V(*a))
        K.mat("zinc")
        turn(K, [(0.012, r * 1.02), (0.012, r * 1.18), (0.03, r * 1.18), (0.03, r * 1.02)], a, d, 12)
        turn(K, [(-0.035, r * 0.75), (-0.012, r * 0.95), (0.004, r * 0.95)], a, d, 6)


@part
def cap_drive(K, m="orange"):
    """Rack-and-pinion drive with a grey body along x (0.62 m), round coloured caps on its ends and a grey switch
    box on top. Origin on the stem's axis in the middle of the body; foot at z = -0.27."""
    K.mat("driveG")
    rbox(K, (0, 0, 0), (0.4, 0.2, 0.21), 0.02)
    for z in (-0.075, 0.0, 0.075):
        for y in (-0.103, 0.103):
            rbox(K, (0, y, z), (0.38, 0.012, 0.022), 0.003)
    K.mat(m)
    cap = [(0, 0.125), (0.05, 0.13), (0.085, 0.13), (0.1, 0.118), (0.1, 0.085), (0.108, 0.08), (0.108, 0.002)]
    for s in (-1, 1):
        turn(K, cap, X * s * 0.2, X * s, 22)
    K.mat("zinc")
    for s in (-1, 1):
        for a in range(0, 360, 60):
            o = V(0, math.cos(math.radians(a)), math.sin(math.radians(a)))
            hexnut(K, X * s * 0.298 + o * 0.1, X * s, 0.02, 0.4)
    K.mat("castG")  # bracket and stem
    for y in (-0.062, 0.062):
        rbox(K, (0, y, -0.185), (0.12, 0.012, 0.16), 0.002)
    for z in (-0.262, -0.112):
        rbox(K, (0, 0, z), (0.16, 0.15, 0.016), 0.003)
    K.mat("tubing").tube((0, 0, -0.27), (0, 0, -0.1), 0.02, 10)
    K.tube((0, 0, 0.1), (0, 0, 0.17), 0.018, 10)
    rbox(K, (0, 0, 0.115), (0.13, 0.09, 0.012), 0.002)
    K.mat("driveG")
    box = [(0.165, 0.002), (0.165, 0.062), (0.18, 0.075), (0.27, 0.07), (0.285, 0.055), (0.287, 0.002)]
    turn(K, box, d=Z, n=18)
    K.mat("tag")
    for x in (-0.11, 0.09):
        plate(K, (x, -0.111, 0.045), X * 0.055, Z * 0.013, -Y, 0.002)
    K.mat("label")
    plate(K, (-0.1, -0.111, -0.04), X * 0.04, Z * 0.022, -Y, 0.002)
    K.mat("castG")  # solenoid valve on the front with its tubing
    rbox(K, (0.02, -0.14, -0.06), (0.12, 0.05, 0.05), 0.005)
    rbox(K, (0.02, -0.175, -0.02), (0.045, 0.045, 0.1), 0.005)
    K.mat("tubing")
    line(
        K,
        [(0.08, -0.15, -0.045), (0.24, -0.16, -0.045), (0.24, -0.16, -0.085), (0.08, -0.15, -0.085)],
        0.008,
        0.018,
    )
    line(K, [(-0.04, -0.15, -0.06), (-0.12, -0.15, -0.06), (-0.12, -0.15, -0.26)], 0.008, 0.03)
    a = [
        (-0.06, -0.03, 0.22),
        (-0.2, -0.1, 0.25),
        (-0.36, -0.14, 0.12),
        (-0.33, -0.17, -0.12),
        (-0.05, -0.2, -0.1),
    ]
    sheath(K, a, 0.02, 0.1)
    sheath(
        K,
        [(0.07, 0.03, 0.22), (0.2, 0.12, 0.24), (0.3, 0.2, 0.0), (0.24, 0.2, -0.3), (0.05, 0.13, -0.23)],
        0.02,
        0.1,
    )
    K.mat("grey")
    rbox(K, (0.0, 0.105, -0.2), (0.09, 0.075, 0.09), 0.006)


def wheel(K, c, d, r, m="red"):
    """Small handwheel of radius r at c on a stem along d."""
    T, M = K.T, np.eye(4)
    d = unit(V(*d))
    u = unit(np.cross(d, Z)) if abs(d[2]) < 0.9 else X
    M[:3, :3] = np.array([u, np.cross(d, u), d]).T
    M[:3, 3] = c
    K.T = T @ M
    parts.handwheel(K, (0, 0, 0), r, 0.006, 5, m)
    K.T = T


def capped(K, c, d, r, m="orange", up=(0, 0, 1), turned=False, k=None):
    """Flanged ball valve with a cap_drive on a pipe of radius r along d; turned = drive across the pipe."""
    c, d, up = V(*c), unit(V(*d)), unit(V(*up))
    q = r / 0.1
    k = k or min(1.0, max(0.5, 0.75 * q))
    sub(K, small_ball, c, d, up, q)
    at = c + (up * 0.2 - d * 0.045) * q + up * 0.27 * k
    sub(K, cap_drive, at, np.cross(up, d) if turned else d, up, k, m=m)


def positioner(K, z=0.15):
    """Positioner on a drive's top at height z, with a black round head, gauge, tag and two sheathed hoses."""
    T, M = K.T, np.eye(4)
    M[2, 3] = z - 0.15
    K.T = T @ M
    K.mat("driveG")
    rbox(K, (-0.02, 0, 0.21), (0.17, 0.15, 0.13), 0.012)
    K.mat("dark")
    head = [(0, 0.07), (0.02, 0.085), (0.13, 0.085), (0.15, 0.07), (0.155, 0.002)]
    turn(K, head, (-0.02, -0.075, 0.23), -Y, 20)
    K.mat("tubing")
    small_gauge(K, (0.04, 0, 0.275), Z, (0, -1, 0.2), 0.028)
    K.mat("tubing")
    line(
        K,
        [(0.06, 0.05, 0.24), (0.2, 0.09, 0.24), (0.2, 0.17, 0.2), (0.2, 0.17, -0.2), (0.07, 0.13, -0.2)],
        0.008,
        0.04,
    )
    sheath(
        K,
        [
            (-0.09, 0.06, 0.24),
            (-0.3, 0.16, 0.28),
            (-0.4, 0.24, -0.1),
            (-0.3, 0.22, -0.5),
            (-0.06, 0.16, -0.36),
        ],
        0.023,
        0.14,
    )
    sheath(
        K,
        [
            (-0.08, 0.0, 0.26),
            (-0.24, -0.1, 0.44),
            (-0.5, -0.24, 0.15),
            (-0.4, -0.24, -0.45),
            (-0.07, -0.16, -0.36),
        ],
        0.023,
        0.14,
    )
    K.mat("grey")
    for y in (-0.15, 0.15):  # gland boxes on the bracket
        rbox(K, (0, y, -0.33), (0.12, 0.08, 0.14), 0.008)
    K.mat("tag")
    plate(K, (0, -0.192, -0.31), X * 0.045, Z * 0.012, -Y, 0.002)
    K.T = T


@part
def drum_drive(K, m="driveRed"):
    """Diaphragm drive as on the big valves of Pad 1: round bolted drum along +x with a three-cornered lifting
    lug, yoke box, short cylinder behind, positioner, looping hoses. Origin on the stem's axis at the height of
    the drum's axis; foot at z = -0.42."""
    K.mat(m)
    rbox(K, (0, 0, 0), (0.3, 0.26, 0.3), 0.02)
    front = [
        (0.182, 0.3),
        (0.182, 0.335),
        (0.2, 0.335),
        (0.21, 0.3),
        (0.31, 0.28),
        (0.345, 0.2),
        (0.36, 0.07),
    ]
    back = [(0, 0.12), (0.03, 0.2), (0.05, 0.28), (0.15, 0.3), (0.16, 0.335), (0.178, 0.335), (0.178, 0.3)]
    turn(K, back, (0.15, 0, 0), X, 36)
    turn(K, [*front, (0.4, 0.06), (0.4, 0.002)], (0.15, 0, 0), X, 36)
    turn(K, [(0, 0.1), (0.3, 0.1), (0.31, 0.12), (0.34, 0.12), (0.35, 0.03)], (-0.15, 0, 0), -X, 22)
    outline(K, [(0.33, 0.12, 0.3), (0.33, 0.03, 0.46), (0.33, -0.03, 0.46), (0.33, -0.12, 0.3)], X, 0.02)
    K.mat("zinc")
    bolted(K, (0.33, 0, 0), X, 0.318, 24, 0.021, 0.024, 0.4)
    turn(K, [(-0.012, 0.024), (0.012, 0.024)], (0.33, 0, 0.42), X, 12)
    K.mat("castG")
    for y in (-0.1, 0.1):
        rbox(K, (0, y, -0.28), (0.18, 0.018, 0.27), 0.003)
    rbox(K, (0, 0, -0.41), (0.24, 0.24, 0.02), 0.003)
    K.mat("tubing").tube((0, 0, -0.42), (0, 0, -0.14), 0.032, 12)
    K.mat("tag")
    plate(K, (-0.02, -0.131, -0.02), X * 0.06, Z * 0.014, -Y, 0.003)
    positioner(K)


@part
def can_drive(K, m="orange"):
    """Large double drive: grey ribbed middle and a tapered coloured can on either side along x, 1.5 m long.
    Origin on the stem's axis at the height of its axis; foot at z = -0.42."""
    K.mat("driveG")
    ring = [
        (-0.17, 0.2),
        (-0.17, 0.25),
        (-0.14, 0.25),
        (-0.13, 0.22),
        (0.13, 0.22),
        (0.14, 0.25),
        (0.17, 0.25),
    ]
    turn(K, [*ring, (0.17, 0.2)], n=30)
    for a in range(0, 360, 30):
        o = V(0, math.cos(math.radians(a)), math.sin(math.radians(a)))
        K.beam(o * 0.232 - X * 0.13, o * 0.232 + X * 0.13, 0.014, 0.03, up=o)
    rbox(K, (0, 0, 0.18), (0.2, 0.18, 0.1), 0.01)
    K.mat(m)
    can = [(0, 0.25), (0.03, 0.25), (0.035, 0.235), (0.3, 0.232), (0.46, 0.21), (0.545, 0.17), (0.575, 0.1)]
    for s in (-1, 1):
        turn(K, [*can, (0.58, 0.002)], X * s * 0.172, X * s, 32)
        for a in range(15, 375, 60):
            o = V(0, math.cos(math.radians(a)), math.sin(math.radians(a)))
            K.beam(X * s * 0.2 + o * 0.238, X * s * 0.46 + o * 0.226, 0.03, 0.018, up=o)
    K.mat("zinc")
    for a in range(15, 375, 30):
        o = V(0, math.cos(math.radians(a)), math.sin(math.radians(a)))
        for s in (-1, 1):
            hexnut(K, X * s * 0.14 + o * 0.238, -X * s, 0.024, 0.6)
    K.mat("castG")
    for y in (-0.1, 0.1):
        rbox(K, (0, y, -0.31), (0.18, 0.018, 0.2), 0.003)
    for z in (-0.41, -0.22):
        rbox(K, (0, 0, z), (0.24, 0.24, 0.02), 0.003)
    K.mat("tubing").tube((0, 0, -0.42), (0, 0, -0.2), 0.032, 12)
    positioner(K, 0.23)


@part
def post_splice(K, w=0.14):
    """Bolted joint of a square post (z): two plates that stick out on all sides, four through bolts."""
    K.mat("black")
    for s in (-1, 1):
        rbox(K, (0, 0, s * 0.014), (w + 0.18, w + 0.03, 0.025), 0.004)
    K.mat("zinc")
    for x in (-1, 1):
        for y in (-1, 1):
            for s in (-1, 1):
                hexnut(K, (x * (w / 2 + 0.05), y * (w / 2 - 0.02), s * 0.0265), Z * s, 0.03, 0.7)


@part
def pod_frame(K, a=2.0, b=2.0, h=2.0, w=0.13, mid=0.0):
    """Open frame of square tube over a group of valves: a along x, b along y from its corner on the ground; foot
    plates, bolted joints in the posts; mid = height of a second ring of rails."""
    xs = np.linspace(w / 2, a - w / 2, max(2, round(a / 2.2) + 1))
    ys = np.linspace(w / 2, b - w / 2, max(2, round(b / 2.4) + 1))
    for x, y in [(x, y) for x in xs for y in ys if x in (xs[0], xs[-1]) or y in (ys[0], ys[-1])]:
        K.mat("black").beam((x, y, 0), (x, y, h + 0.1), w, w)
        rbox(K, (x, y, 0.01), (w + 0.16, w + 0.16, 0.02), 0.003)
        rbox(K, (x, y, h + 0.105), (w + 0.02, w + 0.02, 0.012), 0.002)
        K.mat("zinc")
        for i in (-1, 1):
            for j in (-1, 1):
                hexnut(K, (x + i * (w / 2 + 0.045), y + j * (w / 2 + 0.045), 0.02), Z, 0.026, 0.7)
        sub(K, post_splice, (x, y, h - 0.24), w=w)
    for z in (h - 0.02, mid) if mid else (h - 0.02,):
        for y in (ys[0], ys[-1]):
            K.mat("black").beam((xs[0], y, z), (xs[-1], y, z), 0.1, 0.1)
        for x in xs if z > mid else (xs[0], xs[-1]):
            K.mat("black").beam((x, ys[0], z), (x, ys[-1], z), 0.1, 0.1)
    K.mat("earthstrap").beam((w + 0.003, w / 2, 0.03), (w + 0.003, w / 2, 0.5), 0.03, 0.004, up=X)


@part
def strainer_y(K, m="flangegrey"):
    """Small slanted strainer body on a pipe of 0.075 m along x."""
    K.mat(m)
    turn(K, [(-0.13, 0.076), (-0.1, 0.09), (0.08, 0.09), (0.12, 0.076)], n=18)
    c, d = V(-0.06, 0, 0), unit(V(0.7, 0, -0.7))
    leg = [(0, 0.075), (0.2, 0.075), (0.2, 0.11), (0.225, 0.11), (0.226, 0.03), (0.25, 0.03), (0.25, 0.002)]
    turn(K, leg, c, d, 18)
    K.mat("zinc")
    for i in range(6):
        o = unit(np.cross(d, Y)) * math.cos(i * 1.047) + Y * math.sin(i * 1.047)
        hexnut(K, c + d * 0.225 + o * 0.093, d, 0.02, 0.5)


@part
def pipe_clip(K, wide=0.36, m="flangegrey"):
    """Two-part pipe clamp with bolted ears round a pipe of R = 0.1 along x; the ears point along y."""
    K.mat(m)
    band(K, (0, 0, 0), X, 0.101, 0.03, 0.012, 22)
    for s in (-1, 1):
        for z in (-0.009, 0.009):
            rbox(K, (0, s * (wide / 2 - 0.03), z), (0.055, 0.08, 0.012), 0.002)
    K.mat("zinc")
    for s in (-1, 1):
        for e in (-1, 1):
            hexnut(K, (0, s * (wide / 2 - 0.025), e * 0.015), Z * e, 0.026, 0.6)


@part
def loop_set(K, m="weathered", top=1.42):
    """Bare pipe loop of a valve group, 0.7 m wide and 1.9 m deep: low run with a valve, bend up, upper run back
    to the front with a second valve; blind flanges look to the front (-y). Origin at the front on the ground."""
    r, low = 0.075, 0.5
    K.mat(m)
    piped(K, [(0, 0.05, low), (0, 1.62, low), (0, 1.62, top), (0, 0.05, top)], r, 0.17, 18, 7)
    for z in (low, top):
        sub(K, cap, (0, 0.02, z), -Y, Z, 0.3, m="flangegrey", bolts=8)
        sub(K, joint, (0, 1.28, z), Y, Z, 0.75)
    capped(K, (0, 0.8, low), Y, r, "orange", k=0.6)
    capped(K, (0, 0.6, top), Y, r, "orange", k=0.6, turned=True)
    sub(K, strainer_y, (0, 1.02, top), Y)
    sub(K, pipe_clip, (0, 1.62, 0.95), Z, Y, 0.75)
    # small bypass with a hand valve, drain, vent with a gauge
    K.mat("tubing")
    piped(K, [(0.05, 0.3, low), (0.26, 0.3, low), (0.26, 0.3, top), (0.05, 0.3, top)], 0.022, 0.07, 12, 5)
    turn(K, [(r - 0.01, 0.028), (r + 0.05, 0.024), (r + 0.1, 0.02)], (0, 1.45, low), -Z, 12)
    turn(K, [(r - 0.01, 0.028), (r + 0.05, 0.024), (r + 0.08, 0.02)], (0, 1.45, top), Z, 12)
    K.tube((0, 1.45, low - r - 0.2), (0, 1.45, 0.02), 0.018, 10)
    line(
        K,
        [
            (-r, 1.62, 1.12),
            (-r - 0.12, 1.62, 1.12),
            (-r - 0.12, 1.5, 1.12),
            (-r - 0.12, 1.5, 0.38),
            (-r - 0.12, 1.43, 0.38),
        ],
        0.011,
        0.04,
    )
    sub(K, small_gate, (0.26, 0.3, 0.95), Z, X, 0.22)
    sub(K, parts.lever_valve, (0, 1.45, low - r - 0.15), -Z, Y)
    sub(K, parts.gauge, (0, 1.45, top + r + 0.06), -Y)
    for y in (0.36, 1.42):
        goal_post(K, y, -0.24, 0.24 if y > 1 else 0.38, low - r, 0, 0.08)
        sub(K, parts.u_bolt, (0, y, low), Y, k=0.75)
    goal_post(K, 1.13, -0.24, 0.24, top - r, 0, 0.08)
    sub(K, parts.u_bolt, (0, 1.13, top), Y, k=0.75)


@part
def drum_set(K, m="weathered", top=2.2, can=False):
    """Big valve of a valve group, 1 m wide and 1.9 m deep: pipe of 0.22 m from a blind flange at the front
    through the valve with its large drive, bend up into a header whose middle is at z = top, a side branch with a
    small drive. Origin at the front on the ground."""
    r, z = 0.11, 0.62
    K.mat(m)
    piped(K, [(0, 0.05, z), (0, 1.6, z), (0, 1.6, top)], r, 0.24, 22, 8)
    turn(K, [(0.1, 0.17), (0.14, 0.155), (0.17, r)], (0, 1.6, top), -Z, 22)
    sub(K, cap, (0, 0.02, z), -Y, Z, 0.44, m="flangegrey", bolts=12)
    sub(K, parts.ball_body, (0, 0.72, z), Y, Z, 1.1)
    k = 0.72 if can else 0.9
    sub(K, can_drive if can else drum_drive, (0, 0.67, z + 0.22 + 0.42 * k), Y if can else X, Z, k)
    sub(K, joint, (0, 1.2, z), Y, Z, 1.1)
    sub(K, joint, (0, 1.6, 1.5), Z, X, 1.1)
    sub(K, pipe_clip, (0, 1.6, 1.12), Z, Y, 1.1)
    # side branch
    K.mat(m)
    turn(K, [(0.09, 0.09), (0.13, 0.075), (0.15, 0.05)], (0, 0.33, z), X, 18)
    piped(K, [(0.1, 0.33, z), (0.42, 0.33, z), (0.42, 1.5, z), (0.42, 1.5, -0.12)], 0.05, 0.12, 16, 6)
    capped(K, (0.42, 0.85, z), Y, 0.05, "orange", k=0.5)
    sub(K, joint, (0.42, 1.18, z), Y, Z, 0.5)
    sub(K, joint, (0.42, 1.5, 0.2), Z, X, 0.5)
    # small line with a lever valve on the riser, instrument tubing
    K.mat("tubing")
    turn(K, [(0.1, 0.04), (0.2, 0.036)], (0, 1.6, 1.85), -Y, 14)
    line(
        K,
        [
            (0, 1.4, 1.85),
            (0.0, 1.33, 1.85),
            (0.0, 1.33, 1.7),
            (-0.2, 1.33, 1.7),
            (-0.2, 1.33, 0.46),
            (-0.2, 1.07, 0.46),
        ],
        0.01,
        0.05,
    )
    sub(K, parts.lever_valve, (0, 1.38, 1.85), -Y, Z)
    for y in (0.28, 1.05):
        goal_post(K, y, -0.27, 0.55, z - r, 0, 0.1)
        sub(K, parts.u_bolt, (0, y, z), Y, k=1.1)


@part
def standpipe(K, h=3.0, r=0.19, out=0.15, m="taupe"):
    """Bare upright pipe of Pad 1: ring flange at the foot, blind flange low on its front (-y), small nozzles with
    gauge and drain, weld seam, studded flange pair above, cone to the radius `out` at the top z = h."""
    cone = h - 0.55
    K.mat(m)
    turn(K, [(0.03, r), (cone - 0.35, r)], n=26, d=Z)
    turn(K, [(cone - 0.2, r), (cone, r), (h - 0.2, out), (h, out)], n=26, d=Z)
    bead(K, (0, 0, cone), Z, r, 26)
    bead(K, (0, 0, h - 0.2), Z, out, 22)
    if h > 2.6:
        bead(K, (0, 0, 1.35), Z, r, 26)
    turn(K, [(r - 0.03, 0.12), (r + 0.01, 0.105), (r + 0.16, 0.1)], (0, 0, 0.45), -Y, 20)
    sub(K, cap, (0, -r - 0.18, 0.45), -Y, Z, 0.4, m="flangegrey", bolts=8)
    sub(K, pair, (0, 0, cone - 0.28), Z, X, r / 0.25, bolts=16)
    K.mat("flangegrey")
    turn(K, [(0, r + 0.12), (0.028, r + 0.12), (0.03, r + 0.02), (0.06, r)], n=30, d=Z)
    K.mat("zinc")
    for i in range(12):
        a = 2 * math.pi * i / 12
        hexnut(K, ((r + 0.08) * math.cos(a), (r + 0.08) * math.sin(a), 0.028), Z, 0.032, 0.8)
    K.mat("tubing")
    for a, z in ((0, 0.95), (180, 0.95), (0, 1.45)):
        o = V(math.cos(math.radians(a)), 0, 0)
        turn(K, [(r - 0.01, 0.032), (r + 0.04, 0.026), (r + 0.09, 0.02)], Z * z, o, 12)
        sub(K, parts.lever_valve, o * (r + 0.14) + Z * z, o, Z)
    line(K, [(r + 0.19, 0, 0.95), (r + 0.3, 0, 0.95), (r + 0.3, 0, 0.03)], 0.016, 0.06)
    sub(K, parts.gauge, (r + 0.19, 0, 1.45), -Y)
    K.mat("tag")
    plate(K, (0, -r - 0.002, 1.75), X * 0.07, Z * 0.016, -Y, 0.002)


@part
def riser_cage(K, h=4.5, w=1.16, d=1.06):
    """Ladder-like frame of square tube round an insulated riser: four posts with foot plates, rungs, joints."""
    e, f = w / 2 - 0.08, d / 2 - 0.08
    for x in (-e, e):
        for y in (-f, f):
            K.mat("black").beam((x, y, 0), (x, y, h), 0.16, 0.16)
            rbox(K, (x, y, 0.012), (0.34, 0.34, 0.024), 0.004)
            rbox(K, (x, y, h + 0.006), (0.18, 0.18, 0.012), 0.002)
            K.mat("zinc")
            for i in (-1, 1):
                for j in (-1, 1):
                    hexnut(K, (x + i * 0.125, y + j * 0.125, 0.024), Z, 0.03, 0.7)
            for z in (h * 0.45, h - 0.4):
                sub(K, post_splice, (x, y, z), w=0.16)
    for z in (h * 0.25, h * 0.62, h - 0.12):
        K.mat("black")
        for y in (-f, f):
            K.beam((-e, y, z), (e, y, z), 0.11, 0.11)
        for x in (-e, e):
            K.beam((x, -f, z), (x, f, z), 0.11, 0.11)
    K.mat("yellow")
    plate(K, (-e - 0.081, -f, 1.12), Y * 0.078, Z * 0.37, -X, 0.002)


@part
def drain_loop(K, m="weathered", top=2.88, r=0.085):
    """Bare drain from a manifold at z = top above the front: slanting over, down, back to the front with a
    valve and a small bypass. Origin on the ground under the manifold; the loop lies behind it (+y)."""
    low = 0.62
    K.mat(m)
    turn(K, [(0.1, 0.13), (0.15, 0.11), (0.18, r)], (0, 0, top), -Z, 18)
    path = [(0, 0, top - 0.1), (0, 0, top - 0.45), (0, 0.6, top - 0.8), (0, 0.6, low), (0, -0.3, low)]
    piped(K, path, r, 0.2, 18, 7)
    sub(K, joint, (0, 0.6, 1.55), Z, X, 0.85)
    sub(K, cap, (0, -0.33, low), -Y, Z, 0.34, m="flangegrey", bolts=8)
    capped(K, (0, 0.12, low), Y, r, "orange", k=0.6)
    K.mat("tubing")
    line(
        K,
        [(0.06, 0.6, 1.2), (0.17, 0.6, 1.2), (0.17, 0.6, 0.85), (0.17, 0.35, 0.8), (0.17, 0.35, 0.02)],
        0.014,
        0.05,
    )
    sub(K, parts.lever_valve, (0.17, 0.6, 1.0), Z, X)
    goal_post(K, 0.36, -0.2, 0.2, low - r, 0, 0.08)
    sub(K, parts.u_bolt, (0, 0.36, low), Y, k=0.85)


@part
def filling_unit(K):
    """Filling station of the loading yard: 1.5 m along x, front to -y. Black posts of square tube, two valves
    with grey drives and round orange caps, S-shaped pipes down to a flange on the ground, a panel with two small
    hand valves with blue wheels, a tall post for the hoses."""
    w = 0.13
    feet = ((0, 0, 1.9), (0.75, 0, 1.75), (1.5, 0, 1.9), (0, 0.6, 1.75), (1.5, 0.6, 1.75), (1.7, 0.1, 2.6))
    for x, y, h in feet:
        K.mat("black").beam((x, y, 0), (x, y, h), w, w)
        rbox(K, (x, y, 0.008), (w + 0.1, w + 0.1, 0.016), 0.002)
        rbox(K, (x, y, h + 0.005), (w + 0.01, w + 0.01, 0.01), 0.002)
        K.mat("zinc")
        for i in (-1, 1):
            hexnut(K, (x + i * (w / 2 + 0.028), y - 0.05, 0.016), Z, 0.022, 0.6)
        if h > 1.8:  # shackle at the top
            parts.torus(K, (x, y - w / 2 - 0.01, h - 0.1), X, 0.035, 0.008, 12, 6)
    K.mat("black")
    for y, z in ((0, 0.86), (0.6, 0.86), (0.6, 1.3)):
        K.beam((0, y, z), (1.5, y, z), 0.09, 0.12)
    for x in (0, 1.5):
        K.beam((x, 0, 0.3), (x, 0.6, 0.3), 0.08, 0.08)
        K.beam((x, 0, 1.6), (x, 0.6, 1.6), 0.08, 0.08)
    for z in (1.95, 2.4):
        sub(K, post_splice, (1.7, 0.1, z), w=w)
    for x0 in (0.12, 0.87):
        z = 1.08
        u, v = x0 + 0.46, x0 + 0.16
        K.mat("bronzed")
        path = [(x0 + 0.1, 0.3, z), (u, 0.3, z), (u, 0.3, 0.58), (v, 0.3, 0.58), (v, 0.3, 0.04)]
        piped(K, path, 0.045, 0.1, 16, 7)
        capped(K, (x0 + 0.2, 0.3, z), X, 0.05, "orange", k=0.5, turned=True)
        sub(K, joint, (x0 + 0.33, 0.3, z), X, Z, 0.45)
        sub(K, cap, (x0 + 0.07, 0.3, z), -X, Z, 0.2, m="flangegrey", bolts=8)
        K.mat("flangegrey")
        turn(K, [(0, 0.105), (0.02, 0.105), (0.022, 0.06), (0.05, 0.046)], (v, 0.3, 0), Z, 20)
        K.mat("zinc")
        for i in range(4):
            a = math.pi * (i + 0.5) / 2
            hexnut(K, (v + 0.08 * math.cos(a), 0.3 + 0.08 * math.sin(a), 0.02), Z, 0.022, 0.8)
        K.mat("tubing")
        line(
            K,
            [(u, 0.27, z), (u, 0.19, z), (u, 0.19, z + 0.24), (u, 0.09, z + 0.24), (u, 0.09, 0.92)],
            0.01,
            0.04,
        )
    # panel with two small valves: label bars, no words
    K.mat("black")
    rbox(K, (0.37, -0.03, 1.12), (0.52, 0.012, 0.36), 0.003)
    for x in (0.25, 0.5):
        K.mat("tubing").tube((x, 0.09, 1.08), (x, -0.13, 1.08), 0.016, 12)
        wheel(K, (x, -0.13, 1.08), -Y, 0.048, "blue")
        K.mat("label")
        plate(K, (x, -0.037, 1.24), X * 0.05, Z * 0.016, -Y, 0.002)
        K.mat("blue")
        plate(K, (x, -0.037, 1.19), X * 0.035, Z * 0.012, -Y, 0.002)
        sub(K, parts.lever_valve, (x, 0.05, 1.08), Y, Z)
    # hose with its coupling, hung over the tall post
    K.mat("tubing")
    a = [
        (1.33, 0.3, 1.08),
        (1.5, 0.12, 1.2),
        (1.6, -0.03, 1.9),
        (1.7, -0.07, 2.35),
        (1.8, -0.07, 1.9),
        (1.8, -0.07, 0.9),
    ]
    ribbed(K, a, 0.03, 0.12, 0.05, 10)
    end = [(0, 0.045), (0.05, 0.05), (0.09, 0.05), (0.1, 0.06), (0.13, 0.06), (0.14, 0.02)]
    turn(K, end, (1.8, -0.07, 0.9), -Z, 16)


@part
def bollard(K, h=1.15, m="yellow", bands="label"):
    """Filled steel post of 0.2 m with a rounded top and two reflecting bands."""
    K.mat(m)
    turn(K, [(0, 0.1), (h - 0.06, 0.1), (h - 0.025, 0.085), (h - 0.005, 0.05), (h, 0.002)], n=22, d=Z)
    K.mat(bands)
    for z in (h * 0.62, h * 0.82):
        turn(K, [(z, 0.1015), (z + 0.045, 0.1015)], n=22, d=Z)
    K.mat("conc")
    turn(K, [(0, 0.17), (0.02, 0.16), (0.022, 0.1)], n=20, d=Z)


@part
def silencer(K, m="white"):
    """Finned silencer on a dark pipe, 2.65 m high, with a foot flange, a cap ring and a drain."""
    K.mat("dark")
    turn(K, [(0.0, 0.26), (0.03, 0.26), (0.032, 0.16), (1.95, 0.16)], n=20, d=Z)
    sub(K, joint, (0, 0, 1.2), Z, X, 1.6, bolts=12)
    K.mat(m)
    turn(K, [(1.9, 0.16), (2.0, 0.27), (2.5, 0.27), (2.6, 0.2), (2.6, 0.16), (2.5, 0.15)], n=26, d=Z)
    for i in range(16):
        a = 2 * math.pi * i / 16
        o = V(math.cos(a), math.sin(a), 0)
        K.beam(Z * 2.02 + o * 0.29, Z * 2.5 + o * 0.29, 0.012, 0.09, up=o)
    for z in (2.04, 2.46):
        parts.torus(K, (0, 0, z), Z, 0.335, 0.011, 26, 6)
    K.mat("zinc")
    for i in range(8):
        a = 2 * math.pi * i / 8
        hexnut(K, (0.21 * math.cos(a), 0.21 * math.sin(a), 0.03), Z, 0.03, 0.8)
    sub(K, parts.lever_valve, (0.2, 0, 0.4), X, Z)


@part
def fin_tube(K, length=3.6, r=0.045, w=0.1):
    """Star-shaped tube of an air-heated exchanger, along x: eight thin fins."""
    K.mat("fins").tube((0, 0, 0), (length, 0, 0), r, 12)
    for i in range(8):
        a = math.pi * i / 4
        o, s = V(0, math.cos(a), math.sin(a)), V(0, -math.sin(a), math.cos(a))
        q = [o * r * 0.9 - s * 0.004, o * w - s * 0.002, o * w + s * 0.002, o * r * 0.9 + s * 0.004]
        ends = [X * e + p for e in (0.06, length - 0.14) for p in q]
        K.add(ends, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (0, 1, 2, 3), (4, 5, 6, 7)])


@part
def tube_bend(K, pitch=0.29, r=0.045):
    """Return bend between two tubes of a bundle, pitch apart along y; the tubes end at x = 0."""
    K.mat("alu")
    bend = min(0.13, pitch * 0.45)
    bent(K, [(-0.03, 0, 0), (0.16, 0, 0), (0.16, pitch, 0), (-0.03, pitch, 0)], r, bend, 12, 5)
    for y in (0, pitch):
        bead(K, (0, y, 0), X, r, 12, 0.008)


@part
def low_bent(K, w=3.2, h=3.18):
    """Portal of the low pipe rack: posts of square tube with foot plates and ribs, beam with end plates at
    z = h, stub above it with a cap; x along the beam from 0 to w."""
    for x, s in ((0, 1), (w, -1)):
        K.mat("black").beam((x, 0, 0), (x, 0, h + 0.45), 0.22, 0.22)
        rbox(K, (x, 0, h + 0.456), (0.24, 0.24, 0.012), 0.002)
        rbox(K, (x, 0, 0.014), (0.5, 0.5, 0.028), 0.004)
        for i in (-1, 1):
            for u, v in ((X, Y), (Y, X)):
                c = V(x, 0, 0.028) + u * i * 0.11
                outline(K, [c, c + u * i * 0.12, c + Z * 0.21], v, 0.014)
        K.mat("zinc")
        for i in (-1, 1):
            for j in (-1, 1):
                hexnut(K, (x + i * 0.19, j * 0.19, 0.028), Z, 0.036, 0.9)
        seat(K, (x + s * 0.11, 0, h - 0.12), (s, 0, 0), 0.16, 0.24)
        for i in (-1, 1):
            seat(K, (x, i * 0.11, h - 0.12), (0, i, 0), 0.16, 0.24)
        c = V(x + s * 0.11, 0, h - 0.24)
        K.mat("black")
        outline(K, [c, c + X * s * 0.22, c - Z * 0.22], Y, 0.014)
    K.mat("black").ibeam((0.1, 0, h - 0.12), (w - 0.1, 0, h - 0.12), 0.16, 0.24)


@part
def road_trestle(K, w=1.55, gap=2.0, tall=8.7, short=7.8):
    """Trestle of the road rack: two frames of square tube, `gap` apart along x, posts at y = -w and w. Thick
    posts on layered brown pads with a bolted step at mid height, slanting legs that meet between the frames, ties
    near the ground, cross beams at the heights of the pipes, yellow bands, two signal lamps on a conduit."""
    beams = ((3.92, 0.3, 0.2), (4.7, 0.2, 0.16), (5.28, 0.24, 0.2), (7.48, 0.28, 0.2))
    step = 3.55
    plates = ((0.018, 0.6), (0.168, 0.56), (step - 0.019, 0.44), (step + 0.019, 0.44))
    for y, out, top in ((-w, -1, short), (w, 1, tall)):
        for x in (0, gap):
            K.mat("black").beam((x, y, 0.15), (x, y, step), 0.25, 0.25)
            K.beam((x, y, step), (x, y, top), 0.2, 0.2)
            rbox(K, (x, y, top + 0.008), (0.24, 0.24, 0.016), 0.003)
            for z, a in plates:
                rbox(K, (x, y, z), (a, a, 0.036), 0.004)
            for i in (-1, 1):
                for u, v in ((X, Y), (Y, X)):
                    c = V(x, y, 0.186) + u * i * 0.125
                    outline(K, [c, c + u * i * 0.13, c + Z * 0.25], v, 0.018)
            K.mat("laminate")  # pad of pressed layers between two plates
            for i in range(4):
                a = 0.55 - 0.006 * (i % 2)
                rbox(K, (x, y, 0.05 + 0.0285 * i), (a, a, 0.027), 0.002)
            K.mat("zinc")
            for i in (-1, 1):
                for j in (-1, 1):
                    hexnut(K, (x + i * 0.23, y + j * 0.23, 0.186), Z, 0.044, 1.2)
                    for s in (-1, 1):
                        hexnut(K, (x + i * 0.175, y + j * 0.175, step + s * 0.037), Z * s, 0.036, 0.5)
            K.mat("yellow")
            for s, o, u in ((-1, X, Y), (1, X, Y), (out, Y, X)):
                plate(K, V(x, y, 1.25) + o * s * 0.126, u * 0.124, Z * 0.32, o * s, 0.002)
            K.mat("label")
            for i in range(6):  # bars where the rack carries lettering
                size = 0.05 if i != 2 else 0.01
                plate(K, (x, y + out * 0.127, 2.0 + 0.2 * i), X * 0.055, Z * size, Y * out, 0.002)
        braced(K, (0.05, y, 0.45), (gap / 2, y, 3.72), 0.14, 0.36)
        braced(K, (gap - 0.05, y, 0.45), (gap / 2, y, 3.72), 0.14, 0.36)
        for z in (3.9, 4.7, 6.15, 7.45):
            K.mat("black").beam((0, y, z), (gap, y, z), 0.13, 0.18)
            for x, s in ((0.1, 1), (gap - 0.1, -1)):
                seat(K, (x, y, z), (s, 0, 0), 0.11, 0.14)
    for x in (0, gap):
        K.mat("black").beam((x, -w, 0.75), (x, w, 0.75), 0.11, 0.11)
        for z, h, b in beams:
            K.mat("black").ibeam((x, -w, z), (x, w, z), b, h)
            for s in (-1, 1):
                seat(K, (x, s * (w - 0.1), z), (0, -s, 0), b, h - 0.04)
        K.mat("black").beam((x, -w, 6.18), (x, -0.7, 6.18), 0.14, 0.14)
        outline(K, [(x, -w + 0.1, 6.11), (x, -w + 0.4, 6.11), (x, -w + 0.1, 5.8)], X, 0.014)
    # conduit up one post with two lamps, box, earth strap
    y = w + 0.155
    K.mat("steel").tube((-0.05, y, 0.05), (-0.05, y, 3.4), 0.02, 8)
    for z in np.arange(0.5, 3.3, 0.9):
        rbox(K, (-0.05, y - 0.012, z), (0.1, 0.05, 0.03), 0.003)
    for z, c in ((2.55, "red"), (3.1, "lampG")):
        K.mat("alu")
        turn(K, [(0, 0.03), (0.04, 0.03), (0.045, 0.05), (0.07, 0.05)], (-0.05, y, z), Y, 14)
        K.mat(c)
        turn(K, [(0.07, 0.042), (0.12, 0.04), (0.145, 0.025), (0.15, 0.002)], (-0.05, y, z), Y, 14)
    sub(K, parts.junction_box, (gap, w + 0.125, 1.8), Y, k=0.6, m="grey", glands=2)
    K.mat("earthstrap").beam((gap + 0.08, w + 0.13, 0.2), (gap + 0.08, w + 0.13, 0.8), 0.04, 0.005, up=Y)


@part
def head_set(K, axis=5.4, m="tubing"):
    """Thin pipes out of the lower half of a tank's north head (tip at y = 0, middle of the tank at z = axis, on
    the ground at z = 0), down into a low black frame with four headers, hand valves and small drives."""
    end = 1.1
    for i in range(8):
        u = -1.75 + 0.5 * i
        h = axis - math.sqrt(max(2.75**2 - u * u, 0.5)) + 0.35
        y = end + 0.06 * (i % 3)
        K.mat(m)
        piped(K, [(u, -0.6, h), (u, y, h), (u, y, 1.3)], 0.06, 0.24, 14, 6)
        turn(K, [(-0.03, 0.1), (0.0, 0.1), (0.03, 0.07), (0.05, 0.06)], (u, 0, h), Y, 16)
        sub(K, joint, (u, 0.42, h), Y, Z, 0.6)
        if i % 2:
            sub(K, joint, (u, y, h - 0.75), Z, X, 0.6)
        else:
            sub(K, small_gate, (u, y, h - 0.75), Z, Y, 0.6)
    sub(K, pod_frame, (-2.26, end - 0.41, 0), a=4.52, b=1.97, h=1.9, w=0.12)
    for y, z, r in ((0, 1.25, 0.13), (0.55, 1.0, 0.18), (1.1, 1.3, 0.13), (0.5, 0.55, 0.15)):
        K.mat("weathered").tube((-2.2, end + y, z), (2.2, end + y, z), r, 20)
        for s in (-1, 1):
            sub(K, cap, (s * 2.24, end + y, z), (s, 0, 0), Z, r / 0.25, m="flangegrey", bolts=12)
        for x in (-1.15, 1.0):
            sub(K, joint, (x, end + y, z), X, Z, r / 0.1)
        for x in (-2.0, 0.12):
            K.mat("black").beam((x, end + y, 0.0), (x, end + y, z - r), 0.07, 0.07)
    for i in range(7):
        u = -1.8 + 0.6 * i
        K.mat("tubing")
        path = [(u, end + 0.1, 1.3), (u, end + 0.3, 1.52), (u, end + 0.95, 1.52), (u, end + 1.1, 1.38)]
        piped(K, path, 0.04, 0.08, 14, 5)
        if i % 2:
            capped(K, (u, end + 0.62, 1.52), Y, 0.04, "orange", k=0.45)
        else:
            sub(K, small_gate, (u, end + 0.62, 1.52), Y, Z, 0.4)


@part
def tank_end(K, low=0.88, lower=4.58, h=1.75):
    """Two bare lines from the rack down to the foot of a storage tank with their valves, the frame round them and
    a vent post. Origin on the slab under the tank's middle line, y = 0 at the lines' upright parts."""
    for off, r in ((0.95, 0.11), (-0.85, 0.14)):
        K.mat("weathered")
        piped(K, [(off, 6.0, lower), (off, 0, lower), (off, 0, low), (off, 0.85, low)], r, 0.32, 20, 8)
        sub(K, joint, (off, 2.1, lower), Y, Z, r / 0.1)
        sub(K, joint, (off, 0, 2.3), Z, X, r / 0.1)
        capped(K, (off, 0.42, low), Y, r, "orange" if r < 0.12 else "driveRed", k=0.75)
        sub(K, cap, (off, 0.92, low), Y, Z, r / 0.25, m="flangegrey", bolts=12)
        K.mat("tubing")
        turn(K, [(r - 0.01, 0.03), (r + 0.06, 0.024), (r + 0.1, 0.02)], (off, 0, 1.5), -Y, 12)
        sub(K, parts.lever_valve, (off, -r - 0.15, 1.5), -Y, Z)
        sub(K, parts.gauge, (off, -r - 0.2, 1.51), -Y)
        goal_post(K, 0.75, off - 0.25, off + 0.25, low - r, 0, 0.09)
        sub(K, parts.u_bolt, (off, 0.75, low), Y, k=r / 0.1)
    sub(K, pod_frame, (-1.6, -0.55, 0), a=3.2, b=1.85, h=h, w=0.1)
    # vent post beside the head, held by a bracket
    x, y = -2.15, -0.8
    K.mat("flangegrey").tube((x, y, 0.02), (x, y, 6.95), 0.09, 16)
    rbox(K, (x, y, 0.012), (0.4, 0.4, 0.024), 0.004)
    turn(K, [(6.9, 0.09), (7.0, 0.17), (7.32, 0.17), (7.4, 0.1), (7.4, 0.02)], (x, y, 0), Z, 18)
    for z in (2.4, 4.7):
        bead(K, (x, y, z), Z, 0.09, 16)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            hexnut(K, (x + i * 0.15, y + j * 0.15, 0.024), Z, 0.03, 0.8)
    K.mat("black").beam((x, y, 3.05), (-1.55, -0.5, h - 0.02), 0.06, 0.06)
    parts.torus(K, (x, y, 3.05), Z, 0.1, 0.012, 18, 6)


@part
def tall_post(K, h=5.4, w=0.2, pad=False):
    """Free post of square tube with foot plate, ribs, a bolted joint at mid height and a cap; pad = it stands on
    pressed brown layers between two plates."""
    z = 0.15 if pad else 0.0
    K.mat("black").beam((0, 0, z), (0, 0, h), w, w)
    rbox(K, (0, 0, h + 0.006), (w + 0.03, w + 0.03, 0.012), 0.002)
    a = w + 0.3
    if pad:
        rbox(K, (0, 0, 0.018), (a + 0.04, a + 0.04, 0.036), 0.004)
        K.mat("laminate")
        for i in range(4):
            rbox(K, (0, 0, 0.05 + 0.0285 * i), (a - 0.006 * (i % 2), a - 0.006 * (i % 2), 0.027), 0.002)
    K.mat("black")
    rbox(K, (0, 0, z + 0.016), (a, a, 0.032), 0.004)
    for i in (-1, 1):
        for u, v in ((X, Y), (Y, X)):
            c = Z * (z + 0.032) + u * i * w / 2
            outline(K, [c, c + u * i * 0.13, c + Z * 0.24], v, 0.016)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            hexnut(K, (i * (a / 2 - 0.06), j * (a / 2 - 0.06), z + 0.032), Z, 0.042, 1.0)
    if h > 3.5:
        sub(K, post_splice, (0, 0, h * 0.5), w=w)


@part
def splayed_post(K, h=4.0):
    """Single post under the lowest pipe of the road rack: four slanting plates at its foot, cross head."""
    K.mat("black").beam((0, 0, 0.03), (0, 0, h - 0.1), 0.2, 0.2)
    rbox(K, (0, 0, 0.018), (0.95, 0.8, 0.036), 0.005)
    for a, b, up in ((0.38, 0, Y), (-0.38, 0, Y), (0, 0.32, X), (0, -0.32, X)):
        p = V(a, b, 0.036)
        o = unit(V(a, b, 0)) * 0.1
        outline(
            K, [p, V(0, 0, 0.036) + o, V(0, 0, 1.15) + o, V(0, 0, 1.0) + o * 1.4, p + Z * 0.08], up, 0.025
        )
    K.beam((0, -0.3, h - 0.05), (0, 0.3, h - 0.05), 0.16, 0.1)
    for s in (-1, 1):
        outline(K, [(0, s * 0.1, h - 0.1), (0, s * 0.27, h - 0.1), (0, s * 0.1, h - 0.3)], X, 0.014)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            hexnut(K, (i * 0.38, j * 0.31, 0.036), Z, 0.044, 0.9)


@part
def wall_post(K, h=1.2):
    """Channel post bolted to the face of the yard wall (the plane y = 0, wall behind it): x along the wall, foot
    at z = 0, with two brackets for pipes that run 0.17 m in front of the face."""
    K.mat("black")
    for s in (-1, 1):
        K.beam((s * 0.05, 0.04, 0.01), (s * 0.05, 0.04, h), 0.05, 0.08)
    rbox(K, (0, 0.006, h / 2), (0.24, 0.012, h - 0.02), 0.002)
    for z in (0.62, 0.86):
        rbox(K, (0, 0.13, z - 0.062), (0.09, 0.16, 0.02), 0.002)
        outline(K, [(0, 0.08, z - 0.072), (0, 0.2, z - 0.072), (0, 0.08, z - 0.18)], X, 0.01)
    K.mat("zinc")
    for z in (0.12, h - 0.12):
        for s in (-1, 1):
            hexnut(K, (s * 0.098, 0.012, z), Y, 0.026, 0.8)
    for z in (0.62, 0.86):
        sub(K, parts.u_bolt, (0, 0.17, z), X, k=0.5)


@part
def bracket_post(K, h=2.7, low=2.2):
    """Post between two pipes that run along x: the upper rests on its head 0.225 m in front of it (-y) at z = h,
    the lower one 0.225 m behind it at z = low; U-bolts over both."""
    K.mat("black").beam((0, 0, 0), (0, 0, h), 0.12, 0.12)
    rbox(K, (0, 0, 0.01), (0.3, 0.3, 0.02), 0.003)
    for z, s in ((h, -1), (low, 1)):
        K.beam((0, -s * 0.06, z - 0.05), (0, s * 0.42, z - 0.05), 0.1, 0.1)
        outline(K, [(0, s * 0.06, z - 0.1), (0, s * 0.3, z - 0.1), (0, s * 0.06, z - 0.34)], X, 0.012)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            hexnut(K, (i * 0.11, j * 0.11, 0.02), Z, 0.028, 0.8)
    sub(K, parts.u_bolt, (0, -0.225, h + 0.16), X, k=1.6)
    sub(K, parts.u_bolt, (0, 0.225, low + 0.11), X, k=1.1)


@part
def pot(K, r=0.4, h=1.3):
    """Insulated upright pot of a valve skid: dark jacket with laps and bands, dished ends, three feet, bare
    necks with flanges at top and side, relief valve, level gauge."""
    z0 = 0.42
    K.mat("jacket")
    dish = [(z0 - 0.17, 0.002), (z0 - 0.15, r * 0.4), (z0 - 0.08, r * 0.8), (z0, r)]
    lap = [
        (z0 + h / 2 - 0.02, r),
        (z0 + h / 2 - 0.018, r + 0.006),
        (z0 + h / 2 + 0.03, r + 0.006),
        (z0 + h / 2 + 0.032, r),
    ]
    top = [(z0 + h, r), (z0 + h + 0.08, r * 0.8), (z0 + h + 0.15, r * 0.4), (z0 + h + 0.16, 0.1)]
    turn(K, [*dish, *lap, *top], n=30, d=Z)
    K.mat("tubing")
    for z in (z0 + 0.12, z0 + h - 0.12):
        band(K, (0, 0, z), Z, r + 0.002, 0.014, 0.004, 30)
    for a in (30, 150, 270):
        q = around(a, r - 0.04, 0)
        K.mat("black").beam((q[0], q[1], 0), (q[0], q[1], z0 + 0.1), 0.07, 0.07)
        rbox(K, (q[0], q[1], 0.008), (0.17, 0.17, 0.016), 0.003)
    K.mat("weathered").tube((0, 0, z0 + h + 0.1), (0, 0, z0 + h + 0.34), 0.07, 16)
    sub(K, cap, (0, 0, z0 + h + 0.36), Z, X, 0.28)
    K.tube((0, -r + 0.05, z0 + 0.3), (0, -r - 0.2, z0 + 0.3), 0.06, 16)
    sub(K, cap, (0, -r - 0.22, z0 + 0.3), -Y, Z, 0.24)
    sub(K, parts.level_gauge, (0.0, r + 0.1, z0 + 0.25), Y, h=0.7)
    K.mat("label")
    plate(K, (0, -r - 0.004, z0 + h * 0.75), X * 0.08, Z * 0.05, -Y, 0.003)


@part
def vent_post(K, h=7.3):
    """Tall vent pipe with a foot plate, weld seams, a drain and a wider head."""
    K.mat("flangegrey").tube((0, 0, 0.02), (0, 0, h - 0.4), 0.11, 18)
    rbox(K, (0, 0, 0.014), (0.45, 0.45, 0.028), 0.004)
    turn(K, [(h - 0.45, 0.11), (h - 0.36, 0.17), (h - 0.07, 0.17), (h, 0.1), (h, 0.02)], n=20, d=Z)
    for z in (h * 0.32, h * 0.64):
        bead(K, (0, 0, z), Z, 0.11, 18)
    for i in (-1, 1):
        for u, v in ((X, Y), (Y, X)):
            c = Z * 0.028 + u * i * 0.108
            outline(K, [c, c + u * i * 0.1, c + Z * 0.2], v, 0.012)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            hexnut(K, (i * 0.17, j * 0.17, 0.028), Z, 0.034, 0.9)
    sub(K, parts.lever_valve, (0.16, 0, 0.6), X, Z)
