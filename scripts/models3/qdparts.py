"""Ground-side quick disconnects and hold-down clamps of the Pad 2 launch mount, as parts (see parts.py).

Read by eye from photos of April to July 2026, with the carriages outside their hoods and connected to a booster:
the pale carriage with its windowed side plates, pivot block, S-bent tubes, slotted arms and orange hoses, the
flanged black lines under it; the sloping shield above; the square posts, the cross beam and the flip-up cover
with its red seals; the outline and size of the coupling plate; disc, lever and arm behind the side door.
The port layout (one large, two small, three claws) is taken from the booster's half.
GUESSED: the ground plate's own face and back (it was wrapped up), most lines and valves between the side
plates, the slide, the drives and everything at the back of the hood.

The parts of one disconnect share a frame: x = distance behind the mating face, away from the booster;
y = across; z = height above the axis of the large coupling."""

import math

import numpy as np
from mathutils.geometry import tessellate_polygon

import materials
import parts
from kit import COL, V, unit
from parts import X, Y, Z, bent, cable, fitting, nut, part, plate, rbox, screws, torus, turn

COL.update(
    {
        "qdPlate": (0.63, 0.59, 0.54),  # bare armour plate, taupe
        "qdLag": (0.70, 0.71, 0.72),  # bright sheet metal over insulation
        "qdPad": (0.40, 0.41, 0.41),  # quilted insulation covers
        "qdRed": (0.33, 0.06, 0.06),  # dark red paint
        "clampL": (0.76, 0.765, 0.755),  # light grey paint of the clamps
        "qdBlue": (0.10, 0.22, 0.48),  # blue hoses
        "qdPlateD": (0.40, 0.36, 0.32),  # the same where heat and soot have darkened it
        "qdAlu": (0.78, 0.79, 0.80),  # machined plates and couplings
        "qdBraid": (0.66, 0.66, 0.64),  # stainless braid and corrugated hose
        "qdBrass": (0.68, 0.53, 0.25),  # brass and yellow passivated fittings
        "qdChrome": (0.84, 0.85, 0.87),  # piston rods, guide pins, rails
        "qdBoot": (0.72, 0.70, 0.65),  # glass cloth of the purge boot and of covers
        "qdSeal": (0.52, 0.19, 0.11),  # silicone seals and fire sleeves, orange-brown
        "qdPanel": (0.62, 0.68, 0.68),  # carriage side plates, pale grey-green paint
        "qdShield": (0.73, 0.71, 0.73),  # shield, light grey paint
        "qdCast": (0.77, 0.76, 0.72),  # cast arms and blocks
        "qdFoil": (0.70, 0.69, 0.66),  # foil wrapped over cold lines
    }
)
materials.SURF.update(
    {
        "qdLag": materials.surf(0.24, 0.6, (0.05, 0.05, 0.05), 0.08, metal=0.9),
        "qdPlate": materials.surf(
            0.62, 1.6, (0.12, 0.12, 0.13), 0.10, metal=0.15, streak=0.22, part=(0.09, 0.03)
        ),
        "qdPlateD": materials.surf(0.75, 1.0, (0.22, 0.20, 0.18), 0.08, streak=0.22, part=(0.10, 0.04)),
        "qdAlu": materials.surf(0.34, 0.8, (0.05, 0.05, 0.05), 0.08, metal=0.75, part=(0.05, 0.01)),
        "qdBraid": materials.surf(0.42, 0.5, (0.06, 0.06, 0.06), 0.08, metal=0.7, part=(0.06, 0.01)),
        "qdBrass": materials.surf(0.35, 0.6, (0.08, 0.08, 0.06), 0.08, metal=0.7, part=(0.12, 0.03)),
        "qdChrome": materials.surf(0.14, 1.0, (0.02, 0.02, 0.02), 0.03, metal=1.0, part=(0.02, 0.0)),
        "qdBoot": materials.surf(0.85, 0.6, (0.08, 0.08, 0.08), 0.05, part=(0.04, 0.02)),
        "qdSeal": materials.surf(0.65, 1.0, (0.10, 0.10, 0.10), 0.05, part=(0.05, 0.0)),
        "qdPanel": materials.surf(0.45, 1.8, (0.05, 0.05, 0.05), 0.05, streak=0.06, part=(0.03, 0.0)),
        "qdShield": materials.surf(0.5, 1.8, (0.06, 0.06, 0.06), 0.06, streak=0.08, part=(0.03, 0.0)),
        "qdCast": materials.surf(0.5, 1.0, (0.06, 0.06, 0.05), 0.06, metal=0.3, part=(0.04, 0.01)),
        "qdFoil": materials.surf(0.25, 0.3, (0.16, 0.16, 0.15), 0.10, metal=0.85, part=(0.05, 0.0)),
    }
)


def inside(K, build, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0, **look):
    """Draws a part into the part being drawn; arguments as for Kit.place."""
    x = unit(V(*x))
    z = V(*z) - x * (V(*z) @ x)
    z = unit(z) if np.linalg.norm(z) > 0.02 else K._fr(V(0, 0, 0), x)[2]
    M, T = np.eye(4), K.T
    M[:3, :3] = np.array([x, np.cross(z, x), z]).T * k
    M[:3, 3] = at
    K.T = T @ M
    build.draw(K, **look)
    K.T = T


# ---- strokes


def rounded(pts, r, n=5):
    """2D outline with its corners rounded to radius r (one value or one per corner)."""
    P = [V(*p) for p in pts]
    rs = r if hasattr(r, "__len__") else [r] * len(P)
    out = []
    for i, b in enumerate(P):
        a, c = P[i - 1], P[(i + 1) % len(P)]
        u, w = unit(a - b), unit(c - b)
        half = math.acos(max(-1.0, min(1.0, float(u @ w)))) / 2
        cut = min(rs[i] / math.tan(half), 0.48 * np.linalg.norm(a - b), 0.48 * np.linalg.norm(c - b))
        if cut < 1e-4:
            out.append(tuple(b))
            continue
        rad = cut * math.tan(half)
        m = b + unit(u + w) * rad / math.sin(half)
        t0, t1 = b + u * cut - m, b + w * cut - m
        a0, a1 = math.atan2(t0[1], t0[0]), math.atan2(t1[1], t1[0])
        d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        out += [tuple(m + rad * V(math.cos(a0 + d * k / n), math.sin(a0 + d * k / n))) for k in range(n + 1)]
    return out


def ring2(c, r, n=16):
    return [
        (c[0] + r * math.cos(2 * math.pi * i / n), c[1] + r * math.sin(2 * math.pi * i / n)) for i in range(n)
    ]


def slot2(c, w, h, r=None, n=4):
    """Rounded rectangle w x h about c."""
    a, b = w / 2, h / 2
    q = [(c[0] + i * a, c[1] + j * b) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return rounded(q, r or min(a, b) * 0.98, n)


def punched(K, outline, holes, o, u, v, t):
    """Flat plate with holes: outlines in the plane of u and v from o, thickness t along u x v."""
    o, u, v = V(*o), unit(V(*u)), unit(V(*v))
    d = np.cross(u, v) * t
    loops = [list(outline), *[list(h) for h in holes]]
    flat = [p for q in loops for p in q]
    tri = tessellate_polygon([[(*p, 0.0) for p in q] for q in loops])
    n = len(flat)
    P = [o + u * p[0] + v * p[1] for p in flat]
    f = [tuple(q) for q in tri] + [tuple(i + n for i in q) for q in tri]
    k = 0
    for q in loops:
        m = len(q)
        f += [(k + i, k + (i + 1) % m, k + (i + 1) % m + n, k + i + n) for i in range(m)]
        k += m
    K.add(P + [p + d for p in P], f)


def curve(pts, bend, step):
    """Points at even distances along a polyline with rounded corners, both ends kept."""
    P = [V(*p) for p in pts]
    q = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, w = unit(b - a), unit(c - b)
        ang = math.acos(max(-1.0, min(1.0, float(u @ w))))
        if ang < 0.02:
            continue
        half = math.tan(ang / 2)
        cut = min(bend * half, 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b))
        side = unit(w - u * (u @ w))
        for i in range(13):
            t = ang * i / 12
            q.append(b - u * cut + (u * math.sin(t) + side * (1 - math.cos(t))) * cut / half)
    q.append(P[-1])
    q = np.array(q)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0, L[-1], max(2, round(L[-1] / step)) + 1)
    return np.array([np.interp(s, L, q[:, i]) for i in range(3)]).T


def frames(q):
    """Two unit normals at each point of a curve, without twist."""
    a, A, B = None, [], []
    for i in range(len(q)):
        t = unit(q[min(i + 1, len(q) - 1)] - q[max(i - 1, 0)])
        if a is None:
            a = np.cross(t, Z if abs(t[2]) < 0.9 else X)
        a = unit(a - t * (a @ t))
        A.append(a)
        B.append(np.cross(t, a))
    return np.array(A), np.array(B)


def sweep(K, q, r, n=20):
    """Tube along the points q; r = one radius or one per point."""
    A, B = frames(q)
    r = np.broadcast_to(r, (len(q),))
    w = np.linspace(0, 2 * math.pi, n, False)
    v = [p + (a * math.cos(t) + b * math.sin(t)) * e for p, a, b, e in zip(q, A, B, r) for t in w]
    m = len(q)
    f = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(m - 1)
        for i in range(n)
    ]
    K.add(v, [*f, tuple(range(n)), tuple((m - 1) * n + i for i in range(n))])


def corrugated(K, pts, r, bend, pitch=0.036, depth=0.1, n=20):
    """Corrugated metal hose; depth = height of a fold as a share of r."""
    q = curve(pts, bend, pitch / 3)
    K.mat("qdBraid")
    sweep(K, q, r * np.resize(np.array([1.0, 1.0, 1 - depth]), len(q)), n)


def braided(K, pts, r, bend, strands=11, n=14, m="qdBraid"):
    """Hose in a wire braid: dark core and two sets of flat strands wound against each other."""
    q = curve(pts, bend, r * 0.5)
    A, B = frames(q)
    K.mat("steelD")
    sweep(K, q, r * 0.95, n)
    K.mat(m)
    s = np.arange(len(q)) * 0.5 / 1.15  # turning angle at each point
    half = 0.45 * math.pi / strands
    v, f = [], []
    for sg in (-1, 1):
        for i in range(strands):
            c = 2 * math.pi * i / strands + sg * s
            k, j = len(v), len(q)
            for e in (-half, half):
                v += list(q + (A * np.cos(c + e)[:, None] + B * np.sin(c + e)[:, None]) * r)
            f += [(k + a, k + a + 1, k + j + a + 1, k + j + a) for a in range(j - 1)]
    K.add(v, f)


def sleeved(K, pts, r, bend, m="qdSeal", n=12):
    """Hose or cable in a fire sleeve: slightly uneven, with a clip at each end."""
    q = curve(pts, bend, max(1.4 * r, 0.03))
    rg = np.random.default_rng(len(q))
    K.mat(m)
    sweep(K, q, r * rg.uniform(0.95, 1.07, len(q)), n)
    K.mat("zinc")
    for e in (0, -1):
        d = unit(q[1] - q[0]) if e == 0 else unit(q[-1] - q[-2])
        turn(K, [(-0.4 * r, 1.12 * r), (0.4 * r, 1.12 * r)], q[e] + d * (r if e == 0 else -r), d, n)


def foiled(K, pts, r, bend, n=16):
    """Line wrapped in crumpled foil, held by tape every 0.3 m."""
    q = curve(pts, bend, 0.022)
    A, B = frames(q)
    rg = np.random.default_rng(len(q))
    w = np.linspace(0, 2 * math.pi, n, False)
    e = r * (1 + 0.05 * rg.normal(0, 1, (len(q), n)))
    v = (
        q[:, None]
        + (A[:, None] * np.cos(w)[None, :, None] + B[:, None] * np.sin(w)[None, :, None]) * e[..., None]
    )
    f = [
        (j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i)
        for j in range(len(q) - 1)
        for i in range(n)
    ]
    K.mat("qdFoil").add(v.reshape(-1, 3), f)
    K.mat("castG")
    for j in range(3, len(q) - 2, 14):
        turn(K, [(-0.012, r * 1.1), (0.012, r * 1.1)], q[j], unit(q[j + 1] - q[j - 1]), n)


def coil(K, p, q, R, r, turns, m="castG"):
    """Coil spring from p to q round their axis."""
    p, q = V(*p), V(*q)
    t, a, b = K._fr(p, q)
    k = np.linspace(0, 1, turns * 12 + 1)
    w = k * turns * 2 * math.pi
    c = p + np.outer(k, q - p) + R * (np.outer(np.cos(w), a) + np.outer(np.sin(w), b))
    K.mat(m)
    sweep(K, c, r, 7)


def clips(K, x, spots, out, w=0.025, m="castG"):
    """Tube clip across several tubes that run along x: spots = [(y, z)] of the tubes; out = side it is on."""
    K.mat(m)
    P = [V(x, *s) for s in spots]
    c, d = (P[0] + P[-1]) / 2, P[-1] - P[0]
    L = np.linalg.norm(d) + 0.05
    u = unit(d) if np.linalg.norm(d) > 1e-6 else Z
    K.beam(c - u * L / 2 + V(*out) * 0.006, c + u * L / 2 + V(*out) * 0.006, w, 0.012, up=out)
    K.mat("zinc")
    for e in (-1, 1):
        nut(K, c + u * e * (L / 2 - 0.011) + V(*out) * 0.012, out, 0.012, 0.3)


def ferrule(K, p, d, r, m="qdAlu"):
    """End of a hose at p, d = away from the hose: crimped sleeve and collar."""
    K.mat(m)
    turn(K, [(-1.6 * r, 1.02 * r), (-1.5 * r, 1.2 * r), (-0.9 * r, 1.2 * r), (-0.85 * r, 1.12 * r)], p, d, 18)
    turn(K, [(-0.85 * r, 1.22 * r), (-0.25 * r, 1.22 * r), (-0.2 * r, 1.12 * r), (0, 1.1 * r)], p, d, 18)


def flexible(K, pts, r, bend, kind="braided", end="flange"):
    """Hose with its two end fittings. end: flange (a bolted ring) or nut."""
    P = [V(*p) for p in pts]
    a, b = unit(P[0] - P[1]), unit(P[-1] - P[-2])
    (corrugated if kind == "corrugated" else braided)(K, pts, r, bend)
    for p, d in ((P[0], a), (P[-1], b)):
        ferrule(K, p + d * r * 0.6, d, r)
        if end == "flange":
            inside(K, parts.flange, p + d * r * 1.1, d, k=r / 0.25, m="qdAlu", bolts=8 if r < 0.12 else 12)
        else:
            K.mat("qdBrass")
            turn(K, [(0.5 * r, 1.45 * r), (2.0 * r, 1.45 * r), (2.2 * r, 1.25 * r)], p, d, 6)


def jacketed(K, pts, r, bend, n=10):
    """Rubber-jacketed pressure hose with crimped sleeves and screwed ends."""
    P = [V(*p) for p in pts]
    K.mat("rubber")
    bent(K, P, r, bend, n, 6)
    for p, q in ((P[0], P[1]), (P[-1], P[-2])):
        d = unit(q - p)
        K.mat("qdAlu")
        turn(
            K, [(0.8 * r, 1.05 * r), (1.0 * r, 1.25 * r), (3.6 * r, 1.25 * r), (3.8 * r, 1.05 * r)], p, d, 12
        )
        K.mat("qdBrass")
        turn(K, [(-0.8 * r, 1.4 * r), (0.8 * r, 1.4 * r)], p, d, 6)


def witness(K, p, d, w):
    """Hexagon bolt with washer and the inspector's orange stroke across head and plate."""
    p, d = V(*p), unit(V(*d))
    K.mat("zinc")
    nut(K, p, d, w, 0.25)
    a = np.cross(d, Z if abs(d[2]) < 0.9 else X)
    K.mat("orange").beam(
        p + a * w * 0.2 + d * w * 0.62, p + a * w * 1.05 + d * w * 0.08, w * 0.12, w * 0.1, up=d
    )


def hoist(K, p, d, r=0.034):
    """Swivel hoist ring on a rusty spot of a plate, with its orange mark."""
    p, d = V(*p), unit(V(*d))
    a = unit(np.cross(d, Y if abs(d[1]) < 0.9 else X))
    K.mat("rust")
    turn(K, [(0, 1.7 * r), (0.003, 1.7 * r)], p, d, 14)
    K.mat("orange")
    turn(K, [(0.003, 0.9 * r), (0.5 * r, 0.9 * r), (0.6 * r, 0.7 * r)], p, d, 14)
    K.mat("zinc")
    turn(K, [(0.6 * r, 0.42 * r), (1.1 * r, 0.42 * r)], p, d, 6)
    torus(K, p + d * r * 1.1 + a * r * 0.5, np.cross(d, a), 0.85 * r, 0.2 * r, 16, 6)


def weld(K, p, d, r, w=0.011):
    """Ring weld round a pipe of radius r."""
    turn(K, [(-w, r), (-w * 0.6, r + w * 0.45), (w * 0.6, r + w * 0.45), (w, r)], p, d, 32)


def clevis(K, p, d, up, w, m="steelD"):
    """Fork at p that points along d with its pin across; w = size of the eye."""
    p, d, up = V(*p), unit(V(*d)), unit(V(*up))
    s = np.cross(d, up)
    K.mat(m)
    q = [(-1.5 * w, -0.62 * w), (0.62 * w, -0.62 * w), (0.62 * w, 0.62 * w), (-1.5 * w, 0.62 * w)]
    for e in (-1, 1):
        punched(
            K, rounded(q, [0, 0.6 * w, 0.6 * w, 0], 6), [], p + s * (e * 0.62 - 0.13) * w, d, up, 0.26 * w
        )
    K.beam(p - d * 1.75 * w, p - d * 1.4 * w, 1.5 * w, 1.24 * w, up=up)
    K.mat("qdChrome").tube(p - s * 0.98 * w, p + s * 0.98 * w, 0.26 * w, 14)
    K.mat("zinc")
    for e in (-1, 1):
        turn(K, [(0.78 * w, 0.42 * w), (0.86 * w, 0.42 * w)], p, s * e, 14)


# ---- joints and drives


@part
def qd_bellows(K, folds=9, m="castG", tied=1):
    """Expansion joint of a pipe of radius R = 0.25, 0.7 m long: folds between two collars. tied = 1: held by
    three tie rods; 0: hinged by a pair of plates with pins on the +-y sides."""
    R = 0.25
    K.mat(m)
    for s in (-1, 1):
        collar = [(0.35, R), (0.335, 1.03 * R), (0.325, 1.03 * R), (0.315, R), (0.24, R), (0.235, 1.06 * R)]
        turn(K, [*collar, (0.205, 1.06 * R), (0.2, R)], d=X * s, n=36)
        turn(K, [(0.243, R), (0.243, 1.42 * R), (0.258, 1.42 * R), (0.258, R)], d=X * s, n=36)
        for i in range(12):  # gussets of the ring
            w = 2 * math.pi * (i + 0.25) / 12
            q = V(0, math.cos(w), math.sin(w))
            c = np.cross(X, q)
            tri = ((0.258, 1.0), (0.258, 1.36), (0.318, 1.02))
            v = [X * s * a + q * R * b + c * e for e in (-0.005, 0.005) for a, b in tri]
            K.add(v, [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)])
    K.mat("qdBraid")
    prof, p = [(-0.205, R)], 0.40 / folds
    fold = ((0.10, 1.01), (0.22, 1.17), (0.36, 1.22), (0.64, 1.22), (0.78, 1.17), (0.90, 1.01))
    for i in range(folds):
        prof += [(-0.2 + p * (i + a), R * b) for a, b in fold]
    turn(K, [*prof, (0.205, R)], n=36)
    if tied:
        for i in range(3):
            w = 2 * math.pi * i / 3 + math.pi / 2
            q = V(0, math.cos(w), math.sin(w)) * R * 1.33
            K.mat("zinc").tube(q - X * 0.31, q + X * 0.31, 0.011, 10)
            for s in (-1, 1):
                nut(K, q + X * s * 0.258, X * s, 0.034, 0)
                nut(K, q + X * s * 0.285, X * s, 0.034, 0.5)
                nut(K, q + X * s * 0.243, -X * s, 0.034, 0)
    else:
        for s in (-1, 1):
            K.mat(m)
            for e in (-1, 1):
                q = [(-0.03, -0.06), (0.25, -0.075), (0.25, 0.075), (-0.03, 0.06)]
                y = s * R * (1.36 if e > 0 else 1.44)
                punched(K, rounded(q, [0.055, 0, 0, 0.055]), [], (0, y - 0.008, 0), X * e, Z, -0.016 * e)
            K.mat("qdChrome").tube((0, s * R * 1.24, 0), (0, s * R * 1.56, 0), 0.0195, 14)
            K.mat("zinc")
            nut(K, (0, s * R * 1.5, 0), Y * s, 0.05, 0)


@part
def qd_cylinder(K, body=0.6, out=0.4, bore=0.05, m="grey"):
    """Hydraulic or air cylinder between two pins: rear pin at the origin, body and rod along x, front pin at
    x = body + out + 3 bore. Ports and tubes on the +z side."""
    b = bore
    x0, x1 = 1.5 * b, 1.5 * b + body
    K.mat("steelD")
    turn(K, [(-0.5 * b, 0.62 * b), (0.5 * b, 0.62 * b)], d=Y, n=18)
    rbox(K, (0.85 * b, 0, 0), (1.3 * b, 0.95 * b, 1.1 * b), 0.12 * b)
    for x in (x0 + 0.4 * b, x1 - 0.4 * b):
        rbox(K, (x, 0, 0), (0.8 * b, 2.5 * b, 2.5 * b), 0.12 * b)
    K.mat(m)
    turn(K, [(x0 + 0.8 * b, 1.05 * b), (x1 - 0.8 * b, 1.05 * b)], n=28)
    K.mat("label")
    plate(K, (x0 + body * 0.5, -1.052 * b, 0), X * 0.9 * b, Z * 0.35 * b, -Y, 0.0015)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            K.tube((x0, i * 0.98 * b, j * 0.98 * b), (x1, i * 0.98 * b, j * 0.98 * b), 0.13 * b, 8)
            for x, d in ((x0, -X), (x1, X)):
                nut(K, (x, i * 0.98 * b, j * 0.98 * b), d, 0.42 * b, 0.4)
    K.mat("steelD")
    turn(K, [(x1, 0.95 * b), (x1 + 0.25 * b, 0.95 * b), (x1 + 0.3 * b, 0.8 * b)], n=24)
    K.mat("qdChrome").tube((x1, 0, 0), (x1 + out + 0.5 * b, 0, 0), 0.52 * b, 20)
    K.mat("steelD")
    e = x1 + out + 1.5 * b
    turn(K, [(x1 + out + 0.1 * b, 0.7 * b), (x1 + out + 0.7 * b, 0.7 * b)], n=6)
    rbox(K, (e - 0.55 * b, 0, 0), (0.8 * b, 0.8 * b, 0.95 * b), 0.1 * b)
    turn(K, [(-0.42 * b, 0.72 * b), (0.42 * b, 0.72 * b)], (e, 0, 0), Y, 20)
    K.mat("qdBrass")
    turn(K, [(-0.5 * b, 0.45 * b), (0.5 * b, 0.45 * b)], (e, 0, 0), Y, 18)
    K.mat("tubing")
    for x in (x0 + 0.4 * b, x1 - 0.4 * b):
        turn(K, [(1.25 * b, 0.36 * b), (1.6 * b, 0.36 * b)], (x, 0, 0), Z, 6)
    r = 0.12 * b
    bent(K, [(x1 - 0.4 * b, 0, 1.5 * b), (x1 - 0.4 * b, 0, 2.1 * b), (x0 + 1.6 * b, 0, 2.1 * b)], r, 3 * r, 8)
    bent(K, [(x0 + 0.4 * b, 0, 1.5 * b), (x0 + 0.4 * b, 0, 2.5 * b), (x0 + 1.6 * b, 0, 2.5 * b)], r, 3 * r, 8)
    rbox(K, (x0 + 2.2 * b, 0, 1.95 * b), (1.4 * b, 0.9 * b, 1.7 * b), 0.08 * b)
    K.mat("rubber")
    rbox(K, (x0 + 2.2 * b, 0.65 * b, 2.0 * b), (0.7 * b, 0.5 * b, 0.7 * b), 0.06 * b)


# ---- the ground plate

PLATE = rounded(
    [(-0.36, -0.47), (0.36, -0.47), (0.56, -0.18), (0.15, 0.52), (-0.15, 0.52), (-0.56, -0.18)], 0.06, 4
)
CLAWS = ((-0.43, -0.17), (0.43, -0.17), (0.0, 0.41))  # y, z
SMALL = ((-0.17, -0.335), (0.17, -0.335))


def grown(outline, g):
    """Outline moved outwards by g (inwards if negative). Drawn counter-clockwise."""
    P = [V(*p) for p in outline]
    out = []
    for i, p in enumerate(P):
        t = unit(P[(i + 1) % len(P)] - P[i - 1])
        out.append(tuple(p + V(t[1], -t[0]) * g))
    return out


def along(outline, step):
    """Points at even distances along a closed outline."""
    P = np.array([*outline, outline[0]])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, L[-1], round(L[-1] / step), False)
    return list(zip(np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])))


def skirt(K, loops):
    """Surface through closed outlines: [(x, outline)], all with the same number of points."""
    n, m = len(loops[0][1]), len(loops)
    v = [(x, *p) for x, q in loops for p in q]
    f = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(m - 1)
        for i in range(n)
    ]
    K.add(v, f)


def coupling(K, y, z, r, bolts):
    """Ground half of a cold coupling with bore r on the plate at (y, z): bolted flange, ribbed barrel, lip
    seal, poppet drive of two small cylinders; ends in a pipe of radius r at x = -0.3 - r / 2."""
    o = V(0, y, z)
    b = -(0.2 + 0.5 * r)
    K.mat("qdAlu")
    prof = [(-0.05, 1.62 * r), (-0.085, 1.62 * r), (-0.09, 1.58 * r), (-0.09, 1.3 * r), (-0.12, 1.24 * r)]
    turn(K, [*prof, (b, 1.24 * r), (b - 0.02, 1.1 * r), (b - 0.1, r)], o, n=40)
    turn(K, [(0.0, 1.3 * r), (0.05, 1.3 * r), (0.07, 1.2 * r), (0.07, 1.02 * r), (0.0, r)], o, n=40)
    for i in range(10):
        w = 2 * math.pi * (i + 0.5) / 10
        q = V(0, math.cos(w), math.sin(w))
        K.beam(o + q * 1.27 * r - X * 0.1, o + q * 1.27 * r + X * (b + 0.015), 0.012, 0.14 * r, up=q)
    K.mat("qdSeal")
    turn(K, [(0.05, 1.32 * r), (0.062, 1.36 * r), (0.074, 1.32 * r)], o, n=40)
    K.mat("zinc")
    for i in range(bolts):
        w = 2 * math.pi * i / bolts
        nut(
            K,
            o + V(-0.088, math.cos(w) * 1.47 * r, math.sin(w) * 1.47 * r),
            -X,
            0.03 if r > 0.12 else 0.022,
            0.5,
        )
    for w in (0.9, math.pi - 0.9):  # poppet drive
        q = V(0, math.cos(w), math.sin(w))
        c = o + q * 1.62 * r
        K.mat("steelD")
        drum = [
            (-0.095, 0.034),
            (-0.11, 0.034),
            (-0.11, 0.028),
            (-0.2, 0.028),
            (-0.2, 0.034),
            (-0.215, 0.034),
        ]
        turn(K, drum, c, n=16)
        K.mat("qdChrome").tube(c - X * 0.215, c - X * 0.29, 0.009, 10)
        K.mat("qdAlu").beam(c - X * 0.285, o + q * r - X * 0.285, 0.03, 0.02, up=X)
        K.mat("qdBrass")
        fitting(K, c - X * 0.13 + q * 0.028, q, 0.006)


@part
def qd_plate(K):
    """The floating plate with its couplings, 1.1 m wide and 1.0 m high; here x points towards the booster."""
    K.mat("qdAlu")
    punched(K, grown(PLATE, 0.03), [], (-0.05, 0, 0), Y, Z, 0.05)
    inner = grown(PLATE, -0.025)
    skirt(K, [(-0.05, PLATE), (-0.16, PLATE), (-0.16, inner), (-0.05, inner)])  # rim
    ribs = (((0.13, 0.36), (0.1, 0.27)), ((0.48, -0.02), (0.29, 0.02)), ((0.29, 0.25), (0.2, 0.18)))
    ribs += (((0.5, -0.27), (0.27, -0.11)), ((0.31, -0.45), (0.24, -0.38)), ((0.0, -0.45), (0.0, -0.28)))
    for a, b in ribs:
        for e in (-1, 1) if a[0] else (1,):
            K.beam((-0.1, e * a[0], a[1]), (-0.1, e * b[0], b[1]), 0.012, 0.1, up=X)
    K.mat("zinc")
    for p in along(grown(PLATE, 0.014), 0.07):
        nut(K, (-0.05, *p), -X, 0.017, 0.4)
    # purge boot round the edge: clamping strip, folds of cloth, rubber lip that lies on the booster's plate
    K.mat("steel")
    skirt(K, [(0.0, grown(PLATE, 0.012)), (0.012, grown(PLATE, 0.012)), (0.012, grown(PLATE, -0.004))])
    K.mat("qdBoot")
    skirt(K, [(0.01 + 0.008 * i, grown(PLATE, 0.026 if i % 2 else 0.002)) for i in range(7)])
    K.mat("rubber")
    lip, back = grown(PLATE, 0.022), grown(PLATE, -0.018)
    skirt(K, [(0.056, lip), (0.066, grown(PLATE, 0.03)), (0.076, lip), (0.076, back), (0.056, back)])
    coupling(K, 0.0, 0.0, 0.17, 18)
    for y, z in SMALL:
        coupling(K, y, z, 0.052, 8)
    # claws: a drive at each corner with its lock indicator, position switch and two air tubes
    for y, z in CLAWS:
        o = V(0, y, z)
        K.mat("steelD")
        prof = [
            (-0.05, 0.085),
            (-0.075, 0.085),
            (-0.08, 0.06),
            (-0.24, 0.056),
            (-0.25, 0.066),
            (-0.285, 0.066),
        ]
        turn(K, [*prof, (-0.29, 0.06)], o, n=28)
        K.mat("qdChrome")
        turn(K, [(0.0, 0.032), (0.09, 0.030), (0.13, 0.014)], o, n=18)
        for i in range(3):  # locking dogs on the pin
            w = 2 * math.pi * i / 3 + math.pi / 2
            q = V(0, math.cos(w), math.sin(w))
            K.beam(o + q * 0.026 + X * 0.04, o + q * 0.034 + X * 0.075, 0.018, 0.014, up=q)
        turn(K, [(-0.29, 0.015), (-0.35, 0.015)], o, n=12)
        K.mat("orange")
        turn(K, [(-0.335, 0.025), (-0.35, 0.025)], o, n=14)
        K.mat("qdBrass")
        turn(K, [(0.0, 0.05), (0.014, 0.05), (0.018, 0.044), (0.018, 0.033)], o, n=24)
        K.mat("zinc")
        screws(K, o - X * 0.075, -X, 0.073, 8, 0.014)
        screws(K, o - X * 0.29, -X, 0.05, 6, 0.012)
        out = unit(V(0, math.copysign(1.0, y), -0.4)) if y else unit(V(0, 0.8, 0.6))
        K.mat("rubber")
        rbox(K, o - X * 0.18 + out * 0.07, (0.06, 0.03, 0.03), 0.005)
        cable(K, o - X * 0.21 + out * 0.07, o + V(-0.45, -0.3 * y, 0.02), 0.04, 0.005)
        K.mat("tubing")
        for i, x in enumerate((-0.11, -0.265)):
            fitting(K, o + X * x + V(0, 0, 0.056), Z, 0.005)
            a = o + V(x, 0, 0.09 + 0.015 * i)
            bent(
                K,
                [o + V(x, 0, 0.07), a, a + V(-0.36 - x, 0, 0), a + V(-0.4 - x, -0.4 * y, -0.05)],
                0.005,
                0.02,
                8,
            )
    # purge ring for the boot: a tube round the rim with nozzles through the plate
    K.mat("tubing")
    ring = [(-0.075, *p) for p in grown(PLATE, -0.05)]
    K.pipe([*ring, ring[0]], 0.007, 8)
    for p in along(grown(PLATE, -0.05), 0.24):
        fitting(K, (-0.05, *p), -X, 0.005)
    # pressure taps, heater boxes, lifting eye, plate
    for y in (-0.1, 0.1):
        o = V(-0.05, y, 0.32)
        fitting(K, o, -X, 0.005)
        bent(K, [o - X * 0.02, o - X * 0.07, o + V(-0.07, 0, -0.12), o + V(-0.42, 0, -0.1)], 0.005, 0.02, 8)
    K.mat("castG")
    for y in (-0.36, 0.36):
        rbox(K, (-0.075, y, 0.06), (0.05, 0.07, 0.05), 0.006)
    K.mat("rubber")
    for y in (-0.36, 0.36):
        cable(K, (-0.1, y, 0.06), (-0.45, 0.8 * y, 0.1), 0.05, 0.007)
    K.mat("label")
    plate(K, (-0.0505, -0.27, 0.29), Y * 0.03, Z * 0.02, -X, 0.002)
    K.mat("zinc")
    torus(K, (-0.1, 0, 0.57), Y, 0.03, 0.009, 20, 8)
    turn(K, [(0.51, 0.018), (0.55, 0.018)], (-0.1, 0, 0), Z, 6)


# ---- carriage

SIDE = 0.68  # outer face of the carriage's side plates
PIVOT = (0.551, -0.26)
REAR = 3.85
CARRIAGE = [
    *((0.45, 0.735), (0.45, -0.332), (0.579, -0.394), (0.652, -0.441), (0.90, -0.446), (0.945, -0.42)),
    *((0.962, -0.36), (0.964, -0.30), (0.993, -0.255), (1.045, -0.237), (1.096, -0.25), (1.448, -0.456)),
    *((REAR, -0.456), (REAR, 0.735)),
]
WINDOWS = (  # centre, size, corner radius
    ((0.74, 0.319), (0.191, 0.466), None),
    ((1.176, 0.223), (0.417, 0.636), 0.125),
    ((1.80, 0.21), (0.56, 0.636), 0.14),
    ((2.32, 0.10), (0.20, 0.44), None),
    ((2.72, 0.46), (0.42, 0.17), None),
    ((2.72, 0.02), (0.24, 0.46), None),
    ((3.30, 0.223), (0.52, 0.60), 0.14),
)


def latch_arm(K, s):
    """Cast arm on the outside of a side plate with its valve block, gauge, handle and the two tubes that feed it."""
    y = s * 0.77
    q = [
        (0.088, 0.03),
        (0.16, -0.09),
        (0.445, -0.012),
        (0.548, -0.004),
        (0.548, 0.13),
        (0.414, 0.138),
        (0.098, 0.088),
    ]
    holes = [
        [(0.140, -0.040), (0.252, -0.018), (0.252, 0.080), (0.140, 0.062)],
        [(0.285, -0.008), (0.405, 0.014), (0.405, 0.104), (0.285, 0.086)],
    ]
    K.mat("qdCast")
    punched(K, rounded(q, 0.012, 3), [rounded(h, 0.01, 3) for h in holes], (0, y + 0.02, 0), X, Z, 0.04)
    for h in holes:  # raised rim of the openings
        punched(K, grown(rounded(h, 0.01, 3), 0.012), [rounded(h, 0.01, 3)], (0, y + 0.026, 0), X, Z, 0.052)
    rbox(K, (0.497, y, 0.063), (0.115, 0.075, 0.13), 0.012)
    rbox(K, (0.075, y + s * 0.03, -0.02), (0.07, 0.09, 0.17), 0.008)
    K.mat("steelD").tube((0.497, s * SIDE, 0.063), (0.497, y, 0.063), 0.03, 16)
    K.mat("steel")
    rbox(K, (0.034, y + s * 0.03, 0.0), (0.012, 0.075, 0.13), 0.003)
    K.mat("zinc")
    for i in (-1, 1):
        for j in (-1, 1):
            nut(K, (0.028, y + s * 0.03 + i * 0.027, 0.05 * j), -X, 0.012, 0.3)
    K.mat("tubing")  # handle
    a, b = V(0.04, y + s * 0.075, -0.1), V(0.04, y - s * 0.02, -0.1)
    bent(K, [a, a - Z * 0.09, b - Z * 0.09, b], 0.006, 0.02, 8)
    turn(K, [(0.065, 0.012), (0.12, 0.012)], (0.075, y + s * 0.03, 0), Z, 10)
    K.mat("qdAlu")
    turn(
        K,
        [(-0.02, 0.034), (0.018, 0.034), (0.022, 0.03)],
        (0.075, y + s * 0.03, 0.155),
        unit(V(-1, s * 0.4, 0.4)),
        20,
    )
    K.mat("dial")
    turn(K, [(0.022, 0.029), (0.024, 0.029)], (0.075, y + s * 0.03, 0.155), unit(V(-1, s * 0.4, 0.4)), 20)
    y = s * (SIDE + 0.014)
    for z, x, low in ((0.069, 0.825, -0.12), (0.035, 0.785, -0.155)):
        K.mat("qdBrass")
        turn(K, [(0.0, 0.013), (0.02, 0.013)], (0.555, s * 0.74, z), X, 6)
        K.mat("orange")
        turn(K, [(0.022, 0.011), (0.034, 0.011)], (0.555, s * 0.74, z), X, 10)
        K.mat("tubing")
        turn(K, [(0.036, 0.012), (0.06, 0.012)], (0.555, s * 0.74, z), X, 6)
        bent(
            K,
            [(0.6, s * 0.74, z), (0.65, s * 0.74, z), (0.7, y, z), (x, y, z), (x, y, low), (REAR, y, low)],
            0.0065,
            0.035,
            8,
        )
    for x in (1.03, 1.52, 2.1, 2.66, 3.3):
        clips(K, x, [(y, -0.12), (y, -0.155)], Y * s)


@part
def qd_carriage(K):
    """Carriage: two windowed side plates 3.4 m long, pivot blocks, posts with their cross beam, cast arms,
    tubes, clips; the fittings that hang under it. The lines between the plates are in qd_lines."""
    t = 0.024
    for s in (-1, 1):
        K.mat("qdPanel")
        holes = [slot2(c, *d, r, 7) for c, d, r in WINDOWS]
        punched(K, CARRIAGE, holes, (0, s * SIDE + (0 if s > 0 else t), 0), X, Z, t)
        for z in (0.70, -0.42):  # stiffeners inside
            K.beam(
                (1.5 if z < 0 else 0.5, s * (SIDE - t - 0.02), z),
                (REAR, s * (SIDE - t - 0.02), z),
                0.04,
                0.03,
            )
        # pivot block: thick plate, round cap in a counterbored ring, screws
        o = V(PIVOT[0], s * SIDE, PIVOT[1])
        K.mat("qdCast")
        q = [
            (0.45, -0.115),
            (0.45, -0.36),
            (0.56, -0.40),
            (0.63, -0.441),
            (0.72, -0.441),
            (0.757, -0.41),
            (0.757, -0.115),
        ]
        punched(K, rounded(q, 0.012, 3), [], (0, s * (SIDE + (0.032 if s > 0 else 0)), 0), X, Z, 0.032)
        turn(
            K,
            [(0.03, 0.104), (0.042, 0.104), (0.046, 0.1), (0.046, 0.082), (0.036, 0.08), (0.036, 0.074)],
            o,
            Y * s,
            40,
        )
        K.mat("qdAlu")
        turn(K, [(0.036, 0.072), (0.052, 0.072), (0.056, 0.068)], o, Y * s, 40)
        K.mat("zinc")
        screws(K, o + Y * s * 0.046, Y * s, 0.092, 8, 0.011)
        screws(K, o + Y * s * 0.056, Y * s, 0.056, 6, 0.011)
        for x, z in (
            (0.476, -0.14),
            (0.551, -0.14),
            (0.63, -0.14),
            (0.733, -0.14),
            (0.733, -0.225),
            (0.733, -0.31),
            (0.733, -0.395),
        ):
            turn(K, [(0.032, 0.021), (0.037, 0.021)], (x, s * SIDE, z), Y * s, 20)
            turn(
                K,
                [(0.037, 0.0155), (0.052, 0.0155), (0.055, 0.012), (0.055, 0.008), (0.045, 0.007)],
                (x, s * SIDE, z),
                Y * s,
                16,
            )
        # post: box with bolted cover plates on two sides, hydraulic plugs
        c = V(0.40, s * 0.615, 0.66)
        K.mat("qdPlate")
        rbox(K, c, (0.095, 0.095, 0.385), 0.006)
        K.mat("qdAlu")
        rbox(K, c + V(0, s * 0.0515, 0), (0.08, 0.01, 0.37), 0.002)
        rbox(K, c - X * 0.0515, (0.01, 0.078, 0.36), 0.002)
        K.mat("zinc")
        for z in (-0.16, 0.0, 0.16):
            for e in (-0.03, 0.03):
                nut(K, c + V(e, s * 0.0565, z), Y * s, 0.014, 0.3)
                nut(K, c + V(-0.0565, e, z), -X, 0.014, 0.3)
        K.mat("tubing")
        for z in (-0.09, 0.09):
            turn(K, [(0.056, 0.021), (0.062, 0.021), (0.064, 0.013), (0.074, 0.013)], c + Z * z, Y * s, 6)
        # tube that swings out from the post, down and back under the arm
        a = c + V(0, s * 0.055, -0.13)
        K.mat("qdCast")
        rbox(K, a + V(0, s * 0.19, 0), (0.04, 0.045, 0.045), 0.008)
        turn(
            K,
            [(0, 0.021), (0.03, 0.021), (0.034, 0.016)],
            a + V(0, s * 0.2, 0.01),
            unit(V(-0.5, s * 0.5, 0.7)),
            14,
        )
        K.mat("tubing")
        turn(K, [(0, 0.022), (0.025, 0.022)], a, Y * s, 6)
        K.tube(a, a + V(0, s * 0.17, 0), 0.013, 12)
        turn(K, [(0.02, 0.021), (0.045, 0.021)], a + V(0, s * 0.19, 0), -Z, 6)
        p = a + V(0, s * 0.19, 0)
        bent(
            K,
            [
                p - Z * 0.03,
                V(p[0], p[1], 0.22),
                V(p[0] + 0.05, p[1] - s * 0.05, 0.17),
                V(0.52, s * 0.74, 0.17),
                V(0.52, s * 0.74, 0.13),
            ],
            0.013,
            0.05,
            12,
        )
        # hose down from the post
        K.mat("tubing")
        turn(K, [(0.192, 0.02), (0.225, 0.02), (0.23, 0.015), (0.26, 0.015)], c, -Z, 6)
        flexible(
            K,
            [c - Z * 0.29, c - Z * 0.40, V(0.47, s * 0.42, 0.18), V(0.62, s * 0.36, 0.12)],
            0.013,
            0.06,
            end="nut",
        )
        latch_arm(K, s)
        # two tubes low on the outside, going over into sleeved hoses to the claws
        y = s * (SIDE + 0.02)
        for j, z in enumerate((-0.482, -0.515)):
            K.mat("tubing").tube((0.93, y, z), (REAR, y, z), 0.008, 10)
            K.mat("qdAlu")
            turn(K, [(-0.05, 0.017), (0.0, 0.017), (0.01, 0.013), (0.04, 0.013)], (0.89, y, z), X, 8)
            K.mat("orange")
            turn(K, [(0.045, 0.011), (0.055, 0.011)], (0.89, y, z), X, 10)
            sleeved(
                K,
                [
                    (0.85, y, z),
                    (0.7, y, z - 0.01 * j),
                    (0.5, y - s * 0.02, z + 0.0),
                    (0.36, s * 0.56, -0.36 + 0.05 * j),
                    (0.27, s * 0.48, -0.24 + 0.04 * j),
                ],
                0.018,
                0.09,
            )
        for x in (0.885, 1.44, 2.3, 3.2):
            clips(K, x, [(y, -0.482), (y, -0.515)], Y * s)
        # forks under the plates that carry the foil-wrapped return lines
        K.mat("castG")
        for x in (0.68, 0.90, 1.44, 2.2, 3.0):
            K.beam((x, s * (SIDE - t - 0.012), -0.40), (x, s * (SIDE - t - 0.012), -0.50), 0.05, 0.02, up=Y)
            K.beam((x, s * (SIDE - t - 0.012), -0.49), (x, s * 0.26, -0.49), 0.05, 0.02, up=Z)
        way = [
            (0.32, s * 0.17, -0.335),
            (0.46, s * 0.17, -0.335),
            (0.62, s * 0.29, -0.435),
            (0.8, s * 0.36, -0.435),
        ]
        foiled(K, [*way, (REAR, s * 0.36, -0.435)], 0.048, 0.1)
    # cross members between the plates
    K.mat("qdPlate")
    rbox(K, (0.41, 0, 0.76), (0.055, 1.14, 0.075), 0.005)
    K.mat("steelD")
    rbox(K, (0.41, 0, 0.802), (0.1, 1.14, 0.01), 0.002)
    K.mat("zinc")
    for y in np.linspace(-0.53, 0.53, 11):
        nut(K, (0.385, y, 0.807), Z, 0.013, 0.4)
    K.mat("tubing")
    for i, y in enumerate((-0.33, -0.22, -0.1, 0.12, 0.23, 0.34)):
        turn(
            K,
            [(0.03, 0.02), (0.04, 0.02), (0.042, 0.013), (0.06, 0.013)],
            (0.41, y, 0.758),
            -X,
            6 if i % 2 else 16,
        )
        turn(K, [(0.06, 0.009), (0.075, 0.009)], (0.41, y, 0.758), -X, 8)
    K.mat("castG")
    rbox(K, (0.372, 0.02, 0.765), (0.03, 0.085, 0.09), 0.004)
    K.mat("steelD")
    w = 2 * (SIDE - t)
    for x, z in ((1.44, 0.66), (2.2, 0.66), (2.95, 0.66), (REAR - 0.06, 0.6), (1.95, -0.36)):
        rbox(K, (x, 0, z), (0.08, w, 0.08), 0.006)


@part
def qd_head(K):
    """Head that carries the plate: two levers on stub axles in the pivot blocks, coil struts to the posts, and
    the cover with red seals, flipped up over the plate on its two arms."""
    for s in (-1, 1):
        q = [
            (0.16, -0.36),
            (0.50, -0.38),
            (0.65, -0.35),
            (0.66, -0.2),
            (0.46, -0.02),
            (0.27, 0.27),
            (0.16, 0.29),
        ]
        K.mat("qdCast")
        holes = [slot2((0.27, -0.02), 0.09, 0.3, 0.04), ring2((0.42, -0.2), 0.05)]
        punched(K, rounded(q, 0.03, 4), holes, (0, s * 0.312 + 0.011, 0), X, Z, 0.022)
        K.beam((0.172, s * 0.33, -0.36), (0.172, s * 0.33, 0.28), 0.07, 0.024, up=X)
        o = V(PIVOT[0], 0, PIVOT[1])
        K.mat("qdChrome").tube(o + Y * s * 0.31, o + Y * s * SIDE, 0.05, 24)
        K.mat("steelD")
        turn(K, [(0.325, 0.085), (0.36, 0.085), (0.365, 0.07), (0.43, 0.07)], o, Y * s, 28)
        turn(K, [(0.6, 0.08), (0.655, 0.08)], o, Y * s, 28)
        K.mat("zinc")
        screws(K, o + Y * s * 0.36, Y * s, 0.074, 6, 0.013)
        # coil strut that centres the plate
        a, b = V(0.245, s * 0.35, 0.14), V(0.385, s * 0.57, 0.47)
        d = unit(b - a)
        K.mat("qdChrome").tube(a, b, 0.012, 12)
        K.mat("steelD")
        turn(K, [(0.03, 0.036), (0.045, 0.036), (0.05, 0.022), (0.09, 0.022)], a, d, 18)
        turn(K, [(0.03, 0.036), (0.045, 0.036), (0.05, 0.022), (0.13, 0.022)], b, -d, 18)
        turn(K, [(-0.02, 0.022), (0.02, 0.022)], a, np.cross(d, X), 14)
        coil(K, a + d * 0.05, b - d * 0.05, 0.03, 0.0055, 8, "qdSeal")
        # arm of the cover: tapered, with openings, on a bolted pivot
        q = [
            (0.15, 0.06),
            (0.24, 0.06),
            (0.25, 0.14),
            (0.185, 0.63),
            (0.04, 0.70),
            (0.04, 0.60),
            (0.12, 0.44),
        ]
        holes = [
            [(0.165, 0.34), (0.2, 0.34), (0.185, 0.47), (0.158, 0.44)],
            [(0.168, 0.2), (0.216, 0.2), (0.206, 0.31), (0.166, 0.31)],
            [(0.09, 0.6), (0.15, 0.49), (0.172, 0.51), (0.162, 0.6)],
        ]
        K.mat("qdPlate")
        punched(
            K,
            rounded(q, [0.045, 0.045, 0.02, 0.01, 0.01, 0.01, 0.05], 5),
            [rounded(h, 0.01, 3) for h in holes],
            (0, s * 0.665 + 0.009, 0),
            X,
            Z,
            0.018,
        )
        K.mat("steelD").tube((0.197, s * 0.64, 0.105), (0.197, s * 0.79, 0.105), 0.02, 14)
        turn(K, [(0.675, 0.04), (0.72, 0.04)], (0.197, 0, 0.105), Y * s, 20)
        K.mat("zinc")
        nut(K, (0.197, s * 0.72, 0.105), Y * s, 0.045, 0.5)
        K.mat("castG")  # small damper from the arm to the post
        K.tube((0.2, s * 0.69, 0.36), (0.30, s * 0.68, 0.47), 0.014, 10)
        K.mat("qdChrome").tube((0.30, s * 0.68, 0.47), (0.36, s * 0.665, 0.54), 0.007, 8)
    # cover: bare welded beam, bolts, red pad with a plug for every coupling
    q = [
        (-0.64, 0.72),
        (-0.64, 0.60),
        (-0.34, 0.60),
        (-0.27, 0.635),
        (0.27, 0.635),
        (0.34, 0.60),
        (0.64, 0.60),
        (0.64, 0.72),
    ]
    K.mat("steel")
    punched(K, q, [ring2((y, 0.652), 0.007, 10) for y in (-0.18, 0.0, 0.18)], (0.04, 0, 0), Y, Z, 0.012)
    K.beam((0.105, -0.64, 0.717), (0.105, 0.64, 0.717), 0.14, 0.01, up=Z)
    K.beam((0.105, -0.36, 0.64), (0.105, 0.36, 0.64), 0.13, 0.01, up=Z)
    for y in (-0.634, 0.634):
        K.beam((0.105, y, 0.60), (0.105, y, 0.72), 0.13, 0.012, up=Y)
    K.mat("rust")  # heat tint beside the welds
    for y in (-0.55, -0.40, 0.41, 0.54):
        K.beam((0.0394, y - 0.012, 0.615), (0.0394, y + 0.012, 0.715), 0.018, 0.001, up=X)
    K.mat("zinc")
    for y in (-0.17, -0.06, 0.03, 0.15):
        nut(K, (0.04, y, 0.69), -X, 0.02, 0.2)
        nut(K, (0.1, y, 0.722), Z, 0.014, 0.4)
    K.mat("red")
    pad = rounded(
        [(0.06, -0.42), (0.13, -0.42), (0.34, -0.26), (0.34, 0.26), (0.13, 0.42), (0.06, 0.42)], 0.05, 5
    )
    punched(K, pad, [], (0, 0, 0.605), X, Y, 0.03)
    for x, y, r in ((0.2, 0.0, 0.12), (0.12, -0.24, 0.05), (0.12, 0.24, 0.05)):
        turn(K, [(-0.03, r * 0.5), (-0.03, r * 0.85), (-0.012, r), (0.0, r)], (x, y, 0.605), Z, 32)
    for y in (-0.36, 0.36):
        turn(K, [(-0.035, 0.03), (0, 0.034)], (0.1, y, 0.605), Z, 20)


@part
def qd_shield(K):
    """Shield over the carriage: thick sloping roof with a bent-down lip, two cheeks with openings and an arched
    lower edge, apron, inner beams, orange shackles."""
    slope = unit(V(1.784, 0, 0.70))
    up = unit(np.cross(slope, Y)) * -1
    up = up if up[2] > 0 else -up
    a, b, tip = V(0.221, 0, 1.13), V(2.005, 0, 1.83), V(0.035, 0, 0.937)
    n = unit(V(-(1.13 - 0.937), 0, 0.186))
    K.mat("qdShield")
    th = 0.042
    prof = [tip, a, b, b - up * th, a - (up + n) / np.linalg.norm(up + n) * th * 1.03, tip - n * th]
    v = [p + Y * y for y in (-1.26, 1.26) for p in prof]
    m = len(prof)
    K.add(
        v,
        [(0, 1, 4, 5), (1, 2, 3, 4), (6, 11, 10, 7), (7, 10, 9, 8)]
        + [(i, i + m, (i + 1) % m + m, (i + 1) % m) for i in range(m)],
    )
    cheek = [
        (0.37, 1.146),
        (0.516, 0.735),
        (0.60, 0.768),
        (0.692, 0.797),
        (0.82, 0.833),
        (0.95, 0.848),
        (1.06, 0.84),
        (1.157, 0.817),
    ]
    cheek += [
        (1.24, 0.786),
        (1.312, 0.745),
        (1.395, 0.69),
        (1.468, 0.63),
        (1.581, 0.518),
        (1.655, 0.45),
        (1.726, 0.393),
        (1.80, 0.347),
        (1.87, 0.316),
    ]
    cheek += [
        (1.91, 0.58),
        (1.943, 0.90),
        (1.90, 0.98),
        (1.87, 1.066),
        (1.84, 1.16),
        (1.83, 1.25),
        (1.822, 1.34),
        (1.83, 1.438),
        (1.845, 1.53),
        (1.87, 1.614),
        (1.91, 1.75),
    ]
    c0, c1 = (1.06, 1.112), (1.323, 1.128)
    drop = [(c1[0] + 0.12 * math.cos(w), c1[1] + 0.12 * math.sin(w)) for w in np.linspace(-2.0, 1.95, 16)]
    drop += [(c0[0] + 0.067 * math.cos(w), c0[1] + 0.067 * math.sin(w)) for w in np.linspace(1.95, 4.5, 10)]
    drop += [(1.12, 1.06), (1.19, 1.045)]
    e = unit(V(0.821 - 0.635, 1.035 - 0.967))
    w0 = math.atan2(e[1], e[0])
    slot = [
        (0.821 + 0.043 * math.cos(w0 + w), 1.035 + 0.043 * math.sin(w0 + w))
        for w in np.linspace(-1.57, 1.57, 8)
    ]
    slot += [
        (0.635 + 0.043 * math.cos(w0 + w), 0.967 + 0.043 * math.sin(w0 + w))
        for w in np.linspace(1.57, 4.71, 8)
    ]
    for s in (-1, 1):
        K.mat("qdShield")
        punched(
            K, cheek, [slot, drop, ring2((1.612, 1.26), 0.083, 24)], (0, s * 1.12 + 0.0125, 0), X, Z, 0.025
        )
        # flange along the front edge and stiffeners at the roof
        K.beam((0.37, s * 1.085, 1.10), (0.516, s * 1.085, 0.735), 0.10, 0.02, up=X)
        for t in np.linspace(0.12, 0.92, 7):
            p = a + (b - a) * t - up * th
            K.beam(p + Y * s * 1.105, p + Y * s * 1.03 - up * 0.0, 0.012, 0.05, up=up)
        K.mat("steelD")
        for p, q in zip(cheek[1:], cheek[2:17]):  # wear strip round the arch
            K.beam((p[0], s * 1.105, p[1] + 0.006), (q[0], s * 1.105, q[1] + 0.006), 0.012, 0.012)
        # lifting shackle through a hole in the roof
        o = a + (b - a) * 0.42 + Y * s * 0.48
        K.mat("orange")
        torus(K, o + up * 0.03, unit(V(0.3, s, 0)), 0.045, 0.012, 20, 8)
        turn(K, [(-0.055, 0.017), (0.055, 0.017)], o + up * 0.02, unit(V(1, -0.3 * s, 0)), 12)
        K.mat("rust")
        turn(K, [(0.0, 0.075), (0.002, 0.075)], o, up, 18)
    # apron under the lip with its cut-out, inner beams
    K.mat("qdShield")
    q = [
        (-1.12, 0.30),
        (-1.12, -0.06),
        (-0.99, -0.07),
        (-0.90, 0.0),
        (-0.81, 0.17),
        (-0.72, 0.215),
        (0.72, 0.215),
        (0.81, 0.17),
        (0.90, 0.0),
        (0.99, -0.07),
        (1.12, -0.06),
        (1.12, 0.30),
    ]
    d = unit(V(0.37 - 0.516, 0, 1.10 - 0.735))
    punched(K, q, [], V(0.50, 0, 0.80), Y, d, 0.02)
    K.mat("steelD").tube((0.72, -1.11, 1.17), (0.72, 1.11, 1.17), 0.07, 20)
    K.tube(
        (1.612, -1.15, 1.26), (1.612, 1.15, 1.26), 0.052, 24
    )  # cross bar whose ends show in the round holes
    for s in (-1, 1):
        K.mat("qdChrome")
        turn(K, [(0, 0.04), (0.012, 0.04), (0.016, 0.03)], (1.612, s * 1.15, 1.26), Y * s, 20)
        witness(K, (1.612, s * 1.166, 1.26), Y * s, 0.03)
    for x in (1.35, 1.8):
        p = a + (b - a) * ((x - 0.221) / 1.784) - up * (th + 0.06)
        rbox(K, p, (0.06, 2.2, 0.11), 0.005)
    K.mat("zinc")
    K.beam(
        a + (b - a) * 0.02 + up * 0.001, b + up * 0.001, 0.006, 0.003, up=up
    )  # weld in the middle of the roof


def ported(K, c, size, m="qdAlu", n=3, d=Z):
    """Valve or manifold block with screwed fittings on two opposite faces."""
    K.mat(m)
    rbox(K, c, size, 0.006)
    a = X if abs(d[0]) < 0.5 else Z
    k = int(np.argmax(np.abs(d)))
    j = int(np.argmax(np.abs(a)))
    for i in range(n):
        o = V(*c) + a * (i - (n - 1) / 2) * size[j] / n
        for e in (-1, 1):
            K.mat("tubing")
            fitting(K, o + d * e * size[k] / 2, d * e, 0.007)
    K.mat("zinc")
    for e in (-1, 1):
        for f in (-1, 1):
            q = V(*c) + a * e * size[j] * 0.42 + d * f * size[k] * 0.3
            s = 1 if c[1] > 0 else -1
            turn(K, [(0, 0.006), (0.006, 0.006)], V(q[0], c[1] + s * size[1] / 2, q[2]), Y * s, 8)


@part
def qd_lines(K):
    """What runs between the side plates: the large cold line, sleeved, braided and foil-wrapped hoses, valve
    blocks, cable chains. The kinds of line are those seen through the windows; their routes are guessed."""
    K.mat("tubing")
    for a, b in ((0.38, 0.5), (1.24, 1.46), (1.78, 3.1)):
        K.tube((a, 0, 0), (b, 0, 0), 0.17, 36)
    for x in (0.40, 1.27, 1.42, 1.9, 2.9):
        weld(K, (x, 0, 0), X, 0.17)
    K.mat("castG")
    for x in (1.3, 2.05, 2.75):  # saddles to the side plates
        turn(K, [(-0.025, 0.185), (0.025, 0.185)], (x, 0, 0), X, 36)
        for s in (-1, 1):
            rbox(K, (x, s * 0.42, 0), (0.05, 0.47, 0.04), 0.004)
            nut(K, (x, s * 0.25, 0.02), Z, 0.022, 0.4)
    # the large line's flexible length: coarse braid between welded collars, foil round the middle
    braided(K, [(0.54, 0, 0), (0.9, 0, 0.0), (1.22, 0, 0)], 0.176, 0.3, strands=15, n=24)
    K.mat("qdAlu")
    for x, e in ((0.5, 1), (1.24, -1)):
        turn(K, [(-0.02, 0.172), (0.0, 0.19), (0.07, 0.19), (0.075, 0.183)], (x, 0, 0), X * e, 36)
    foiled(K, [(0.80, 0, 0), (0.98, 0, 0)], 0.186, 0.3, n=28)
    rg = np.random.default_rng(7)
    for s in (-1, 1):

        def way(*q):
            return [
                (
                    x + rg.uniform(-0.015, 0.015),
                    s * (y + (0.11 if y > 0.34 else 0.0)),
                    z + rg.uniform(-0.02, 0.02),
                )
                for x, y, z in q
            ]

        flexible(
            K,
            way(
                (0.50, 0.36, 0.34),
                (0.70, 0.45, 0.27),
                (0.84, 0.46, 0.0),
                (0.98, 0.42, -0.14),
                (1.6, 0.4, -0.17),
            ),
            0.021,
            0.12,
            end="nut",
        )
        flexible(
            K,
            way((0.60, 0.30, 0.48), (0.78, 0.44, 0.44), (1.02, 0.4, 0.22), (1.5, 0.42, 0.18)),
            0.016,
            0.12,
            end="nut",
        )
        sleeved(
            K,
            way(
                (0.50, 0.27, 0.42),
                (0.74, 0.42, 0.40),
                (1.0, 0.33, 0.30),
                (1.5, 0.36, 0.30),
                (2.4, 0.42, 0.16),
                (3.4, 0.42, 0.2),
            ),
            0.021,
            0.12,
        )
        sleeved(
            K,
            way(
                (0.62, 0.42, 0.14),
                (0.76, 0.47, 0.18),
                (0.98, 0.38, -0.03),
                (1.6, 0.45, -0.10),
                (3.4, 0.44, -0.08),
            ),
            0.017,
            0.10,
        )
        for y in (0.50, 0.475):  # cables that hang down inside the second window
            sleeved(
                K,
                way(
                    (1.02, y, 0.62),
                    (1.02, y, 0.30),
                    (1.09, y - 0.02, 0.12),
                    (1.22, y - 0.02, -0.06),
                    (1.7, y - 0.03, -0.12),
                ),
                0.009,
                0.10,
                n=8,
            )
        foiled(
            K,
            way((0.96, 0.43, -0.16), (1.22, 0.47, -0.06), (1.42, 0.44, 0.08), (1.9, 0.42, 0.1)),
            0.032,
            0.12,
        )
        K.mat("rubber")
        bent(
            K,
            way(
                (0.62, 0.36, 0.52),
                (0.72, 0.46, 0.38),
                (0.66, 0.44, 0.12),
                (0.92, 0.4, 0.08),
                (2.0, 0.44, 0.02),
            ),
            0.022,
            0.12,
            12,
        )
        bent(
            K,
            way((0.68, 0.46, 0.60), (0.73, 0.47, 0.2), (0.86, 0.45, -0.12), (1.9, 0.46, -0.2)),
            0.012,
            0.1,
            10,
        )
        # black plate with a manifold in the upper corner of the second window, tubes up from it
        K.mat("black")
        rbox(K, (1.21, s * 0.565, 0.40), (0.25, 0.014, 0.27), 0.004)
        rbox(K, (1.21, s * 0.530, 0.55), (0.06, 0.07, 0.03), 0.004)
        ported(K, (1.21, s * 0.592, 0.43), (0.15, 0.04, 0.05), n=4)
        K.mat("tubing")
        for i in range(4):
            x = 1.154 + 0.0375 * i
            bent(
                K,
                [
                    (x, s * 0.592, 0.47),
                    (x, s * 0.592, 0.60 + 0.012 * i),
                    (x + 0.6, s * 0.592, 0.60 + 0.012 * i),
                ],
                0.005,
                0.03,
                8,
            )
        # regulator with its body below, on a bracket
        ported(K, (1.045, s * 0.600, 0.0), (0.075, 0.07, 0.07), "castG", n=1)
        K.mat("castG")
        turn(K, [(0.035, 0.03), (0.09, 0.03), (0.1, 0.022), (0.12, 0.022)], (1.045, s * 0.600, 0.0), Z, 16)
        K.mat("qdAlu")
        turn(
            K, [(0.035, 0.026), (0.075, 0.026), (0.08, 0.014), (0.13, 0.014)], (1.045, s * 0.600, 0.0), -Z, 6
        )
        # hand valve with a blue lever
        inside(K, parts.lever_valve, (1.30, s * 0.570, 0.12), (0.5, 0, -0.7), (0, s, 0.2), k=0.9)
        # third window and the ones behind: valve islands with rows of tubes
        for x, z in ((1.72, 0.40), (2.72, 0.44), (3.25, 0.30)):
            K.mat("steel")
            rbox(K, (x, s * 0.560, z), (0.34, 0.012, 0.2), 0.003)
            ported(K, (x, s * 0.588, z), (0.28, 0.045, 0.06), n=6)
            K.mat("rubber")
            for i in range(6):
                rbox(K, (x + (i - 2.5) * 0.047, s * 0.622, z), (0.034, 0.03, 0.05), 0.004)
        K.mat("tubing")
        for i in range(5):  # tubes along the inside, in clips
            z = 0.62 - 0.028 * i
            K.tube((1.5 + 0.05 * i, s * 0.625, z), (REAR, s * 0.625, z), 0.0055, 8)
        for x in (1.95, 2.45, 2.98, 3.55):
            clips(K, x, [(s * 0.625, 0.62), (s * 0.625, 0.508)], Y * -s, 0.02)
        # cable chain
        q = curve(
            [
                (1.7, s * 0.510, -0.27),
                (3.45, s * 0.510, -0.27),
                (3.45, s * 0.510, 0.03),
                (2.3, s * 0.510, 0.03),
            ],
            0.149,
            0.062,
        )
        A, B = frames(q)
        K.mat("black")
        for a, b, e in zip(q, q[1:], B[1:]):
            u = np.cross(unit(b - a), Y)
            for w in (-0.055, 0.055):
                K.beam(a + Y * w, b + Y * w, 0.012, 0.055, up=u)
            K.beam(
                (a + b) / 2 - Y * 0.055 + u * 0.022, (a + b) / 2 + Y * 0.055 + u * 0.022, 0.03, 0.006, up=u
            )
            K.beam(
                (a + b) / 2 - Y * 0.055 - u * 0.022, (a + b) / 2 + Y * 0.055 - u * 0.022, 0.03, 0.006, up=u
            )


@part
def qd_under(K):
    """The two flanged black lines that run back under the carriage, each with a valve block at the front, and
    blue hoses that show in the side windows (seen; their ends are guessed)."""
    for s in (-1, 1):
        y = s * 0.33
        K.mat("tubing")
        K.pipe(
            [(0.40, s * 0.17, -0.335), (0.50, s * 0.17, -0.335), (0.50, y, -0.70), (0.62, y, -0.76)], 0.05, 16
        )
        K.mat("black")
        rbox(K, (0.80, y, -0.76), (0.20, 0.20, 0.22), 0.014)
        turn(
            K,
            [(0, 0.05), (0.02, 0.055), (0.06, 0.055), (0.06, 0.075), (0.11, 0.075)],
            (0.80, y, -0.86),
            -Z,
            6,
        )
        for x, d in ((0.70, -1), (0.90, 1), (1.13, -1), (1.19, 1)):
            turn(K, [(0, 0.125), (0.032, 0.125), (0.034, 0.11)], (x, y, -0.76), X * d, 28)
            for k in range(8):
                w = 2 * math.pi * (k + 0.5) / 8
                nut(K, (x + d * 0.032, y + 0.1 * math.cos(w), -0.76 + 0.1 * math.sin(w)), X * d, 0.026, 0.5)
                K.mat("black")
        K.tube((0.93, y, -0.76), (1.10, y, -0.76), 0.07, 24)
        q = curve([(1.22, y, -0.76), (3.6, y, -0.76)], 0.2, 0.017)  # lagged with ribbed black jacket
        sweep(K, q, 0.092 * np.resize(np.array([1.0, 1.0, 0.94]), len(q)), 22)
        K.mat("castG")
        for x in (1.30, 1.95, 2.85, 3.5):
            turn(K, [(-0.018, 0.1), (0.018, 0.1)], (x, y, -0.76), X, 24)
            rbox(K, (x, y, -0.655), (0.036, 0.05, 0.03), 0.003)
        K.mat("tubing")
        K.pipe([(3.6, y, -0.76), (3.72, y, -0.76), (3.72, y, -1.05)], 0.07, 18)
        turn(K, [(0, 0.15), (0.02, 0.15), (0.02, 0.09), (0.05, 0.08)], (3.72, y, -1.05), Z, 24)
        K.mat("qdBlue")
        for i, r in enumerate((0.03, 0.024)):
            pts = [
                (1.02 + 0.07 * i, s * 0.50, -0.20),
                (1.12, s * 0.52, -0.08 + 0.05 * i),
                (1.30, s * 0.5, 0.18),
            ]
            pts += [(1.62, s * 0.47, 0.30 - 0.05 * i), (2.6, s * 0.40, 0.34 - 0.06 * i)]
            bent(K, pts, r, 0.2, 14)


@part
def qd_slide(K):
    """What stays in the hood: rails with rollers under the carriage, guide posts beside it, bracing (guessed).
    The deck is at z = -1.05."""
    for s in (-1, 1):
        y = s * (SIDE - 0.025)
        K.mat("black")
        K.beam((1.12, y, -0.575), (4.2, y, -0.575), 0.13, 0.02, up=Z)
        K.beam((1.12, y, -0.755), (4.2, y, -0.755), 0.13, 0.02, up=Z)
        K.beam((1.12, y, -0.665), (4.2, y, -0.665), 0.014, 0.17, up=Z)
        for x in (1.3, 1.9, 2.6, 3.3, 4.0):
            K.beam((x, y, -0.665), (x + 0.001, y, -0.665), 0.12, 0.165)
            rbox(K, (x, y, -0.665), (0.012, 0.12, 0.165), 0.001)
        for x in (1.3, 2.6, 4.0):
            rbox(K, (x, y, -0.90), (0.12, 0.12, 0.29), 0.006)
            rbox(K, (x, y, -1.035), (0.24, 0.24, 0.03), 0.004)
            K.mat("zinc")
            for i in (-1, 1):
                for j in (-1, 1):
                    nut(K, (x + 0.09 * i, y + 0.09 * j, -1.02), Z, 0.024, 0.5)
            K.mat("black")
        for x in (1.22, 1.75, 2.45, 3.4):  # rollers in their forks
            K.mat("qdChrome")
            turn(K, [(-0.022, 0.05), (0.022, 0.05)], (x, y, -0.508), Y, 24)
            K.mat("steelD")
            for e in (-0.03, 0.03):
                rbox(K, (x, y + e, -0.53), (0.07, 0.01, 0.075), 0.003)
            K.mat("zinc").tube((x, y - 0.045, -0.508), (x, y + 0.045, -0.508), 0.012, 10)
        y = s * 0.82
        for x in (1.75, 3.4):  # guide posts with a roller on the top edge and one at the side
            K.mat("black")
            rbox(K, (x, y, -0.08), (0.12, 0.1, 1.94), 0.008)
            rbox(K, (x, y, -1.035), (0.26, 0.22, 0.03), 0.004)
            rbox(K, (x, s * 0.735, 0.86), (0.12, 0.26, 0.05), 0.006)
            K.mat("qdChrome")
            turn(K, [(-0.02, 0.045), (0.02, 0.045)], (x, s * 0.668, 0.78), Y, 24)
            turn(K, [(-0.03, 0.035), (0.03, 0.035)], (x, s * 0.717, 0.55), Z, 20)
            K.mat("steelD")
            for e in (-0.028, 0.028):
                rbox(K, (x, s * 0.668 + e, 0.815), (0.06, 0.008, 0.06), 0.002)
            rbox(K, (x, s * 0.76, 0.55), (0.06, 0.05, 0.09), 0.004)
        K.mat("black")
        K.beam((1.75, y, -0.95), (3.4, y, -0.2), 0.05, 0.05)
        K.beam((1.75, y, 0.3), (3.4, y, 0.3), 0.06, 0.08)
    K.mat("black")
    for x in (2.6, 4.0):
        K.beam((x, -0.6, -0.9), (x, 0.6, -0.9), 0.1, 0.1)


@part
def qd_drop(K, kind="braided", side=1):
    """Line that leaves the carriage downwards through the gap between two clamp lids into the deck opening:
    elbows, flange pair, flexible length, end flange. side: which side of the hood's axis."""
    K.mat("tubing")
    K.pipe(
        [
            (0.72, side * 0.36, -0.44),
            (0.72, side * 0.36, -0.60),
            (0.72, side * 0.85, -0.60),
            (0.72, side * 0.85, -0.68),
        ],
        0.042,
        18,
    )
    turn(K, [(-0.06, 0.056), (0.06, 0.056)], (0.72, side * 0.36, -0.435), X, 20)
    for a, d in (((0.72, side * 0.43, -0.60), Y), ((0.72, side * 0.77, -0.60), Y)):
        weld(K, a, d, 0.042, 0.008)
    turn(K, [(-0.10, 0.042), (0.0, 0.085), (0.02, 0.085)], (0.72, side * 0.85, -0.74), -Z, 24)
    if kind == "braided":
        flexible(
            K,
            [
                (0.72, side * 0.85, -0.93),
                (0.72, side * 0.85, -1.4),
                (0.66, side * 0.83, -2.0),
                (0.70, side * 0.85, -2.7),
            ],
            0.085,
            0.5,
        )
    else:
        inside(K, parts.flange, (0.72, side * 0.85, -0.80), (0, 0, 1), k=0.085 / 0.25, m="qdAlu", bolts=8)
        foiled(K, [(0.72, side * 0.85, -0.83), (0.72, side * 0.85, -2.75)], 0.09, 0.2)
        K.mat("castG")
        for z in (-1.1, -1.7, -2.3):
            turn(K, [(-0.02, 0.108), (0.02, 0.108)], (0.72, side * 0.85, z), Z, 20)
    K.mat("tubing").pipe(
        [(0.70, side * 0.85, -2.75), (0.70, side * 0.85, -3.3), (1.05, side * 0.85, -3.3)], 0.085, 20
    )


@part
def qd_door(K):
    """Leaf of a hood's side door, 0.776 x 1.926 m: thick armour plate with its hinge at x = 0, three flat
    brackets with two rows of holes on the inside, latch bolts with rod and handle. Outside at y = 0."""
    w, h = 0.776, 1.926
    K.mat("qdPlate")
    punched(K, slot2((w / 2, h / 2), w, h, 0.05), [], (0, 0, 0), X, Z, 0.04)
    q = [
        (0.02, -0.035),
        (0.02, -0.33),
        (0.05, -0.36),
        (0.12, -0.36),
        (0.16, -0.30),
        (w - 0.10, -0.10),
        (w - 0.10, -0.035),
    ]
    holes = [ring2((0.24 + 0.092 * i, -0.215 + 0.031 * i), 0.020, 12) for i in range(4)]
    holes += [ring2((0.10 + 0.092 * i, -0.095), 0.022, 12) for i in range(6)]
    holes += [ring2((0.10, -0.19), 0.026, 12), ring2((0.082, -0.315), 0.022, 14)]
    for z in (0.22, 0.963, 1.706):
        K.mat("qdPlate")
        punched(K, rounded(q, 0.02, 3), holes, (0, 0, z - 0.012), X, Y, 0.024)
        for e in (-0.055, 0.055):  # eye doubled where the pin goes through
            turn(K, [(-0.012, 0.045), (0.012, 0.045)], (0.082, -0.315, z + e * 0.45), Z, 18)
        K.beam((0.03, -0.045, z - 0.018), (w - 0.11, -0.045, z - 0.018), 0.018, 0.012, up=Z)
        K.mat("steelD").tube((-0.012, -0.05, z - 0.1), (-0.012, -0.05, z + 0.1), 0.022, 14)
        K.mat("qdChrome").tube((0.082, -0.315, z - 0.07), (0.082, -0.315, z + 0.07), 0.018, 14)
    K.mat("zinc")
    for z in (0.12, 0.6, 1.326, 1.806):  # latch bolts on the free edge
        turn(K, [(-0.02, 0.022), (0.03, 0.022), (0.03, 0.014), (0.05, 0.014)], (w - 0.045, -0.07, z), X, 14)
        nut(K, (w - 0.09, -0.04, z), -Y, 0.03, 0.4)
    K.mat("castG").tube((w - 0.075, -0.09, 0.1), (w - 0.075, -0.09, 1.84), 0.009, 8)
    rbox(K, (w - 0.075, -0.11, 1.15), (0.025, 0.03, 0.18), 0.006)


# ---- hold-down clamps: x = distance from the ring's axis, y along the ring, z from the deck's edge


@part
def qd_clamp(K):
    """One of the 20 hold-down clamps between the outer engines. Seen from above in the photos: two light grey
    cheeks with stepped edges, a large hole and a chamfered nose that reaches to 3.9 m from the axis well below
    the deck; between them a bright block with a grid of ribs, a short bar with a ball, a cross pin in the nose;
    a flap under it, wall plates left and right. Guessed: everything below, the tongue, and that the block
    carries the lower edge of the skirt, at z = -1.8."""
    # wall bracket
    K.mat("steelD")
    rbox(K, (5.755, 0, -1.95), (0.05, 0.92, 3.3), 0.008)
    for y in (-0.33, 0.33):
        q = [
            (5.73, -0.35),
            (5.73, -3.5),
            (5.62, -3.5),
            (5.22, -2.75),
            (5.22, -2.0),
            (5.45, -1.3),
            (5.5, -0.35),
        ]
        punched(
            K, q, [ring2((5.57, -2.95), 0.085), slot2((5.58, -1.6), 0.09, 0.5)], (0, y + 0.02, 0), X, Z, 0.04
        )
    K.mat("zinc")
    for y in (-0.4, 0.4):
        for z in np.arange(-3.4, -0.4, 0.42):
            nut(K, (5.73, y, z), -X, 0.04, 0)
    # jaw: two cheeks with openings, nose, block, tongue
    q = [
        (5.45, -2.05),
        (5.38, -2.42),
        (4.95, -2.62),
        (4.50, -2.52),
        (4.30, -2.28),
        (4.02, -2.24),
        (3.90, -2.14),
        (3.90, -1.98),
    ]
    q += [
        (4.00, -1.88),
        (4.20, -1.88),
        (4.20, -1.83),
        (4.72, -1.83),
        (4.72, -1.70),
        (4.84, -1.70),
        (4.84, -1.42),
    ]
    q += [
        (4.92, -1.42),
        (4.93, -1.0),
        (5.02, -1.0),
        (5.02, -0.62),
        (5.08, -0.42),
        (5.26, -0.34),
        (5.42, -0.55),
    ]
    q = rounded(
        q, [0.08, 0.08, 0.1, 0.06, 0.06, 0.05, 0.05, 0.05, 0.05] + [0.012] * 10 + [0.08, 0.09, 0.09], 3
    )
    holes = [ring2((5.27, -2.2), 0.075, 20), slot2((4.42, -2.2), 0.42, 0.2), ring2((4.93, -2.2), 0.12, 20)]
    holes += [slot2((5.12, -1.35), 0.16, 0.55), ring2((5.2, -0.72), 0.075, 20)]
    for s in (-1, 1):
        K.mat("clampL")
        punched(K, q, holes, (0, s * 0.215 + 0.025, 0), X, Z, 0.05)
        K.mat("castG")
        for c, r in (((5.27, -2.2), 0.075), ((5.2, -0.72), 0.075)):
            turn(K, [(0.15, r + 0.05), (0.262, r + 0.05), (0.266, r + 0.045)], (c[0], 0, c[1]), Y * s, 28)
        # keeper with its bolts and a doubler round the eye of the arm, weld along the spacer block
        K.mat("castG")
        rbox(K, (4.70, s * 0.252, -2.03), (0.30, 0.026, 0.12), 0.006)
        rbox(K, (5.06, s * 0.250, -0.98), (0.10, 0.022, 0.34), 0.006)
        for p in ((4.60, -2.03), (4.70, -2.03), (4.80, -2.03), (5.06, -0.88), (5.06, -1.08)):
            witness(K, (p[0], s * 0.263, p[1]), Y * s, 0.036)
        K.mat("steelD")
        for a, b in (((3.98, -2.06), (4.22, -2.06)), ((4.62, -2.34), (4.90, -2.34))):
            K.tube((a[0], s * 0.187, a[1]), (b[0], s * 0.187, b[1]), 0.012, 6)
    K.mat("castG")
    rbox(K, (4.46, 0, -2.18), (0.30, 0.38, 0.32), 0.04)
    rbox(K, (4.75, 0, -2.42), (0.3, 0.38, 0.16), 0.02)
    K.mat("steel")
    rbox(K, (4.51, 0, -1.93), (0.46, 0.384, 0.20), 0.012)  # block under the skirt, with its grid of ribs
    for x in (4.30, 4.43, 4.59, 4.72):
        rbox(K, (x, 0, -1.817), (0.026, 0.372, 0.034), 0.004)
    for y in (-0.176, 0.0, 0.176):
        rbox(K, (4.51, y, -1.819), (0.44, 0.024, 0.030), 0.004)
    K.mat("castG")
    rbox(K, (4.17, 0, -1.955), (0.24, 0.10, 0.07), 0.01)  # bar to the ball
    for y in (-0.145, 0.145):
        rbox(K, (4.20, y, -1.95), (0.10, 0.09, 0.10), 0.01)
    K.mat("qdChrome")
    turn(
        K,
        [(0.055 * math.sin(w), max(0.055 * math.cos(w), 1e-3)) for w in np.linspace(-1.57, 1.57, 9)],
        (4.05, 0, -1.93),
        Z,
        20,
    )
    K.mat("steelD").tube((3.985, -0.19, -2.07), (3.985, 0.19, -2.07), 0.062, 24)
    K.mat("steel")
    rbox(K, (4.72, 0, -1.53), (0.32, 0.17, 0.2), 0.02)
    rbox(K, (4.53, 0, -1.53), (0.07, 0.13, 0.14), 0.012)  # tongue
    K.mat("steelD")
    rbox(K, (4.83, 0, -1.5), (0.09, 0.3, 0.32), 0.012)
    K.mat("zinc")
    for y in (-0.12, 0.12):
        for z in (-1.61, -1.39):
            nut(K, (4.785, y, z), -X, 0.032, 0.3)
    # flap below the nose with its two hinge knuckles
    K.mat("clampL")
    punched(K, slot2((0, 0.24), 0.62, 0.46, 0.02), [], (5.20, 0, -3.02), -Y, unit(V(-0.42, 0, -0.9)), 0.02)
    for y in (-0.28, 0.28):
        K.beam((5.19, y, -3.04), (5.01, y, -3.43), 0.02, 0.05, up=X)
    K.mat("steelD")
    for y in (-0.2, 0.2):
        K.tube((5.21, y - 0.07, -3.01), (5.21, y + 0.07, -3.01), 0.026, 14)
        rbox(K, (5.26, y, -3.01), (0.10, 0.1, 0.03), 0.004)
    # pins
    for (x, z), r in (((5.27, -2.2), 0.075), ((5.2, -0.72), 0.07)):
        K.mat("qdChrome").tube((x, -0.40, z), (x, 0.40, z), r, 24)
        K.mat("steelD")
        for s in (-1, 1):
            turn(K, [(0.352, r + 0.035), (0.385, r + 0.035), (0.39, r + 0.028)], (x, 0, z), Y * s, 24)
            K.mat("zinc")
            screws(K, (x, s * 0.40, z), Y * s, r * 0.6, 4, 0.02)
            K.mat("steelD")
    # bright ribbed cylinder between the cheeks, ball on top, second cylinder below
    a, b = V(5.2, 0, -0.72), V(4.98, 0, -1.72)
    d = unit(b - a)
    L = float(np.linalg.norm(b - a))
    K.mat("steelD")
    turn(K, [(0.0, 0.1), (0.1, 0.12), (0.16, 0.12)], a, d, 28)
    K.mat("steel")
    prof = [(0.16, 0.105)]
    for i in range(11):
        x = 0.17 + i * 0.05
        prof += [(x, 0.105), (x + 0.008, 0.13), (x + 0.03, 0.13), (x + 0.038, 0.105)]
    turn(K, [*prof, (0.75, 0.105)], a, d, 28)
    K.mat("qdChrome")
    turn(K, [(0.75, 0.05), (L, 0.05)], a, d, 20)
    K.mat("castG")
    turn(K, [(-0.1, 0.075), (0.1, 0.075)], b, Y, 24)
    K.mat("qdChrome")
    ball = [(0.075 * math.sin(w), 0.075 * math.cos(w)) for w in np.linspace(-1.2, 1.57, 9)]
    turn(K, ball, (5.12, 0, -0.33), Z, 20)
    K.mat("steelD")
    turn(K, [(-0.1, 0.05), (-0.03, 0.05), (-0.03, 0.085), (0.0, 0.085)], (5.12, 0, -0.33), Z, 20)
    inside(
        K,
        qd_cylinder,
        (5.6, 0, -3.25),
        (4.95 - 5.6, 0, -2.42 + 3.25),
        (0, 1, 0),
        body=0.6,
        out=0.27,
        bore=0.062,
    )
    clevis(K, (5.6, 0, -3.25), (-0.5, 0, 0.6), Y, 0.055)
    # manifold, hoses to both cylinders, sensor box and its cable, grease lines
    ported(K, (5.6, 0.2, -0.62), (0.09, 0.2, 0.08), "castG", 2)
    for i, (end, y) in enumerate((((5.13, 0.13, -0.98), 0.17), ((5.07, 0.13, -1.38), 0.24))):
        jacketed(
            K,
            [(5.58 + 0.02 * i, y, -0.70), (5.56, y, -0.86 - 0.1 * i), (5.3, 0.17, end[2] - 0.1), end],
            0.017,
            0.07,
        )
    jacketed(
        K,
        [(5.62, 0.24, -0.70), (5.63, 0.27, -1.6), (5.6, 0.25, -2.5), (5.45, 0.12, -2.95)],
        0.017,
        0.15,
    )
    sleeved(
        K,
        [
            (5.6, -0.24, -0.4),
            (5.62, -0.26, -1.2),
            (5.4, -0.27, -1.75),
            (5.05, -0.27, -1.95),
            (4.86, -0.2, -1.62),
        ],
        0.016,
        0.15,
    )
    K.mat("steel")
    rbox(K, (5.64, -0.2, -0.33), (0.09, 0.16, 0.12), 0.008)
    K.mat("tubing")
    for i in range(3):
        y = -0.36 - 0.022 * i
        bent(
            K, [(5.7, y, -0.4), (5.7, y, -2.0), (5.55, y, -2.12 - 0.05 * i), (5.27, y, -2.2)], 0.006, 0.05, 8
        )
    # arms that carry the lid
    K.mat("castG")
    for y in (-0.31, 0.31):
        q = [
            (5.62, -0.5),
            (5.45, -0.5),
            (5.36, -0.1),
            (5.0, 0.14),
            (5.05, 0.21),
            (5.72, 0.37),
            (5.76, 0.28),
            (5.62, 0.05),
        ]
        punched(
            K,
            rounded(q, 0.03, 3),
            [ring2((5.52, 0.09), 0.06), ring2((5.53, -0.33), 0.045)],
            (0, y + 0.015, 0),
            X,
            Z,
            0.03,
        )


@part
def qd_lid(K, m="white"):
    """Armoured lid of a clamp, standing open as in all photos, also with a booster in place: outer edge up.
    Plate with clipped inner corners, rim, and a waffle of ribs with rounded pockets on the underside."""
    a, b = V(4.80, 0, 0.17), V(5.87, 0, 0.47)
    u = unit(b - a)
    n = np.cross(u, Y)
    n = n if n[2] > 0 else -n
    L = float(np.linalg.norm(b - a))
    e = -1.0 if np.cross(u, Y)[2] < 0 else 1.0  # so that the thickness goes down from the top face
    out = [(0, -0.47), (0.45, -0.625), (L, -0.625), (L, 0.625), (0.45, 0.625), (0, 0.47)]
    K.mat(m)
    punched(K, out, [], a, u, Y, -0.03 * e)
    foot = [(-0.055, -0.49), (0.43, -0.665), (L, -0.625), (L, 0.625), (0.43, 0.665), (-0.055, 0.49)]
    for k in range(6):  # rim: folded outwards on the three inner sides
        P, Q = (a + u * p + Y * q - n * 0.015 for p, q in (out[k], out[(k + 1) % 6]))
        R, S = (a + u * p + Y * q - n * 0.150 for p, q in (foot[k], foot[(k + 1) % 6]))
        K.slab([P, Q, S, R], 0.02)
        K.slab([R, S, Q, P], 0.004)
    K.mat("qdPlate")
    pockets = [slot2((0.42, y), 0.30, 0.46, 0.05) for y in (-0.29, 0.29)]
    pockets += [slot2((0.80, y), 0.30, 0.46, 0.05) for y in (-0.29, 0.29)]
    pockets += [slot2((0.13, 0), 0.14, 0.5, 0.05)]
    small = [(p * 0.985 + 0.01, q * 0.97) for p, q in out]
    punched(K, small, pockets, a - n * 0.115, u, Y, -0.02 * e)
    K.mat("steelD")
    for y in (0.0, -0.58, 0.58):
        K.beam(a + u * 0.27 + Y * y - n * 0.07, a + u * L * 0.98 + Y * y - n * 0.07, 0.025, 0.08, up=n)
    K.beam(a + u * 0.61 - Y * 0.6 - n * 0.07, a + u * 0.61 + Y * 0.6 - n * 0.07, 0.025, 0.08, up=n)
    K.beam(a + u * 0.24 - Y * 0.55 - n * 0.07, a + u * 0.24 + Y * 0.55 - n * 0.07, 0.025, 0.08, up=n)
    for p, q in ((L - 0.10, -0.42), (L - 0.10, 0.42), (0.20, 0.0)):
        hoist(K, a + u * p + Y * q, n)
    K.mat("rust")
    for y in (-0.31, 0.31):  # hinge blocks on the arms
        rbox(K, a + u * 0.62 + Y * y - n * 0.17, (0.3, 0.09, 0.09), 0.012)


@part
def qd_works(K):
    """Mechanism behind a hood's side door as seen through the open one: round grey disc, lever cut from thick
    plate, sloping arm with its pin. What they do is guessed (a balance wheel and link of the shield).
    x = along the hood from the door's front edge, z = height above the deck, plate middle at y = 0."""
    c = V(-0.09, 0, 1.67)
    K.mat("grey")
    turn(K, [(-0.05, 0.46), (-0.05, 0.50), (0.05, 0.50), (0.05, 0.46), (0.035, 0.45), (0.035, 0.0)], c, Y, 56)
    turn(K, [(-0.036, 0.0), (-0.036, 0.455), (-0.05, 0.46)], c, Y, 56)
    K.mat("steelD")
    turn(K, [(-0.32, 0.075), (0.075, 0.075), (0.09, 0.06)], c, Y, 28)
    K.mat("zinc")
    for y in (-1, 1):
        for k in range(8):
            w = math.pi * k / 4
            nut(K, c + V(0.135 * math.cos(w), y * 0.036, 0.135 * math.sin(w)), Y * y, 0.03, 0.4)
    # lever and arm: thick plates in a chipped grey
    q = [(0.20, 1.60), (0.27, 1.66), (0.80, 1.72), (0.96, 1.60), (0.86, 1.44), (0.62, 1.40), (0.48, 1.32)]
    q += [(0.52, 1.02), (0.40, 0.98), (0.30, 1.10), (0.24, 1.42)]
    q = rounded(q, [0.05, 0.05, 0.08, 0.08, 0.06, 0.05, 0.05, 0.05, 0.05, 0.06, 0.06], 4)
    hole = rounded([(0.38, 1.46), (0.44, 1.60), (0.72, 1.63), (0.74, 1.53), (0.50, 1.47)], 0.03, 3)
    K.mat("qdPlate")
    punched(
        K,
        q,
        [hole, ring2((0.29, 1.56), 0.035, 16), ring2((0.42, 1.06), 0.035, 16)],
        (0, 0.135, 0),
        X,
        Z,
        0.045,
    )
    a = [(-0.02, 0.30), (0.10, 0.22), (0.34, 0.30), (0.98, 1.38), (0.94, 1.52), (0.80, 1.56), (0.66, 1.42)]
    for y in (-0.10, 0.20):
        punched(K, rounded(a, 0.07, 4), [ring2((0.42, 0.70), 0.05, 20)], (0, y, 0), X, Z, 0.045)
    for x, z, r in (
        (0.29, 1.56, 0.034),
        (0.42, 1.06, 0.034),
        (0.42, 0.70, 0.05),
        (0.86, 1.46, 0.045),
        (0.12, 0.34, 0.05),
    ):
        K.mat("qdChrome").tube((x, -0.19, z), (x, 0.24, z), r, 20)
        K.mat("steelD")
        for e, y in ((1, 0.21), (-1, -0.15)):
            turn(K, [(0.0, 1.7 * r), (0.018, 1.7 * r), (0.022, 1.5 * r)], (x, y, z), Y * e, 24)
            K.mat("zinc")
            screws(K, (x, y + e * 0.03, z), Y * e, 0.6 * r, 4, 0.012)
            K.mat("steelD")
    # foot bearing on the deck, damper beside the arm, tubes on the wall behind
    rbox(K, (0.12, 0.03, 0.02), (0.42, 0.52, 0.04), 0.004)
    for y in (-0.15, 0.21):
        punched(
            K,
            rounded([(-0.08, 0.04), (0.32, 0.04), (0.22, 0.42), (0.02, 0.42)], [0, 0, 0.09, 0.09], 5),
            [],
            (0, y, 0),
            X,
            Z,
            0.03,
        )
    for x in (-0.05, 0.29):
        for y in (-0.2, 0.26):
            witness(K, (x, y, 0.04), Z, 0.036)
    inside(K, qd_cylinder, (0.72, -0.26, 0.12), (-0.05, 0, 1.0), (0, 1, 0), body=0.75, out=0.42, bore=0.055)
    K.mat("steelD")
    rbox(K, (0.72, -0.26, 0.05), (0.2, 0.16, 0.1), 0.006)
    ported(K, (0.55, -0.32, 0.55), (0.16, 0.06, 0.07), "castG", 3)
    for i in range(3):
        K.mat("tubing")
        bent(
            K,
            [
                (0.50 + 0.05 * i, -0.32, 0.60),
                (0.50 + 0.05 * i, -0.32, 0.8 + 0.03 * i),
                (-0.2, -0.32, 0.8 + 0.03 * i),
                (-0.2, -0.32, 0.03),
            ],
            0.006,
            0.04,
            8,
        )
    jacketed(
        K, [(0.62, -0.32, 0.50), (0.66, -0.34, 0.3), (0.74, -0.34, 0.24), (0.74, -0.30, 0.32)], 0.012, 0.05
    )


@part
def qd_rear(K):
    """Behind the carriage: elbow and riser of the large line down through the deck, two smaller lines beside it,
    bracket of the drive cylinders, junction boxes on a frame (all guessed). Deck at z = -1.05."""
    K.mat("tubing")
    K.pipe([(3.13, 0, 0), (4.0, 0, 0), (4.0, 0, -1.05)], 0.17, 36, 1.5)
    for p, d in (((3.68, 0, 0), X), ((4.0, 0, -0.32), Z), ((3.30, 0, 0), X)):
        weld(K, p, d, 0.17, 0.014)
    inside(K, parts.flange, (4.0, 0, -0.72), (0, 0, 1), k=0.68, m="qdAlu")
    K.mat("steelD")
    turn(K, [(0, 0.33), (0.03, 0.33), (0.03, 0.2), (0.12, 0.19)], (4.0, 0, -1.05), Z, 40)
    for k in range(12):
        w = 2 * math.pi * k / 12
        witness(K, (4.0 + 0.285 * math.cos(w), 0.285 * math.sin(w), -1.02), Z, 0.032)
    for s in (-1, 1):
        K.mat("tubing")
        K.pipe(
            [
                (3.82, s * 0.36, -0.435),
                (4.0, s * 0.36, -0.435),
                (4.0, s * 0.62, -0.435),
                (4.0, s * 0.62, -1.05),
            ],
            0.044,
            16,
        )
        inside(K, parts.lever_valve, (4.0, s * 0.62, -0.74), (0, 0, 1), (0, s, 0), k=1.7)
        K.mat("steelD")
        turn(K, [(0, 0.12), (0.02, 0.12), (0.02, 0.06), (0.05, 0.05)], (4.0, s * 0.62, -1.05), Z, 24)
        # frame with boxes
        K.mat("black")
        rbox(K, (4.3, s * 0.95, 0.0), (0.08, 0.08, 2.1), 0.006)
        rbox(K, (4.3, s * 0.95, -1.035), (0.24, 0.24, 0.03), 0.004)
        inside(K, parts.junction_box, (4.255, s * 0.95, 0.30), (-1, 0, 0), k=0.9)
        inside(K, parts.junction_box, (4.255, s * 0.95, -0.32), (-1, 0, 0), k=0.75)
        for y in (-0.05, 0.05):
            cable(K, (4.2, s * 0.95 + y, -0.52), (3.6, s * 0.62 + y, -0.98), 0.12, 0.011, 8)
            cable(K, (4.2, s * 0.95 + y, 0.04), (4.2, s * 0.95 + y, -0.14), 0.01, 0.011, 8)
    K.mat("black")
    K.beam((4.3, -0.95, 0.9), (4.3, 0.95, 0.9), 0.08, 0.08)
    K.beam((4.3, -0.95, 0.62), (4.3, 0.95, 0.62), 0.05, 0.05)
    rbox(K, (4.27, 0, -0.36), (0.1, 0.62, 0.22), 0.01)
    K.beam((4.3, -0.95, -0.36), (4.3, 0.95, -0.36), 0.08, 0.12)
    for s in (-1, 1):
        clevis(K, (4.18, s * 0.16, -0.36), -X, Z, 0.05)


@part
def ring_bay(K):
    """Wall of the deck opening between two clamps: cream bolted plate with one rusty slot, triangular ribs over
    the gutter at its foot (seen from above in the photos); ring main with collars, bracket and a branch
    (guessed). x = distance from the axis, z from the deck's edge."""
    K.mat("concL")
    q = rounded([(-0.40, -3.35), (0.40, -3.35), (0.40, -0.20), (-0.40, -0.20)], 0.04, 3)
    holes = [slot2((0.05, -1.32), 0.56, 0.11, 0.02)]
    punched(K, q, holes, (5.735, 0, 0), Y, Z, 0.035)
    K.mat("rust")
    rbox(K, (5.785, 0.05, -1.32), (0.02, 0.60, 0.15), 0.002)
    for z in (-1.262, -1.378):
        rbox(K, (5.742, 0.05, z), (0.03, 0.56, 0.008), 0.001)
    K.mat("black")
    rbox(K, (5.772, 0.05, -1.335), (0.01, 0.50, 0.05), 0.002)
    K.mat("concL")
    for y in (-0.42, 0.0, 0.42):  # ribs of the gutter
        r = math.hypot(5.70, y) - 5.70
        punched(
            K,
            [(5.17 - r, -3.685), (5.735 - r, -3.685), (5.735 - r, -3.16), (5.66 - r, -3.16)],
            [ring2((5.60, -3.52), 0.05, 14)],
            (0, y + 0.006, 0),
            X,
            Z,
            0.012,
        )
    K.slab([(5.18, -0.42, -3.60), (5.18, 0.42, -3.60), (5.18, 0.42, -3.69), (5.18, -0.42, -3.69)], 0.012)
    for y in (-0.35, 0.35):
        for z in np.arange(-3.25, -0.2, 0.58):
            witness(K, (5.735, y, z), -X, 0.034)
    a = [math.radians(w) for w in np.linspace(-9, 9, 9)]
    K.mat("tubing")
    sweep(K, np.array([(5.57 * math.cos(w), 5.57 * math.sin(w), -2.95) for w in a]), 0.06, 20)
    for w in (-4.5, 4.5):
        w = math.radians(w)
        turn(
            K,
            [(-0.012, 0.06), (-0.006, 0.066), (0.006, 0.066), (0.012, 0.06)],
            (5.57 * math.cos(w), 5.57 * math.sin(w), -2.95),
            V(-math.sin(w), math.cos(w), 0),
            24,
        )
    K.mat("castG")
    turn(K, [(-0.03, 0.078), (0.03, 0.078)], (5.57, 0, -2.95), Y, 24)
    rbox(K, (5.67, 0, -2.95), (0.14, 0.06, 0.07), 0.006)
    # branch with a valve and a nozzle towards the engines
    K.mat("tubing")
    K.pipe([(5.57, 0.16, -2.95), (5.57, 0.16, -2.6), (5.40, 0.16, -2.5)], 0.022, 14)
    inside(K, parts.lever_valve, (5.57, 0.16, -2.74), (0, 0, 1), (-1, 0, 0))
    K.mat("qdBrass")
    turn(
        K,
        [(0, 0.026), (0.04, 0.026), (0.07, 0.034), (0.09, 0.034)],
        (5.42, 0.16, -2.51),
        unit(V(-0.17, 0, 0.1)),
        14,
    )


# ---- one complete disconnect, connected


def disconnect(K, at, x, first):
    """Places the parts of one connected disconnect: at = middle of the mating face on the axis of the large
    coupling, x = direction away from the booster; first: which of the two hoods (mirrors the drop lines)."""
    x = unit(V(*x))
    y = np.cross(Z, x)

    def put(build, p=(0, 0, 0), ax=None, az=(0, 0, 1), k=1.0, **look):
        def turned(v):
            return x * v[0] + y * v[1] + Z * v[2]

        build(K, V(*at) + turned(p), turned(ax) if ax else x, turned(az), k, **look)

    put(qd_plate, ax=(-1, 0, 0))
    for build in (qd_head, qd_carriage, qd_lines, qd_under, qd_shield, qd_slide, qd_rear):
        put(build)
    k = 0.17 / 0.25
    put(parts.butterfly, (1.62, 0, 0), k=k)
    put(parts.stand, (1.62, 0, 0.56 * k), k=k)
    put(parts.spring_drive, (1.62, 0, 1.01 * k + 0.2 * 0.6), k=0.6)
    put(parts.flange, (3.12, 0, 0), k=k, m="qdAlu")
    for s in (-1, 1):
        put(qd_cylinder, (4.18, s * 0.16, -0.36), ax=(-1, 0, 0), body=1.28, out=0.8, bore=0.045)
        put(qd_drop, kind="braided" if (s > 0) == first else "foil", side=s)


# ---- the two rooms in the south legs


def lagged(K, pts, r, bend, m="qdLag", n=28, seam=0.85):
    """Insulated pipe in bright sheet metal: gores in the bends, overlapping seams on the straights."""
    q = curve(pts, bend, 0.105)
    A, B = frames(q)
    K.mat(m)
    sweep(K, q, r, n)
    K.mat("castG")
    last = 0.0
    for i in range(1, len(q) - 1):
        u, w = unit(q[i] - q[i - 1]), unit(q[i + 1] - q[i])
        last += float(np.linalg.norm(q[i] - q[i - 1]))
        if u @ w < 0.9995 or last > seam:
            turn(
                K,
                [(-0.006, r * 1.004), (-0.004, r + 0.006), (0.004, r + 0.006), (0.006, r * 1.004)],
                q[i],
                unit(u + w),
                n,
            )
            last = 0.0


def padded(K, o, d, r, h, seed=1, m="qdPad"):
    """Quilted insulation cushion: a body turned about d, r wide and h long, with folds and a drawstring."""
    o, d = V(*o), unit(V(*d))
    _, a, b = K._fr(o, o + d)
    rg = np.random.default_rng(seed)
    n = 60
    w = np.linspace(0, 2 * math.pi, n, False)
    fold = sum(rg.uniform(0.3, 1) * np.sin(k * w + rg.uniform(0, 6)) for k in (9, 14, 19, 23)) / 3
    prof = [
        (0.0, 0.55),
        (0.02, 0.84),
        (0.09, 0.96),
        (0.25, 1.0),
        (0.5, 1.02),
        (0.75, 1.0),
        (0.91, 0.96),
        (0.98, 0.84),
        (1.0, 0.55),
    ]
    v = []
    for t, e in prof:
        g = r * e * (1 + 0.022 * fold * (1 if 0.05 < t < 0.95 else 0.4))
        v += list(o + d * (t * h) + a * (np.cos(w) * g)[:, None] + b * (np.sin(w) * g)[:, None])
    m2 = len(prof)
    f = [
        (j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i)
        for j in range(m2 - 1)
        for i in range(n)
    ]
    K.mat(m).add(v, [*f, tuple(range(n)), tuple((m2 - 1) * n + i for i in range(n))])
    K.mat("steelD")
    for t in (0.14, 0.86):
        torus(K, o + d * h * t, d, r * 0.985, 0.006, 40, 5)


def strut(K, a, b, w=0.042, out=(0, -1, 0)):
    """Slotted channel from a to b, slots on the side out."""
    a, b, out = V(*a), V(*b), unit(V(*out))
    K.mat("castG").beam(a, b, w, w, up=out)
    u, L = unit(b - a), float(np.linalg.norm(b - a))
    K.mat("black")
    for t in np.arange(0.05, L - 0.03, 0.075):
        K.beam(
            a + u * (t - 0.018) + out * w * 0.51, a + u * (t + 0.018) + out * w * 0.51, 0.013, 0.002, up=out
        )


def flood(K, p, d):
    """Flood lamp: ribbed housing, bright panel, bracket. d = where it shines."""
    p, d = V(*p), unit(V(*d))
    K.mat("steelD")
    x = unit(np.cross(d, Z))
    y = np.cross(x, d)
    K.beam(p - d * 0.10, p, 0.30, 0.24, up=y)
    for i in range(6):
        K.beam(p - d * 0.14 + x * (i - 2.5) * 0.05, p - d * 0.10 + x * (i - 2.5) * 0.05, 0.008, 0.22, up=y)
    K.mat("castG").beam(p - d * 0.005, p + d * 0.008, 0.31, 0.25, up=y)
    K.mat("dial").beam(p + d * 0.004, p + d * 0.011, 0.25, 0.19, up=y)
    K.mat("steelD")
    for e in (-1, 1):
        K.beam(p - d * 0.05 + x * e * 0.165, p - d * 0.05 + x * e * 0.165 + Z * 0.2, 0.03, 0.006, up=x)
    K.beam(p - d * 0.05 - x * 0.165 + Z * 0.2, p - d * 0.05 + x * 0.165 + Z * 0.2, 0.03, 0.006, up=Z)


def room(K, w):
    """What both rooms have: steel at the back with bolts, joists under the ceiling, conduits, floor beam."""
    K.mat("dark")
    K.box((-w, 4.0, 0), (w, 4.1, 4.3))
    K.mat("steelD")
    for x in (-1.45, -0.55, 0.55, 1.45):
        K.ibeam((x, 3.7, 0.0), (x, 3.7, 4.28), 0.28, 0.3)
        K.mat("zinc")
        for z in np.arange(0.4, 4.2, 0.16):
            for e in (-0.09, 0.09):
                turn(K, [(0, 0.022), (0.014, 0.022), (0.02, 0.012)], (x + e, 3.545, z), -Y, 8)
        K.mat("steelD")
    for y in (0.6, 1.4, 2.2, 3.0):
        K.ibeam((-w, y, 4.14), (w, y, 4.14), 0.14, 0.26)
    K.mat("steelD").box((-w, 0.1, 0.0), (w, 4.0, 0.04))
    K.mat("castG")
    for i in range(3):
        bent(
            K,
            [
                (-1.75 + 0.12 * i, 3.3, 4.2),
                (-1.75 + 0.12 * i, 3.3, 2.9),
                (-1.95 + 0.12 * i, 3.2, 2.4),
                (-1.95 + 0.12 * i, 3.2, 0.05),
            ],
            0.026,
            0.25,
            10,
        )


@part
def leg_room_w(K):
    """West room of the south legs, read from photos of May 2026: bright vertical vessel under a quilted cushion,
    lagged cross pipe with a cushioned valve and its red drive, vent pipe, pots, black frame with clamps, tubes.
    x = along the wall from the middle of the opening, y = into the room, z from the floor. Depths are guessed."""
    room(K, 2.02)
    lagged(K, [(0.32, 1.5, 0.05), (0.32, 1.5, 2.5)], 0.335, 0.1, n=44)
    padded(K, (0.32, 1.5, 2.42), Z, 0.53, 0.54, 3)
    padded(K, (0.32, 1.5, 2.94), Z, 0.18, 0.20, 5)
    padded(K, (0.02, 1.6, 2.94), Z, 0.12, 0.12, 6)
    lagged(K, [(-2.0, 1.5, 2.2), (0.1, 1.5, 2.2)], 0.255, 0.1)
    lagged(K, [(0.5, 1.5, 2.2), (2.0, 1.5, 2.2)], 0.255, 0.1)
    for x, e in ((-0.02, -1), (0.66, 1)):
        K.mat("qdLag")
        turn(K, [(0, 0.335), (0.10, 0.27), (0.14, 0.258)], (x, 1.5, 2.2), X * e, 36)
    # valve in its cushion with yoke, positioner and red drive
    padded(K, (-1.38, 1.5, 2.2), X, 0.375, 0.60, 8)
    K.mat("castG")
    turn(
        K,
        [(0, 0.12), (0.05, 0.12), (0.05, 0.075), (0.26, 0.06), (0.26, 0.13), (0.30, 0.13)],
        (-1.08, 1.5, 2.55),
        Z,
        24,
    )
    for s in (-1, 1):
        q = rounded([(-0.17, 2.62), (0.17, 2.62), (0.12, 2.95), (-0.12, 2.95)], 0.03, 3)
        punched(K, q, [slot2((0, 2.78), 0.12, 0.16, 0.03)], (-1.08, 1.5 + s * 0.11, 0), X, Z, 0.014)
    inside(K, parts.spring_drive, (-1.08, 1.5, 3.32), (1, 0, 0), (0, 0, 1), k=0.72)
    inside(K, parts.transmitter, (-1.02, 1.22, 2.88), (0, -1, 0), (0, 0, 1), k=0.8)
    K.mat("steelD")
    rbox(K, (-0.98, 1.24, 3.02), (0.24, 0.12, 0.17), 0.02)
    for i in range(4):
        K.mat("tubing")
        bent(
            K,
            [
                (-1.2 + 0.07 * i, 1.2, 2.94 + 0.03 * i),
                (-1.2 + 0.07 * i, 1.05, 2.94 + 0.03 * i),
                (-1.4 - 0.03 * i, 1.05, 3.05),
                (-1.4 - 0.03 * i, 1.2, 3.28),
            ],
            0.006,
            0.05,
            8,
        )
    # vent pipe from the ceiling into a pot on the cross pipe, instrument post beside it
    K.mat("tubing")
    bent(K, [(-0.45, 1.3, 4.28), (-0.45, 1.3, 3.05), (-0.60, 1.36, 2.72)], 0.078, 0.35, 24)
    for z in (3.95, 3.3):
        weld(K, (-0.45, 1.3, z), Z, 0.078)
    padded(K, (-0.60, 1.42, 2.40), Z, 0.18, 0.36, 9)
    for z in (3.86, 3.62, 3.38):
        strut(K, (-0.66, 1.17, z), (-0.14, 1.17, z), 0.035)
        K.mat("zinc")
        for x in (-0.54, -0.36, -0.22):
            nut(K, (x, 1.15, z), -Y, 0.022, 0.8)
    strut(K, (-0.48, 0.95, 1.72), (-0.48, 0.95, 2.86), 0.07)
    inside(K, qd_cylinder, (-0.48, 0.86, 1.52), (0, 0, 1), (0, -1, 0), body=0.34, out=0.16, bore=0.035)
    K.mat("tubing")
    for x in (-0.62, -0.57, -0.34, -0.28):
        bent(
            K,
            [(x, 1.12, 4.28), (x, 1.12, 2.9), (x * 0.6 - 0.19, 0.95, 2.6), (x * 0.6 - 0.19, 0.95, 1.6)],
            0.007,
            0.1,
            8,
        )
        for z in (2.62, 2.05):
            K.beam((-0.62, 0.93, z), (-0.32, 0.93, z), 0.02, 0.012)
    # pots on the right, bent pipe in white, dark red frame
    for x, z in ((0.98, 2.42), (1.26, 2.42)):
        padded(K, (x, 1.42, z), Z, 0.105, 0.28, int(x * 100))
    K.mat("white")
    bent(
        K,
        [(1.26, 1.30, 2.74), (1.26, 1.22, 2.92), (1.42, 1.0, 2.88), (1.42, 1.0, 1.0), (1.8, 1.0, 0.92)],
        0.034,
        0.16,
        16,
    )
    K.mat("tubing")
    inside(K, parts.lever_valve, (1.26, 1.30, 2.80), (0, 0, 1), (0, -1, 0), k=1.6)
    K.mat("qdRed")
    K.beam((1.10, 1.9, 2.0), (1.10, 1.9, 4.28), 0.15, 0.15)
    K.beam((1.10, 1.9, 3.42), (2.0, 1.9, 3.42), 0.15, 0.13)
    for z in (3.55, 3.29):
        K.beam((1.10, 1.82, z), (1.34, 1.82, z), 0.012, 0.16)
    # drains under the cross pipe with small valves
    for x, wheel in ((-0.25, "steelD"), (0.98, "red")):
        K.mat("qdLag")
        turn(K, [(0, 0.17), (0.10, 0.10), (0.12, 0.06), (0.22, 0.06)], (x, 1.5, 1.98), -Z, 24)
        inside(K, parts.gate_valve, (x, 1.5, 1.62), (0, 0, 1), (0, -1, 0), k=0.5, wheel=wheel)
        K.mat("tubing").pipe(
            [(x, 1.5, 1.53), (x, 1.5, 1.3), (x + 0.3, 1.8, 1.3), (x + 0.3, 1.8, 0.05)], 0.045, 14
        )
    # black frame in front of the vessel with clamps, pads and cross tubes
    K.mat("black")
    K.beam((-1.9, 0.95, 1.54), (1.9, 0.95, 1.54), 0.12, 0.13)
    for x in (-1.28, -0.28, 0.95):
        K.beam((x, 0.95, 0.04), (x, 0.95, 1.5), 0.09, 0.09)
        K.beam((x, 0.95, 1.40), (x, 2.4, 1.40), 0.09, 0.09)
        rbox(K, (x, 0.95, 0.05), (0.22, 0.2, 0.025), 0.004)
    K.beam((-1.9, 0.98, 1.0), (-1.28, 0.98, 0.35), 0.08, 0.08)
    for x in (-0.05, 0.72):
        K.mat("castG")
        rbox(K, (x, 0.875, 1.54), (0.05, 0.04, 0.17), 0.004)
        K.mat("zinc")
        for z in (1.485, 1.595):
            nut(K, (x, 0.855, z), -Y, 0.024, 1.2)
    for x in (-1.28, -0.45, 0.34, 0.95, 1.55):
        strut(K, (x, 0.80, 0.3), (x, 0.80, 1.48), 0.042)
    K.mat("tubing")
    for z, r in ((1.30, 0.008), (1.255, 0.008), (1.21, 0.008), (1.12, 0.012), (0.98, 0.021)):
        K.tube((-1.85, 0.765, z), (1.9, 0.765, z), r, 10)
    K.mat("zinc")
    for x in (-1.28, -0.45, 0.34, 0.95, 1.55):
        for z in (1.33, 1.18, 1.07, 0.93):
            nut(K, (x, 0.775, z), -Y, 0.018, 0.6)
    for x, z1 in ((0.32, 1.52), (-0.72, 1.45), (1.2, 1.42)):  # stainless drops to small pads
        K.mat("tubing")
        bent(K, [(x, 0.84, z1), (x + 0.32, 0.84, z1), (x + 0.32, 0.84, 1.36)], 0.006, 0.03, 8)
        K.mat("castG")
        rbox(K, (x + 0.32, 0.84, 1.345), (0.15, 0.05, 0.03), 0.004)
    # low header with a white flange at its left end
    K.mat("tubing")
    bent(
        K,
        [(-1.45, 0.62, 1.83), (-1.45, 0.45, 1.83), (-1.45, 0.45, 0.72), (1.95, 0.45, 0.72)],
        0.038,
        0.13,
        16,
    )
    inside(K, parts.flange, (-1.45, 0.60, 1.83), (0, 1, 0), k=0.15, m="white", bolts=8)
    for x in (-0.95, 0.15, 1.2):
        K.mat("steelD")
        K.beam((x, 0.45, 0.04), (x, 0.45, 0.68), 0.05, 0.05)
        K.mat("castG")
        rbox(K, (x, 0.45, 0.695), (0.06, 0.12, 0.022), 0.003)
        K.mat("steelD")
    # pumps and pots low on the left
    for x, y, r, h in ((-1.55, 1.5, 0.16, 0.62), (-0.95, 1.6, 0.13, 0.5)):
        padded(K, (x, y, 0.75), Z, r, h, int(-x * 90))
        K.mat("steelD")
        turn(K, [(0, 0.2), (0.1, 0.2), (0.1, 0.12), (0.72, 0.12)], (x, y, 0.04), Z, 24)
    lagged(K, [(-2.0, 1.4, 1.0), (-1.62, 1.4, 1.0)], 0.09, 0.1, n=20)
    lagged(
        K, [(-1.45, 1.45, 1.32), (-1.2, 1.45, 1.36), (-1.05, 1.45, 1.2), (-1.05, 1.5, 0.3)], 0.05, 0.12, n=16
    )
    padded(K, (1.12, 1.35, 0.92), unit(V(0.2, 0, 1)), 0.13, 0.42, 14)
    flood(K, (0.75, 1.1, 3.86), (0, -1, -0.35))
    K.mat("white")
    rbox(K, (-0.62, 0.9, 4.12), (0.2, 0.16, 0.26), 0.01)


@part
def leg_room_e(K):
    """East room of the south legs, read from photos of May 2026: large lagged bends, orange drive, flood lamp,
    bolted beam, three transmitters with white cables, conduits. Axes as in leg_room_w; depths are guessed."""
    room(K, 2.05)
    # big bend: from the valve on the right to the left and down
    lagged(
        K, [(1.35, 1.5, 1.98), (0.15, 1.5, 1.98), (-0.75, 1.5, 1.62), (-0.95, 1.5, 0.05)], 0.285, 0.85, n=40
    )
    # riser that comes over from behind and joins it
    lagged(K, [(0.70, 2.9, 0.05), (0.70, 2.9, 2.95), (1.06, 1.5, 2.95), (1.06, 1.5, 2.1)], 0.20, 0.42, n=32)
    padded(K, (0.90, 2.05, 3.10), Z, 0.13, 0.26, 21)
    K.mat("tubing")
    turn(
        K,
        [(0, 0.03), (0.12, 0.03), (0.12, 0.05), (0.16, 0.05), (0.16, 0.022), (0.32, 0.022)],
        (0.90, 2.05, 3.34),
        Z,
        14,
    )
    padded(K, (1.33, 1.5, 1.98), X, 0.40, 0.55, 22)
    lagged(K, [(1.85, 1.5, 1.98), (2.05, 1.5, 1.98)], 0.285, 0.1, n=40)
    K.mat("castG")
    turn(K, [(0, 0.11), (0.3, 0.09), (0.3, 0.16), (0.34, 0.16)], (1.60, 1.5, 2.36), Z, 24)
    inside(K, parts.rack_drive, (1.60, 1.5, 2.96), (0, 1, 0), (0, 0, 1), k=1.0)
    # orange drive under the ceiling
    K.mat("orange")
    turn(K, [(0, 0.235), (1.0, 0.235)], (1.10, 1.25, 3.70), X, 40)
    for x in (1.10, 1.16):
        turn(K, [(0, 0.27), (0.022, 0.27)], (x, 1.25, 3.70), X, 40)
    K.mat("zinc")
    for k in range(14):
        w = 2 * math.pi * k / 14
        nut(K, (1.10, 1.25 + 0.252 * math.cos(w), 3.70 + 0.252 * math.sin(w)), -X, 0.024, 0.6)
    K.mat("tubing")
    K.tube((0.85, 0.98, 3.82), (2.0, 0.98, 3.82), 0.012, 10)
    # bolted beam across the room, columns with studs
    K.mat("castG")
    K.beam((-2.0, 1.95, 3.19), (2.0, 1.95, 3.19), 0.16, 0.2)
    K.mat("zinc")
    for x in np.arange(-1.9, 2.0, 0.24):
        for z in (3.13, 3.25):
            nut(K, (x, 1.87, z), -Y, 0.026, 0.3)
    K.mat("black")
    for x in (-0.15, 0.25):
        K.beam((x, 2.3, 0.04), (x, 2.3, 3.1), 0.26, 0.2)
        for z in np.arange(0.25, 3.0, 0.15):
            for e in (-0.08, 0.08):
                turn(K, [(0, 0.02), (0.012, 0.02), (0.018, 0.01)], (x + e, 2.2, z), -Y, 8)
    # three tappings on the bend, white cables to transmitters on a post
    for i in range(3):
        x = -0.10 + 0.12 * i
        K.mat("tubing")
        turn(K, [(0, 0.022), (0.03, 0.022), (0.03, 0.013), (0.10, 0.013)], (x, 1.42, 2.255), Z, 6)
        K.mat("white")
        z = 1.95 - 0.11 * i
        bent(
            K,
            [
                (x, 1.42, 2.35),
                (x + 0.02, 1.40, 2.62),
                (x + 0.30, 1.30, 2.60),
                (0.56 + 0.05 * i, 1.08, 2.1),
                (0.66, 1.0, z - 0.12),
                (0.92, 0.98, z),
            ],
            0.009,
            0.16,
            8,
        )
        K.mat("tubing")
        turn(
            K,
            [(-0.06, 0.02), (0.0, 0.02), (0.0, 0.045), (0.06, 0.045), (0.08, 0.03)],
            (0.98, 0.98, z),
            unit(V(1, -0.6, 0.35)),
            20,
        )
    strut(K, (1.06, 1.02, 1.3), (1.06, 1.02, 2.55), 0.05)
    # thin pipes and conduits
    K.mat("tubing")
    bent(K, [(0.70, 1.1, 3.3), (0.70, 1.1, 0.62), (0.85, 1.1, 0.52), (1.9, 1.1, 0.52)], 0.034, 0.14, 16)
    K.mat("castG")
    rbox(K, (0.70, 1.09, 1.42), (0.12, 0.1, 0.07), 0.006)
    for i in range(2):
        x = -0.45 - 0.14 * i
        K.mat("castG")
        bent(
            K, [(x, 1.75, 3.1), (x, 1.75, 2.75), (x - 0.20, 1.7, 2.35), (x - 0.20, 1.7, 0.05)], 0.024, 0.3, 12
        )
    K.tube((-2.0, 1.6, 3.42), (2.0, 1.6, 3.42), 0.021, 10)
    K.tube((-2.0, 2.0, 2.72), (2.0, 2.0, 2.72), 0.021, 10)
    K.mat("tubing")
    for i in range(3):
        bent(
            K,
            [
                (1.18, 0.98, 1.8 - 0.1 * i),
                (1.30, 0.98, 1.8 - 0.1 * i),
                (1.30 + 0.05 * i, 0.98, 1.32),
                (1.52, 0.98, 1.28 - 0.04 * i),
                (1.52, 0.98, 0.3),
            ],
            0.007,
            0.05,
            8,
        )
    # lower bend and pots
    lagged(K, [(1.7, 1.3, 0.98), (0.95, 1.3, 0.98), (0.45, 1.3, 0.70), (0.38, 1.3, 0.05)], 0.165, 0.45, n=30)
    padded(K, (-1.45, 1.2, 0.35), Z, 0.24, 0.42, 25)
    K.mat("steelD")
    turn(K, [(0, 0.26), (0.03, 0.26), (0.03, 0.15), (0.32, 0.15)], (-1.45, 1.2, 0.04), Z, 24)
    K.mat("tubing")
    turn(K, [(0, 0.13), (0.62, 0.13)], (-0.35, 1.1, 0.04), Z, 24)
    inside(K, parts.clamp_band, (-0.35, 1.1, 0.5), (0, 0, 1), k=0.13 / 0.25)
    K.pipe([(-1.2, 1.2, 0.55), (-0.75, 1.15, 0.55), (-0.35, 1.1, 0.78), (-0.35, 1.1, 0.6)], 0.05, 14)
    inside(K, parts.gate_valve, (-0.9, 1.17, 0.55), (1, -0.1, 0), (0, 0, 1), k=0.55)
    strut(K, (1.62, 0.7, 0.05), (1.62, 0.7, 1.6), 0.045)
    strut(K, (-1.85, 0.7, 0.05), (-1.85, 0.7, 2.2), 0.045)
    inside(K, parts.junction_box, (-1.85, 0.675, 1.55), (0, -1, 0), k=0.9)
    inside(K, parts.junction_box, (1.62, 0.675, 1.35), (0, -1, 0), k=0.6)
    flood(K, (0.52, 1.3, 3.80), (0, -1, -0.4))


@part
def leg_door(K, w=3.1):
    """Armoured leaf of a leg room: hinge at x = 0, outside at y = 0, inside towards +y. Inside: rows of plug
    welds, six latch dogs on a rod, handle, hooks; outside: two rails, handle; lifting eyes on top."""
    h, t = 3.92, 0.17
    K.mat("white")
    rbox(K, (w / 2, t / 2, h / 2), (w, t, h), 0.02)
    rbox(K, (0.09, t + 0.03, h / 2), (0.16, 0.07, h - 0.02), 0.012)  # folded edge at the hinge
    K.mat("grey")
    for z in (1.2, 2.55):
        rbox(K, (w / 2, -0.012, z), (w - 0.12, 0.03, 0.05), 0.004)
    for x in np.linspace(0.35, w - 0.55, 6):
        for z in np.linspace(0.2, h - 0.2, 12):
            turn(K, [(0, 0.022), (0.004, 0.022), (0.006, 0.014)], (x, t, z), Y, 8)
    # dogs with their guides on the free edge
    x = w - 0.24
    K.mat("grey")
    rbox(K, (x, t + 0.012, h / 2), (0.17, 0.026, h - 0.3), 0.004)
    K.mat("tubing").tube((x, t + 0.075, 0.25), (x, t + 0.075, h - 0.25), 0.014, 12)
    for z in np.linspace(0.32, h - 0.32, 6):
        K.mat("castG")
        for e in (-0.05, 0.05):
            rbox(K, (x, t + 0.065, z + e), (0.10, 0.09, 0.022), 0.004)
        K.mat("steelD")
        rbox(K, (x + 0.03, t + 0.075, z), (0.15, 0.05, 0.055), 0.008)
        K.mat("rust")
        turn(K, [(0, 0.022), (0.004, 0.022)], (x + 0.106, t + 0.075, z), X, 10)
        K.mat("zinc")
        for e in (-0.055, 0.055):
            nut(K, (x - 0.065, t + 0.025, z + e), Y, 0.024, 0.4)
    # handle: slanting lever, grip, hook and chain
    K.mat("grey")
    K.beam((x - 0.10, t + 0.06, 1.72), (x - 0.62, t + 0.06, 1.92), 0.035, 0.014, up=Y)
    bent(
        K,
        [(x - 0.16, t, 1.30), (x - 0.16, t + 0.07, 1.30), (x - 0.16, t + 0.07, 1.66), (x - 0.16, t, 1.66)],
        0.012,
        0.03,
        10,
    )
    torus(K, (x - 0.55, t + 0.035, 2.35), X, 0.045, 0.010, 18, 7)
    for i in range(9):  # chain on its hook
        torus(
            K,
            (x - 0.45 + 0.004 * (i % 2), t + 0.02, 2.28 - 0.045 * i),
            X if i % 2 else Y,
            0.022,
            0.005,
            12,
            5,
        )
    bent(
        K,
        [(x - 0.1, 0, 1.55), (x - 0.1, -0.075, 1.55), (x - 0.1, -0.075, 2.0), (x - 0.1, 0, 2.0)],
        0.014,
        0.035,
        10,
    )
    # hinges
    for z in (0.45, 1.25, 2.05, 2.85, 3.55):
        K.mat("steelD")
        rbox(K, (0.03, -0.02, z), (0.20, 0.05, 0.26), 0.008)
        K.tube((-0.02, -0.03, z - 0.17), (-0.02, -0.03, z + 0.17), 0.045, 18)
        K.mat("zinc")
        nut(K, (-0.02, -0.03, z + 0.17), Z, 0.05, 0.3)
        for e in (-0.08, 0.08):
            nut(K, (0.09, -0.045, z + e), -Y, 0.03, 0.3)
    for x in (w * 0.36, w * 0.66):  # lifting eyes
        inside(K, parts.lifting_lug, (x, t / 2, h), (1, 0, 0), (0, 0, 1), k=0.62, m="white")
    K.mat("black").beam(
        (w / 2, t + 0.004, 0.06), (w / 2 - 0.001, t + 0.004, 0.0), w * 0.96, 0.012, up=Y
    )  # floor seal
