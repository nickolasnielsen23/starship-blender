"""Storage tanks in detail: shells with their weld seams and dirt, heads, saddles, legs, and everything bolted on.

Used like parts.py (same rules): a part is placed with name(K, at, x=, z=, k=, look...), and all copies share
their meshes. On a tank a part's origin lies on the shell, z points outwards and x along the tank (up on an
upright one). Shapes after ground-level and aerial photos of these tanks from March to December 2026.
Guessed: insides of the instrument cabinets, bolt counts, what the small ports are for."""

import contextlib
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
    corner_screws,
    fitting,
    line,
    nut,
    part,
    plate,
    rbox,
    screws,
    small_gauge,
    studs,
    torus,
    turn,
)

COL.update(
    {
        # paint of the shells. Tones are set per vertex: 0.5 is clean paint, lower is dirt
        "tkWhite": (0.88, 0.88, 0.87),
        "tkIvory": (0.88, 0.83, 0.77),
        "tkBeige": (0.86, 0.79, 0.70),
        "tkLinen": (0.83, 0.74, 0.63),
        "tkRun": (0.70, 0.61, 0.50),  # dirt that has run down from a fitting
        "tkRust": (0.47, 0.27, 0.15),
        "tkBare": (0.56, 0.52, 0.46),  # dull stainless of the nozzles and expansion joints
        "tkFoam": (0.72, 0.50, 0.22),  # cut end of pipe insulation
        "brass": (0.62, 0.47, 0.20),
    }
)
PAINT = materials.surf(0.42, 3.5, (0.03, 0.035, 0.05), 0.08, streak=0.12, part=(0.24, 0.0))
materials.SURF.update(
    {
        **{name: PAINT for name in ("tkWhite", "tkIvory", "tkBeige", "tkLinen")},
        "tkRun": materials.surf(0.75, 0.5, (0.10, 0.11, 0.12), 0.08, part=(0.38, 0.0)),
        "tkRust": materials.surf(0.85, 0.3, (0.25, 0.20, 0.15), 0.08, part=(0.25, 0.0)),
        "tkBare": materials.surf(
            0.44, 1.2, (0.10, 0.10, 0.10), 0.12, metal=0.45, streak=0.12, part=(0.08, 0.03)
        ),
        "tkFoam": materials.surf(0.90, 0.3, (0.14, 0.14, 0.12), 0.05),
        "brass": materials.surf(0.34, 0.6, (0.07, 0.07, 0.06), 0.10, metal=0.8, part=(0.10, 0.02)),
    }
)


def pose(at, x=(1, 0, 0), z=(0, 0, 1)):
    x = unit(V(*x))
    z = unit(V(*z) - x * (V(*z) @ x))
    M = np.eye(4)
    M[:3, :3] = np.array([x, np.cross(z, x), z]).T
    M[:3, 3] = at
    return M


@contextlib.contextmanager
def local(K, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0):
    """Work in a frame of one's own: origin at, axes x and z, scale k."""
    before = K.T
    M = pose(at, x, z)
    M[:3, :3] *= k
    K.T = before @ M
    yield
    K.T = before


def inside(K, piece, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0, **look):
    """Draw a part into the part that is being drawn."""
    with local(K, at, x, z, k):
        piece.draw(K, **look)


# ---- shells


class Shell:
    """Round shell of n flat sides: gives points that lie exactly on it. Lying along x, or upright along z.

    w = angle: from the top towards +y on a lying tank, from +x towards +y on an upright one.
    dents = (place along the axis, angle, radius, depth); dimples = the same in a head: (+1 or -1 for the end,
    y, z, radius, depth). Seams pull the plate in by a few millimetres."""

    def __init__(s, r, n=64, upright=False, seams=(), dents=(), dimples=()):
        s.r, s.n, s.upright, s.seams, s.dents = r, n, upright, sorted(seams), dents
        s.dimples = dimples

    def off(s, q, w):
        """How far the plate lies inside its true circle."""
        q, w = np.asarray(q, float), np.asarray(w, float)
        d = np.zeros(np.broadcast(q, w).shape)
        for c in s.seams:
            d = np.maximum(d, 0.0045 * np.clip((0.2 - np.abs(q - c)) / 0.17, 0, 1))
        for c, a, size, deep in s.dents:
            across = (np.mod(w - a + math.pi, 2 * math.pi) - math.pi) * s.r
            d = d + deep * np.exp(-((q - c) ** 2 + across**2) / size**2)
        return d

    def at(s, q, w, h=0.0):
        """Point at q along the axis and angle w, h above the plate."""
        half = math.pi / s.n
        d = s.r * math.cos(half) / math.cos(w % (2 * half) - half) - float(s.off(q, w)) + h
        a, b = d * math.cos(w), d * math.sin(w)
        return V(a, b, q) if s.upright else V(q, b, a)

    def out(s, w):
        a, b = math.cos(w), math.sin(w)
        return V(a, b, 0) if s.upright else V(0, b, a)

    def spot(s, q, w, h=0.0):
        """Where a fitting goes: keyword arguments for a part."""
        return {"at": s.at(q, w, h), "x": Z if s.upright else X, "z": s.out(w)}

    def skin(s, K, prof, tone):
        """The plate itself. prof: (place along the axis, radius); tone(q, w) -> 0..1."""
        q = np.array([p[0] for p in prof], float)
        r = np.array([max(p[1], 0.01) for p in prof], float)
        w = np.linspace(0, 2 * math.pi, s.n, False)
        Q, A = np.meshgrid(q, w, indexing="ij")
        R = r[:, None] - s.off(Q, A) * (r[:, None] > 0.97 * s.r)
        a, b = R * np.cos(A), R * np.sin(A)
        v = np.stack([a, b, Q] if s.upright else [Q, b, a], -1).reshape(-1, 3)
        for e, y, z, size, deep in s.dimples:
            far = (v[:, 0] - q.mean()) * e > (q.max() - q.min()) * 0.4
            v[:, 0] -= e * far * deep * np.exp(-((v[:, 1] - y) ** 2 + (v[:, 2] - z) ** 2) / size**2)
        n, m = s.n, len(q)
        f = [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(m - 1)
            for i in range(n)
        ]
        f += [tuple(range(n)), tuple((m - 1) * n + i for i in range(n))]
        K.add(v, f, np.clip(tone(Q, A), 0, 1).ravel().tolist())

    def rings(s, a, b, seams, extra=2, seed=0):
        """Places along the cylinder from a to b where the plate needs vertices."""
        rg = np.random.default_rng(seed)
        q = {a, b}
        for c in seams:
            q |= {c + d for d in (-0.2, -0.03, 0.03, 0.2) if a < c + d < b}
        for c, _, size, _ in s.dents:
            q |= {c + size * d for d in (-1.8, -1.1, -0.55, 0, 0.55, 1.1, 1.8)}
        ends = [a, *seams, b]
        for c, d in zip(ends, ends[1:]):
            if d - c > 1:
                q |= set((c + (d - c) * np.sort(rg.uniform(0.15, 0.85, extra))).tolist())
        return sorted(q)

    def girth(s, K, q, h=0.006, half=0.016, tone=0.42, r=None):
        """Weld bead round the shell at q; r = radius if it lies on a head."""
        rr = s.r - float(s.off(q, 0.0)) if r is None else r
        w = np.linspace(0, 2 * math.pi, s.n, False)
        v = [
            (
                V(d * math.cos(a), d * math.sin(a), q + e)
                if s.upright
                else V(q + e, d * math.sin(a), d * math.cos(a))
            )
            for e, d in ((-half, rr - 0.001), (-half * 0.4, rr + h), (half * 0.4, rr + h), (half, rr - 0.001))
            for a in w
        ]
        n = s.n
        f = [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(3)
            for i in range(n)
        ]
        K.add(v, f, [tone] * len(v))

    def along(s, K, q0, q1, w, h=0.006, tone=0.42):
        """Weld bead along the shell from q0 to q1."""
        steps = [q0, q0 + 0.2, q1 - 0.2, q1] if q1 - q0 > 0.6 else [q0, q1]
        bead(K, [s.at(q, w) for q in steps], [s.out(w)] * len(steps), h, tone=tone)

    def wrap(s, K, q, w, rows, t, tone=0.5, steps=1):
        """Plate of thickness t bent onto the shell round the place q, w.

        rows: (distance round the shell, from, to along the axis): the outline, row by row."""
        v, f, m = [], [], steps + 1
        for a, lo, hi in rows:
            for h in (-0.012, t):
                v += [s.at(q + lo + (hi - lo) * i / steps, w + a / s.r, h) for i in range(m)]
        k = 2 * m
        for j in range(len(rows) - 1):
            a, b = j * k, (j + 1) * k
            for i in range(steps):
                f.append((a + m + i, a + m + i + 1, b + m + i + 1, b + m + i))
            f += [(a, a + m, b + m, b), (a + m - 1, a + k - 1, b + k - 1, b + m - 1)]
        e = (len(rows) - 1) * k
        for i in range(steps):
            f += [(i, i + 1, m + i + 1, m + i), (e + i, e + i + 1, e + m + i + 1, e + m + i)]
        K.add(v, f, [tone] * len(v))

    def disc(s, K, q, w, size, t, tone=0.5, n=14):
        """Round plate on the shell."""
        a = [-math.cos(math.pi * i / n) for i in range(n + 1)]
        s.wrap(
            K,
            q,
            w,
            [
                (size * u, -size * math.sqrt(max(1 - u * u, 1e-6)), size * math.sqrt(max(1 - u * u, 1e-6)))
                for u in a
            ],
            t,
            tone,
        )

    def pad(s, K, q, w, half_round, half_along, t, r=0.08, tone=0.5):
        """Plate with round corners: half its size round the shell and along it."""
        c = [(1 - math.cos(a), math.sin(a)) for a in np.linspace(0, math.pi / 2, 4)]
        side = [(-half_round + r * u, half_along - r + r * v) for u, v in c]
        n = max(1, round(2 * (half_round - r) / 0.3))
        mid = [(-half_round + r + 2 * (half_round - r) * i / n, half_along) for i in range(1, n)]
        rows = [*side, *mid, *((-a, h) for a, h in reversed(side))]
        s.wrap(K, q, w, [(a, -h, h) for a, h in rows], t, tone)

    def runs(self, K, q, w, spread, length, count, seed, m="tkRun", width=0.012):
        """Thin dirt runs that start at a fitting and end in a point, straight down."""
        rg = np.random.default_rng(seed)
        K.mat(m)
        for i in range(count):
            e = spread * ((i + 0.5) / count * 2 - 1) + rg.uniform(-0.02, 0.02)
            long, half = length * rg.uniform(0.35, 1.0), width * rg.uniform(0.5, 1.2)
            v = []
            for u in (0, 0.15, 0.5, 0.8, 1.0):
                b = half * (1 - u) ** 0.6 + 0.0015
                x = e + 0.008 * math.sin(5 * u + i)
                for side in (-b, b):
                    if self.upright:
                        v.append(self.at(q - long * u, w + (x + side) / self.r, 0.0025))
                    else:
                        v.append(
                            self.at(q + x + side, w + math.copysign(long * u / self.r, math.sin(w)), 0.0025)
                        )
            K.add(
                v,
                [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(4)],
                [0.15, 0.15, 0.3, 0.3, 0.5, 0.5, 0.75, 0.75, 1, 1],
            )


def bead(K, P, N, h=0.006, half=0.015, closed=False, tone=0.42):
    """Weld bead along points P that lie on a surface with the normals N."""
    P, N = [V(*p) for p in P], [unit(V(*n)) for n in N]
    v, m = [], len(P)
    for i, (p, n) in enumerate(zip(P, N)):
        a, b = (P[(i - 1) % m], P[(i + 1) % m]) if closed else (P[max(i - 1, 0)], P[min(i + 1, m - 1)])
        e = unit(np.cross(n, b - a))
        v += [
            p - e * half - n * 0.001,
            p - e * half * 0.4 + n * h,
            p + e * half * 0.4 + n * h,
            p + e * half - n * 0.001,
        ]
    f = []
    for i in range(m if closed else m - 1):
        a, b = 4 * i, 4 * ((i + 1) % m)
        f += [(a + k, a + k + 1, b + k + 1, b + k) for k in range(3)]
    K.add(v, f, [tone] * len(v))


def dished(r, crown, knuckle, a=7, b=6):
    """Dished head: [(distance from its tip, radius)] of a crown of one radius and a knuckle of another."""
    phi = math.asin((r - knuckle) / (crown - knuckle))
    deep = crown - (crown - knuckle) * math.cos(phi)
    out = [(crown * (1 - math.cos(t)), crown * math.sin(t)) for t in np.linspace(0.004, phi, a)]
    return out + [
        (deep - knuckle * math.cos(t), r - knuckle + knuckle * math.sin(t))
        for t in np.linspace(phi, math.pi / 2, b + 1)[1:]
    ]


def oval(r, deep, n=11):
    """Elliptical head: [(distance from its tip, radius)]."""
    return [
        (deep * (1 - math.sin(t)), max(r * math.cos(t), 0.01)) for t in np.linspace(math.pi / 2 - 0.01, 0, n)
    ]


def depth(head, radius):
    """Distance of a head's surface from its tip, at a distance from the axis."""
    return float(np.interp(radius, [p[1] for p in head], [p[0] for p in head]))


def grime(seed, base=0.6, strong=0.45):
    """Tones of a lying shell: darker underneath, with streaks that run down from the shoulder."""

    def tone(Q, W):
        rg = np.random.default_rng(seed)
        down = (1 - np.cos(W)) / 2
        column = rg.random(Q.shape[0])[:, None] ** 2.4
        start = rg.uniform(0.12, 0.45, Q.shape[0])[:, None]
        fleck = rg.uniform(-0.05, 0.05, Q.shape)
        return base + fleck - 0.16 * down**2 - strong * column * np.clip((down - start) / 0.35, 0, 1)

    return tone


def weather(seed, top, base=0.6, strong=0.4):
    """Tones of an upright shell: streaks down from the shoulder and the seams, splashed dirt at the foot."""

    def tone(Q, W):
        rg = np.random.default_rng(seed)
        n = Q.shape[1]
        column = rg.random(n)[None, :] ** 3
        start, long = rg.uniform(0.3, 1.0, n)[None, :] * top, rg.uniform(2, 9, n)[None, :]
        run = np.clip((start - Q) / 0.6, 0, 1) * np.clip((start + long - Q) / long, 0, 1) * (Q < start)
        run = run * np.clip(1 - (start - Q) / long, 0, 1)
        return base + rg.uniform(-0.045, 0.045, Q.shape) - strong * column * run

    return tone


# ---- on the shell


@part
def tk_lug(K, m="tkWhite", r=3.05):
    """Lifting lug on the shoulder of a long tank: bent pad, plate across the tank that leans uphill (+y), eye
    with cheek rings, weld beads, rust at the eye and dirt below."""
    s = Shell(r, 64)
    with local(K, (0, 0, -r)):
        K.mat(m)
        s.pad(K, 0, 0, 0.42, 0.27, 0.014, 0.12)
        s.runs(K, 0.0, -0.3 / r, 0.22, 0.8, 5, 3)
    v = [
        (-0.27, 0.0),
        (0.25, 0.0),
        (0.27, 0.05),
        (0.19, 0.36),
        (0.15, 0.42),
        (0.09, 0.44),
        (0.03, 0.42),
        (-0.01, 0.37),
        (-0.25, 0.06),
    ]
    n = len(v)
    K.mat(m).add(
        [(x, y, z) for x in (-0.02, 0.02) for y, z in v],
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )
    for e in (-1, 1):
        torus(K, (e * 0.021, 0.09, 0.32), X, 0.062, 0.012, 22, 6)
        bead(K, [(e * 0.022, y, 0.016) for y in (-0.27, 0, 0.25)], [(e, 0, 1)] * 3, 0.007)
        rbox(K, (e * 0.075, -0.06, 0.075), (0.11, 0.014, 0.13), 0.003)
    K.mat("tkRust")
    turn(K, [(-0.0225, 0.05), (0.0225, 0.05)], (0, 0.09, 0.32), X, 18)
    for e in (-1, 1):
        plate(K, (e * 0.0205, 0.075, 0.22), Y * 0.012, Z * 0.05, X * e, 0.001)


@part
def tk_caps(K, m="tkWhite"):
    """Six capped ports in an arc on the head of a long tank. Origin at the head's tip, x = outwards along the
    tank's axis, z = up. Each: weld ring, neck, cover with a rolled edge, warning plate, dirt below it."""
    head = dished(3.05, 5.9, 0.62)
    for i in range(6):
        a = math.radians(-34 + 13.6 * i)
        y, z = 2.05 * math.sin(a), 2.05 * math.cos(a)
        d = -depth(head, 2.05)
        K.mat(m)
        turn(
            K, [(d - 0.12, 0.185), (d + 0.03, 0.185), (d + 0.045, 0.168), (d + 0.12, 0.166)], (0, y, z), X, 28
        )
        turn(
            K,
            [(d + 0.12, 0.182), (d + 0.125, 0.187), (d + 0.158, 0.187), (d + 0.166, 0.178)],
            (0, y, z),
            X,
            28,
        )
        torus(K, (d + 0.166, y, z), X, 0.16, 0.004, 24, 5)
        K.mat("label")
        plate(K, (d + 0.166, y, z), Y * 0.06, Z * 0.038, X, 0.003)
        K.mat("red")
        for j, w in enumerate((0.05, 0.042, 0.046, 0.03)):
            plate(K, (d + 0.169, y, z + 0.024 - 0.016 * j), Y * w * 0.9, Z * 0.0035, X, 0.0008)
        K.mat("tkRust")
        torus(K, (d + 0.121, y, z), X, 0.172, 0.005, 10, 5, 150, 210)
        rg = np.random.default_rng(i)
        for j in range(4):  # runs down the head, which is nearly upright here
            e, long = -0.12 + 0.08 * j + rg.uniform(-0.02, 0.02), rg.uniform(0.3, 1.1)
            v = []
            for u in (0, 0.3, 0.7, 1):
                zz = z - 0.17 - long * u
                dd = -depth(head, math.hypot(y + e, zz)) + 0.003
                v += [(dd, y + e + k * (0.011 * (1 - u) + 0.001), zz) for k in (-1, 1)]
            K.mat("tkRun").add(
                v,
                [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(3)],
                [0.2, 0.2, 0.4, 0.4, 0.7, 0.7, 1, 1],
            )


@part
def tk_port(K, m="tkWhite", R=0.1, h=0.14):
    """Small capped port: pad, weld, neck, screwed cap with a chain, red tag."""
    K.mat(m)
    turn(
        K,
        [(-0.05, R * 1.9), (0.008, R * 1.9), (0.012, R * 1.85), (0.012, R * 1.16), (0.024, R), (h, R)],
        d=Z,
        n=28,
    )
    turn(
        K,
        [(h - 0.035, R * 1.12), (h - 0.03, R * 1.18), (h + 0.02, R * 1.18), (h + 0.028, R * 1.08)],
        d=Z,
        n=28,
    )
    K.mat("zinc")
    screws(K, (0, 0, h + 0.026), Z, R * 0.82, 6, 0.02)
    torus(K, (0, 0, h - 0.045), Z, R * 1.02, 0.005, 20, 6)
    parts.cable(K, (-R * 1.0, 0, h - 0.045), (-R * 0.7, 0, h + 0.03), -0.04, 0.004, 6, 6, (-0.05, 0, 0))
    K.mat("red")
    rbox(K, (-R * 1.35, 0, 0.02), (0.05, 0.075, 0.006), 0.001)


@part
def tk_trunnion(K, m="tkWhite", R=0.2):
    """Lifting trunnion: square pad with round corners, tube with ribs, wide end plate."""
    K.mat(m)
    rbox(K, (0, 0, 0.0), (R * 4.2, R * 3.7, 0.05), 0.012)
    turn(K, [(0.02, R * 1.12), (0.035, R * 1.0), (0.30, R), (0.33, R * 1.06)], d=Z, n=32)
    turn(K, [(0.30, R * 1.45), (0.306, R * 1.5), (0.33, R * 1.5), (0.336, R * 1.45)], d=Z, n=36)
    torus(K, (0, 0, 0.338), Z, R * 0.6, 0.006, 24, 6)
    for i in range(8):
        a = math.pi * i / 4
        c = V(math.cos(a), math.sin(a), 0)
        K.beam(c * R * 1.22 + Z * 0.02, c * R * 1.02 + Z * 0.17, 0.09 if i % 2 else 0.06, 0.012, up=c)
    K.mat("tkRust")
    turn(K, [(0.336, 0.045), (0.3375, 0.045)], d=Z, n=14)


@part
def tk_burst(K, m="tkIvory"):
    """Lift plate of the vacuum space: square pad, collar, round cover held by three clips, yellow label, wire."""
    K.mat(m)
    rbox(K, (0, 0, 0.0), (0.98, 0.98, 0.05), 0.012)
    turn(K, [(0.02, 0.40), (0.035, 0.375), (0.13, 0.37)], d=Z, n=40)
    turn(
        K,
        [(0.135, 0.42), (0.15, 0.435), (0.168, 0.435), (0.18, 0.415), (0.186, 0.30), (0.188, 0.1)],
        d=Z,
        n=44,
    )
    K.mat("rubber")
    turn(K, [(0.128, 0.395), (0.136, 0.395)], d=Z, n=36)
    K.mat("yellow")
    plate(K, (0, 0, 0.187), X * 0.13, Y * 0.17, Z, 0.003)
    K.mat("rubber")
    for i in range(4):
        plate(K, (0.08 - 0.05 * i, 0, 0.19), X * 0.011, Y * (0.12 if i % 2 else 0.14), Z, 0.001)
    K.mat("zinc")
    for i in range(3):
        a = 2.1 * i + 0.4
        c = V(math.cos(a), math.sin(a), 0)
        K.beam(c * 0.47 + Z * 0.02, c * 0.47 + Z * 0.19, 0.04, 0.006, up=c)
        K.beam(c * 0.47 + Z * 0.188, c * 0.38 + Z * 0.192, 0.04, 0.006)
        nut(K, c * 0.455 + Z * 0.19, Z, 0.02, 0.4)
    parts.cable(K, (-0.40, 0.1, 0.17), (-0.47, 0.25, 0.03), 0.08, 0.003, 6, 8, (0, 0, 0.05))


@part
def tk_step(K, m="black"):
    """Clip on an upright shell: welded stud plate and a short dark channel across, with its two bolts."""
    K.mat("tkWhite")
    rbox(K, (0, 0, 0.0), (0.12, 0.26, 0.022), 0.004)
    K.mat(m)
    rbox(K, (0, 0, 0.045), (0.012, 0.30, 0.07), 0.002)
    rbox(K, (0.022, 0, 0.076), (0.05, 0.30, 0.010), 0.002)
    K.mat("zinc")
    for y in (-0.09, 0.09):
        nut(K, (0.007, y, 0.045), X, 0.022, 0.4)


@part
def tk_studpair(K, m="tkWhite"):
    """Pair of welded bosses with screwed ends, 0.42 m apart, for a ladder that is not mounted."""
    for y in (-0.21, 0.21):
        K.mat(m)
        turn(
            K,
            [(-0.02, 0.075), (0.008, 0.075), (0.012, 0.05), (0.07, 0.048), (0.076, 0.042)],
            (0, y, 0),
            Z,
            18,
        )
        K.mat("zinc")
        nut(K, (0, y, 0.076), Z, 0.034, 0.3)


@part
def tk_nameplate(K, m="tkWhite"):
    """Maker's plate with the capacity plate below it, on two posts."""
    parts.nameplate.draw(K, m)
    K.mat("label")
    rbox(K, (0, -0.17, 0.064), (0.24, 0.09, 0.004), 0.001)
    K.mat("red")
    plate(K, (0, -0.15, 0.066), X * 0.1, Y * 0.008, Z, 0.001)
    K.mat("rubber")
    for i in range(3):
        plate(K, (-0.01 * i, -0.172 - 0.013 * i, 0.066), X * (0.09 - 0.01 * i), Y * 0.003, Z, 0.001)


SEGMENTS = {"0": "abcdef", "2": "abged", "3": "abgcd", "4": "fgbc"}


@part
def tk_diamond(K, marks="240"):
    """Hazard diamond: four coloured squares with the health, fire and reaction numbers. z = outwards, y = up."""
    q = 0.1
    K.mat("label")
    e, f = V(1, 1, 0) / math.sqrt(2), V(-1, 1, 0) / math.sqrt(2)
    plate(K, (0, 0, 0), e * 0.215, f * 0.215, Z, 0.004)
    for m, c in (("red", (0, 1)), ("blue", (-1, 0)), ("yellow", (1, 0))):
        K.mat(m)
        plate(K, (c[0] * q * math.sqrt(2), c[1] * q * math.sqrt(2), 0.004), e * 0.097, f * 0.097, Z, 0.001)
    K.mat("rubber")
    for d, c in zip(marks, ((-1, 0), (0, 1), (1, 0))):
        o = V(c[0], c[1], 0) * q * math.sqrt(2) + Z * 0.005
        for g in SEGMENTS[d]:
            u, v, wide = {
                "a": (0, 1, 1), "d": (0, -1, 1), "g": (0, 0, 1),
                "b": (1, 0.5, 0), "c": (1, -0.5, 0), "e": (-1, -0.5, 0), "f": (-1, 0.5, 0),
            }[g]  # fmt: skip
            c0 = o + X * u * 0.027 + Y * v * 0.052
            plate(K, c0, X * (0.034 if wide else 0.008), Y * (0.008 if wide else 0.031), Z, 0.001)


# ---- nozzles


def folds(K, z0, z1, r, n, out=0.05, sides=36, d=Z, o=(0, 0, 0)):
    """Bellows between z0 and z1 with n folds."""
    p = (z1 - z0) / n
    prof = [(z0, r)]
    for i in range(n):
        a = z0 + p * i
        prof += [
            (a + p * 0.12, r + out * 0.8),
            (a + p * 0.3, r + out),
            (a + p * 0.55, r + out),
            (a + p * 0.75, r + out * 0.8),
            (a + p * 0.9, r),
        ]
    turn(K, [*prof, (z1, r)], o, d, sides)


@part
def tk_hatch(K, m="tkIvory"):
    """Large inspection neck on the crown of a wide tank: bent pad, bellows with tie rods, bolted cover of 1.4 m
    with two handles and a relief plug."""
    K.mat(m)
    turn(K, [(-0.25, 0.86), (0.0, 0.86), (0.012, 0.85), (0.018, 0.66)], d=Z, n=44)
    K.mat("tkBare")
    turn(K, [(-0.05, 0.62), (0.05, 0.62), (0.06, 0.64), (0.09, 0.64), (0.10, 0.58)], d=Z, n=44)
    folds(K, 0.10, 0.66, 0.57, 11, 0.06, 44)
    turn(K, [(0.66, 0.58), (0.68, 0.64), (0.72, 0.64), (0.73, 0.60), (0.79, 0.60)], d=Z, n=44)
    turn(K, [(0.79, 0.60), (0.79, 0.71), (0.86, 0.71), (0.866, 0.70), (0.866, 0.6)], d=Z, n=48)
    turn(
        K,
        [(0.875, 0.6), (0.875, 0.70), (0.88, 0.71), (0.955, 0.71), (0.962, 0.70), (0.97, 0.45), (0.975, 0.2)],
        d=Z,
        n=48,
    )
    for a in (0.5, 2.6, 4.7):  # tie rods beside the bellows
        c = V(math.cos(a), math.sin(a), 0)
        for z in (0.075, 0.70):
            K.beam(c * 0.6 + Z * z, c * 0.75 + Z * z, 0.09, 0.02)
        K.mat("zinc").tube(c * 0.71 + Z * 0.0, c * 0.71 + Z * 0.78, 0.012, 10)
        for z, e in ((0.065, -1), (0.085, 1), (0.69, -1), (0.71, 1)):
            nut(K, c * 0.71 + Z * z, Z * e, 0.034, 0)
        K.mat("tkBare")
    K.mat("zinc")
    studs(K, (0, 0, 0.872), Z, 0.655, 24, 0.085, 0.042)
    K.mat("tkBare")
    for e in (-1, 1):
        bent(
            K,
            [
                (-0.09, e * 0.42, 0.96),
                (-0.09, e * 0.42, 1.03),
                (0.09, e * 0.42, 1.03),
                (0.09, e * 0.42, 0.96),
            ],
            0.011,
            0.03,
            8,
        )
    turn(K, [(0.97, 0.05), (1.02, 0.05), (1.02, 0.035), (1.08, 0.035)], d=Z, n=14)
    K.mat("brass")
    turn(K, [(1.08, 0.045), (1.12, 0.045), (1.13, 0.028), (1.2, 0.026), (1.21, 0.015)], d=Z, n=6)


@part
def tk_neck(K, R=0.2, h=0.5, m="tkIvory", bolts=12):
    """Nozzle with an expansion joint for a pipe of radius R: pad, bellows with tie rods, flange; the pipe goes
    on at z = h + 0.36 R."""
    K.mat(m)
    turn(K, [(-0.1, R * 1.75), (0.008, R * 1.75), (0.014, R * 1.7), (0.014, R * 1.3)], d=Z, n=36)
    K.mat("tkBare")
    turn(K, [(-0.05, R * 1.2), (0.04, R * 1.2), (0.05, R * 1.1)], d=Z, n=36)
    top = h - R * 0.5
    folds(K, 0.05, top, R * 1.05, max(5, round((top - 0.05) / 0.055)), R * 0.2, 36)
    turn(
        K,
        [(top, R * 1.06), (top + 0.01, R * 1.2), (top + 0.03, R * 1.2), (h - R * 0.22, R * 1.05)],
        d=Z,
        n=36,
    )
    for e in (-1, 1):
        for z in (0.045, top + 0.02):
            K.beam((e * R * 1.0, 0, z), (e * R * 1.62, 0, z), 0.05, 0.014)
        K.mat("zinc").tube((e * R * 1.48, 0, 0.0), (e * R * 1.48, 0, top + 0.07), 0.009, 8)
        for z, q in ((0.038, -1), (0.052, 1), (top + 0.013, -1), (top + 0.027, 1)):
            nut(K, (e * R * 1.48, 0, z), Z * q, 0.026, 0)
        K.mat("tkBare")
    k = R / 0.25
    inside(K, parts.flange, (0, 0, h), x=Z, z=X, k=k, m="tkBare", bolts=bolts)


def lagging(K, a, b, r, t=0.05, ends=(True, True)):
    """Straight run of black insulation round a pipe of radius r from a to b: jacket, wire bands, cut foam."""
    a, b = V(*a), V(*b)
    d = b - a
    L = np.linalg.norm(d)
    d = d / L
    K.mat("black")
    K.tube(a, b, r + t, 28)
    for q in np.arange(0.35, L - 0.1, 0.62):
        turn(
            K,
            [(-0.008, r + t), (-0.006, r + t + 0.004), (0.006, r + t + 0.004), (0.008, r + t)],
            a + d * q,
            d,
            28,
        )
    K.mat("tkFoam")
    for p, e, on in ((a, -d, ends[0]), (b, d, ends[1])):
        if on:
            turn(K, [(0, r + t - 0.006), (0.004, r + t - 0.010), (0.006, r)], p, e, 28)


def elbow_rings(K, pts, r, bend):
    """Weld rings at both ends of every elbow of a pipe that was drawn by bent() with the same bend."""
    P = [V(*p) for p in pts]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, w = unit(b - a), unit(c - b)
        half = math.tan(math.acos(max(-1.0, min(1.0, float(u @ w)))) / 2)
        cut = min(bend * half, 0.49 * np.linalg.norm(b - a), 0.49 * np.linalg.norm(c - b))
        for p, d in ((b - u * cut, u), (b + w * cut, w)):
            turn(K, [(-0.012, r), (-0.006, r + 0.006), (0.006, r + 0.006), (0.012, r)], p, d, 24)


def spool(K, pts, r, m="tkBare", bend=None, n=24):
    """Bare welded pipe with elbows and their weld rings."""
    K.mat(m)
    bend = bend or 3 * r
    bent(K, pts, r, bend, n, 7)
    elbow_rings(K, pts, r, bend)


@part
def tk_blind(K, R=0.25, m="tkBare", bolts=12, pad="tkWhite"):
    """Blind end of a nozzle that comes out of a shell: pad, neck, flange, cover. z = outwards."""
    K.mat(pad)
    turn(
        K,
        [(-0.12, R * 1.7), (0.008, R * 1.7), (0.014, R * 1.65), (0.014, R * 1.12), (0.03, R), (0.2, R)],
        d=Z,
        n=36,
    )
    k = R / 0.25
    inside(K, parts.blind, (0, 0, 0.2 + 0.158 * k), x=Z, z=X, k=k, m=m, bolts=bolts)


@part
def tk_manway(K, m="tkWhite", bolts=20):
    """Manway in the side of a tank, 0.6 m: pad, neck, thick bolted cover on a hinge with its pin at y = 0.6,
    jack screws, two handles. x = up."""
    K.mat(m)
    turn(
        K,
        [(-0.2, 0.53), (0.012, 0.53), (0.02, 0.52), (0.02, 0.335), (0.036, 0.318), (0.24, 0.318)],
        d=Z,
        n=44,
    )
    turn(
        K,
        [(0.21, 0.318), (0.21, 0.425), (0.215, 0.43), (0.26, 0.43), (0.264, 0.425), (0.264, 0.34)],
        d=Z,
        n=44,
    )
    K.mat("rubber")
    turn(K, [(0.262, 0.36), (0.272, 0.36)], d=Z, n=40)
    K.mat(m)
    turn(
        K,
        [
            (0.27, 0.34),
            (0.27, 0.425),
            (0.275, 0.43),
            (0.325, 0.43),
            (0.33, 0.425),
            (0.334, 0.30),
            (0.336, 0.1),
        ],
        d=Z,
        n=44,
    )
    for x in (-0.12, 0.12):  # hinge: two arms on the cover, two ears on the neck, one long pin
        rbox(K, (x, 0.50, 0.30), (0.028, 0.24, 0.05), 0.004)
        rbox(K, (x + 0.034, 0.47, 0.235), (0.02, 0.32, 0.045), 0.003)
        turn(K, [(-0.014, 0.036), (0.014, 0.036)], (x, 0.6, 0.29), X, 16)
        turn(K, [(-0.012, 0.034), (0.012, 0.034)], (x + 0.034, 0.6, 0.27), X, 16)
    for e in (-1, 1):
        bent(
            K,
            [
                (e * 0.13, -0.09, 0.33),
                (e * 0.13, -0.09, 0.39),
                (e * 0.13, 0.09, 0.39),
                (e * 0.13, 0.09, 0.33),
            ],
            0.010,
            0.03,
            8,
        )
    K.mat("zinc")
    K.tube((-0.18, 0.6, 0.28), (0.2, 0.6, 0.28), 0.013, 10)
    turn(K, [(0, 0.024), (0.016, 0.024)], (0.2, 0.6, 0.28), X, 10)
    K.mat("black")
    studs(K, (0, 0, 0.267), Z, 0.385, bolts, 0.061, 0.040)
    K.mat("label")
    plate(K, (0.0, 0.0, 0.336), X * 0.035, Y * 0.075, Z, 0.003)
    K.mat("rubber")
    for i in range(3):
        plate(K, (0.018 - 0.018 * i, 0, 0.339), X * 0.004, Y * (0.06 - 0.01 * i), Z, 0.001)


# ---- instruments and safety


@part
def tk_relief(K):
    """Relief tree of a cold tank: inlet flange at z = 0 (pipe of radius 0.05), change-over valve with its handle,
    a safety valve and a burst disc on each side, tail pipes that turn up under loose rain caps."""
    K.mat("tubing")
    turn(
        K,
        [(0.0, 0.065), (0.003, 0.095), (0.022, 0.095), (0.026, 0.06), (0.10, 0.052), (0.12, 0.07)],
        d=Z,
        n=24,
    )
    K.mat("zinc")
    screws(K, (0, 0, 0.022), Z, 0.078, 8, 0.02)
    K.mat("brass")
    rbox(K, (0, 0, 0.18), (0.2, 0.15, 0.15), 0.02)
    turn(
        K,
        [(-0.2, 0.05), (-0.19, 0.058), (-0.1, 0.058), (0.1, 0.058), (0.19, 0.058), (0.2, 0.05)],
        (0, 0, 0.18),
        X,
        6,
    )
    turn(K, [(0.07, 0.04), (0.11, 0.04), (0.115, 0.02), (0.18, 0.018)], (0, 0, 0.18), -Y, 14)
    K.mat("red")
    torus(K, (0, -0.17, 0.18), Y, 0.09, 0.009, 24, 8)
    for a in (0.3, 2.4, 4.5):
        K.beam((0, -0.17, 0.18), (0.09 * math.cos(a), -0.17, 0.18 + 0.09 * math.sin(a)), 0.012, 0.008)
    K.mat("label")
    plate(K, (0, -0.076, 0.225), X * 0.07, Z * 0.014, -Y, 0.002)
    for e in (-1, 1):
        x = e * 0.3
        spool(K, [(e * 0.19, 0, 0.18), (x, 0, 0.18), (x, 0, 0.32)], 0.032, "tubing", 0.07, 14)
        inside(K, parts.relief_valve, (x, 0, 0.32), (e, 0, 0), k=0.72)
        z = 0.32 + 0.16 * 0.72
        q = x + e * 0.101
        spool(K, [(q, 0, z), (q + e * 0.14, 0, z), (q + e * 0.14, 0, 1.12)], 0.042, "tubing", 0.09, 16)
        t = V(q + e * 0.14, 0, 1.12)
        turn(K, [(-0.02, 0.042), (0.0, 0.05), (0.012, 0.05)], t, Z, 18)
        K.mat("red")  # loose cap
        turn(K, [(0.012, 0.056), (0.03, 0.054), (0.036, 0.03)], t, Z, 18)
        K.mat("tubing")  # burst disc holder below the safety valve
        inside(K, tk_disc, (x, 0.0, 0.255), (0, 1, 0), (0, 0, 1))
        K.mat("zinc")
        torus(K, t - Z * 0.55, Z, 0.046, 0.005, 16, 6)
        K.beam(t - Z * 0.55 - X * e * 0.05, (x, 0, 0.57), 0.03, 0.006)


@part
def tk_disc(K):
    """Burst disc holder between two hexagon unions on a tube of radius 0.032, with its tag."""
    K.mat("brass")
    turn(K, [(-0.03, 0.045), (-0.028, 0.052), (-0.008, 0.052), (-0.006, 0.045)], d=Z, n=6)
    turn(K, [(0.006, 0.045), (0.008, 0.052), (0.028, 0.052), (0.03, 0.045)], d=Z, n=6)
    K.mat("tubing")
    turn(K, [(-0.006, 0.055), (0.006, 0.055)], d=Z, n=20)
    K.mat("red")
    plate(K, (0.075, 0, -0.01), X * 0.02, Y * 0.012, Z, 0.001)


@part
def tk_vacuum(K, m="tkWhite"):
    """Vacuum connection of the outer shell: pumping valve under a plugged cap, gauge tube, its plate."""
    K.mat(m)
    turn(K, [(-0.06, 0.12), (0.01, 0.12), (0.015, 0.06), (0.07, 0.055)], d=Z, n=24)
    turn(K, [(0.07, 0.055), (0.07, 0.085), (0.09, 0.085)], d=Z, n=24)
    K.mat("tubing")
    turn(
        K,
        [
            (0.093, 0.085),
            (0.113, 0.085),
            (0.115, 0.05),
            (0.2, 0.048),
            (0.205, 0.062),
            (0.25, 0.062),
            (0.255, 0.05),
        ],
        d=Z,
        n=24,
    )
    screws(K, (0, 0, 0.113), Z, 0.07, 8, 0.014)
    turn(K, [(0.05, 0.022), (0.12, 0.022), (0.125, 0.03), (0.19, 0.03), (0.195, 0.015)], (0, 0, 0.16), X, 14)
    K.mat("brass")
    turn(K, [(0.05, 0.016), (0.09, 0.016), (0.09, 0.010), (0.14, 0.010)], (0, 0, 0.16), Y, 6)
    K.mat("rubber")
    turn(K, [(0.14, 0.034), (0.146, 0.036), (0.165, 0.036), (0.17, 0.03)], (0, 0, 0.16), Y, 16)
    bent(K, [(0.195, 0, 0.16), (0.26, 0, 0.16), (0.28, 0.05, 0.05), (0.28, 0.12, 0.01)], 0.006, 0.04, 6)
    K.mat("label")
    plate(K, (-0.18, 0, 0.004), X * 0.035, Y * 0.06, Z, 0.003)


@part
def tk_fill(K):
    """Hose connection for a tanker: pipe of radius 0.05 along +x from the origin, gate valve, check valve body,
    drain, coupling under a cap that hangs on a chain, and the prop under it down to z = -0.75."""
    K.mat("tkBare")
    turn(K, [(0, 0.05), (0.285, 0.05)], n=20)
    inside(K, parts.gate_valve, (0.36, 0, 0), k=0.05 / 0.1 * 0.8)
    K.mat("tkBare")
    turn(K, [(0.435, 0.05), (0.62, 0.05), (0.64, 0.075), (0.78, 0.075), (0.80, 0.05), (0.95, 0.05)], n=22)
    K.mat("zinc")
    screws(K, (0.71, 0, 0.074), Z, 0.03, 4, 0.016)
    K.mat("brass")
    turn(K, [(0.95, 0.055), (0.955, 0.075), (0.99, 0.075), (0.995, 0.066), (1.06, 0.066)], n=24)
    for i in range(3):  # ears of the coupling
        a = 2.1 * i + 0.5
        K.beam(
            (0.972, 0.07 * math.cos(a), 0.07 * math.sin(a)),
            (0.972, 0.105 * math.cos(a), 0.105 * math.sin(a)),
            0.024,
            0.02,
        )
    turn(K, [(1.04, 0.074), (1.045, 0.08), (1.085, 0.08), (1.09, 0.07), (1.095, 0.02)], n=24)
    K.mat("zinc")
    for i in range(13):  # chain
        u = i / 12
        p = V(0.93 + 0.17 * u, -0.055 - 0.02 * math.sin(math.pi * u), -0.02 - 0.13 * 4 * u * (1 - u))
        torus(K, p, Y if i % 2 else X, 0.011, 0.003, 8, 4)
    inside(K, parts.lever_valve, (0.71, 0, -0.17), (0, 0, 1), (0, -1, 0), 1.0)
    K.mat("tubing")
    bent(K, [(0.71, 0, -0.07), (0.71, 0, -0.27), (0.71, -0.14, -0.27), (0.71, -0.14, -0.4)], 0.014, 0.05, 8)
    K.mat("steel")
    rbox(K, (0.56, 0, -0.40), (0.06, 0.06, 0.68), 0.004)
    rbox(K, (0.56, 0, -0.744), (0.2, 0.2, 0.014), 0.003)
    torus(K, (0.56, 0, 0), X, 0.056, 0.006, 20, 6)
    K.mat("zinc")
    corner_screws(K, (0.56, 0, -0.737), X * 0.075, Y * 0.075, Z, 0.022)


@part
def tk_cabinet(K, m="tkWhite"):
    """Piping cabinet of a cold tank: open doors, level and pressure gauges, regulators, valves, tubing. Origin on
    the ground in the middle, front towards +x; 1.4 m wide, 0.55 m deep, 2.05 m high."""
    w, d, z0, z1 = 0.7, 0.28, 0.75, 2.0
    K.mat(m)
    rbox(K, (-d, 0, (z0 + z1) / 2), (0.012, 2 * w, z1 - z0), 0.002)
    for y in (-w, w):
        e = 0.006
        K.hexa(
            [(-d, y - e, z0), (d, y - e, z0), (d, y + e, z0), (-d, y + e, z0)]
            + [
                (-d, y - e, z1 + 0.012),
                (d, y - e, z1 - 0.028),
                (d, y + e, z1 - 0.028),
                (-d, y + e, z1 + 0.012),
            ]
        )
        for i in range(5):  # louvres
            K.beam(
                (-0.12, y * 1.012, z0 + 0.18 + 0.05 * i),
                (0.12, y * 1.012, z0 + 0.18 + 0.05 * i),
                0.012,
                0.03,
                up=(0, y, 1),
            )
    rbox(K, (0, 0, z0), (2 * d, 2 * w, 0.014), 0.002)
    K.hexa([(-d - 0.05, -w - 0.05, z1 + 0.02), (d + 0.10, -w - 0.05, z1 - 0.03), (d + 0.10, w + 0.05, z1 - 0.03), (-d - 0.05, w + 0.05, z1 + 0.02)]
           + [(-d - 0.05, -w - 0.05, z1 + 0.034), (d + 0.10, -w - 0.05, z1 - 0.016), (d + 0.10, w + 0.05, z1 - 0.016), (-d - 0.05, w + 0.05, z1 + 0.034)])  # fmt: skip
    for y in (-w, w):  # doors, open by 105 degrees
        s = math.copysign(1, y)
        u = V(math.sin(math.radians(105)), s * math.cos(math.radians(105)) * -1, 0)
        c = V(d, y + s * 0.01, 0) + u * 0.34
        q = V(-u[1], u[0], 0)
        K.hexa(
            [
                c + u * i * 0.34 + q * j * 0.010 + Z * k
                for k in (z0 + 0.02, z1 - 0.05)
                for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        )
        K.beam(c + u * 0.325 + Z * (z0 + 0.04), c + u * 0.325 + Z * (z1 - 0.07), 0.014, 0.03, up=u)
        K.mat("zinc")
        for z in (z0 + 0.2, z1 - 0.25):
            K.tube((d + 0.008, y + s * 0.012, z), (d + 0.008, y + s * 0.012, z + 0.09), 0.009, 8)
        rbox(K, c + u * 0.29 + q * s * 0.03 + Z * 1.35, (0.03, 0.03, 0.14), 0.006)
        K.mat("yellow" if s > 0 else "label")
        inner = c - q * s * 0.011 + Z * 1.62
        plate(K, inner, u * 0.13, Z * 0.09, -q * s, 0.002)
        K.mat("rubber")
        for i in range(4):
            plate(
                K,
                inner - q * s * 0.002 + Z * (0.055 - 0.035 * i),
                u * (0.10 - 0.012 * i),
                Z * 0.006,
                -q * s,
                0.001,
            )
        K.mat(m)
    K.mat("steelD")
    for x in (-d + 0.03, d - 0.03):
        for y in (-w + 0.03, w - 0.03):
            steelwork.angle(K, (x, y, 0.012), (x, y, z0), 0.05, 0.006, (-math.copysign(1, x), 0, 0))
            rbox(K, (x, y, 0.008), (0.14, 0.14, 0.014), 0.002)
            K.mat("zinc")
            nut(K, (x + 0.04, y + 0.04, 0.015), Z, 0.022, 0.8)
            nut(K, (x - 0.04, y - 0.04, 0.015), Z, 0.022, 0.8)
            K.mat("steelD")
    # board with the gauges: contents, tank pressure, line pressure, vacuum
    K.mat("alu")
    rbox(K, (-0.06, 0, 1.62), (0.008, 1.24, 0.5), 0.002)
    for y, z, R in ((-0.36, 1.68, 0.115), (-0.02, 1.70, 0.09), (0.24, 1.72, 0.06), (0.44, 1.72, 0.06)):
        with local(K, (-0.055, y, z)):
            small_gauge(K, (0, 0, -R * 2.0), Z, X, R)
        K.mat("label")
        plate(K, (-0.055, y, z - R - 0.075), Y * R * 0.8, Z * 0.014, X, 0.002)
        K.mat("tubing")
        fitting(K, (-0.055, y, z - R * 2.0), -Z, 0.007)
    # tubing from the gauges to a five-valve block and down through the floor
    for y, R, e in ((-0.36, 0.115, -0.42), (-0.02, 0.09, -0.30), (0.24, 0.06, 0.18), (0.44, 0.06, 0.30)):
        z = {0.115: 1.68, 0.09: 1.70}.get(R, 1.72) - 2 * R - 0.02
        line(K, [(-0.055, y, z), (-0.055, y, 1.34), (-0.055, e, 1.34), (-0.055, e, z0 - 0.02)], 0.006, 0.03)
    rbox(K, (-0.03, -0.36, 1.25), (0.05, 0.24, 0.06), 0.006)
    for y in (-0.45, -0.36, -0.27):
        turn(K, [(0.02, 0.011), (0.055, 0.011), (0.055, 0.007), (0.09, 0.007)], (-0.03, y, 1.25), X, 8)
        K.mat("blue" if y == -0.36 else "red")
        turn(K, [(0.085, 0.02), (0.09, 0.024), (0.105, 0.024), (0.11, 0.018)], (-0.03, y, 1.25), X, 14)
        K.mat("tubing")
    # two regulators with domed bonnets, on one line with lever valves at its ends
    K.mat("tkBare")
    K.tube((0.04, -0.66, 1.0), (0.04, 0.66, 1.0), 0.02, 14)
    for y, e in ((-0.18, 1), (0.22, 1)):
        K.mat("brass")
        turn(K, [(-0.07, 0.03), (-0.06, 0.036), (0.06, 0.036), (0.07, 0.03)], (0.04, y, 1.0), Y, 8)
        turn(
            K,
            [
                (0.0, 0.045),
                (0.03, 0.05),
                (0.035, 0.085),
                (0.06, 0.085),
                (0.065, 0.06),
                (0.14, 0.042),
                (0.15, 0.02),
                (0.19, 0.012),
            ],
            (0.04, y, 1.0),
            Z * e,
            24,
        )
        K.mat("zinc")
        screws(K, (0.04, y, 1.06), Z, 0.073, 8, 0.012)
        K.mat("label")
        plate(K, (0.093, y, 1.09), Y * 0.02, Z * 0.012, X, 0.001)
    for y in (-0.45, 0.48):
        inside(
            K,
            parts.lever_valve,
            (0.04, y, 1.0),
            (0, 1, 0),
            (1, 0, 0),
            1.0,
            grip="yellow" if y > 0 else "blue",
        )
    # pipes below the floor: two valves with handwheels, a drain, and the mains that go on to the tank
    for y, k in ((-0.36, 0.42), (0.1, 0.42)):
        spool(K, [(-0.62, y, 0.45), (0.42, y, 0.45)], 0.034, "tkBare", 0.1, 16)
        inside(K, parts.gate_valve, (0.05, y, 0.45), k=k * 0.8)
        K.mat("tkBare")
        turn(
            K,
            [(0.40, 0.034), (0.405, 0.055), (0.44, 0.055), (0.445, 0.045), (0.46, 0.02)],
            (0, y, 0.45),
            X,
            8,
        )
    K.mat("tubing")
    for i in range(4):
        y = 0.42 + 0.045 * i
        bent(
            K,
            [
                (-0.055, y - 0.2, z0),
                (-0.055, y - 0.2, 0.62),
                (-0.055, y, 0.55),
                (-0.055, y, 0.16),
                (-0.6, y, 0.16),
            ],
            0.007,
            0.05,
            8,
        )
    K.mat("steel")
    rbox(K, (-0.055, 0.49, 0.3), (0.02, 0.2, 0.035), 0.003)
    K.mat("tkBare")
    for y in (-0.36, 0.1):
        K.beam((-0.2, y, 0.0), (-0.2, y, 0.41), 0.05)
        torus(K, (-0.2, y, 0.45), X, 0.038, 0.005, 16, 6)


@part
def tk_earth(K, h=0.6):
    """Earth strap: lug plate on the steel at z = h, braid, clamp on a rod in a small inspection pit in front."""
    K.mat("zinc")
    rbox(K, (0.008, 0, h), (0.016, 0.06, 0.09), 0.002)
    nut(K, (0.016, 0, h), X, 0.026, 0.4)
    K.mat("brass")
    bent(
        K,
        [(0.03, 0, h), (0.05, 0, h - 0.06), (0.05, 0, 0.16), (0.16, 0.02, 0.10), (0.26, 0.03, 0.12)],
        0.010,
        0.05,
        8,
    )
    rbox(K, (0.04, 0, h - 0.01), (0.012, 0.03, 0.07), 0.002)
    K.tube((0.28, 0.03, -0.02), (0.28, 0.03, 0.2), 0.011, 10)
    rbox(K, (0.28, 0.03, 0.12), (0.05, 0.045, 0.04), 0.005)
    K.mat("concL")
    turn(
        K, [(-0.05, 0.16), (0.018, 0.16), (0.026, 0.15), (0.026, 0.09), (0.004, 0.09)], (0.28, 0.03, 0), Z, 24
    )
    K.mat("label")
    plate(K, (0.052, 0.0, 0.32), Y * 0.03, Z * 0.018, X, 0.002)


# ---- ladders and platforms


@part
def tk_ladder(K, h=9.0, cage=2.3, low=0.6):
    """Ladder with a safety cage, h high from the origin: flat-bar rails, round rungs every 0.3 m, wall brackets
    0.2 m deep towards -x (the first at z = low), hoops with straps from cage up, end 1.1 m above the last bracket."""
    K.mat("steel")
    for y in (-0.225, 0.225):
        rbox(K, (0, y, h / 2), (0.065, 0.010, h), 0.002)
    for z in np.arange(0.25, h - 1.0, 0.3):
        K.tube((0, -0.225, z), (0, 0.225, z), 0.010, 8)
    levels = np.linspace(low, h - 1.15, max(2, round((h - 1.1 - low) / 2.2) + 1))
    for z in levels:
        for y in (-0.225, 0.225):
            e = math.copysign(1, y)
            rbox(K, (-0.10, y + e * 0.010, z), (0.22, 0.010, 0.06), 0.002)
            rbox(K, (-0.205, y + e * 0.03, z), (0.010, 0.09, 0.12), 0.002)
            K.mat("zinc")
            nut(K, (0.0, y + e * 0.015, z), Y * e, 0.022, 0.4)
            nut(K, (-0.2, y + e * 0.045, z - 0.035), X, 0.02, 0.4)
            nut(K, (-0.2, y + e * 0.045, z + 0.035), X, 0.02, 0.4)
            K.mat("steel")

    def hoop(a):
        """Cage outline: from one rail round to the other, a = -1..1."""
        t = a * math.radians(118)
        return V(0.36 + 0.37 * math.cos(t), 0.37 * math.sin(t), 0)

    n = 14
    ends = [V(0.0, -0.23, 0), *(hoop(2 * i / n - 1) for i in range(n + 1)), V(0.0, 0.23, 0)]
    count = max(2, round((h - cage) / 0.9) + 1)
    for z in np.linspace(cage, h - 0.03, count):
        for p, q in zip(ends, ends[1:]):
            K.beam(p + Z * z, q + Z * z, 0.006, 0.05)
        K.mat("zinc")
        for e in (-1, 1):
            nut(K, (0.0, e * 0.236, z), Y * e, 0.02, 0.3)
        K.mat("steel")
    for a in (-1, -0.6, -0.2, 0.2, 0.6, 1):
        c = hoop(a)
        o = unit(V(c[0] - 0.36, c[1], 0))
        K.beam(c - o * 0.006 + Z * (cage - 0.03), c - o * 0.006 + Z * h, 0.04, 0.005, up=o)


@part
def tk_rail(K, L=1.9, m="steel", ends=(0, 0)):
    """Handrail along x from 0 to L, 1.1 m high: tubes with ball joints, posts bolted to the edge, kick plate."""
    K.mat(m)
    n = max(1, round(L / 1.2))
    for z in (0.55, 1.08):
        K.tube((0, 0, z), (L, 0, z), 0.021, 12)
    for i in range(n + 1):
        x = min(max(L * i / n, 0.03), L - 0.03)
        K.tube((x, 0, -0.16), (x, 0, 1.08), 0.021, 12)
        for z in (0.55, 1.08):
            turn(
                K,
                [(-0.034, 0.012), (-0.02, 0.030), (0.0, 0.035), (0.02, 0.030), (0.034, 0.012)],
                (x, 0, z),
                Z,
                14,
            )
        rbox(K, (x, 0.026, -0.10), (0.09, 0.010, 0.16), 0.002)
        K.mat("zinc")
        for z in (-0.14, -0.06):
            nut(K, (x, -0.022, z), -Y, 0.022, 0.3)
        K.mat(m)
    rbox(K, (L / 2, 0.026, 0.06), (L, 0.006, 0.12), 0.001)


# ---- feet and saddles


def rib(K, pts, t, axis):
    """Flat plate of thickness t with the outline pts, its normal along axis."""
    P, a = [V(*p) for p in pts], unit(V(*axis)) * t / 2
    n = len(P)
    K.add(
        [p - a for p in P] + [p + a for p in P],
        [
            *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)),
            tuple(range(n)),
            tuple(range(n, 2 * n)),
        ],
    )


def cradle(K, r, w0, half, bottom, t, x=0.0, steps=18):
    """Web of a saddle: upright plate across the tank, cut to the shell between -w0 and w0 degrees off straight
    down, half wide at the bottom."""
    a = np.radians(np.linspace(-w0, w0, steps + 1))
    v, f = [], []
    for q in a:
        y, z = r * math.sin(q), -r * math.cos(q)
        yb = half * math.sin(q) / math.sin(math.radians(w0))
        v += [(x + e, *p) for e in (-t / 2, t / 2) for p in ((yb, bottom), (y, z))]
    for i in range(steps):
        a0, b0 = 4 * i, 4 * i + 4
        f += [
            (a0, a0 + 1, b0 + 1, b0),
            (a0 + 2, a0 + 3, b0 + 3, b0 + 2),
            (a0, a0 + 2, b0 + 2, b0),
            (a0 + 1, a0 + 3, b0 + 3, b0 + 1),
        ]
    f += [(0, 1, 3, 2), (4 * steps, 4 * steps + 1, 4 * steps + 3, 4 * steps + 2)]
    K.add(v, f)


def slot_bolt(K, p):
    """Anchor in a slotted hole: dark slot, thick washer, double nut."""
    p = V(*p)
    K.mat("rubber")
    plate(K, p + Z * 0.0005, X * 0.055, Y * 0.02, Z, 0.001)
    K.mat("zinc")
    rbox(K, p + Z * 0.008, (0.075, 0.075, 0.012), 0.002)
    nut(K, p + Z * 0.014, Z, 0.042, 0)
    nut(K, p + Z * 0.048, Z, 0.042, 1.0)


@part
def tk_saddle(K, m="tkWhite"):
    """Saddle of a long tank (radius 3.05) with all that stands under it. Origin on the tank's axis, x along the
    tank; the ground is at z = -5.4. Wear plate, web, seven ribs, end plates with a ring, base plate with
    slotted anchors on a black beam and two round columns."""
    r, base = 3.05, -3.5
    s = Shell(r, 64)
    K.mat(m)
    rows = [(a * r, -0.42, 0.42) for a in np.radians(np.linspace(-62, 62, 23))]
    rows = [(rows[0][0] - 0.07, -0.36, 0.36), *rows, (rows[-1][0] + 0.07, -0.36, 0.36)]
    s.wrap(K, 0, math.pi, rows, 0.014, 0.5)
    cradle(K, r + 0.012, 50, 1.92, base + 0.03, 0.022)
    for y in (-1.45, -0.95, -0.48, 0, 0.48, 0.95, 1.45):
        z = -math.sqrt((r + 0.012) ** 2 - y * y)
        for e in (-1, 1):
            rib(
                K,
                [
                    (e * 0.011, y, base + 0.03),
                    (e * 0.33, y, base + 0.03),
                    (e * 0.33, y, z),
                    (e * 0.011, y, z),
                ],
                0.016,
                Y,
            )
    for e in (-1, 1):  # end plates lean outwards with the shell and flare where they meet it
        a, b = V(0, e * 1.92, base + 0.03), V(0, e * 2.43, -1.92)
        up = unit(b - a)
        n = V(0, e * up[2], -e * up[1])
        c = (a + b) / 2
        long = np.linalg.norm(b - a) / 2
        K.hexa(
            [
                c + X * i * 0.34 + up * j * long + n * h
                for h in (0, 0.025)
                for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        )
        torus(K, c + n * 0.06, X, 0.05, 0.012, 18, 6)
        rbox(K, c + n * 0.03, (0.05, 0.03, 0.05), 0.003)
        bead(K, [b + X * i + n * 0.025 for i in (-0.34, 0, 0.34)], [n] * 3, 0.01, 0.02)
        K.mat("tkRust")
        plate(K, c + n * 0.0255 - up * 0.12, X * 0.012, up * 0.07, n, 0.001)
        K.mat(m)
    rbox(K, (0, 0, base + 0.015), (0.8, 4.16, 0.03), 0.004)
    for y in (-1.98, -1.5, 1.5, 1.98):
        for x in (-0.3, 0.3):
            slot_bolt(K, (x, y, base + 0.03))
    # black beam with stiffeners, columns with cap and foot plates
    K.mat("black")
    K.ibeam((0, -2.35, base - 0.235), (0, 2.35, base - 0.235), 0.6, 0.47)
    for y in (-2.3, -1.75, -1.0, 0, 1.0, 1.75, 2.3):
        for e in (-1, 1):
            rbox(K, (e * 0.165, y, base - 0.235), (0.26, 0.014, 0.38), 0.002)
    for y in (-1.75, 1.75):
        K.mat("dark")
        turn(K, [(-5.36, 0.36), (base - 0.5, 0.36)], (0, y, 0), Z, 32)
        turn(K, [(-4.6, 0.36), (-4.59, 0.372), (-4.57, 0.372), (-4.56, 0.36)], (0, y, 0), Z, 32)
        K.mat("black")
        rbox(K, (0, y, base - 0.487), (0.86, 0.86, 0.03), 0.004)
        rbox(K, (0, y, -5.365), (1.05, 1.05, 0.035), 0.004)
        for i in range(8):
            a = math.pi * i / 4 + math.pi / 8
            c = V(math.cos(a), math.sin(a), 0)
            o = V(0, y, 0)
            rib(
                K,
                [
                    o + c * 0.36 - Z * 5.347,
                    o + c * 0.5 - Z * 5.347,
                    o + c * 0.5 - Z * 5.31,
                    o + c * 0.36 - Z * 5.1,
                ],
                0.012,
                np.cross(c, Z),
            )
        K.mat("zinc")
        for i in (-0.4, 0.4):
            for j in (-0.4, 0.0, 0.4):
                nut(K, (i, y + j, -5.347), Z, 0.05, 0.9)
        K.mat("concL")
        rbox(K, (0, y, -5.4), (1.16, 1.16, 0.06), 0.02)
    inside(K, tk_earth, (0.36, 1.75, -5.4), (1, 0, 0), h=0.6)


# ---- whole lying tanks. Part frame: x along the tank, z up, y = the left side


def on_head(head, tip, e, y, z):
    """Point and outward normal on a dished head with its tip at x = tip; e = +1 or -1 for the end it closes."""
    q = max(math.hypot(y, z), 1e-6)
    slope = (depth(head, q + 0.02) - depth(head, max(q - 0.02, 0))) / 0.04
    return V(tip - e * depth(head, q), y, z), unit(V(e, slope * y / q, slope * z / q))


def head_seam(K, head, tip, e, points, h=0.004, tone=0.42):
    """Weld bead on a head through points (y, z)."""
    c = [on_head(head, tip, e, *p) for p in points]
    bead(K, [p for p, _ in c], [n for _, n in c], h, 0.014, tone=tone)


def head_ring(K, head, tip, e, q, n=64, h=0.005):
    """Ring weld between the crown and the knuckle of a head."""
    c = [
        on_head(head, tip, e, q * math.sin(a), q * math.cos(a)) for a in np.linspace(0, 2 * math.pi, n, False)
    ]
    bead(K, [p for p, _ in c], [n for _, n in c], h, 0.014, closed=True)


def lying(K, m, r, L, head, seams, tone, n=64, dents=(), dimples=(), extra=1, seed=1, weld=0.006):
    """Shell of a lying tank from x = -L to 0 with its weld seams. seams = how many courses. Returns it."""
    deep = head[-1][0]
    joints = np.linspace(-L + deep, -deep, seams + 1).tolist()
    s = Shell(r, n, False, joints, dents, dimples)
    body = [(q, r) for q in s.rings(joints[0], joints[-1], joints[1:-1], extra, seed)]
    prof = [(-L + d, q) for d, q in head[:-1]] + body + [(-d, q) for d, q in reversed(head[:-1])]
    K.mat(m)
    s.skin(K, prof, tone)
    for q in joints:
        s.girth(K, q, weld)
    rg = np.random.default_rng(seed)
    for i, (a, b) in enumerate(zip(joints, joints[1:])):  # staggered seams, one high and one low
        for w in (0.42, -2.0) if i % 2 else (-0.55, 2.2):
            s.along(K, a, b, w + rg.uniform(-0.06, 0.06), weld)
    s.joints = joints
    return s


LONG = 48.9
LONG_HEAD = dished(3.05, 5.9, 0.62)


@part
def tk_long(K, m="tkWhite", pipes=1):
    """Shell of the long tanks, 6.1 m wide and 48.9 m long; its north tip is the origin and x points north.
    pipes = 1: pads round the eight thin pipes in the lower half of the north head."""
    s = lying(
        K,
        m,
        3.05,
        LONG,
        LONG_HEAD,
        19,
        grime(5, 0.62, 0.5),
        dents=((-8.3, 1.25, 0.6, 0.02), (-29.0, -1.1, 0.8, 0.025), (-41.5, 1.7, 0.5, 0.018)),
    )
    for tip, e in ((0, 1), (-LONG, -1)):
        head_ring(K, LONG_HEAD, tip, e, 2.62)
        for z in (-1.0, 1.0):
            head_seam(K, LONG_HEAD, tip, e, [(y, z) for y in np.linspace(-2.3, 2.3, 13)])
    for q in (-10.9, -37.5):  # flush round covers beside the lifting lugs
        for w in (0.52, -0.52, 1.15, -1.15):
            s.disc(K, q - 0.62, w, 0.25, 0.016)
            s.disc(K, q - 0.62, w, 0.205, 0.024)
    # end plate of the south head: a second, smaller plate welded on top
    p, _ = on_head(LONG_HEAD, -LONG, -1, 0, 0)
    turn(K, [(0.03, 1.36), (-0.030, 1.355), (-0.044, 1.33), (-0.018, 0.7), (-0.010, 0.05)], p, X, 56)
    if pipes:
        for i in range(8):
            u = -(-1.75 + 0.5 * i)  # y points west
            z = -math.sqrt(max(2.75**2 - u * u, 0.5)) + 0.35
            p, _ = on_head(LONG_HEAD, 0, 1, u, z)
            turn(K, [(-0.12, 0.16), (0.035, 0.16), (0.045, 0.15), (0.045, 0.085), (0.075, 0.064)], p, X, 24)
    rg = np.random.default_rng(8)
    K.mat("tkRun")
    for i in range(46):  # thin dirt lines from the shoulder down the flank
        w = rg.uniform(0.5, 1.2) * rg.choice((-1, 1))
        s.runs(K, rg.uniform(-LONG + 2, -2), w, 0.0, rg.uniform(1.5, 4.0), 1, i, width=0.009)


@part
def tk_pads(K, m="tkWhite"):
    """What sits on the north head of a long tank: small valve with its tube at the lower left, two square pads,
    a bracket with a bolt, nameplate."""
    for y, z in ((-0.9, 1.0), (-0.45, 1.0), (0.4, -0.35), (0.85, -0.35)):
        p, n = on_head(LONG_HEAD, 0, 1, y, z)
        K.mat(m)
        with local(K, p, x=Z, z=n):
            rbox(K, (0, 0, 0.0), (0.15, 0.15, 0.03), 0.006)
            K.mat("steelD")
            rbox(K, (0, 0, 0.016), (0.10, 0.10, 0.006), 0.002)
    for y, z in ((1.6, -0.2), (1.45, -0.75)):
        p, n = on_head(LONG_HEAD, 0, 1, y, z)
        with local(K, p, x=Z, z=n):
            K.mat("steelD")
            rbox(K, (0, 0, 0.0), (0.12, 0.2, 0.03), 0.005)
            rbox(K, (0, 0, 0.07), (0.012, 0.16, 0.12), 0.002)
            K.mat("zinc")
            nut(K, (0.006, 0.04, 0.09), X, 0.03, 0.5)
    a, b = on_head(LONG_HEAD, 0, 1, 1.6, -0.2)[0], on_head(LONG_HEAD, 0, 1, 1.45, -0.75)[0]
    K.mat("steelD").beam(a + X * 0.1, b + X * 0.1, 0.05, 0.012, up=X)
    p, n = on_head(LONG_HEAD, 0, 1, 1.2, -1.75)
    inside(K, parts.lever_valve, p + n * 0.16, n, (0, 0, 1), 1.2)
    K.mat("tubing")
    K.tube(p - n * 0.03, p + n * 0.1, 0.02, 12)
    bent(K, [p + n * 0.22, p + n * 0.36, p + n * 0.36 - Z * 0.5], 0.016, 0.06, 10)
    p, n = on_head(LONG_HEAD, 0, 1, 0, -0.95)
    inside(K, tk_nameplate, p, np.cross(Z, n), n, 1.3, m=m)


@part
def tk_band(K, m="tkBeige", seed=0):
    """Stiffening ring round a long tank (radius 3.05): channel bent on edge, two bolted ears on the crown, rust
    along the top."""
    r, n = 3.05, 64
    rg = np.random.default_rng(seed)
    w = np.linspace(0, 2 * math.pi, n, False)
    sect = (
        (-0.115, r - 0.012),
        (-0.115, r + 0.105),
        (-0.10, r + 0.115),
        (0.10, r + 0.115),
        (0.115, r + 0.105),
        (0.115, r - 0.012),
    )
    v = [(e, d * math.sin(a), d * math.cos(a)) for e, d in sect for a in w]
    k = len(sect)
    f = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(k - 1)
        for i in range(n)
    ]
    dirt = 0.42 - 0.30 * np.clip(np.cos(w), 0, 1) ** 2 + rg.uniform(-0.12, 0.12, n)
    K.mat(m).add(v, f, np.clip(np.tile(dirt, k), 0, 1).tolist())
    K.mat("tkRust")
    for e in (-0.088, -0.045, 0, 0.045, 0.088):  # rust flakes on the outside, thinning out down the sides
        a = -1.25
        while a < 1.25:
            long = rg.uniform(0.02, 0.2) * (1.4 - abs(a))
            if rg.random() < 0.95 - 0.62 * abs(a):
                half = rg.uniform(0.012, 0.026)
                t = np.linspace(a, a + long, max(2, round(long / 0.09) + 1))
                edge = half * rg.uniform(0.35, 1.0, (2, len(t)))
                p = [
                    (e + s * edge[(s + 1) // 2][i], (r + 0.1175) * math.sin(q), (r + 0.1175) * math.cos(q))
                    for i, q in enumerate(t)
                    for s in (-1, 1)
                ]
                K.add(
                    p,
                    [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(t) - 1)],
                    rg.random(len(p)).tolist(),
                )
            a += long + rg.uniform(0.01, 0.08)
    for e in (-1, 1):  # ears of the joint on the crown
        rbox(K, (0, e * 0.03, r + 0.20), (0.22, 0.016, 0.19), 0.003)
        for x in (-0.07, 0.07):
            rib(K, [(x, e * 0.038, r + 0.115), (x, e * 0.16, r + 0.115), (x, e * 0.038, r + 0.25)], 0.012, X)
    K.mat("zinc")
    for x in (-0.06, 0.06):
        K.tube((x, -0.08, r + 0.235), (x, 0.08, r + 0.235), 0.012, 8)
        nut(K, (x, 0.038, r + 0.235), Y, 0.036, 0.5)
        nut(K, (x, -0.038, r + 0.235), -Y, 0.036, 0.5)


@part
def tk_crate(K):
    """Rusty bracket on the crown of a banded tank: foot plate, four cut plates with a hole, cap with two bolts."""
    K.mat("tkRust")
    rbox(K, (0, 0, 0.01), (0.56, 0.52, 0.03), 0.004)
    rbox(K, (0, 0, 0.335), (0.50, 0.46, 0.02), 0.004)
    for e in (-1, 1):
        rbox(K, (e * 0.20, 0, 0.175), (0.016, 0.40, 0.31), 0.003)
        rib(
            K,
            [
                (-0.19, e * 0.17, 0.02),
                (0.19, e * 0.17, 0.02),
                (0.19, e * 0.17, 0.32),
                (0.08, e * 0.17, 0.32),
                (0.05, e * 0.17, 0.2),
                (-0.05, e * 0.17, 0.2),
                (-0.08, e * 0.17, 0.32),
                (-0.19, e * 0.17, 0.32),
            ],
            0.014,
            Y,
        )
        K.mat("dark")
        turn(K, [(0, 0.065), (0.0015, 0.065)], (e * 0.2085, 0, 0.17), X * e, 20)
        K.mat("tkRust")
        torus(K, (e * 0.208, 0, 0.17), X, 0.068, 0.006, 20, 6)
        nut(K, (e * 0.15, 0.12, 0.345), Z, 0.04, 0.8)
        nut(K, (e * 0.15, -0.12, 0.345), Z, 0.04, 0.8)


@part
def tk_stub(K, L=0.45):
    """Cut-off pipe in a head: weld collar, tube of radius 0.07, small gate valve body, screwed cap. x = outwards."""
    K.mat("tkBeige")
    turn(K, [(-0.2, 0.17), (0.03, 0.17), (0.04, 0.16), (0.04, 0.09), (0.06, 0.07)], n=24)
    K.mat("tkBare")
    turn(K, [(0.0, 0.07), (L, 0.07)], n=20)
    k = 0.6
    inside(K, parts.gate_valve, (L + 0.12, 0, 0), k=k, wheel="tkRust")
    K.mat("tkBare")
    turn(
        K,
        [
            (L + 0.235, 0.06),
            (L + 0.3, 0.06),
            (L + 0.31, 0.105),
            (L + 0.34, 0.11),
            (L + 0.38, 0.105),
            (L + 0.385, 0.03),
        ],
        n=24,
    )


def long_tank(K, x, n, z, m="tkWhite", rings=False, ends=True):
    """Storage tank with its north tip at (x, n) and its middle line z above the ground it stands on."""
    r = 3.05
    s = Shell(r, 64)
    with local(K, (x, n, z), (0, 1, 0)):
        tk_long(K, (0, 0, 0), m=m, pipes=0 if rings else 1)
        for q in (-10.9, -37.5):
            tk_saddle(K, (q, 0, 0), m=m)
            for e in (-1, 1):
                w = e * math.radians(49)
                tk_lug(K, s.at(q, w), (e, 0, 0), s.out(w), m=m)
        if rings:
            for i in range(16):
                tk_band(K, (4.2 + 2.68 * i - LONG, 0, 0), m=m, seed=i % 3)
            for q in (-9.57, -3.46, 1.81, 9.86, 16.75, 22.09, 28.07):
                tk_crate(K, (q - n, 0, r - 0.01))
            for u, h in ((-1.6, 3.2), (-0.9, 3.8), (0, 3.1), (0.5, 4.4), (1.2, 3.5), (1.8, 3.9)):
                p, _ = on_head(LONG_HEAD, 0, 1, -u, h - z)
                tk_stub(K, p, L=0.45)
        else:
            tk_caps(K, (0, 0, 0), m=m)
            tk_pads(K, (0, 0, 0), m=m)
            tk_trunnion(K, **s.spot(-24.2, 0.0), m=m, k=0.7)
        tk_caps(K, (-LONG, 0, 0), (-1, 0, 0), m=m)
        tk_vacuum(K, **s.spot(-30.0, 1.75), m=m)
        if ends:
            tk_group(K, (-LONG + 5.2, 0, -z), (-1, 0, 0))


@part
def tk_group(K):
    """Controls of a long tank, on the ground under its south end (its middle line 5.4 m up): the cabinet, main
    pipes from the belly, relief tree, hose connection. x points out, away from the tank's middle."""
    inside(K, tk_cabinet, (0, 0, 0))
    r, z = 3.05, 5.4
    s = Shell(r, 64)
    for y, x in ((-0.36, -0.62), (0.1, -0.62)):  # the two mains, up into the belly
        top = z - math.sqrt(r * r - y * y)
        spool(K, [(x, y, 0.45), (x - 0.55, y, 0.45), (x - 0.55, y, top + 0.05)], 0.034, "tkBare", 0.12, 16)
        K.mat("tkWhite")
        turn(
            K,
            [(-0.05, 0.12), (0.03, 0.12), (0.036, 0.11), (0.036, 0.06), (0.06, 0.036)],
            (x - 0.55, y, top + 0.005),
            -Z,
            24,
        )
        inside(K, parts.gate_valve, (x - 0.55, y, 1.25), (0, 0, 1), (-1, 0, 0), 0.34)
    # relief line: out of the belly, over to a post, tree on top of it beside the tank's flank
    y0 = 1.25
    top = z - math.sqrt(r * r - y0 * y0)
    spool(
        K,
        [(-1.0, y0, top + 0.05), (-1.0, y0, 1.75), (-1.0, 3.45, 1.75), (-1.0, 3.45, 2.3)],
        0.05,
        "tkBare",
        0.15,
        18,
    )
    K.mat("tkWhite")
    turn(
        K,
        [(-0.12, 0.15), (0.04, 0.15), (0.046, 0.14), (0.046, 0.075), (0.07, 0.052)],
        (-1.0, y0, top + 0.02),
        -Z,
        24,
    )
    inside(K, tk_relief, (-1.0, 3.45, 2.3), (1, 0, 0), k=1.0)
    K.mat("tkBare")
    turn(K, [(-0.026, 0.06), (-0.022, 0.095), (-0.003, 0.095), (0, 0.06)], (-1.0, 3.45, 2.3), Z, 24)
    K.mat("steelD")
    for y in (2.2, 3.2):
        rbox(K, (-1.0, y, 0.84), (0.09, 0.09, 1.66), 0.006)
        rbox(K, (-1.0, y, 0.008), (0.24, 0.24, 0.016), 0.003)
        K.mat("zinc")
        corner_screws(K, (-1.0, y, 0.016), X * 0.09, Y * 0.09, Z, 0.024)
        torus(K, (-1.0, y, 1.75), Y, 0.056, 0.007, 20, 6)
        K.mat("steelD")
    # hose connection on the other side
    y0 = -1.3
    top = z - math.sqrt(r * r - y0 * y0)
    spool(K, [(-1.0, y0, top + 0.05), (-1.0, y0, 0.75), (-0.75, y0, 0.75)], 0.05, "tkBare", 0.15, 18)
    K.mat("tkWhite")
    turn(
        K,
        [(-0.12, 0.15), (0.04, 0.15), (0.046, 0.14), (0.046, 0.075), (0.07, 0.052)],
        (-1.0, y0, top + 0.02),
        -Z,
        24,
    )
    inside(K, tk_fill, (-0.75, y0, 0.75))
    inside(K, tk_earth, (-0.25, 0.75, 0), (0, 1, 0), h=0.62)


WIDE = 32.1
WIDE_HEAD = dished(3.9, 9.0, 0.62)


@part
def tk_wide(K, m="tkIvory"):
    """Shell of the wide tanks, 7.8 m wide and 32.1 m long; its north tip is the origin and x points north."""
    r = 3.9
    s = lying(K, m, r, WIDE, WIDE_HEAD, 11, grime(12, 0.62, 0.16), n=72, extra=2, seed=4, weld=0.005,
              dents=((-19.5, 1.0, 1.0, 0.02), (-5.5, 0.9, 0.8, 0.018), (-24.5, -1.2, 1.1, 0.022)))  # fmt: skip
    for tip, e in ((0, 1), (-WIDE, -1)):
        head_ring(K, WIDE_HEAD, tip, e, 3.36, 72)
        for z in (-1.2, 1.2):
            head_seam(K, WIDE_HEAD, tip, e, [(y, z) for y in np.linspace(-3.12, 3.12, 15)])
        for y, z0, z1 in ((0.9, -1.2, 1.2), (-0.8, 1.2, 3.25), (-0.5, -3.28, -1.2)):
            head_seam(K, WIDE_HEAD, tip, e, [(y, z) for z in np.linspace(z0, z1, 7)])
    north = 37.0  # places below are counted from the row's zero line, like in rackfield.py
    for y in (33.5, 31.2, 28.9, 27.3, 25.0):  # curved plates over the crown, with a slot weld
        s.pad(K, y - north, 0, 1.05, 0.2, 0.014, 0.06)
        for w in (-0.27, 0.27):
            bead(
                K, [s.at(y - north + d, w / 1.6, 0.014) for d in (-0.1, 0, 0.1)], [s.out(w / 1.6)] * 3, 0.005
            )
    for y in (33.5, 31.2, 28.9, 27.3, 25.1, 22.6, 16.2, 14.0, 12.5, 10.3, 8.0, 6.0):  # small feet
        for a in (27, 0) if y != 22.6 else (0,):
            w = math.radians(a)
            with local(K, s.at(y - north, w, 0.012), z=s.out(w)):
                rbox(K, (0, 0, 0.0), (0.2, 0.2, 0.03), 0.005)
                for e in (-1, 1):
                    rbox(K, (0, e * 0.05, 0.055), (0.15, 0.012, 0.09), 0.002)
                turn(K, [(-0.075, 0.014), (0.075, 0.014)], (0, 0, 0.075), Y, 10)
    for y, a in ((27.7, 42), (13.1, 44), (27.7, -38), (13.1, -38)):  # round plates of the lifting points
        s.disc(K, y - north, math.radians(a), 0.45, 0.012, n=18)
        s.disc(K, y - north, math.radians(a), 0.36, 0.028, n=18)
    for q in (-8.0, -26.0):  # traces of plates that were cut off
        s.disc(K, q, -0.95, 0.42, 0.003, 0.36, 18)
    rg = np.random.default_rng(3)
    for i in range(14):  # small brackets for tubing, along the flanks
        w = (1.05 + 0.5 * (i % 2)) * (1 if i % 4 < 2 else -1)
        with local(K, s.at(-3.5 - 1.85 * i, w), z=s.out(w)):
            rbox(K, (0, 0, 0.03), (0.05, 0.16, 0.08), 0.003)
            rbox(K, (0.03, 0, 0.07), (0.09, 0.16, 0.010), 0.002)
    for i in range(22):
        s.runs(
            K,
            rg.uniform(-WIDE + 2, -2),
            rg.uniform(0.6, 1.3) * rg.choice((-1, 1)),
            0.0,
            rg.uniform(0.8, 2.4),
            1,
            i,
            width=0.007,
        )


@part
def tk_wsaddle(K, m="tkIvory", tall=1):
    """Saddle of a wide tank (radius 3.9) and its black frame. Origin on the tank's axis, x along it; the ground
    is at z = -7.2. tall = 1: with the high face plates and their round ends; 0: only the part under the belly."""
    r, base, side = 3.9, -4.62, 4.24
    s = Shell(r, 72)
    K.mat(m)
    top = 74 if tall else 42
    rows = [(a * r, -0.55, 0.55) for a in np.radians(np.linspace(-top - 9, top + 9, 31))]
    s.wrap(K, 0, math.pi, [(rows[0][0] - 0.1, -0.45, 0.45), *rows, (rows[-1][0] + 0.1, -0.45, 0.45)], 0.014)
    a = np.radians(np.linspace(-top, top, 37))
    v, f = [], []
    for w in a:  # web: from the shell out to the box formed by the base and the face plates
        u, h = math.sin(w), -math.cos(w)
        far = min(side / max(abs(u), 1e-6), base / h if h < 0 else 99)
        v += [(x, d * u, d * h) for x in (-0.012, 0.012) for d in (r + 0.012, far)]
    for i in range(len(a) - 1):
        p, q = 4 * i, 4 * i + 4
        f += [
            (p, p + 1, q + 1, q),
            (p + 2, p + 3, q + 3, q + 2),
            (p, p + 2, q + 2, q),
            (p + 1, p + 3, q + 3, q + 1),
        ]
    f += [(0, 1, 3, 2), (len(v) - 4, len(v) - 3, len(v) - 1, len(v) - 2)]
    K.add(v, f)
    for w in np.radians((-36, -26, -16, -6, 6, 16, 26, 36)):  # ribs that fan out from the shell
        u, h = math.sin(w), -math.cos(w)
        far = (base + 0.02) / h
        for e in (-1, 1):
            rib(
                K,
                [
                    (e * 0.012, r * u, r * h),
                    (e * 0.44, r * u, r * h),
                    (e * 0.44, far * u, far * h),
                    (e * 0.012, far * u, far * h),
                ],
                0.016,
                (0, -h, u),
            )
    if tall:
        for e in (-1, 1):
            for z in (-1.28, -2.05, -2.85):  # shelves between the shell and the face plate
                y = math.sqrt((r + 0.01) ** 2 - z * z)
                for x in (-1, 1):
                    rib(
                        K,
                        [
                            (x * 0.012, e * y, z),
                            (x * 0.44, e * y, z),
                            (x * 0.44, e * side, z),
                            (x * 0.012, e * side, z),
                        ],
                        0.016,
                        Z,
                    )
            y = math.sqrt((r + 0.01) ** 2 - 3.05**2)
            for x in (-1, 1):  # slanting plate below them
                rib(
                    K,
                    [
                        (x * 0.012, e * y, -3.05),
                        (x * 0.44, e * y, -3.05),
                        (x * 0.44, e * side, -4.3),
                        (x * 0.012, e * side, -4.3),
                    ],
                    0.016,
                    (0, 1.25, e * (side - y)),
                )
            rbox(K, (0, e * side, (base - 1.12) / 2), (0.92, 0.028, -1.12 - base), 0.004)
            y = math.sqrt(r * r - 0.95**2)
            rib(
                K,
                [
                    (-0.46, e * side, -1.13),
                    (0.46, e * side, -1.13),
                    (0.40, e * (y + 0.01), -0.93),
                    (-0.40, e * (y + 0.01), -0.93),
                ],
                0.022,
                (0, e * 0.2, side - y),
            )
            turn(K, [(0.0, 0.17), (0.17, 0.17)], (0, e * side, -2.75), Y * e, 24)
            turn(
                K, [(0.16, 0.44), (0.165, 0.45), (0.20, 0.45), (0.205, 0.44)], (0, e * side, -2.75), Y * e, 40
            )
            torus(K, (0, e * (side + 0.014), -2.75), Y, 0.175, 0.010, 24, 6)
            bead(K, [(x, e * (side + 0.014), -1.75) for x in (-0.44, 0, 0.44)], [(0, e, 0)] * 3, 0.006)
    wide = side + 0.12 if tall else 3.4
    rbox(K, (0, 0, base + 0.005), (1.06, 2 * wide, 0.03), 0.004)
    # black frame: beam, four legs, braces
    K.mat("black")
    K.ibeam((0, -wide, base - 0.21), (0, wide, base - 0.21), 0.5, 0.4)
    legs = (-3.6, -1.3, 1.3, 3.6) if tall else (-2.6, 2.6)
    for y in legs:
        K.ibeam((0, y, -7.17), (0, y, base - 0.41), 0.36, 0.36)
        rbox(K, (0, y, -7.17), (0.72, 0.72, 0.035), 0.004)
        for e in (-1, 1):
            rbox(K, (e * 0.13, y, base - 0.21), (0.23, 0.016, 0.36), 0.002)
            rib(
                K,
                [(e * 0.02, y - 0.18, -7.15), (e * 0.32, y - 0.18, -7.15), (e * 0.02, y - 0.18, -6.85)],
                0.014,
                Y,
            )
        K.mat("zinc")
        for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            nut(K, (0.29 * i, y + 0.29 * j, -7.152), Z, 0.046, 0.9)
            nut(K, (0.2 * i, y + 0.1 * j, base + 0.02), Z, 0.04, 0.8)
        K.mat("concL")
        rbox(K, (0, y, -7.2), (0.9, 0.9, 0.05), 0.015)
        K.mat("black")
    for p, q in zip(legs[::2], legs[1::2]) if tall else ((legs[0], legs[1]),):
        for z0, z1 in ((-6.85, base - 0.6), (base - 0.6, -6.85)):
            steelwork.angle(K, (0.03, p + 0.18, z0), (0.03, q - 0.18, z1), 0.09, 0.009, (1, 0, 0))
        for y, e in ((p, 1), (q, -1)):
            for z in (-6.8, base - 0.65):
                rbox(K, (0.012, y + e * 0.26, z), (0.012, 0.24, 0.26), 0.002)
    inside(K, tk_earth, (0.18, legs[-1], -7.2), (1, 0, 0), h=0.7)


@part
def tk_vent(K):
    """Pipe from the crown of a wide tank over its shoulder to the ground, on the side y > 0: neck with an
    expansion joint, bend, black insulated runs, a thin bare pipe beside it, post with clamps. Origin on the
    tank's axis (radius 3.9), 7.2 m above the ground."""
    R, r, far, z1 = 0.18, 3.9, 4.36, 1.76
    inside(K, tk_neck, (0, 0, r), k=0.9, R=0.2, h=0.52)
    high = z1 + far * 1.015
    d = unit(V(0, 1, -1.015))
    a = V(0, 0, high) + d * 1.15
    spool(K, [(0, 0, r + 0.5), (0, 0, high), a + d * 0.2], R, "tkBare", 0.42, 28)
    inside(K, parts.flange, a, d, (1, 0, 0), R / 0.25, m="tkBare", bolts=12)
    b, c = V(0, far, z1), V(0, far, -6.0)
    lagging(K, a + d * 0.22, b - d * 0.42, R)
    spool(K, [b - d * 0.45, b, b - Z * 0.6], R, "tkBare", 0.42, 28)
    lagging(K, b - Z * 0.5, c, R)
    spool(K, [c + Z * 0.03, (0, far, -6.62), (0, far + 1.0, -6.62)], R, "tkBare", 0.42, 28)
    inside(K, parts.blind, (0, far + 1.0, -6.62), (0, 1, 0), (0, 0, 1), R / 0.25, m="tkBare", bolts=12)
    K.mat("black")
    rbox(K, (0, far + 0.72, -6.99), (0.12, 0.12, 0.40), 0.004)
    rbox(K, (0, far + 0.72, -7.19), (0.34, 0.34, 0.02), 0.003)
    # thin pipe from a branch on the riser
    q = 0.46
    spool(
        K,
        [
            (0, 0, 5.0),
            (q, 0, 5.0),
            (q, 0.95, 5.0),
            (q, far - 0.02, 1.62),
            (q, far - 0.02, -6.3),
            (0, far, -6.3),
        ],
        0.06,
        "tkBare",
        0.2,
        16,
    )
    inside(K, parts.flange, (0.32, 0, 5.0), (1, 0, 0), k=0.24, m="tkBare", bolts=8)
    # post and arms that hold both, and two straps from the shell
    K.mat("black")
    K.ibeam((0.95, far, -7.18), (0.95, far, -0.6), 0.2, 0.2)
    rbox(K, (0.95, far, -7.185), (0.45, 0.45, 0.024), 0.003)
    for z in (-0.75, -3.6):
        rbox(K, (0.33, far + 0.30, z), (1.5, 0.10, 0.12), 0.005)
        rbox(K, (0.95, far + 0.17, z), (0.18, 0.2, 0.12), 0.004)
        K.mat("zinc")
        for x, w in ((0, R + 0.05), (q, 0.06)):
            torus(K, (x, far if x == 0 else far - 0.02, z), Z, w + 0.012, 0.010, 32, 8)
            for e in (-1, 1):
                K.tube((x + e * (w + 0.012), far, z), (x + e * (w + 0.012), far + 0.38, z), 0.010, 8)
                nut(K, (x + e * (w + 0.012), far + 0.352, z), Y, 0.03, 0.6)
        K.mat("black")
    for z in (0.55,):
        y = math.sqrt(r * r - z * z)
        for x in (-0.36, 0.30):
            rbox(K, (x, (y + far + 0.2) / 2, z), (0.012, far + 0.2 - y + 0.04, 0.1), 0.002)
        rbox(K, (-0.03, far + 0.26, z), (0.72, 0.016, 0.1), 0.002)
    K.mat("zinc")
    corner_screws(K, (0.95, far, -7.172), X * 0.17, Y * 0.17, Z, 0.034)


def wide_tank(K, x, n, z, side, pipe=True):
    """Wide tank with its north tip at (x, n); side = -1 or 1: where its vent pipe comes down (west, east);
    pipe = the bottom outlet has a pipe on it."""
    s = Shell(3.9, 72)
    m = "tkIvory"
    with local(K, (x, n, z), (0, 1, 0)):
        tk_wide(K, (0, 0, 0), m=m)
        for y, tall in ((11, 1), (20.3, 0), (29.6, 1)):
            tk_wsaddle(K, (y - n, 0, 0), m=m, tall=tall)
        tk_hatch(K, (20.0 - n, 0, 3.9), m=m)
        tk_vent(K, (21.55 - n, 0, 0), (-side, 0, 0))
        tk_blind(K, **s.spot(8.5 - n, 0.0), k=0.8, pad=m)
        tk_port(K, **s.spot(9.6 - n, 0.12), m=m)
        for q in (13.1 - n, 27.7 - n):
            for e in (-1, 1):
                tk_burst(K, **s.spot(q + 2.1, e * 0.86), k=0.62, m=m)
        tk_vacuum(K, **s.spot(17.5 - n, side * -1.45), m=m)
        # heads: capped nozzle, box, hazard diamond, plate, tubing
        for tip, e in ((-WIDE, -1), (0, 1)):
            p, q = on_head(WIDE_HEAD, tip, e, 0.3, 2.4)
            tk_blind(K, p, (0, 0, 1), q, 0.5, pad=m)
            p, q = on_head(WIDE_HEAD, tip, e, 1.55, 0.35)
            tk_diamond(K, p + q * 0.004, np.cross(Z, q), q, 1.3)
            p, q = on_head(WIDE_HEAD, tip, e, -0.6 * e, -2.6)
            tk_port(K, p, (0, 0, 1), q, 0.8, m=m)
            p, q = on_head(WIDE_HEAD, tip, e, -1.4 * e, 0.2)
            tk_nameplate(K, p, np.cross(Z, q), q, 1.3, m=m)
        if pipe:
            tk_neck(K, (35.2 - n, 0, -3.88), (1, 0, 0), (0, 0, -1), 1.05, m=m)
        else:
            tk_blind(K, (35.2 - n, 0, -3.88), (1, 0, 0), (0, 0, -1), 0.9, pad=m)
