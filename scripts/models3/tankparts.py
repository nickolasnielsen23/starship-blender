"""Storage tanks in detail: shells with their weld seams and dirt, heads, saddles, legs and what is bolted on.

Used like parts.py (same rules): a part is placed with name(K, at, x=, z=, k=, look...), and all copies share
their meshes. On a tank a part's origin lies on the shell, z points outwards and x along the tank (up on an
upright one). Shapes after ground-level photos of 5 November 2026 and aerial photos of 7 and 13 December 2026.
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
        "tkSoot": (0.70, 0.69, 0.66),  # thin grey lines that rain leaves on the paint
        "tkRust": (0.47, 0.27, 0.15),
        "tkTag": (0.09, 0.43, 0.30),  # tags on the valves
        "tkTan": (0.66, 0.49, 0.25),  # name strips
        "tkBare": (0.56, 0.52, 0.46),  # dull stainless of the nozzles and expansion joints
        "tkFoam": (0.72, 0.50, 0.22),  # cut end of pipe insulation
        "brass": (0.62, 0.47, 0.20),
    }
)
PAINT = materials.surf(0.54, 3.5, (0.03, 0.035, 0.05), 0.08, streak=0.12, part=(0.24, 0.0))
materials.SURF.update(
    {
        **dict.fromkeys(("tkWhite", "tkIvory", "tkBeige", "tkLinen"), PAINT),
        "tkRun": materials.surf(0.75, 0.5, (0.10, 0.11, 0.12), 0.08, part=(0.38, 0.0)),
        "tkSoot": materials.surf(0.75, 0.5, (0.10, 0.10, 0.10), 0.08, part=(0.24, 0.0)),
        "tkTan": materials.surf(0.55, 0.6, (0.06, 0.06, 0.06), 0.06),
        "tkTag": materials.surf(0.45, 0.6, (0.03, 0.03, 0.03), 0.05),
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
        T = tone(Q, A)
        near = np.clip(r / (0.6 * s.r), 0, 1)[:, None]  # calmer where the flats of a head meet
        T = T.mean(1, keepdims=True) * (1 - near) + T * near
        K.add(v, f, np.clip(T, 0, 1).ravel().tolist())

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
            steps = [0, 0.15, 0.5, 0.8, 1.0]
            if not self.upright:  # a point at every edge between two flats, or the line cuts into the shell
                flat = 2 * math.pi / self.n
                a = abs(math.remainder(w, 2 * math.pi))
                edges = np.arange(math.ceil(a / flat), math.floor((a + long / self.r) / flat) + 1) * flat - a
                steps = sorted({0.0, 1.0, *(u for u in (edges * self.r / long).tolist() if 0.03 < u < 0.97)})
            for u in steps:
                b = half * (1 - u) ** 0.6 + 0.0015
                x = e + 0.008 * math.sin(5 * u + i)
                for side in (-b, b):
                    if self.upright:
                        v.append(self.at(q - long * u, w + (x + side) / self.r, 0.0025))
                    else:
                        turned = w + math.copysign(long * u / self.r, math.remainder(w, 2 * math.pi) or 1)
                        v.append(self.at(q + x + side, turned, 0.0025))
            K.add(
                v,
                [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(len(steps) - 1)],
                [0.36 + 0.64 * u for u in steps for _ in (0, 1)],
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
        return base + fleck - 0.26 * down**2 - strong * column * np.clip((down - start) / 0.35, 0, 1)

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
def tk_burst(K, m="tkIvory", pad=1):
    """Lift plate of the vacuum space: square pad, collar, round cover held by three clips, yellow label,
    wire. pad = 0: with a round base instead, for heads."""
    K.mat(m)
    if pad:
        rbox(K, (0, 0, -0.03), (0.98, 0.98, 0.11), 0.012)
    else:
        turn(K, [(-0.12, 0.52), (0.020, 0.52), (0.026, 0.51), (0.026, 0.39)], d=Z, n=44)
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
def tk_dome(K, m="tkIvory"):
    """Domed cover of 1.5 m on the crown of a wide tank: ring on a pad, dished lid with bolts and two lugs."""
    K.mat(m)
    turn(K, [(-0.25, 0.90), (0.0, 0.90), (0.014, 0.89), (0.018, 0.74)], d=Z, n=48)
    turn(K, [(-0.10, 0.70), (0.10, 0.70), (0.10, 0.79), (0.135, 0.79), (0.14, 0.70)], d=Z, n=48)
    lid = [
        (0.145, 0.70),
        (0.145, 0.78),
        (0.15, 0.79),
        (0.18, 0.79),
        (0.186, 0.78),
        (0.19, 0.70),
        (0.25, 0.60),
    ]
    turn(K, [*lid, (0.31, 0.45), (0.345, 0.28), (0.36, 0.05)], d=Z, n=48)
    torus(K, (0, 0, 0.189), Z, 0.695, 0.008, 48, 6)
    K.mat("zinc")
    studs(K, (0, 0, 0.142), Z, 0.745, 28, 0.045, 0.034)
    K.mat(m)
    for e in (-1, 1):
        rib(
            K,
            [
                (e * 0.30, -0.06, 0.32),
                (e * 0.30, 0.06, 0.32),
                (e * 0.30, 0.03, 0.44),
                (e * 0.30, -0.03, 0.44),
            ],
            0.02,
            X,
        )
    turn(K, [(0.35, 0.06), (0.42, 0.06), (0.425, 0.05)], d=Z, n=16)
    K.mat("tubing")
    turn(K, [(0.42, 0.03), (0.44, 0.045), (0.47, 0.045), (0.48, 0.03)], d=Z, n=6)


@part
def tk_spigot(K, m="tkWhite"):
    """Closed nozzle in a head: thin round pad, thick bare sleeve of 0.36 m, rounded reducer, neck,
    welding-neck flange and a blind cover with twelve studs. z = outwards, x = up; 0.75 m long; a little rust
    at its root."""
    K.mat(m)
    turn(K, [(-0.10, 0.31), (0.010, 0.31), (0.014, 0.30), (0.014, 0.18)], d=Z, n=36)
    torus(K, (0, 0, 0.014), Z, 0.184, 0.010, 36, 6)
    K.mat("tkBare")
    body = [
        (0.0, 0.18),
        (0.27, 0.18),
        (0.31, 0.176),
        (0.345, 0.160),
        (0.37, 0.135),
        (0.385, 0.105),
        (0.40, 0.092),
    ]
    turn(K, [*body, (0.54, 0.09)], d=Z, n=32)
    for z, q in ((0.262, 0.180), (0.408, 0.091), (0.53, 0.090)):
        torus(K, (0, 0, z), Z, q, 0.006, 32, 6)
    turn(
        K,
        [
            (0.53, 0.09),
            (0.575, 0.115),
            (0.60, 0.120),
            (0.60, 0.200),
            (0.604, 0.205),
            (0.640, 0.205),
            (0.644, 0.200),
        ],
        d=Z,
        n=36,
    )
    turn(K, [(0.644, 0.150), (0.652, 0.150)], d=Z, n=32)
    K.mat("tubing")
    turn(K, [(0.652, 0.200), (0.656, 0.205), (0.692, 0.205), (0.696, 0.200), (0.696, 0.002)], d=Z, n=36)
    for q in (0.05, 0.09, 0.13):  # marks of the lathe
        torus(K, (0, 0, 0.6955), Z, q, 0.0012, 32, 4)
    K.mat("zinc")
    studs(K, (0, 0, 0.648), Z, 0.172, 12, 0.052, 0.030)
    K.mat("tkRust")
    torus(K, (0, 0, 0.018), Z, 0.186, 0.005, 14, 5, 130, 230)


@part
def tk_hole(K, R=0.3):
    """Opening in the skirt of an upright tank: collar with a weld, dark inside. z = outwards."""
    K.mat("tkWhite")
    turn(K, [(-0.10, R + 0.03), (0.07, R + 0.03), (0.075, R + 0.025), (0.075, R), (0.012, R)], d=Z, n=36)
    torus(K, (0, 0, 0.012), Z, R + 0.035, 0.010, 36, 6)
    K.mat("dark")
    turn(K, [(0.030, R + 0.004), (0.031, 0.01)], d=Z, n=32)


@part
def tk_sign(K):
    """Square yellow sign with a black frame and a cross, stuck on a shell. z = outwards."""
    K.mat("yellow")
    rbox(K, (0, 0, 0), (0.26, 0.26, 0.004), 0.001)
    K.mat("black")
    for e in (-1, 1):
        plate(K, (0, e * 0.115, 0.003), X * 0.12, Y * 0.006, Z, 0.001)
        plate(K, (e * 0.115, 0, 0.003), X * 0.006, Y * 0.12, Z, 0.001)
    plate(K, (0, 0.01, 0.003), X * 0.014, Y * 0.07, Z, 0.001)
    plate(K, (0, 0.03, 0.0032), X * 0.045, Y * 0.013, Z, 0.001)


@part
def tk_tape(K):
    """Triangle of three pieces of red and white tape, a mark left on the paint. z = outwards, x = up."""
    c = [V(0.17, 0, 0.003), V(-0.10, -0.15, 0.003), V(-0.10, 0.15, 0.003)]
    for i in range(3):
        a, b = c[i], c[(i + 1) % 3]
        d = (b - a) / 2
        t = unit(np.cross(Z, d))
        for name, q in (("red", 0.5), ("label", 1.5)):
            K.mat(name)
            plate(K, a + d * q + Z * 0.0007 * i, d / 2, t * 0.022, Z, 0.001)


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
def tk_tab(K, m="tkWhite"):
    """Two flat tabs with round ends and a hole, standing out from an upright shell side by side."""
    K.mat(m)
    for y in (-0.05, 0.05):
        out = [(-0.05, -0.01), (0.05, -0.01), (0.05, 0.16)]
        out += [
            (0.05 * math.cos(a), 0.17 + 0.05 * math.sin(a)) for a in np.linspace(0.3, math.pi - 0.3, 7)
        ] + [(-0.05, 0.16)]
        rib(K, [(u, y, h) for u, h in out], 0.012, Y)
        for e in (-1, 1):
            bead(K, [(u, y + e * 0.007, 0.001) for u in (-0.05, 0.05)], [(0, e, 1)] * 2, 0.006, 0.008)
            K.mat("dark")
            turn(K, [(0, 0.014), (0.0012, 0.014)], (0, y + e * 0.006, 0.17), Y * e, 12)
            K.mat(m)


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
def tk_sockets(K, m="tkWhite"):
    """Oval plate on a head with four tube sockets under black caps, one with a fitting. x = up."""
    K.mat(m)
    v = [
        (0.0 + 0.15 * math.sin(a), 0.14 * (1 if math.cos(a) > 0 else -1) + 0.15 * math.cos(a))
        for a in np.linspace(0.0, 2 * math.pi, 28, False)
    ]
    K.add(
        [(x, y, z) for z in (-0.04, 0.012) for x, y in v],
        [
            tuple(range(28)),
            tuple(range(28, 56)),
            *((i, (i + 1) % 28, 28 + (i + 1) % 28, 28 + i) for i in range(28)),
        ],
    )
    bead(K, [(x * 1.02, y * 1.02, 0.0) for x, y in v], [Z] * 28, 0.008, closed=True)
    for x, y in ((0.06, 0.13), (0.06, -0.02), (-0.045, 0.06), (-0.045, -0.12)):
        K.mat("tubing")
        turn(K, [(0.0, 0.026), (0.03, 0.026), (0.034, 0.02), (0.07, 0.02)], (x, y, 0.01), Z, 14)
        K.mat("rubber")
        turn(K, [(0.05, 0.03), (0.054, 0.034), (0.10, 0.034), (0.106, 0.028)], (x, y, 0.01), Z, 16)
    fitting(K, (-0.045, -0.12, 0.07), -Y, 0.012)
    K.mat("tubing").tube((-0.045, -0.12, 0.07), (-0.045, -0.24, 0.07), 0.012, 10)


@part
def tk_padeye(K, m="tkWhite"):
    """Small eye on a round pad: triangular plate with a hole, for slinging pipes under the belly."""
    K.mat(m)
    turn(K, [(-0.03, 0.15), (0.010, 0.15), (0.014, 0.145)], d=Z, n=24)
    out = [(-0.075, 0.012), (0.075, 0.012), (0.045, 0.10), (0.025, 0.125), (-0.025, 0.125), (-0.045, 0.10)]
    rib(K, [(u, 0, h) for u, h in out], 0.02, Y)
    for e in (-1, 1):
        bead(K, [(u, e * 0.012, 0.013) for u in (-0.075, 0, 0.075)], [(0, e, 1)] * 3, 0.006, 0.008)
        K.mat("tkRust")
        turn(K, [(0, 0.024), (0.0012, 0.024)], (0, e * 0.01, 0.085), Y * e, 14)
        K.mat(m)


@part
def tk_padpair(K, m="tkWhite", gap=0.5):
    """Two square feet with round corners, side by side on an upright shell, for a ladder or a pipe
    bracket."""
    K.mat(m)
    for y in (-gap / 2, gap / 2):
        rbox(K, (0, y, 0.0), (0.34, 0.30, 0.03), 0.01)
        rbox(K, (0, y, 0.045), (0.27, 0.23, 0.08), 0.025)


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
    """Hazard diamond: four coloured squares with the health, fire and reaction numbers. z = outwards, y =
    up."""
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
                "a": (0, 1, 1),
                "d": (0, -1, 1),
                "g": (0, 0, 1),
                "b": (1, 0.5, 0),
                "c": (1, -0.5, 0),
                "e": (-1, -0.5, 0),
                "f": (-1, 0.5, 0),
            }[g]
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
    """Large inspection neck on the crown of a wide tank: bent pad, bellows with tie rods, bolted cover of 1.4
    m with two handles and a relief plug."""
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
    """Nozzle with an expansion joint for a pipe of radius R: pad, bellows with tie rods, flange; the pipe
    goes on at z = h + 0.36 R."""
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
    K.mat("tkRust")
    rg = np.random.default_rng(2)
    for i in range(bolts):
        a = 2 * math.pi * (i + 0.5) / bolts
        c = V(math.cos(a), math.sin(a), 0) * 0.33 * k
        long = rg.uniform(0.02, 0.09) * k
        if c[0] > -0.2 * k:
            plate(K, c - X * (0.03 * k + long) + Z * (0.2 + 0.2 * k), X * long, Y * 0.006 * k, Z, 0.001)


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
    """Relief tree of a cold tank: inlet flange at z = 0 (pipe of radius 0.05), change-over valve with its
    handle, a safety valve and a burst disc on each side, tail pipes that turn up under loose rain caps."""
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
    """Hose connection for a tanker: pipe of radius 0.05 along +x from the origin, gate valve, check valve
    body, drain, coupling under a cap that hangs on a chain, and the prop under it down to z = -0.75."""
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
    """Piping cabinet of a cold tank: open doors, level and pressure gauges, regulators, valves, tubing.
    Origin on the ground in the middle, front towards +x; 1.4 m wide, 0.55 m deep, 2.05 m high."""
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
    for y in (-0.36, 0.36):  # pressed panels on the back, each with a cross fold and vents
        rbox(K, (-d - 0.008, y, 1.40), (0.012, 0.62, 1.10), 0.006)
        rbox(K, (-d - 0.015, y, 1.40), (0.010, 0.52, 1.00), 0.005)
        for i in range(6):
            K.beam(
                (-d - 0.024, y - 0.16, 1.68 + 0.035 * i),
                (-d - 0.024, y + 0.16, 1.68 + 0.035 * i),
                0.020,
                0.012,
                up=(-1, 0, 1),
            )
        for e in (-1, 1):
            K.beam(
                (-d - 0.021, y - 0.2, 1.22 - 0.22 * e),
                (-d - 0.021, y + 0.2, 1.22 + 0.22 * e),
                0.010,
                0.006,
                up=(1, 0, 0),
            )
    K.mat("zinc")
    for y in (-0.655, -0.02, 0.02, 0.655):
        for z in np.linspace(z0 + 0.1, z1 - 0.1, 7):
            turn(K, [(0, 0.011), (0.004, 0.010), (0.007, 0.005)], (-d - 0.014, y, z), -X, 8)
    K.mat(m)
    rbox(K, (0, 0, z0), (2 * d, 2 * w, 0.014), 0.002)
    K.hexa(
        [
            (-d - 0.05, -w - 0.05, z1 + 0.02),
            (d + 0.10, -w - 0.05, z1 - 0.03),
            (d + 0.10, w + 0.05, z1 - 0.03),
            (-d - 0.05, w + 0.05, z1 + 0.02),
        ]
        + [
            (-d - 0.05, -w - 0.05, z1 + 0.034),
            (d + 0.10, -w - 0.05, z1 - 0.016),
            (d + 0.10, w + 0.05, z1 - 0.016),
            (-d - 0.05, w + 0.05, z1 + 0.034),
        ]
    )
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
    """Earth strap: lug plate on the steel at z = h, braid, clamp on a rod in a small inspection pit in
    front."""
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
    """Ladder with a safety cage, h high from the origin: flat-bar rails, round rungs every 0.3 m, wall
    brackets 0.2 m deep towards -x (the first at z = low), hoops with straps from cage up, end 1.1 m above the
    last bracket."""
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
    """Handrail along x from 0 to L, 1.1 m high: tubes with ball joints, posts bolted to the edge, kick
    plate."""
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
    """Web of a saddle: upright plate across the tank, cut to the shell between -w0 and w0 degrees off
    straight down, half wide at the bottom."""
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
    """Saddle of a long tank (radius 3.05) with all that stands under it. Origin on the tank's axis, x along
    the tank; the ground is at z = -5.4. Wear plate, web, seven ribs, end plates with a ring, base plate with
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
    """Point and outward normal on a dished head with its tip at x = tip; e = +1 or -1 for the end it
    closes."""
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


def head_runs(K, head, tip, e, count, seed, m="tkSoot", below=()):
    """Thin lines that rain has drawn down a head, most of them from its upper edge, or from below fittings
    at the points (y, z)."""
    rg = np.random.default_rng(seed)
    r = head[-1][1]
    K.mat(m)
    for i in range(count):
        y = rg.uniform(-0.85, 0.85) * r
        edge = math.sqrt((0.93 * r) ** 2 - y * y)
        z = edge if rg.random() < 0.55 else rg.uniform(-0.6, 0.9) * edge
        if below:
            y, z = below[i % len(below)] + rg.normal(0, 0.06, 2) * (1, 0.2)
            edge = math.sqrt(max((0.96 * r) ** 2 - y * y, 0.1))
        long = max(min(rg.uniform(0.15, 0.9) * r, z + edge), 0.1)
        half = rg.uniform(0.002, 0.006) * (3 if below else 1)
        steps = [0.0]
        while steps[-1] < 1:
            bend = math.hypot(y, z - long * steps[-1]) > 0.76 * r
            steps.append(min(steps[-1] + (0.035 if bend else 0.14) / long, 1.0))
        n = len(steps) - 1
        v = []
        for u in steps:
            c, o = on_head(head, tip, e, y + 0.010 * math.sin(4 * u + i), z - long * u)
            v += [c + o * 0.004 + Y * k * (half * (1 - u) ** 0.5 + 0.001) for k in (-1, 1)]
        f = [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(n)]
        K.add(v, f, [0.42 + 0.58 * u for u in steps for _ in (0, 1)])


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
STUBS = (  # valves on the north head of a banded tank: x east of its middle, height, scale
    *((0.17, 5.75, 0.8), (-0.21, 5.75, 1.0)),
    *((1.86, 4.71, 1.1), (0.57, 4.71, 0.9), (-1.0, 4.71, 0.8), (-1.64, 4.71, 0.9), (-2.2, 4.75, 0.7)),
    *((1.21, 3.4, 0.9), (0.62, 3.24, 0.7), (-0.26, 3.4, 1.3), (-1.04, 3.3, 0.8), (-1.55, 3.35, 0.8)),
)
SPARE = (
    (-0.75, -1.35, 0.85),
    (0.0, -1.0, 0.85),
    (0.75, -1.35, 0.85),
)  # closed nozzles, north head: y, z, scale
GROUP = (
    (0.45, -0.85, 1.0),
    (1.1, -0.7, 0.9),
    (0.3, -1.5, 1.0),
    (1.0, -1.35, 1.0),
    (1.75, -0.45, 0.6),
    (-0.45, -1.2, 0.7),
)  # south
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
        grime(5, 0.62, 0.5) if pipes else grime(6, 0.46, 0.62),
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
    for i in range(46):  # thin dirt lines from the shoulder down the flank
        w = rg.uniform(0.5, 1.2) * rg.choice((-1, 1))
        s.runs(K, rg.uniform(-LONG + 2, -2), w, 0.0, rg.uniform(1.5, 4.0), 1, i, "tkSoot", 0.008)
    head_runs(K, LONG_HEAD, 0, 1, 60, 1)
    if not pipes:
        head_runs(K, LONG_HEAD, 0, 1, 42, 7, "tkRun", [(-u, h - 5.4 - 0.19 * k) for u, h, k in STUBS])
    head_runs(K, LONG_HEAD, -LONG, -1, 45, 2)
    head_runs(K, LONG_HEAD, -LONG, -1, 26, 9, "tkRun", [(y, h - 0.31 * k) for y, h, k in GROUP])
    if pipes:
        head_runs(K, LONG_HEAD, 0, 1, 14, 4, "tkRun", [(y, h - 0.31 * k) for y, h, k in SPARE])


@part
def tk_pads(K, m="tkWhite"):
    """What sits on the north head of a long tank: small valve with its tube at the lower left, two square
    pads, a bracket with a bolt, nameplate."""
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
    p, n = on_head(LONG_HEAD, 0, 1, -1.35, -0.2)
    inside(K, tk_nameplate, p, np.cross(Z, n), n, 1.3, m=m)


@part
def tk_band(K, m="tkBeige", seed=0):
    """Stiffening ring round a long tank (radius 3.05): channel bent on edge, two bolted ears on the crown,
    rust along the top."""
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
    for e in (-0.075, -0.025, 0.025, 0.075):  # rust flakes on the outside, thinning out down the sides
        a = -1.25
        while a < 1.25:
            long = rg.uniform(0.04, 0.35) * (1.4 - abs(a))
            if rg.random() < 1.08 - 0.7 * abs(a):
                half = rg.uniform(0.018, 0.036)
                flat = 2 * math.pi / n
                mid = np.arange(math.ceil(a / flat + 0.05), math.floor((a + long) / flat - 0.05) + 1) * flat
                t = np.array([a, *mid, a + long])
                edge = half * rg.uniform(0.35, 1.0, (2, len(t)))
                p = [
                    (e + s * edge[(s + 1) // 2][i], (r + 0.118) * math.sin(q), (r + 0.118) * math.cos(q))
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
    """Rusty bracket on the crown of a banded tank: foot plate, four cut plates with a hole, cap with two
    bolts."""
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
def tk_stub(K, foot=0.0):
    """Nozzle low in the head of a cold tank with its long-stemmed valve: rusty weld collar, sleeve, bare
    pipe, round valve body with bolted bonnet, stem housing of 0.55 m, spoked wheel, cover of polished steel
    with eight bolts, white flat bar from the head to the stem, green tag. x = outwards, z = up; foot = how
    far the head stands forward or back 0.74 m above the nozzle."""
    K.mat("tkBare")
    turn(K, [(-0.2, 0.135), (0.05, 0.135), (0.09, 0.128), (0.12, 0.10), (0.13, 0.062), (0.24, 0.060)], n=28)
    K.mat("tkRust")
    torus(K, (0.012, 0, 0), X, 0.140, 0.012, 28, 6)
    turn(K, [(0.045, 0.137), (0.050, 0.1375), (0.055, 0.136)], n=28)
    K.mat("tkBare")
    c = 0.33  # middle of the body
    turn(
        K,
        [
            (c - 0.11, 0.062),
            (c - 0.10, 0.075),
            (c - 0.06, 0.102),
            (c, 0.112),
            (c + 0.06, 0.102),
            (c + 0.10, 0.078),
            (c + 0.13, 0.070),
            (c + 0.17, 0.070),
        ],
        n=28,
    )
    for x in (0.135, c - 0.105, c + 0.12):
        torus(K, (x, 0, 0), X, 0.068, 0.007, 24, 6)
    turn(K, [(0.07, 0.075), (0.12, 0.072), (0.135, 0.092), (0.15, 0.092)], (c, 0, 0), Z, 24)
    K.mat("tubing")
    turn(
        K,
        [(c + 0.165, 0.10), (c + 0.170, 0.145), (c + 0.196, 0.145), (c + 0.200, 0.140), (c + 0.200, 0.002)],
        n=36,
    )
    for q in (0.03, 0.06, 0.09):
        torus(K, (c + 0.1995, 0, 0), X, q, 0.0012, 28, 4)
    turn(K, [(0.151, 0.094), (0.176, 0.094), (0.179, 0.088), (0.179, 0.03)], (c, 0, 0), Z, 24)
    K.mat("zinc")
    screws(K, (c + 0.200, 0, 0), X, 0.112, 8, 0.030)
    screws(K, (c, 0, 0.178), Z, 0.074, 8, 0.020)
    K.mat("tkBare")
    turn(K, [(0.176, 0.040), (0.19, 0.030), (0.62, 0.030), (0.625, 0.034), (0.65, 0.034)], (c, 0, 0), Z, 18)
    K.mat("tkTag")
    turn(K, [(0.30, 0.0308), (0.30, 0.0315), (0.335, 0.0315), (0.335, 0.0308)], (c, 0, 0), Z, 18)
    K.mat("black")
    turn(K, [(0.65, 0.036), (0.655, 0.040), (0.695, 0.040), (0.70, 0.02)], (c, 0, 0), Z, 6)
    K.mat("tubing")
    K.tube((c, 0, 0.69), (c, 0, 0.80), 0.012, 10)
    K.mat("zinc")
    torus(K, (c, 0, 0.785), Z, 0.135, 0.013, 32, 8)
    turn(K, [(0.745, 0.022), (0.75, 0.028), (0.785, 0.026), (0.79, 0.016)], (c, 0, 0), Z, 14)
    for i in range(3):
        o = V(math.cos(2.094 * i + 0.4), math.sin(2.094 * i + 0.4), 0)
        K.beam(V(c, 0, 0.762) + o * 0.02, V(c, 0, 0.783) + o * 0.128, 0.020, 0.010, up=Z)
    nut(K, (c, 0, 0.792), Z, 0.026, 0.6)
    # white flat bar from the head to a clamp on the stem housing
    K.mat("tkWhite")
    K.beam((foot - 0.02, 0.045, 0.74), (c + 0.01, 0.045, 0.50), 0.006, 0.05, up=(0, 1, 0))
    rbox(K, (foot - 0.015, 0.045, 0.75), (0.07, 0.12, 0.12), 0.004)
    K.mat("zinc")
    torus(K, (c, 0, 0.50), Z, 0.034, 0.006, 18, 5)
    nut(K, (c - 0.01, 0.050, 0.50), Y, 0.020, 0.6)
    K.mat("tkTag")  # tag on a wire, name strip on the head
    a = V(c + 0.05, -0.125, 0.70)
    K.beam(a, a + V(0.02, -0.03, -0.09), 0.055, 0.002, up=(1, 0, 0))
    parts.cable(K, (c + 0.045, -0.128, 0.785), a, 0.004, 0.0018, 5, 5)


@part
def tk_strip(K):
    """Tan name strip stuck on a head, with marks instead of letters. z = outwards, x = up."""
    K.mat("tkTan")
    rbox(K, (0, 0, 0.0), (0.055, 0.42, 0.010), 0.001)
    K.mat("rubber")
    for i, w in enumerate((0.05, 0.075, 0.035, 0.06, 0.05)):
        plate(K, (0, 0.15 - 0.075 * i, 0.006), Y * w * 0.4, X * 0.013, Z, 0.001)


@part
def tk_upvent(K):
    """Open vent pipe on a head: small welded pad with rusty edges, short pipe, bend upwards. z = outwards, x
    = up."""
    K.mat("tkWhite")
    rbox(K, (0, 0, 0), (0.15, 0.15, 0.03), 0.010)
    K.mat("tkRust")
    for y, long in ((-0.06, 0.34), (-0.045, 0.2), (0.055, 0.12)):
        plate(K, (-0.075 - long / 2, y, 0.004), Y * 0.006, X * long / 2, Z, 0.002)
    K.beam((-0.076, -0.07, 0.012), (-0.076, 0.06, 0.012), 0.008, 0.006)
    K.mat("tkBare")
    bent(K, [(0, 0, 0), (0, 0, 0.12), (0.30, 0, 0.12)], 0.030, 0.085, 16)
    torus(K, (0, 0, 0.018), Z, 0.032, 0.006, 18, 6)
    turn(K, [(0.285, 0.031), (0.30, 0.031), (0.30, 0.026), (0.24, 0.026)], (0, 0, 0.12), X, 18)
    K.mat("dark")
    turn(K, [(0, 0.026), (0.001, 0.026)], (0.245, 0, 0.12), X, 14)


@part
def tk_strap(K):
    """Bent strap on a head with one bolt, rust from both of its feet. z = outwards, x = up."""
    K.mat("steelD")
    w = [(-0.17, 0.0), (-0.13, 0.0), (-0.10, 0.055), (0.10, 0.055), (0.13, 0.0), (0.17, 0.0)]
    for (a, h), (b, q) in zip(w, w[1:]):
        K.beam((0, a, h + 0.004), (0, b, q + 0.004), 0.085, 0.007, up=(0, 0, 1))
    K.mat("tubing")
    nut(K, (0, -0.02, 0.063), Z, 0.036, 0.8)
    K.mat("tkRust")
    for y in (-0.165, -0.14, 0.142, 0.16):
        long = 0.2 + 0.25 * abs(math.sin(40 * y))
        plate(K, (-0.04 - long / 2, y, 0.004), Y * 0.006, X * long / 2, Z, 0.002)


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
            for u, h, k in STUBS:
                p, _ = on_head(LONG_HEAD, 0, 1, -u, h - z)
                far = depth(LONG_HEAD, math.hypot(u, h - z)) - depth(
                    LONG_HEAD, math.hypot(u, h - z + 0.74 * k)
                )
                tk_stub(K, p, k=k, foot=round(far / k * 20) / 20)
                p, o = on_head(LONG_HEAD, 0, 1, -u - 0.12, h - z + 0.95 * k)
                tk_strip(K, p, (0, 0, 1), o)
            for y, h in ((-1.3, 1.35), (1.1, 1.6), (0.35, 1.9)):
                p, o = on_head(LONG_HEAD, 0, 1, y, h)
                tk_upvent(K, p, (0, 0, 1), o)
            for y, h in ((-0.9, 1.75), (1.55, 0.75)):
                p, o = on_head(LONG_HEAD, 0, 1, y, h)
                tk_strap(K, p, (0, 0, 1), o)
            p, o = on_head(LONG_HEAD, 0, 1, -0.22, -1.62)
            t = unit(np.cross(Z, o))
            tk_diamond(K, p + o * 0.012, unit(t + 0.3 * np.cross(o, t)), o, 1.1)
        else:
            tk_caps(K, (0, 0, 0), m=m)
            tk_pads(K, (0, 0, 0), m=m)
            for y, h, k in SPARE:
                p, o = on_head(LONG_HEAD, 0, 1, y, h)
                tk_spigot(K, p, (0, 0, 1), o, k, m=m)
            p, o = on_head(LONG_HEAD, 0, 1, 0.1, 0.05)
            tk_sockets(K, p, (0, 0, 1), o, m=m)
            tk_trunnion(K, **s.spot(-24.2, 0.0), m=m, k=0.7)
        tk_caps(K, (-LONG, 0, 0), (-1, 0, 0), m=m)
        for y, h, k in GROUP:
            p, o = on_head(LONG_HEAD, -LONG, -1, y, h)  # group of closed nozzles low on the south head
            tk_spigot(K, p, (0, 0, 1), o, k, m=m)
        if ends:
            for y, h in ((-1.2, -0.75), (-0.9, -1.75)):
                p, o = on_head(LONG_HEAD, -LONG, -1, y, h)
                tk_tape(K, p, (0, 0, 1), o)
        tk_vacuum(K, **s.spot(-30.0, 1.75), m=m)
        for q in (-5.5, -14.5, -20.5, -28.0, -33.5, -43.0):  # small eyes under the belly
            for e in (-1, 1):
                tk_padeye(K, **s.spot(q, e * 2.35), m=m)
        if ends:
            with local(K, (-LONG + 5.2, 0, -z), (-1, 0, 0)):
                controls(K)


@part
def tk_mains(K, r=3.05, high=5.4, y1=3.45):
    """Pipes between the belly of a tank (radius r, middle line at height high) and its controls on the
    ground: two mains to the cabinet, the relief line to a post at y = y1, the line to the hose connection."""

    def outlet(x, y, q):
        """Collar where a pipe of radius q leaves the belly; returns its height."""
        top = high - math.sqrt(r * r - y * y)
        w = q * 2.8
        K.mat("tkWhite")
        prof = [(-0.12, w), (0.04, w), (0.046, w - 0.01), (0.046, q * 1.6), (0.07, q + 0.003)]
        turn(K, prof, (x, y, top + 0.02), -Z, 24)
        return top + 0.05

    for y in (-0.36, 0.1):
        up = outlet(-1.17, y, 0.034)
        spool(K, [(-0.62, y, 0.45), (-1.17, y, 0.45), (-1.17, y, up)], 0.034, "tkBare", 0.12, 16)
    y0 = min(1.25, 0.6 * r)
    up = outlet(-1.0, y0, 0.05)
    spool(K, [(-1.0, y0, up), (-1.0, y0, 1.75), (-1.0, y1, 1.75), (-1.0, y1, 2.3)], 0.05, "tkBare", 0.15, 18)
    turn(K, [(-0.026, 0.06), (-0.022, 0.095), (-0.003, 0.095), (0, 0.06)], (-1.0, y1, 2.3), Z, 24)
    for y in (y0 + 0.4 * (y1 - y0), y1 - 0.25) if y1 > 2.5 else (y1 - 0.26,):
        K.mat("steelD")
        rbox(K, (-1.0, y, 0.84), (0.09, 0.09, 1.66), 0.006)
        rbox(K, (-1.0, y, 0.008), (0.24, 0.24, 0.016), 0.003)
        K.mat("zinc")
        corner_screws(K, (-1.0, y, 0.016), X * 0.09, Y * 0.09, Z, 0.024)
        torus(K, (-1.0, y, 1.75), Y, 0.056, 0.007, 20, 6)
    y0 = -min(1.3, 0.62 * r)
    up = outlet(-1.0, y0, 0.05)
    spool(K, [(-1.0, y0, up), (-1.0, y0, 0.75), (-0.75, y0, 0.75)], 0.05, "tkBare", 0.15, 18)


def controls(K, r=3.05, z=5.4, y1=3.45):
    """Controls of a lying tank on the ground under its end: cabinet, mains, relief tree, hose connection. The
    frame's origin lies on the ground below the axis, x points out from under the tank."""
    tk_cabinet(K, (0, 0, 0))
    tk_mains(K, (0, 0, 0), r=r, high=z, y1=y1)
    for y in (-0.36, 0.1):
        parts.gate_valve(K, (-1.17, y, 1.25), (0, 0, 1), (-1, 0, 0), 0.34)
    tk_relief(K, (-1.0, y1, 2.3))
    tk_fill(K, (-0.75, -min(1.3, 0.62 * r), 0.75))
    tk_earth(K, (-0.25, 0.75, 0), (0, 1, 0), h=0.62)


WIDE = 32.1
WIDE_HEAD = dished(3.9, 9.0, 0.62)


@part
def tk_wide(K, m="tkIvory"):
    """Shell of the wide tanks, 7.8 m wide and 32.1 m long; its north tip is the origin and x points north."""
    r = 3.9
    s = lying(
        K,
        m,
        r,
        WIDE,
        WIDE_HEAD,
        11,
        grime(12, 0.62, 0.16),
        n=72,
        extra=2,
        seed=4,
        weld=0.005,
        dents=((-19.5, 1.0, 1.0, 0.02), (-5.5, 0.9, 0.8, 0.018), (-24.5, -1.2, 1.1, 0.022)),
    )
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
            "tkSoot",
            0.007,
        )
    head_runs(K, WIDE_HEAD, 0, 1, 26, 3)
    head_runs(K, WIDE_HEAD, -WIDE, -1, 26, 4)


@part
def tk_wsaddle(K, m="tkIvory", tall=1):
    """Saddle of a wide tank (radius 3.9) and its black frame. Origin on the tank's axis, x along it; the
    ground is at z = -7.2. tall = 1: with the high face plates and their round ends; 0: only the part under
    the belly."""
    r, base, side = 3.9, -4.62, 4.24 if tall else 3.05
    s = Shell(r, 72)
    K.mat(m)
    top = 74 if tall else 42
    rows = [(a * r, -0.55, 0.55) for a in np.radians(np.linspace(-top - 9, top + 9, 31))]
    ends = [(0.0, 0.55), (0.30 if tall else 0.02, 0.55), (0.42, 0.53), (0.50, 0.47), (0.54, 0.40)]
    if not tall:
        ends = [(0.05, 0.53), (0.12, 0.47), (0.15, 0.40)]
    low, high = rows[0][0], rows[-1][0]
    rows = [(low - d, -h, h) for d, h in reversed(ends)] + rows[1:-1] + [(high + d, -h, h) for d, h in ends]
    s.wrap(K, 0, math.pi, rows, 0.014)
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
    for w in np.radians(
        (-36, -26, -16, -6, 6, 16, 26, 36) if tall else (-24, -12, 0, 12, 24)
    ):  # ribs that fan out from the shell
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
    else:
        z = -math.sqrt(r * r - 2.62**2)
        for e in (-1, 1):
            rbox(K, (0, e * side, (base - 3.36) / 2), (0.92, 0.028, -3.36 - base), 0.004)
            top = [
                (-0.46, e * side, -3.37),
                (0.46, e * side, -3.37),
                (0.46, e * 2.62, z),
                (-0.46, e * 2.62, z),
            ]
            rib(K, top, 0.022, (0, e * (z + 3.37), side - 2.62))
    wide = side + 0.12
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
        tk_dome(K, **s.spot(23.85 - n, 0.0), m=m)
        tk_port(K, **s.spot(9.6 - n, 0.12), m=m)
        for q in (13.1 - n, 27.7 - n):
            for e in (-1, 1):
                tk_burst(K, **s.spot(q + 2.1, e * 0.86), k=0.62, m=m)
        tk_vacuum(K, **s.spot(17.5 - n, side * -1.45), m=m)
        # heads: capped nozzle, box, hazard diamond, plate, tubing
        for tip, e in ((-WIDE, -1), (0, 1)):
            p, q = on_head(WIDE_HEAD, tip, e, 0.3, 2.4)
            tk_blind(K, p, (0, 0, 1), q, 0.5, pad=m)
            p, q = on_head(WIDE_HEAD, tip, e, 1.7 * e, 0.45)
            tk_diamond(K, p + q * 0.004, np.cross(Z, q), q)
            p, q = on_head(WIDE_HEAD, tip, e, -0.6 * e, -2.6)
            tk_port(K, p, (0, 0, 1), q, 0.8, m=m)
            p, q = on_head(WIDE_HEAD, tip, e, -1.5 * e, -0.55)
            tk_nameplate(K, p, np.cross(Z, q), q, 1.3, m=m)
        if pipe:
            tk_neck(K, (35.2 - n, 0, -3.88), (1, 0, 0), (0, 0, -1), 1.05, m=m)
        else:
            tk_blind(K, (35.2 - n, 0, -3.88), (1, 0, 0), (0, 0, -1), 0.9, pad=m)


# ---- the white tanks in the pit of the farm

PIT = {"a": 39.9, "b": 26.5}  # length of the tanks in the west and in the east bank
PIT_HEAD = dished(1.65, 2.4, 0.4)


@part
def tk_pit(K, bank="a"):
    """Shell of a tank in the pit, 3.3 m wide; its north tip is the origin and x points north."""
    L, m = PIT[bank], "tkWhite"
    dents = ((-L * 0.3, 0.9, 0.4, 0.012), (-L * 0.62, -1.2, 0.5, 0.015))
    dirt = grime(21 if bank == "a" else 22, 0.62, 0.4)
    s = lying(K, m, 1.65, L, PIT_HEAD, 18 if bank == "a" else 12, dirt, dents=dents, seed=6, weld=0.007)
    for tip, e in ((0, 1), (-L, -1)):
        K.mat(m)
        head_ring(K, PIT_HEAD, tip, e, 1.22)
        head_seam(K, PIT_HEAD, tip, e, [(y, 0.35 * e) for y in np.linspace(-1.15, 1.15, 33)])
        head_runs(K, PIT_HEAD, tip, e, 24, 5 + e)
    rg = np.random.default_rng(3)
    for i in range(24):
        w = rg.uniform(0.6, 1.3) * rg.choice((-1, 1))
        s.runs(K, rg.uniform(-L + 1.2, -1.2), w, 0.0, rg.uniform(0.6, 1.8), 1, i, "tkSoot", 0.007)
    K.mat("steelD")  # two small handles on the south crown
    for y in (-0.35, 0.35):
        c, w = s.at(-L + 1.6, y / 1.65), s.out(y / 1.65)
        bent(
            K, [c + X * 0.12, c + X * 0.12 + w * 0.09, c - X * 0.12 + w * 0.09, c - X * 0.12], 0.009, 0.03, 8
        )


@part
def tk_eye(K, m="tkWhite"):
    """Lifting lug of a tank in the pit: bent pad, upright plate along the tank with a round head, eye with
    cheek rings, two knees. It stands 0.64 m off the crown line, so z leans 23 degrees; y points up to the
    crown."""
    r = 1.65
    s = Shell(r, 64)
    with local(K, (0, 0, -r)):
        K.mat(m)
        s.pad(K, 0, 0, 0.17, 0.42, 0.012, 0.06)
        s.runs(K, 0.0, -0.18 / r, 0.3, 0.7, 5, 4)
    lean = V(0, -math.sin(0.398), math.cos(0.398))
    flat = np.cross(X, lean)
    out = [(-0.34, 0.0), (0.34, 0.0), (0.34, 0.03)]
    out += [(0.172 * math.cos(a), 0.25 + 0.172 * math.sin(a)) for a in np.linspace(0.1, math.pi - 0.1, 11)]
    out += [(-0.34, 0.03)]
    K.mat(m)
    rib(K, [X * u + lean * h for u, h in out], 0.04, flat)
    for e in (-1, 1):
        foot = [X * u + flat * e * 0.022 + lean * 0.012 for u in (-0.33, 0, 0.33)]
        bead(K, foot, [flat * e + lean] * 3, 0.007)
        torus(K, lean * 0.26 + flat * e * 0.021, flat, 0.066, 0.012, 24, 6)
        for u in (-0.18, 0.18):
            knee = [X * u + flat * e * a + lean * h for a, h in ((0.02, 0.0), (0.12, 0.0), (0.02, 0.15))]
            rib(K, knee, 0.012, X)
    K.mat("tkRust")
    turn(K, [(-0.0225, 0.055), (0.0225, 0.055)], lean * 0.26, flat, 18)


@part
def tk_collar(K, m="tkWhite", R=0.17):
    """Root of a nozzle for a pipe of radius R that is drawn elsewhere: pad with a weep hole, weld."""
    K.mat(m)
    prof = [(-0.09, R * 2.1), (0.012, R * 2.1), (0.018, R * 2.05), (0.018, R * 1.3)]
    turn(K, [*prof, (0.045, R * 1.08), (0.10, R * 1.05)], d=Z, n=36)
    K.mat("tkRust")
    turn(K, [(0.017, 0.008), (0.0195, 0.008)], (R * 1.7, 0, 0), Z, 8)


@part
def tk_psaddle(K, m="tkWhite", last=0):
    """Saddle of a tank in the pit and the black frame below it. Origin on the axis (radius 1.65), x along the
    tank, the ground at z = -4.15. One beam carries the whole bank: it runs on to the next tank at y < 0, with
    one column under every saddle; last = 1: it ends here on a second column."""
    r, base, g = 1.65, -2.15, -4.15
    s = Shell(r, 64)
    K.mat(m)
    rows = [(a * r, -0.32, 0.32) for a in np.radians(np.linspace(-62, 62, 23))]
    s.wrap(K, 0, math.pi, [(rows[0][0] - 0.06, -0.26, 0.26), *rows, (rows[-1][0] + 0.06, -0.26, 0.26)], 0.012)
    cradle(K, r + 0.01, 46, 1.13, base + 0.025, 0.02)
    for y in (-0.8, -0.4, 0, 0.4, 0.8):
        z = -math.sqrt((r + 0.01) ** 2 - y * y)
        for e in (-1, 1):
            foot = [
                (e * 0.01, y, base + 0.025),
                (e * 0.24, y, base + 0.025),
                (e * 0.24, y, z),
                (e * 0.01, y, z),
            ]
            rib(K, foot, 0.014, Y)
    for e in (-1, 1):
        a, b = V(0, e * 1.13, base + 0.025), V(0, e * 1.335, -1.0)
        up = unit(b - a)
        n = V(0, e * up[2], -e * up[1])
        c, half = (a + b) / 2, np.linalg.norm(b - a) / 2
        box = [c + X * i * 0.25 + up * j * half for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        K.hexa(box + [q + n * 0.022 for q in box])
        bead(K, [b + X * i + n * 0.02 for i in (-0.25, 0, 0.25)], [n] * 3, 0.008, 0.016)
        K.mat("tkRun")
        for i in (-0.2, 0.17):
            plate(K, c + X * i + n * 0.0225, X * 0.012, up * half * 0.8, n, 0.001)
        K.mat(m)
    rbox(K, (0, 0, base + 0.01), (0.58, 2.62, 0.03), 0.004)
    for y in (-1.21, -0.6, 0.6, 1.21):
        for x in (-0.2, 0.2):
            slot_bolt(K, (x, y, base + 0.025))
    K.mat("black")
    z, y0 = base - 0.305, -1.5 if last else -2.35
    K.ibeam((0, y0, z), (0, 1.45, z), 0.42, 0.6)
    for y in np.linspace(y0 + 0.06, 1.39, 6 if last else 7):
        for e in (-1, 1):
            rbox(K, (e * 0.11, y, z), (0.19, 0.012, 0.55), 0.002)
    for y in (1.05, -1.05) if last else (1.05,):
        rbox(K, (0, y, (g + z - 0.32) / 2), (0.42, 0.42, z - 0.32 - g), 0.02)
        rbox(K, (0, y, z - 0.325), (0.56, 0.62, 0.035), 0.004)
        rbox(K, (0, y, g + 0.05), (0.9, 1.0, 0.035), 0.004)
        low, high = g + 0.066, z - 0.34
        for e in (-1, 1):
            for x in (-0.12, 0.12):
                foot = [(0.21, low), (0.46, low), (0.46, low + 0.035), (0.21, low + 0.31)]
                rib(K, [(x, y + e * u, h) for u, h in foot], 0.014, X)
                rib(
                    K,
                    [(x, y + e * u, h) for u, h in ((0.21, high), (0.31, high), (0.21, high - 0.26))],
                    0.014,
                    X,
                )
            foot = [(0.21, low), (0.41, low), (0.41, low + 0.035), (0.21, low + 0.31)]
            rib(K, [(e * u, y, h) for u, h in foot], 0.014, Y)
        K.mat("zinc")
        for i in (-0.36, 0.36):
            for j in (-0.4, 0.4):
                nut(K, (i, y + j, g + 0.068), Z, 0.046, 0.9)
        for i in (-0.2, 0.2):
            for j in (-0.25, 0.25):
                nut(K, (i, y + j, z - 0.343), -Z, 0.036, 0.6)
        K.mat("concL")
        rbox(K, (0, y, g + 0.01), (1.02, 1.12, 0.05), 0.012)
        K.mat("black")
    inside(K, tk_earth, (0.21, 1.05, g), (1, 0, 0), h=0.55)


def pit_tank(K, p, d, z, bank, saddles, stubs, lugs, last, side, ends):
    """Tank in the pit from its south tip p along d, its middle line z above the ground. All places are
    measured along the tank from its north tip: saddles, stubs = risers of the header, lugs; side = small
    capped nozzle beside the south end; ends = with its controls under the south end."""
    r, south = 1.65, -PIT[bank]
    s = Shell(r, 64)
    p, d = V(*p), unit(V(*d))
    with local(K, p - d * south, d):
        tk_pit(K, (0, 0, 0), bank=bank)
        for q in saddles:
            tk_psaddle(K, (-q, 0, 0), last=int(last))
        for q in stubs:
            tk_collar(K, **s.spot(-q, 0.0))
        for q in lugs:
            for e in (-1, 1):
                w = e * math.asin(0.64 / r)
                tk_eye(K, s.at(-q, w), (e, 0, 0), s.out(w))
        parts.manway(K, **s.spot(south + 3.4, 0.0), m="tkWhite")
        if side:
            tk_blind(K, **s.spot(south + 2.3, 0.0), k=0.4)
        else:
            tk_collar(K, **s.spot(south + 1.9, 0.0), R=0.07)
            tk_relief(K, s.at(south + 1.9, 0, 0.095), (0, 1, 0), k=0.85)
        tk_vacuum(K, **s.spot(south + 2.6, 1.35))
        tk_vacuum(K, **s.spot(-2.4, -1.35))
        for q in (0.25, 0.42, 0.6, 0.8):
            for e in (-1, 1):
                tk_padeye(K, **s.spot(south * q, e * 2.3))
        a, n = on_head(PIT_HEAD, south, -1, 0.0, -0.1)
        tk_burst(K, a, (0, 0, 1), n, 0.62, m="tkWhite", pad=0)
        a, n = on_head(PIT_HEAD, south, -1, -0.75, 0.45)
        tk_nameplate(K, a, np.cross(Z, n), n)
        a, n = on_head(PIT_HEAD, south, -1, 0.72, 0.5)
        tk_diamond(K, a + n * 0.003, np.cross(Z, n), n, 0.75, marks="300")
        a, n = on_head(PIT_HEAD, south, -1, 0.0, 0.95)
        tk_sockets(K, a, (0, 0, 1), n, 0.8)
        for y in (-0.9, 0.95):
            a, n = on_head(PIT_HEAD, 0, 1, y, -0.35)
            tk_port(K, a, (0, 0, 1), n, 0.8)
        for y, h in ((-0.62, -0.75), (0.62, -0.75)):
            a, n = on_head(PIT_HEAD, south, -1, y, h)
            tk_blind(K, a, (0, 0, 1), n, 0.42)
        if ends:
            with local(K, (south + 3.2, 0, -z), (-1, 0, 0)):
                controls(K, r, z, 1.85)


# ---- upright tanks. Part frame: origin on the ground (or slab) in the middle, z up, x = angle 0


def standing(K, m, r, foot, body, head, seams, tone, n=56, dents=(), seed=1, weld=0.006, extra=1):
    """Shell of an upright tank. foot and head = [(z, radius)] from the bottom up, below and above the round
    part; body = (z, z) of the round part; seams = heights of the ring welds. Returns it."""
    s = Shell(r, n, True, seams, dents)
    prof = [*foot, *((q, r) for q in s.rings(*body, seams, extra, seed)), *head]
    K.mat(m)
    s.skin(K, prof, tone)
    for q in seams:
        s.girth(K, q, weld)
    rg = np.random.default_rng(seed)
    levels = sorted({body[0], *(q for q in seams if body[0] < q < body[1]), body[1]})
    for i, (a, b) in enumerate(zip(levels, levels[1:])):
        for w in (0.6 + 1.9 * i, 3.6 + 1.9 * i):
            s.along(K, a, b, w + rg.uniform(-0.1, 0.1), weld)
    return s


def closed(head, z):
    """Head on top of an upright tank whose round part ends at z."""
    deep = head[-1][0]
    return [(z + deep - d, q) for d, q in reversed(head[:-1])]


def joints(a, b, pitch):
    """Heights of the ring welds between a and b."""
    return np.linspace(a, b, max(2, round((b - a) / pitch) + 1)).tolist()


TALL = {  # radius, height of the round part, head, paint, dents
    "west": (
        1.67,
        18.2,
        dished(1.67, 8.0, 0.15),
        "tkWhite",
        ((12.6, 4.4, 0.45, 0.05), (9.8, 4.9, 0.35, 0.04)),
    ),
    "tan": (1.76, 15.55, oval(1.76, 0.79), "tkIvory", ((6.4, 5.2, 0.5, 0.02),)),
    "east": (1.95, 15.85, oval(1.95, 0.88), "tkIvory", ((8.8, 4.2, 0.6, 0.022),)),
}


@part
def tk_tall(K, kind="west"):
    """Shell of the tall tanks by the vaporisers."""
    r, h, head, m, dents = TALL[kind]
    seed = int(r * 100)
    top = closed(head, h)
    s = standing(
        K,
        m,
        r,
        [],
        (0.0, h),
        top,
        joints(0.35, h, 2.45),
        weather(seed, h, 0.62, 0.42),
        dents=dents,
        seed=seed,
    )
    rg = np.random.default_rng(seed)
    for i in range(26):
        q, long = rg.choice(s.seams[2:]) - 0.02, rg.uniform(1.0, 3.5)
        s.runs(K, q, rg.uniform(0, 6.28), 0.0, long, 1, i, "tkSoot" if i % 3 else "tkRun", 0.008)
    if kind == "west":
        for i in range(26):
            a = rg.choice((0.785, 2.356, 3.927, 5.498)) + rg.normal(0, 0.16)
            s.runs(
                K, h - 0.02, a, 0.0, rg.uniform(0.5, 4.5), 1, i, "tkRust" if i % 3 == 0 else "tkRun", 0.012
            )
    if kind != "west":  # plates of the head: a ring and four seams down to the shoulder
        z, q = np.array([p[0] for p in top])[::-1], np.array([p[1] for p in top])[::-1]
        for a in (0.5, 2.1, 3.6, 5.2):
            u = np.linspace(0.55 * r, 0.985 * r, 7)
            c = [V(d * math.cos(a), d * math.sin(a), h) for d, h in zip(u, np.interp(u, q, z))]
            bead(K, c, [unit(p * V(0.6, 0.6, 0) + Z) for p in c], 0.005)
        u, h1 = 0.55 * r, float(np.interp(0.55 * r, q, z))
        ring = [V(u * math.cos(a), u * math.sin(a), h1) for a in np.linspace(0, 2 * math.pi, 40, False)]
        bead(K, ring, [Z] * 40, 0.005, closed=True)


@part
def tk_skirt(K, m="tkWhite"):
    """Foot of an upright tank of radius 1.8: base ring, sixteen anchor chairs, vent holes."""
    r = 1.8
    K.mat(m)
    turn(K, [(0.0, r + 0.2), (0.03, r + 0.2), (0.032, r - 0.05)], d=Z, n=56)
    turn(K, [(0.30, r - 0.02), (0.30, r + 0.15), (0.322, r + 0.15), (0.322, r - 0.02)], d=Z, n=56)
    for i in range(16):
        a = math.pi * (i + 0.5) / 8
        o, t = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0)
        for e in (-0.09, 0.09):
            chair = ((-0.01, 0.03), (0.19, 0.03), (0.14, 0.30), (-0.01, 0.30))
            rib(K, [o * (r + d) + t * e + Z * h for d, h in chair], 0.014, t)
        c = o * (r + 0.09)
        K.mat("zinc")
        K.tube(c + Z * 0.03, c + Z * 0.33, 0.017, 10)
        rbox(K, c + Z * 0.328, (0.08, 0.08, 0.012), 0.002)
        nut(K, c + Z * 0.334, Z, 0.046, 1.0)
        K.mat(m)
    for a in (0.95, 2.6, 4.3, 5.7):
        o = V(math.cos(a), math.sin(a), 0)
        turn(K, [(-0.02, 0.07), (0.03, 0.07), (0.03, 0.052), (0.005, 0.052)], o * r + Z * 0.62, o, 20)
        K.mat("dark")
        turn(K, [(0.0, 0.052), (0.012, 0.052)], o * r + Z * 0.62, o, 18)
        K.mat(m)


@part
def tk_wire(K, r=1.76, seed=0):
    """Black strap wire left round a shell, its ends twisted together and sticking out."""
    K.mat("rubber")
    rg = np.random.default_rng(seed)
    w = np.linspace(0, 2 * math.pi, 57)
    sag = 0.03 * np.sin(w * 3 + seed) + 0.02 * np.sin(w * 7)
    pts = [((r + 0.006) * math.cos(a), (r + 0.006) * math.sin(a), h) for a, h in zip(w, sag)]
    for p, q in zip(pts, pts[1:]):
        K.tube(p, q, 0.006, 5)
    a = V(r + 0.004, 0, sag[0])
    for e in (-1, 1):
        tail = [
            a,
            a + V(0.05, 0.03 * e, 0.0),
            a + V(0.09, 0.09 * e, -0.08 - 0.1 * rg.random()),
            a + V(0.05, 0.15 * e, -0.24),
        ]
        bent(K, tail, 0.005, 0.03, 6)


@part
def tk_conduit(K, h=12.0, pipes=2):
    """Conduits up a shell: tubes along z with couplings, on strut clips every 1.5 m. x = outwards."""
    lanes = [0.07 * (i - (pipes - 1) / 2) for i in range(pipes)]
    for i, y in enumerate(lanes):
        K.mat("alu" if i else "zinc")
        K.tube((0, y, 0), (0, y, h), 0.021, 12)
        for z in np.arange(2.9, h - 0.3, 3.0):
            turn(K, [(-0.05, 0.022), (-0.045, 0.027), (0.045, 0.027), (0.05, 0.022)], (0, y, z), Z, 12)
    K.mat("zinc")
    for z in np.arange(0.4, h, 1.5):
        rbox(K, (-0.037, 0, z), (0.03, 0.07 * pipes + 0.08, 0.042), 0.003)
        for y in lanes:
            torus(K, (0, y, z), Z, 0.024, 0.004, 14, 5)
            nut(K, (0.026, y, z), X, 0.018, 0.5)


def tall_tank(K, x, y, base, kind):
    """One of the three tall tanks by the vaporisers, standing on its block at height base."""
    r, h, head, m, _ = TALL[kind]
    s = Shell(r, 56, True)
    top, rad = h + head[-1][0], math.radians

    def roof(a, q):
        """Point on the head at angle a and radius q, for fittings that stand upright."""
        return V(q * math.cos(rad(a)), q * math.sin(rad(a)), top - depth(head, q))

    def level(z, a, h=0.0):
        """Placing for something that hangs level on the shell: x to the side, y up."""
        return {"at": s.at(z, rad(a), h), "x": np.cross(Z, s.out(rad(a))), "z": s.out(rad(a))}

    with local(K, (x, y, base)):
        tk_tall(K, (0, 0, 0), kind=kind)
        tk_skirt(K, (0, 0, 0), k=r / 1.8, m=m)
        tk_manway(K, **s.spot(1.55, rad(250)), k=0.85, m=m)
        tk_nameplate(K, **level(1.7, 285), k=1.1, m=m)
        tk_diamond(K, **level(3.2, 285, 0.004), k=1.1, marks="300")
        for i in range(4):  # lifting eyes on the edge of the head
            parts.lifting_lug(K, **s.spot(h - 0.28, rad(45 + 90 * i)), k=1.5, m=m)
        tk_vacuum(K, **s.spot(2.3, rad(215)), m=m)
        w = rad(270)  # level gauge on its two arms
        parts.level_gauge(K, s.at(2.6, w, 0.35), np.cross(s.out(w), Z), Z, h=1.6)
        # on the head: relief tree, a capped nozzle, blinds
        tk_collar(K, roof(80, 0.0) - Z * 0.005, R=0.075, m=m)
        tk_relief(K, roof(80, 0.0) + Z * 0.09, (1, 0.2, 0), k=0.95)
        for a, k in ((20, 0.55), (150, 0.42), (265, 0.42)):
            tk_blind(K, roof(a, 0.56 * r) - Z * 0.02, k=k, pad=m)
        tk_port(K, roof(320, 0.6 * r) - Z * 0.01, m=m)
        if kind == "west":
            for z in np.arange(3.15, 17.2, 1.42):  # short bars up the road side
                tk_step(K, **s.spot(z, rad(67)))
            tk_conduit(K, s.at(1.85, rad(57), 0.055), s.out(rad(57)), Z, h=6.8, pipes=1)
            tk_conduit(K, s.at(2.25, rad(48), 0.055), s.out(rad(48)), Z, h=15.6, pipes=2)
            for z in (1.95, 5.15, 9.15, 13.15):
                parts.junction_box(K, **s.spot(z, rad(44), 0.05), k=0.9)
        else:
            for a in (70, 250):  # lift plates high on the shell
                tk_burst(K, **s.spot(h - 1.5, rad(a)), m=m)
            for i, z in enumerate(np.arange(1.6, h - 1.2, 1.15)):  # bosses for a ladder that is not mounted
                tk_studpair(K, **s.spot(z + 0.12 * (i % 3), rad(110)), m=m)
            for a in (296, 318):
                for z in (0.55 * h, 0.55 * h - 0.9):
                    tk_step(K, **s.spot(z, rad(a)), k=1.6)
            for i, z in enumerate((3.4, 6.1, 9.7, 12.9)):
                a = 4.4 + 0.5 * i
                tk_wire(K, (0, 0, z), (math.cos(a), math.sin(a), 0), k=r / 1.76, seed=i % 2)
            tk_port(K, **s.spot(4.6, rad(275)), m=m)
            tk_conduit(K, s.at(2.25, rad(165), 0.055), s.out(rad(165)), Z, h=12.0, pipes=2)


# ---- the pair at the west end of the south pump row

TWIN = 21.1  # height of the round part


@part
def tk_twin(K, m="tkWhite"):
    """Shell of a twin tank, 4.4 m wide: rounded shoulder, nearly flat roof inside a bolted ring."""
    r, h = 2.2, TWIN
    head = [
        (h + d, q)
        for d, q in ((0.16, 2.19), (0.30, 2.16), (0.42, 2.12), (0.53, 2.06), (0.63, 1.97), (0.70, 1.86))
    ]
    head += [(h + 0.74, 1.7), (h + 0.79, 1.1), (h + 0.82, 0.5), (h + 0.83, 0.02)]
    dents = ((15.4, 4.5, 0.55, 0.045), (12.3, 4.1, 0.45, 0.03), (7.2, 5.0, 0.6, 0.035))
    s = standing(
        K, m, r, [], (0.0, h), head, joints(0.4, h, 2.5), weather(77, h, 0.6, 0.5), n=64, dents=dents, seed=9
    )
    rg = np.random.default_rng(12)
    for i in range(54):
        q, long = (
            (h - rg.uniform(0, 0.4), rg.uniform(1.5, 6))
            if i % 2
            else (rg.choice(s.seams[2:]) - 0.02, rg.uniform(0.8, 3))
        )
        s.runs(K, q, rg.uniform(0, 6.28), 0.0, long, 1, i, "tkRun" if i % 5 < 2 else "tkSoot", 0.010)
    for i in range(210):  # brown veil on the side of the downpipe, dense near the top
        q = rg.choice([h, *(j for j in s.seams if j > 5)]) - rg.uniform(0.0, 0.5)
        s.runs(
            K,
            q,
            rg.normal(-0.75, 0.33),
            0.0,
            rg.uniform(0.6, 2.6),
            1,
            i,
            "tkRust" if i % 18 == 0 else "tkRun",
            0.009,
        )
    K.mat(m)  # ring round the roof with its bolts
    turn(K, [(h + 0.55, 1.94), (h + 0.86, 1.94), (h + 0.86, 1.90), (h + 0.66, 1.90)], d=Z, n=56)
    turn(K, [(h + 0.845, 1.90), (h + 0.845, 2.01), (h + 0.862, 2.01), (h + 0.862, 1.90)], d=Z, n=56)
    K.mat("zinc")
    screws(K, (0, 0, h + 0.862), Z, 1.965, 36, 0.034)


@part
def tk_crown_rail(K, R=1.93, a0=-76.0, a1=264.0):
    """Round handrail on a roof from angle a0 to a1: three tubes, posts with ball joints and bolted feet, and
    at the gap a small gate of square tube."""
    K.mat("steel")
    n = 15
    w = np.radians(np.linspace(a0, a1, n))

    def at(a, z, q=R):
        return V(q * math.cos(a), q * math.sin(a), z)

    for z in (0.40, 0.75, 1.10):
        fine = np.linspace(w[0], w[-1], 57)
        bent(K, [at(a, z) for a in fine], 0.021, 0.05, 10, 1)
    for a in w:
        K.tube(at(a, 0.0), at(a, 1.10), 0.021, 10)
        for z in (0.40, 0.75, 1.10):
            turn(
                K,
                [(-0.032, 0.012), (-0.018, 0.029), (0.0, 0.033), (0.018, 0.029), (0.032, 0.012)],
                at(a, z),
                Z,
                12,
            )
        o, t = at(a, 0, 1.0), V(-math.sin(a), math.cos(a), 0)
        K.mat("zinc")
        corner_screws(K, at(a, 0.012), o * 0.04, t * 0.04, Z, 0.018)
        K.mat("steel")
        rbox(K, at(a, 0.006), (0.12, 0.12, 0.012), 0.002)
    K.mat("tkRust")
    a, b = at(w[0], 0), at(w[-1], 0)
    for p in (a * 1.02, b * 1.02):
        K.beam(p, p + Z * 1.55, 0.06)
    for z in (0.55, 1.08, 1.52):
        K.beam(a * 1.02 + Z * z, b * 1.02 + Z * z, 0.05)
    K.beam((a + b) * 0.51 + Z * 0.55, (a + b) * 0.51 + Z * 1.52, 0.04)


def twin_tank(K, x, y, base):
    """Shell and fittings of one of the twin tanks; the pipe over the roof is drawn in rackfield.py. Its feed
    nozzle ends 1.7 m above the shoulder."""
    r, h, rad = 2.2, TWIN, math.radians
    s = Shell(r, 64, True)
    with local(K, (x, y, base)):
        tk_twin(K, (0, 0, 0))
        tk_skirt(K, (0, 0, 0), k=r / 1.8)
        tk_crown_rail(K, (0, 0, h + 0.862), R=1.965)
        tk_neck(K, (-0.2, -1.1, h + 0.775), (0, 1, 0), k=0.95, m="tkWhite", h=0.90, bolts=16)
        tk_hatch(K, (-0.5, 0.1, h + 0.81), k=0.56, m="tkWhite")
        tk_blind(K, (-0.2, 0.95, h + 0.79), k=0.75)
        tk_blind(K, (0.75, -0.55, h + 0.78), k=0.5)
        tk_port(K, (0.95, 0.35, h + 0.78))
        tk_collar(K, (0.35, 1.25, h + 0.75), R=0.075)
        tk_relief(K, (0.35, 1.25, h + 0.845), (1, 0.3, 0), k=0.9)
        for a in (175, 288):  # flanged stubs high up
            tk_blind(K, **s.spot(h - 1.6, rad(a)), k=1.2)
        a = rad(286)
        with local(K, s.at(4.6, a, 0.006), Z, s.out(a)):
            tk_sign(K, (0, 0, 0))
        for i in range(4):
            parts.lifting_lug(K, **s.spot(h - 0.5, rad(35 + 90 * i)), k=1.7, m="tkWhite")
        for z in np.arange(1.2, h - 0.6, 1.3).tolist():  # feet for a ladder on the south side
            tk_padpair(K, **s.spot(z, rad(268)), gap=0.55)
        tk_manway(K, **s.spot(1.4, rad(151)))
        tk_hole(K, **s.spot(0.65, rad(42)))
        for z in (20.3, 19.65, 16.2, 12.1):  # pairs of tabs on the east side
            for a in (16.5, 36.5):
                tk_tab(K, **s.spot(z, rad(a)), k=1.7)
        tk_nameplate(K, s.at(1.75, rad(205)), np.cross(Z, s.out(rad(205))), s.out(rad(205)), 1.3)
        tk_diamond(K, s.at(3.4, rad(232), 0.004), np.cross(Z, s.out(rad(232))), s.out(rad(232)), 1.3)
        tk_vacuum(K, **s.spot(2.5, rad(300)))
        tk_burst(K, **s.spot(19.2, rad(212)), m="tkWhite")
        w = rad(248)
        parts.level_gauge(K, s.at(3.2, w, 0.35), np.cross(s.out(w), Z), Z, h=1.6)
        tk_conduit(K, s.at(1.9, rad(152), 0.055), s.out(rad(152)), Z, h=18.0, pipes=3)
        for z in (1.5, 9.0):
            parts.junction_box(K, **s.spot(z, rad(157), 0.05), k=1.1)
        tk_earth(K, (r * math.cos(4.9), r * math.sin(4.9), 0), s.out(4.9), h=0.6)


# ---- white upright tanks on legs


@part
def tk_leg(K, h=1.9, m="tkWhite"):
    """Leg of an upright tank, from the ground to a little above its lower seam. The origin lies on the ground
    below the shell, x points out. Plate with two flanges, flared where it meets the shell, on a wear
    plate."""
    K.mat(m)
    y0, y1, z0 = 0.20, 0.44, h - 0.45
    face = [
        (-y0, 0.03),
        (y0, 0.03),
        (y0, z0),
        (y1, h - 0.06),
        (y1 - 0.05, h),
        (-y1 + 0.05, h),
        (-y1, h - 0.06),
        (-y0, z0),
    ]
    rib(K, [(0.02, y, z) for y, z in face], 0.024, X)
    for e in (-1, 1):
        rib(
            K,
            [
                (0.01, e * 0.17, 0.03),
                (-0.19, e * 0.17, 0.03),
                (-0.19, e * 0.17, h - 0.32),
                (0.01, e * 0.17, h - 0.1),
            ],
            0.016,
            Y,
        )
        rib(
            K,
            [(0.03, e * 0.12, 0.03), (0.16, e * 0.12, 0.03), (0.16, e * 0.12, 0.06), (0.03, e * 0.12, 0.26)],
            0.012,
            Y,
        )
    rbox(K, (-0.08, 0, h * 0.5), (0.18, 0.32, 0.014), 0.002)
    for e in (-1, 1):  # edges of the flared top, back to the round shell
        for (y, z), (v, w) in (((y0, z0), (y1, h - 0.06)), ((y1, h - 0.06), (y1 - 0.05, h))):
            rib(
                K,
                [(0.03, e * y, z), (0.03, e * v, w), (-0.14, e * v, w), (-0.10, e * y, z)],
                0.014,
                unit(V(0, w - z, e * (y - v))),
            )
    rib(
        K,
        [
            (0.03, y1 - 0.05, h),
            (0.03, 0.05 - y1, h),
            (-0.14, 0.05 - y1, h),
            (-0.02, 0, h),
            (-0.14, y1 - 0.05, h),
        ],
        0.014,
        Z,
    )
    for e in (-1, 1):  # weld along the flared top
        bead(K, [(0.034, e * y0, z0), (0.034, e * y1, h - 0.06), (0.034, e * (y1 - 0.05), h)], [X] * 3, 0.008)
    bead(K, [(0.034, y, h) for y in (-y1 + 0.05, 0, y1 - 0.05)], [X] * 3, 0.008)
    c = V(0.032, 0.02, 0.62 * h)
    out = [(0.0, -0.2), (0.0, 0.2)] + [
        (0.10 + 0.15 * math.cos(a), 0.15 * math.sin(a)) for a in np.linspace(1.35, -1.35, 13)
    ]
    rib(K, [c + X * u + Z * v for u, v in out], 0.03, Y)
    for e in (-1, 1):
        torus(K, c + V(0.12, e * 0.016, 0), Y, 0.05, 0.008, 22, 6)
        bead(K, [c + V(0.0, e * 0.018, v) for v in (-0.2, 0, 0.2)], [(1, e, 0)] * 3, 0.007)
        K.mat("tkRust")
        turn(K, [(0, 0.043), (0.0012, 0.043)], c + V(0.12, e * 0.015, 0), Y * e, 18)
        plate(K, c + V(0.004, e * 0.03, -0.38), Y * 0.007, Z * 0.17, X, 0.001)
        K.mat(m)
    K.mat("steelD")
    rbox(K, (-0.02, 0, 0.018), (0.52, 0.56, 0.035), 0.004)
    K.mat("zinc")
    for i in (-0.2, 0.17):
        for j in (-0.22, 0.22):
            rbox(K, (i, j, 0.04), (0.07, 0.07, 0.01), 0.002)
            nut(K, (i, j, 0.045), Z, 0.042, 1.1)
    K.mat("tkRun")
    for y, long in ((-0.12, 0.5), (0.03, 0.8), (0.14, 0.35)):
        plate(K, (0.0325, y, h - 0.5 - long / 2), Y * 0.006, Z * long / 2, X, 0.001)
    K.mat("concL")
    rbox(K, (-0.02, 0, 0.0), (0.66, 0.70, 0.03), 0.01)


@part
def tk_longlug(K, h=1.2, m="tkWhite"):
    """Lifting lug on the shoulder of an upright tank: long round-ended plate welded over the seam, plate with
    the eye that stands above the rim, two rust runs from its lower corners. Origin on the shell at the eye, x
    = up."""
    K.mat(m)
    n = 10
    for w, top, t0, t1 in ((0.21, -0.06, -0.02, 0.016), (0.15, 0.0, 0.014, 0.036)):
        v = [(top + w * math.sin(a), w * math.cos(a)) for a in np.linspace(0, math.pi, n)]
        v += [(-h + w * 0.6 - w * 0.6 * math.sin(a), -w * math.cos(a)) for a in np.linspace(0, math.pi, n)]
        k = len(v)
        K.add(
            [(x, y, z) for z in (t0, t1) for x, y in v],
            [
                tuple(range(k)),
                tuple(range(k, 2 * k)),
                *((i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)),
            ],
        )
    torus(K, (0.02, 0, 0.037), Z, 0.062, 0.008, 24, 6)
    bead(K, [(x, e * 0.153, 0.018) for e in (-1,) for x in np.linspace(-h + 0.1, 0, 4)], [Z] * 4, 0.007)
    bead(K, [(x, 0.153, 0.018) for x in np.linspace(-h + 0.1, 0, 4)], [Z] * 4, 0.007)
    K.mat("tkRust")
    turn(K, [(0.0, 0.055), (0.0375, 0.055)], (0.02, 0, 0), Z, 18)
    for e in (-1, 1):
        K.mat("tkRun")
        for i, long in enumerate((1.7, 0.8)):
            y = e * (0.19 - 0.05 * i)
            v = []
            for u in (0, 0.2, 0.6, 1):
                b = 0.013 * (1 - u) + 0.002
                v += [(-h - 0.02 - long * u, y + 0.01 * math.sin(6 * u) + q * b, 0.003) for q in (-1, 1)]
            K.add(
                v,
                [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(3)],
                [0, 0, 0.3, 0.3, 0.65, 0.65, 1, 1],
            )


CRYO = {1: (1.8, 1.8, 21.05), 0: (1.5, 1.38, 15.5)}  # radius, lower seam, top; from the top of the block


@part
def tk_cryo(K, tall=1):
    """Shell of the upright tanks north of the farm: bowl below, thin raised rim on top with a shallow head in
    it."""
    r, low, top = CRYO[tall]
    rim, z0 = top - 0.3, low - 0.45 * r
    foot = [(z0 + (low - z0) * (1 - math.cos(a)), r * math.sin(a)) for a in np.linspace(0.05, 1.5708, 9)[:-1]]
    fall, inner = top - rim + 0.07, r - 0.05
    head = [(rim, r - 0.028), (rim - 0.07, r - 0.05)]
    head += [(top - fall * q * q, inner * q) for q in (1, 0.97, 0.92, 0.84, 0.73, 0.6, 0.45, 0.3, 0.15, 0.03)]
    seams = joints(low, rim - 0.55, 2.95)
    dirt = weather(31 + tall, rim, 0.62, 0.38)
    s = standing(
        K,
        "tkWhite",
        r,
        foot,
        (low, rim),
        head,
        seams,
        dirt,
        n=60,
        seed=3 + tall,
        weld=0.008,
        dents=((0.45 * top, 4.0, 0.45, 0.02), (0.7 * top, 5.3, 0.5, 0.016)),
    )
    s.girth(K, rim - 0.012, 0.012, 0.012)
    rg = np.random.default_rng(5 + tall)
    for i in range(30):
        q = rim - 0.05 if i % 2 else rg.choice(s.seams[1:]) - 0.02
        s.runs(
            K, q, rg.uniform(0, 6.28), 0.0, rg.uniform(0.8, 4), 1, i, "tkSoot" if i % 4 else "tkRun", 0.009
        )
    K.mat("tkWhite")
    for a in (0.4, 2.0, 3.5, 5.1):  # seams of the bowl
        c = [V(q * math.cos(a), q * math.sin(a), z) for z, q in foot[2:]]
        bead(K, c, [unit(p * V(1, 1, 0) + Z * (p[2] - low) * 3) for p in c], 0.006)


def cryo_tank(K, x, y, base, tall):
    """Upright tank on four legs with all that is bolted to it; base = top of its block."""
    r, low, top = CRYO[tall]
    rim, rad = top - 0.3, math.radians
    s = Shell(r, 60, True)

    def roof(a, q):
        return V(q * math.cos(rad(a)), q * math.sin(rad(a)), top - 0.37 * (q / (r - 0.05)) ** 2 - 0.01)

    with local(K, (x, y, base)):
        tk_cryo(K, (0, 0, 0), tall=tall)
        for k in range(4):
            a = rad(57 + 90 * k)
            tk_leg(K, s.at(low, a) * V(1, 1, 0) - s.out(a) * 0.012, s.out(a), Z, h=1.9 if tall else 1.5)
        tk_earth(K, s.at(0, rad(57)) * V(1, 1, 0) + s.out(rad(57)) * 0.02, s.out(rad(57)), h=0.9)
        for a in (53, 233) if tall else (146, 327):
            tk_longlug(K, s.at(rim + 0.24, rad(a), 0.004), Z, s.out(rad(a)))
        for a in range(4):  # small box brackets near the top and the bottom
            for z in (rim - 0.62, low + 0.5):
                tk_tab(K, **s.spot(z, rad(12 + 90 * a)))
        if tall:
            ports = (
                (53, rim - 1.25, 1.4),
                (233, rim - 1.25, 1.4),
                (294, rim - 1.2, 1.2),
                (233, low + 1.28, 1.5),
            )
            ports += ((-2, rim - 1.25, 0.8), (-2, low + 1.28, 0.8), (55, low + 1.28, 1.3))
            nozzles = ((103, 0.82, 0.62), (103, 0.0, 0.62), (220, 0.95, 0.42), (330, 0.9, 0.42))
        else:
            ports = (
                (12, rim - 0.45, 1.3),
                (12, low + 0.84, 1.3),
                (27, rim - 1.15, 0.9),
                (27, low + 1.35, 0.9),
            )
            ports += ((255, rim - 1.45, 1.2),)
            nozzles = ((103, 0.2, 0.62), (220, 0.8, 0.42), (330, 0.8, 0.42))
        for a, z, k in ports:
            tk_port(K, **s.spot(z, rad(a)), k=k)
        for a, q, k in nozzles:
            tk_blind(K, roof(a, q), k=k)
        tk_collar(K, roof(160, 0.9 * r - 0.3), R=0.07)
        tk_relief(K, roof(160, 0.9 * r - 0.3) + Z * 0.09, (1, 0, 0), k=0.8)
        tk_burst(K, **s.spot(rim - 2.6, rad(200)), k=0.75, m="tkWhite")
        tk_vacuum(K, **s.spot(low + 0.55, rad(285)))
        a = rad(265)
        tk_nameplate(K, s.at(low + 1.0, a), np.cross(Z, s.out(a)), s.out(a), 1.2)
        tk_diamond(K, s.at(low + 1.9, a, 0.004), np.cross(Z, s.out(a)), s.out(a), 1.1, marks="300")
        parts.level_gauge(K, s.at(low + 0.5, rad(240), 0.35), np.cross(s.out(rad(240)), Z), Z, h=1.6)
        tk_conduit(K, s.at(low + 0.15, rad(312), 0.055), s.out(rad(312)), Z, h=12.0, pipes=2)
        parts.junction_box(K, **s.spot(low + 0.5, rad(319), 0.05), k=0.9)


WALL_TOP = 11.38


@part
def tk_wall(K):
    """Shell of the two upright tanks inside the wall: dished heads below and above, raised thin seams."""
    r, deep, low = 1.57, 0.94, 1.69
    head = oval(r, deep)
    foot = [(low - deep + d, q) for d, q in head[:-1]]
    high = WALL_TOP - deep
    s = standing(
        K,
        "tkWhite",
        r,
        foot,
        (low, high),
        closed(head, high),
        joints(low, high, 2.5),
        weather(8, high, 0.62, 0.36),
        dents=((6.0, 3.9, 0.4, 0.018),),
        seed=14,
        weld=0.009,
    )
    rg = np.random.default_rng(6)
    for i in range(24):
        s.runs(
            K,
            rg.choice(s.seams[1:]) - 0.02,
            rg.uniform(0, 6.28),
            0.0,
            rg.uniform(0.6, 3),
            1,
            i,
            "tkSoot" if i % 4 else "tkRun",
            0.008,
        )


@part
def tk_platform(K):
    """Platform round the nozzle on top of an upright tank (radius 1.57): galvanised grating in a channel
    frame, kick plate, handrail with a gate over the ladder, white struts down to the shell. Origin in the
    middle of the grating's surface, x along the row, y to the ladder; the tank's top is 0.3 m lower."""
    x1, y0, y1 = 0.97, -0.47, 1.62
    K.mat("zinc")
    t = 0.045
    for a, b, c, d in ((-x1, y0, x1, -0.3), (-x1, 0.3, x1, y1), (-x1, -0.3, -0.3, 0.3), (0.3, -0.3, x1, 0.3)):
        for y in np.arange(b + 0.02, d, 0.041):  # bearing bars, then the twisted cross rods
            K.beam((a, y, -t / 2), (c, y, -t / 2), 0.005, t)
        for x in np.arange(a + 0.05, c, 0.1):
            K.beam((x, b, -0.004), (x, d, -0.004), 0.006, 0.006)
        for p, q in (((a, b), (c, b)), ((a, d), (c, d)), ((a, b), (a, d)), ((c, b), (c, d))):
            K.beam((*p, -t / 2), (*q, -t / 2), 0.006, t)
    turn(K, [(-t, 0.30), (0.06, 0.30), (0.06, 0.294), (-t, 0.294)], d=Z, n=32)
    K.mat("steelD")
    for x in (-x1 + 0.03, x1 - 0.03):  # channels
        for dx, dz, w, h in ((0, 0, 0.012, 0.16), (-0.03, 0.074, 0.06, 0.012), (-0.03, -0.074, 0.06, 0.012)):
            e = math.copysign(1, x)
            rbox(K, (x + e * 0.02 + e * dx, (y0 + y1) / 2, -0.125 + dz), (w, y1 - y0, h), 0.002)
    for y in (y0 + 0.05, 0.42, y1 - 0.05):
        rbox(K, (0, y, -0.125), (2 * x1 - 0.1, 0.012, 0.15), 0.002)
        rbox(K, (0, y + 0.025, -0.055), (2 * x1 - 0.1, 0.05, 0.010), 0.002)
        for x in (-x1 + 0.075, x1 - 0.075):
            K.mat("zinc")
            for z in (-0.09, -0.16):
                nut(K, (x, y + 0.006, z), Y, 0.026, 0.4)
            K.mat("steelD")
    # rails: west and east side, both ends; the gap towards the ladder has a chain gate
    for at, x, L in (
        ((-x1, y1, 0), (0, -1, 0), y1 - y0),
        ((-x1, y0, 0), (1, 0, 0), 2 * x1),
        ((x1, y0, 0), (0, 1, 0), y1 - y0),
        ((x1, y1, 0), (-1, 0, 0), x1 - 0.36),
        ((-0.36, y1, 0), (-1, 0, 0), x1 - 0.36),
    ):
        inside(K, tk_rail, at, x, L=L)
    K.mat("yellow")
    for z in (0.55, 1.05):
        parts.cable(K, (-0.36, y1, z), (0.36, y1, z), 0.05, 0.006, 6, 8)
    # white struts, bolted to lugs on the shell
    r = 1.57
    for x in (-0.8, 0.8):
        yb = math.sqrt(r * r - x * x)
        for y, z in ((y1 - 0.12, -1.75), (y0 + 0.1, -0.62)):
            p = V(x, yb * (1 if y > 0 else -1) * (1.0 if y > 0 else 0.7), z)
            K.mat("tkWhite")
            steelwork.angle(K, p + Z * 0.02, (x, y, -0.2), 0.07, 0.008, (1, 0, 0))
            if y > 0:
                rbox(K, p + V(0.012, 0.0, 0), (0.014, 0.22, 0.2), 0.003)
                K.mat("zinc")
                nut(K, p + V(0.02, 0.05, 0.03), X, 0.03, 0.5)
    K.mat("tkWhite")
    for x in (-0.55, 0.55):
        for y in (-0.35, 0.75):
            z = -0.3 - 0.94 * (1 - math.sqrt(max(1 - (x * x + y * y) / (r * r), 0)))
            K.tube((x, y, z - 0.03), (x, y, -0.2), 0.045, 14)
            turn(K, [(-0.04, 0.12), (0.02, 0.12), (0.024, 0.115)], (x, y, z), Z, 20)


def wall_tank(K, at, d, manway, ladder=True):
    """One of the tanks inside the wall. at = middle of its foot, d = along the row; manway = direction in
    which its cover looks."""
    r, low, rad = 1.57, 1.69, math.radians
    s = Shell(r, 56, True)
    high = WALL_TOP - 0.94
    with local(K, at, d):
        x = V(*unit(V(*d)))
        y = np.cross(Z, x)
        tk_wall(K, (0, 0, 0))
        turned = math.degrees(math.atan2(x[1], x[0]))
        for k in range(4):
            a = rad(57 + 90 * k - turned)
            tk_leg(K, s.at(low, a) * V(1, 1, 0) - s.out(a) * 0.012, s.out(a), Z, h=1.9)
        for a in (0, 180):
            tk_longlug(K, s.at(high + 0.12, rad(a), 0.004), Z, s.out(rad(a)))
        tk_platform(K, (0, 0, WALL_TOP + 0.3))
        tk_collar(K, (0, 0, WALL_TOP - 0.02), R=0.16)
        e = V(*manway)
        a = math.atan2(e @ y, e @ x)
        tk_manway(K, **s.spot(2.53, a))
        if ladder:
            tk_ladder(
                K,
                (0, r + 0.21, low + 0.9),
                (0, 1, 0),
                h=round(WALL_TOP + 1.4 - low - 0.9, 1),
                cage=1.4,
                low=0.6,
            )
        for a, z, k in ((40, 3.2, 1.2), (200, 5.2, 1.0), (300, 8.4, 1.2), (25, 9.3, 0.9)):
            tk_port(K, **s.spot(z, rad(a)), k=k)
        tk_tab(K, **s.spot(7.4, rad(230)), k=1.3)
        tk_vacuum(K, **s.spot(2.4, rad(320)))
        tk_burst(K, **s.spot(8.9, rad(215)), k=0.7, m="tkWhite")
        a = rad(280)
        tk_nameplate(K, s.at(2.6, a), np.cross(Z, s.out(a)), s.out(a), 1.2)
        parts.level_gauge(K, s.at(2.3, rad(255), 0.35), np.cross(s.out(rad(255)), Z), Z, h=1.6)
        a = rad(57 - turned)
        tk_earth(K, s.at(0, a) * V(1, 1, 0) + s.out(a) * 0.02, s.out(a), h=0.9)


@part
def tk_plant(K):
    """Shell of the liquid tank of the air plant, 2.9 m wide; from 0.9 to 10.7 m above the ground."""
    r = 1.47
    foot = [(0.9, 0.02), (0.93, 0.5), (1.0, 0.9), (1.1, 1.18), (1.22, 1.36), (1.34, 1.445)]
    head = [(10.34, 1.45), (10.44, 1.38), (10.54, 1.22), (10.62, 0.95), (10.68, 0.55), (10.7, 0.02)]
    s = standing(
        K,
        "tkWhite",
        r,
        foot,
        (1.42, 10.24),
        head,
        joints(1.42, 10.24, 2.95),
        weather(4, 10, 0.62, 0.36),
        dents=((4.6, 5.2, 0.4, 0.015),),
        seed=21,
        weld=0.008,
    )
    rg = np.random.default_rng(2)
    for i in range(20):
        s.runs(
            K,
            rg.choice(s.seams[1:]) - 0.02,
            rg.uniform(0, 6.28),
            0.0,
            rg.uniform(0.6, 3),
            1,
            i,
            "tkSoot" if i % 4 else "tkRun",
            0.008,
        )


def plant_tank(K):
    """The liquid tank of the air plant with its legs, lugs, ladder and cabinet, in the frame of its
    middle."""
    r, rad = 1.47, math.radians
    s = Shell(r, 56, True)
    tk_plant(K, (0, 0, 0))
    for a in (45, 135, 225, 315):
        tk_leg(K, s.at(2, rad(a)) * V(1, 1, 0) - s.out(rad(a)) * 0.012, s.out(rad(a)), Z, h=1.9)
        parts.lifting_lug(K, **s.spot(10.05, rad(a)), k=1.5, m="tkWhite")
    tk_earth(K, s.at(0, rad(45)) * V(1, 1, 0) + s.out(rad(45)) * 0.02, s.out(rad(45)), h=0.9)
    a = rad(180)
    tk_ladder(K, s.at(0, a, 0.21) + Z * 2.0, s.out(a), Z, h=9.7, cage=1.4, low=0.6)
    tk_manway(K, **s.spot(2.7, rad(290)), k=0.85)
    tk_nameplate(K, s.at(2.5, rad(255)), np.cross(Z, s.out(rad(255))), s.out(rad(255)), 1.2)
    tk_diamond(K, s.at(3.5, rad(255), 0.004), np.cross(Z, s.out(rad(255))), s.out(rad(255)), 1.2, marks="300")
    tk_vacuum(K, **s.spot(2.3, rad(330)))
    tk_burst(K, **s.spot(8.6, rad(290)), k=0.75, m="tkWhite")
    parts.level_gauge(K, s.at(2.4, rad(230), 0.35), np.cross(s.out(rad(230)), Z), Z, h=1.6)
    tk_collar(K, (0.62, -0.5, 10.63), R=0.075)
    tk_relief(K, (0.62, -0.5, 10.72), (0.6, 1, 0), k=0.9)
    tk_blind(K, (-0.5, 0.55, 10.62), k=0.5)
    tk_collar(K, (0, 0, 10.69), R=0.09)
    tk_cabinet(K, (0.2, -2.9, 0), (0, -1, 0))
    tk_conduit(K, s.at(1.9, rad(150), 0.055), s.out(rad(150)), Z, h=6.8, pipes=1)


# ---- small ones


@part
def tk_small(K):
    """The small white tank at the east end, 3.2 m wide and 11.7 m long, lying on two saddles. The north tip
    is the origin and x points north; its middle line is 2 m above the ground."""
    r, L, m = 1.6, 11.7, "tkWhite"
    head = dished(r, 2.5, 0.35)
    s = lying(K, m, r, L, head, 5, grime(9, 0.62, 0.4), seed=2, dents=((-7.4, 1.2, 0.4, 0.015),))
    for tip, e in ((0, 1), (-L, -1)):
        K.mat(m)
        head_ring(K, head, tip, e, 1.2)
        head_runs(K, head, tip, e, 24, 8 + e)
    for u, z in ((0.7, -0.7), (0.0, -1.1), (-0.6, -0.6)):  # three pipes run into the north head
        p, _ = on_head(head, 0, 1, u, z)
        turn(K, [(-0.12, 0.17), (0.04, 0.17), (0.05, 0.16), (0.05, 0.09), (0.09, 0.075)], p, X, 24)
    for q in (-2.4, -9.3):
        K.mat(m)
        rows = [(a * r, -0.24, 0.24) for a in np.radians(np.linspace(-62, 62, 21))]
        s.wrap(K, q, math.pi, rows, 0.012)
        cradle(K, r + 0.01, 48, 1.16, -1.95, 0.02, x=q)
        for y in (-0.75, 0, 0.75):
            z = -math.sqrt((r + 0.01) ** 2 - y * y)
            for e in (-1, 1):
                rib(
                    K,
                    [(q + e * a, y, h) for a, h in ((0.01, -1.95), (0.18, -1.95), (0.18, z), (0.01, z))],
                    0.014,
                    Y,
                )
        for e in (-1, 1):
            rib(
                K,
                [
                    (q + a, e * y, h)
                    for a, y, h in (
                        (-0.2, 1.17, -1.95),
                        (0.2, 1.17, -1.95),
                        (0.2, 1.22, -1.05),
                        (-0.2, 1.22, -1.05),
                    )
                ],
                0.02,
                Y,
            )
        rbox(K, (q, 0, -1.965), (0.46, 2.5, 0.03), 0.004)
        for y in (-1.02, 1.02):
            for x in (-0.15, 0.15):
                slot_bolt(K, (q + x, y, -1.95))
        K.mat("steelD")  # strap over the top
        w = np.radians(np.linspace(-118, 118, 41))
        for a, b in zip(w, w[1:]):
            K.beam(s.at(q, a, 0.006), s.at(q, b, 0.006), 0.10, 0.008, up=s.out((a + b) / 2))
        for e in (-1, 1):
            c, o = s.at(q, e * w[-1], 0.02), s.out(e * w[-1])
            rbox(K, c + o * 0.03, (0.16, 0.10, 0.10), 0.006)
            K.mat("zinc")
            nut(K, c + o * 0.08, o, 0.04, 1.0)
            K.mat("steelD")


def small_tank(K, x, n, z):
    """The small tank with its north tip at (x, n), its middle line z above the ground."""
    r, L = 1.6, 11.7
    s = Shell(r, 64)
    head = dished(r, 2.5, 0.35)
    with local(K, (x, n, z), (0, 1, 0)):
        tk_small(K, (0, 0, 0))
        for q in (-1.75, -10.0):
            for e in (-1, 1):
                parts.lifting_lug(K, **s.spot(q, e * 0.55), k=1.6, m="tkWhite")
        parts.manway(K, **s.spot(-6.2, 0.0), m="tkWhite")
        tk_blind(K, **s.spot(-2.5 - 0.6, 0.0), k=0.62)
        tk_collar(K, **s.spot(-8.2, 0.0), R=0.07)
        tk_relief(K, s.at(-8.2, 0, 0.095), (0, 1, 0), k=0.85)
        tk_vacuum(K, **s.spot(-5.0, 1.3))
        for y, h, kind in ((-0.65, 0.35, 0), (0.6, 0.4, 1), (0.0, -0.75, 2)):
            p, o = on_head(head, -L, -1, y, h)
            if kind == 0:
                tk_nameplate(K, p, np.cross(Z, o), o, 1.1)
            elif kind == 1:
                tk_diamond(K, p + o * 0.003, np.cross(Z, o), o, 0.9)
            else:
                tk_blind(K, p, Z, o, 0.45)
        p, _ = on_head(head, -L, -1, 0.75, -0.6)
        tk_fill(K, p + X * 0.05, (-1, 0, 0), k=1.0)
        tk_earth(K, (-9.3 + 0.21, 1.17, -z), (0, 1, 0), h=0.4)


@part
def tk_receiver(K):
    """Upright gas receiver, 2.5 m high and 0.76 m wide: skirt with holes, seams, plate, relief valve and
    gauge on top, its outlet down the side to a valve on a post."""
    r = 0.38
    K.mat("steelD")
    head = oval(r, 0.2, 8)
    body = (
        [(0.32 + d, q) for d, q in head[:-1]]
        + [(0.52, r), (2.2, r)]
        + [(2.4 - d, q) for d, q in reversed(head[:-1])]
    )
    turn(K, body, d=Z, n=36)
    turn(K, [(0.03, r * 0.93), (0.56, r * 0.93)], d=Z, n=36)
    turn(K, [(0.0, r + 0.1), (0.022, r + 0.1), (0.024, r * 0.9)], d=Z, n=36)
    for z in (0.52, 1.36, 2.2):
        torus(K, (0, 0, z), Z, r - 0.003, 0.009, 36, 6)
    bead(K, [(r, 0.02, 0.53), (r, 0.02, 1.35)], [X] * 2, 0.006)
    bead(K, [(-r * 0.7, r * 0.714, 1.37), (-r * 0.7, r * 0.714, 2.19)], [(-0.7, 0.714, 0)] * 2, 0.006)
    for a in (0.8, 3.9):
        o = V(math.cos(a), math.sin(a), 0)
        turn(
            K, [(-0.02, 0.06), (0.012, 0.06), (0.012, 0.047), (0.002, 0.047)], o * r * 0.93 + Z * 0.28, o, 18
        )
        K.mat("dark")
        turn(K, [(0, 0.047), (0.004, 0.047)], o * r * 0.93 + Z * 0.28, o, 16)
        K.mat("steelD")
        c = o * (r * 0.93)
        rib(
            K,
            [c + Z * 2.17, c + o * 0.12 + Z * 2.22, c + o * 0.12 + Z * 2.32, c * 0.8 + Z * 2.32],
            0.014,
            np.cross(o, Z),
        )
    K.mat("black")
    turn(K, [(2.12, r + 0.002), (2.122, r + 0.005), (2.158, r + 0.005), (2.16, r + 0.002)], d=Z, n=36)
    K.mat("zinc")
    screws(K, (0, 0, 0.022), Z, r + 0.05, 6, 0.028)
    inside(K, parts.nameplate, (0, -r - 0.0, 1.75), (1, 0, 0), (0, -1, 0), 0.8, m="steelD")
    # top: cross with relief valve and gauge
    K.mat("tubing")
    turn(K, [(2.37, 0.06), (2.40, 0.06), (2.41, 0.03), (2.56, 0.03)], d=Z, n=18)
    turn(K, [(-0.07, 0.03), (-0.065, 0.04), (0.065, 0.04), (0.07, 0.03)], (0, 0, 2.5), X, 8)
    turn(K, [(-0.055, 0.04), (0.055, 0.04)], (0, 0, 2.5), Z, 8)
    inside(K, parts.relief_valve, (0, 0, 2.55), (0, 1, 0), k=0.5)
    with local(K, (-0.07, 0, 2.5)):
        K.tube((0, 0, 0), (-0.06, 0, 0), 0.012, 10)
        small_gauge(K, (-0.06, 0, 0), Z, -Y, 0.05)
    K.mat("tubing")
    bent(K, [(0.05, 0, 2.5), (0.55, 0, 2.5), (0.55, 0, 0.30), (0.55, 0.25, 0.30)], 0.022, 0.09, 12)
    inside(K, parts.lever_valve, (0.55, 0, 1.1), (0, 0, 1), (0, -1, 0), 1.1)
    inside(K, tk_disc, (0.55, 0, 0.8), (1, 0, 0), k=0.68)
    turn(K, [(0.0, 0.03), (0.02, 0.05), (0.05, 0.05), (0.06, 0.03)], (0.55, 0.22, 0.30), Y, 12)
    K.mat("black")
    rbox(K, (0.62, 0, 0.75), (0.05, 0.05, 1.5), 0.004)
    rbox(K, (0.62, 0, 0.008), (0.18, 0.18, 0.016), 0.003)
    K.mat("zinc")
    for z in (0.62, 1.36):
        torus(K, (0.55, 0, z), Z, 0.027, 0.005, 14, 5)
        rbox(K, (0.585, 0, z), (0.03, 0.06, 0.03), 0.003)
    corner_screws(K, (0.62, 0, 0.016), X * 0.065, Y * 0.065, Z, 0.02)


@part
def tk_vessel(K):
    """Cream upright vessel, 1.2 m wide and 5.1 m high, on three legs, with its outlet over the top and
    down."""
    r, m = 0.6, "tkIvory"
    head = oval(r, 0.3, 9)
    foot = [(0.7 + d, q) for d, q in head[:-1]]
    s = standing(
        K,
        m,
        r,
        foot,
        (1.0, 4.8),
        closed(head, 4.8),
        joints(1.0, 4.8, 1.9),
        weather(15, 5, 0.62, 0.4),
        n=44,
        seed=5,
    )
    for i in range(12):
        s.runs(K, 4.6 - 0.25 * i, 0.55 * i + 0.2, 0.0, 0.9, 1, i, "tkSoot", 0.006)
    for i in range(3):
        a = 2.1 * i + 0.4
        o, t = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0)
        K.mat(m)
        rib(
            K,
            [
                o * (r + 0.008) + t * y + Z * z
                for y, z in ((-0.12, 0.85), (0.12, 0.85), (0.12, 1.55), (-0.12, 1.55))
            ],
            0.014,
            o,
        )
        K.mat("steelD")
        steelwork.angle(K, o * (r + 0.02) + Z * 0.02, o * (r + 0.02) + Z * 1.45, 0.09, 0.009, o)
        rbox(K, o * (r + 0.04) + Z * 0.01, (0.22, 0.22, 0.018), 0.003)
        K.mat("zinc")
        for j in (-0.07, 0.07):
            nut(K, o * (r + 0.055) + t * j + Z * 0.019, Z, 0.03, 0.8)
    K.mat("tkBare")
    inside(K, parts.flange, (0, 0, 5.2), Z, X, 0.22, m="tkBare", bolts=8)
    spool(
        K,
        [(0, 0, 5.06), (0, 0, 5.42), (0.85, 0, 5.42), (0.85, 0, 0.45), (0.85, 0.35, 0.45)],
        0.05,
        "tkBare",
        0.14,
        16,
    )
    inside(K, parts.gate_valve, (0.85, 0, 1.2), Z, (1, 0, 0), 0.5)
    inside(K, parts.blind, (0.85, 0.35, 0.45), Y, Z, 0.2, m="tkBare", bolts=8)
    K.mat("zinc")
    for z in (2.3, 4.0):
        rbox(K, (0.71, 0, z), (0.24, 0.05, 0.04), 0.004)
        torus(K, (0.85, 0, z), Z, 0.056, 0.006, 20, 6)
    with local(K, s.at(4.2, -1.3), x=Z, z=s.out(-1.3)):
        tk_port.draw(K, m=m)
    with local(K, s.at(2.1, -1.57), x=np.cross(Z, s.out(-1.57)), z=s.out(-1.57)):
        parts.nameplate.draw(K, m)
    a = -2.6
    with local(K, s.at(1.9, a, 0.35), x=np.cross(s.out(a), Z), z=Z):
        parts.level_gauge.draw(K, h=1.6)
