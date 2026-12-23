"""Mesh kit for the W3 models.

Units: metres, z up, origin = launch-ring axis on the ground.
K = Kit("GRP_name"); K.mat("steel"); K.box(...); ...; K.done() -> one object per material under an empty."""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

import materials
import textures

COL = {
    "sand": (0.55, 0.47, 0.37),
    "pipeB": (0.42, 0.36, 0.31),
    "water": (0.05, 0.10, 0.14),
    "foam": (0.85, 0.87, 0.88),
    "conc": (0.72, 0.68, 0.60),
    "concD": (0.47, 0.45, 0.41),
    "concL": (0.80, 0.77, 0.71),
    "steel": (0.72, 0.74, 0.76),
    "alu": (0.60, 0.61, 0.63),  # aluminium cladding on insulated pipes
    "taupe": (0.55, 0.49, 0.44),  # weathered bare stainless pipe
    "taupeG": (0.52, 0.49, 0.455),  # the same, greyer
    "taupeB": (0.45, 0.395, 0.355),  # the same, browner
    "stainless": (0.72, 0.74, 0.76),
    "steelD": (0.36, 0.37, 0.39),
    "white": (0.88, 0.88, 0.87),
    "black": (0.055, 0.058, 0.065),
    "dark": (0.13, 0.135, 0.15),
    "engine": (0.095, 0.098, 0.108),  # Raptor 3: satin dark coating of nozzle, chamber and pipes
    "inconel": (0.17, 0.135, 0.13),  # Raptor 3: bare, heat-tinted metal of the preburner
    "rust": (0.30, 0.17, 0.12),
    "frost": (0.93, 0.95, 0.97),
    "red": (0.65, 0.06, 0.07),
    "tan": (0.66, 0.56, 0.43),
    "grey": (0.60, 0.61, 0.62),
    "roof": (0.34, 0.37, 0.40),
    "pad": (0.78, 0.75, 0.71),
    "padF": (
        0.78,
        0.75,
        0.71,
    ),  # the same slab at the pump farm and at Pad 1, where the joints run another way
    "padN": (0.78, 0.75, 0.71),
    "wallF": (0.70, 0.69, 0.66),  # cast walls: the pump farm's blast wall, the storm basin, the kerb of Pad 2
    "wallB": (0.74, 0.72, 0.68),
    "kerbC": (0.76, 0.74, 0.70),
    "wallP": (0.77, 0.75, 0.70),  # precast wall panels
    "wallK": (0.20, 0.20, 0.205),  # the same under a thin, worn coat of dark paint
    "soil": (0.54, 0.41, 0.31),
    "grass": (0.30, 0.33, 0.19),
    "sea": (0.055, 0.23, 0.40),
    "beach": (0.74, 0.69, 0.58),
    "yellow": (0.75, 0.55, 0.1),
    "orange": (0.80, 0.30, 0.10),
    "blue": (0.12, 0.25, 0.5),
    "glass": (0.06, 0.08, 0.1),
    "asphalt": (0.38, 0.37, 0.36),
    "column": (0.54, 0.49, 0.47),  # the tower's weathered corner columns
    "mud": (0.155, 0.135, 0.13),  # dark wet tidal flat; this and the next three were read off the video
    "pond": (0.18, 0.20, 0.25),  # shallow water that mirrors the sky
    "scrub": (0.43, 0.36, 0.26),  # brown-green marsh ridges and dune belt
    "trenchW": (0.56, 0.56, 0.53),  # flame trench: wall plates; these four are from frames of July 2026
    "pipeU": (0.55, 0.52, 0.45),  # upper, bare part of the deflector pipes
    "pipeL": (0.37, 0.30, 0.25),  # lower, brown part
    "dusty": (0.54, 0.46, 0.38),  # plate and floor under brown dust
    "fill": (0.90, 0.80, 0.70),  # pale graded sand around the pad
}


def V(*a):
    return np.array(a, float)


def unit(v):
    return v / (np.linalg.norm(v) or 1)


LIBRARY = {}  # meshes of the parts used so far, by part and look: see Kit.place


class Kit:
    def __init__(s, name):
        s.name = name
        s.d = {}
        s.T = np.eye(4)
        s.rng = np.random.default_rng(len(name))  # part tones only: models use their own generators
        s.copies = []
        s.mat("steel")

    def mat(s, m):
        s.cur = s.d.setdefault(m, [[], [], []])
        return s

    def frame(s, o=(0, 0, 0), yaw=0):
        c, t = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        s.T = np.array([[c, -t, 0, o[0]], [t, c, 0, o[1]], [0, 0, 1, o[2]], [0, 0, 0, 1.0]])
        return s

    def add(s, v, f, tone=None):
        """vertices and faces; tone: 0..1 per vertex, by default one random value for the whole part"""
        v = np.asarray(v, float) @ s.T[:3, :3].T + s.T[:3, 3]
        n = len(s.cur[0])
        s.cur[0].extend(v.tolist())
        s.cur[1].extend([tuple(i + n for i in q) for q in f])
        s.cur[2].extend([s.rng.random()] * len(v) if tone is None else tone)

    def hexa(s, p):
        s.add(
            p, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        )  # bottom 4 ccw, top 4 ccw

    def box(s, a, b):
        x0, y0, z0 = a
        x1, y1, z1 = b
        s.hexa(
            [
                (x0, y0, z0),
                (x1, y0, z0),
                (x1, y1, z0),
                (x0, y1, z0),
                (x0, y0, z1),
                (x1, y0, z1),
                (x1, y1, z1),
                (x0, y1, z1),
            ]
        )

    def cbox(s, c, d):
        s.box([c[i] - d[i] / 2 for i in range(3)], [c[i] + d[i] / 2 for i in range(3)])

    def _fr(s, p, q, up=None):
        t = unit(q - p)
        u = V(0, 0, 1) if up is None else V(*up)
        if abs(t @ u) > 0.99:
            u = V(0, 1, 0) if abs(t[1]) < 0.9 else V(1, 0, 0)
        a = unit(np.cross(t, u))
        return t, a, np.cross(a, t)

    def beam(s, p, q, w=0.3, h=None, up=None):
        p, q = V(*p), V(*q)
        h = h or w
        t, a, b = s._fr(p, q, up)
        a = a * w / 2
        b = b * h / 2
        s.hexa([p - a - b, p + a - b, p + a + b, p - a + b, q - a - b, q + a - b, q + a + b, q - a + b])

    def wall(s, p, q, w, h, edge=0.025):
        """Cast wall with bevelled top edges. p, q: middle of its top at both ends; w, h: thickness, height"""
        p, q = V(*p), V(*q)
        d = unit(q - p)
        a, up = unit(V(-d[1], d[0], 0)) * w / 2, V(0, 0, 1)
        k = 1 - 2 * edge / w
        ends = [
            [c - a - up * h, c + a - up * h, c + a - up * edge, c + a * k, c - a * k, c - a - up * edge]
            for c in (p, q)
        ]
        s.add(
            ends[0] + ends[1],
            [(5, 4, 3, 2, 1, 0), (6, 7, 8, 9, 10, 11)]
            + [(i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6) for i in range(6)],
        )

    def ibeam(s, p, q, w=0.4, h=0.6):
        p, q = V(*p), V(*q)
        t, a, b = s._fr(p, q)
        tf = h * 0.09
        s.beam(p + b * (h / 2 - tf / 2), q + b * (h / 2 - tf / 2), w, tf)
        s.beam(p - b * (h / 2 - tf / 2), q - b * (h / 2 - tf / 2), w, tf)
        s.beam(p, q, w * 0.12, h - 2 * tf)

    def tube(s, p, q, r, n=8, r2=None, cap=True):
        s.lathe(p, q, [(0, r), (1, r if r2 is None else r2)], n, cap)

    def bolts(s, c, d, r, n, half, w=0.05):
        """n studs with hexagonal nuts on a bolt circle of radius r round c, along d. half = half the grip
        between the nuts' outer faces, w = width of a nut; the studs stick out by half a nut."""
        c, d = V(*c), unit(V(*d))
        _, a, b = s._fr(c, c + d)
        for i in range(n):
            t = 2 * np.pi * i / n
            p = c + (a * np.cos(t) + b * np.sin(t)) * r
            s.tube(p - d * half, p + d * half, w * 0.58, 6)
            s.tube(p - d * (half + w * 0.5), p + d * (half + w * 0.5), w * 0.3, 6)

    def lathe(s, p, q, prof, n=24, cap=True):
        """prof: (fraction along p->q, radius)"""
        p, q = V(*p), V(*q)
        t, a, b = s._fr(p, q)
        an = [2 * math.pi * i / n for i in range(n)]
        v = []
        f = []
        for u, r in prof:
            v += [p + (q - p) * u + a * r * math.cos(k) + b * r * math.sin(k) for k in an]
        m = len(prof)
        for j in range(m - 1):
            f += [
                (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for i in range(n)
            ]
        if cap:
            f += [tuple(range(n - 1, -1, -1)), tuple((m - 1) * n + i for i in range(n))]
        s.add(v, f)

    def tank(s, p, q, r, dome=0.5, n=28):
        """capsule with 2:1-ish elliptical heads; p,q = extreme ends"""
        L = np.linalg.norm(V(*q) - V(*p))
        d = r * dome / L
        th = [i * math.pi / 2 / 6 for i in range(7)]
        s.lathe(
            p,
            q,
            [(d * (1 - math.sin(a)), max(r * math.cos(a), 0.02)) for a in th[::-1]]
            + [(1 - d * (1 - math.sin(a)), max(r * math.cos(a), 0.02)) for a in th],
            n,
        )

    def pipe(s, pts, r, n=8, bend=2.2):
        """polyline pipe with rounded elbows"""
        P = [V(*p) for p in pts]
        out = [P[0]]
        for a, b, c in zip(P, P[1:], P[2:]):
            la, lc = np.linalg.norm(a - b), np.linalg.norm(c - b)
            R = min(bend * r, 0.45 * la, 0.45 * lc)
            s0, s1 = b + unit(a - b) * R, b + unit(c - b) * R
            out += [s0 * (1 - t) ** 2 + 2 * b * t * (1 - t) + s1 * t * t for t in (0, 0.33, 0.67, 1)]
        out.append(P[-1])
        v = []
        f = []
        a = None
        for i, p in enumerate(out):
            t = unit(out[min(i + 1, len(out) - 1)] - out[max(i - 1, 0)])
            if a is None:
                _, a, _ = s._fr(p, p + t)
            a = unit(a - t * (a @ t))
            b = np.cross(a, t)
            v += [
                p + (a * math.cos(2 * math.pi * k / n) + b * math.sin(2 * math.pi * k / n)) * r
                for k in range(n)
            ]
        for j in range(len(out) - 1):
            f += [
                (j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n) for i in range(n)
            ]
        s.add(v, f + [tuple(range(n)), tuple((len(out) - 1) * n + i for i in range(n - 1, -1, -1))])

    def prism(s, poly, z0, z1):
        n = len(poly)
        z0 = z0 if hasattr(z0, "__len__") else [z0] * n
        z1 = z1 if hasattr(z1, "__len__") else [z1] * n
        s.add(
            [(*p, z) for p, z in zip(poly, z0)] + [(*p, z) for p, z in zip(poly, z1)],
            [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
            + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
        )

    def extr(s, prof, a, b, axis="x"):
        """profile extruded along x (prof = y,z) or y (prof = x,z)"""
        n = len(prof)
        P = (
            (lambda t: [(t, u, w) for u, w in prof])
            if axis == "x"
            else (lambda t: [(u, t, w) for u, w in prof])
        )
        s.add(
            P(a) + P(b),
            [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
            + [(i + n, (i + 1) % n + n, (i + 1) % n, i) for i in range(n)],
        )

    def slab(s, q, t):
        """quad q (4 pts, ccw seen from outside) with thickness t inwards"""
        q = [V(*p) for p in q]
        n = (
            unit(np.cross(q[1] - q[0], q[3] - q[0]))
            if np.linalg.norm(q[3] - q[0]) > 1e-6
            else unit(np.cross(q[1] - q[0], q[2] - q[0]))
        )
        s.hexa([p - n * t for p in q] + q)

    def panels(s, q, rows, cols, t=0.15, gap=0.04, jit=0.05, seed=0, stagger=False):
        """quad (bl,br,tr,tl from outside) covered by individual slabs"""
        rg = np.random.default_rng(seed)
        q = [V(*p) for p in q]

        def P(u, v):
            return (q[0] * (1 - u) + q[1] * u) * (1 - v) + (q[3] * (1 - u) + q[2] * u) * v

        n = unit(np.cross(q[1] - q[0], q[3] - q[0]))
        H = max(np.linalg.norm(q[3] - q[0]), 0.1)
        for j in range(rows):
            v0, v1 = j / rows + gap / H / 2, (j + 1) / rows - gap / H / 2
            W = np.linalg.norm(P(1, (v0 + v1) / 2) - P(0, (v0 + v1) / 2))
            g = gap / max(W, 0.2) / 2
            es = [i / cols for i in range(cols + 1)]
            if stagger and j % 2:
                es = [0] + [(i + 0.5) / cols for i in range(cols)] + [1]
            for a, b in zip(es, es[1:]):
                o = n * (rg.random() * jit)
                f = [P(a + g, v0) + o, P(b - g, v0) + o, P(b - g, v1) + o * 0.3, P(a + g, v1) + o * 0.3]
                s.hexa([p - n * t for p in f] + f)

    def rail(s, pts, h=1.1, r=0.035, post=1.8, mid=2):
        P = [V(*p) for p in pts]
        up = V(0, 0, 1)
        for a, b in zip(P, P[1:]):
            L = np.linalg.norm(b - a)
            n = max(1, round(L / post))
            for k in range(1, mid + 1):
                s.beam(a + up * h * k / mid, b + up * h * k / mid, r * 2)
            for i in range(n + 1):
                p = a + (b - a) * i / n
                s.beam(p, p + up * h, r * 2)

    def ladder(s, p, h, w=0.5, d=(1, 0)):
        p = V(*p)
        a = V(d[0], d[1], 0) * w / 2
        up = V(0, 0, 1)
        s.beam(p - a, p - a + up * h, 0.07)
        s.beam(p + a, p + a + up * h, 0.07)
        for i in range(int(h / 0.4)):
            s.beam(p - a + up * 0.4 * (i + 0.5), p + a + up * 0.4 * (i + 0.5), 0.04)

    def stair(s, a, b, w=0.9):
        a, b = V(*a), V(*b)
        d = unit(V(b[0] - a[0], b[1] - a[1], 0))
        n = V(-d[1], d[0], 0) * w / 2
        m = max(2, int(abs(b[2] - a[2]) / 0.25))
        for q in (-n, n):
            s.beam(a + q, b + q, 0.06, 0.28)
            s.beam(a + q + V(0, 0, 1), b + q + V(0, 0, 1), 0.06)
        for i in range(m):
            p = a + (b - a) * (i + 0.5) / m
            s.beam(p - n, p + n, 0.26, 0.05)

    def truss(s, A, B, C, D, n, w=0.35, wd=0.22, plane=True):
        """box truss: 4 chords, each (start,end); A,B top (front,back) C,D bottom (front,back)"""
        L = [(V(*x[0]), V(*x[1])) for x in (A, B, C, D)]

        def at(k, t):
            return L[k][0] + (L[k][1] - L[k][0]) * t

        for k in range(4):
            s.beam(*L[k], w)
        for i in range(n + 1):
            t = i / n
            for a, b in ((0, 2), (1, 3), (0, 1), (2, 3)):
                s.beam(at(a, t), at(b, t), wd)
            if i < n:
                u = (i + 1) / n
                e = i % 2
                for a, b in ((0, 2), (1, 3)):
                    s.beam(at(a, t if e else u), at(b, u if e else t), wd)
                s.beam(at(0, t), at(1, u), wd * 0.8)
                s.beam(at(2, t), at(3, u), wd * 0.8)

    def rack(
        s, p, q, w, levels, bay=6, post=0.35, pipes=5, rmax=0.3, seed=0, pm=("dark", "white"), brace=True
    ):
        """pipe rack p->q (ground points), levels = beam heights; fills each level with pipes"""
        rg = np.random.default_rng(seed)
        p, q = V(*p), V(*q)
        d = unit(q - p)
        a = V(-d[1], d[0], 0) * w / 2
        L = np.linalg.norm(q - p)
        n = max(1, round(L / bay))
        up = V(0, 0, 1)
        m0 = s.cur
        for i in range(n + 1):
            c = p + (q - p) * i / n
            for e in (-a, a):
                s.beam(c + e, c + e + up * (levels[-1] + 0.5), post)
            for z in levels:
                s.ibeam(c - a + up * z, c + a + up * z, post * 0.8, post)
            if brace and i < n and i % 2 == 0:
                e = p + (q - p) * (i + 1) / n
                for o in (-a, a):
                    s.beam(c + o, e + o + up * levels[0], post * 0.45)
                    s.beam(e + o, c + o + up * levels[0], post * 0.45)
        for z in levels:
            for e in (-a, a):
                s.beam(p + e + up * z, q + e + up * z, post * 0.7)
            for k in range(pipes):
                r = rmax * (0.45 + 0.55 * rg.random())
                s.mat(pm[0] if rg.random() < 0.65 else pm[1])
                o = a * (-0.86 + 1.72 * (k + 0.5) / pipes) + up * (z + post / 2 + r)
                t0, t1 = (0, 1) if rg.random() < 0.7 else sorted(rg.random(2) * 0.9 + 0.05)
                s.pipe([p + (q - p) * t0 + o, p + (q - p) * t1 + o], r, 8)
                for t in np.arange(t0 + 0.04, t1, 0.13):  # flange pairs
                    if rg.random() < 0.5:
                        c = p + (q - p) * t + o
                        s.mat("steelD")
                        s.tube(c - d * 0.08, c + d * 0.08, r * 1.35, 8)
                s.cur = m0
        s.cur = m0

    def place(s, build, look, at, x=(1, 0, 0), z=(0, 0, 1), k=1.0):
        """One more copy of a part from parts.py. All copies share their meshes, so a part may be rich in
        detail however often it is used. at = its origin, x and z = where its own axes point, k = scale."""
        x = unit(V(*x))
        z = V(*z) - x * (V(*z) @ x)
        if np.linalg.norm(z) < 0.02:
            z = s._fr(V(0, 0, 0), x)[2]
        z = unit(z)
        M = np.eye(4)
        M[:3, :3] = np.array([x, np.cross(z, x), z]).T * k
        M[:3, 3] = at
        s.copies.append((build, look, s.T @ M))

    def meshes(s, prefix):
        """[(material, mesh)] of what has been drawn so far"""
        out = []
        for m, (v, f, tone) in s.d.items():
            if not v:
                continue
            me = bpy.data.meshes.new(prefix + m)
            me.from_pydata(v, [], f)
            me.validate()
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(me)
            bm.free()
            me.attributes.new(materials.TONE, "FLOAT", "POINT").data.foreach_set("value", tone)
            me.materials.append(materials.build(m, COL))
            textures.apply(me, me.materials[0], COL[m])
            me.shade_smooth()
            me.set_sharp_from_angle(angle=math.radians(35))
            out.append((m, me))
        return out

    def done(s):
        root = bpy.data.objects.new(s.name, None)
        bpy.context.scene.collection.objects.link(root)

        def show(name, m, me):
            o = bpy.data.objects.new(name, me)
            o.color = (*COL[m], 1)
            o.parent = root
            bpy.context.scene.collection.objects.link(o)
            return o

        own = s.meshes(s.name[4:] + "_")
        for m, me in own:
            show(me.name, m, me)
        nc = 0
        for build, look, M in s.copies:
            # two files may have parts of the same name, and two looks the same value under different names
            looks = [f"{k}={v}" for k, v in sorted(look.items())]
            key = "_".join([build.__module__, build.__name__, *looks])
            maker, meshes = LIBRARY.get(key, (None, None))
            if maker is None:
                K = Kit("PART_" + key)
                build(K, **look)
                maker, meshes = LIBRARY[key] = build, K.meshes(key + "_")
            assert maker is build, f"two different parts share the name {key}"
            for m, me in meshes:
                show(f"{s.name[4:]}_{me.name}", m, me).matrix_local = Matrix(M.tolist())
                nc += len(me.polygons)
        nf = sum(len(me.polygons) for _, me in own)
        print(f"BUILT {s.name} faces {nf}" + (f", {len(s.copies)} copies of parts with {nc}" if nc else ""))
        return root
