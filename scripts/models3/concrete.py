"""Fine detail of cast concrete: joints, forms, tie holes, stains, tyre marks, pores.

slab() and wall() are written once, as formulas of the position in metres. Two back ends turn them into
Blender nodes and into the viewer's GLSL, so both programs draw the same joints, holes and tyre marks. Only
the blotches differ, because the noise does. Each returns three colour gains, a change of roughness and a
height in metres for the bump. `px` is the width of a pixel on the surface: marks thinner than that fade
instead of flickering.

Sizes were read off aerial photos of 13 December 2026 and ground-level photos of 2025 and 2026 (forms, tie
holes, lime runs, slab joints, tyre marks). Where a stain, crack or patch lies is random."""

import math

FLAME = [(-46.0, 7.5, 13.0), (46.0, -7.5, 13.0)]  # x, y, reach of the scorched slab at the trench mouths
FROTH = (-22.0, -24.0, 7.6, 14.2, -25.0)  # dried foam in the video: middle, half axes, heading
SLAB, WALL, PLAIN, LOOSE = 1, 2, 3, 4


def cast(kind, yaw=0.0, pitch=(6.9, 5.6), shift=(0.0, 0.0), foot=0.0, top=100.0, joints=1, holes=1):
    """Settings of one material. yaw: heading of the slab joints in degrees (walls find their own); pitch:
    metres between joints; shift: place of one joint; foot, top: heights where a wall starts and ends;
    joints, holes: 0 where the model has real ones."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [kind, joints + 2 * holes, c, s, *pitch, *shift, foot, top]


def plain(runs=0.24, grit=1.0):
    """Settings for small castings and dusty plates: strength of the rain runs and of the sand grain"""
    return cast(PLAIN, pitch=(runs, grit))


def loose(stone, depth, lumps=0.0, cracks=0.0):
    """Settings for asphalt, sand and soil: size and height of the stones or grains, height of the uneven
    ground at the scale of a foot, all in metres; cracks: 0..1"""
    return cast(LOOSE, pitch=(stone, depth), shift=(lumps, cracks))


class Val:
    """A number in a formula: a node socket in Blender, a variable in GLSL"""

    def __init__(s, ops, ref):
        s.ops, s.ref = ops, ref

    def __add__(a, b):
        return a.ops.math("ADD", a, b)

    def __sub__(a, b):
        return a.ops.math("SUBTRACT", a, b)

    def __mul__(a, b):
        return a.ops.math("MULTIPLY", a, b)

    def __truediv__(a, b):
        return a.ops.math("DIVIDE", a, b)

    def __rsub__(a, b):
        return a.ops.math("SUBTRACT", b, a)

    def __rtruediv__(a, b):
        return a.ops.math("DIVIDE", b, a)

    __radd__, __rmul__ = __add__, __mul__


class Ops:
    """What the formulas are made of"""

    def abs(s, a):
        return s.math("ABSOLUTE", a)

    def floor(s, a):
        return s.math("FLOOR", a)

    def fract(s, a):
        return s.math("FRACT", a)

    def max(s, a, b):
        return s.math("MAXIMUM", a, b)

    def min(s, a, b):
        return s.math("MINIMUM", a, b)

    def length(s, a, b):
        return s.math("SQRT", a * a + b * b)

    def hash(s, a, b):
        """0..1, random for each pair of whole numbers"""
        p, q = s.fract(a * 0.1031), s.fract(b * 0.1031)
        d = p * (q + 33.33) + q * (p + 33.33) + p * (p + 33.33)
        return s.fract((p + q + d * 2.0) * (p + d))

    def line(s, d, half, px):
        """Cover of a line or dot at distance d from its middle, never drawn thinner than a pixel"""
        h = s.max(half, px * 0.6)
        return (1.0 - s.smooth(0.0, 1.0, (d - h) / px + 0.5)) * (half / h)

    def deep(s, half, px):
        """How much of a groove's depth to show: none before several pixels fit into it, or it looks dashed"""
        return 1.0 - s.smooth(0.3 * half, half, px)

    def near(s, x, pitch):
        """Distance to the closest of evenly spaced lines, in metres"""
        return s.abs(s.fract(x / pitch + 0.5) - 0.5) * pitch


class Nodes(Ops):
    """Blender back end: every operation is a shader node"""

    def __init__(s, node, math_, px):
        s.node, s._math, s.px = node, math_, px

    def raw(s, a):
        return a.ref if isinstance(a, Val) else a

    def math(s, op, *a):
        return Val(s, s._math(op, *map(s.raw, a)))

    def smooth(s, a, b, x):
        return Val(s, s.node("MapRange", s.raw(x), a, b, 0.0, 1.0, interpolation_type="SMOOTHSTEP"))

    def width(s, x):
        return s.px

    def close(s, limit, formula):
        return formula()

    def where(s, value, least, formula):
        return formula()

    def noise(s, p, size):
        return NodeNoise(s, s.node("CombineXYZ", *(s.raw(a / k) for a, k in zip(p, size))))


class NodeNoise:
    def __init__(s, ops, at):
        s.ops, s.at, s.made = ops, at, {}

    def __getattr__(s, name):
        if name not in s.made:
            node, math_ = s.ops.node, s.ops._math
            if name == "dots":
                out = node("TexVoronoi", s.at, None, 1.0)
            else:
                shift = {"a": 0.0, "b": 41.7, "c": 87.3}[name]
                f = node("TexNoise", node("VectorMath", s.at, (shift,) * 3), None, 1.0, 1.0, 0.5, 2.0)
                out = node("Clamp", math_("MULTIPLY_ADD", f, 4.0, -2.0), -1.0, 1.0)
            s.made[name] = Val(s.ops, out)
        return s.made[name]

    @property
    def abc(s):
        return s.a, s.b, s.c


class Glsl(Ops):
    """Viewer back end: every operation is one line of GLSL"""

    CODE = {
        "ADD": "{} + {}",
        "SUBTRACT": "{} - {}",
        "MULTIPLY": "{} * {}",
        "DIVIDE": "{} / {}",
        "MAXIMUM": "max({}, {})",
        "MINIMUM": "min({}, {})",
        "ABSOLUTE": "abs({})",
        "FLOOR": "floor({})",
        "FRACT": "fract({})",
        "SQRT": "sqrt({})",
        "SINE": "sin({})",
        "COSINE": "cos({})",
        "ARCTAN2": "atan({}, {})",
    }

    def __init__(s):
        s.lines, s.count = [], 0

    def raw(s, a):
        return a.ref if isinstance(a, Val) else f"{a:.6g}" if "e" in f"{a:.6g}" else f"{float(a):.6}"

    def let(s, code, kind="float"):
        s.count += 1
        s.lines.append(f"{kind} t{s.count} = {code};")
        return Val(s, f"t{s.count}")

    def math(s, op, *a):
        return s.let(s.CODE[op].format(*map(s.raw, a)))

    def smooth(s, a, b, x):
        return s.let(f"smoothstep({s.raw(a)}, {s.raw(b)}, {s.raw(x)})")

    def width(s, x):
        return s.let(f"max(fwidth({s.raw(x)}), 1e-5)")

    def close(s, limit, formula):
        """Values that are only needed, and only worked out, where a pixel is smaller than `limit` metres"""
        return s.when(f"px < {limit}", formula)

    def where(s, value, least, formula):
        """The same where `value` is above `least`. The formula itself must give 0 everywhere else, because
        Blender works it out in full; and it must not call width(), which needs the neighbouring pixels."""
        return s.when(f"{s.raw(value)} > {least}", formula)

    def when(s, test, formula):
        at = len(s.lines)
        inside = [s.raw(v) for v in formula()]
        body, s.lines = s.lines[at:], s.lines[:at]
        out = [s.let("0.0") for _ in inside]
        s.lines += [f"if ({test}) {{", *body, *(f"{o.ref} = {v};" for o, v in zip(out, inside)), "}"]
        return out

    def noise(s, p, size):
        at = ", ".join(s.raw(a / k) for a, k in zip(p, size))
        least = size[0] if isinstance(size[0], Val) else min(size)
        return GlslNoise(s, s.let(f"grain(vec3({at}), px / {s.raw(least)})", "vec4").ref)


class GlslNoise:
    def __init__(s, ops, ref):
        for name, channel in zip("abc", "xyw"):
            setattr(s, name, Val(ops, f"{ref}.{channel}"))
        s.dots, s.abc = Val(ops, f"{ref}.z"), (s.a, s.b, s.c)


def tint(gain, amount, colour):
    """Mix the three gains towards those of a stain"""
    return [g * (1.0 - amount * (1.0 - k)) for g, k in zip(gain, colour)]


def sand(o, P, px):
    """Grain of the skin, seen from up to three metres"""
    return o.close(0.004, lambda: [o.noise(P, (0.0065,) * 3).a * (1.0 - o.smooth(0.0015, 0.004, px))])[0]


def slab(o, P, N, px, c):
    """Broomed slab: joints with chipped edges, pours of different tone, hairline cracks, water, oil and rust,
    tyre marks where vehicles turn, scorch at the flame trench."""
    x, y, z = P
    _, marks, cos, sin, pu, pv, ou, ov, _, _ = c
    up = o.smooth(0.6, 0.9, o.abs(N[2]))
    u, v = x * cos + y * sin - ou, y * cos - x * sin - ov
    big, mid = o.noise((u, v, z), (6.0,) * 3), o.noise((u, v, z), (0.8,) * 3)
    i, j = o.floor(u / pu), o.floor(v / pv)
    pour, one = o.hash(o.floor(i / 3.0) + 5.0, j), o.hash(i + 31.0, j + 7.0)
    wide = o.noise((u, v, z), (19.0,) * 3)
    gain = 1.0 + 0.055 * (pour - 0.5) + 0.03 * (one - 0.5) + 0.05 * o.smooth(0.95, 0.96, one)
    gain = gain * (1.0 + 0.10 * wide.a + 0.08 * big.a + 0.06 * mid.a + 0.035 * mid.c)
    clots = o.close(0.1, lambda: [k * (1.0 - o.smooth(0.03, 0.1, px)) for k in o.noise(P, (0.17,) * 3).abc])
    gain = gain * (1.0 + 0.035 * clots[0] + 0.025 * clots[1])

    # dried puddles: a little darker, with a faint pale rim
    level = big.b + 0.5 * wide.b + 0.12 * mid.a
    wet = o.smooth(0.35, 0.60, level)
    gain = gain * (1.0 - 0.10 * wet + 0.05 * wet * (1.0 - o.smooth(0.6, 0.75, level)))

    # joints: sawn across the lanes, wider along them, dirt beside both, edges broken here and there
    eu, ev = o.near(u, pu), o.near(v, pv)
    broken = o.smooth(0.25, 0.9, mid.b)
    sawn, poured = 0.004 + 0.012 * broken, 0.007 + 0.03 * broken
    joint = o.max(o.line(eu, sawn, o.width(u)), o.line(ev, poured, o.width(v)))
    clear = 0.55 + 0.45 * o.smooth(-0.5, 0.3, wide.c + 0.4 * mid.a)  # some are full of dust
    joint = joint * clear * up * (marks - 2.0 * o.floor(marks / 2.0))
    dirt = 1.0 - o.smooth(0.0, 0.3, o.min(eu, ev) + 0.1 * mid.c)
    gain = gain * (1.0 - 0.5 * joint) * (1.0 - 0.07 * dirt * up)

    # one slab in seven has a piece cut out and cast again
    cut = o.hash(i + 13.0, j + 3.0)

    def repair():
        a, b = 0.5 + 1.1 * o.fract(cut * 71.0), 0.4 + 1.4 * o.fract(cut * 113.0)
        p = o.abs((o.fract(u / pu) - 0.3 - 0.4 * o.fract(cut * 31.0)) * pu) - a
        q = o.abs((o.fract(v / pv) - 0.3 - 0.4 * o.fract(cut * 47.0)) * pv) - b
        edge, new = o.max(p, q), o.smooth(0.855, 0.86, cut) * up
        return new * (1.0 - o.smooth(-0.01, 0.01, edge)), o.line(o.abs(edge), 0.005, px) * new

    again, seam = o.where(cut, 0.855, repair)
    gain = gain * (1.0 + again * (0.26 * o.fract(cut * 211.0) - 0.17)) * (1.0 - 0.45 * seam)

    # one slab in four has a crack from side to side

    def split():
        off = (o.fract(u / pu) - 0.5) * pu + (o.fract(one * 57.0) - 0.5) * 3.0 + 0.16 * mid.b + 0.5 * big.c
        return [o.line(o.abs(off), 0.0012, px) * o.smooth(0.74, 0.75, one) * up]

    crack = o.where(one, 0.74, split)[0]
    gain = gain * (1.0 - 0.55 * crack)

    # two layers of turning circles, each a pair of tracks that comes and goes
    def turns(k, shift, there, size=25.0):
        a, b = (u + shift) / size, (v - shift) / size
        m, n = o.floor(a), o.floor(b)
        r = 4.0 + 6.5 * o.hash(m + 3.0 + 40.0 * k, n + 11.0)
        far = o.length((o.fract(a) - 0.5) * size, (o.fract(b) - 0.5) * size)
        pair = o.abs(o.abs(far - r + 0.25 * big.b) - 0.86)
        again = o.abs(o.abs(far - r * 0.8 + 0.5 * big.a) - 0.86)  # a second, fainter round
        return [o.max(1.0 - o.smooth(0.06, 0.17, pair), 0.6 - 0.6 * o.smooth(0.04, 0.2, again)) * there]

    tyre = 0.0
    for k, shift in enumerate((0.0, 11.0)):
        there = o.smooth(0.0, 0.7, (wide.c, wide.a)[k] + 0.45 * (big.c, big.b)[k])
        track = o.where(there, 0.0, lambda k=k, shift=shift, there=there: turns(k, shift, there))[0]
        tyre = o.max(track, tyre)
    gain = gain * (1.0 - 0.17 * tyre * (0.7 + 0.4 * mid.a))

    drop = mid.dots + 0.12 * mid.c + 0.10 * clots[1] + 0.05 * clots[2]
    oil = (1.0 - o.smooth(0.0, 0.20, drop)) * o.smooth(0.30, 0.75, big.c + 0.3 * mid.b) * up
    rust = (1.0 - o.smooth(0.03, 0.2, big.dots + 0.05 * mid.a)) * o.smooth(-0.3, 0.6, mid.c) * up
    gain = gain * (1.0 - 0.30 * oil)
    rough = -0.22 * oil - 0.05 * tyre

    def scorch():
        burnt = 0.0
        for fx, fy, reach in FLAME:
            far = o.length(x - fx, y - fy) + 3.0 * big.a + 1.0 * mid.b
            burnt = o.max(1.0 - o.smooth(0.35 * reach, reach, far), burnt)
        return [burnt]

    def foam():
        a, b, yaw = FROTH[2:]
        ca, sa = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        ring = o.length((p * ca + q * sa) / a, (q * ca - p * sa) / b) + 0.35 * big.a + 0.12 * mid.a
        return [(1.0 - o.smooth(0.55, 1.0, ring)) * (0.65 + 0.35 * mid.b)]

    burnt = o.where(o.min(o.abs(x) - 29.0, 25.0 - o.abs(y)), 0.0, scorch)[0]  # both mouths at once
    p, q = x - FROTH[0], y - FROTH[1]
    froth = o.where(22.0 - o.max(o.abs(p), o.abs(q)), 0.0, foam)[0]

    def fine():
        """Broom strokes, sand grain, pores; stones where the flame took the skin off"""
        fade = 1.0 - o.smooth(0.0025, 0.0075, px)
        dot, skin = o.noise(P, (0.024,) * 3), sand(o, P, px)
        broom = o.noise((u, v, z), (0.006, 0.7, 0.7))
        worn = o.smooth(-0.2, 0.9, mid.b + 0.8 * burnt)
        pore = (1.0 - o.smooth(0.10, 0.24, dot.dots)) * o.smooth(-0.1, 0.8, dot.a + 0.6 * mid.c)
        stone = (1.0 - o.smooth(0.22, 0.42, dot.dots)) * worn
        shade = (
            0.05 * broom.a * (1.0 - worn) + 0.055 * skin + 0.05 * dot.b - 0.30 * pore + 0.10 * stone * dot.a
        )
        height = 0.0005 * broom.a * (1.0 - worn) + 0.00025 * skin - 0.0016 * pore + 0.0007 * stone
        return shade * fade * up, height * fade * up

    shade, height = o.close(0.0075, fine)
    gain = gain * (1.0 + shade)
    out = tint([gain] * 3, burnt * 0.5, (0.62, 0.50, 0.42))
    dust = o.smooth(-0.5, 0.7, wide.b + 0.5 * big.c + 0.15 * mid.b) * up  # beige sand trodden into it
    out = tint(out, dust * 0.7, (1.04, 0.985, 0.895))
    out = tint(out, rust * 0.55, (0.95, 0.68, 0.46))
    out = tint(out, froth, (1.12, 1.24, 1.36))
    groove = 0.002 * joint * o.deep(0.006, o.max(o.width(u), o.width(v)))
    return *out, rough, height - groove - 0.001 * crack * o.deep(0.003, px)


def wall(o, P, N, px, c):
    """Wall cast in big smooth forms: fine joints, pairs of tie holes beside them (open, or filled with
    mortar), rain and lime runs from the top, mottled stains, bug holes, a damp foot."""
    x, y, z = P
    _, marks, _, _, pu, pv, ou, ov, foot, top = c
    side = 1.0 - o.smooth(0.5, 0.8, o.abs(N[2]))
    # Heading of the wall to a whole degree, the same from both sides: packed normals are not exact
    turn = o.fract(o.floor(o.math("ARCTAN2", N[1], N[0]) * (180 / math.pi) + 0.5) / 180.0) * math.pi
    u, v = y * o.math("COSINE", turn) - x * o.math("SINE", turn) - ou, z - ov
    holes = o.floor(marks / 2.0)
    joints = marks - 2.0 * holes
    big, mid = o.noise(P, (3.4,) * 3), o.noise(P, (0.62,) * 3)
    run = o.noise((x, y, z), (0.42, 0.42, 5.0))
    k, row = o.floor(u / pu), o.floor(v / pv)
    thin = o.close(
        0.08, lambda: [k * (1.0 - o.smooth(0.03, 0.08, px)) for k in o.noise(P, (0.10, 0.10, 1.6)).abc]
    )
    pour = o.hash(o.floor(k / 7.0) + 3.0, 19.0)
    gain = 1.05 - 0.10 * pour + (0.07 * o.hash(k + 9.0, row + 4.0) - 0.035) * side
    gain = gain * (1.0 + 0.05 * big.a + 0.05 * mid.a + 0.035 * mid.c)

    # skin left by the form boards: darker strips with sharp upright edges, ragged where they end
    strip = o.hash(o.floor(2.0 * u / pu) + 51.0, row + 8.0)
    skin = o.smooth(0.50, 0.62, 0.85 * strip + 0.24 * run.c + 0.14 * mid.a + 0.06 * thin[1]) * side
    gain = gain * (1.04 - 0.19 * skin)

    # mottled dark stains and short, irregular rain runs, strongest under the top
    below = top - z
    damp = o.smooth(0.0, 0.9, 0.8 * big.b + 0.45 * mid.b)
    under = 1.0 - 0.55 * o.smooth(0.3, 4.0, below + 1.2 * big.c)
    rain = o.smooth(0.1, 0.9, 0.75 * run.a + 0.4 * thin[0] + 0.3 * mid.b) * under
    pale = o.smooth(0.1, 0.9, 0.65 * run.b + 0.5 * thin[1]) * under
    gain = gain * (1.0 - 0.17 * damp) * (1.0 + side * (0.05 * thin[2] - 0.26 * rain + 0.15 * pale))

    # here and there a form was rubbed over with fresh mortar, up to about the height of a man
    mend = o.hash(k + 61.0, 23.0)

    def mended():
        reach = foot + 1.3 + 2.2 * o.fract(mend * 83.0) + 0.05 * mid.a
        new = o.smooth(0.90, 0.905, mend) * (1.0 - o.smooth(-0.03, 0.03, z - reach)) * side
        return [new * (1.0 - o.smooth(0.42, 0.45, o.abs(o.fract(u / pu) - 0.5) + 0.02 * thin[0]))]

    gain = gain * (1.0 - 0.13 * o.where(mend, 0.9, mended)[0])

    # joints between the forms: a dark line with a pale lip
    wu, wv = o.width(u), o.width(v)
    eu, ev = o.near(u, pu), o.near(v, pv)
    joint = o.max(o.line(eu, 0.0045, wu), o.line(ev, 0.0045, wv))
    joint = o.max(joint, 1.4 * o.line(o.near(u, 7.0 * pu), 0.009, wu)) * side * joints  # between two pours
    lip = o.line(o.abs(eu - 0.016), 0.008, wu) * side * joints
    gain = gain * (1.0 - 0.42 * joint) * (1.0 + 0.09 * lip)

    # tie holes
    tie = 0.5 * pv
    which = o.floor(2.0 * u / pu + 0.5) + 2.0 * o.floor(u / pu + 0.5)
    kind = o.hash(which + 21.0, o.floor(v / tie) + 13.0)
    du, dv = eu - 0.075, (o.fract(v / tie) - 0.5) * tie

    def ties():
        r = o.length(du, dv)
        plug = o.smooth(0.52, 0.53, kind)
        seen = (1.0 - o.smooth(0.88, 0.89, kind)) * side * holes
        hole, ring = o.line(r, 0.017, px) * seen, o.line(r, 0.034, px) * seen
        tail = o.line(o.abs(du + 0.02 * mid.a), 0.013, wu) * o.smooth(0.0, 0.03, 0.0 - dv)
        tail = tail * (1.0 - o.smooth(0.05, 0.55, 0.0 - dv)) * seen
        smear = 1.0 - o.smooth(0.05, 0.17, r + 0.05 * mid.b + 0.04 * thin[0])
        smear = smear * o.smooth(0.66, 0.67, kind) * seen
        soaked = 1.0 - o.smooth(0.05, 0.19, o.length(du, 0.6 * dv + 0.03) + 0.05 * mid.b + 0.03 * thin[0])
        soaked = soaked * (1.0 - plug) * holes * side
        shade = (
            (1.0 - hole * (0.72 - 0.60 * plug)) * (1.0 + ring * (0.16 * plug - 0.12)) * (1.0 - 0.15 * tail)
        )
        shade = shade * (1.0 + 0.16 * smear) * (1.0 - 0.20 * soaked)
        return shade - 1.0, hole * (0.012 - 0.011 * plug), tail * plug

    shade, hole, rusty = o.where(0.3 - o.abs(du), 0.0, ties)
    gain = gain * (1.0 + shade)

    # thin white lime runs that start at the top
    def drips():
        chance = o.hash(o.floor(u / 0.55) + 2.0, 77.0)
        at = (o.fract(u / 0.55) - 0.2 - 0.6 * o.fract(chance * 91.0)) * 0.55 + 0.012 * mid.b
        lime = o.line(o.abs(at), 0.006, wu) * (1.0 - o.smooth(0.62, 0.63, chance)) * side
        lime = lime * (1.0 - o.smooth(0.4, 1.0, below / (0.25 + 1.1 * o.fract(chance * 37.0))))
        return [lime * o.smooth(-0.6, 0.2, run.b + 0.5)]

    lime = o.where(1.35 - below, 0.0, drips)[0]

    # foot: a damp band with a wavy edge, and nests of stones without mortar between them
    rise = z - foot + 0.22 * big.b + 0.12 * mid.a
    low = (1.0 - o.smooth(0.22, 0.42, rise)) * side
    gain = gain * (1.0 - 0.24 * low)

    def fine():
        """Bug holes of two sizes, sand grain, honeycombing"""
        fade = 1.0 - o.smooth(0.003, 0.009, px)
        dot, small, grit = o.noise(P, (0.075,) * 3), o.noise(P, (0.021,) * 3), sand(o, P, px)
        many = o.smooth(-0.1, 0.9, mid.c + 0.3 * big.a)
        bug = (1.0 - o.smooth(0.04, 0.115, dot.dots + 0.05 * dot.a)) * o.smooth(-0.5, 0.1, dot.b + 0.4 * many)
        pore = (1.0 - o.smooth(0.07, 0.19, small.dots)) * o.smooth(0.0, 0.7, small.a + 0.9 * many - 0.35)
        nest = (1.0 - o.smooth(0.0, 0.35, z - foot)) * o.smooth(0.25, 0.6, mid.b + 0.3 * run.c)
        comb = o.smooth(0.25, 0.6, small.dots) * nest * side
        shade = 0.04 * grit + 0.05 * small.b + 0.03 * dot.c - 0.46 * bug - 0.30 * pore - 0.32 * comb
        height = 0.00016 * grit - 0.004 * bug - 0.0014 * pore - 0.004 * comb
        return shade * fade, height * fade

    shade, height = o.close(0.009, fine)
    gain = gain * (1.0 + shade)
    out = tint([gain] * 3, damp * 0.6, (1.0, 0.985, 0.95))
    out = tint(out, skin * 0.8, (1.0, 0.985, 0.94))
    out = tint(out, pour * 0.7, (1.0, 0.97, 0.90))
    out = tint(out, low * 0.5, (1.0, 0.96, 0.90))
    out = tint(out, lime, (1.5, 1.52, 1.55))
    out = tint(out, rusty, (1.0, 0.92, 0.82))
    groove = 0.0013 * joint * o.deep(0.0045, o.max(wu, wv)) + hole * o.deep(0.017, px)
    return *out, 0.0 - 0.06 * lime, height - groove


def cover(o, P, N, px, c):
    """Small castings, dusty or grit-coated plates: blotches, rain runs and grain, nothing drawn on them."""
    x, y, z = P
    runs, grit = c[4], c[5]
    side = 1.0 - o.smooth(0.5, 0.8, o.abs(N[2]))
    big, run = o.noise(P, (2.6,) * 3), o.noise((x, y, z), (0.28, 0.28, 3.2))
    gain = 1.0 + 0.07 * big.a + 0.05 * run.c
    gain = gain * (1.0 - 0.10 * o.smooth(0.1, 0.9, 0.8 * big.b + 0.4 * run.b))
    rain, pale = o.smooth(0.1, 0.9, run.a + 0.35 * big.c), o.smooth(0.2, 0.95, run.b - 0.2 * big.c)
    gain = gain * (1.0 - side * runs * rain) * (1.0 + 0.45 * side * runs * pale)

    def fine():
        fade = 1.0 - o.smooth(0.003, 0.012, px)
        small, sand = o.noise(P, (0.028,) * 3), o.noise(P, (0.0065,) * 3)
        pore = (1.0 - o.smooth(0.06, 0.18, small.dots)) * o.smooth(0.1, 0.8, small.a + 0.5 * big.c)
        shade = 0.05 * small.b + 0.04 * sand.a - 0.22 * pore * grit
        return shade * fade, (0.00018 * sand.a - 0.0009 * pore) * fade * grit

    shade, height = o.close(0.012, fine)
    gain = gain * (1.0 + shade)
    return gain, gain, gain, 0.05 * big.a, height


def ground(o, P, N, px, c):
    """Asphalt, sand, soil from close by: stones or grains, footprints and dust, cracks. Nothing from afar."""
    stone, depth, lumps, cracks = c[4:8]

    def middle():
        fade = 1.0 - o.smooth(0.05, 0.15, px)
        big, mid = o.noise(P, (2.2,) * 3), o.noise(P, (0.31,) * 3)
        split = o.line(o.abs(big.a + 0.15 * mid.a) * 1.1, 0.0035, px) * o.smooth(0.0, 0.5, big.b) * cracks
        shade = 0.06 * big.c + 0.07 * mid.a + 0.04 * mid.b - 0.45 * split
        return shade * fade, (lumps * (mid.a + 0.5 * mid.b) - 0.004 * split) * fade

    def fine():
        size = px / stone
        fade = 1.0 - o.smooth(0.2, 0.7, size)
        dot = o.noise(P, (stone,) * 3)
        top = 1.0 - o.smooth(0.12, 0.5, dot.dots)
        return (0.20 * (top - 0.45) + 0.16 * dot.a * top) * fade, depth * (top + 0.4 * dot.b) * fade

    shade, height = o.close(0.15, middle)
    shade2, height2 = o.close(0.02, fine)
    gain = (1.0 + shade) * (1.0 + shade2)
    return gain, gain, gain, 0.0 * shade, height + height2


KINDS = {SLAB: slab, WALL: wall, PLAIN: cover, LOOSE: ground}


def nodes(node, math_, position, normal, settings):
    """The formula as Blender nodes: (three gains, roughness, height), each a socket"""
    px = math_("MULTIPLY", node("CameraData").node.outputs["View Distance"], 0.0008)
    o = Nodes(node, math_, None)
    o.px = Val(o, px)
    P, N = ([Val(o, a) for a in node("SeparateXYZ", v).node.outputs] for v in (position, normal))
    return [o.raw(v) for v in KINDS[settings[0]](o, P, N, o.px, settings)]


HEAD = """void {}(vec3 P, vec3 N, float px, vec2 m, vec4 a, vec4 b,
    out vec3 gain, out float rough, out float height) {{"""


def glsl():
    """The same formulas as GLSL functions; index.html has grain(), the noise they use"""
    out = []
    for f in KINDS.values():
        o = Glsl()
        P, N = ([Val(o, f"{v}.{a}") for a in "xyz"] for v in "PN")
        c = [Val(o, f"{v}.{a}") for v, a in zip("mmaaaabbbb", "xyxyzwxyzw")]
        r, g, b, rough, height = map(o.raw, f(o, P, N, Val(o, "px"), c))
        out += [HEAD.format(f.__name__), *o.lines]
        out += [f"gain = vec3({r}, {g}, {b}); rough = {rough}; height = {height};", "}"]
    return "\n".join(out)
