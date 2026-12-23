"""Surface properties for every named material: the one place to tune how things look.

Base colours stay in kit.COL. SURF adds how a surface reflects light and how it varies. No textures or UVs:
variation is noise at the world position in metres, plus a random `tone` per part (one kit.add call: a panel).
  - Blender: build() makes a Principled BSDF with the noise nodes.
  - Web viewer: glTF carries colour, metal, roughness, tone; export_web3.py puts web() in w3.json for it.
Both evaluate the same formula with different noise functions: the same statistics, not the same blotches.
    n     = noise, -1..1, largest blotch `size` metres
    stain = 0..1, vertical run-off marks, none on level faces
    t, u  = -1..1, two random values per part
    ring  = -1..1, random per steel ring of the booster
    colour    = base (1 + vary n) (1 - streak stain) (1 + part[0] t)
                (1 + part[1] u (1, 0, -1)) (1 + ring_vary ring)
    roughness = rough + rough_vary (n + ring)
Cast concrete has more to it: concrete.py replaces n and stain by its own formula, which both programs share.
The surface numbers are guesses, compared by eye with the video."""

import bpy

import concrete
from concrete import LOOSE, SLAB, WALL, cast, loose, plain


def surf(
    rough,
    size=4.0,
    vary=(0.05, 0.05, 0.05),
    rough_vary=0.05,
    metal=0.0,
    streak=0.0,
    part=(0.04, 0.0),
    ring_vary=0.0,
    cast=None,
):
    return dict(locals())


FORM = (1.343, 4.88)  # width and height of the big wall forms, metres

SURF = {
    # booster skin: bare steel. The video shows it frosted up to z = 60; left off on purpose
    "stainless": surf(
        0.42, 2.5, (0.04, 0.04, 0.04), 0.05, metal=1.0, streak=0.06, part=(0, 0), ring_vary=0.05
    ),
    # cold pipes and pumps of rackfield.py
    "frost": surf(0.75, 3, (0.05, 0.04, 0.03), 0.08, streak=0.06, part=(0, 0), ring_vary=0.02),
    # weathered galvanised sheet and sections: too dull to treat as bare metal
    "steel": surf(0.55, 3, (0.07, 0.07, 0.08), 0.08, streak=0.14, part=(0.17, 0.06)),
    # aluminium cladding on insulated pipe: rolled sheet, dulled by salt; bare stainless pipe gone brown
    "alu": surf(0.38, 2, (0.06, 0.06, 0.07), 0.10, metal=0.6, streak=0.10, part=(0.08, 0.03)),
    "taupe": surf(0.50, 3, (0.10, 0.09, 0.08), 0.10, metal=0.25, streak=0.16, part=(0.08, 0.04)),
    "taupeG": surf(0.50, 3, (0.10, 0.09, 0.08), 0.10, metal=0.25, streak=0.16, part=(0.08, 0.04)),
    "taupeB": surf(0.50, 3, (0.10, 0.09, 0.08), 0.10, metal=0.25, streak=0.16, part=(0.08, 0.04)),
    "grey": surf(0.55, 3, (0.07, 0.07, 0.08), 0.08, streak=0.14, part=(0.17, 0.06)),
    # paint
    "steelD": surf(0.55, 3, (0.14, 0.12, 0.10), 0.10, streak=0.12),
    "white": surf(0.45, 4, (0.03, 0.04, 0.06), 0.08, streak=0.08),
    "roof": surf(0.50, 5, (0.08, 0.08, 0.08), 0.10, streak=0.08),
    "dark": surf(0.50, 3, (0.15, 0.14, 0.12), 0.10, streak=0.05),
    "black": surf(0.55, 3, (0.18, 0.16, 0.14), 0.10),
    # Raptor 3, compared by eye with SpaceX's photos: satin coating, and bare metal tinted by heat
    "engine": surf(0.42, 0.5, (0.08, 0.08, 0.08), 0.05, metal=0.35, part=(0.05, 0.0)),
    "inconel": surf(0.45, 0.3, (0.18, 0.2, 0.2), 0.10, metal=0.6, part=(0.12, 0.05)),
    "pipeB": surf(0.60, 3, (0.12, 0.10, 0.08), 0.10, streak=0.10),
    "red": surf(0.40, 3, (0.08, 0.10, 0.10), 0.08),
    "yellow": surf(0.45, 3, (0.08, 0.08, 0.08), 0.08),
    "blue": surf(0.45, 3, (0.08, 0.08, 0.08), 0.08),
    "rust": surf(0.90, 1.2, (0.30, 0.20, 0.12), 0.05, streak=0.15),
    # concrete and paving
    "conc": surf(0.90, part=(0.13, 0.03), cast=plain()),
    # the farm's blast wall: concrete, grey steel plates, and a stained band painted by vertex tones
    "wallC": surf(0.90, part=(0.05, 0.008), cast=cast(WALL, 0, FORM, (0.207, 2.47), 2.0, 9.7, joints=0)),
    "wallPlate": surf(0.60, 3, (0.04, 0.04, 0.05), 0.08, streak=0.05, part=(0.07, 0.008)),
    "wallBand": surf(0.88, 1.2, (0.09, 0.09, 0.09), 0.05, streak=0.10, part=(0.30, 0.0)),
    "tan": surf(0.90, part=(0.13, 0.03), cast=plain()),
    "concD": surf(0.92, part=(0.08, 0.03), cast=plain(0.20)),
    "concL": surf(0.88, part=(0.10, 0.04), cast=plain(0.20)),
    # slabs of Pad 2, the pump farm and Pad 1: the same concrete, joints along the trench or the pumps
    "pad": surf(0.92, part=(0, 0), cast=cast(SLAB, -9.25, shift=(1.5, -13.2))),
    "padF": surf(0.92, part=(0, 0), cast=cast(SLAB, 11.9)),
    "padN": surf(0.92, part=(0, 0), cast=cast(SLAB, -12.0)),
    # cast walls: the pump farm's blast wall, the basin at the front corner, the kerb round Pad 2
    "wallF": surf(0.90, part=(0.05, 0.008), cast=cast(WALL, 0, FORM, top=8.3)),
    "wallB": surf(0.90, part=(0.05, 0.008), cast=cast(WALL, 0, (1.2, 3.8), (0, -1.45), -0.6, 0.05)),
    "wallP": surf(0.90, part=(0.08, 0.02), cast=cast(WALL, 0, (3.0, 8.0), top=3.6, joints=0, holes=0)),
    "freshC": surf(0.88, part=(0.06, 0.01), cast=cast(WALL, -12, FORM, foot=-20, top=1.0)),
    "wallK": surf(0.80, part=(0.12, 0.0), cast=cast(WALL, 0, (3.0, 8.0), top=4.3, joints=0, holes=0)),
    "kerbC": surf(0.90, part=(0.06, 0.008), cast=cast(WALL, 0, (1.22, 4.0), (0, -1.4), -1.2, 0.27)),
    "slabT": surf(0.90, 4, (0.14, 0.14, 0.14), 0.05, part=(0.72, -0.06), cast=cast(SLAB, 11.9, joints=0)),
    "slabRust": surf(0.93, 2.5, (0.20, 0.22, 0.24), 0.05, part=(0.30, 0.05), cast=cast(SLAB, 11.9, joints=0)),
    "asphalt": surf(0.90, 12, (0.14, 0.13, 0.12), 0.06, part=(0, 0), cast=loose(0.011, 0.0011, 0.002, 1)),
    # flame trench. The wall sheet of mount.py sets its own tone per vertex: 0.5 is clean plate, 0 is soot
    "trenchW": surf(0.60, part=(0.9, 0.0), cast=plain(0.26, 0.5)),
    "pipeU": surf(0.55, 2, (0.10, 0.11, 0.13), 0.10, streak=0.10, part=(0.12, 0.03)),
    "pipeL": surf(0.70, 2, (0.14, 0.15, 0.16), 0.08, streak=0.10, part=(0.12, 0.04)),
    "dusty": surf(0.88, 3, (0.12, 0.13, 0.14), 0.05, streak=0.12, part=(0.10, 0.03), cast=plain(0.14)),
    # ground and water
    "soil": surf(0.95, 35, (0.28, 0.25, 0.20), 0.03, part=(0, 0), cast=loose(0.03, 0.003, 0.012)),
    "sand": surf(0.95, 25, (0.12, 0.12, 0.12), 0.03, part=(0, 0), cast=loose(0.012, 0.0007, 0.010)),
    "beach": surf(0.93, 25, (0.10, 0.10, 0.10), 0.05, part=(0, 0), cast=loose(0.012, 0.0006, 0.010)),
    "grass": surf(0.95, 12, (0.30, 0.20, 0.12), 0.03, part=(0, 0)),
    "water": surf(0.10, 20, (0.10, 0.10, 0.10), 0.05, part=(0, 0)),
    "sea": surf(0.25, 150, (0.12, 0.12, 0.10), 0.08, part=(0, 0)),
    "foam": surf(0.80, 5, part=(0, 0)),
    "mud": surf(0.60, 45, (0.25, 0.25, 0.25), 0.28, part=(0, 0)),
    "pond": surf(0.24, 20, (0.10, 0.10, 0.10), 0.05, part=(0, 0)),
    "scrub": surf(0.95, 12, (0.30, 0.22, 0.14), 0.03, part=(0, 0)),
    # shore and flats round the production site
    "shoreGrass": surf(0.95, 9, (0.30, 0.22, 0.20), 0.03, part=(0, 0)),
    "shoreSand": surf(0.93, 14, (0.12, 0.12, 0.12), 0.05, part=(0, 0)),
    "lagoon": surf(0.24, 60, (0.10, 0.10, 0.10), 0.06, part=(0, 0)),
    "flat": surf(0.90, 45, (0.20, 0.20, 0.20), 0.10, part=(0, 0)),
    "flatWet": surf(0.45, 30, (0.15, 0.15, 0.15), 0.15, part=(0, 0)),
    "fill": surf(0.95, 25, (0.12, 0.12, 0.12), 0.03, part=(0, 0), cast=loose(0.02, 0.0018, 0.008)),
    # planting and paving in front of the Starfactory
    "frAsphalt": surf(0.90, 12, (0.12, 0.12, 0.11), 0.06, part=(0, 0)),
    "frBed": surf(0.95, 2, (0.25, 0.22, 0.18), 0.03, part=(0, 0)),
    "frShrub": surf(0.90, 0.8, (0.28, 0.24, 0.20), 0.05, part=(0.22, 0.05)),
    "frGrassy": surf(0.90, 0.8, (0.25, 0.22, 0.18), 0.05, part=(0.22, 0.05)),
    "frFrond": surf(0.70, 0.8, (0.18, 0.16, 0.14), 0.08, part=(0.20, 0.05)),
    # polished aluminium of the village's travel trailers
    "vAlu": surf(0.36, 2, (0.03, 0.03, 0.03), 0.06, metal=0.55, part=(0.04, 0.0)),
    "glass": surf(0.06, 5, (0, 0, 0), 0.02),
}
SURF.update({f"flat{i}": SURF["flat"] for i in range(1, 6)})  # shades between the mudflat and the soil
DEFAULT = surf(0.75)  # a colour added to kit.COL works before it is described here

STREAK = (0.9, 0.9, 14.0)  # size of a run-off mark in x, y, z, metres
RINGS = {"z0": 15.4, "pitch": 1.83}  # the booster's weld seams in booster.py
# Daylight for the viewer and look.py; surfaces are tuned under it. Sun direction: measured from tank shadows.
# Sky colours up to 12 deg: averages of clear sky in video frame 1. Zenith, strength, fill, ground: guesses.
LIGHT = {
    "az": -112.3,
    "el": 23.2,
    "color": (1, 0.93, 0.82),
    "strength": 4.4,
    # (sine of the elevation, linear colour)
    "sky": (
        (0.0, (0.29, 0.48, 0.66)),
        (0.148, (0.12, 0.43, 0.74)),
        (0.208, (0.06, 0.31, 0.67)),
        (1.0, (0.03, 0.14, 0.42)),
    ),
    "ground": (0.16, 0.14, 0.12),  # what reflections see below the horizon
    "fill": 0.5,  # sky and ground as a light source and in reflections, against their visible brightness
}
TONE = "_tone"  # vertex attribute, 0..1; glTF only exports custom attributes that start with an underscore


def linear(rgb):
    """kit.COL value -> linear base colour"""
    return [c**1.9 * 0.95 for c in rgb]


def web(names):
    """What the viewer's shader needs and glTF cannot carry."""
    keys = ("size", "vary", "rough_vary", "streak", "part", "ring_vary", "cast")
    return {
        "surfaces": {n: {k: SURF.get(n, DEFAULT)[k] for k in keys} for n in names},
        "streak": STREAK,
        "rings": RINGS,
        "concrete": concrete.glsl(),
    }


def nodes(nt):
    """Shorthands to write a node tree as formulas: node(kind, inputs...), math(operation, inputs...)"""

    def node(kind, *inputs, **props):
        """Add a node; each input is a constant or another node's output. Returns its first output."""
        n = nt.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(n, k, v)
        for socket, v in zip(n.inputs, inputs):
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, socket)
            elif v is not None:
                socket.default_value = v
        return n.outputs[0]

    def math(op, *inputs, clamp=False):
        return node("Math", *inputs, operation=op, use_clamp=clamp)

    return node, math


def build(name, col):
    """The Blender material `name`, made on first use. col: kit.COL"""
    ma = bpy.data.materials.get(name)
    if ma:
        return ma
    s = SURF.get(name, DEFAULT)
    base = linear(col[name])
    ma = bpy.data.materials.new(name)
    ma.diffuse_color = (*col[name], 1)
    ma.use_nodes = True
    nt = ma.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base, 1)
    bsdf.inputs["Metallic"].default_value = s["metal"]
    bsdf.inputs["Roughness"].default_value = s["rough"]
    node, math = nodes(nt)

    def noise(size, detail):
        """fractal noise stretched to about -1..1; size in metres per axis"""
        p = node("VectorMath", pos, size, operation="DIVIDE")
        f = node("TexNoise", p, None, 1.0, detail, 0.5, 2.0)
        return node("Clamp", math("MULTIPLY_ADD", f, 4.0, -2.0), -1.0, 1.0)

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geo.outputs["Position"]
    x, y, z = node("SeparateXYZ", pos).node.outputs
    gains = []
    loose_ground = s["cast"] and s["cast"][0] == LOOSE
    if not s["cast"] or loose_ground:
        n = rough_n = noise([s["size"]] * 3, 3.0)
        colour = node("VectorMath", s["vary"], n, (1, 1, 1), operation="MULTIPLY_ADD")
        rough = math("MULTIPLY_ADD", n, s["rough_vary"], s["rough"], clamp=True)
    if s["cast"]:
        *rgb, rough_n, height = concrete.nodes(node, math, pos, geo.outputs["Normal"], s["cast"])
        rgb = node("CombineXYZ", *rgb)
        if loose_ground:
            gains.append(rgb)
        else:
            colour, rough = rgb, math("ADD", rough_n, s["rough"], clamp=True)
        bump = node("Bump", 1.0, 1.0)
        nt.links.new(height, bump.node.inputs["Height"])
        nt.links.new(bump, bsdf.inputs["Normal"])
    if s["streak"]:
        up = node("SeparateXYZ", geo.outputs["Normal"]).node.outputs["Z"]
        stain = node("MapRange", noise(STREAK, 1.0), 0.15, 0.7, 0.0, 1.0, interpolation_type="SMOOTHSTEP")
        stain = math("MULTIPLY", stain, math("SUBTRACT", 1.0, math("ABSOLUTE", up)))
        gains.append(math("MULTIPLY_ADD", stain, -s["streak"], 1.0))
    if s["ring_vary"]:
        i = math("FLOOR", math("DIVIDE", math("SUBTRACT", z, RINGS["z0"]), RINGS["pitch"]))
        rnd = node("TexWhiteNoise", None, i, noise_dimensions="1D")
        ring = math("MULTIPLY_ADD", rnd, 2.0, -1.0)
        gains.append(math("MULTIPLY_ADD", ring, s["ring_vary"], 1.0))
        rough_n = math("ADD", n, ring)
    if any(s["part"]):
        tone = node("Attribute", attribute_name=TONE).node.outputs[2]
        warm = math("MULTIPLY_ADD", math("FRACT", math("MULTIPLY", tone, 37.0)), 2.0, -1.0)
        k0, k1 = s["part"]
        gains.append(math("MULTIPLY_ADD", tone, 2 * k0, 1.0 - k0))
        gains.append(node("VectorMath", (k1, 0, -k1), warm, (1, 1, 1), operation="MULTIPLY_ADD"))
    if s["ring_vary"]:
        rough = math("MULTIPLY_ADD", rough_n, s["rough_vary"], s["rough"], clamp=True)
    for g in [base, *gains]:
        colour = node("VectorMath", colour, g, operation="MULTIPLY")
    nt.links.new(colour, bsdf.inputs["Base Color"])
    nt.links.new(rough, bsdf.inputs["Roughness"])
    return ma


def flatten(ma):
    """Drop the noise but keep base colour or image, metal, roughness: glTF cannot hold procedural nodes."""
    for link in list(ma.node_tree.links):
        if link.to_node.type == "BSDF_PRINCIPLED" and link.from_node.type != "TEX_IMAGE":
            ma.node_tree.links.remove(link)
