"""Inside of the Pad 2 tower: floors, stairs, lift and the entrance in the base. Drawn by tower.py.

Where it comes from (no picture shows all of it at once, so places are good to about 0.5 to 1 m):
- Stairs just inside the east face, all flights rising to the south at about 41 deg, with a 5 m half landing
  that leads back to the next flight: seen from the west in SpaceX's "Critical Path" (July 2026) at 24:54 and
  from the east in RGV Aerial's flyover of 25 November 2026 (16:00). Their y' is measured in the first,
  scaled by the posts and braces of both faces; the two flights of a storey differ there by about 1 m, and the
  second picture has them about 1 m further north, so this is a middle.
- Open treads of grating between plate stringers, pipe handrails: the same episode at 24:51.
- Lift: a rack-and-pinion hoist on the lattice mast, its cab with mesh on the long side and double doors of
  pierced plate at the ends (11:12 and 25:31). That it runs south of the mast is read from those stills.
- Ground floor open to the west, with two double doors under the railed first floor: 11:30.
- Floors of grating, mesh round the shaft: 26:08.
Guesses: the plan of the floors away from the stairs, everything inside the base above its ground floor, and
the last flight, which is led to the railed hatch that aerial photos show in the top platform.
"""

import numpy as np

from kit import V

# plan, in the tower's frame
SX0, SX1 = 2.2, 3.1  # flights
SY0, SY1 = 3.1, 6.2  # their upper (south) and lower (north) ends
LX1, LY0, LY1 = 4.75, 2.2, 7.3  # half landing: east, south and north edges
SHAFT = (-1.95, 2.6, 1.95, 5.65)  # x0, y0, x1, y1 of the lift shaft
STAIR_HOLE = (SX0 - 0.05, SY0, SX1 + 0.1, SY1)
STAIRWELL = (SX0 - 0.05, LY0, LX1, LY1)  # hole in the roof of the base for flights and landing
FIRST = 5.4  # first floor of the base
HATCH = (2.3, 9.0, 4.6, 10.0)  # in the top platform
WEST_WALL = (-6.7, -6.4)  # x' of the inner wall with the entrance
DOORS = ((6.1, 7.9, True), (8.4, 10.2, False))  # y' from, to, standing open
DOOR_H, HEAD_H = 2.35, 3.2
UP = V(0, 0, 1)


def clip(poly, axis, value, sign):
    """The part of a convex polygon where sign * (p[axis] - value) >= 0"""
    out = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        dp, dq = sign * (p[axis] - value), sign * (q[axis] - value)
        if dp >= 0:
            out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


def plate(K, poly, holes, z0, z1):
    """A flat plate over a convex plan with rectangular holes (x0, y0, x1, y1)"""

    def piece(q):
        if len(q) > 2:
            K.prism(q, z0, z1)

    cuts = sorted({x for h in holes for x in (h[0], h[2])})
    for x0, x1 in zip([-99, *cuts], [*cuts, 99]):
        band = clip(clip(list(poly), 0, x0, 1), 0, x1, -1)
        if len(band) < 3:
            continue
        low = -99
        for h in sorted((h for h in holes if h[0] <= x0 and h[2] >= x1), key=lambda h: h[1]):
            piece(clip(clip(band, 1, low, 1), 1, h[1], -1))
            low = h[3]
        piece(clip(band, 1, low, 1))


def pipe_rail(K, pts, h=1.07, r=0.024):
    """Handrail of round pipe: two rails, a post about every 1.4 m, toe board"""
    P = [V(*p) for p in pts]
    for a, b in zip(P, P[1:]):
        for f in (0.52, 1):
            K.tube(a + UP * h * f, b + UP * h * f, r, 6)
        K.beam(a + UP * 0.06, b + UP * 0.06, 0.012, 0.12)
        n = max(1, round(np.linalg.norm(b - a) / 1.4))
        for i in range(n + 1):
            p = a + (b - a) * i / n
            K.tube(p, p + UP * h, r, 6)


def flight(K, a, b, w=0.9):
    """One flight from a up to b: plate stringers, open treads with a nosing, pipe handrails"""
    a, b = V(*a), V(*b)
    d = V(b[0] - a[0], b[1] - a[1], 0)
    d /= np.linalg.norm(d)
    side = V(-d[1], d[0], 0) * w / 2
    n = round((b[2] - a[2]) / 0.207)
    going = np.linalg.norm((b - a)[:2]) / n
    K.mat("steel")
    for s in (-side, side):
        K.beam(a + s, b + s, 0.02, 0.27)
        for h in (0.55, 1.0):
            K.tube(a + s + UP * h, b + s + UP * h, 0.024, 6)
        for t in (0.03, 0.36, 0.69, 0.97):
            p = a + (b - a) * t + s
            K.tube(p, p + UP * 1.0, 0.024, 6)
    for i in range(1, n):
        p = a + d * going * (i - 0.5) + UP * (b[2] - a[2]) * i / n
        K.mat("steelD").beam(p - side - UP * 0.02, p + side - UP * 0.02, 0.27, 0.035)
        K.mat("steel").beam(p - side - d * 0.13 - UP * 0.02, p + side - d * 0.13 - UP * 0.02, 0.02, 0.045)


def mesh(K, a, b, z0, z1, step=0.3):
    """Screen of square mesh in a frame between plan points a and b. The real mesh is about 5 cm."""
    a, b = V(*a, 0), V(*b, 0)
    K.mat("steel")
    for p in (a, b):
        K.beam(p + UP * z0, p + UP * z1, 0.06)
    for z in (z0 + 0.03, z1 - 0.03):
        K.beam(a + UP * z, b + UP * z, 0.05)
    K.mat("steelD")
    n = round(np.linalg.norm(b - a) / step)
    for i in range(1, n):
        p = a + (b - a) * i / n
        K.beam(p + UP * z0, p + UP * z1, 0.014)
    m = round((z1 - z0) / step)
    for i in range(1, m):
        z = z0 + (z1 - z0) * i / m
        K.beam(a + UP * z, b + UP * z, 0.014)


def lift_guard(K, z, h=2.2, gate=True):
    """Mesh round the shaft on one floor; the gate is on the west side"""
    x0, y0, x1, y1 = SHAFT
    mesh(K, (x0, y0), (x1, y0), z, z + h)
    mesh(K, (x1, y0), (x1, y1), z, z + h)
    mesh(K, (x1, y1), (x0, y1), z, z + h)
    mesh(K, (x0, y1), (x0, 4.5), z, z + h)
    if gate:
        mesh(K, (x0, 4.5), (x0, y0), z, z + h)


def half_landing(K, z, north=LY1):
    """Landing between two flights: from the head of one, round its east side, to the foot of the next.
    north: how far the east strip reaches"""
    K.mat("steelD")
    K.box((SX1 + 0.1, LY0, z - 0.05), (LX1, north, z))
    K.box((SX0 - 0.05, LY0, z - 0.05), (SX1 + 0.1, SY0, z))
    K.box((SX0 - 0.05, SY1, z - 0.05), (SX1 + 0.1, LY1, z))
    K.mat("steel")
    K.beam((LX1, LY0, z - 0.13), (LX1, north, z - 0.13), 0.06, 0.24)
    for y in (LY0, SY0, SY1, LY1):
        K.beam((SX0 - 0.05, y, z - 0.13), (LX1, y, z - 0.13), 0.06, 0.16)
    west, inner = SX0 - 0.05, SX1 + 0.1
    pipe_rail(K, [(west, SY0, z), (west, LY0, z), (LX1, LY0, z), (LX1, LY1, z)])
    if north == LY1:
        pipe_rail(K, [(LX1, LY1, z), (west, LY1, z), (west, SY1, z)])
    else:
        pipe_rail(K, [(inner, LY1, z), (west, LY1, z), (west, SY1, z)])
    pipe_rail(K, [(inner, SY0, z), (inner, SY1, z)])


def storey(K, z0, z1):
    """Two flights and the landing between them"""
    mid, x = (z0 + z1) / 2, (SX0 + SX1) / 2
    flight(K, (x, SY1, z0), (x, SY0, mid))
    flight(K, (x, SY1, mid), (x, SY0, z1))
    half_landing(K, mid)
    K.mat("steel")
    for y in (LY0 + 0.7, LY1 - 0.7):
        K.beam((LX1, y, z0), (LX1, y, z1 - 0.1), 0.1)


def stair_guard(K, z):
    """Handrails along both long sides of the hole for the stairs"""
    for x in (STAIR_HOLE[0], STAIR_HOLE[2]):
        pipe_rail(K, [(x, SY0, z), (x, SY1, z)])


def lamps(K, z, drop):
    """Two strip lamps with their tops at height z, on rods from the floor plate that is `drop` above them"""
    for x, y in ((-3.2, 4.0), (0.4, 9.6)):
        K.mat("steelD").box((x - 0.65, y - 0.09, z - 0.08), (x + 0.65, y + 0.09, z))
        for s in (-0.5, 0.5):
            K.tube((x + s, y, z - 0.01), (x + s, y, z + drop), 0.008, 6)
            K.box((x + s - 0.05, y - 0.03, z + drop - 0.008), (x + s + 0.05, y + 0.03, z + drop))
        K.mat("white").box((x - 0.6, y - 0.05, z - 0.11), (x + 0.6, y + 0.05, z - 0.08))


def tower_floor(K, z, shaft=True, stairs=True):
    """Grating floor on beams that keep clear of the shaft and the stairs"""
    x0, x1, y0, y1 = -5.75, 5.02, 0.9, 11.8
    holes = [SHAFT] * shaft + [STAIR_HOLE] * stairs
    K.mat("steelD")
    plate(K, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], holes, z - 0.08, z)
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        K.beam((*a, z + 0.08), (*b, z + 0.08), 0.02, 0.16)
    for a, b in (
        ((x0, 2.42), (x1, 2.42)),
        ((x0, 8.62), (x1, 8.62)),
        ((x0, 5.82), (2.05, 5.82)),
        ((2.05, 2.42), (2.05, 8.62)),
        ((-2.1, 2.42), (-2.1, 8.62)),
    ):
        K.ibeam((*a, z - 0.29), (*b, z - 0.29), 0.2, 0.4)
    if shaft:
        lift_guard(K, z)
    stair_guard(K, z)
    lamps(K, z - 0.5, 0.42)


def cab(K):
    """The lift at the ground floor with its west doors open"""
    x0, x1, y0, y1, h = -1.6, 1.6, 2.95, 4.45, 2.45
    K.mat("dark").box((x0, y0, 0), (x1, y1, 0.08))
    K.box((x0, y0, h - 0.08), (x1, y1, h))
    for x in (x0, x1):
        for y in (y0, y1):
            K.beam((x, y, 0), (x, y, h), 0.08)
    K.mat("steelD").box((x0, y1 - 0.02, 0.08), (x1, y1 + 0.02, h - 0.08))  # wall on the mast's side
    K.mat("dark").box((-0.7, y1 - 0.25, 1.95), (0.7, y1 - 0.02, h - 0.1))  # drive
    K.mat("black").beam((x0, y0, 1.1), (x1, y0, 1.1), 0.05)
    mesh(K, (x0, y0), (x1, y0), 0.08, h - 0.08, 0.2)
    pierced(K, (x1, y0), (x1, y1), 0.08, 2.1)
    for y, s in ((y0, 1), (y1, -1)):  # west doors, swung out along the shaft
        pierced(K, (x0, y), (x0 - 0.72, y - 0.08 * s), 0.08, 2.1)
    K.mat("white")
    for x in (-0.12, 0.12):
        K.beam((x, y0 + 0.3, h - 0.1), (x, y1 - 0.35, h - 0.1), 0.04, 0.03)


def pierced(K, a, b, z0, z1):
    """Door leaf of black plate, its slots in alternating blocks of upright and level ones"""
    a, b = V(*a, 0), V(*b, 0)
    w = np.linalg.norm(b - a)
    d = (b - a) / w
    n = V(-d[1], d[0], 0)
    K.mat("black").beam(a + UP * (z0 + z1) / 2, b + UP * (z0 + z1) / 2, 0.03, z1 - z0)
    K.mat("steel")
    nx, nz, s = max(1, int((w - 0.1) / 0.2)), 5, 0.2
    for side in (-1, 1):
        for i in range(nx):
            for j in range(nz):
                c = a + d * (w / 2 + (i - (nx - 1) / 2) * s) + UP * (z0 + 1.0 + j * s) + n * side * 0.017
                for o in (-0.055, 0, 0.055):
                    if (i + j) % 2:
                        K.beam(c + UP * o - d * 0.07, c + UP * o + d * 0.07, 0.006, 0.02)
                    else:
                        K.beam(c + d * o - UP * 0.07, c + d * o + UP * 0.07, 0.02, 0.006, up=n)


def entrance(K, top):
    """Inner west wall of the base with its doors: two double doors on the ground floor, an opening above"""
    x0, x1 = WEST_WALL
    y0, y1 = DOORS[0][0] - 0.1, DOORS[-1][1] + 0.1
    K.mat("concD")
    K.box((x0, 0.2, 0), (x1, y0, top))
    K.box((x0, y1, 0), (x1, 12.3, top))
    K.box((x0, y0, HEAD_H), (x1, y1, FIRST))
    K.box((x0, y0, 8.0), (x1, y1, top))
    K.box((x0, 8.6, FIRST), (x1, y1, 8.0))
    x = (x0 + x1) / 2
    K.mat("grey").box((x - 0.04, y0, DOOR_H + 0.08), (x + 0.04, y1, HEAD_H))
    K.mat("steelD")
    K.beam((x, y0, DOOR_H + 0.04), (x, y1, DOOR_H + 0.04), 0.14, 0.08)
    K.beam((x, y0, HEAD_H - 0.04), (x, y1, HEAD_H - 0.04), 0.14, 0.08)
    for a, b, _ in DOORS:
        for y in (a - 0.05, b + 0.05):
            K.beam((x, y, 0), (x, y, HEAD_H), 0.1)
    K.mat("steel").box((x - 0.05, DOORS[0][1] + 0.1, 0), (x + 0.05, DOORS[1][0] - 0.1, DOOR_H))
    for a, b, is_open in DOORS:
        w = (b - a) / 2 - 0.01
        for hinge, s in ((a, 1), (b, -1)):
            if is_open:  # swung out, flat against the wall's outside
                p, q, n = V(x0 - 0.04, hinge, 0), V(x0 - 0.04 - w, hinge - 0.25 * s, 0), V(0, 1, 0)
            else:
                p, q, n = V(x, hinge, 0), V(x, hinge + w * s, 0), V(1, 0, 0)
            K.mat("steel").beam(
                p + UP * (DOOR_H / 2 + 0.02), q + UP * (DOOR_H / 2 + 0.02), 0.05, DOOR_H - 0.06
            )
            K.mat("dark")
            for i in range(9):  # louvres
                z = 1.25 + 0.09 * i
                for o in (-0.028, 0.028):
                    K.beam(
                        p + (q - p) * 0.2 + n * o + UP * z, p + (q - p) * 0.8 + n * o + UP * z, 0.006, 0.035
                    )
            h = p + (q - p) * 0.9 + UP * 1.05
            K.mat("steelD").beam(h - n * 0.07 - UP * 0.12, h - n * 0.07 + UP * 0.12, 0.03)
    # guard in the opening of the first floor, which leads out to the gallery
    K.mat("steelD")
    for y in (y0, 8.6):
        K.beam((x, y, FIRST), (x, y, 8.0), 0.34, 0.08)


def base_inside(K, top, first_tower_floor):
    """Rooms of the base under the tower: columns, first floor, stairs up to the tower's lowest floor"""
    entrance(K, top - 0.25)
    K.mat("postgrey")
    for x0, y0, x1, y1 in (
        (-6.0, -0.3, -4.6, 1.1),
        (4.4, -0.5, 5.6, 1.1),
        (4.6, 10.7, 6.1, 11.9),
        (-6.1, 10.4, -4.6, 11.8),
    ):
        K.box((x0, y0, 0), (x1, y1, top - 0.25))
    K.mat("concD")
    plan = [(-7.0, -0.8), (4.6, -0.8), (6.4, 1.0), (6.4, 12.0), (-7.0, 12.0)]
    plate(K, plan, [SHAFT, STAIR_HOLE], FIRST - 0.25, FIRST)
    stair_guard(K, FIRST)
    lift_guard(K, FIRST)
    lift_guard(K, 0, 2.6, gate=False)
    cab(K)
    lamps(K, FIRST - 0.25, 0.17)
    lamps(K, top - 0.25, 0.17)
    # ground to first floor, then three flights of the same rise with a landing after each
    storey(K, 0, FIRST)
    rise, x = (first_tower_floor - FIRST) / 3, (SX0 + SX1) / 2
    for i in range(3):
        z = FIRST + rise * i
        flight(K, (x, SY1, z), (x, SY0, z + rise))
        if i:
            half_landing(K, z)
    K.mat("steel")
    for y in (LY0 + 0.7, LY1 - 0.7):
        K.beam((LX1, y, FIRST), (LX1, y, first_tower_floor - 0.1), 0.1)


def way_up_to_the_deck(K, z, deck):
    """From the highest floor to the top platform: a flight, a landing, a steep flight through the hatch"""
    mid, x = (z + deck) / 2, (SX0 + SX1) / 2
    y = (HATCH[1] + HATCH[3]) / 2
    flight(K, (x, SY1, z), (x, SY0, mid))
    half_landing(K, mid, north=HATCH[1])
    K.mat("steelD").box((4.3, HATCH[1], mid - 0.05), (5.05, HATCH[3] + 0.05, mid))
    K.mat("steel").beam((4.3, HATCH[1], mid - 0.13), (4.3, HATCH[3] + 0.05, mid - 0.13), 0.06, 0.16)
    pipe_rail(K, [(LX1, LY1, mid), (5.05, HATCH[1], mid), (5.05, HATCH[3] + 0.05, mid), (4.3, 10.05, mid)])
    flight(K, (4.3, y, mid), (HATCH[0], y, deck), 0.86)
    K.mat("steel")
    for q in ((LX1, LY0 + 0.7), (LX1, LY1 - 0.7), (5.05, HATCH[3] + 0.05)):
        K.beam((*q, z), (*q, deck - 0.15), 0.1)


def interior(K, lev, top, deck):
    """lev: heights of the bracing levels; top: roof of the base; deck: top platform"""
    floors = [z + 0.33 for z in lev[:24]]
    base_inside(K, top, floors[0])
    for k, z in enumerate(floors):
        last = k == len(floors) - 1
        tower_floor(K, z, shaft=not last)
        if not last:
            storey(K, z, floors[k + 1])
    way_up_to_the_deck(K, floors[-1], deck)
