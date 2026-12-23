"""Pad 1 tower under construction. Steelwork, roof and winch house: 7 December 2026; the rest: October.
Its launch mount is unfinished and not modelled.

Local frame: origin = middle of the south face, x' along that face, y' into the tower, turned -12 deg.
The catch arms face the +x'/+y' corner, where the old launch mount stood.
Measured from photos: see the pull request that added this file. Marked "guess" below = not measured."""

import numpy as np

from kit import Kit, V, unit

ORIGIN, YAW = (324.4, 66.1, 0.3), -12.0  # on the yard of pad1.py, parallel to its trench
W, D, CW = 6.4, 12.4, 2.0  # half width, depth, column size: same section as the Pad 2 tower
BASE, PITCH, BAYS = 11.2, 5.383, 24  # top of the concrete, height of one bracing bay, number of bays
TOP = BASE + PITCH * BAYS
UP = V(0, 0, 1)
COLLAR_LOW, COLLAR_HIGH = 15.8, 32.0  # catch-arm carriage


def level(k):
    return BASE + PITCH * k


def brace(K, a, b, k, up=False):
    """One bay of a face between plan points a and b (outside on the right): top beam and a V.

    up: the V stands on its head, as in the topmost bay."""
    a, b = V(*a, 0), V(*b, 0)
    d = unit(b - a)
    z0, z1 = level(k), level(k + 1)
    middle = (a + b) / 2
    out = V(d[1], -d[0], 0) * 0.14
    K.mat("steel").ibeam(a + UP * z1, b + UP * z1, 0.45, 0.6)
    for end, s in ((a, 1), (b, -1)):
        if up:
            K.beam(end + d * s * 0.5 + UP * (z0 + 0.9), middle - d * s * 0.3 + UP * (z1 - 0.7), 0.36, 0.36)
            continue
        K.beam(end + d * s * 0.5 + UP * (z1 - 0.9), middle - d * s * 0.3 + UP * (z0 + 0.7), 0.36, 0.36)
        gusset = [(0, -0.3), (1.0, -0.3), (1.0, -1.2), (0.5, -2.0), (0, -2.0)]
        near = [end + d * s * u + UP * (z1 + w) + out for u, w in gusset]
        far = [p - out * 2 for p in near]
        sides = [(i, i + 5, (i + 1) % 5 + 5, (i + 1) % 5) for i in range(5)]
        K.add(near + far, [(0, 1, 2, 3, 4), (9, 8, 7, 6, 5)] + sides)


def shaft(K):
    for x in (-W, W - CW):
        for y in (0, D - CW):
            K.mat("steel").box((x, y, BASE), (x + CW, y + CW, TOP))
            K.mat("steelD").box((x - 0.2, y - 0.2, BASE - 0.02), (x + CW + 0.2, y + CW + 0.2, BASE + 0.3))
            for k in range(3, BAYS, 3):  # splice between two stacked sections
                z = level(k) + 1.6
                K.box((x - 0.04, y - 0.04, z), (x + CW + 0.04, y + CW + 0.04, z + 0.25))
    # guide rails for the arm carriage, on the two faces it runs on
    K.mat("steelD")
    K.box((W, 0.9, BASE), (W + 0.25, 1.4, TOP - 1))
    K.box((W, D - 1.4, BASE), (W + 0.25, D - 0.9, TOP - 1))
    K.box((W - 1.4, D, BASE), (W - 0.9, D + 0.25, TOP - 1))
    K.box((-W + 0.9, D, BASE), (-W + 1.4, D + 0.25, TOP - 1))

    inner = W - CW
    for k in range(BAYS):
        brace(K, (-inner, 0.45), (inner, 0.45), k, k == BAYS - 1)
        brace(K, (-W + 0.45, D - CW), (-W + 0.45, CW), k)
        if k >= 5:
            brace(K, (W - 0.45, CW), (W - 0.45, D - CW), k)
            brace(K, (inner, D - 0.45), (-inner, D - 0.45), k)
        # the inside has been stripped: only the floor framing is left (guess: photos show little of it)
        K.mat("steelD")
        z = level(k + 1) - 0.3
        for y in (4.2, 8.2):
            K.ibeam((-W + 0.6, y, z), (W - 0.6, y, z), 0.25, 0.4)
        for x in (-2.2, 2.2):
            K.ibeam((x, 0.6, z), (x, D - 0.6, z), 0.25, 0.4)
    K.mat("rust")
    for x, y in ((-1.2, 5.2), (-0.4, 5.2), (-1.2, 6.0), (-0.4, 6.0)):  # hoist mast
        K.beam((x, y, 1), (x, y, level(20)), 0.12)
    for z in np.arange(2, level(20), 2.4):
        K.beam((-1.2, 5.2, z), (-0.4, 5.2, z + 1.2), 0.07)
        K.beam((-0.4, 6.0, z), (-1.2, 6.0, z + 1.2), 0.07)


def cladding(K):
    """Plates that shielded the two faces towards the old launch mount: 5 full bays, then 3 part bays."""
    inner = D - CW * 2
    for k in range(8):
        z0, z1 = level(k) + 0.05, level(k + 1) - 0.05
        start = 0 if k < 5 else (0.25 if k == 5 else 0.39)
        n = round((1 - start) * 7)
        y0 = CW + inner * start
        K.mat("dark" if k % 3 else "steelD").panels(
            [(W - 0.1, y0, z0), (W - 0.1, D - CW, z0), (W - 0.1, D - CW, z1), (W - 0.1, y0, z1)],
            1, n, 0.12, 0.05, 0.05, seed=k,
        )  # fmt: skip
        x0 = -(W - CW) + 2 * (W - CW) * start
        K.panels(
            [(W - CW, D - 0.1, z0), (x0, D - 0.1, z0), (x0, D - 0.1, z1), (W - CW, D - 0.1, z1)],
            1, n, 0.12, 0.05, 0.05, seed=k + 20,
        )  # fmt: skip
    # south face: plates beside the near column and a tall tray up to the quick-disconnect frame
    K.mat("dark").box((0.4, 0.05, level(1)), (W - CW, 0.2, 31))
    K.mat("steelD").box((2.0, -0.5, 29), (4.2, -0.35, 72))
    K.mat("black").box((1.8, -0.8, 29), (2.0, 0.1, 72))
    K.box((4.2, -0.8, 29), (4.4, 0.1, 72))
    K.mat("steelD")
    for z in np.arange(30, 72, PITCH / 2):
        K.box((2.0, -0.6, z), (4.2, 0.3, z + 0.12))


def concrete_base(K):
    K.mat("padN").box((-15, -9, 0), (10.5, 15.5, 0.12))
    e = 0.4
    x0, x1, y0, y1 = -W - e, W + e, -e, D + e
    K.mat("conc")
    for x in (x0, x1 - 3):
        for y in (y0, y1 - 3):
            K.box((x, y, 0), (x + 3, y + 3, BASE))
    lintel = 5.0  # height of the two door openings
    K.box((x0 + 3, y0 + 0.1, lintel), (x1 - 3, y0 + 1.1, BASE - 0.05))
    K.box((2.2, y0 + 0.1, 0), (x1 - 3, y0 + 1.1, lintel))
    K.box((x0 + 0.1, y0 + 3, lintel), (x0 + 1.1, y1 - 3, BASE - 0.05))
    K.box((x0 + 0.1, 8.2, 0), (x0 + 1.1, y1 - 3, lintel))
    K.mat("concD").box((x0 + 1, y0 + 1, BASE - 0.5), (x1 - 1, y1 - 1, BASE - 0.06))
    # black blast plates cover the two faces towards the old launch mount
    K.mat("black").box((x1 - 1, y0 + 2.6, 0), (x1 - 0.2, y1 - 2.6, BASE))
    K.box((x0 + 2.6, y1 - 1, 0), (x1 - 2.6, y1 - 0.2, BASE))


def stairs(K):
    """Outside stairs on the west face, up to the quick-disconnect frame."""
    x0, x1, y0, y1 = -W - 2.6, -W - 0.3, 3.2, 8.2
    flights = 26
    rise = (84 - BASE) / flights
    K.mat("steel")
    for x in (x0, x1):
        for y in (y0 - 1, y1 + 1):
            K.beam((x, y, BASE), (x, y, 85), 0.14)
    for i in range(flights):
        z = BASE + rise * i
        x = x0 + 0.6 if i % 2 else x1 - 0.6
        a, b = (y0, y1) if i % 2 else (y1, y0)
        K.stair((x, a, z), (x, b, z + rise), 0.9)
        landing = sorted((b, b + (1 if b > a else -1)))
        K.box((x0, landing[0], z + rise - 0.08), (x1, landing[1], z + rise))
        K.beam((x0, y0 - 1, z), (x0, y1 + 1, z + rise), 0.07)
        edge = b + (1 if b > a else -1)
        K.rail([(x0, edge, z + rise), (x1, edge, z + rise)], 1.1, 0.03, 2, 2)
    for k in range(1, 13):
        for y in (y0 - 1, y1 + 1):
            K.beam((x0, y, level(k)), (-W + 0.5, y, level(k)), 0.14)


def ring(K, path, z, depth=1.4, height=1.9):
    """Truss walkway along plan points, tower on the left-hand side."""
    for a, b in zip(path, path[1:]):
        a, b = V(*a, z), V(*b, z)
        d = unit(b - a)
        out = V(d[1], -d[0], 0) * depth
        h = UP * height
        n = max(2, round(np.linalg.norm(b - a) / 1.6))
        K.mat("black").truss(
            (a + out, b + out), (a, b), (a + out - h, b + out - h), (a - h, b - h), n, 0.26, 0.15
        )
        K.mat("steelD").slab([a + out + UP * 0.2, b + out + UP * 0.2, b + UP * 0.2, a + UP * 0.2], 0.06)
        K.mat("steel").rail([a + out + UP * 0.2, b + out + UP * 0.2], 1.1, 0.035, 1.8)


def carriage(K):
    path = [
        (0.5, -0.5),
        (W + 0.2, -0.5),
        (W + 0.9, 0.4),
        (W + 0.9, D + 0.2),
        (W, D + 0.9),
        (-W - 0.3, D + 0.9),
    ]
    for z in (COLLAR_LOW, COLLAR_HIGH):
        ring(K, path, z)
    K.mat("black")
    for x, y in ((W + 1.2, 1.0), (W + 1.2, D - 1), (W - 1, D + 1.4), (-W + 1, D + 1.4)):
        K.beam((x, y, COLLAR_LOW), (x, y, COLLAR_HIGH), 0.5)
    # access tower beside the near hinge
    K.mat("steel")
    x0, x1, y0, y1 = W + 0.9, W + 2.5, D + 0.7, D + 2.3
    for x in (x0, x1):
        for y in (y0, y1):
            K.beam((x, y, COLLAR_LOW), (x, y, COLLAR_HIGH), 0.1)
    for i, z in enumerate(np.arange(COLLAR_LOW, COLLAR_HIGH - 2, 2)):
        K.box((x0, y0, z), (x1, y1, z + 0.06))
        K.beam((x0, y0 if i % 2 else y1, z), (x0, y1 if i % 2 else y0, z + 2), 0.07)
        K.beam((x1, y0 if i % 2 else y1, z), (x1, y1 if i % 2 else y0, z + 2), 0.07)


def catch_arm(K, hinge, inner, outer):
    """Shortened arm: an angled frame from the hinge, then a box truss pointing along +y'.
    inner, outer = x' of the truss sides; the catch rail runs on the inner one."""
    top, bottom, foot = 33.5, 26.9, 17.1
    start, tip, rail_end = 19.7, 34.0, 37.0
    hx, hy = hinge
    K.mat("black").tube((hx, hy, foot - 1), (hx, hy, top + 0.6), 0.6, 14)
    for x in (inner, outer):
        for z in (top, bottom):
            K.beam((hx, hy, z), (x, start, z), 0.55)
        K.beam((hx, hy, foot), (x, start + 1.5, bottom), 0.6)
        K.beam((hx, hy, foot), (x, start + 0.3, top), 0.45)
        K.beam((hx, hy, top), (x, start, bottom), 0.35)
    K.beam((hx, hy, foot), ((inner + outer) / 2, start + 5, bottom), 0.6)
    K.truss(
        ((inner, start, top), (inner, tip, top)),
        ((outer, start, top), (outer, tip, top)),
        ((inner, start, bottom), (inner, tip, bottom)),
        ((outer, start, bottom), (outer, tip, bottom)),
        6, 0.55, 0.36,
    )  # fmt: skip
    side = 1 if outer > inner else -1
    K.mat("steelD").tube((inner, start, top + 0.7), (inner, rail_end, top + 0.7), 0.4, 12)
    K.mat("red").tube((inner, tip - 0.6, top + 0.7), (inner, tip + 0.6, top + 0.7), 0.46, 12)
    K.mat("steelD").box(
        (min(inner, inner + side * 1.6), start, top + 0.3), (max(inner, inner + side * 1.6), tip, top + 0.38)
    )
    K.mat("steel").rail([(outer, start, top + 0.3), (outer, start + 8, top + 0.3)], 1.1, 0.035, 2)
    K.tube((hx, hy + 0.6, bottom + 3), ((inner + outer) / 2, start + 2, bottom + 3.4), 0.25, 10)


def arms(K):
    catch_arm(K, (8.3, 16.3), 12.6, 15.6)
    catch_arm(K, (2.6, 18.4), 3.2, 0.2)
    K.mat("black")
    for z in (COLLAR_LOW + 1, 24.5, COLLAR_HIGH):
        K.beam((W, D + 1, z), (8.3, 16.3, z), 0.7)
        K.beam((1.0, D + 1, z), (2.6, 18.4, z), 0.7)
        K.beam((W - 1, D + 1, z), (2.6, 18.4, z), 0.5)
    # lifting block parked on the carriage
    block = [(0, 0.35), (0.35, 0.45), (0.5, 1.05), (0.75, 1.15), (0.95, 0.7), (1, 0.1)]
    K.mat("steelD").lathe((8.6, D + 1.4, 33), (8.6, D + 1.4, 38), block, 14)


def quick_disconnect_frame(K):
    """What was left in July 2026 after the ship quick-disconnect arm was cut off."""
    low, high = 74.0, 85.5
    K.mat("black")
    corners = [(-3.0, -0.9), (W + 0.9, -0.9), (W + 0.9, D - 0.5)]
    for z in (low, high):
        for a, b in zip(corners, corners[1:]):
            K.beam((*a, z), (*b, z), 0.5)
    for x, y in corners:
        K.beam((x, y, low), (x, y, high), 0.5)
    K.beam((-3.0, -0.9, high), (W + 0.9, -0.9, low), 0.36)
    K.beam((-3.0, -0.9, low), (1.9, -0.9, high), 0.3)
    K.beam((W + 0.9, -0.9, low), (W + 0.9, D - 0.5, high), 0.36)
    # bracket the arm used to hang from
    a, b = W + 0.9, 12.6
    K.truss(
        ((a, 0.5, 81), (b, 2.4, 80.8)),
        ((a, D - 0.5, 81), (b, D, 80.8)),
        ((a, 0.5, 74.4), (b, 2.4, 74.8)),
        ((a, D - 0.5, 74.4), (b, D, 74.8)),
        3, 0.42, 0.28,
    )  # fmt: skip
    K.mat("dark")
    for t in np.linspace(0.1, 0.9, 5):
        x = a + (b - a) * t
        K.beam((x, 0.5 + 1.9 * t, 81), (x, D - 0.5, 81), 0.25)
    K.mat("steel").rail(
        [(-3.0, -1.2, high + 0.2), (W + 1.2, -1.2, high + 0.2), (W + 1.2, D - 0.5, high + 0.2)]
    )
    for i in range(5):  # cut pipework
        x = -2.4 + 1.5 * i
        K.mat("white" if i % 2 else "steelD").tube((x, -0.6, low + 0.5), (x, -0.6, low + 6 + i % 3), 0.2, 8)


def roof(K):
    """New roof, overhanging towards the trench: deck with one hatch, rail, and a skirt of ribbed plates.

    Skirt and hatch from aerial photos of 7 and 13 December 2026; the skirt's depth is good to about 1 m."""
    z = TOP + 0.9
    edge = [(-6.6, -0.3), (6.2, -0.3), (10.4, 13.9), (8.8, 16.3), (3.0, 16.3), (-6.4, 12.2)]
    K.mat("steel")
    for a, b in zip(edge, edge[1:] + edge[:1]):
        K.ibeam((*a, z), (*b, z), 0.5, 0.9)

    def span(y):
        """x' range of the roof outline at y'"""
        xs = []
        for (xa, ya), (xb, yb) in zip(edge, edge[1:] + edge[:1]):
            if min(ya, yb) <= y <= max(ya, yb) and ya != yb:
                xs.append(xa + (xb - xa) * (y - ya) / (yb - ya))
        return min(xs), max(xs)

    K.mat("steel")
    for y in np.arange(1.2, 16, 1.5):
        a, b = span(y)
        K.ibeam((a, y, z), (b, y, z), 0.25, 0.5)
    for x in (-3.5, 0, 3.5, 6.0):
        K.ibeam((x, 0 if x < 6.1 else 1, z - 0.3), (x, 13 if x < 0 else 16, z - 0.3), 0.3, 0.6)
    top, hatch = z + 0.32, (-5.7, -4.5, 8.7, 10.8)
    K.mat("grey")
    for y in np.arange(-0.3, 16.2, 1.5):  # strips of decking, cut to the outline
        a, b = span(y + 0.02), span(min(y + 1.48, 16.28))
        parts = [(a[0], a[1], b[0], b[1])]
        if y + 1.5 > hatch[2] and y < hatch[3]:
            parts = [(a[0], hatch[0], b[0], hatch[0]), (hatch[1], a[1], hatch[1], b[1])]
        for x0, x1, x2, x3 in parts:
            y1 = min(y + 1.48, 16.28)
            K.prism([(x0, y + 0.02), (x1, y + 0.02), (x3, y1), (x2, y1)], z + 0.24, top)
    K.mat("steel").rail([(*p, top) for p in edge + edge[:1]], 1.1, 0.035, 1.5)
    for k, (a, b) in enumerate(zip(edge[1:], edge[2:])):
        n = round(np.hypot(b[0] - a[0], b[1] - a[1]) / 0.75)
        low = z - 6.2
        K.mat("grey").panels([(*a, low), (*b, low), (*b, z - 0.9), (*a, z - 0.9)], 1, n, 0.08, 0.05, 0, k)
        K.mat("steelD").beam((*a, z - 0.6), (*b, z - 0.6), 0.2, 0.55)
    # struts under the overhang
    K.mat("steel")
    struts = [
        ((W - 1, 2), (6.6, 2)),
        ((W - 1, D - 1), (9.8, 13.2)),
        ((W - 1, D - 1), (8.2, 15.8)),
        ((0, D - 1), (3.2, 15.8)),
    ]
    for a, b in struts:
        K.beam((*a, TOP - 5), (*b, z - 0.5), 0.35)
    K.mat("dark").tube((0, 6, z), (0, 6, z + 8), 0.07, 6)


def drawworks_housing(K):
    """Steel frame of the new winch house on the south side; sheets cover its two corners and the north end.

    Sheets, slab and leaning panels from aerial photos of 7 and 13 December 2026; the scaffold is simpler."""
    z, front, back = 10.2, -8.4, -0.7
    west, east, north = -12.4, 6.6, 9.6
    K.mat("steel")
    for x, y in (
        (west, front),
        (-6.2, front),
        (-0.2, front),
        (west, 1.2),
        (west, north),
        (-7.3, back),
        (-7.3, north),
    ):
        K.beam((x, y, 0), (x, y, z), 0.7)
    outline = [
        (west, north),
        (west, front),
        (5.0, front),
        (east, front + 1.4),
        (east, back),
        (-7.3, back),
        (-7.3, north),
        (west, north),
    ]
    for a, b in zip(outline, outline[1:]):
        K.ibeam((*a, z), (*b, z), 0.6, 0.9)
    K.ibeam((west, front, z), (-7.3, back, z), 0.8, 0.9)  # hip beam
    for x in np.arange(-10.8, 6, 1.65):
        y1 = back if x > -7.3 else front + (x - west) / (-7.3 - west) * (back - front)
        K.ibeam((x, front, z), (x, y1, z), 0.3, 0.55)
    for y in np.arange(-6.6, north, 1.5):
        x1 = -7.3 if y > back else west + (y - front) / (back - front) * (-7.3 - west)
        K.ibeam((west, y, z), (x1, y, z), 0.3, 0.55)
    for a, b in (((west, north), (west, front)), ((west, front), (5.0, front))):  # ring at half height
        K.ibeam((*a, 5.0), (*b, 5.0), 0.4, 0.7)
    hip = [(west, front), (-7.3, back)]
    sheets = (
        ([hip[0], (-3.9, front), (-3.9, back), hip[1]], 1, 5),  # south of the hip
        ([(west, 1.2), hip[0], hip[1], (-7.3, 1.2)], 1, 6),  # west of it
        ([(west, north), (west, 4.9), (-7.3, 4.9), (-7.3, north)], 1, 3),
        ([(3.2, front), (5.0, front), (5.0, back), (3.2, back)], 1, 1),
        ([(5.0, front), (east, front + 1.4), (east, back), (5.0, back)], 1, 1),
    )
    for quad, rows, cols in sheets:
        K.mat("grey").panels([(*p, z + 0.56) for p in quad], rows, cols, 0.1, 0.06, 0)
    K.mat("steel").beam((*hip[0], z + 0.58), (*hip[1], z + 0.58), 0.55, 0.12)
    scaffold(K, [(-13.6, -5.0), (-13.6, front - 1.2), (-9.4, front - 1.2)], 9.8)
    scaffold(K, [(4.2, front - 1.2), (east + 0.6, front - 0.4), (east + 1.2, -4.4)], 9.8)
    # lower floor beams, clad east end, precast wall panels leaning at the front
    K.mat("steelD")
    for x in np.arange(-5.5, 6, 2.2):
        K.ibeam((x, front + 1.5, 4.6), (x, back, 4.6), 0.3, 0.5)
    K.mat("concL").box((-3.8, front + 2, 3.4), (4.6, back - 0.6, 3.7))
    K.mat("steelD").prism(
        [(5.0, front), (east, front + 1.4), (east - 0.3, front + 1.5), (4.8, front + 0.3)], 0, z - 0.5
    )
    K.mat("dark").box((east - 0.3, front + 1.4, 0), (east, back, z - 0.5))
    K.mat("concL")
    for x0, n in ((-5.2, 4), (0.4, 2)):  # precast panels leaning on the front
        x1 = x0 + 1.2 * n
        K.panels([(x0, -11.3, 0), (x1, -11.3, 0), (x1, -9.6, 3.1), (x0, -9.6, 3.1)], 1, n, 0.2, 0.08, 0)


def scaffold(K, line, top, wide=1.1):
    """Tube scaffold on the outside (right-hand side) of a line, with a planked top level."""
    K.mat("steel")
    for a, b in zip(line, line[1:]):
        a, b = V(*a), V(*b)
        d = unit(b - a)
        out = V(-d[1], d[0]) * -wide
        n = max(1, round(np.linalg.norm(b - a) / 2.0))
        for q in (V(0, 0), out):
            for i in range(n + 1):
                p = a + (b - a) * i / n + q
                K.beam((*p, 0), (*p, top + 1.0), 0.07)
            for z in np.arange(2.0, top + 1.1, 1.95):
                K.beam((*(a + q), z), (*(b + q), z), 0.07)
        for z in np.arange(2.0, top + 0.1, 1.95):
            for i in range(n + 1):
                p = a + (b - a) * i / n
                K.beam((*p, z), (*(p + out), z), 0.07)
        K.slab([(*a, top), (*b, top), (*(b + out), top), (*(a + out), top)], 0.05)


def build():
    K = Kit("GRP_tower1")
    K.frame(ORIGIN, YAW)
    concrete_base(K)
    shaft(K)
    cladding(K)
    stairs(K)
    carriage(K)
    arms(K)
    quick_disconnect_frame(K)
    roof(K)
    drawworks_housing(K)
    return K.done()
