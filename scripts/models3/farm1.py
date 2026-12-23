"""The tank farm beside Pad 1: everything round the long tanks that rackfield.py does not build.

Loading yard with its filling stations at the east end, fittings of the two wide tanks, the low rack and the
risers beside them, valve skids in the concrete gap, the lane and the walls along the road. Vehicles and
closed cabinets are left out on purpose.

Frame: that of the south pump row in rackfield.py (x east along the tank row, y north towards the road), so
the two files move together. The tank yard is raised above the lane; its parts are written for a slab at
SLAB and lifted to rackfield's FLOOR.

Sources: aerial photos of 7 and 13 December 2026 for all places. The cameras of three of them, from the
south-west and from the north-east, were solved from the long tanks (about 0.2 m left over); points seen from
both sides agree within 0.3 m, heights are less sure, about 0.4 m. Ground photos of 5 November 2026 for the
shapes of the rack's end, the risers, the heat exchanger and the yard wall. What is a guess is marked as such
at the function."""

import math

import numpy as np

import parts
import pumpparts
import steelwork
from kit import Kit, V, unit
from rackfield import (
    ARMS,
    AXIS,
    FLOOR,
    SOUTH,
    STORAGE,
    YAW,
    ball_valve,
    blind,
    flange,
    hand_valve,
    instrument_stand,
    lagged,
    rail_run,
    straight,
    swept,
    tray_run,
)

LANE = 0.02  # top of the concrete lane between the rack and the road wall
SLAB = 0.32  # top of the raised yard in the frame that build() lifts by LIFT
LIFT = FLOOR - SLAB
UPPER, LOWER = 7.0, 4.9  # middle of the main rack's upper pipes and of the thick one below them
WIDE = ((264.1, -1), (272.6, 1))  # wide tanks: middle, side on which the vent pipe comes down
WIDE_R, WIDE_Z = 3.9, AXIS - LIFT + 1.8  # radius and height of their middle line
STATIONS = (25.8, 20.3, 14.8, 9.3, 3.8, -1.7, -7.2, -12.7)  # filling stations, one per bay of the yard


def hose(K, pts, r):
    """Braided steel hose with a plain collar at both ends."""
    K.mat("tubing")
    pumpparts.ribbed(K, pts, r, 0.5, 0.05, 16)
    for a, b in ((pts[0], pts[1]), (pts[-1], pts[-2])):
        d = unit(V(*b) - V(*a))
        parts.turn(K, [(-0.05, r), (-0.05, r * 1.18), (0.12, r * 1.18), (0.14, r)], a, d, 20)


def valve_frame(K, a0, a1, b0, b1, h, rng, avoid=()):
    """Open frame with groups of valves: the outline is measured. What stands in it follows close views of
    such a group: loops with two small drives, big valves with a red or orange drive, bare standpipes,
    cabinets, and two headers on top. Which of them stands where is a guess. avoid = points where other
    pipes come down."""
    deep = 2.0
    pumpparts.pod_frame(K, (a0, b0, SLAB), a=round(a1 - a0, 2), b=round(b1 - b0, 2), h=round(h - SLAB, 2))
    rows = max(1, int((b1 - b0 - 0.1) / deep))
    top = h + 0.14
    order = ["drum", "loop", "loop", "can", "stand", "loop", "drum", "loop"]
    first = int(rng.integers(0, 4))
    for j in range(rows):
        y = b1 - 0.12 - j * (b1 - b0 - 0.1) / rows
        x, i = a0 + 0.5, first + 3 * j
        ends = []
        while x < a1 - 0.45:
            if any(abs(p - x) < 0.72 and y - 2.1 < q < y + 0.25 for p, q in avoid):
                x += 0.2
                continue
            kind = order[i % len(order)]
            i += 1
            if kind in ("drum", "can"):
                if x > a1 - 0.75:
                    break
                pumpparts.drum_set(
                    K, (x + 0.2, y, SLAB), (-1, 0, 0), top=round(top - SLAB, 2), can=kind == "can"
                )
                x += 1.2
                ends.append(x)
            elif kind == "loop":
                pumpparts.loop_set(K, (x, y, SLAB), (-1, 0, 0))
                x += 0.8
            else:
                pumpparts.standpipe(
                    K, (x, y - 1.05, SLAB), (-1, 0, 0), h=round(top - SLAB, 2), r=0.15, out=0.1
                )
                pumpparts.cabinet(K, (x + 0.35, y - 1.7, SLAB), (-1, 0, 0), k=0.9)
                x += 0.9
        # header over the bends of the big valves, and a thinner one in front of it
        for dy, r in ((1.6, 0.11), (1.05, 0.1)):
            K.mat("weathered").tube((a0 - 0.25, y - dy, top), (a1 + 0.25, y - dy, top), r, 22)
            for x, s in ((a0 - 0.25, -1), (a1 + 0.25, 1)):
                blind(K, (x, y - dy, top), (s, 0, 0), r)
            for x in np.arange(a0 + 1.1, a1 - 0.4, 1.9):
                flange(K, (x - 0.08, y - dy, top), (x + 0.08, y - dy, top), r)
    instrument_stand(K, (a1 + 0.35, b1 - 0.3, SLAB), [(a1 - 0.06, b1 - 0.35, h - 0.05)])


def barrier(K, a, b, h=0.85, base=LANE):
    """Precast traffic barriers from a to b, in pieces of about 3 m."""
    a, b = V(*a), V(*b)
    n = max(1, round(np.linalg.norm(b - a) / 3.05))
    d = unit(b - a)
    s = V(-d[1], d[0])
    prof = [
        (-0.3, 0),
        (0.3, 0),
        (0.3, 0.08),
        (0.12, 0.33),
        (0.075, h),
        (-0.075, h),
        (-0.12, 0.33),
        (-0.3, 0.08),
    ]
    for i in range(n):
        p, q = a + (b - a) * (i + 0.012) / n, a + (b - a) * (i + 0.988) / n
        m = len(prof)
        v = [(*(e + s * u), base + z) for e in (p, q) for u, z in prof]
        f = [tuple(range(m)), tuple(range(2 * m - 1, m - 1, -1))]
        K.add(v, f + [(k, k + m, (k + 1) % m + m, (k + 1) % m) for k in range(m)])


# ---- loading yard --------------------------------------------------------------------------------


def station(K, x, y, east=False):
    """Filling station: a black frame with valves, a panel, hose and a tall post.

    Outline and heights from both photos, its piping from a close view of such a unit."""
    pumpparts.filling_unit(K, (x, y, SLAB), (0, 1, 0) if east else (1, 0, 0))


def yard_marks(K):
    """Worn paint on the yard: nine bays in front of the stations, eleven slanting ones along the east side
    and the line they start from.

    Lines measured in the photos of 7 and 13 December; where the paint is worn through is a guess."""
    rng = np.random.default_rng(7)

    def line(a, b):
        a, b = V(*a, SLAB + 0.008), V(*b, SLAB + 0.008)
        t, length = 0.0, np.linalg.norm(b - a)
        while t < length:
            e = min(length, t + rng.uniform(0.8, 4.5))
            K.beam(a + (b - a) * t / length, a + (b - a) * e / length, rng.uniform(0.07, 0.11), 0.004)
            t = e + rng.choice((0.12, 0.3, 0.9))

    K.mat("white")
    for i in range(9):
        y = 32.9 - 5.45 * i
        line((290.2, y), (306.5 if y > -4 else 304.0, y))
    line((318.6, -1.4), (318.6, 22.1))
    for i in range(11):
        y = min(-0.3 + 4.42 * i, 43.4)
        x0 = 318.6 if i < 6 else 318.6 + 0.9 * (i - 5)  # the northern ones are worn away at their start
        x1 = min(336.4, 329.0 + 1.3 * i)
        line((x0, y - 1.06 * (x0 - 318.6)), (x1, y - 1.06 * (x1 - 318.6)))


def loading_yard(K):
    """Concrete yard with a row of filling stations along its west edge; the trailers there are left out.

    Edges, posts and trench covers are measured. The edge north of y = 50, the number of thin pipes behind
    the posts (four to six) and the banks and ramp down from the raised slab are a guess."""
    south = [(289, -18.6), (302.3, -18.4), (311.4, -18.4), (323.5, -16.0), (330.9, -11.7), (334.7, -3.9)]
    south += [(339.0, 16.7), (340.1, 28.1), (341.5, 33.2)]
    pit = [(327.9, 33.7), (326.9, 42.4), (324.5, 49.1)]  # the concrete ends at an excavation, left out here
    north = [(321.5, 57.5), (289, 58.5)]
    K.mat("pad").prism([*south, pit[0], (289, 33.7)], -3, SLAB)
    K.prism([(289, 33.7), *pit, *north], -3, SLAB)
    K.box((284.2, -18.6, -3), (289, 2, SLAB))
    low = -LIFT - 0.06
    if LIFT > 0.5:
        n = [unit(V(b[1] - a[1], a[0] - b[0])) for a, b in zip(south, south[1:])]
        n = [n[0], *(unit(p + q) for p, q in zip(n, n[1:])), n[-1]]
        foot = [tuple(V(*p) + q * 6) for p, q in zip(south, n)]
        K.mat("fill")
        for a, b, c, d in zip(south, south[1:], foot, foot[1:]):
            K.prism([a, c, d, b], -3, [SLAB - 0.04, low, low, SLAB - 0.04])
        K.mat("pad")
        for a, b in zip(north, north[1:]):
            out = [(a[0] + 2, a[1] + 7), (b[0] + 1, b[1] + 7)]
            K.prism([a, *out, b], -3, [SLAB, low + 0.08, low + 0.08, SLAB])
    yard_marks(K)
    # trench covers: dark ribbed grating in lengths of 1.5 m
    for a, b in (((284.75, -18.3), (285.9, 44.0)), ((286.95, 40.45), (299.2, 41.3))):
        K.mat("dark").box((*a, SLAB), (*b, SLAB + 0.02))
        k = 1 if b[1] - a[1] > 3 else 0
        K.mat("steelD")
        for t in np.arange(a[k] + 0.1, b[k], 0.13):
            p, q = [a[0] + 0.05, a[1] + 0.05], [b[0] - 0.05, b[1] - 0.05]
            p[k], q[k] = t - 0.02, t + 0.02
            K.box((*p, SLAB + 0.02), (*q, SLAB + 0.032))
        K.mat("black")
        for t in np.arange(a[k], b[k], 1.5):
            p, q = [*a], [*b]
            p[k], q[k] = t - 0.02, t + 0.02
            K.box((*p, SLAB + 0.02), (*q, SLAB + 0.036))
    K.mat("concL").box((284.2, -18.6, SLAB), (284.55, 24, SLAB + 0.12))
    # pipes on low sleepers between the trench and the posts
    lines = [
        (286.35, 0.11),
        (286.62, 0.045),
        (286.8, 0.045),
        (286.98, 0.045),
        (287.16, 0.045),
        (287.42, 0.075),
    ]
    K.mat("black")
    for y in np.arange(-17.2, 43.5, 2.9):
        K.beam((286.15, y, SLAB + 0.08), (287.6, y, SLAB + 0.08), 0.12, 0.16)
    for x, r in lines:
        z = SLAB + 0.17 + r
        swept(K, [(x, -17.6, z), (x, 43.2, z), (x, 43.2, 4.6)], r, 0.3, 14, 5)
        K.mat("steel")
        for y in np.arange(-14.8, 42, 8.7):
            K.lathe((x, y, z), (x, y + 0.14, z), [(0, r * 1.18), (1, r * 1.18)], 14, False)
        K.mat("black")
    for y in STATIONS:
        station(K, 287.5, y)
        K.mat("black")
        for k, u in enumerate((0.3, 0.75, 1.2)):  # branches from the pipes to the panel
            x, r = lines[1 + k]
            z = SLAB + 0.17 + 0.045
            swept(
                K,
                [
                    (x, y + 0.55, z),
                    (x, y + 0.55, z + 0.3 + 0.07 * k),
                    (287.5 + u, y + 0.55, z + 0.3 + 0.07 * k),
                    (287.5 + u, y + 0.55, SLAB + 0.25),
                ],
                0.04,
                0.12,
                10,
                4,
            )
        hand_valve(K, (286.35, y + 1.6, SLAB + 0.28), (0, 1, 0), 0.11)
    station(K, 289.5, 38.4)
    # yellow posts, three between every two stations and four at the north end
    rows = [37.8, 36.35, 34.85, 33.45] + [
        s + d for s in (30.25, 24.6, 19.5, 13.8, 7.9, 2.3, -2.7, -8.9, -14.8) for d in (0, -1.45, -2.9)
    ]
    for y in rows:
        pumpparts.bollard(K, (288.15, y, SLAB))
    # one filling pipe runs out into the yard, with two more stations
    K.mat("black").tube((288.0, 31.65, SLAB + 0.42), (303.0, 31.95, SLAB + 0.42), 0.11, 14)
    for x in np.arange(290, 303, 2.6):
        y = 31.65 + 0.02 * (x - 288)
        K.beam((x, y - 0.3, SLAB + 0.05), (x, y + 0.3, SLAB + 0.05), 0.14, 0.1)
        K.beam((x, y, SLAB), (x, y, SLAB + 0.32), 0.1)
    blind(K, (303.0, 31.95, SLAB + 0.42), (1, 0, 0), 0.11)
    for x in (288.7, 294.0, 300.3):
        station(K, x, 31.9, True)
    K.mat("concL").box((289.6, 29.65, SLAB), (299.2, 29.98, SLAB + 0.95))


def precast(K):
    """Stock of hollow concrete blocks, open at the top, in four rows beside the rack's end.

    Rows, height and the zigzag of their side walls are measured, the thickness of the walls is a guess."""
    z, h, t, w = SLAB, 1.85, 0.11, 0.75
    K.mat("concL")
    for x0, n, y0, y1 in (
        (288.7, 12, 44.3, 46.1),
        (290.1, 12, 47.4, 49.5),
        (290.1, 13, 50.1, 52.2),
        (291.6, 14, 55.7, 57.9),
    ):
        for i in range(n):
            a = x0 + w * i
            if x0 == 291.6 and 5 < i < 8:
                continue  # two are missing from the last row
            f, b = (y0, y1) if i % 2 else (y1, y0)  # wide end alternately south and north
            s = 1 if b > f else -1
            m = a + w / 2
            K.box((m - 0.56, min(f, f + s * t), z), (m + 0.56, max(f, f + s * t), z + h))
            K.box((m - 0.2, min(b, b - s * t), z), (m + 0.2, max(b, b - s * t), z + h))
            for e in (-1, 1):
                K.beam((m + e * 0.5, (f + s * t), z + h / 2), (m + e * 0.14, b - s * t, z + h / 2), t, h)
    K.mat("concL")
    barrier(K, (288.9, 42.95), (300.0, 42.95), base=SLAB)


# ---- wide tanks, low rack and risers -------------------------------------------------------------


def wide_fittings(K):
    """Manholes, vent pipes, lugs and weld plates on the two wide tanks, and what stands beside them.

    Built for a radius of 3.9 and a middle line 1.8 m above that of the long tanks, as measured from both
    sides."""

    def on(x, a, y, lift=0.0):  # point on the tank: angle from the top, positive to the east
        a = math.radians(a)
        return V(x + (WIDE_R + lift) * math.sin(a), y, WIDE_Z + (WIDE_R + lift) * math.cos(a))

    def out(a):
        return V(math.sin(math.radians(a)), 0, math.cos(math.radians(a)))

    for x, side in WIDE:
        top = WIDE_Z + WIDE_R
        prof = [(0, 0.5), (0.45, 0.5)]
        prof += [(0.45 + 0.036 * k, 0.5 + 0.05 * (k % 2)) for k in range(1, 11)]  # bellows
        prof += [(0.86, 0.5), (0.86, 0.66), (1, 0.66)]
        K.mat("steelD").lathe((x, 20.0, top - 0.9), (x, 20.0, top + 0.75), prof, 28)
        K.bolts((x, 20.0, top + 0.69), (0, 0, 1), 0.6, 20, 0.08, 0.06)
        for k in range(4):
            z = top + 0.08 * k
            K.lathe((x, 21.55, z), (x, 21.55, z + 0.04), [(0, 0.22), (1, 0.22)], 18)
        # vent: neck, bend, sloping jacketed pipe over the side and straight down to the ground
        y, r = 21.55, 0.16
        K.mat("steel").tube((x, y, top - 0.6), (x, y, top + 0.5), r, 16)
        flange(K, (x, y, top + 0.42), (x, y, top + 0.6), r, 16)
        far = x + side * (WIDE_R + 0.32)
        swept(K, [(x, y, top + 0.55), (x, y, top + 1.45), (x + side * 0.9, y, top + 1.2)], r, 0.36, 16, 7)
        K.mat("black")
        swept(
            K, [(x + side * 0.75, y, top + 1.25), (far, y, WIDE_Z + 1.3), (far, y, 1.0)], r + 0.04, 0.5, 16, 6
        )
        K.mat("steel")
        q, e = y + 0.42, far + side * 0.28
        line = [(x, 21.6, top + 0.75), (x, q, top + 0.75), (x + side * 1.6, q, top + 0.35)]
        swept(K, [*line, (far, q, WIDE_Z + 1.0), (far, q, 1.0)], 0.07, 0.3, 12, 5)
        K.mat("black").beam((e, y - 0.2, 3.4), (e, y + 0.7, 3.4), 0.14)
        K.beam((e, y + 0.6, SLAB), (e, y + 0.6, 3.4), 0.18)
        K.mat("steel").tube((far, y, WIDE_Z + 0.4), (far, y, WIDE_Z + 0.65), r + 0.06, 16)
        flange(K, (far, y, 1.25), (far, y, 1.05), r + 0.02, 16)
        K.tube((far, y, SLAB), (far, y, 1.06), 0.1, 12)
        K.mat("white")
        for y in (33.5, 31.2, 28.9, 27.3, 25.1, 22.6, 16.2, 14.0, 12.5, 10.3, 8.0, 6.0):  # square pads
            for a in (-27, 0) if y != 22.6 else (0,):
                p, n = on(x, a, y), out(a)
                K.beam(p - n * 0.05, p + n * 0.05, 0.17, 0.17, up=(0, 1, 0))
        for y in (33.5, 31.2, 28.9, 27.3, 25.0):  # curved plates over the top
            for a in range(-15, 15, 5):
                p, q = on(x, a, y, 0.004), on(x, a + 5, y, 0.004)
                K.beam(p, q, 0.4, 0.03, up=out(a + 2.5))
        for y, a in ((27.7, -42), (13.1, -44), (27.7, 38), (13.1, 38)):  # round plates, the east ones a guess
            p, n = on(x, a, y), out(a)
            K.tube(p - n * 0.06, p + n * 0.025, 0.36, 24)
        for y in (15.3, 21.0, 29.7):  # weld seams
            K.lathe(
                (x, y - 0.03, WIDE_Z),
                (x, y + 0.03, WIDE_Z),
                [(0, WIDE_R + 0.012), (1, WIDE_R + 0.012)],
                44,
                False,
            )
        K.mat("steel").tube(
            (x - 0.3, 6.0, WIDE_Z + 2.4), (x - 0.3, 4.95, WIDE_Z + 2.4), 0.11, 14
        )  # nozzle in the south head
        blind(K, (x - 0.3, 4.95, WIDE_Z + 2.4), (0, -1, 0), 0.11)
    # free-standing vent between the two
    K.mat("steel").tube((268.35, 27.7, SLAB), (268.35, 27.7, 9.9), 0.13, 16)
    K.lathe((268.35, 27.7, 9.85), (268.35, 27.7, 10.2), [(0, 0.13), (0.2, 0.21), (0.8, 0.21), (1, 0.13)], 16)
    K.mat("black").cbox((268.35, 27.7, SLAB + 0.03), (0.6, 0.6, 0.06))
    # small tank: straps, lugs, relief valve and pad
    x, z, r = 281.9, 2.3, 1.62
    K.mat("steelD")
    for y in (23.8, 14.6):
        K.lathe((x, y - 0.05, z), (x, y + 0.05, z), [(0, r + 0.02), (1, r + 0.02)], 32, False)
        for e in (-1, 1):
            p = V(x + e * 0.85, y, z + 1.4)
            K.mat("white").beam(p, p + V(e * 0.22, 0, 0.34), 0.3, 0.04, up=(0, 1, 0))
            K.mat("steelD")
    K.mat("steel").tube((x, 22.6, z + r - 0.1), (x, 22.6, z + r + 0.16), 0.17, 18)
    K.tube((x, 22.6, z + r + 0.16), (x, 22.6, z + r + 0.22), 0.24, 18)
    K.bolts((x, 22.6, z + r + 0.19), (0, 0, 1), 0.2, 8, 0.05, 0.05)


def low_rack(K):
    """Low pipe rack between the long tanks and the wide ones, from the main rack south to y = 15.

    Legs, both heights, the bundle of conduits and the four cold pipes are measured; which valve each of the
    cold pipes ends at is a guess."""
    x0, x1 = 254.4, 257.6
    low, high = 3.5, 4.8
    legs = [(15.2, low), (19.75, low), (25.6, high), (29.9, high), (35.2, high), (40.2, high)]
    for y, z in legs:
        pumpparts.low_bent(K, (x0, y, SLAB), w=round(x1 - x0, 2), h=round(z - SLAB, 2))
    ys = [y for y, _ in legs] + [44.0]
    for (a, z), b in zip(legs, ys[1:]):
        for x in (x0, x1):
            K.mat("black").ibeam((x, a + 0.13, z - 0.12), (x, b - 0.13, z - 0.12), 0.16, 0.24)
        for y in np.arange(a + 1.5, b - 0.5, 1.55):
            K.beam((x0, y, z - 0.1), (x1, y, z - 0.1), 0.09)
    # conduits: five bright ones on a tray along the west side, ending in a bundle that hangs down
    tray_run(K, (255.0, 44.0, low + 0.06), (255.0, 15.1, low + 0.06), 0.33)
    for i in range(5):
        x = 254.78 + 0.11 * i
        K.mat("conduit")
        a, b = 43.4 + 0.1 * i, 14.5 - 0.05 * i
        path = [(x, a, -LIFT + 0.1), (x, a, low - 0.2), (x, 42.4, low + 0.16), (x, b + 0.2, low + 0.16)]
        swept(K, [*path, (x + 0.1, b, 1.4 + 0.12 * i)], 0.04, 0.25, 12, 6)
        parts.turn(
            K.mat("zinc"),
            [(0, 0.05), (0.06, 0.05), (0.065, 0.03)],
            (x + 0.1, b, 1.4 + 0.12 * i),
            (0, 0, -1),
            6,
        )
    pumpparts.cabinet(K, (254.6, 14.62, SLAB), k=0.95)
    for x, y, r in (
        (255.6, 17.5, 0.035),
        (255.85, 15.4, 0.035),
        (256.15, 15.4, 0.03),
        (256.5, 18.9, 0.045),
        (256.9, 15.4, 0.03),
        (257.2, 20.4, 0.035),
    ):
        z = low + 0.05 + r
        K.mat("tubing").tube((x, y, z), (x, 43.8, z), r, 12)
        parts.turn(K, [(0, r * 1.35), (0.05, r * 1.35), (0.055, r)], (x, y, z), (0, -1, 0), 6)
        for q in (19.75, 25.6, 29.9, 35.2, 40.2):
            if q > y + 0.3:
                parts.u_bolt(K, (x, q, z), (0, 1, 0), k=r / 0.1)
    # cold pipes: two turn west and drop beside the rack, two go straight on to the valves by the tank
    r, z = 0.15, high + 0.15
    for x, y, u in ((255.4, 34.3, 253.75), (256.0, 32.4, 253.6)):
        foot = SLAB + 0.4
        path = [(x, 44.4, z), (x, y, z), (u, y - 0.1, z), (u, y - 0.1, foot), (u, y + 0.9, foot)]
        K.mat("weathered")
        swept(K, path, 0.12, 0.3, 18, 7)
        lagged(K, (x, 44.4, z), (x, y + 0.6, z), r)
        lagged(K, (u, y - 0.1, z - 0.6), (u, y - 0.1, 1.15), r)
        flange(K, ((x + u) / 2 - 0.09, y - 0.05, z), ((x + u) / 2 + 0.09, y - 0.05, z), 0.12)
        hand_valve(K, (u, y + 0.45, foot), (0, 1, 0), 0.12)
        blind(K, (u, y + 0.93, foot), (0, 1, 0), 0.12)
        pumpparts.pipe_post(K, (u, y + 0.12, SLAB), (1, 0, 0), h=0.28, wide=0.4)
        for q in (35.2, 40.2):
            pumpparts.strap(K, (x, q, z), (0, 1, 0), k=0.6)
    for x, y in ((256.65, 27.3), (257.15, 26.5)):
        path = [
            (x, 44.4, z),
            (x, y, z),
            (x + 1.7, y - 0.4, z - 0.1),
            (x + 1.7, y - 0.4, 1.0),
            (x + 1.7, y - 1.7, 1.0),
        ]
        K.mat("weathered")
        swept(K, path, 0.12, 0.3, 18, 7)
        lagged(K, (x, 44.4, z), (x, y + 2.0, z), r)
        lagged(K, (x + 1.7, y - 0.4, z - 0.6), (x + 1.7, y - 0.4, 1.5), r)
        flange(K, (x, y + 1.6, z), (x, y + 1.42, z), 0.12)
        ball_valve(K, (x + 1.7, y - 1.1, 1.0), (0, 1, 0), 0.12)
        blind(K, (x + 1.7, y - 1.73, 1.0), (0, -1, 0), 0.12)
        pumpparts.pipe_post(K, (x + 1.7, y - 0.78, SLAB), (1, 0, 0), h=0.56, wide=0.4)
        for q in (29.9, 35.2, 40.2):
            pumpparts.strap(K, (x, q, z), (0, 1, 0), k=0.6)
    # kerb wall along the west side
    K.mat("concL").box((253.35, 13, SLAB), (253.6, 43.8, SLAB + 0.5))
    K.mat("concD")
    for y in np.arange(16, 43, 3.0):
        K.box((253.34, y - 0.008, SLAB), (253.61, y + 0.008, SLAB + 0.502))
    for y in (17.4, 23.2):  # cross pipes to the wide tank
        K.mat("weathered").tube((257.75, y, 1.0), (260.4, y, 1.0), 0.11, 20)
        blind(K, (257.7, y, 1.0), (-1, 0, 0), 0.11)
        ball_valve(K, (258.6, y, 1.0), (1, 0, 0), 0.11)
        flange(K, (259.5, y, 1.0), (259.68, y, 1.0), 0.11)
        pumpparts.pipe_post(K, (259.1, y, SLAB), (0, 1, 0), h=0.57, wide=0.4)


def risers(K):
    """Expansion loop of the thick rack pipe, cold pipes down to the valves of the small tank, those valves,
    and the heat exchanger between the wide tanks.

    Bends, risers, the two tall posts and the outlines of the valve frames are measured, the shapes of the
    hoses, tees and tube bundle come from the ground photos. What fills the frames is a guess."""
    z, y = LOWER, 44.77
    loop = [(275.6, y, z), (277.4, y, z), (277.4, 40.4, z), (281.6, 40.4, z), (281.6, y, z), (284.8, y, z)]
    K.mat("weathered")
    swept(K, loop, 0.3, 0.72, 26, 9)
    for a, b in (
        ((277.4, 43.9, z), (277.4, 41.3, z)),
        ((278.3, 40.4, z), (280.7, 40.4, z)),
        ((281.6, 41.3, z), (281.6, 43.9, z)),
        ((282.5, y, z), (284.5, y, z)),
        ((275.6, y, z), (276.5, y, z)),
    ):
        lagged(K, a, b, 0.36)
    blind(K, (284.8, y, z), (1, 0, 0), 0.3)
    # over the rack and down: tee, flange, braided hose, jacketed pipe, valve
    r, u = 0.17, UPPER
    for x, pts, low, foot in (
        (280.5, [(44.2, u), (44.2, u + 1.0), (42.9, u + 1.0), (40.2, u - 0.1), (38.6, u - 0.25)], 5.25, 35.1),
        (
            281.4,
            [(44.2, u), (44.2, u - 0.95), (42.9, u - 0.95), (40.4, u - 1.25), (39.0, u - 1.3)],
            5.1,
            32.6,
        ),
        (279.6, [(45.0, u), (45.0, u + 0.9), (43.4, u + 0.9), (40.6, u - 0.4), (39.2, u - 0.6)], 5.0, 33.7),
    ):
        side = 1 if pts[1][1] > u else -1
        base = V(x, pts[0][0], u)
        hose(K, [tuple(base + V(0, 0, side * 0.76)), *((x, *q) for q in pts[1:])], r)
        K.mat("weathered").tube(base, base + V(0, 0, side * 0.7), r, 22)
        parts.turn(K, [(0.2, 0.31), (0.38, 0.27), (0.42, 0.2), (0.44, r)], base, (0, 0, side), 24)
        flange(K, base + V(0, 0, side * 0.6), base + V(0, 0, side * 0.76), r)
        a, b = V(x, *pts[-1]), V(x, foot + 0.55, low + 0.04)
        end = [tuple(a), tuple(b), (x, foot, low), (x, foot, 1.12)]
        K.mat("weathered")
        swept(K, end, r * 0.86, 0.36, 20, 8)
        d = unit(b - a)
        lagged(K, a + d * 0.35, b, r + 0.045)
        flange(K, a + d * 0.05, a + d * 0.2, r)
        lagged(K, (x, foot, low - 0.7), (x, foot, 1.5), r + 0.045)
        flange(K, (x, foot, 1.3), (x, foot, 1.12), r)
        K.mat("weathered").tube((x, foot, 1.2), (x, foot, SLAB), r * 0.86, 20)
        parts.turn(K, [(0, r * 1.8), (0.03, r * 1.8), (0.032, r)], (x, foot, SLAB), (0, 0, 1), 22)
    K.mat("weathered")
    swept(
        K, [(276.0, 45.0, u), (276.0, 45.9, u), (276.0, 45.9, LOWER), (276.0, 45.0, LOWER)], 0.2, 0.42, 22, 8
    )
    for h in (u - 0.7, LOWER + 0.7):
        flange(K, (276.0, 45.9, h - 0.08), (276.0, 45.9, h + 0.08), 0.2)
    lagged(K, (276.0, 45.9, u - 0.85), (276.0, 45.9, LOWER + 0.85), 0.24)
    for x, y in ((282.45, 31.1), (282.8, 31.6)):
        pumpparts.tall_post(K, (x, y, SLAB), h=round(5.7 - SLAB, 2))
    K.mat("black").beam((282.8, 31.6, 5.7), (282.8, 31.6, 6.4), 0.14)
    for z in (3.0, 3.25, 3.5):  # thin lines from the posts across to the filling stations
        K.mat("tubing")
        e = 33.6 + 0.16 * (z - 3.25)
        parts.bent(K, [(282.6, 31.3, z), (288.46, e, z), (288.46, e, 1.62)], 0.022, 0.1, 8, 3)
        K.mat("zinc")
        parts.rbox(K, (282.58, 31.32, z), (0.09, 0.09, 0.05), 0.004)
    K.mat("grey")
    parts.rbox(K, (288.46, 33.6, 1.5), (0.13, 0.2, 0.26), 0.008)  # box on the post of the station
    # valve frames: either side of the risers, east of the low rack and west of it
    rng = np.random.default_rng(41)
    valve_frame(K, 277.9, 282.0, 32.9, 38.6, 2.1, rng, ((280.5, 35.1), (281.4, 32.6), (279.6, 33.7)))
    valve_frame(K, 278.2, 283.2, 26.0, 29.4, 1.9, rng)
    valve_frame(K, 258.2, 261.2, 31.6, 38.4, 1.9, rng)
    valve_frame(K, 247.7, 250.6, 36.0, 39.8, 2.0, rng)
    for x, y, q in ((248.4, 40.3, 0.14), (249.5, 40.3, 0.14), (252.5, 38.2, 0.2)):  # from the main rack
        z = u - 0.92
        K.mat("weathered")
        swept(K, [(x, 43.8, u - 0.2), (x, 43.8, z), (x, y, z), (x, y, SLAB)], q, 0.4, 20, 8)
        flange(K, (x, y + 1.5, z), (x, y + 1.32, z), q)
        lagged(K, (x, y, z - 0.6), (x, y, 1.7), q + 0.035)
        ball_valve(K, (x, y, 1.25), (0, 0, 1), q, up=(0, 1, 0))
        parts.turn(K, [(0, q * 1.9), (0.03, q * 1.9), (0.032, q)], (x, y, SLAB), (0, 0, 1), 22)
    # pipes from the south frame into the small tank
    for x, z in ((281.2, 1.6), (281.9, 1.2), (282.5, 1.7)):
        K.mat("weathered").tube((x, 26.0, z), (x, 24.2, z), 0.07, 16)
        blind(K, (x, 26.02, z), (0, 1, 0), 0.07)
        flange(K, (x, 25.45, z), (x, 25.3, z), 0.07)
        ball_valve(K, (x, 24.85, z), (0, 1, 0), 0.07)
    exchanger(K)


def exchanger(K):
    """Bundle of finned tubes in a light frame between the wide tanks' north ends, with a bare vessel by the
    wall and the pipe from the tank to it.

    Place and size of the bundle from the aerial photos, its shape and number of tubes from the ground photos;
    vessel and pipe are placed to about 1 m."""
    x0, x1, y0, y1, z0, z1 = 264.9, 268.2, 34.4, 38.2, SLAB + 0.15, SLAB + 2.3
    m, n = 11, 9
    pitch = (x1 - x0 - 0.34) / (m - 1)
    rows = [z0 + 0.16 + (z1 - z0 - 0.3) * j / (n - 1) for j in range(n)]
    for j, h in enumerate(rows):
        for i in range(m):
            x = x0 + 0.17 + pitch * i
            pumpparts.fin_tube(K, (x, y0 + 0.05, h), (0, 1, 0), length=round(y1 - y0 - 0.17, 2))
            if i < m - 1:  # return bends at the north end, and shifted by one tube at the south end
                north = (i + j) % 2 == 0
                at = (x + pitch, y1 - 0.12, h) if north else (x, y0 + 0.05, h)
                pumpparts.tube_bend(K, at, (0, 1, 0) if north else (0, -1, 0), pitch=round(pitch, 3))
    ys = (y0 + 0.12, y0 + 1.3, y1 - 1.4, y1 - 0.3)
    K.mat("zinc")
    for y in ys:
        for x in (x0, x1):
            steelwork.angle(K, V(x, y, SLAB), V(x, y, z1 + 0.1), 0.09, 0.01, V(1 if x == x0 else -1, 0, 0))
            parts.rbox(K, (x, y, SLAB + 0.008), (0.2, 0.2, 0.016), 0.003)
        for h in (z0, *(q + 0.115 for q in rows[1:-1:2]), z1 + 0.05):  # combs between the rows of tubes
            K.beam((x0, y, h), (x1, y, h), 0.045, 0.02)
    for x in (x0 - 0.02, x1 + 0.02):
        for h in (z0, z1 + 0.05):
            K.beam((x, y0, h), (x, y1, h), 0.05, 0.07)
        K.beam((x, ys[0], z0), (x, ys[1], z1), 0.05, 0.012, up=(1, 0, 0))
        K.beam((x, ys[3], z0), (x, ys[2], z1), 0.05, 0.012, up=(1, 0, 0))
    # header with short branches along the first row, foot of the bundle
    K.mat("weathered").tube((x0 - 0.3, y0 - 0.35, rows[0]), (x1 + 0.1, y0 - 0.35, rows[0]), 0.09, 20)
    for i in (0, m - 1):
        x = x0 + 0.17 + pitch * i
        K.tube((x, y0 - 0.35, rows[0]), (x, y0 + 0.08, rows[0]), 0.045, 14)
        flange(K, (x, y0 - 0.16, rows[0]), (x, y0 - 0.1, rows[0]), 0.045)
    for x, s in ((x0 - 0.3, -1), (x1 + 0.1, 1)):
        blind(K, (x, y0 - 0.35, rows[0]), (s, 0, 0), 0.09)
    # vessel: shell with seams, saddles, nozzles, gauge
    c, r = SLAB + 0.75, 0.42
    K.mat("weathered").tank((260.6, 41.0, c), (264.6, 41.0, c), r, 0.5, 32)
    for x in (260.95, 262.6, 264.25):
        pumpparts.bead(K, (x, 41.0, c), (1, 0, 0), r, 32)
    for x in (261.4, 263.8):
        K.mat("black")
        parts.rbox(K, (x, 41.0, SLAB + 0.012), (0.3, 0.75, 0.024), 0.004)
        for s in (-1, 1):
            parts.rbox(K, (x, 41.0 + s * 0.27, SLAB + 0.27), (0.2, 0.016, 0.5), 0.001)
        parts.rbox(K, (x, 41.0, SLAB + 0.2), (0.016, 0.54, 0.36), 0.001)
        pumpparts.band(K, (x, 41.0, c), (1, 0, 0), r, 0.1, 0.01, 32)
    for x in (261.9, 263.2):
        parts.nozzle(K, (x, 41.0, c + r - 0.01), (0, 0, 1), (1, 0, 0), 0.7, m="flangegrey")
        blind(K, (x, 41.0, c + r + 0.25), (0, 0, 1), 0.07)
    parts.level_gauge(K, (262.5, 41.0 - r - 0.1, c - 0.35), (0, -1, 0), h=0.7)
    K.mat("weathered")
    line = [(264.1, 35.2, WIDE_Z - WIDE_R + 0.1), (264.1, 35.2, 2.0), (263.6, 37.0, 2.0), (262.0, 40.0, 3.3)]
    line += [(260.4, 40.6, 3.3), (259.9, 40.6, 3.3), (259.9, 40.6, SLAB)]
    swept(K, line, 0.21, 0.42, 24, 8)
    flange(K, (262.9, 38.3, 2.57), (262.8, 38.45, 2.63), 0.21)
    lagged(K, (259.9, 40.6, 2.75), (259.9, 40.6, 1.35), 0.25)
    flange(K, (259.9, 40.6, 1.05), (259.9, 40.6, 1.2), 0.21)
    parts.turn(K, [(0, 0.36), (0.03, 0.36), (0.032, 0.21)], (259.9, 40.6, SLAB), (0, 0, 1), 26)
    pumpparts.portal(K, (263.35, 37.5, SLAB), (1, 0, 0), wide=0.9, h=round(2.0 - SLAB, 2))


def rack_end(K):
    """Trestle under the end of the main rack: braced legs below, a light portal round the pipes above.

    Its feet are measured, its shape is that of the ground photos. The two feet in the north stand on the
    lane. The lowest pipe runs on single posts in front of the yard wall."""
    x0, x1, y0, y1 = 284.3, 286.3, 42.5, 46.2
    low, m = -LIFT, (x0 + x1) / 2
    rings = (LOWER - 1.1, LOWER - 0.48, LOWER + 0.95, UPPER - 0.42)
    for x in (x0, x1):
        for y, z in ((y0, SLAB), (y1, low)):
            pumpparts.tall_post(K, (x, y, z), h=round(LOWER - 0.6 - z, 2), w=0.26, pad=True)
            K.mat("black").beam((x, y, LOWER - 0.6), (x, y, UPPER + 0.75), 0.17)
            pumpparts.post_splice(K, (x, y, LOWER - 0.6), w=0.26)
            parts.rbox(K.mat("black"), (x, y, UPPER + 0.756), (0.2, 0.2, 0.012), 0.002)
        for z in rings:
            K.mat("black").beam((x, y0 + 0.08, z), (x, y1 - 0.08, z), 0.15, 0.2)
            for y, t in ((y0 + 0.1, 1), (y1 - 0.1, -1)):
                if z > LOWER - 0.6:
                    pumpparts.seat(K, (x, y, z), (0, t, 0), 0.13, 0.16)
        for y, z in ((y0, SLAB + 0.4), (y1, low + 0.5)):
            pumpparts.braced(K, (x, y, z), (x, (y0 + y1) / 2, LOWER - 1.2), 0.16, 0.4)
    for y, z in ((y0, SLAB), (y1, low)):
        for h in (*rings, UPPER + 0.7):
            K.mat("black").beam((x0, y, h), (x1, y, h), 0.13, 0.16)
        for x in (x0, x1):
            pumpparts.braced(K, (x, y, z + 0.4), (m, y, LOWER - 1.2), 0.14, 0.36)
        K.mat("yellow")
        for x in (x0, x1):
            parts.plate(
                K,
                (x, y - 0.131 if y == y0 else y + 0.131, z + 1.2),
                (0.128, 0, 0),
                (0, 0, 0.32),
                (0, -1 if y == y0 else 1, 0),
                0.002,
            )
    # lowest pipe: jacketed, bare joints, straps on posts with splayed plates
    z, r = 3.35, 0.17
    K.mat("weathered").tube((232, 44.3, z), (283.4, 44.3, z), 0.14, 20)
    straight(K, [(232, 44.3, z), (283.4, 44.3, z)], {}, r, 5.8, 3.4)
    blind(K, (283.4, 44.3, z), (1, 0, 0), 0.14)
    for x in (236.2, 247.5, 253.4, 264.4, 276.5):
        pumpparts.splayed_post(K, (x, 44.3, low), h=round(z - r - low, 2))
        pumpparts.strap(K, (x, 44.3, z), (1, 0, 0), k=r / 0.25)


def yard_wall(K):
    """White wall that holds the raised yard along the lane, with rail, pipes on brackets and steps.

    Line from the aerial photo of 13 December, look from the ground photos; the steps are placed to
    about 1 m."""
    low, top = -LIFT, SLAB + 0.06
    corner = [(185.2, 18.4), (185.2, 42.2), (287.0, 43.1)]
    for a, b in zip(corner, corner[1:]):
        a, b = V(*a), V(*b)
        d = unit(b - a)
        s = V(-d[1], d[0])  # outwards: west, then north
        length = np.linalg.norm(b - a)
        z, h = (low + top) / 2 - 0.3, top - low + 0.6
        K.mat("white").beam((*a, z), (*b, z), 0.26, h)
        K.mat("concL").beam((*(a - s * 0.1), top + 0.02), (*(b - s * 0.1), top + 0.02), 0.5, 0.1)
        K.mat("concD")
        for t in np.arange(3.05, length - 1, 3.05):  # joints between the cast lengths
            p = a + d * t + s * 0.131
            K.beam((*p, low), (*p, top - 0.04), 0.012, 0.006, up=(*s, 0))
        p, q = (*(a - s * 0.1), top + 0.07), (*(b - s * 0.1), top + 0.07)
        rail_run(K, [p, q])
        if s[1] < 0.5 or LIFT < 0.5:
            continue
        for t in np.arange(1.5, length, 3.05):  # channel posts on the face, two pipes on them
            pumpparts.wall_post(K, (*(a + d * t + s * 0.13), low), (*d, 0), h=round(top - low - 0.05, 2))
        for h, colour in ((0.62, "flangegrey"), (0.86, "tubing")):
            K.mat(colour).tube((*(a + s * 0.3), low + h), (*(b + s * 0.3), low + h), 0.05, 12)
            for t in np.arange(4.5, length - 1, 6.1):
                p = a + d * t + s * 0.3
                parts.turn(
                    K,
                    [(-0.05, 0.05), (-0.045, 0.062), (0.045, 0.062), (0.05, 0.05)],
                    (*p, low + h),
                    (*d, 0),
                    12,
                )
    if LIFT > 0.5:
        for x in (267.0, 219.0):
            y = 42.4 + 0.9 * (x - 185.2) / 101.8
            K.mat("black").stair((x, y + 1.35, low + 0.05), (x, y, top + 0.05), 0.95)


def arm_risers(K):
    """Black frames round the jacketed risers of the four tanks with an arm, and a bare manifold past them.

    From the ground photos; the manifold's height and the drains are a guess."""
    top = 3.2
    for x in ARMS:
        pumpparts.riser_cage(K, (x, 39.15, SLAB), h=round(4.5 - SLAB, 2))
        pumpparts.standpipe(K, (x + 2.4, 38.3, SLAB), (-1, 0, 0), h=round(top - SLAB, 2))
        for u in (0.9, 1.6):  # bent drain pipes with orange drives
            pumpparts.drain_loop(K, (x + u, 38.3, SLAB), top=round(top - SLAB, 2))
        pumpparts.drum_set(K, (x + 3.4, 39.9, SLAB), (-1, 0, 0), top=round(top - SLAB, 2), can=x == ARMS[1])
    a, b = ARMS[0] - 2.6, ARMS[-1] + 3.9
    K.mat("weathered").tube((a, 38.3, top), (b, 38.3, top), 0.16, 26)
    for x, s in ((a, -1), (b, 1)):
        blind(K, (x, 38.3, top), (s, 0, 0), 0.16)
    for x in np.arange(a + 3.8, b - 0.3, 3.1):
        flange(K, (x - 0.09, 38.3, top), (x + 0.09, 38.3, top), 0.16)
    # thinner jacketed line behind it on the same posts
    K.mat("weathered").tube((a, 38.75, 2.6), (b, 38.75, 2.6), 0.09, 18)
    straight(K, [(a, 38.75, 2.6), (b, 38.75, 2.6)], {}, 0.11, 3.1, 1.4)
    for x, s in ((a, -1), (b, 1)):
        blind(K, (x, 38.75, 2.6), (s, 0, 0), 0.09)
    for x in np.arange(a + 0.6, b, 3.1):
        pumpparts.bracket_post(
            K, (x, 38.525, SLAB), h=round(top - 0.16 - SLAB, 2), low=round(2.6 - 0.11 - SLAB, 2)
        )


# ---- concrete gap in the tank row ----------------------------------------------------------------


def gap_skids(K):
    """Two valve skids in the gap between the long tanks, each with two silencers.

    Frames and silencers are measured; the piping follows close views of the valve groups along the road, its
    order here is a guess. Cabinets are left out."""
    x0, x1 = 162.0, 164.55
    for y0, y1 in ((3.1, 7.85), (9.2, 13.75)):
        size = round(y1 - y0, 2)
        pumpparts.pod_frame(K, (x0, y0, SLAB), a=2.55, b=size, h=2.4, mid=1.62)
        K.mat("black")
        for y in np.arange(y0 + 0.4, y1, 0.75):
            K.beam((x0 + 0.1, y, SLAB + 0.05), (x1 - 0.1, y, SLAB + 0.05), 0.1)
        for x, y in ((x0 + 0.75, y0 + 1.95), (x0 + 0.3, y0 + 4.05)):
            pumpparts.silencer(K, (x, y, SLAB))
        # two rows of valves along the skid, facing out
        z = SLAB + 0.1
        pumpparts.drum_set(K, (x0 + 1.55, y0 + 0.12, z), (1, 0, 0), top=2.05, can=y0 > 9)
        pumpparts.loop_set(K, (x0 + 0.38, y0 + 0.1, z), (1, 0, 0))
        pumpparts.loop_set(K, (x1 - 0.55, y1 - 0.15, z), (-1, 0, 0))
        pumpparts.loop_set(K, (x1 - 1.35, y1 - 0.15, z), (-1, 0, 0))
        top = z + 2.05
        K.mat("weathered").tube((x0 + 1.55, y0 - 0.2, top), (x0 + 1.55, y1 - 0.4, top), 0.11, 22)
        for y, s in ((y0 - 0.2, -1), (y1 - 0.4, 1)):
            blind(K, (x0 + 1.55, y, top), (0, s, 0), 0.11)
        for y in (y0 + 0.9, y0 + 2.9):
            flange(K, (x0 + 1.55, y - 0.08, top), (x0 + 1.55, y + 0.08, top), 0.11)
        # insulated pot in the middle on its own feet
        pumpparts.pot(K, (x1 - 0.62, y0 + 2.42, SLAB + 0.1))


# ---- ends of the west tanks ----------------------------------------------------------------------


def tank_ends(K):
    """Second and third pipe and vent post at the north end of the long tanks x = 104 to 146.

    Places from the photo of 13 December for these seven; the tanks further west are out of it and get none.
    The height of the pipes is a guess, about that of the rack's lower pipes."""
    for x in STORAGE[5:12]:
        pumpparts.tank_end(K, (x, 29.0, SLAB), lower=round(LOWER - SLAB, 2))
    for x in (128.1, 141.0):  # two walkways between the tanks
        z = 1.5
        steelwork.grating(K, (x - 0.8, 25.7, z), a=1.6, b=4.7, m="steelD")
        K.mat("black")
        for e in (-0.78, 0.78):
            K.beam((x + e, 25.7, z - 0.11), (x + e, 30.4, z - 0.11), 0.06, 0.14)
        for y in (25.8, 28.0, 30.3):
            pumpparts.portal(K, (x, y, SLAB), (1, 0, 0), wide=1.66, h=round(z - 0.18 - SLAB, 2))
        for p, q in (
            ((x - 0.77, 30.4), (x - 0.77, 25.73)),
            ((x - 0.77, 25.73), (x + 0.77, 25.73)),
            ((x + 0.77, 25.73), (x + 0.77, 30.4)),
        ):
            rail_run(K, [(*p, z), (*q, z)])
        K.mat("steelD").stair((x, 32.2, SLAB), (x, 30.45, z), 0.9)
    pumpparts.vent_post(K, (235.05, 34.6, SLAB), h=round(7.6 - SLAB, 2))


# ---- lane and walls along the road ---------------------------------------------------------------


def west_yard(K):
    """Conduits and a gas pipe on the raised west yard, between the west rack and the low wall.

    Places from the photo of 13 December. The cabins there are left out."""
    for x in (136.8, 137.8, 138.8, 139.8):
        for e in (-0.09, 0.09):
            path = [(x + e, 35.6, 4.85), (x + e, 38.3, 4.85), (x + e, 39.1, 3.9), (x + e, 39.1, SLAB)]
            K.mat("conduit")
            swept(K, path, 0.045, 0.5, 14, 7)
            K.mat("zinc")
            for z in (1.3, 3.0):
                parts.turn(
                    K,
                    [(-0.05, 0.045), (-0.05, 0.056), (0.05, 0.056), (0.05, 0.045)],
                    (x + e, 39.1, z),
                    (0, 0, 1),
                    12,
                )
        K.mat("black").beam((x + 0.22, 39.1, SLAB), (x + 0.22, 39.1, 3.9), 0.09)
        parts.rbox(K, (x + 0.22, 39.1, SLAB + 0.01), (0.24, 0.24, 0.02), 0.003)
    for z in (0.9, 2.3, 3.7):  # slotted rails with a clamp on every conduit
        K.mat("zinc").beam((136.55, 39.17, z), (140.15, 39.17, z), 0.045, 0.045)
        K.mat("zinc")
        for x in (136.8, 137.8, 138.8, 139.8):
            for e in (-0.09, 0.09):
                parts.u_bolt(K, (x + e, 39.1, z), (0, 0, 1), (0, -1, 0), 0.45)
    # gas pipe round the middle group of vaporisers
    K.mat("weathered")
    line = [
        (110.3, 36.3, 4.7),
        (110.3, 37.4, 4.7),
        (110.3, 39.2, 1.25),
        (110.3, 43.1, 1.25),
        (95.0, 43.1, 1.25),
    ]
    swept(K, line, 0.15, 0.45, 22, 8)
    blind(K, (95.0, 43.1, 1.25), (-1, 0, 0), 0.15)
    for x in (108.0, 103.6, 99.2, 95.6):
        flange(K, (x - 0.09, 43.1, 1.25), (x + 0.09, 43.1, 1.25), 0.15)
        if x > 96:
            pumpparts.pipe_post(K, (x - 1.0, 43.1, SLAB), (0, 1, 0), h=round(1.1 - SLAB, 2), wide=0.45)
            pumpparts.strap(K, (x - 1.0, 43.1, 1.25), (1, 0, 0), k=0.6)


def panel_wall(K, a, b, y, h, t=0.3, pitch=3.0, caps=False):
    """Precast wall along x from a to b with open joints; caps: pale coping."""
    n = max(1, round((b - a) / pitch))
    for i in range(n):
        x0, x1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        K.mat("concL").box((x0 + 0.015, y - t / 2, -0.3), (x1 - 0.015, y + t / 2, h))
        K.mat("concD").box((x0 - 0.02, y - t / 2 + 0.05, -0.3), (x0 + 0.02, y + t / 2 - 0.05, h - 0.02))
    if caps:
        K.mat("white").box((a, y - t / 2 - 0.02, h), (b, y + t / 2 + 0.02, h + 0.04))


def road_bay(K):
    """Lane and lay-by between the rack and the road wall, with the low wall, a lamp and the crossing.

    All lines are measured in the photo of 13 December from the north."""
    K.mat("pad").box((98.7, 45.4, -1.5), (128, 64.2, LANE + 0.09))
    K.prism([(98.8, 46.1), (99.9, 46.1), (98.8, 62.0)], -1.5, FLOOR - 0.005)
    K.box((128, 58.9, -1.5), (289, 64.2, LANE))
    K.box((128, 45.4, -1.5), (152, 58.9, LANE - 0.005))  # rackfield.py's lane goes on from here
    K.mat("concL").box((28, 64.2, -1.5), (209, 67.8, LANE + 0.13))  # pavement along the road
    K.mat("concD")
    for x in np.arange(30, 209, 3.0):
        K.box((x - 0.015, 64.2, LANE + 0.13), (x + 0.015, 67.8, LANE + 0.134))
    for a, b, y in ((99.8, 112.05, 46.3), (112.05, 143.5, 45.2), (143.5, 172.2, 46.1)):
        panel_wall(K, a, b, y, 2.9, 0.28, 3.1, True)
    for x, y0, y1 in ((112.05, 45.2, 46.3), (143.5, 45.2, 46.1)):
        K.mat("concL").box((x - 0.14, y0, -0.3), (x + 0.14, y1, 2.9))
    # wall across the lay-by's west end, from the low wall to the road wall; it holds the raised west yard
    n = 5
    for i in range(n):
        a, b = (99.9 - 0.22 * i, 46.3 + 3.15 * i), (99.9 - 0.22 * (i + 1), 46.3 + 3.15 * (i + 1) - 0.03)
        K.mat("concL").beam((*a, 1.35), (*b, 1.35), 0.28, 3.3)
    K.mat("white")
    for i in range(9):  # painted crossing over the open bay in the road wall
        x = 101.6 + 2.35 * i
        K.box((x - 0.35, 64.5, LANE + 0.13), (x + 0.35, 66.6, LANE + 0.137))
    for y in (49.6, 57.6):  # thin drains across the lane
        K.mat("dark").box((123.5, y - 0.03, LANE), (209, y + 0.03, LANE + 0.006))
    for x, y in ((140.4, 46.3), (142.0, 46.3), (170.5, 47.0), (172.6, 47.3), (174.4, 47.3)):
        pumpparts.bollard(K, (x, y, LANE))
    # pipes and valves in the gap of the low wall
    pumpparts.pod_frame(K, (172.4, 45.9, LANE), a=2.3, b=0.85, h=1.9, w=0.1, mid=0.6)
    for k, x in enumerate((172.8, 173.3, 173.8, 174.3)):
        K.mat("weathered")
        swept(K, [(x, 45.7, 4.4), (x, 45.7, 0.9), (x, 46.98, 0.9)], 0.06, 0.16, 16, 7)
        blind(K, (x, 47.0, 0.9), (0, 1, 0), 0.06)
        if k % 2:
            lagged(K, (x, 45.7, 4.38), (x, 45.7, 1.5), 0.085)
            ball_valve(K, (x, 46.5, 0.9), (0, 1, 0), 0.06)
        else:
            flange(K, (x, 45.7, 2.0), (x, 45.7, 2.1), 0.06)
            hand_valve(K, (x, 46.5, 0.9), (0, 1, 0), 0.06)
    # lamp against the low wall: twin heads
    K.mat("steelD").tube((112.5, 46.5, LANE), (112.5, 46.5, 7.4), 0.08, 14, 0.05)
    K.cbox((112.5, 46.5, LANE + 0.02), (0.4, 0.4, 0.04))
    K.bolts((112.5, 46.5, LANE + 0.05), (0, 0, 1), 0.2, 4, 0.05, 0.05)
    K.beam((112.0, 46.5, 7.4), (113.0, 46.5, 7.4), 0.07)
    for x in (111.9, 113.1):
        K.mat("steelD").cbox((x, 46.65, 7.4), (0.36, 0.62, 0.1))
        K.mat("white").cbox((x, 46.65, 7.345), (0.28, 0.5, 0.02))


def new_wall(K):
    """Road wall under construction east of x = 244: propped panels, the ribbed footing and traffic barriers.

    Line, length and footing are measured; the height is taken as that of the finished wall."""
    y, h = 64.05, 4.3
    panel_wall(K, 244.0, 280.4, y, h, 0.3, 3.03)
    K.mat("concD")
    for z in np.arange(0.35, h, 0.42):  # marks of the formwork on the road side
        K.box((244.02, y + 0.15, z - 0.01), (280.38, y + 0.158, z + 0.01))
    for i in range(12):  # props on the yard side
        x = 245.5 + 3.03 * i
        a, b = (x, y - 0.17, 3.1), (x, y - 3.1, 0.14)
        K.mat("steelD").tube(a, b, 0.045, 12)
        K.tube((x, y - 1.4, 1.875 - 0.06), (x, y - 1.9, 1.366 - 0.03), 0.065, 12)
        K.cbox((x, y - 3.15, LANE + 0.05), (0.3, 0.45, 0.1))
        K.beam((x, y - 0.16, 2.9), (x, y - 0.16, 3.3), 0.2, 0.04, up=(0, 1, 0))
    K.mat("concD").box((209.1, 64.25, -1.5), (281.2, 68.1, 0.06))
    K.mat("concL")
    for x in np.arange(209.6, 281, 0.74):
        K.box((x - 0.16, 64.6, 0.06), (x + 0.16, 67.8, 0.13))
    for x0, x1 in ((210.5, 238.0), (241.0, 280.5)):
        barrier(K, (x0, 69.2), (x1, 69.2))
    K.mat("rust")
    for x in np.arange(209.8, 243.6, 0.37):  # starter bars where the wall still has to come
        for e in (-0.1, 0.1):
            K.beam((x, y + e + 0.4, 0.1), (x, y + e + 0.4, 0.75), 0.025)


def build():
    K = Kit("GRP_farm1")
    K.frame((*SOUTH, LIFT), YAW)  # the raised yard
    loading_yard(K)
    precast(K)
    wide_fittings(K)
    low_rack(K)
    risers(K)
    rack_end(K)
    yard_wall(K)
    gap_skids(K)
    tank_ends(K)
    arm_risers(K)
    west_yard(K)
    K.frame((*SOUTH, 0), YAW)  # the lane
    road_bay(K)
    new_wall(K)
    return K.done()
