"""Super Heavy V3 (Booster 23), 9.0 m diameter, on the ring. Upper heights read from f1 at the axis (+-0.1 m).

What the video cannot show comes from photos of Booster 19 (hot stage, aft end), a flyover of Booster 22
(fin outline, dome plates, chines), and ground-level photos of 2026 of this type of booster (lower edge,
chines, ports, pipes). The engine bay is from NASA's photo of Booster 24 without engines and a photo of a
V3 booster with them. This file says what goes where; the parts are drawn in boosterparts.py and raptor.py."""

import math

import numpy as np

import boosterparts as bp
import raptor
from kit import Kit, V
from parts import bent, turn

R, RING, DOME_R, DOME_H = bp.R, bp.RING, bp.DOME_R, bp.DOME_H
ZT = 79.75  # upper edge of the hull; the rim of the hot stage is 2.98 above it
# Lower edge of the hull: 2.85 m below the large port of the quick disconnect, which is as high as on the
# ground side. To the rim it is 70.4 m, from the nozzles 73.7 m; published are 72.3 m, not said from where
Z0 = 12.3
SEAM = 15.4  # a ring seam; the others lie 1.83 m apart from here
FIN_AZ = -64.2  # middle fin; the hull is symmetric about this axis. The 20 truss nodes line up with the fins
FIN_Z = 75.85  # middle of the fins' depth
FRONT_AZ = -61.4  # the pipe up the front
QD_Z = 15.15  # axis of the large port of the quick disconnects
QUICK_DISCONNECTS = ((-99.25, -0.12, 1), (-26.55, 0.13, -1))  # azimuth, offset sideways, side of the pipe


def AZ(a):
    return V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)


# plates on the forward dome: a point inside, then the outline (x, y), traced from the Booster 22 flyover
DOME_PLATES = (
    ((-1.0, -1.5), ((-0.7, -2.5), (-1.4, -2.3), (-2.0, -1.8), (-2.1, -1.2), (-1.5, -0.7), (-0.8, -0.6),
                    (-0.3, -0.8), (-0.1, -1.2), (-0.2, -1.9))),
    ((-2.8, 0.4), ((-3.0, -0.9), (-3.7, -0.5), (-4.1, 0.3), (-3.8, 1.3), (-3.1, 1.9), (-2.7, 1.5),
                   (-1.9, 1.0), (-1.6, 0.3), (-2.1, -0.5))),
    ((-0.8, 1.9), ((-0.5, 0.9), (-1.2, 1.1), (-1.8, 1.7), (-1.7, 2.4), (-0.8, 2.8), (-0.2, 2.4), (0.0, 1.6))),
    ((1.3, 2.0), ((1.65, 1.4), (1.0, 1.6), (0.45, 2.4), (0.4, 3.4), (1.0, 3.8), (1.9, 3.6), (2.0, 3.2),
                  (1.7, 2.4), (2.8, 2.5), (2.7, 1.9))),
    ((1.8, 0.0), ((2.2, -1.0), (1.2, -0.7), (0.9, 0.0), (1.1, 0.6), (2.1, 0.9), (2.6, 0.6), (2.6, -0.2))),
    ((0.9, -1.7), ((0.3, -3.5), (0.1, -2.7), (0.2, -1.7), (0.5, -1.0), (1.5, -1.2), (2.2, -1.7), (2.6, -2.3),
                   (1.8, -2.1), (1.0, -2.4), (0.6, -3.2))),
    ((0.0, 0.0), tuple((0.8 * math.cos(a), 0.8 * math.sin(a)) for a in np.linspace(0, 5.88, 16))),
)  # fmt: skip


def dome_z(x, y):
    return ZT + DOME_H * math.sqrt(max(0.0, 1 - (x * x + y * y) / DOME_R**2))


def dome_plate(K, centre, outline, thick=0.03):
    """Plate that follows the dome: rings from the centre to the outline, then a skirt into the dome."""
    n = len(outline)
    v = [(*centre, dome_z(*centre) + thick)]
    for u, lift in ((0.35, thick), (0.7, thick), (1.0, thick), (1.0, -0.02)):
        for x, y in outline:
            a, b = centre[0] + (x - centre[0]) * u, centre[1] + (y - centre[1]) * u
            v.append((a, b, dome_z(a, b) + lift))
    f = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    for j in range(3):
        a = 1 + j * n
        f += [(a + i, a + n + i, a + n + (i + 1) % n, a + (i + 1) % n) for i in range(n)]
    K.mat("grey").add(v, f)
    rim = v[1 + 2 * n : 1 + 3 * n]
    pts = [V(*p) for p in [*rim, rim[0], rim[1]]]
    K.mat("steelD")
    bp.ridge(K, pts, [V(0, 0, 1)] * len(pts), 0.03, 0.012)
    K.mat("zinc")
    for i in range(0, n):
        a, b = pts[i], pts[i + 1]
        for u in (0.25, 0.75):
            bp.head(K, a + (b - a) * u + (V(*v[0]) - a) * 0.06, V(0, 0, 1), 0.03)


# engines: how many, ring radius, azimuth of the first from the middle fin, height of the nozzle exit.
# Fitted to 26 nozzle rims in a photo of a V3 booster with its engines (rms 5 px at 147 px/m); the layout
# matches the photo of Booster 24. Every methane pump faces the axis. The mount hides all this in the video
ENGINES = ((3, 0.94, 0, Z0 - 3.26), (10, 2.57, 18, Z0 - 2.97), (20, 4.34, 9, Z0 - 2.72))
BULKHEAD_Z = Z0 + 0.04
# serial numbers in the order of ENGINES: 141, 47, 92, 72, 50 and 125 can be read in that photo, the rest are
# made up, with the digits that show where only part of a number does
SERIALS = (138, 109, 117, 83, 104, 96, 131, 88, 141, 122, 77, 135, 101)
SERIALS += (119, 58, 86, 107, 41, 129, 68, 115, 79, 112, 47, 92, 98, 63, 72, 50, 125, 32, 54, 94)


def engine_frames():
    return [
        (n, AZ(FIN_AZ + first + 360 * i / n) * r + V(0, 0, z), FIN_AZ + first + 360 * i / n)
        for n, r, first, z in ENGINES
        for i in range(n)
    ]


def build():
    K = Kit("GRP_booster")
    up = V(0, 0, 1)

    def put(part, az, z=0.0, **look):
        part(K, (0, 0, z), x=AZ(az), **look)

    # hull: whole rings, and plain pieces where a ring is cut by the belt or by the ends
    def skin(z0, z1):
        K.mat("stainless").lathe((0, 0, z0), (0, 0, z1), [(0, R), (1, R)], bp.SIDES, False)

    skin(Z0, SEAM - RING - 0.045)
    skin(SEAM + 22 * RING, SEAM + 24 * RING - 0.045)
    skin(SEAM + 35 * RING, ZT)
    for i in (*range(-1, 22), *range(24, 35)):  # the upright seams step to and fro from ring to ring
        put(bp.hull_ring, FIN_AZ + (25.2 if i % 2 else -21.6), SEAM + RING * i)
    for i in (0, 4, 8, 12, 16, 19, 22, 24, 27, 31, 35):
        put(bp.heavy_seam, FIN_AZ, SEAM + RING * i)

    for i, off in (
        (1, 22),
        (3, -38),
        (6, 75),
        (10, 128),
        (14, -95),
        (18, 35),
        (26, 60),
        (29, -30),
        (32, 118),
        (34, -52),
    ):
        put(bp.seam_chain, FIN_AZ + off, SEAM + RING * i)

    # belt between the tanks: 100 stringers, counted in the Booster 23 photo, two brown weld lines behind
    tower = FIN_AZ + 180  # azimuth of the pipes on the tower side
    for i in range(100):
        if abs((i * 3.6 - tower + 180) % 360 - 180) > 2.6:
            put(bp.stringer, i * 3.6, 56.2)
    K.mat("boSpot")
    bp.dashes(K, [(3.6 * i + 1.8, z) for i in range(100) for z in (57.36, 57.42)], 0.11, 0.012)

    # aft end: bare skirt, ring pipes with their boxes, a feed at every outer engine
    for i in range(20):
        put(bp.skirt_bay, FIN_AZ + 18 * i, Z0)
        put(bp.skirt_edge, FIN_AZ + 18 * i, Z0)
        put(bp.hoop_saddle, FIN_AZ + 9 + 18 * i, Z0)
        put(bp.bulkhead_bay, FIN_AZ + 9 + 18 * i, BULKHEAD_Z)
    for i in range(40):
        put(bp.aft_hoops, 5.5 + 9 * i, Z0)
    for i in range(20):  # joints of the thin pipes, spare cable on the lowest
        put(bp.hoop_union, FIN_AZ + 18 * i + 6.7, Z0)
        if i % 3 != 1:
            put(bp.cable_coil, FIN_AZ + 18 * i + 1.4, Z0, left=1 if i % 2 else -1)
    for az, n in ((-82, 4), (-45, 3), (18, 5), (43, 3), (66, 4), (127, 3)):
        put(bp.wire_box, az, Z0 + 2.42, plugs=n)
    put(bp.bulkhead_core, FIN_AZ, BULKHEAD_Z)
    for (n, o, az), number in zip(engine_frames(), SERIALS):
        raptor.engine(K, o, x=AZ(az))
        if n == 20:
            raptor.fixed_mount(K, o, x=AZ(az), top=round(BULKHEAD_Z - o[2], 3))
        else:
            raptor.steering(K, o, x=AZ(az), top=round(BULKHEAD_Z - o[2], 3))
        K.frame(o, az)
        raptor.markings(K, number)
        K.frame()

    # quick disconnect on both sides of the front; between each and the chine next to it a round port
    for az, offset, side in QUICK_DISCONNECTS:
        e = AZ(az)
        bp.qd_box(K, V(-e[1], e[0], 0) * offset + up * QD_Z, x=e, side=side)
    for side in (-1, 1):
        put(bp.toothed_port, FIN_AZ + side * 47.2, SEAM + 1.15)
    put(bp.black_mat, FIN_AZ - 107.25, SEAM - 0.07)  # seen on one side of a sister booster

    # four chines, symmetric about the middle fin: short pair in front, tall pair on the tower side
    for off, rows, low in ((58.5, 11, 0.17), (156, 15, 0.55)):
        for sign in (-1, 1):
            az = FIN_AZ + sign * off
            put(bp.chine_foot, az, SEAM - 0.85)
            for i in range(rows):
                put(bp.chine_row, az, SEAM + RING * i)
            put(bp.chine_head, az, SEAM + RING * rows, low=low)

    # pipes up the hull: the front one turns into a line round the belt (video), the other goes to the top
    foot = Z0 + 2.9
    for az, rings in ((FRONT_AZ, 22), (tower, 33)):
        put(bp.riser_foot, az, foot)
        for i in range(rings):
            put(bp.riser, az, foot + RING * i)
    put(bp.riser_head, tower, foot + RING * 33)
    z = foot + RING * 22
    K.mat("boPipe")
    line = [
        (FRONT_AZ, 0.125, z),
        (FRONT_AZ, 0.125, z + 0.3),
        (FRONT_AZ, 0.19, z + 0.8),
        (FRONT_AZ, 0.19, 57.0),
    ]
    bent(K, [bp.on(a, R + r, h) for a, r, h in [*line, (FRONT_AZ - 4, 0.185, 57.0)]], 0.085, 0.16, 20, 7)
    turn(
        K,
        [(0, 0.085), (0.03, 0.09), (0.05, 0.09), (0.16, 0.05)],
        bp.on(FRONT_AZ - 4, R + 0.185, 57),
        -bp.on(FRONT_AZ + 86, 1),
        20,
    )
    bp.hoop(K, R + 0.15, 57.0, 0.05, 48, 12, -143, FRONT_AZ - 5.5)
    bent(
        K,
        [bp.on(a, R + r, 57.0) for a, r in ((-142.9, 0.15), (-144.0, 0.15), (-144.0, -0.05))],
        0.05,
        0.07,
        12,
        5,
    )
    for i in range(-39, -18, 4):
        put(bp.pipe_clamp, 3.6 * i + 1.8, 57.0)
    for i in range(8):  # flat cable cover beside the pipe on the tower side, only on the upper rings
        put(bp.raceway, tower - 6, SEAM + RING * (24 + i), w=0.22, length=RING)
    put(bp.long_cover, tower - 6, SEAM + RING * 33 - 2.9)
    bp.raceway_end(K, (0, 0, SEAM + RING * 24), x=AZ(tower - 6), z=(0, 0, -1), w=0.22)
    put(bp.slim_vessel, tower + 7.5, 52.6)

    # ports: one above the belt in front, one above each fin, one more; round and flaring ones below the belt
    put(bp.vent_port, -63.5, 60.4, hole=0.28)
    for az, cap in ((FIN_AZ, 1), (FIN_AZ + 90, 0), (FIN_AZ - 90, 0), (133, 0)):
        put(bp.vent_port, az, ZT - 1.65, hole=0.14, cap=cap)
    for az in (155, 173):
        put(bp.vent_port, az, 55.45, hole=0.14, cap=1)
    for az, side in ((190, -1), (212.5, 1)):
        put(bp.exhaust_stub, az, 55.45, side=side)
    for az in (243, 249):
        for z in (53.7, 55.1):
            put(bp.vent_port, az, z, hole=0.05, cap=1)
    for az in (14, 36):
        put(bp.cover_box, az, 55.75)
    for az in (-122.8, -91.9, -60.8):
        put(bp.cover_box, az, 59.3, w=0.34, h=0.3, d=0.05)
    for i in range(8):  # hook plates and bars for ropes
        for z in (53.0, 60.0, 78.4):
            put(bp.lifting_eye, FIN_AZ + 24 + 45 * i, z)
    for az in (FIN_AZ, FIN_AZ + 90, FIN_AZ - 90):
        for side in (-1, 1):
            put(bp.rung, az + side * 16, 77.3)
        put(bp.fin_hub, az, FIN_Z)
        put(bp.grid_fin, az, FIN_Z)

    # integrated hot stage: forward dome, 20 nodes with a pair of tapered struts each, flat rim
    dome = [(math.sin(a), max(DOME_R * math.cos(a), 0.02)) for a in np.linspace(0, math.pi / 2, 15)]
    K.mat("stainless").lathe((0, 0, ZT), (0, 0, ZT + DOME_H), dome, 100, False)
    K.lathe(
        (0, 0, ZT - 0.02), (0, 0, ZT + 0.02), [(0, R), (0.8, R), (1, R - 0.01), (1, 4.4)], bp.SIDES, False
    )
    for centre, outline in DOME_PLATES:
        dome_plate(K, centre, outline)
    for i in range(20):
        for part in (bp.truss_bay, bp.dome_gore, bp.edge_marks):
            put(part, FIN_AZ + 18 * i, ZT)
    for i, box in ((-1, 0), (-2, 1), (4, 0), (-9, 0)):
        put(bp.fork_cover, FIN_AZ + 18 * i, ZT, box=box)
    for off in (9, 189):
        put(bp.rim_lug, FIN_AZ + off, ZT + bp.RIM[1])
    for off in (-12, 150):
        put(bp.rim_tube, FIN_AZ + off, ZT + bp.RIM[1])
    for az in (FIN_AZ + 90, 81):  # small boxes on the rim
        bp.rim_box(K, AZ(az) * 4.44 + up * (ZT + bp.RIM[1]), x=AZ(az))
    return K.done()
