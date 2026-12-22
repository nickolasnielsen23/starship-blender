"""Plan outlines (model frame, metres) shared by ground.py and scripts/make_terrain.py. Data without imports.

Traced from the video, except the road and what borders on it (see ROAD) and the Starhopper lot (see LOT)."""

PAD = [
    (-113, 109),
    (-98.6, 49),
    (-80.5, 20),
    (-66.5, 4),
    (-53.5, -14),
    (-36.3, -43),
    (-24, -61),
    (-19, -56.2),
    (-12.5, -49),
    (-4, -46.6),
    (5.4, -47.2),
    (14.4, -52.2),
    (18, -58),
    (25.8, -50.5),
    (39, -35.8),
    (49, -20),
    (58.3, -12),
    (71.8, 6),
    (93, 44),
    (115, 76),
    (140, 88),
    (180, 98),
    (240, 110),
    (240, 196),
    (100, 178),
    (41, 167.5),
    (-4, 157.9),
    (-20, 153),
    (-38, 146.5),
    (-107, 108),
]
# pad edges (index of the first corner) that end in a retaining kerb; 6-11 is the drive-down ramp
KERBED = (1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18)
RAMP = (6, 7, 8, 9, 10, 11)

# Centre line; the painted wall hides the road in the video. Directions and bends: NOAA aerial of early 2026,
# fitted to the video on the Pad 2 farm (+-2 m). From x = 121 to 375 it runs parallel to the pump farm's tank
# row, just outside the pavement seen in aerial photos of 7 and 13 December 2026 (+-1.5 m). Beside the painted
# wall it keeps clear of the wall as traced, up to 2 m further north than measured. From x = 375 it bends to
# the roundabout and on to the beach as in the NOAA aerial and NAIP 2024, which agree within 2 m; both are
# placed like the air separation plant. The first two points only shape the terrain; the last is where the
# pavement opens on to the beach (+-3 m).
ROAD = [
    (-288.2, -108.7),
    (-191.4, 50.8),
    (-141.2, 96.7),
    (-122.4, 111.4),
    (-103.6, 121.8),
    (-84.7, 131.8),
    (-65.8, 139.7),
    (-46.2, 148.8),
    (-34, 154.1),
    (-21.6, 158.2),
    (-5.2, 163.2),
    (40, 173.4),
    (121.3, 195),
    (375, 248.5),
    (478, 264.1),
    (560, 281.3),
    (650, 299),
]
# Roundabout where the ramp of the air separation plant (asu.py) and the gate of the Pad 1 yard (pad1.py) meet
# the road, measured in the NOAA aerial and an aerial photo of 7 December 2026: centre of the island (0.6 m)
# and its outer radius (0.1 m), edges of the pavement (about 0.5 m).
ISLAND, ISLAND_R = (450.4, 259.9), 4.65
ROUND_SOUTH = [  # from west to east
    (412, 249.1),
    (422.8, 248.2),
    (430.6, 247.3),
    (436, 246.4),
    (440.8, 244.9),
    (446.2, 243.2),
    (450.1, 242.6),
    (454, 243.2),
    (457.9, 245.2),
    (461.8, 247.6),
    (465.7, 250.4),
    (469.6, 253),
    (475.1, 256),
    (482, 258.8),
    (490, 262),
]
ROUND_NORTH = [  # from east to west; the ramp begins between the third and the fourth
    (489, 271.2),
    (478, 271.2),
    (465.6, 272.7),
    (437.1, 266.7),
    (430.6, 264.6),
    (422, 260),
]
ROUNDABOUT = ROUND_SOUTH + ROUND_NORTH
FENCE = [(1.6, -104), (13, -119), (25, -137), (37.5, -154), (47, -169), (60, -190)]


def meet(a, b, reach=4.7):
    """Where the line from a through b comes within `reach` metres of the middle of ROAD (its edge: 5)"""
    ux, uy = b[0] - a[0], b[1] - a[1]
    hits = []
    for (px, py), (qx, qy) in zip(ROAD, ROAD[1:]):
        dx, dy = qx - px, qy - py
        length = (dx * dx + dy * dy) ** 0.5
        px, py = px - dy / length * reach - a[0], py + dx / length * reach - a[1]
        cross = ux * dy - uy * dx
        ahead, along = (px * dy - py * dx) / cross, (px * uy - py * ux) / cross
        if ahead > 0 and -0.05 <= along <= 1.05:
            hits.append((ahead, (a[0] + ux * ahead, a[1] + uy * ahead)))
    return min(hits)[1]


# The Starhopper lot, measured in an aerial photo of 7 December 2026 (about 0.5 m within the lot). The camera
# was solved from the vehicle and its tilt set with the lot in NAIP 2024; the vehicle's place ties it to the
# video. Its drive runs on to the edge of ROAD, wherever that is.
LOT = [
    meet((-43.9, 177.3), (-51.8, 156.4)),
    meet((-27.9, 183.2), (-21.4, 167.9)),
    (-27.9, 183.2),
    (-29.5, 186.5),
    (-29.6, 189.0),
    (-28.8, 190.9),
    (-8.5, 198.0),
    (-12.0, 207.7),
    (-20.4, 224.4),
    (-25.1, 230.1),
    (-30.8, 236.8),
    (-31.9, 238.1),
    (-36.6, 238.6),
    (-39.0, 238.1),
    (-48.8, 233.0),
    (-64.0, 225.0),
    (-66.0, 222.2),
    (-67.3, 218.3),
    (-67.4, 215.8),
    (-67.1, 212.5),
    (-65.9, 208.3),
    (-63.2, 203.7),
    (-60.9, 201.2),
    (-57.2, 195.5),
    (-49.5, 184.6),
    (-46.6, 185.4),
    (-43.9, 177.3),
]
# Gravel between the lot and the road, east of the drive; its far end fades out along the shoulder
LOT_GRAVEL = [
    meet((-27.9, 183.2), (-21.4, 167.9)),
    (-27.9, 183.2),
    (-29.5, 186.5),
    (-29.6, 189.0),
    (-28.8, 190.9),
    (-8.5, 198.0),
    (-4.5, 197.2),
    (0.5, 194.6),
    (7.0, 193.4),
    (14.0, 191.2),
    (21.0, 190.8),
    meet((21.0, 190.8), (24.0, 180.0)),
    meet((-20.0, 190.0), (-19.0, 170.0)),
]
# Ponds on both sides of the lot, from the same photo (about 1 m; the far bank of the west one is less sure)
LOT_PONDS = [
    [
        (-46.8, 240.5),
        (-43.5, 242.4),
        (-30.8, 243.9),
        (-27.2, 247.4),
        (-27.5, 252.0),
        (-30.2, 253.6),
        (-36.2, 255.0),
        (-40.2, 254.0),
        (-41.5, 251.4),
        (-53.5, 247.6),
        (-58.8, 245.7),
        (-62.8, 241.2),
        (-70.8, 236.1),
        (-78.1, 231.0),
        (-84.1, 224.5),
        (-87.3, 213.5),
        (-88.0, 207.1),
        (-86.3, 201.9),
        (-83.3, 196.6),
        (-77.3, 193.4),
        (-70.6, 191.4),
        (-66.6, 193.3),
        (-65.3, 197.2),
        (-71.3, 205.0),
        (-72.0, 210.2),
        (-71.4, 219.9),
        (-70.1, 225.1),
        (-60.8, 234.1),
        (-54.1, 235.3),
        (-50.8, 236.3),
    ],
    [
        (-19.8, 236.0),
        (-14.8, 236.6),
        (-10.1, 234.3),
        (-6.8, 230.4),
        (-4.8, 225.9),
        (-3.4, 219.4),
        (-2.4, 212.9),
        (-3.4, 207.1),
        (-6.7, 208.4),
        (-9.4, 212.9),
        (-10.4, 218.1),
        (-16.8, 228.6),
        (-18.8, 231.2),
    ],
]
