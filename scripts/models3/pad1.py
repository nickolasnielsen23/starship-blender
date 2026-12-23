"""Ground of Pad 1: the raised yard, its lots and roads, the visitor building, the walls, and the flame trench
that is being built beside the tower.

State of 7 December 2026, four days before the static fire. Measured from aerial photos of 7 and 13 December
2026 whose cameras were solved together: within Pad 1 places agree to about 1 m, heights near the trench to
about 0.5 m. Where Pad 1 as a whole lies comes from the storage tanks beside it (rackfield.py) and is good to
2 to 3 m; the visitor building was placed on a public aerial of early 2026.
Cranes, pipes and stored parts are in works1.py. Cars, people and small tools are left out.
Marked "guess" below = not measured. Build this after ground.py: it opens the terrain for the trench."""

import functools
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from kit import COL, Kit, V, unit
from site_plan import ROUND_SOUTH

COL.update(
    {  # taken from the photos, relative to the slab of Pad 2 in the same picture
        "yardS": (0.63, 0.565, 0.48),  # graded sand
        "track": (0.695, 0.635, 0.55),  # sand packed by lorries
        "rut": (0.65, 0.59, 0.505),  # wheel tracks on it
        "clay": (0.70, 0.61, 0.51),  # freshly graded, warmer
        "caliche": (0.74, 0.70, 0.63),  # pale rolled fill
        "gravelB": (0.62, 0.60, 0.58),  # blue-grey gravel
        "freshC": (0.70, 0.69, 0.665),  # fresh grey concrete of the trench
        "rubble": (0.60, 0.59, 0.575),
        "roofP": (0.80, 0.70, 0.60),
        "damp": (0.52, 0.455, 0.39),  # dark moist earth
        "gateMat": (0.74, 0.65, 0.42),  # yellow plastic under dust
    }
)

YARD = 0.3  # ground level round the tower; public lidar puts it about 1.7 m above the tidal flat
FLAT = -1.7  # just below the terrain sheet
YAW = -12.0  # the trench and the tower are parallel

# top edge of the yard: x, y, width of the slope outside it
EDGE = [
    (170.8, -134.5, 4),
    (196, -122.6, 4),
    (245.2, -97.4, 4),
    (304.8, -69.3, 4),
    (315.4, -69.1, 4),
    (336.5, -152.5, 4),
    (352.5, -151, 6),
    (392.5, -134, 6),
    (425.5, -117.4, 6),
    (382.9, -64.9, 6),
    (364.8, -42.5, 5),
    (386.1, -34.6, 5),
    (410.7, -21.7, 5),
    (439.8, -8.6, 5),
    (471, 8.9, 5),
    (491.1, 16, 5),
    (511, 24.3, 5),
    (528, 32.5, 4),
    (511.5, 63, 4),
    (497.5, 88, 4),
    (477.5, 124, 4),
    (465, 163, 4),
    (459, 228, 4),
    *((x, y, 2) for x, y in ROUND_SOUTH[8::-1]),  # along the roundabout and the road, see site_plan.py
    (375, 243.7, 2),
    (260, 219, 2),
    (239, 214.6, 2),
    (239, 111, 2),  # joins the Pad 2 slab
    (182, 99.5, 2),
    (167.8, 78.9, 20),
    (163.9, -7.4, 20),
]
ROADSIDE = np.transpose([(239, 214.6), (375, 243.7), *ROUND_SOUTH[:9]])  # x and y of the edge of the road
FENCED = 17  # this many edges, from the first, have a silt fence at the toe

SOUTH_ROAD = [
    (234.8, -91.8),
    (245.2, -95.1),
    (304.8, -67.3),
    (326.5, -62),
    (342.5, -60),
    (358.5, -57),
    (363.5, -42.5),
    (385.5, -33.5),
    (410.5, -20.5),
    (439.5, -7.5),
    (452.5, 0),
    (455.5, 15),
    (449.5, 19),
    (439.5, 11),
    (429.5, 3),
    (413.5, -5),
    (393.5, -14),
    (377.5, -22),
    (359.5, -30),
    (343.5, -36.5),
    (331.5, -35),
    (319.6, -47.3),
    (294, -61),
    (256.5, -79.4),
]
WEST_ROAD = [(316.6, 18.5), (325.5, 15), (329.5, -1), (341, -35), (331.5, -35), (324.5, -15), (315.6, 2.4)]
EAST_ROAD = [
    (439.5, 11),
    (441.5, 63),
    (443.5, 103),
    (444.5, 131),
    (439.5, 143),
    (425.5, 149),
    (391.5, 149),
    (391.5, 156.5),
    (423.5, 157),
    (436.5, 161),
    (442, 173),
    (442.5, 235),
    (452.5, 239),
    (453, 173),
    (456.5, 143),
    (465.5, 115),
    (477.5, 93),
    (471.5, 73),
    (463.5, 53),
    (455.5, 33),
    (454.5, 15),
]
CLAY = [  # east of the trench
    (377.5, 53),
    (376.5, 75),
    (384.5, 75),
    (384.5, 101),
    (389.5, 146),
    (425.5, 146),
    (437.5, 141),
    (443.5, 129),
    (441.5, 63),
    (439.5, 55),
    (413.5, 55),
    (398.5, 41),
    (385.5, 47),
]
TOWER_YARD = [  # packed ground round the tower and the trench
    (288, 60.6),
    (296.9, 46.2),
    (299.9, 35.4),
    (317.6, 35.6),
    (319.6, 18.7),
    (329.5, 17),
    (345.5, 17),
    (359.5, 9),
    (369.5, 17),
    (370.5, 29),
    (398.5, 41),
    (385.5, 47),
    (377.5, 53),
    (376.5, 101),
    (389.5, 146),
    (389.5, 157),
    (294, 139),
    (286.1, 122.5),
    (287.1, 100.6),
]
NORTH_STRIP = [  # moist earth along the wall of the tank farm
    (168.8, 76.9),
    (181.6, 64.2),
    (189.5, 71.3),
    (200.3, 78),
    (217.1, 87),
    (231.9, 91),
    (244.7, 94.8),
    (256.5, 101.6),
    (287.1, 100.6),
    (286.1, 122.5),
    (256.5, 117.1),
    (233.8, 107.6),
    (177.7, 92.5),
]
DITCH = [
    (179.7, 11.6),
    (182.6, 11.8),
    (180.6, -8.3),
    (185.6, -26),
    (191.5, -40.6),
    (200.3, -80),
    (209.7, -104.4),
    (207.2, -107.6),
    (197.4, -80.2),
    (188, -40.8),
    (182.6, -26.2),
    (177.7, -8.5),
]
PALE_FILL = [  # between the visitor building and the tower
    (206.8, 60.9),
    (213.2, 66.3),
    (226, 73.1),
    (227, 84.7),
    (242.7, 87.7),
    (256.5, 89.6),
    (282.1, 88.8),
    (294, 92),
    (302.8, 84.6),
    (307.7, 77.9),
    (306.8, 63.9),
    (290, 60.8),
    (296.9, 46.2),
    (298.9, 36.3),
    (284.1, 34.4),
    (256.5, 32.6),
    (248.6, 35.6),
    (238.8, 39),
    (223, 46.4),
]
PAVING = [  # round the visitor building
    (173.7, 42.2),
    (178.7, 47.6),
    (203.3, 45.2),
    (206.8, 60.9),
    (223, 54.4),
    (241.2, 60.6),
    (242, 55.2),
    (238.8, 39),
    (239.8, 29),
    (227.9, 23.2),
    (218.1, 17.6),
    (204.3, 21.7),
    (199.4, 18.4),
    (189.5, 20.3),
    (191.5, 34.4),
    (176.7, 30.9),
]
GRAVEL_ROAD = [
    (164.9, 29.7),
    (181.6, 21.8),
    (189.5, 18.8),
    (199.4, 17.4),
    (204.3, 20.7),
    (218.1, 16.6),
    (225, 12.6),
    (220.1, 4.7),
    (244.7, -3.2),
    (246.7, -10),
    (232.9, -8.9),
    (207.2, 3.4),
    (185.6, 11.5),
    (164.9, 17.7),
]
CAR_PARK = [
    (255.5, 22),
    (278.2, 24.5),
    (289, 24.7),
    (294.9, 16.1),
    (304.8, 15.7),
    (306.8, 34.9),
    (317.6, 35.6),
    (318.6, 15.6),
    (320.6, 6.7),
    (305.8, 0.8),
    (284.1, -3.6),
    (256.5, -1.4),
    (252.6, 8.3),
]
PIPE_STORE = [
    (370.5, 26),
    (404.5, 27),
    (430.5, 23),
    (434.5, 14),
    (429.5, 5),
    (423.5, -2),
    (396.5, -12),
    (385.5, -17),
    (380.5, -16.5),
    (375.5, -9),
    (374.5, -5),
    (369.5, 3),
]
NORTH_LOT = [  # pale fill round the loading yard, whose slab is in farm1.py
    (391.5, 160),
    (412.5, 164),
    (419.5, 161),
    (429.5, 161),
    (439.5, 173),
    (441.5, 193),
    (440.5, 241),
    (389.5, 235),
]
# outline of the raised concrete under the tanks and the loading yard, in the frame of rackfield.py. The first
# six corners and the last two come from there, the others from farm1.py: keep them the same
RAISED_YARD = [
    (151.5, -23),
    (161.2, -23),
    (161.2, -5.5),
    (249.5, -5.5),
    (249.5, 2),
    (284.2, 2),
    (284.2, -18.6),
    (302.3, -18.4),
    (311.4, -18.4),
    (323.5, -16),
    (330.9, -11.7),
    (334.7, -3.9),
    (339, 16.7),
    (340.1, 28.1),
    (341.5, 33.2),
    (327.9, 33.7),
    (326.9, 42.4),
    (324.5, 49.1),
    (321.5, 57.5),
    (289, 58.5),
    (289, 43.1),
    (151.5, 43.1),
]
EAST_LOT = [
    (454.5, 1.5),
    (470.5, 10),
    (490.5, 17.5),
    (513.5, 26),
    (524.5, 32),
    (510.5, 61),
    (485.5, 51),
    (470.5, 44),
    (464.5, 30),
    (463.5, 16),
]
SOUTH_LOT = [
    (317.6, -69.4),
    (334.5, -64),
    (343, -61.5),
    (351, -80),
    (374.5, -69.5),
    (379, -68),
    (393.5, -88),
    (421.5, -118),
    (391.5, -130),
    (350, -147.5),
    (338, -151.5),
]
# surfaces other than graded sand; a later one lies over an earlier one
LOTS = [
    ("track", SOUTH_ROAD),
    ("track", WEST_ROAD),
    ("track", EAST_ROAD),
    ("track", TOWER_YARD),
    ("clay", CLAY),
    ("damp", NORTH_STRIP),
    ("damp", [(223, -41.6), (240.7, -38.4), (245.7, -87.1), (230.9, -75.1)]),
    ("damp", DITCH),
    ("damp", [(330.5, 15), (345.5, 16), (353.5, 7), (349.5, 0), (335.5, 1), (329.5, 6)]),
    ("damp", [(327.5, 91), (334, 124), (343.5, 121), (345.5, 103), (335.5, 87)]),
    ("caliche", PALE_FILL),
    ("padN", PAVING),
    ("damp", [(242, 55.2), (265.7, 52.7), (261.9, 35.4), (238.8, 39)]),
    ("gravelB", [(180.6, 48.7), (203.3, 45.2), (205.8, 59.3)]),
    ("gravelB", GRAVEL_ROAD),
    ("clay", [(256.5, 31.6), (282.1, 33.3), (287.1, 27.6), (277.2, 24.4), (256.5, 22.6)]),
    ("gravelB", CAR_PARK),
    ("gravelB", [(376.7, 101), (384, 95), (384, 75), (379, 74.5), (377.5, 85)]),
    ("gravelB", [(318.4, 57.1), (318.7, 52.6), (329.5, 53.4), (329.8, 56.2)]),  # in front of the winch house
    ("padN", PIPE_STORE),
    ("padN", NORTH_LOT),
    ("padN", EAST_LOT),
    ("padN", SOUTH_LOT),
]
# where the lorries drive: middle lines of the wheel tracks
RUTS = [
    [
        (238.8, -88.6),
        (304.8, -64.3),
        (345.5, -49),
        (369.5, -34),
        (411.5, -14),
        (439.5, 1),
        (448.5, 17),
        (446.5, 63),
        (448.5, 103),
    ],
    [(448.5, 103), (449.5, 131), (440.5, 146), (423.5, 152.5), (391.5, 153)],
    [
        (256.5, -81.4),
        (305.8, -60.2),
        (343.5, -43),
        (377.5, -27),
        (413.5, -10),
        (433.5, 4),
        (443.5, 19),
        (444, 73),
        (446.5, 113),
    ],
    [
        (450.5, 231),
        (447.5, 173),
        (453.5, 143),
        (460.5, 115),
        (471.5, 91),
        (465.5, 65),
        (456.5, 43),
        (449.5, 21),
    ],
    [
        (334.5, -37),
        (327.5, -11),
        (320.6, 10.7),
        (311.7, 26.2),
        (323.5, 38.9),
        (343.5, 36),
        (365.5, 31),
        (378.5, 45),
        (376.5, 63),
    ],
    [(391.5, 153), (353.5, 146), (323.5, 138.9), (297.9, 123.3), (293, 99), (296.9, 75.2), (292, 60.9)],
    [(381.5, 47), (390.5, 61), (405.5, 81), (406.5, 107), (392.5, 123), (387.5, 143)],
    [
        (165.9, 22.7),
        (185.6, 16),
        (209.2, 9.5),
        (232.9, -4.9),
        (248.6, -13.9),
        (294, -17),
        (323.5, -25.1),
        (337.5, -41),
    ],
]
# spoil and gravel heaps: x, y, radius, height, material. The heights are guesses from the shadows
HEAPS = [
    (277.2, 93.4, 5.5, 2.6, "gravelB"),
    (267.8, 91.8, 5.0, 1.2, "gravelB"),
    (274.2, 116.7, 6.0, 2.0, "damp"),
    (281.6, 111.2, 5.0, 1.6, "damp"),
    (268.3, 105.4, 6.0, 1.2, "damp"),
    (400.3, 126.5, 3.8, 1.0, "rubble"),
    (384.5, 124.5, 2.6, 0.6, "rubble"),
    (405.8, 51.5, 2.4, 1.1, "clay"),
    (338.5, 9, 6.0, 1.3, "damp"),
    (346.5, 6, 5.0, 0.9, "damp"),
]

# Trench frame: origin = south-west corner of its slab, x' across it to the east, y' along it to the north
TRENCH = (332.1, 45.7)
LENGTH, WIDTH = 87.5, 22.6
DEPTH = -9.2  # floor of the deep middle part; +-1 m
FLOOR = [(0, 0.2), (28.5, -7.3), (28.8, DEPTH), (56.1, DEPTH), (56.4, -8.6), (LENGTH, 0.2)]  # y', z
# floor of the open channels between the side walls and the sheet piles, west and east: (y', z). Guess
CHANNELS = (
    [
        (0, -0.6),
        (3.5, -1.0),
        (5.5, -5.5),
        (28, -6.5),
        (31, DEPTH),
        (53, DEPTH),
        (56, -6.0),
        (66, -0.8),
        (87.5, -0.6),
    ],
    [
        (0, -0.6),
        (3.5, -1.0),
        (5.5, -5.5),
        (28, -6.5),
        (31, DEPTH),
        (55, DEPTH),
        (60, -6.0),
        (84, -2.0),
        (87.5, -0.6),
    ],
)
WALLS = ((3.7, 5.3), (19.0, 20.6))  # the two side walls
RAISED = (35.7, 54.3)  # between these y' the walls stand 4.6 m above the yard
TOPS = [(3, -0.55), (RAISED[0], 0.3), (RAISED[0], 4.9), (RAISED[1], 4.9), (RAISED[1], 0.3), (83, -1.0)]
CAST = 23  # south of this y' the walls are filled with concrete, further north they are open steel cages
# steel frame east of the trench: columns, two decks and six slanting braces on a slab
MIDDLE = 44.8  # y' of its axis of symmetry
SLAB = -1.1  # top of the slab under the frame
DECKS = [
    (SLAB, 31.5, 23.2, 10.3),
    (3.3, 27.9, 19.5, 10.8),
    (7.5, 25.3, 16.1, 10.2),
]  # z, outer x', half lengths
HEAD = 9.8  # top of the frame
BRACES = (36.0, 38.8, 42.8, 46.4, 50.8, 53.3)  # y' of the slanting braces and their columns
RECESS = [(WIDTH + 0.3, 19.5), (33.0, 33.5), (33.0, 56.5), (WIDTH + 0.3, 70)]  # dug 1.5 m deep round it
# timber mats, by corners
MATS = [
    [(329.5, 101.5), (331.1, 114), (335.1, 114), (333.5, 101.5)],
    [(337.5, 108), (340, 113.5), (343, 112.5), (340.5, 107)],
    [(373, 104), (377.5, 107.5), (381.2, 101.7), (376.5, 98.3)],
    [(378.1, 105), (381.1, 107.7), (384.7, 103.6), (381.3, 101.6)],
    [(365.5, 60), (366.1, 63.5), (374.1, 62), (373.5, 58.5)],
]

# mats at the gate that shake the mud off wheels, 3 x 2 of them: middle, direction, length and width of a mat,
# pitch of its staggered pyramids (aerial photo of 7 December 2026: place 0.3 m, pitch 5 %)
GATE_MATS = ((448.0, 237.3), 5.0, (3.66, 2.13), (0.147, 0.286))
# concrete road barriers, 6 m each: the ends of each one
BARRIERS = [
    ((234.9, 40), (240.4, 38.1)),
    ((242.3, 37.1), (248, 34.9)),
    ((249.3, 35.3), (254.5, 32.4)),
    ((257.5, 32.4), (263, 33.5)),
    ((263.2, 33.6), (268.8, 35.4)),
    ((269.3, 35.4), (275.2, 35.4)),
    ((275.5, 35.3), (281.8, 34.8)),
    ((282.8, 35.3), (287.7, 39.8)),
    ((282.9, 34.3), (286.1, 30.1)),
    ((286.1, 29.5), (289.2, 25.1)),
    ((289, 26), (292.2, 21.8)),
    ((291.8, 21.4), (294.8, 17.1)),
    ((294.8, 16.1), (294.8, 10.7)),
    ((254.9, 3.1), (260.7, 3.8)),
    ((262.7, 4.4), (268.3, 5.1)),
    ((269.8, 5.9), (275.6, 6.5)),
    ((277.7, 7), (283.6, 7.7)),
    ((285.5, 8.2), (291, 8.9)),
    ((236.3, -3.9), (242.2, -6.1)),
    ((235.1, -10.1), (241, -11.2)),
    ((286.4, 114.7), (283.5, 109.7)),
    ((282.5, 107.5), (280.4, 102.3)),
    ((280.2, 100.3), (279.4, 95.3)),
    ((279.8, 89.1), (282.1, 83.5)),
    ((282.5, 82.3), (283.1, 76.9)),
    ((283.8, 73.4), (285.6, 67.5)),
    ((285.9, 65.9), (287.5, 60.4)),
    ((181.2, 63.3), (180.5, 57.5)),
    ((179.7, 55.4), (178.2, 50.5)),
]
# free-standing walls of precast panels that lean together like an A, 3.4 m high: the ends of each wall
PANEL_WALLS = [
    ((317.5, -70.7), (338.1, -151)),
    ((322.5, -69.9), (334.8, -64.8)),
    ((351, -80.8), (374.5, -70.2)),
    ((353, -84.5), (363.8, -106.5)),
    ((331, -4), (342.1, -34.8)),
    ((465, 30), (471, 44)),
    ((471, 44), (484.5, 50.5)),
    ((486, 50.5), (488.5, 41.5)),
    ((487, 52.5), (509.5, 61.3)),
]
WINDSCREEN = [(465.5, 146), (481, 115), (506, 73)]  # dark fabric fence on the east side; height is a guess
# visitor building: corners of its triangular roof, and of the walls under it (set back, most in the west)
ROOF = [(190.9, 34.2), (223.2, 20.8), (219, 42.1)]
ROOF_Z = 4.7
ROOM = [(203.2, 30.7), (221.5, 23.2), (218, 40.5), (201.9, 36.3)]
PORCH = [((201.9, 36.3), (194.4, 34.3)), ((194.4, 34.3), (195.3, 33.2))]  # its back wall and its end
PLANTERS = [((194.2, 32), (202.6, 28.3)), ((206.8, 26.8), (218.7, 21.7))]
TABLES = [(192.2, 27.7), (196, 26.1), (192.8, 24.3), (196.4, 22.8), (196.7, 33.3), (199.8, 32.1)]
# striped areas: first corner, along a stripe, from stripe to stripe, number
HATCHED = [((179.3, 32.4), (5.3, 7.7), (0.97, 0.22), 11), ((217.1, 43.4), (1.9, 4.3), (0.97, 0.3), 5)]
TANK_YARD = [(222, 42.7), (223.5, 34.4), (230.9, 35.2), (230.3, 44.7)]  # 3 m walls round three tanks
MAST = (179.2, 45.1, 29.5)  # x, y, height


@functools.cache
def farm():
    """Origin, direction and floor height of the tank farm, and RAISED_YARD in scene metres."""
    from rackfield import FLOOR, SOUTH, YAW  # not at the top: rackfield.py needs height() from here

    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    return (
        SOUTH,
        (c, s),
        FLOOR,
        [(SOUTH[0] + x * c - y * s, SOUTH[1] + x * s + y * c) for x, y in RAISED_YARD],
    )


def distance(p, poly):
    """From a point to the outline of a polygon; negative inside."""
    d = min(math.dist(p, closest(p, a, b)) for a, b in zip(poly, poly[1:] + poly[:1]))
    return -d if inside(p, poly) else d


def closest(p, a, b):
    p, a, b = V(*p), V(*a), V(*b)
    return a + (b - a) * min(max((p - a) @ (b - a) / ((b - a) @ (b - a)), 0), 1)


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def height(x, y):
    """Yard surface: highest round the tower, level with the Pad 2 slab and the road at their edges."""
    west = smooth((x - 242) / 50)
    road = smooth((np.interp(x, *ROADSIDE) - y) / 30)
    south = 0.35 + 0.65 * smooth((y + 60) / 70)  # guess: the filled south half drains to the flat
    z = -0.12 + (YARD + 0.12) * west * road * south
    if x > 250 and y > 110:
        # the photos show no step at the raised slab of the tank farm: rise to it over 10 m (guess)
        origin, (c, s), floor, edge = farm()
        d = distance((x, y), edge)
        if -0.5 < d < 10:
            u, v = (x - origin[0]) * c + (y - origin[1]) * s, (y - origin[1]) * c - (x - origin[0]) * s
            rise = smooth(1 - d / 10)
            if v > 30:  # the lane behind the tanks stays low
                rise *= smooth((u - 289) / 8)
            elif u < 151.4 and v > -23:  # pump yard
                rise = 0
            z += (floor - 0.02 - z) * rise
    return z


def to_world(points):
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    return [(TRENCH[0] + c * u - s * v, TRENCH[1] + s * u + c * v) for u, v in points]


def inside(p, poly):
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def pit():
    """Outline of the hole in the yard: the trench and the recess round the steel frame."""
    e, w = WIDTH + 0.3, -0.3
    return to_world([(w, -0.9), (e, -0.9), *RECESS, (e, LENGTH + 0.9), (w, LENGTH + 0.9)])


def worn(poly, seed, step=5.0, off=0.8):
    """The same outline with an uneven edge, for ground that has no kerb."""
    rng, out = np.random.default_rng(seed), []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        n = max(1, round(math.dist(a, b) / step))
        for t in np.arange(n) / n:
            out.append(tuple(V(*a) + (V(*b) - V(*a)) * t + rng.uniform(-off, off, 2)))
    return out


def rut(line, offset, seed, wide=0.55):
    """Outline of one wheel track beside a middle line, which is rounded with a spline."""
    rng, p = np.random.default_rng(seed), [V(*q) for q in line]
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    mid = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        n = max(2, round(math.dist(b, c) / 6))
        for t in np.arange(n) / n:
            bend = (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3
            mid.append(0.5 * (2 * b + (c - a) * t + bend))
    way = np.gradient(np.array(mid), axis=0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.linalg.norm(way, axis=1)[:, None]
    mid = np.array(mid) + side * (offset + np.cumsum(rng.normal(0, 0.12, len(mid)))[:, None])
    left, right = mid + side * wide / 2, mid - side * wide / 2
    return [tuple(q) for q in left] + [tuple(q) for q in right[::-1]]


def surfaces():
    """LOTS with worn edges where there is no paving; the wheel tracks lie under the paved lots."""
    lots = [(m, p if m == "padN" else worn(p, k)) for k, (m, p) in enumerate(LOTS)]
    first = next(k for k, (m, _) in enumerate(lots) if m == "padN")
    ruts = [("rut", rut(r, o, k)) for k, r in enumerate(RUTS) for o in (-1.05, 1.05)]
    return lots[:first] + ruts + lots[first:]


def yard(K):
    """One sheet for the whole yard, so that no surface lies on top of another; then the slope round it."""
    outline = [(x, y) for x, y, _ in EDGE]
    hole = pit()
    lots = surfaces()
    slab = farm()[3]
    points, edges = [], []
    for poly in [outline, hole, slab] + [p for _, p in lots]:
        n = len(points)
        edges += [(n + i, n + (i + 1) % len(poly)) for i in range(len(poly))]
        points += poly
    points += [
        (x, y)
        for x in np.arange(165, 540, 12.0).tolist()
        for y in np.arange(-160, 250, 12.0).tolist()
        if inside((x, y), outline)
    ]
    for x in np.arange(258, 458, 4.0).tolist():  # closer together where the ground rises to the loading yard
        for y in np.arange(114, 262, 4.0).tolist():
            if inside((x, y), outline) and 0.5 < distance((x, y), slab) < 12:
                points.append((x, y))
    out, _, tris, *_rest = delaunay_2d_cdt([Vector(p) for p in points], edges, [], 0, 1e-3)
    verts = [(p.x, p.y, height(p.x, p.y)) for p in out]
    faces = {}
    for t in tris:
        middle = sum((out[i] for i in t), Vector((0, 0))) / len(t)
        if not inside(middle, outline) or inside(middle, hole):
            continue
        name = next((m for m, p in reversed(lots) if inside(middle, p)), "yardS")
        faces.setdefault(name, []).append(tuple(t))
    for name, tri in faces.items():
        used = sorted({i for t in tri for i in t})
        new = {i: k for k, i in enumerate(used)}
        K.mat(name).add([verts[i] for i in used], [tuple(new[i] for i in t) for t in tri])

    n = len(EDGE)
    toe = []
    for i, (x, y, width) in enumerate(EDGE):
        before, after = V(*outline[i - 1]), V(*outline[(i + 1) % n])
        a, b = unit(V(x, y) - before), unit(after - V(x, y))
        na, nb = V(a[1], -a[0]), V(b[1], -b[0])
        out_ = unit(na + nb)
        toe.append(V(x, y) + out_ * width / max(out_ @ na, 0.4))
    # the slope uses every point of the sheet on its edge, so that no gap is left between them
    K.mat("yardS")
    for i, (a, b) in enumerate(zip(outline, outline[1:] + outline[:1])):
        way = V(*b) - V(*a)
        t = [(V(p.x, p.y) - V(*a)) @ way / (way @ way) for p in out]
        on = sorted(
            {round(k, 6) for k, p in zip(t, out) if math.dist(V(*a) + way * k, p) < 2e-3 and 0 <= k <= 1}
            | {0, 1}
        )
        top = [V(*a) + way * k for k in on]
        low = [toe[i] + (toe[(i + 1) % n] - toe[i]) * k for k in on]
        m = len(on)
        K.add(
            [(*q, height(*q)) for q in top] + [(*q, FLAT) for q in low],
            [(k, k + m, k + m + 1, k + 1) for k in range(m - 1)],
        )
    K.mat("black")
    for a, b in zip(toe[:FENCED], toe[1:]):
        K.beam((*a, FLAT + 0.6), (*b, FLAT + 0.6), 0.05, 0.9)

    # the recess round the steel frame: its floor and its three outer sides
    r = to_world(RECESS)
    K.mat("damp").prism(r, SLAB - 0.4, SLAB - 0.15)
    for (x0, y0), (x1, y1) in zip(r, r[1:]):
        K.add(
            [(x0, y0, SLAB - 0.4), (x1, y1, SLAB - 0.4), (x1, y1, height(x1, y1)), (x0, y0, height(x0, y0))],
            [(3, 2, 1, 0)],
        )


def heaps(K):
    for k, (x, y, r, h, name) in enumerate(HEAPS):
        rng = np.random.default_rng(k)
        z, n = height(x, y) - 0.1, 11
        rings = [(1.0, 0.0), (0.72, 0.4), (0.36, 0.82)]
        v = []
        for f, t in rings:
            for a in np.arange(n) * math.tau / n:
                g = r * f * rng.uniform(0.85, 1.12)
                v.append((x + g * math.cos(a), y + g * math.sin(a), z + h * t * rng.uniform(0.85, 1.1)))
        f = [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(len(rings) - 1)
            for i in range(n)
        ]
        top = len(v)
        v.append((x, y, z + h))
        f += [(top - n + i, top - n + (i + 1) % n, top) for i in range(n)]
        K.mat(name).add(v, f)


def sheet_piles(K, u, v0, v1, top, bottom):
    """Corrugated steel wall on the line x' = u."""
    pitch, deep = 1.2, 0.42  # pitch of one pair of piles
    line = []
    for k in range(math.ceil((v1 - v0) / pitch)):
        start = v0 + k * pitch
        for t, d in ((0, 0), (0.34, 0), (0.5, 1), (0.84, 1)):
            if start + t * pitch < v1:
                line.append((u + (d - 0.5) * deep, start + t * pitch))
    line.append((line[-1][0], v1))
    K.mat("rust")
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        K.beam((x0, y0, (top + bottom) / 2), (x1, y1, (top + bottom) / 2), 0.05, top - bottom)


def along(line, v):
    """Height at y' = v on a list of (y', z) points."""
    return float(np.interp(v, [p[0] for p in line], [p[1] for p in line]))


def wall_top(v):
    z = along(TOPS, v)
    return z if RAISED[0] <= v <= RAISED[1] else min(z, YARD)


def side_wall(K, u0, u1):
    """One side wall: a steel cage between two plates. The south end and the raised blocks are concrete."""
    v = [3, CAST - 0.01, CAST, 28.5, 28.8, RAISED[0] - 0.01, *RAISED, RAISED[1] + 0.01, 56.1, 56.4, 83]
    top = [wall_top(t) for t in v]
    low = [along(FLOOR, t) for t in v]
    body = [max(z - (0 if t < CAST else 0.9), f - 0.02) for t, z, f in zip(v, top, low)]
    under = [(t, z - 0.1) for t, z in zip(v, low)]
    K.mat("freshC").extr([*zip(v, body)] + under[::-1], u0 + 0.05, u1 - 0.05, "x")
    K.mat("steelD")
    lower = [(t, max(z - 1, f - 0.05)) for t, z, f in zip(v[2:], top[2:], low[2:])]
    for a, b in ((u0, u0 + 0.1), (u1 - 0.1, u1)):
        K.extr([*zip(v[2:], top[2:])] + lower[::-1], a, b, "x")
    K.mat("black").extr(
        [(t, z + 0.02) for t, z in zip(v[2:], body[2:])] + lower[::-1], u0 + 0.1, u1 - 0.1, "x"
    )
    K.mat("rust")
    for t in np.arange(CAST + 0.5, 82, 1.0):
        if not RAISED[0] - 0.2 < t < RAISED[1] + 0.2:
            z = wall_top(t)
            K.box((u0 + 0.1, t - 0.08, z - 0.3), (u1 - 0.1, t + 0.08, z - 0.05))
    K.mat("freshC").box((u0 - 0.03, RAISED[0] - 0.03, 0.1), (u1 + 0.03, RAISED[1] + 0.03, TOPS[2][1] + 0.02))
    K.mat("dark")
    c = (u0 + u1) / 2
    for t in np.arange(4.5, CAST, 2.4):  # bolt holes in the cast part
        K.box((c - 0.1, t - 0.1, wall_top(t)), (c + 0.1, t + 0.1, wall_top(t) + 0.02))


def trench(K):
    K.frame((*TRENCH, 0), YAW)
    outer = WALLS[0][0], WALLS[1][1]
    K.mat("freshC").extr(FLOOR + [(v, DEPTH - 0.8) for v in (LENGTH, 0)], *outer, "x")
    for line, u0, u1 in zip(CHANNELS, (0, outer[1]), (outer[0], WIDTH)):
        K.mat("concD").extr(line + [(v, DEPTH - 0.8) for v in (LENGTH, 0)], u0, u1, "x")
    west, east = WALLS[0][1], WALLS[1][0]
    K.mat("damp").box((west, 28.9, DEPTH), (east, 56, DEPTH + 0.05))
    for u0, u1 in WALLS:
        side_wall(K, u0, u1)

    # reinforcement on both ramps, and the row of starter bars up the middle of the south one
    K.mat("grey")
    for v0, v1 in ((0.6, 28), (64, LENGTH - 0.6)):
        for v in np.arange(v0, v1, 0.9):
            z = along(FLOOR, v) + 0.1
            K.beam((west, v, z), (east, v, z), 0.05)
        for u in np.arange(west + 0.8, east, 1.7):
            K.beam((u, v0, along(FLOOR, v0) + 0.16), (u, v1, along(FLOOR, v1) + 0.16), 0.04)
    K.mat("rust")
    for v in np.arange(1, 27.5, 0.55):
        z = along(FLOOR, v)
        K.beam((10.5, v, z), (10.5, v - 0.25, z + 1.1), 0.05)
    for v, d in ((0, -1), (LENGTH, 1)):
        for u in np.arange(0.3, WIDTH, 0.45):
            K.beam((u, v, YARD - 0.25), (u, v + d * 1.3, YARD - 0.2), 0.045)
    for v0, v1 in ((-0.9, 0), (LENGTH, LENGTH + 0.9)):
        K.mat("concD").box((-0.3, v0, YARD - 1.8), (WIDTH + 0.3, v1, YARD - 0.5))
    # orange sheet over the foot of the north ramp
    sheet = [(v, along(FLOOR, v) + 0.2) for v in (56.4, 63.4)]
    K.mat("orange").extr(sheet + [(v, z - 0.05) for v, z in sheet[::-1]], west, east, "x")
    sheet = [(v, along(CHANNELS[0], v) + 0.1) for v in (53.5, 56, 66, 67)]
    K.extr(sheet + [(v, z - 0.05) for v, z in sheet[::-1]], 0.6, WALLS[0][0] - 0.05, "x")

    # sheet piles; the rusty waler on the west side
    sheet_piles(K, 0.1, -0.6, LENGTH + 0.6, YARD + 0.35, DEPTH - 1)
    for v0, v1, top in ((-0.6, 20.8, YARD + 0.35), (20.8, 68.6, SLAB), (68.6, LENGTH + 0.6, YARD + 0.35)):
        sheet_piles(K, WIDTH - 0.1, v0, v1, top, DEPTH - 1)
    K.mat("rust").ibeam((0.55, 1.5, YARD - 0.1), (0.55, 34, YARD - 0.1), 0.4, 0.5)

    # the raised middle of the walls carries four strut heads and two struts
    for v in (36.8, 52.8):
        for u0, u1 in WALLS:
            K.mat("steelD").box((u0 - 0.15, v - 0.95, 4.4), (u1 + 0.15, v + 0.95, 5.1))
            K.mat("dark")
            for a in (-0.5, 0, 0.5):
                for b in (-0.5, 0, 0.5):
                    c = (u0 + u1) / 2
                    K.box((c + a - 0.08, v + b - 0.08, 5.1), (c + a + 0.08, v + b + 0.08, 5.115))
        K.mat("rust").ibeam((west, v, 4.75), (east, v, 4.75), 0.5, 0.55)

    # flame splitter across the deep part: a ridge of two girders with slanting ribs on both sides
    ridge = -2.0
    ribs = np.arange(west + 1.4, east, 2.7)
    K.mat("dark")
    for v in (MIDDLE - 1, MIDDLE + 1):
        K.ibeam((west, v, ridge - 0.4), (east, v, ridge - 0.4), 0.45, 0.8)
        for u in ribs:
            K.beam((u, v, DEPTH), (u, v, ridge - 0.8), 0.4)
    for u in np.arange(west + 0.6, east, 0.75):
        K.beam((u, MIDDLE - 1, ridge - 0.25), (u, MIDDLE + 1, ridge - 0.25), 0.2)
    rib = [(1.2, ridge - 0.5), (7.4, DEPTH), (4.6, DEPTH), (1.2, ridge - 3.2)]
    for u in ribs:
        for side in (-1, 1):
            K.extr([(MIDDLE + side * v, z) for v, z in rib], u - 0.18, u + 0.18, "x")

    # handrails along the inner faces
    K.mat("steel")
    for u in (west + 0.05, east - 0.05):
        for v0, v1 in ((3, RAISED[0] - 0.05), RAISED, (RAISED[1] + 0.05, 83)):
            K.rail([(u, v0, wall_top(v0)), (u, v1, wall_top(v1))], h=1.1, r=0.03, post=2.4, mid=2)
    K.frame()


def deck(outer, half, short, u0=21.6):
    """Corners of a deck: x' of its outer edge, half its length at the trench and at the outer edge."""
    return [(u0, MIDDLE - half), (outer, MIDDLE - short), (outer, MIDDLE + short), (u0, MIDDLE + half)]


def frame(K):
    """Steel frame east of the trench that braces its raised wall."""
    K.frame((*TRENCH, 0), YAW)
    foot, *decks = DECKS
    K.mat("freshC").prism(deck(*foot[1:], u0=WIDTH + 0.2), SLAB - 0.5, SLAB)
    for z, outer, half, short in decks:
        plate = deck(outer, half, short)
        K.mat("steelD")
        for a, b in zip(plate, plate[1:] + plate[:1]):
            K.ibeam((*a, z - 0.65), (*b, z - 0.65), 0.35, 0.7)
        K.mat("freshC").prism(plate, z - 0.3, z - 0.07)
        q = [(21.8, -short), (outer - 0.1, -short), (outer - 0.1, short), (21.8, short)]
        K.panels([(u, MIDDLE + v, z) for u, v in q], 7, 2, t=0.07, gap=0.05, jit=0, seed=int(z))
        K.mat("steel").rail([(*p, z) for p in plate[:2]], r=0.03, post=2.4)
        K.rail([(*p, z) for p in plate[2:]], r=0.03, post=2.4)
    first, last = BRACES[0] - 0.6, BRACES[-1] + 0.6
    K.mat("grey")
    for u in (21.4, 23.2):
        K.ibeam((u, first, HEAD - 0.4), (u, last, HEAD - 0.4), 0.4, 0.75)
    for v in BRACES:
        K.ibeam((20.6, v, HEAD - 0.1), (23.8, v, HEAD - 0.1), 0.45, 0.6)
        K.ibeam((23.5, v, HEAD - 0.45), (31, v, SLAB), 0.42, 1.0)
        K.box((30.5, v - 0.5, SLAB), (31.4, v + 0.5, SLAB + 0.12))
        for u, top in ((21.6, HEAD - 0.7), (24.8, 7.2)):
            K.ibeam((u, v, SLAB), (u, v, top), 0.42, 0.6)
    for end, foot_v in ((first, MIDDLE - 23), (last, MIDDLE + 22.4)):  # sloping member at each end
        K.ibeam((21.4, end, HEAD - 0.4), (21.9, foot_v, SLAB), 0.45, 1.0)
    # stair tower and gangway at the south end
    u0, u1, v0, v1, top = 30.4, 35.6, 32.6, 37.2, 7.5
    levels = np.linspace(SLAB, top, 5)
    K.mat("steel")
    for u in np.linspace(u0, u1, 4):
        for v in np.linspace(v0, v1, 3):
            K.beam((u, v, SLAB), (u, v, top + 1.1), 0.06)
    for a, b in zip(levels, levels[1:]):
        for v in np.linspace(v0, v1, 3):
            K.beam((u0, v, b), (u1, v, b), 0.06)
        for u in np.linspace(u0, u1, 4):
            K.beam((u, v0, b), (u, v1, b), 0.06)
        K.beam((u0, v1, a), (u1, v1, b), 0.06)
    for k, (a, b) in enumerate(zip(levels, levels[1:])):
        ends = (u0 + 0.6, u1 - 0.6) if k % 2 else (u1 - 0.6, u0 + 0.6)
        K.stair((ends[0], v0 + 1.1, a), (ends[1], v0 + 1.1, b), 1.0)
    K.mat("steelD").box((24.5, 33.8, top - 0.1), (u1, 36.0, top))
    K.mat("steel").rail([(24.5, 33.8, top), (u0, 33.8, top)], r=0.03)
    K.rail([(24.5, 36.0, top), (u0, 36.0, top)], r=0.03)
    K.frame()


def mats(K):
    K.mat("pipeB")
    for a, b, c, d in MATS:
        a, b, c, d = V(*a), V(*b), V(*c), V(*d)
        z = height(*a) + 0.07
        rows = max(1, round(np.linalg.norm(d - a) / 1.2))
        for i in range(rows):
            p, q = a + (d - a) * (i + 0.5) / rows, b + (c - b) * (i + 0.5) / rows
            K.beam((*p, z), (*q, z), 1.12, 0.2)
    # second row of sheet piles, north of the tower
    K.mat("rust")
    a, b, n = V(326.7, 92), V(332.9, 124), 54
    d = unit(b - a)
    side = V(d[1], -d[0]) * 0.21
    line = [a + (b - a) * k / n + side * (1 if k % 4 < 2 else -1) for k in range(n + 1)]
    for p, q in zip(line, line[1:]):
        K.beam((*p, YARD), (*q, YARD), 0.05, 1.4)


def gate_mats(K):
    """Plastic mats covered with small pyramids; how thick they and how high the pyramids are is a guess."""
    middle, yaw, (long, wide), (du, dv) = GATE_MATS
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

    def at(u, v, up):
        x, y = middle[0] + c * u - s * v, middle[1] + s * u + c * v
        return (x, y, height(x, y) + up)

    K.mat("gateMat")
    nu, nv = round((long - 0.16) / du), round((wide - 0.16) / dv)
    for u0 in (-long, 0, long):
        for v0 in (-wide / 2, wide / 2):
            a, b = long / 2 - 0.01, wide / 2 - 0.01
            corners = [(u0 - a, v0 - b), (u0 + a, v0 - b), (u0 + a, v0 + b), (u0 - a, v0 + b)]
            K.hexa([at(u, v, -0.05) for u, v in corners] + [at(u, v, 0.02) for u, v in corners])
            points, faces = [], []
            for i in range(2 * nu - 1):
                for j in range(nv - i % 2):
                    u, v = u0 + (i - nu + 1) * du / 2, v0 + (j - (nv - 1 - i % 2) / 2) * dv
                    n = len(points)
                    points += [
                        at(u - du / 2, v, 0.02),
                        at(u, v - dv / 2, 0.02),
                        at(u + du / 2, v, 0.02),
                        at(u, v + dv / 2, 0.02),
                        at(u, v, 0.07),
                    ]
                    faces += [
                        (n, n + 1, n + 4),
                        (n + 1, n + 2, n + 4),
                        (n + 2, n + 3, n + 4),
                        (n + 3, n, n + 4),
                    ]
            K.add(points, faces)


def panel_wall(K, a, b, high=3.4, base=1.3):
    """Precast panels in two rows that lean on each other."""
    a, b = V(*a), V(*b)
    length = math.dist(a, b)
    d = unit(b - a)
    side = V(-d[1], d[0])
    n = round(length / 2.4)
    for k in range(n):
        p, q = a + d * (k * length / n + 0.02), a + d * ((k + 1) * length / n - 0.02)
        z = height(*p) - 0.05
        for s in (-1, 1):
            foot, head = side * s * base / 2, side * s * 0.14
            low = [p + foot, q + foot, q + foot * 0.7, p + foot * 0.7]
            top = [p + head, q + head, q + head * 0.1, p + head * 0.1]
            order = (0, 1, 2, 3) if s < 0 else (1, 0, 3, 2)
            K.hexa([(*low[i], z) for i in order] + [(*top[i], z + high) for i in order])


def walls(K):
    K.mat("wallP")
    for a, b in PANEL_WALLS:
        panel_wall(K, a, b)
    for a, b in BARRIERS:
        a, b, z = V(*a), V(*b), height(*a) - 0.02
        d = unit(b - a)
        side = V(-d[1], d[0])
        rim = ((a, -1), (b, -1), (b, 1), (a, 1))
        K.hexa([(*(p + side * s * w), z + h) for w, h in ((0.3, 0), (0.13, 0.85)) for p, s in rim])
    K.mat("black")
    for a, b in zip(WINDSCREEN, WINDSCREEN[1:]):
        K.beam((*a, 1.7), (*b, 1.7), 0.08, 3.2)


def visitor_building(K):
    """Triangular roof over a room and, in the west, an open porch; behind it the yard with two dark tanks.

    Plan, roof, porch, planters and door are measured; the wall joints and the strip window are a guess."""
    z, under = height(205.3, 35.3), ROOF_Z - 0.5
    K.mat("roofP").prism(ROOF, ROOF_Z - 0.4, ROOF_Z)
    K.mat("concD").prism(ROOF, under, ROOF_Z - 0.4)
    K.mat("freshC").prism(ROOM, z, under)
    for a, b in PORCH:
        K.beam((*a, (z + under) / 2), (*b, (z + under) / 2), 0.35, under - z)
    K.mat("concD")
    for a, b in zip(ROOM, ROOM[1:] + ROOM[:1]):  # joints between the wall panels
        a, b = V(*a), V(*b)
        n = round(math.dist(a, b) / 3)
        for k in range(1, n):
            p = a + (b - a) * k / n
            d = unit(b - a) * 0.02
            K.beam((*(p - d), (z + under) / 2), (*(p + d), (z + under) / 2), 0.03, under - z)
    a, b = V(*ROOM[0]), V(*ROOM[1])
    d = unit(b - a)
    K.mat("steelD").beam((*(a + d * 4.1), z + 1.05), (*(a + d * 5.1), z + 1.05), 0.12, 2.1)
    a, b = V(*PORCH[0][0]), V(*PORCH[0][1])
    K.mat("glass").beam((*(a + (b - a) * 0.15), under - 0.7), (*(a + (b - a) * 0.6), under - 0.7), 0.4, 0.5)
    # conduit, two small cameras and an aerial on the roof
    line = [(205.4, 30.2), (207.3, 33.4), (211, 34.1), (217.4, 35.9), (217.2, 41.3)]
    K.mat("grey").pipe([(*p, ROOF_Z + 0.08) for p in line], 0.05, 6)
    for x, y in ((205.4, 30.1), (214.2, 38.3)):
        K.tube((x, y, ROOF_Z), (x, y, ROOF_Z + 0.9), 0.05, 6)
        K.mat("white").box((x - 0.25, y - 0.18, ROOF_Z + 0.7), (x + 0.35, y + 0.18, ROOF_Z + 1.05))
        K.mat("grey")
    K.tube((211.3, 34.5, ROOF_Z), (211.3, 34.5, ROOF_Z + 2.4), 0.04, 6)
    for h in (1.6, 2.2):
        K.beam((210.6, 34.4, ROOF_Z + h), (212, 34.5, ROOF_Z + h), 0.04)

    for a, b in PLANTERS:
        a, b = V(*a), V(*b)
        d = unit(b - a)
        side = V(-d[1], d[0]) * 0.6
        K.mat("freshC")
        for s in (-1, 1):
            K.beam((*(a + side * s), z + 0.38), (*(b + side * s), z + 0.38), 0.15, 0.76)
        for p in (a, b):
            K.beam((*(p - side), z + 0.38), (*(p + side), z + 0.38), 0.15, 0.76)
        K.mat("mud").beam((*a, z + 0.3), (*b, z + 0.3), 1.1, 0.6)
        rng = np.random.default_rng(3)
        K.mat("grass")
        for t in np.arange(0.5, math.dist(a, b) - 0.3, 0.55):  # shrubs
            p = a + d * t + side * rng.uniform(-0.4, 0.4)
            r = rng.uniform(0.22, 0.36)
            shrub = [(0, r * 0.6), (0.4, r), (0.8, r * 0.7), (1, 0.02)]
            K.lathe((*p, z + 0.55), (*p, z + 0.6 + 2.2 * r), shrub, 7)
    K.mat("grey")
    for x, y in TABLES:
        K.frame((x, y, z), -23)
        K.box((-0.9, -0.38, 0.7), (0.9, 0.38, 0.77))
        for s in (-1, 1):
            K.box((-0.9, s * 0.7 - 0.14, 0.42), (0.9, s * 0.7 + 0.14, 0.47))
            K.box((s * 0.6 - 0.05, -0.7, 0), (s * 0.6 + 0.05, 0.7, 0.42))
        K.frame()
    # painted areas without parking, and the low wall from the roof's tip to the mast
    K.mat("white")
    for corner, along_, across, n in HATCHED:
        for k in range(n):
            a = V(*corner) + V(*across) * k
            b = a + V(*along_) * min(1.0, 0.25 + 0.75 * (n - k) / n)
            K.beam((*a, height(*a) + 0.004), (*b, height(*b) + 0.004), 0.12, 0.01)
    K.mat("concL").beam((192.9, 36.6, z + 0.45), (180, 45.5, z + 0.45), 0.3, 0.9)

    # yard with two tanks, open towards the building
    K.mat("freshC")
    for a, b in zip(TANK_YARD[1:], TANK_YARD[2:] + TANK_YARD[:1]):
        K.beam((*a, z + 1.5), (*b, z + 1.5), 0.3, 3.0)
    K.mat("steelD")
    for x, y in ((227.1, 41.3), (227.8, 37.5)):
        K.lathe((x, y, z), (x, y, z + 3.3), [(0, 1.45), (0.78, 1.45), (0.93, 1.0), (1, 0.05)], 20)
    K.mat("blue")
    for y in (35.9, 36.8):
        K.lathe((224.6, y, z), (224.6, y, z + 1.6), [(0, 0.34), (0.8, 0.34), (0.95, 0.2), (1, 0.05)], 12)
    # generator behind a leaning concrete panel
    K.frame((229.3, 32, z), 16)
    K.mat("dark").box((-2.0, -0.7, 0.1), (2.0, 0.7, 0.4))
    K.mat("concL").box((-1.95, -0.68, 0.4), (1.95, 0.68, 2.1))
    K.mat("steelD")
    for h in np.arange(0.7, 1.8, 0.16):
        for s in (-1, 1):
            K.box((0.7, s * 0.69 - 0.01, h), (1.8, s * 0.69 + 0.01, h + 0.08))
    K.tube((-1.2, 0, 2.1), (-1.2, 0, 2.6), 0.08, 8)
    K.mat("freshC").beam((-0.2, -1.9, 1.35), (3.4, -1.9, 1.35), 0.2, 2.9, V(0, 0.42, 0.9))
    K.frame()
    # drain across the paving
    K.mat("dark")
    for a, b in (((226, 46.6), (241.2, 60.6)), ((241.2, 60.6), (285.6, 61.9))):
        n = round(math.dist(a, b) / 5)
        p = [V(*a) + (V(*b) - V(*a)) * k / n for k in range(n + 1)]
        for q, r in zip(p, p[1:]):
            K.beam((*q, height(*q)), (*r, height(*r)), 0.3, 0.05)
    x, y, h = MAST
    K.mat("concL").tube((x, y, z), (x, y, h), 0.42, 12, 0.2)
    K.mat("grey").beam((x - 0.9, y, h), (x + 0.9, y, h), 0.15)


def open_terrain():
    """Remove the terrain sheet where the trench is dug, if ground.py has been built."""
    hole = pit()
    sides = [(V(*a), V(*b)) for a, b in zip(hole, hole[1:] + hole[:1])]
    low, high = np.min(hole, 0), np.max(hole, 0)
    for o in list(bpy.data.objects):
        if o.type != "MESH" or not o.parent or o.parent.name != "GRP_site":
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)

        def near(f):
            x, y = [v.co.x for v in f.verts], [v.co.y for v in f.verts]
            return max(x) > low[0] and min(x) < high[0] and max(y) > low[1] and min(y) < high[1]

        if any(near(f) for f in bm.faces):
            for a, b in sides:
                d = unit(b - a)
                faces = [f for f in bm.faces if near(f)]
                parts = {e for f in faces for e in f.edges} | {v for f in faces for v in f.verts}
                bmesh.ops.bisect_plane(
                    bm, geom=faces + list(parts), plane_co=(*a, 0), plane_no=(d[1], -d[0], 0)
                )
            gone = [f for f in bm.faces if near(f) and inside(f.calc_center_median(), hole)]
            bmesh.ops.delete(bm, geom=gone, context="FACES")
            bm.to_mesh(o.data)
        bm.free()


def build():
    K = Kit("GRP_pad1")
    yard(K)
    heaps(K)
    trench(K)
    frame(K)
    mats(K)
    gate_mats(K)
    walls(K)
    visitor_building(K)
    open_terrain()
    return K.done()
