"""Public elevation and imagery -> work/sat/terrain.npz, the compact terrain that ground.py builds.

uv run --python 3.11 --with rasterio --with numpy --with opencv-python-headless \
    python scripts/make_terrain.py DATA_DIR [--stills DIR] [--debug labels.png]

You only need this to change the terrain; building the scene needs numpy and bpy alone.
DATA_DIR holds cut-outs of about 5 x 4 km around the pad (do not commit them):
- dem2022.tif    USGS 3DEP 1 m bare-earth lidar DEM (2022), metres NAVD88, EPSG:26914, public domain
                 https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/TX_LowerRioGrande_D22/TIFF/
                 USGS_1M_14_x68y288_TX_LowerRioGrande_D22.tif
- naip2024.tif   USDA NAIP 0.6 m, October 2024, bands R G B NIR, EPSG:26914, public domain
                 https://planetarycomputer.microsoft.com/api/stac/v1/collections/naip/items/
                 tx_m_2509707_ne_14_060_20241014
- s2_visual.tif, s2_nir.tif   Sentinel-2 L2A, 1 December 2026, 10 m, true colour and band B08
                 https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/
                 S2B_14RPP_20261201_0_L2A (assets visual, nir)
                 (contains modified Copernicus Sentinel data 2026)
--stills takes frames f300.png, f500.png and f700.png of the video (960x540). They place the creeks
and standing water in the part of the lagoon the drone sees; without them it falls back to the Sentinel rule.

What comes from where
- Coast: water index of the Sentinel scene. NAIP 2024 gives the same line within 2 m (median).
  Breakers are the whitewater of that one scene.
- Graded ground: the bright area in Sentinel, cut along the silt fence traced from the video.
- Ridges, dunes, flats: heights from the DEM, cover from Sentinel sharpened with the DEM and NAIP.
- Lagoon: the video shows dark mud with thin creeks and a few sheets of water; standing_water() finds both in
  the stills. Outside their view only NDWI above 0.5 counts as standing water, which is the band that is still
  blue in the video. The strip behind the tower and booster is never seen: creeks stop there.

Heights: z = NAVD88 - z0 (see GEO). That puts the tidal flats at -0.85, but the traced objects at the pad
stand on ground at -1.4. Graded ground is therefore flat at -1.4, and the land around it is lowered by 0.55 m
at the edge of the graded area, fading to nothing 250 m out. The DEM is never used inside the pad or graded
area.
Beyond the DEM the coast strip is continued in a straight line for 2.5 km each way: that part is a guess.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/scripts/models3")
from site_plan import FENCE, KERBED, LOT, LOT_GRAVEL, LOT_PONDS, PAD, RAMP, ROAD, ROUNDABOUT  # noqa: E402

CLASSES = ["sea", "beach", "sand", "soil", "scrub", "grass", "mud", "pond", "fill", "foam"]
SEA, BEACH, SAND, SOIL, SCRUB, GRASS, MUD, POND, FILL, FOAM = range(10)
PX = 2.0  # working grid, metres
E0, E1 = -2200.0, 2820.0
N0, N1 = -2330.0, 2140.0  # edge of the DEM and Sentinel cut-outs
FAR_N0, FAR_N1 = -4830.0, 4640.0  # coast strip continued to here
SEA_Z = -1.15  # about NAVD88 +0.1 m, close to mean sea level on this coast
GROUND_Z = -1.4  # level the traced objects near the pad stand on
PAD_SHIFT = -0.55
RE = 6.371e6
# Model frame <-> UTM 14N: xy = R @ (utm - origin), R turns by angle_deg. Origin read off the tower base in
# NAIP (about +-10 m), angle checked with the sun (+-0.3 deg), z0 makes the DEM highway match the model road
# (+-0.3 m).
GEO = {
    "origin_E": 684356.2032704613,
    "origin_N": 2876636.104804744,
    "angle_deg": 23.753412240780268,
    "z0_navd88_m": 1.2537955045700073,
}


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, metres):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), metres / PX)


def guided(guide, a, radius, eps):
    """Guided filter: detail of `guide`, values of `a`."""
    k = (2 * int(radius / PX) + 1,) * 2

    def mean(q):
        return cv2.boxFilter(q.astype(np.float32), -1, k)

    mg, ma = mean(guide), mean(a)
    s = (mean(guide * a) - mg * ma) / (mean(guide * guide) - mg * mg + eps)
    return mean(s) * guide + mean(ma - s * mg)


class Grid:
    """North-up grid in UTM metres relative to the model origin."""

    def __init__(g, geo):
        t = np.radians(geo["angle_deg"])
        g.R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        g.geo = geo
        g.shape = int((N1 - N0) / PX), int((E1 - E0) / PX)
        g.n1 = N1
        g.axes()

    def axes(g):
        g.e = E0 + PX * (np.arange(g.shape[1]) + 0.5)
        g.n = g.n1 - PX * (np.arange(g.shape[0]) + 0.5)
        g.E, g.N = np.meshgrid(g.e, g.n)
        g.X = g.E * g.R[0, 0] + g.N * g.R[0, 1]
        g.Y = g.E * g.R[1, 0] + g.N * g.R[1, 1]

    def read(g, path, band, how, nodata=None):
        out = np.full(g.shape, np.nan, np.float32)
        tr = from_origin(g.geo["origin_E"] + E0, g.geo["origin_N"] + N1, PX, PX)
        with rasterio.open(path) as r:
            # Sentinel is WGS84 / UTM 14N, the rest NAD83 / UTM 14N: 1-2 m apart, below its pixel size
            reproject(
                rasterio.band(r, band),
                out,
                dst_transform=tr,
                dst_crs=r.crs,
                src_nodata=r.nodata if nodata is None else nodata,
                dst_nodata=np.nan,
                resampling=how,
            )
        return out

    def pix(g, xy):
        en = np.asarray(xy, float) @ g.R
        return np.stack([(en[:, 0] - E0) / PX - 0.5, (g.n1 - en[:, 1]) / PX - 0.5], -1)

    def mask(g, xy):
        m = np.zeros(g.shape, np.uint8)
        cv2.fillPoly(m, [np.round(g.pix(xy) * 16).astype(np.int32)], 1, shift=4)
        return m > 0

    def dist(g, xy, closed=False):
        """Distance in metres to a polyline."""
        m = np.ones(g.shape, np.uint8)
        cv2.polylines(m, [np.round(g.pix(xy) * 16).astype(np.int32)], closed, 0, 1, shift=4)
        return cv2.distanceTransform(m, cv2.DIST_L2, 5) * PX

    def sample(g, a, en, how=cv2.INTER_LINEAR):
        u = ((en[:, 0] - E0) / PX - 0.5).astype(np.float32)
        v = ((g.n1 - en[:, 1]) / PX - 0.5).astype(np.float32)
        # cv2.remap wants fewer than 32768 rows
        k = 30000
        p = [
            cv2.remap(a, u[i : i + k, None], v[i : i + k, None], how, borderMode=cv2.BORDER_REPLICATE)[:, 0]
            for i in range(0, len(u), k)
        ]
        return np.concatenate(p)


def to_mask_dist(m):
    return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * PX


def to_road(g):
    """Distance in metres to the middle of the road; on the roundabout as at the road's edge, 5"""
    return np.minimum(g.dist(ROAD), to_mask_dist(g.mask(ROUNDABOUT)) + 5)


def nearest_fill(a, valid):
    """Replace invalid cells by the nearest valid value."""
    _, lab = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    table = np.zeros(lab.max() + 1, a.dtype)
    table[lab[valid]] = a[valid]
    return table[lab]


def video_layers(g, z, stills):
    """Each still laid over the ground (blue, green, red); nan where tower, booster or steam hide it."""
    cams = json.load(open(ROOT + "/work/w3/cams.json"))
    layers = []
    # frame, columns hidden by tower and booster, first usable row, last usable column
    for f, hidden, top, right in (
        (300, (345, 515), 190, 957),
        (500, (330, 520), 60, 330),
        (700, (325, 500), 0, 330),
    ):
        c = cams[str(f)]
        im = cv2.imread(f"{stills}/f{f}.png").astype(np.float32)
        p = (
            np.stack([g.X, g.Y, z - (g.X**2 + g.Y**2) / (2 * RE), np.ones_like(g.X)], -1)
            @ np.array(c["Rt"]).T
        )
        d = -p[..., 2]
        u = (c["cx"] + c["f"] * p[..., 0] / d).astype(np.float32)
        v = (c["cy"] - c["f"] * p[..., 1] / d).astype(np.float32)
        steam = (cv2.boxFilter(im.min(-1), -1, (25, 25)) > 120).astype(np.float32)
        steam = cv2.remap(cv2.dilate(steam, np.ones((15, 15))), u, v, cv2.INTER_LINEAR)
        ok = (d > 1) & (u > 2) & (u < right) & (v > top) & (v < 530) & (g.Y > 150) & (steam < 0.01)
        ok &= ~((u > hidden[0]) & (u < hidden[1]))
        # near the pad, buildings hide the ground right of the tower
        ok &= (u < hidden[0]) | (g.Y > 300)
        if f == 700:
            ok &= g.Y < 520
        layers.append(np.where(ok[..., None], cv2.remap(im, u, v, cv2.INTER_LINEAR), np.nan))
    return layers


def line_contrast(a, ok, width, gap, length=26):
    """How far `a` on the best straight line through each cell is above both strips `gap` metres beside it."""
    half = int((length / 2 + gap) / PX)
    y, x = np.mgrid[-half : half + 1, -half : half + 1] * PX
    a, ok = np.where(ok, a, 0).astype(np.float32), ok.astype(np.float32)
    best = np.zeros(a.shape, np.float32)
    for t in np.arange(16) * np.pi / 16:
        along, across = x * np.cos(t) + y * np.sin(t), y * np.cos(t) - x * np.sin(t)
        means = []
        for offset, reach in ((0, width / 2), (gap, 2), (-gap, 2)):
            k = ((np.abs(along) <= length / 2) & (np.abs(across - offset) <= reach)).astype(np.float32)
            part = cv2.filter2D(ok, -1, k / k.sum())
            # a strip that is mostly out of sight says nothing
            means.append(
                np.where(part > 0.5, cv2.filter2D(a, -1, k / k.sum()) / np.maximum(part, 0.5), np.nan)
            )
        best = np.fmax(best, means[0] - np.maximum(means[1], means[2]))
    return best


def standing_water(g, lab, layers):
    """Sort the lagoon in view into mud and water; its outline stays as it is.

    Water is a sheet (blue and brighter than the mud over at least 500 m2) or a creek: a thin line, 40 m or
    longer, that is bluer and brighter than the ground on both sides. Short bright patches are sheen on wet
    mud, not pools."""
    lagoon = np.isin(lab, (MUD, POND)) & (g.E < 560) & (g.Y > 150)
    line = np.zeros(g.shape, np.float32)
    sheet, seen = np.zeros(g.shape, bool), np.zeros(g.shape, bool)
    for a in layers:
        ok = ~np.isnan(a[..., 0]) & (g.E < 600)
        a = np.nan_to_num(a)

        def soft(q, metres):
            return blur(np.where(ok, q, 0), metres) / np.maximum(blur(ok, metres), 1e-3)

        light = np.log(np.maximum(a[..., 0], 8))
        blue = (a[..., 0] - a[..., 2]) / (a[..., 0] + a[..., 2] + 1)
        wide = ok & (soft(blue, 4) > 0.27) & (soft(light, 4) > np.median(light[ok & lagoon]) + 0.35)
        sheet = np.where(ok, wide, sheet)
        signal = soft(0.6 * light + 1.5 * blue, 1.2)
        found = np.maximum(line_contrast(signal, ok, 3, 9), line_contrast(signal, ok, 8, 15))
        line = np.maximum(line, np.where(ok & (soft(blue, 1.5) > 0.1), found, 0))
        seen |= ok

    def parts(m):
        n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        st[0] = 0  # the background
        return n, cc, st[:, cv2.CC_STAT_AREA] * PX * PX, np.hypot(st[:, 2], st[:, 3]) * PX

    sheet = cv2.morphologyEx(sheet.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
    _, cc, area, _ = parts(sheet)
    water = (area > 500)[cc]
    line[~lagoon] = 0
    n, cc, area, long = parts(line > 0.11)
    strong = np.bincount(cc[line > 0.22], minlength=n) >= 6
    # the contrast spreads past the banks: keep its crest
    water |= (strong & (long > 40))[cc] & (line > 0.72 * cv2.dilate(line, np.ones((5, 5))))
    water = lagoon & np.where(seen, blur(water, 1.3) > 0.45, lab == POND)
    # what is left of pools cut by the edge of the view, and pinholes
    _, cc, area, _ = parts(water)
    water = (area > 80)[cc]
    _, cc, area, _ = parts(lagoon & ~water)
    water |= lagoon & (area < 80)[cc]
    lab = lab.copy()
    lab[lagoon] = np.where(water, POND, MUD)[lagoon]
    return lab


def shoreline(g, s2):
    """East coordinate of the water's edge for every row of the grid."""
    green, nir = s2[..., 1] / 255 * 3558, s2[..., 3]

    def soft(a):
        return cv2.GaussianBlur(np.nan_to_num(a), (0, 0), 2, sigmaY=12)

    wet = soft(green) > soft(nir)
    # start on land: the last long dry run before the open sea
    e = np.zeros(g.shape[0])
    for i, row in enumerate(wet):
        j = len(row) - 1
        dry = np.convolve(~row, np.ones(10), "same") >= 10
        while j > 0 and not dry[j]:
            j -= 1
        e[i] = g.e[min(j + 5, len(row) - 1)]
    k = 41
    e = np.array([np.median(e[max(0, i - k) : i + k]) for i in range(len(e))])
    pad = np.pad(e, 60, mode="reflect", reflect_type="odd")
    w = np.exp(-0.5 * (np.arange(-60, 61) / 20.0) ** 2)
    return np.convolve(pad, w / w.sum(), "valid")


def classify(g, dem, naip, s2, layers):
    red, green, nir = s2[..., 0] / 255 * 3558, s2[..., 1] / 255 * 3558, s2[..., 3]
    lum = s2[..., :3].mean(-1)
    form = np.clip(dem, -1.4, 0.3)

    def sharp(a):
        return guided(form, np.nan_to_num(a), 16, 0.002)

    wet = sharp((green - nir) / (green + nir + 1))
    veg = sharp((nir - red) / (nir + red + 1))
    bright = sharp(lum)
    has = blur(~np.isnan(naip[..., 0]), 1) > 0.99
    n = np.nan_to_num(naip)
    nveg = blur((n[..., 3] - n[..., 0]) / (n[..., 3] + n[..., 0] + 1), 3)
    nlum = blur(n[..., :3].mean(-1), 3)

    lab = np.full(g.shape, SOIL, np.uint8)
    lab[((veg > 0.1) & (dem > -0.62)) | (veg > 0.3) | (dem > 0.0)] = SCRUB
    lab[has & (nveg > 0.03) & (nlum < 145) & (dem > -0.75)] = SCRUB
    lab[(lab == SCRUB) & (veg > 0.4)] = GRASS
    lab[(bright > 95) & (veg < 0.2)] = SAND
    lab[has & (nlum > 168) & (nveg < 0.03) & (bright > 62)] = SAND
    lab[(dem < -1.05) | ((wet > 0.08) & (dem < -0.7))] = MUD
    # between the road and the lagoon frame 300 shows dark mud as far south as the buildings let you see
    lab[(dem < -0.72) & (g.E > 20) & (g.E < 560) & (g.N > 110) & (g.N < 420)] = MUD
    # NDWI above 0.5 is blue standing water in the video; flooded flats below that had drained
    lab[(blur((green - nir) / (green + nir + 1), 3) > 0.5) & (dem < -0.9)] = POND
    if layers:
        vid = np.full((*g.shape, 3), np.nan, np.float32)
        for a in layers:
            vid = np.where(np.isnan(a), vid, a)
        seen = ~np.isnan(vid[..., 0])
        v = np.nan_to_num(vid)
        blue = (v[..., 0] - v[..., 2]) / (v[..., 0] + v[..., 2] + 1)

        def soft(m):
            return blur(np.where(seen, blue, 0), m) / np.maximum(blur(seen, m), 1e-3)

        # this only settles the outline of the lagoon: standing_water() sorts mud and water inside it
        line = soft(1.2) - soft(14)
        flat = seen & (dem < -0.75) & (g.E < 560)
        water = (soft(1.2) > 0.25) | ((line > 0.035) & (soft(1.2) > 0.1))
        dark = v.mean(-1) < 105
        lab[flat & (dark | (dem < -1.05))] = MUD
        lab[flat & water] = POND
    return lab


def blob(c, r, seed, sq, yaw, n=28):
    ph = np.random.default_rng(seed).random(4) * 6.28
    a = 2 * np.pi * np.arange(n) / n
    q = r * (1 + 0.22 * np.sin(2 * a + ph[0]) + 0.14 * np.sin(3 * a + ph[1]) + 0.08 * np.sin(5 * a + ph[2]))
    x, y, t = q * np.cos(a) * sq[0], q * np.sin(a) * sq[1], np.radians(yaw)
    return np.stack([c[0] + x * np.cos(t) - y * np.sin(t), c[1] + x * np.sin(t) + y * np.cos(t)], -1)


def graded_area(g, s2):
    """Bright graded ground joined to the pad."""
    lum = blur(np.nan_to_num(s2[..., :3].mean(-1)), 3)
    pad = g.mask(PAD)
    m = ((lum > 185) & (g.E < 620) & (g.E > -160) & (g.N < 230)) | pad
    m &= ~((to_road(g) < 10) & ~pad)

    def morph(m, op, metres):
        k = int(metres / PX) | 1
        return (
            cv2.morphologyEx(m.astype(np.uint8), op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        )

    m = morph(m, cv2.MORPH_CLOSE, 50)
    m = morph(m, cv2.MORPH_OPEN, 36) | pad
    # the pad's west side ends in a wall
    m &= pad | ~g.mask([(-113, 109), *PAD[1:6], (-24, -61), (-260, -61), (-260, 109)])
    _, cc = cv2.connectedComponents(m.astype(np.uint8))
    m = cc == cc[tuple(np.round(g.pix([(0, 0)])[0][::-1]).astype(int))]
    # keep only the outside as "not graded": the rest is shadows and buildings of the old pad
    n, cc, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    if n > 2:
        m = cc != 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    # west of the silt fence and of the pad's front corner is untouched soil in the video
    line = [(-24, -61), (-3, -70.5), *FENCE]
    m &= ~g.mask([*line, (30, -260), (-200, -260), (-200, -61)])
    m |= g.mask([*line, (100, -190), (100, -40), (18, -58), (14.4, -52.2), (-4, -46.6)])
    return m | pad


def tidy(lab, d):
    """Smooth class edges and drop specks; both get coarser with distance."""
    out = lab.copy()
    for lo, metres, area in ((0, 1.3, 24), (620, 3.0, 160), (1200, 6.0, 900)):
        s = np.stack([blur(lab == c, metres) for c in range(len(CLASSES))], -1)
        q = s.argmax(-1).astype(np.uint8)
        keep = np.ones(lab.shape, bool)
        for c in range(len(CLASSES)):
            _, cc, st, _ = cv2.connectedComponentsWithStats((q == c).astype(np.uint8), connectivity=4)
            keep &= (cc == 0) | (st[cc, cv2.CC_STAT_AREA] * PX * PX >= area)
        q = nearest_fill(q, keep)
        out[d >= lo] = q[d >= lo]
    return out


def natural_heights(g, dem):
    """The DEM without the highway and the north lot, which the model places 8-17 m away from the DEM's."""
    m = (to_road(g) < 32) | (to_mask_dist(g.mask(LOT)) < 24)
    k = 4
    small = cv2.resize(dem, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    fill = cv2.inpaint(small, cv2.dilate(ms, np.ones((3, 3))), 5, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, (dem.shape[1], dem.shape[0]), interpolation=cv2.INTER_LINEAR)
    w = smoothstep(0, 8, to_mask_dist(m))
    return fill * (1 - w) + dem * w


def bake(g, dem, lab, graded):
    """Final heights and, for every cell, the level of the nearest water."""
    z = blur(natural_heights(g, dem), 2.2)
    wet = lab == POND
    n, cc, st, _ = cv2.connectedComponentsWithStats(wet.astype(np.uint8), connectivity=8)
    order = np.argsort(cc[wet], kind="stable")
    parts = np.split(z[wet][order], np.cumsum(np.bincount(cc[wet], minlength=n)[1:])[:-1])
    level = np.array([0.0] + [np.percentile(p, 20) - 0.08 if len(p) else 0.0 for p in parts], np.float32)
    water = nearest_fill(level[cc], wet)
    z = np.where(wet, water, z)
    d = to_mask_dist(graded)
    shift = PAD_SHIFT * (1 - smoothstep(0, 250, d))
    z = GROUND_Z + (z + shift - GROUND_Z) * smoothstep(0, 15, d)
    water = np.where(d > 15, water + shift, np.minimum(water + shift, GROUND_Z + 0.02))
    # banks: road shoulder, slab edges without a kerb, and the foot of the north lot
    rd = to_road(g)
    dry = ~wet
    bank = np.where(rd < 9.5, 9.0, -0.17 - (rd - 9.5) * 0.09)
    z = np.where(dry, np.maximum(z, np.minimum(bank, -0.17)), z)
    z = np.where(rd < 40, np.minimum(z, -0.17 + np.maximum(rd - 9.5, 0) * 0.06), z)
    pad = g.mask(PAD)
    front = min(g.dist([PAD[i], PAD[i + 1]]).min() for i in KERBED + RAMP)
    assert front == 0
    kerb = np.min([g.dist([PAD[i], PAD[i + 1]]) for i in KERBED + RAMP], 0)
    free = [i for i in range(len(PAD)) if i not in KERBED + RAMP]
    edge = np.min([g.dist([PAD[i], PAD[(i + 1) % len(PAD)]]) for i in free], 0)
    slope = np.where(edge < kerb, -0.12 - np.maximum(edge - 1.5, 0) * 0.13, -9)
    z = np.where(dry & (~pad | (edge < 6)), np.maximum(z, slope), z)
    z = np.where(pad & (edge >= 6), GROUND_Z, z)
    lot = to_mask_dist(g.mask(LOT))
    z = np.where(dry, np.maximum(z, -0.14 - np.maximum(lot - 1.5, 0) * 0.12), z)  # banks up to the slab
    z = np.where(lot < 4, np.clip(z, -1.25, -0.12), z)
    z = np.where(g.mask(LOT_GRAVEL), -0.17, z)
    # sea and beach
    z = np.where((lab == SEA) | (lab == FOAM), SEA_Z, z)
    z = np.where(lab == BEACH, np.maximum(z, SEA_Z + 0.04), z)
    return z.astype(np.float32), water.astype(np.float32)


def extend_coast(g, shore, layers):
    """Continue the strip next to the sea past the DEM, parallel to the coast; plain soil further inland."""
    k0, k1 = int((FAR_N1 - N1) / PX), int((N0 - FAR_N0) / PX)
    fit = 400
    y = np.arange(fit)
    a = np.polyfit(y, shore[:fit], 1)
    b = np.polyfit(y, shore[-fit:], 1)
    top = np.polyval(a, np.arange(-k0, 0)) + shore[0] - np.polyval(a, 0)
    bot = np.polyval(b, np.arange(fit, fit + k1)) + shore[-1] - np.polyval(b, fit - 1)
    new = np.concatenate([top, shore, bot])
    out = []
    for q, inland in layers:
        rows = []
        for part, src, s0 in ((top, q[:40], shore[0]), (None, q, 0), (bot, q[-40:], shore[-1])):
            if part is None:
                rows.append(q)
                continue
            # typical cross-section: the most common class, or the median height
            count = [(src == c).sum(0) for c in range(len(CLASSES))]
            mean = np.argmax(count, 0).astype(q.dtype) if q.dtype == np.uint8 else np.median(src, 0)
            j = np.clip(
                np.round((g.e[None] - part[:, None] + s0 - E0) / PX - 0.5).astype(int), 0, len(g.e) - 1
            )
            t = mean[j]
            t[g.e[None] < part[:, None] - 750] = inland
            rows.append(t)
        out.append(np.concatenate(rows))
    g.shape = out[0].shape
    g.n1 = N1 + k0 * PX
    g.axes()
    return new, out


def trace(lab):
    """Split the class borders of a label grid into chains that meet at junctions: (corners, left, right)."""
    h, w = lab.shape
    nb = {}
    i, j = np.nonzero(lab[:-1] != lab[1:])  # border between row i and i+1
    for a, b in zip((i + 1).tolist(), j.tolist()):
        nb.setdefault((a, b), []).append((a, b + 1))
        nb.setdefault((a, b + 1), []).append((a, b))
    i, j = np.nonzero(lab[:, :-1] != lab[:, 1:])
    for a, b in zip(i.tolist(), (j + 1).tolist()):
        nb.setdefault((a, b), []).append((a + 1, b))
        nb.setdefault((a + 1, b), []).append((a, b))

    def sides(p, q):
        """Classes left and right of p -> q, seen with north up."""
        (a, b), (c, d) = p, q
        if a == c:
            up, dn = lab[a - 1, min(b, d)], lab[a, min(b, d)]
            return (up, dn) if d > b else (dn, up)
        le, ri = lab[min(a, c), b - 1], lab[min(a, c), b]
        return (ri, le) if c > a else (le, ri)

    done = set()
    chains = []

    def walk(p, q):
        c = [p, q]
        done.add((p, q))
        done.add((q, p))
        while len(nb[q]) == 2 and q != c[0]:
            r = nb[q][0] if nb[q][1] == p else nb[q][1]
            if (q, r) in done:
                break
            p, q = q, r
            done.add((p, q))
            done.add((q, p))
            c.append(q)
        chains.append((np.array(c, float), *sides(c[0], c[1])))

    for p in [p for p, q in nb.items() if len(q) != 2]:
        for q in nb[p]:
            if (p, q) not in done:
                walk(p, q)
    for p in nb:
        for q in nb[p]:
            if (p, q) not in done:
                walk(p, q)
    return chains


def smooth_chain(c, sigma):
    if len(c) < 5:
        return c
    k = min(int(3 * sigma), len(c) - 2)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    if (c[0] == c[-1]).all():
        p = np.concatenate([c[:-1][-k:], c[:-1], c[: k + 1]])
        q = np.stack([np.convolve(p[:, i], w, "valid") for i in (0, 1)], -1)[: len(c)]
        q[-1] = q[0]
        return q
    p = np.pad(c, ((k, k), (0, 0)), mode="reflect", reflect_type="odd")
    q = np.stack([np.convolve(p[:, i], w, "valid") for i in (0, 1)], -1)
    q[0], q[-1] = c[0], c[-1]
    return q


def simplify(c, tol):
    """Douglas-Peucker with a tolerance per point."""
    keep = np.zeros(len(c), bool)
    keep[0] = keep[-1] = True
    todo = [(0, len(c) - 1)]
    if (c[0] == c[-1]).all():
        m = int(np.argmax(((c - c[0]) ** 2).sum(1)))
        keep[m] = True
        todo = [(0, m), (m, len(c) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        p, d = c[a + 1 : b] - c[a], c[b] - c[a]
        t = np.clip(p @ d / max(d @ d, 1e-9), 0, 1)
        q = np.hypot(*(p - t[:, None] * d).T) / tol[a + 1 : b]
        m = int(np.argmax(q))
        if q[m] > 1:
            keep[a + 1 + m] = True
            todo += [(a, a + 1 + m), (a + 1 + m, b)]
    return c[keep]


def spread(g, z, lab, reach, border):
    """Points that follow the relief: quadtree cells are split while they misfit the heights."""
    top = 256.0
    cells = np.stack(
        np.meshgrid(np.arange(E0, E1 - 1, top), np.arange(g.n1 - PX * g.shape[0], g.n1 - 1, top)), -1
    ).reshape(-1, 2)
    size = top
    out = []
    while len(cells):
        u = np.array([(0, 0), (1, 0), (0, 1), (1, 1)]) * size
        corner = np.stack([g.sample(z, cells + o) for o in u], -1)
        t = (np.arange(1, 8, 2) / 8).tolist()
        err = np.zeros(len(cells))
        for a in t:
            for b in t:
                flat = corner @ np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
                err = np.maximum(err, np.abs(g.sample(z, cells + np.array([a, b]) * size) - flat))
        mid = cells + size / 2
        r = g.sample(reach, mid)
        least = np.select([r < 380, r < 900, r < 1900], [4, 8, 16], 32)
        split = (err > 0.03 + 0.00004 * r) & (size > least) | (size > np.maximum(48, 0.2 * r))
        keep = cells[~split]
        out.append(np.concatenate([np.c_[keep + o, np.full(len(keep), size)] for o in u]))
        cells = np.concatenate([cells[split] + o / 2 for o in u])
        size /= 2
    p = np.concatenate(out)
    p = p[np.lexsort((p[:, 2], p[:, 0], p[:, 1]))]
    p = p[np.r_[True, (np.diff(p[:, :2], axis=0) != 0).any(1)]]
    lo, hi = np.array([E0 + 5, g.n1 - PX * g.shape[0] + 5]), np.array([E1 - 5, g.n1 - 5])
    p = p[((p[:, :2] > lo) & (p[:, :2] < hi)).all(1)]
    p = p[g.sample(border, p[:, :2]) > np.minimum(0.4 * p[:, 2], 6)]
    return p[:, :2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="folder with the four .tif files")
    ap.add_argument("--stills")
    ap.add_argument("--debug")
    o = ap.parse_args()
    g = Grid(GEO)
    dem = g.read(o.data + "/dem2022.tif", 1, Resampling.average) - GEO["z0_navd88_m"]
    dem = np.where(np.isnan(dem), -2.26, dem).astype(np.float32)
    naip = np.stack([g.read(o.data + "/naip2024.tif", b, Resampling.average, 0) for b in (1, 2, 3, 4)], -1)
    s2 = [g.read(o.data + "/s2_visual.tif", b, Resampling.cubic) for b in (1, 2, 3)]
    s2 = np.stack([*s2, g.read(o.data + "/s2_nir.tif", 1, Resampling.cubic)], -1)

    shore = shoreline(g, s2)
    layers = video_layers(g, np.clip(dem, -1.3, 3), o.stills) if o.stills else []
    lab = classify(g, dem, naip, s2, layers)
    out_to_sea = g.E - shore[:, None]
    # beach: from the water's edge up to the foot of the dunes
    low = cv2.GaussianBlur(dem, (0, 0), 2, sigmaY=20) < 0.75
    dune = np.where(~low & (out_to_sea < -12), g.E, -1e9).max(1)
    toe = np.clip(dune, shore - 60, shore - 16)
    toe = np.convolve(np.pad(toe, 30, mode="edge"), np.ones(61) / 61, "valid")
    lab[(out_to_sea <= 0) & (g.E > toe[:, None])] = BEACH
    graded = graded_area(g, s2)
    pad = g.mask(PAD)
    rd = to_road(g)
    lab[(rd < 15) & (out_to_sea < -20)] = SAND
    lab[graded] = FILL
    # seen in the video beside the pad: the west pond, the puddle under the east kerb, wet ground by the fence
    lab[g.mask(blob((-104, 18), 30, 1, (0.8, 1.3), 20)) & ~pad] = POND
    lab[g.mask(blob((90, 24), 9, 2, (0.6, 1.6), -43)) & ~pad] = POND
    fence_side = g.mask([(-3, -70.5), *FENCE, (30, -260), (-200, -260), (-200, -61)])
    near_soil = fence_side | (g.X < -24) & (g.Y < 20)  # brown soil, not sand, in frames 1 and 150
    near_soil &= (g.X > -130) & (g.Y > -200)
    lab[near_soil & (lab == SAND)] = SOIL
    lab[g.mask(blob((8, -158), 26, 3, (1.4, 0.8), 0)) & fence_side] = MUD
    lab[g.mask(blob((3, -158), 11, 4, (1.6, 0.8), 10)) & fence_side] = POND
    lab[out_to_sea > 0] = SEA
    # breakers as they were on the Sentinel date
    white = blur(np.nan_to_num(s2[..., 0]), 4) > 88
    lab[(out_to_sea > 0) & (out_to_sea < 160) & white] = FOAM

    near = np.hypot(g.X, g.Y)
    near = np.where(
        (g.Y > 0) & (np.abs(g.X + 17) < 0.28 * (g.Y + 390)), 0.6 * near, near
    )  # in the drone's view
    lab = tidy(lab, near)
    if layers:
        lab = standing_water(g, lab, layers)
    # the ponds around the Starhopper lot with scrub on their banks and dry mud beyond, from an aerial photo
    ponds = np.any([g.mask(p) for p in LOT_PONDS], 0)
    lot, to_lot, to_pond = g.mask(LOT), to_mask_dist(g.mask(LOT)), to_mask_dist(ponds)
    lab[(to_lot < 40) & (lab == POND)] = MUD
    dry = to_pond < 17 + 5 * np.sin(g.X / 9) + 4 * np.sin(g.Y / 6 + g.X / 17)
    lab[(lab == MUD) & (dry | (to_lot < 38) & (g.Y < 215))] = SCRUB  # brown, not the dark wet mud further out
    lab[g.mask(LOT_GRAVEL)] = SOIL
    lab[(rd > 15) & ((to_pond < 4) | (to_pond < 14) & (to_lot < 7)) & ~lot] = SCRUB
    lab[ponds & ~lot] = POND
    z, water = bake(g, dem, lab, graded)
    shore, (lab, z, water) = extend_coast(g, shore, ((lab, SOIL), (z, -0.6), (water, -1.3)))
    reach = np.hypot(g.X, g.Y).astype(np.float32)
    reach = np.where((g.Y > 0) & (np.abs(g.X + 17) < 0.28 * (g.Y + 390)), 0.6 * reach, reach).astype(
        np.float32
    )

    # one ring of the far classes, so that the borders close
    rim = np.pad(lab, 1, mode="edge")
    edge = np.ones(rim.shape, bool)
    edge[1:-1, 1:-1] = False
    rim[edge & (rim == FOAM)] = SEA
    rim[edge & (rim != SEA) & (rim != BEACH)] = SOIL
    chains = []
    for c, left, right in trace(rim):
        c = np.stack([E0 + (c[:, 1] - 1) * PX, g.n1 - (c[:, 0] - 1) * PX], -1)
        r = g.sample(reach, c)
        c = smooth_chain(c, 1.6 if r.min() < 500 else 2.5)
        tol = np.clip(0.35 + 0.0016 * (r - 200), 0.35, 5)
        c = simplify(c, tol)
        chains.append((c, left, right))
        # the coast runs on to the horizon
        for i in (0, -1):
            n = c[i][1]
            top, bot = n > g.n1 + 1, n < g.n1 - PX * g.shape[0] - 1
            if top or bot:
                a = shore[0] - shore[200] if top else shore[-1] - shore[-201]
                u = np.array([a, 200 * PX if top else -200 * PX]) / np.hypot(a, 200 * PX)
                s = np.array([0, 1500, 4000, 9000, 16000, 25000, 38000, 55000])
                far = c[i] + s[:, None] * u
                chains.append((far, left, right) if i else (far, right, left))

    border = np.ones(lab.shape, np.uint8)
    border[:-1][lab[:-1] != lab[1:]] = 0
    border[:, :-1][lab[:, :-1] != lab[:, 1:]] = 0
    border = cv2.distanceTransform(border, cv2.DIST_L2, 5) * PX
    pts = spread(g, z, lab, reach, border)
    ang, rad = np.meshgrid(np.arange(48) * 2 * np.pi / 48, np.geomspace(7000, 58000, 12))
    pts = np.concatenate([pts, np.stack([rad * np.cos(ang), rad * np.sin(ang)], -1).reshape(-1, 2)])

    # vertices: chain points (junctions shared) followed by the free points
    index, xy, runs, lengths = {}, [], [], []
    wetz = {}
    for c, left, right in chains:
        ids = []
        for p in np.round(c * 10).astype(int).tolist():
            k = index.setdefault(tuple(p), len(xy))
            if k == len(xy):
                xy.append(p)
            ids.append(k)
            if POND in (left, right):
                wetz.setdefault(k, "pond")
            if SEA in (left, right) or FOAM in (left, right):
                wetz[k] = "sea"
        ids = [a for a, b in zip(ids, ids[1:] + [None]) if a != b]
        if len(ids) > 1:
            runs += ids
            lengths.append((len(ids), left, right))
    xy = np.concatenate([np.array(xy), np.round(pts * 10).astype(int)])
    en = xy / 10
    inside = (np.abs(en[:, 0] - (E0 + E1) / 2) < (E1 - E0) / 2 + 3) & (en[:, 1] < g.n1 + 3)
    inside &= en[:, 1] > g.n1 - PX * g.shape[0] - 3
    h = np.where(inside, g.sample(z, en), -0.6)
    s = shore[-1] + (shore[-1] - shore[-201]) / (200 * PX) * (g.n1 - PX * g.shape[0] - en[:, 1])
    t = shore[0] + (shore[0] - shore[200]) / (200 * PX) * (en[:, 1] - g.n1)
    h[~inside & (en[:, 0] > np.where(en[:, 1] > 0, t, s))] = SEA_Z
    level = g.sample(water, en)
    for k, v in wetz.items():
        h[k] = SEA_Z if v == "sea" else level[k]
    out = ROOT + "/work/sat/terrain.npz"
    v = np.c_[xy, np.round(h * 100).astype(int)].astype(np.int32)
    np.savez_compressed(
        out,
        classes=np.array(CLASSES),
        rotation=g.R,
        verts=np.diff(v, axis=0, prepend=0),  # East, North in 0.1 m and height in 0.01 m, delta coded
        runs=np.diff(np.array(runs, np.int32), prepend=0),  # vertex numbers of all class borders, delta coded
        borders=np.array(
            lengths, np.int32
        ),  # per border: number of vertices, class on the left, on the right
    )
    print(f"{len(xy)} vertices ({len(index)} on {len(lengths)} borders), {os.path.getsize(out) / 1e6:.2f} MB")
    print("graded ground", round(graded.sum() * PX * PX / 1e4, 1), "ha")
    if o.debug:
        col = np.array(
            [
                (60, 110, 150),
                (230, 215, 180),
                (200, 170, 130),
                (130, 100, 75),
                (110, 100, 65),
                (75, 100, 50),
                (55, 50, 50),
                (60, 110, 190),
                (245, 235, 215),
                (255, 255, 255),
            ],
            np.uint8,
        )
        cv2.imwrite(o.debug, col[lab][..., ::-1])
        np.savez(o.debug + ".npz", lab=lab, z=z, n1=g.n1, shore=shore)


if __name__ == "__main__":
    main()
