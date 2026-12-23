# -*- coding: utf-8 -*-
"""
batch_tracking.py - feature tracking (GPU block matching) of Sentinel-2 image pairs over a whole AoI,
for every image pair, band and parameter set. No QGIS needed.

The matching itself lives in the other modules:
    correlation_core.run_correlation   oversample, GPU block matching, pixel -> m/yr
    correlation_core.apply_filters     aspect, forward-backward (e_fb) and peak-correlation filters
    correlation_core.get_aspect / get_displ_magnitude / get_displ_angle
    raster_io.read_aligned_window      DEM warped onto the image grid
    raster_io.write_temp_raster        Float32 GeoTIFF, NaN -> -9999
This file finds the images, makes the pairs, cuts the AoI out of each S2 tile, feeds the GPU in chunks,
removes the co-registration offset (median), filters, stacks and saves the results.

Words used in this file
    S2 tile   one Sentinel-2 image footprint (19PEM, 19PFM, ...)
    bbox      bounding box of the AoI polygon (its min/max x and y)
    crop      bbox + margin, cut out of the S2 tile image (always a rectangle)
    region    the pixels that get a result: the bbox rectangle or the AoI polygon (config "aoi_shape")
    chunk     a piece of the crop, chunk_size x chunk_size pixels, given to the GPU in one call
    halo      the extra ring of pixels around a chunk that supplies the block and search data

Stages (each can be run alone; finished work is skipped unless overwrite=True):
    run_prepare    find images, make pairs, crop grid + region masks + DEM aspect per S2 tile, plan.csv
    run_benchmark  time two GPU chunks -> benchmark.json (optional)
    run_track      GPU block matching -> raw layers: median removed (if on), NOT filtered   (slow)
    run_filter     aspect + e_fb + cmax filters on the raw layers -> filtered layers        (seconds)
    run_stack      median over all pairs of a tile+band+run+filter -> stacked layers       (minutes)

Command line:  python batch_tracking.py config.json [prepare|benchmark|track|filter|stack|all]
"""
import json
import logging
import math
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from osgeo import gdal, ogr, osr

import correlation_core as cc
import raster_io as rio

gdal.UseExceptions()
log = logging.getLogger("batch")

DEFAULT_CONFIG = {
    "image_root": "/DATA/khin/internship/image2",
    "include_dirs": "RT_L2A_*",                        # folders under image_root that are searched
    "dem_path": "/DATA/khin/internship/image2/Raw DEM/CopernicusDEM_raw.vrt",   # None = no aspect filter
    "aoi_path": "/DATA/khin/internship/AoI/fid_2.gpkg",
    "out_root": "/DATA/khin/internship/results/batch_tracking",

    "bands": ["B8", "B4"],
    "param_sets": [{"bs": 91, "sr": 6, "osp": 5}],     # bs = block WIDTH, sr = search radius (oversampled px)
    "min_gap_days": 0,
    "max_gap_days": None,                              # None = no upper limit
    "same_month": True,                                # True: only pairs from the same calendar month
    "max_sun_az_diff": None,                           # [deg] keep pairs whose sun azimuths differ <= this; None = off
                                                       # (needs the sensing time ..._YYYYMMDDTHHMMSS_... in file names, and pvlib)
    "sun_latlon": None,                                # where sun angles are computed: None = centroid of AoI part in each tile,
                                                       # or {"19PGM": (lat, lon)} per tile

    "preprocess": "none",                              # "none" (raw DN) or "naof2" (TerraTrack orientation filter)
    "naof2_variant": "fixed",                          # "fixed" (true 4 directions) or "terratrack" (their cv2 quirk)
    "aoi_shape": "bbox",                               # "bbox" or "polygon": median, GPU centres, NaN outside
    "output_mode": "m_yr",                             # "m_yr" or "pixel"
    "use_fb": True,                                    # forward-backward matching (gives efb2)
    "remove_median": True,                             # False: keep the common offset in u and v
    "block_min_valid_frac": 0.5,                       # kernel min_valid_frac
    "nthreads_exp": 10,                                # kernel threads per block = 2**n (kernel default 10)

    "save_layers": ["u", "v", "magnitude", "angle", "cmax", "cmean", "efb2"],   # + "cstd", "sstd", "tstd"
    # each entry is one filtered result; None switches that filter off
    "filter_sets": [{"efb_threshold": math.sqrt(2), "angle_threshold": 45, "cmax_threshold": None}],

    "stack_min_pairs": 5,                              # a stacked pixel needs this many valid pairs
    "stack_block_rows": 256,                           # rows read at a time while stacking (memory)

    "chunk_size": 1024,                                # native pixels per GPU call (before the halo)
    "edge_pad": 10,                                    # extra native pixels of margin and halo (zoom edge effect)
    "overwrite": False,
}

ALL_LAYERS = ["u", "v", "magnitude", "angle", "cmax", "cmean", "cstd", "sstd", "tstd", "efb2"]
KERNEL_LAYERS = ["u", "v", "cmax", "cmean", "cstd", "sstd", "tstd", "efb2"]      # what run_correlation returns
UNIT = {"cmax": "0-1", "cmean": "0-1", "cstd": "0-1", "sstd": "DN", "tstd": "DN", "angle": "deg",
        "efb2": "osppx2", "n_pairs": "count"}
STACK_LAYERS = ["u", "v", "magnitude", "angle", "n_pairs"]
TIF_OPTIONS = ["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"]


# ---------------------------------------------------------------------------
# configuration, logging, small file helpers
# ---------------------------------------------------------------------------

def load_config(src=None):
    cfg = dict(DEFAULT_CONFIG)
    if isinstance(src, (str, Path)):
        cfg.update(json.loads(Path(src).read_text()))
    elif src:
        cfg.update(src)
    for ps in cfg["param_sets"]:
        ok = all(isinstance(ps.get(k), int) for k in ("bs", "sr", "osp"))
        if not (ok and ps["bs"] >= 2 and 1 <= ps["sr"] <= 127 and ps["osp"] >= 1):
            raise ValueError(f"bad parameter set {ps}: integers, bs>=2, 1<=sr<=127, osp>=1")
    if cfg["aoi_shape"] not in ("bbox", "polygon"):
        raise ValueError("aoi_shape must be 'bbox' or 'polygon'")
    if cfg["preprocess"] not in ("none", "naof2"):
        raise ValueError("preprocess must be 'none' or 'naof2'")
    if cfg["naof2_variant"] not in ("fixed", "terratrack"):
        raise ValueError("naof2_variant must be 'fixed' or 'terratrack'")
    if not (isinstance(cfg["stack_min_pairs"], int) and cfg["stack_min_pairs"] >= 1):
        raise ValueError("stack_min_pairs must be an integer >= 1")
    if cfg["max_sun_az_diff"] is not None and not cfg["max_sun_az_diff"] >= 0:
        raise ValueError("max_sun_az_diff must be None or a number >= 0 (degrees)")
    if cfg["sun_latlon"] is not None and not isinstance(cfg["sun_latlon"], dict):
        raise ValueError('sun_latlon must be None or a dict like {"19PGM": (lat, lon)}')
    if cfg["output_mode"] not in ("m_yr", "pixel"):
        raise ValueError("output_mode must be 'm_yr' or 'pixel'")
    if not 0 < cfg["block_min_valid_frac"] <= 1:
        raise ValueError("block_min_valid_frac must be in (0, 1]")
    if cfg["nthreads_exp"] not in range(0, 11):
        raise ValueError("nthreads_exp must be an integer 0..10")
    bad = [k for k in cfg["save_layers"] if k not in ALL_LAYERS]
    if bad or not {"u", "v"} <= set(cfg["save_layers"]):
        raise ValueError(f"save_layers must contain u and v and only these names: {ALL_LAYERS} (got {cfg['save_layers']})")
    if "efb2" in cfg["save_layers"] and not cfg["use_fb"]:
        raise ValueError("efb2 needs use_fb=True")
    for f in cfg["filter_sets"]:
        if f.get("angle_threshold") is not None and not cfg["dem_path"]:
            raise ValueError("an aspect filter needs dem_path")
        if f.get("efb_threshold") is not None and "efb2" not in cfg["save_layers"]:
            raise ValueError("an e_fb filter needs use_fb=True and 'efb2' in save_layers")
        if f.get("cmax_threshold") is not None and "cmax" not in cfg["save_layers"]:
            raise ValueError("a cmax filter needs 'cmax' in save_layers")
        if f.get("cmax_threshold") is not None and not 0 <= f["cmax_threshold"] <= 1:
            raise ValueError("cmax_threshold must be between 0 and 1")
    return cfg


def save_config(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2))


def setup_logging(out_root):
    Path(out_root).mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(Path(out_root) / "log.txt"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def write_tif(path, arr, grid):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rio.write_temp_raster(arr, grid["gt"], grid["wkt"], "layer", out_path=str(path), creation_options=TIF_OPTIONS)


def read_tif(path):
    """(float64 array, NaN for nodata; geotransform; projection WKT)"""
    ds = gdal.Open(str(path))
    band = ds.GetRasterBand(1)
    arr = band.ReadAsArray().astype(np.float64)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr, ds.GetGeoTransform(), ds.GetProjection()


# ---------------------------------------------------------------------------
# 1. find images, make pairs
# ---------------------------------------------------------------------------

def band_label(band):
    """'B4' / 'B04' -> 'B04', 'B8A' -> 'B8A'."""
    m = re.fullmatch(r"B0?(\d{1,2})(A?)", band.upper())
    if not m:
        raise ValueError(f"band must look like B4, B04, B8 or B8A, got {band!r}")
    return f"B{int(m.group(1)):02d}{m.group(2)}"


def band_regex(band):
    """Matches '_B4.' and '_B04.'; not 'B8A' when band is B8, not 'B041'."""
    lab = band_label(band)
    return re.compile(rf"(?<![A-Za-z0-9])B0?{int(lab[1:3])}{lab[3:]}(?![0-9A-Za-z])")


def discover_images(cfg):
    """One row per (tile, band, date) .tif file under image_root/include_dirs."""
    root, rows = Path(cfg["image_root"]), []
    for folder in sorted(root.glob(cfg["include_dirs"])):
        for f in sorted(folder.rglob("*")):
            if f.suffix.lower() not in (".tif", ".tiff"):         # skips *.tif.aux.xml
                continue
            for band in cfg["bands"]:
                if band_regex(band).search(f.name):
                    tile = re.search(r"(?<![A-Z0-9])T(\d{2}[A-Z]{3})(?![A-Z])", f.name)
                    if tile is None:
                        raise ValueError(f"no MGRS tile (T19PEM) in file name {f.name}")
                    t = re.search(r"_(\d{8}T\d{6})_", f.name)              # sensing time (UTC) in S2 names
                    rows.append({"tile": tile.group(1), "band": band_label(band),
                                 "date": cc.parse_date_from_filename(f.name), "path": str(f),
                                 "time_utc": t.group(1) if t else None})
    inv = pd.DataFrame(rows, columns=["tile", "band", "date", "path", "time_utc"])
    if inv.empty:
        raise FileNotFoundError(f"no .tif for bands {cfg['bands']} under {root}/{cfg['include_dirs']}")
    dup = inv[inv.duplicated(["tile", "band", "date"], keep=False)]
    if len(dup):
        raise ValueError(f"more than one file for the same tile/band/date:\n{dup['path'].to_string()}")
    if cfg["max_sun_az_diff"] is not None:
        inv = add_sun_angles(inv, cfg)
    return inv.sort_values(["tile", "band", "date"]).reset_index(drop=True)


def tile_sun_point(image_path, cfg):
    """(lat, lon) where the sun angles of one tile are computed: centroid of the AoI part inside this tile's image."""
    grid = crop_grid(image_path, cfg)                             # AoI polygon in the image CRS = grid["aoi_wkt"]
    ds = gdal.Open(str(image_path))
    gt = ds.GetGeoTransform()
    x0, y0 = gt[0], gt[3]
    x1, y1 = x0 + ds.RasterXSize * gt[1], y0 + ds.RasterYSize * gt[5]
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)):
        ring.AddPoint_2D(x, y)
    footprint = ogr.Geometry(ogr.wkbPolygon)
    footprint.AddGeometry(ring)
    c = ogr.CreateGeometryFromWkt(grid["aoi_wkt"]).Intersection(footprint).Centroid()
    src, wgs84 = osr.SpatialReference(wkt=grid["wkt"]), osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    for s in (src, wgs84):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)  # x = lon, y = lat
    c.Transform(osr.CoordinateTransformation(src, wgs84))
    return c.GetY(), c.GetX()


def add_sun_angles(inv, cfg):
    """
    Sun azimuth / elevation [deg] of every image at its sensing time (UTC, from the file name), computed with the
    NREL solar position algorithm (Reda & Andreas 2004) in pvlib, at one point per tile (see sun_latlon).
    Adds columns sun_lat, sun_lon, sun_az (0 = N, clockwise), sun_el. Images without a time get NaN.
    """
    import pvlib                                                  # only needed when max_sun_az_diff is used
    inv = inv.copy()
    for col in ("sun_lat", "sun_lon", "sun_az", "sun_el"):
        inv[col] = np.nan
    for tile, g in inv.groupby("tile"):
        if cfg["sun_latlon"] and tile in cfg["sun_latlon"]:
            lat, lon = cfg["sun_latlon"][tile]
        else:
            try:
                lat, lon = tile_sun_point(g.path.iloc[0], cfg)
            except ValueError:                                    # AoI does not overlap this tile
                log.warning(f"T{tile}: AoI does not overlap the tile - no sun angles")
                continue
        has_t = g.time_utc.notna()
        times = pd.to_datetime(g.time_utc[has_t], format="%Y%m%dT%H%M%S", utc=True)
        sp = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(times), lat, lon, method="nrel_numpy")
        inv.loc[g.index, ["sun_lat", "sun_lon"]] = (lat, lon)
        inv.loc[times.index, "sun_az"] = sp["azimuth"].to_numpy()
        inv.loc[times.index, "sun_el"] = sp["apparent_elevation"].to_numpy()
    return inv


def make_pairs(inv, cfg):
    """
    Every earlier/later pair of the same tile and band that passes the gap, month and sun-azimuth rules.
    d_sun_az / d_sun_el = sun azimuth / elevation difference of the two images [deg] (NaN when not computed).
    """
    rows = []
    max_daz = cfg["max_sun_az_diff"]
    for (tile, band), g in inv.groupby(["tile", "band"]):
        recs = g.sort_values("date").to_dict("records")
        for i, a in enumerate(recs):
            for b in recs[i + 1:]:
                d1, d2 = pd.to_datetime(a["date"]), pd.to_datetime(b["date"])
                gap = (d2 - d1).days
                if gap <= 0 or gap < cfg["min_gap_days"]:
                    continue
                if cfg["max_gap_days"] is not None and gap > cfg["max_gap_days"]:
                    continue
                if cfg["same_month"] and d1.month != d2.month:
                    continue
                daz = abs(a.get("sun_az", np.nan) - b.get("sun_az", np.nan))
                daz = min(daz, 360 - daz)                         # NaN stays NaN
                d_el = abs(a.get("sun_el", np.nan) - b.get("sun_el", np.nan))
                if max_daz is not None:
                    if np.isnan(daz):
                        raise ValueError(f"no sun angle for {a['path']} or {b['path']} "
                                         "(no _YYYYMMDDTHHMMSS_ in the file name?) - set max_sun_az_diff None")
                    if daz > max_daz:
                        continue
                rows.append({"tile": tile, "band": band, "date1": a["date"], "date2": b["date"],
                             "gap_days": gap, "d_sun_az": daz, "d_sun_el": d_el,
                             "path1": a["path"], "path2": b["path"]})
    return pd.DataFrame(rows, columns=["tile", "band", "date1", "date2", "gap_days", "d_sun_az", "d_sun_el",
                                       "path1", "path2"])


# ---------------------------------------------------------------------------
# 2. crop = bbox + margin, region masks, image reading
# ---------------------------------------------------------------------------

def need_px(ps):
    """Native pixels a result needs on every side: block half-width + search radius, converted to native pixels."""
    return math.ceil((ps["bs"] // 2 + ps["sr"]) / ps["osp"])


def crop_grid(image_path, cfg):
    """
    bbox of the AoI in this image's pixels, and the crop (bbox + margin, clamped to the image).
    Returns a dict: crop window (xoff, yoff, cols, rows), geotransform (gt), CRS (wkt),
    bbox = (row0, row1, col0, col1) INSIDE the crop, and the AoI polygon (aoi_wkt) in the image CRS.
    """
    ds = gdal.Open(str(image_path))
    gt, wkt = ds.GetGeoTransform(), ds.GetProjection()
    nx, ny = ds.RasterXSize, ds.RasterYSize
    srs = osr.SpatialReference(wkt=wkt)
    if not srs.IsProjected() or abs(gt[1]) != abs(gt[5]):
        raise ValueError(f"{image_path}: need a projected CRS (metres) with square pixels")

    vec_ds = ogr.Open(str(cfg["aoi_path"]))          # keep the datasource alive while its layer is used
    vec = vec_ds.GetLayer(0)
    src = vec.GetSpatialRef()
    for s in (src, srs):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)      # x = lon / easting
    geom = None
    for feat in vec:
        g = feat.GetGeometryRef().Clone()
        geom = g if geom is None else geom.Union(g)
    geom.Transform(osr.CoordinateTransformation(src, srs))
    xmin, xmax, ymin, ymax = geom.GetEnvelope()

    bx0, bx1 = max(0, math.floor((xmin - gt[0]) / gt[1])), min(nx, math.ceil((xmax - gt[0]) / gt[1]))
    by0, by1 = max(0, math.floor((ymax - gt[3]) / gt[5])), min(ny, math.ceil((ymin - gt[3]) / gt[5]))
    if bx1 <= bx0 or by1 <= by0:
        raise ValueError(f"the AoI does not overlap {image_path}")
    m = max(need_px(ps) for ps in cfg["param_sets"]) + cfg["edge_pad"]
    c0, c1, r0, r1 = max(0, bx0 - m), min(nx, bx1 + m), max(0, by0 - m), min(ny, by1 + m)
    return {"xoff": c0, "yoff": r0, "cols": c1 - c0, "rows": r1 - r0,
            "gt": (gt[0] + c0 * gt[1], gt[1], 0.0, gt[3] + r0 * gt[5], 0.0, gt[5]), "wkt": wkt,
            "bbox": (by0 - r0, by1 - r0, bx0 - c0, bx1 - c0), "margin_px": m,
            "img_size": (nx, ny), "aoi_wkt": geom.ExportToWkt()}


def region_masks(grid):
    """(bbox mask, polygon mask) on the crop grid, True = pixel belongs to the region."""
    rows, cols = grid["rows"], grid["cols"]
    r0, r1, c0, c1 = grid["bbox"]
    bbox = np.zeros((rows, cols), bool)
    bbox[r0:r1, c0:c1] = True
    mem = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Byte)
    mem.SetGeoTransform(grid["gt"])
    mem.SetProjection(grid["wkt"])
    vec = ogr.GetDriverByName("Memory").CreateDataSource("")
    lyr = vec.CreateLayer("aoi", osr.SpatialReference(wkt=grid["wkt"]))
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetGeometry(ogr.CreateGeometryFromWkt(grid["aoi_wkt"]))
    lyr.CreateFeature(feat)
    gdal.RasterizeLayer(mem, [1], lyr, burn_values=[1])
    return bbox, mem.GetRasterBand(1).ReadAsArray().astype(bool) & bbox


def edge_loss(grid, region, need):
    """
    Region pixels closer than `need` native pixels to the ORIGINAL image edge: nothing exists beyond the edge,
    so they cannot be matched. Returns {side: number of region pixels lost}.
    """
    nx, ny = grid["img_size"]
    spare = {"left": grid["xoff"], "right": nx - grid["xoff"] - grid["cols"],
             "top": grid["yoff"], "bottom": ny - grid["yoff"] - grid["rows"]}   # image left beyond the crop
    lost = {}
    for side, s in spare.items():
        k = max(0, need - s)                                   # width of the unusable band, native px
        band = np.zeros_like(region)
        if side == "left":
            band[:, :k] = True
        elif side == "right":
            band[:, grid["cols"] - k:] = True                  # k = 0 -> empty slice
        elif side == "top":
            band[:k, :] = True
        else:
            band[grid["rows"] - k:, :] = True
        lost[side] = int((band & region).sum())
    return lost


def read_crop(path, grid):
    """
    Band 1 inside the crop window as uint16, 0 = nodata. Works for images with a different extent than the
    image that defined the grid, as long as they lie on the same pixel lattice; areas outside the image are 0.
    """
    ds = gdal.Open(str(path))
    gt, band = ds.GetGeoTransform(), ds.GetRasterBand(1)
    if not osr.SpatialReference(wkt=ds.GetProjection()).IsSame(osr.SpatialReference(wkt=grid["wkt"])):
        raise ValueError(f"{path}: different CRS than the crop grid")
    if abs(gt[1] - grid["gt"][1]) > 1e-9 or abs(gt[5] - grid["gt"][5]) > 1e-9:
        raise ValueError(f"{path}: different pixel size than the crop grid")
    fx, fy = (grid["gt"][0] - gt[0]) / gt[1], (grid["gt"][3] - gt[3]) / gt[5]
    xoff, yoff = round(fx), round(fy)
    if abs(fx - xoff) > 0.01 or abs(fy - yoff) > 0.01:
        raise ValueError(f"{path}: pixel lattice shifted by ({fx - xoff:+.2f}, {fy - yoff:+.2f}) px; resample it first")
    x0, y0 = max(xoff, 0), max(yoff, 0)
    x1, y1 = min(xoff + grid["cols"], ds.RasterXSize), min(yoff + grid["rows"], ds.RasterYSize)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"{path} does not cover the AoI crop")
    part = band.ReadAsArray(x0, y0, x1 - x0, y1 - y0)
    nodata = band.GetNoDataValue()
    if nodata not in (None, 0):
        part = np.where(part == nodata, 0, part)               # the kernel treats only 0 as nodata
    if np.issubdtype(part.dtype, np.floating):
        if np.nanmax(part) <= 2.0:
            raise ValueError(f"{path}: values look like 0-1 reflectance; the uint16 cast would make them 0")
        part = np.nan_to_num(part, nan=0.0)
    out = np.zeros((grid["rows"], grid["cols"]), dtype=np.uint16)
    out[y0 - yoff:y1 - yoff, x0 - xoff:x1 - xoff] = part.astype(np.uint16)
    return out


def get_mask_in(cfg, pair, grid):
    """
    Cloud / water mask for this pair on the crop grid: 2D array, 1 = remove this pixel from every calculation,
    or None. Not used in this project, so it returns None (clouds were handled by leaving out cloudy dates).
    To add a mask (SCL band, NDVI, water mask), build the array here: it must be the UNION of the masks of
    the two dates, because run_correlation sets the pixel to 0 in both images.
    """
    return None


def prepare_tile(cfg, tile, first_image):
    """Crop grid, region masks and DEM aspect of one S2 tile, written under out_root/T<tile>/. Returns grid, region."""
    grid = crop_grid(first_image, cfg)
    bbox, poly = region_masks(grid)
    region = bbox if cfg["aoi_shape"] == "bbox" else poly
    grid["n_bbox_px"], grid["n_polygon_px"] = int(bbox.sum()), int(poly.sum())
    tdir = Path(cfg["out_root"]) / f"T{tile}"
    write_tif(tdir / f"T{tile}_aoi_bbox.tif", bbox.astype(np.float32), grid)
    write_tif(tdir / f"T{tile}_aoi_polygon.tif", poly.astype(np.float32), grid)
    asp = tdir / f"T{tile}_aspect_deg.tif"
    if cfg["dem_path"]:
        same = False
        if asp.exists():
            a = gdal.Open(str(asp))
            same = (a.RasterXSize, a.RasterYSize) == (grid["cols"], grid["rows"]) and a.GetGeoTransform() == grid["gt"]
        if cfg["overwrite"] or not same:
            dem = rio.read_aligned_window(cfg["dem_path"], grid["gt"], grid["wkt"], (grid["rows"], grid["cols"]))
            write_tif(asp, cc.get_aspect(dem), grid)
    (tdir / "crop_grid.json").write_text(json.dumps(
        {k: grid[k] for k in ("xoff", "yoff", "cols", "rows", "gt", "bbox", "margin_px", "img_size")}, indent=2))
    lost = edge_loss(grid, region, max(need_px(ps) for ps in cfg["param_sets"]))
    log.info(f"T{tile}: crop {grid['rows']} x {grid['cols']} px, margin {grid['margin_px']} px, "
             f"bbox {grid['n_bbox_px']} px, polygon {grid['n_polygon_px']} px, aoi_shape = {cfg['aoi_shape']}")
    if any(lost.values()):
        log.warning(f"T{tile}: region pixels too close to the image edge to be matched: {lost}")
    return grid, region


def iter_chunks(region, T):
    """(r0, r1, c0, c1) of every T x T chunk, laid over the region's own bounding window, that has region pixels."""
    rows_any, cols_any = np.where(region.any(axis=1))[0], np.where(region.any(axis=0))[0]
    if rows_any.size == 0:
        return
    ra, rb, ca, cb = rows_any[0], rows_any[-1] + 1, cols_any[0], cols_any[-1] + 1
    for r0 in range(ra, rb, T):
        for c0 in range(ca, cb, T):
            r1, c1 = min(r0 + T, rb), min(c0 + T, cb)
            if region[r0:r1, c0:c1].any():
                yield r0, r1, c0, c1


# ---------------------------------------------------------------------------
# 3. names
# ---------------------------------------------------------------------------

def run_tag(ps, cfg):
    tag = f"bw{ps['bs']}_sr{ps['sr']}_osp{ps['osp']}" + ("_fb" if cfg["use_fb"] else "")   # bw = block width
    tag += ("_naof2tt" if cfg["naof2_variant"] == "terratrack" else "_naof2") \
        if cfg["preprocess"] == "naof2" else "_rawdn"
    tag += "_bbox" if cfg["aoi_shape"] == "bbox" else "_poly"
    if not cfg["remove_median"]:
        tag += "_nomed"
    if cfg["block_min_valid_frac"] != 0.5:
        tag += f"_bmv{cfg['block_min_valid_frac']:g}"
    return tag


def filter_tag(f):
    e, a, c = f.get("efb_threshold"), f.get("angle_threshold"), f.get("cmax_threshold")
    return (f"efb{'off' if e is None else format(e, '.3g')}"
            f"_asp{'off' if a is None else format(a, 'g')}"
            f"_cmax{'off' if c is None else format(c, 'g')}")


def pair_dir(cfg, pair, ps):
    return (Path(cfg["out_root"]) / f"T{pair['tile']}" / pair["band"] / run_tag(ps, cfg)
            / f"{pair['date1']}_{pair['date2']}")


def layer_path(cfg, folder, pair, ps, layer, ftag):
    """e.g. T19PEM_B08_20181224_20251222_bw91_sr6_osp5_fb_rawdn_bbox_raw_u_myr.tif"""
    unit = UNIT.get(layer, "myr" if cfg["output_mode"] == "m_yr" else "px")
    stem = f"T{pair['tile']}_{pair['band']}_{pair['date1']}_{pair['date2']}_{run_tag(ps, cfg)}_{ftag}"
    return Path(folder) / f"{stem}_{layer}_{unit}.tif"


# ---------------------------------------------------------------------------
# 4. tracking (GPU)
# ---------------------------------------------------------------------------

def correlate_chunks(d1, d2, date1, date2, ps, pixel_size, cfg, region, mask_in=None, chunks=None):
    """
    run_correlation() chunk by chunk, pasted into full-size arrays. Per chunk the GPU gets the chunk core plus
    a halo of need + edge_pad native pixels (clamped to the crop). Inside that window only the region pixels of
    the core get a result (skip = everything else); all pixels keep their DATA, so the block and search data of
    the region's edge pixels come from the margin. Returns ({layer: array}, seconds per chunk).
    """
    rows, cols = d1.shape
    need = need_px(ps)
    halo = need + cfg["edge_pad"]
    chunks = list(iter_chunks(region, cfg["chunk_size"])) if chunks is None else chunks
    wanted = [k for k in KERNEL_LAYERS if k in ("u", "v") or k in cfg["save_layers"]]
    out = {k: np.full((rows, cols), np.nan, np.float32) for k in wanted}
    seconds = []
    for k, (r0, r1, c0, c1) in enumerate(chunks, 1):
        a0, a1, b0, b1 = max(0, r0 - halo), min(rows, r1 + halo), max(0, c0 - halo), min(cols, c1 + halo)
        p, q = d1[a0:a1, b0:b1], d2[a0:a1, b0:b1]
        core = (slice(r0 - a0, r1 - a0), slice(c0 - b0, c1 - b0))
        skip = np.ones(p.shape, bool)
        skip[core] = ~region[r0:r1, c0:c1]                         # compute only region pixels of the core
        if skip[need:-need, need:-need].all() or not (p.any() and q.any()):
            log.info(f"    chunk {k}/{len(chunks)} skipped (no matchable region pixel, or no data)")
            continue
        t0 = time.time()
        res = cc.run_correlation(
            p, q, date1, date2, ps["bs"], ps["sr"], ps["osp"], pixel_size, cfg["output_mode"],
            mask_in=None if mask_in is None else mask_in[a0:a1, b0:b1], use_fb=cfg["use_fb"],
            skip=skip, remove_median=False, return_all=True,
            block_min_valid_frac=cfg["block_min_valid_frac"], nthreads_exp=cfg["nthreads_exp"])
        for name in wanted:
            if res[name] is not None:
                out[name][r0:r1, c0:c1] = res[name][core]
        seconds.append(time.time() - t0)
        log.info(f"    chunk {k}/{len(chunks)} rows {r0}-{r1} cols {c0}-{c1}: {seconds[-1]:.1f} s")
    return out, seconds


def track_pair(cfg, pair, ps, grid, region):
    folder = pair_dir(cfg, pair, ps)
    if (folder / "summary.json").exists() and not cfg["overwrite"]:
        log.info(f"skip (done): {folder}")
        return
    t0 = time.time()
    d1, d2 = read_crop(pair["path1"], grid), read_crop(pair["path2"], grid)
    if cfg["preprocess"] == "naof2":
        # Applied once to the WHOLE crop, before it is cut into chunks: the filter is 3x3, so doing it
        # per chunk would give different values within one halo width of every chunk border.
        d1 = cc.naof2_uint16(d1, variant=cfg["naof2_variant"])
        d2 = cc.naof2_uint16(d2, variant=cfg["naof2_variant"])
    out, seconds = correlate_chunks(d1, d2, pair["date1"], pair["date2"], ps, abs(grid["gt"][1]), cfg, region,
                                    get_mask_in(cfg, pair, grid))
    matched = ~np.isnan(out["u"])
    if not (region & matched).any():
        raise ValueError("no valid match inside the region (are the images empty over the AoI?)")

    # co-registration offset: one median of u and of v over the region pixels of this S2 tile
    med_u, med_v = np.nanmedian(out["u"][region]), np.nanmedian(out["v"][region])
    if cfg["remove_median"]:
        out["u"] -= med_u
        out["v"] -= med_v
    out["magnitude"] = cc.get_displ_magnitude(out["u"], out["v"])
    out["angle"] = cc.get_displ_angle(out["u"], out["v"])

    for name in cfg["save_layers"]:
        write_tif(layer_path(cfg, folder / "raw", pair, ps, name, "raw"), out[name], grid)
    summary = {**{k: pair[k] for k in ("tile", "band", "date1", "date2", "gap_days", "path1", "path2")}, **ps,
               "run_tag": run_tag(ps, cfg), "aoi_shape": cfg["aoi_shape"], "output_mode": cfg["output_mode"],
               "use_fb": cfg["use_fb"], "remove_median": cfg["remove_median"], "preprocess": cfg["preprocess"], "naof2_variant": cfg["naof2_variant"],
               "block_min_valid_frac": cfg["block_min_valid_frac"], "nthreads_exp": cfg["nthreads_exp"],
               "crop_rows": grid["rows"], "crop_cols": grid["cols"], "pixel_size": abs(grid["gt"][1]),
               "n_region_px": int(region.sum()), "n_matched": int((region & matched).sum()),
               "median_u": float(med_u), "median_v": float(med_v),
               "chunks": len(seconds), "sec_per_chunk": round(float(np.median(seconds)), 1) if seconds else None,
               "runtime_s": round(time.time() - t0, 1), "out_dir": str(folder)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"done {folder.name}: matched {summary['n_matched']}/{summary['n_region_px']} region px "
             f"in {summary['runtime_s']} s")


# ---------------------------------------------------------------------------
# 5. stages
# ---------------------------------------------------------------------------

def read_pairs(cfg):
    return pd.read_csv(Path(cfg["out_root"]) / "pairs.csv", dtype={"tile": str, "date1": str, "date2": str})


def run_prepare(cfg):
    setup_logging(cfg["out_root"])
    out = Path(cfg["out_root"])
    save_config(cfg, out / "config.json")
    inv = discover_images(cfg)
    pairs = make_pairs(inv, cfg)
    if pairs.empty:
        raise ValueError("no pair passes the gap / same_month rules")
    inv.to_csv(out / "inventory.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    plan = []
    for tile, tp in pairs.groupby("tile"):
        grid, region = prepare_tile(cfg, tile, tp.iloc[0]["path1"])
        plan.append({"tile": tile, "crop_rows": grid["rows"], "crop_cols": grid["cols"],
                     "bbox_px": grid["n_bbox_px"], "polygon_px": grid["n_polygon_px"],
                     "region_px": int(region.sum()), "chunks_per_run": sum(1 for _ in iter_chunks(region, cfg["chunk_size"])),
                     "pairs": len(tp), "param_sets": len(cfg["param_sets"])})
    plan = pd.DataFrame(plan)
    plan["chunks_total"] = plan["chunks_per_run"] * plan["pairs"] * plan["param_sets"]
    plan.to_csv(out / "plan.csv", index=False)
    log.info(f"{len(inv)} images, {len(pairs)} pairs, {int(plan['chunks_total'].sum())} GPU chunks in total")


def run_benchmark(cfg):
    """Time two GPU chunks per parameter set (the first call includes the numba compile time) -> benchmark.json."""
    setup_logging(cfg["out_root"])
    pairs = read_pairs(cfg)
    plan = pd.read_csv(Path(cfg["out_root"]) / "plan.csv", dtype={"tile": str})
    first = pairs.iloc[0]
    grid, region = prepare_tile(cfg, first["tile"], first["path1"])
    chunks = sorted(iter_chunks(region, cfg["chunk_size"]),
                    key=lambda t: -region[t[0]:t[1], t[2]:t[3]].sum())[:2]
    d1, d2 = read_crop(first["path1"], grid), read_crop(first["path2"], grid)
    result = {}
    for ps in cfg["param_sets"]:
        _, secs = correlate_chunks(d1, d2, first["date1"], first["date2"], ps, abs(grid["gt"][1]), cfg, region,
                                   get_mask_in(cfg, first, grid), chunks)
        n_chunks = float((plan["chunks_per_run"] * plan["pairs"]).sum())
        result[run_tag(ps, cfg)] = {"sec_per_chunk": round(secs[-1], 1), "chunks_total": n_chunks,
                                    "estimated_hours": round(secs[-1] * n_chunks / 3600, 2)}
    (Path(cfg["out_root"]) / "benchmark.json").write_text(json.dumps(result, indent=2))


def run_track(cfg):
    setup_logging(cfg["out_root"])
    pairs = read_pairs(cfg)
    n_runs, k = len(pairs) * len(cfg["param_sets"]), 0
    for tile, tp in pairs.groupby("tile"):
        grid, region = prepare_tile(cfg, tile, tp.iloc[0]["path1"])
        for pair in tp.to_dict("records"):
            for ps in cfg["param_sets"]:
                k += 1
                log.info(f"[{k}/{n_runs}] T{tile} {pair['band']} {pair['date1']}_{pair['date2']} {run_tag(ps, cfg)}")
                try:
                    track_pair(cfg, pair, ps, grid, region)
                except Exception:
                    log.exception(f"FAILED T{tile} {pair['band']} {pair['date1']}_{pair['date2']} {run_tag(ps, cfg)}")
    log.info("track finished")


def filter_run(cfg, summary, fset):
    pair = {k: summary[k] for k in ("tile", "band", "date1", "date2")}
    ps = {k: summary[k] for k in ("bs", "sr", "osp")}
    ftag = filter_tag(fset)
    raw_dir = Path(summary["out_dir"]) / "raw"
    out_dir = Path(summary["out_dir"]) / "filtered" / ftag
    if (out_dir / "summary.json").exists() and not cfg["overwrite"]:
        return
    u, gt, wkt = read_tif(layer_path(cfg, raw_dir, pair, ps, "u", "raw"))
    v, _, _ = read_tif(layer_path(cfg, raw_dir, pair, ps, "v", "raw"))
    efb2 = aspect = cmax = None
    if fset.get("efb_threshold") is not None:
        efb2, _, _ = read_tif(layer_path(cfg, raw_dir, pair, ps, "efb2", "raw"))
    if fset.get("cmax_threshold") is not None:
        cmax, _, _ = read_tif(layer_path(cfg, raw_dir, pair, ps, "cmax", "raw"))
    if fset.get("angle_threshold") is not None:
        aspect, agt, _ = read_tif(Path(cfg["out_root"]) / f"T{pair['tile']}" / f"T{pair['tile']}_aspect_deg.tif")
        if aspect.shape != u.shape or any(abs(x - y) > 1e-6 for x, y in zip(agt, gt)):
            raise ValueError("aspect raster and raw layers are on different grids (the margin changed?). "
                             "Run prepare + track again with a new out_root, or overwrite=True")
    u_f, v_f, mag_f, _angle, n_asp, n_efb, n_cmax = cc.apply_filters(
        u, v, aspect, fset.get("angle_threshold"), efb2, fset.get("efb_threshold"),
        cmax, fset.get("cmax_threshold"))
    grid = {"gt": gt, "wkt": wkt}
    for name, arr in (("u", u_f), ("v", v_f), ("magnitude", mag_f)):
        write_tif(layer_path(cfg, out_dir, pair, ps, name, ftag), arr, grid)
    stats = {**pair, **ps, "run_tag": summary["run_tag"], "filter_tag": ftag,
             **{k: fset.get(k) for k in ("efb_threshold", "angle_threshold", "cmax_threshold")},
             "n_valid_before": int((~np.isnan(u)).sum()), "n_rejected_aspect": n_asp, "n_rejected_efb": n_efb,
             "n_rejected_cmax": n_cmax,
             "n_valid_after": int((~np.isnan(u_f)).sum()), "out_dir": str(out_dir)}
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=2))
    log.info(f"filtered {summary['run_tag']} {pair['date1']}_{pair['date2']} {ftag}: "
             f"{stats['n_valid_before']} -> {stats['n_valid_after']} px")


def run_filter(cfg):
    setup_logging(cfg["out_root"])
    for summary in collect_track(cfg["out_root"]).to_dict("records"):
        for fset in cfg["filter_sets"]:
            try:
                filter_run(cfg, summary, fset)
            except Exception:
                log.exception(f"FAILED filter {summary['out_dir']} {filter_tag(fset)}")
    log.info("filter finished")


def stack_dir(cfg, tile, band, rtag, ftag):
    return Path(cfg["out_root"]) / f"T{tile}" / band / rtag / "stacked" / ftag


def stack_layer_path(cfg, folder, tile, band, rtag, ftag, n_pairs, layer):
    """e.g. T19PGM_B08_stack10pairs_bw91_sr6_osp7_fb_naof2_bbox_efb1.41_asp45_cmax0.7_u_myr.tif"""
    unit = UNIT.get(layer, "myr" if cfg["output_mode"] == "m_yr" else "px")
    return Path(folder) / f"T{tile}_{band}_stack{n_pairs}pairs_{rtag}_{ftag}_{layer}_{unit}.tif"


def stack_group(cfg, tile, band, rtag, ftag, rows):
    """
    Median over all pairs of one tile + band + run + filter.

    rows : the filtered-result records of that group (one per date pair).

    Per pixel: the median of u and of v across the pairs (ignoring NaN), then magnitude and angle are
    computed FROM those two medians. Taking a median of angle directly would be wrong, because angle
    wraps at 360 deg: the median of 1 deg and 359 deg is 180 deg, the opposite direction. The median of
    the two components has no wrap and gives the same answer as a vector median.

    Pixels with fewer than stack_min_pairs valid pairs become NaN.

    Read row block by row block, so n_pairs full-size rasters are never in memory at once.
    """
    out_dir = stack_dir(cfg, tile, band, rtag, ftag)
    if (out_dir / "summary.json").exists() and not cfg["overwrite"]:
        log.info(f"skip (done): {out_dir}")
        return
    paths = []
    for r in rows:
        d = Path(r["out_dir"])
        paths.append((layer_path(cfg, d, r, r, "u", ftag), layer_path(cfg, d, r, r, "v", ftag)))
    n = len(paths)
    if n < cfg["stack_min_pairs"]:
        log.warning(f"T{tile} {band} {rtag} {ftag}: only {n} pairs, fewer than stack_min_pairs "
                    f"({cfg['stack_min_pairs']}) - nothing to stack")
        return

    ref = gdal.Open(str(paths[0][0]))
    gt, wkt = ref.GetGeoTransform(), ref.GetProjection()
    nrows, ncols = ref.RasterYSize, ref.RasterXSize
    grid = {"gt": gt, "wkt": wkt}
    out = {k: np.full((nrows, ncols), np.nan, np.float32) for k in STACK_LAYERS}

    def open_band(path):
        ds = gdal.Open(str(path))
        if (ds.RasterYSize, ds.RasterXSize) != (nrows, ncols) or ds.GetGeoTransform() != gt:
            raise ValueError(f"{path} is on a different grid than {paths[0][0]}")
        return ds, ds.GetRasterBand(1)                             # the dataset must stay alive

    handles = [(open_band(pu), open_band(pv)) for pu, pv in paths]

    def read_block(band, r0, h):
        a = band.ReadAsArray(0, r0, ncols, h).astype(np.float64)
        nd = band.GetNoDataValue()
        if nd is not None:
            a[a == nd] = np.nan
        return a

    blk = int(cfg["stack_block_rows"])
    for r0 in range(0, nrows, blk):
        h = min(blk, nrows - r0)
        U = np.stack([read_block(bu, r0, h) for (_, bu), _ in handles])    # (n_pairs, h, ncols)
        V = np.stack([read_block(bv, r0, h) for _, (_, bv) in handles])
        cnt = (~np.isnan(U)).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # pixels where every pair is NaN
            mu, mv = np.nanmedian(U, axis=0), np.nanmedian(V, axis=0)
        enough = cnt >= cfg["stack_min_pairs"]
        keep = lambda a: np.where(enough, a, np.nan).astype(np.float32)
        out["u"][r0:r0 + h] = keep(mu)
        out["v"][r0:r0 + h] = keep(mv)
        out["magnitude"][r0:r0 + h] = keep(cc.get_displ_magnitude(mu, mv))
        out["angle"][r0:r0 + h] = keep(cc.get_displ_angle(mu, mv))
        out["n_pairs"][r0:r0 + h] = cnt.astype(np.float32)         # kept everywhere, also below the threshold

    for name in STACK_LAYERS:
        write_tif(stack_layer_path(cfg, out_dir, tile, band, rtag, ftag, n, name), out[name], grid)
    finite = ~np.isnan(out["u"])
    stats = {"tile": tile, "band": band, "run_tag": rtag, "filter_tag": ftag, "n_pairs_stacked": n,
             "stack_min_pairs": cfg["stack_min_pairs"],
             "pairs": [f"{r['date1']}_{r['date2']}" for r in rows],
             "rows": nrows, "cols": ncols,
             "n_valid": int(finite.sum()),
             "median_n_pairs_where_valid": float(np.median(out["n_pairs"][finite])) if finite.any() else None,
             "out_dir": str(out_dir)}
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=2))
    log.info(f"stacked T{tile} {band} {ftag}: {n} pairs -> {stats['n_valid']:,} valid px")


def run_stack(cfg):
    setup_logging(cfg["out_root"])
    filt = collect_filtered(cfg["out_root"])
    if filt.empty:
        raise ValueError("no filtered results found - run the filter stage first")
    for (tile, band, rtag, ftag), g in filt.groupby(["tile", "band", "run_tag", "filter_tag"]):
        try:
            stack_group(cfg, tile, band, rtag, ftag, g.to_dict("records"))
        except Exception:
            log.exception(f"FAILED stack T{tile} {band} {rtag} {ftag}")
    log.info("stack finished")


def collect_stack(out_root):
    """One row per stacked result."""
    rows = [json.loads(p.read_text()) for p in sorted(Path(out_root).glob("T*/*/*/stacked/*/summary.json"))]
    return pd.DataFrame(rows)


def collect_track(out_root):
    """One row per finished tracking run."""
    rows = [json.loads(p.read_text()) for p in sorted(Path(out_root).glob("T*/*/*/*/summary.json"))]
    return pd.DataFrame(rows)


def collect_filtered(out_root):
    """One row per filtered result."""
    rows = [json.loads(p.read_text()) for p in sorted(Path(out_root).glob("T*/*/*/*/filtered/*/summary.json"))]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    config = load_config(sys.argv[1])
    stage = sys.argv[2] if len(sys.argv) > 2 else "all"
    for name, fn in (("prepare", run_prepare), ("benchmark", run_benchmark), ("track", run_track),
                     ("filter", run_filter), ("stack", run_stack)):
        if stage == name or (stage == "all" and name != "benchmark"):
            fn(config)
