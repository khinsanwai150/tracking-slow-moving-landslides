# -*- coding: utf-8 -*-
"""
raster_io.py - raster read/write helpers used by batch_tracking.py:
    write_temp_raster     write a 2D array as a Float32 GeoTIFF (NaN -> -9999)
    read_aligned_window   warp a raster (e.g. the DEM) onto a given grid
"""

import os
import tempfile
import time

import numpy as np
from osgeo import gdal

gdal.UseExceptions()


class WindowReadError(Exception):
    pass


def write_temp_raster(array, geotransform, projection_wkt, name_prefix, out_path=None, creation_options=None):
    """
    Write a 2D array to a Float32 GeoTIFF (NaN -> nodata -9999).
    out_path None: new file in the system temp directory.
    out_path given: write exactly there. creation_options: GDAL GTiff options.
    Returns the output file path.
    """
    if out_path is None:
        out_dir = os.path.join(tempfile.gettempdir(), "qgis_pixel_tracker")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{name_prefix}_{int(time.time() * 1000)}.tif")

    rows, cols = array.shape
    driver = gdal.GetDriverByName("GTiff")
    out_ds = driver.Create(out_path, cols, rows, 1, gdal.GDT_Float32, options=creation_options or [])
    out_ds.SetGeoTransform(geotransform)
    out_ds.SetProjection(projection_wkt)
    band = out_ds.GetRasterBand(1)
    arr = np.where(np.isnan(array), -9999.0, array).astype(np.float32)
    band.WriteArray(arr)
    band.SetNoDataValue(-9999.0)
    band.FlushCache()
    out_ds = None
    return out_path


def read_aligned_window(src_path, ref_gt, ref_proj_wkt, n):
    """
    Read src_path (e.g. a DEM), resampled/reprojected so it exactly matches
    the reference grid: same geotransform origin/pixel size, same
    projection, same shape.
    n : int -> square (n, n) grid; (rows, cols) tuple -> rectangle, e.g. the whole AoI crop.
    """
    rows, cols = (n, n) if np.isscalar(n) else (int(n[0]), int(n[1]))
    x_min = ref_gt[0]
    y_max = ref_gt[3]
    px_w = ref_gt[1]
    px_h = ref_gt[5]  # typically negative
    x_max = x_min + cols * px_w
    y_min = y_max + rows * px_h

    warp_opts = gdal.WarpOptions(
        format="MEM",
        outputBounds=(min(x_min, x_max), min(y_min, y_max), max(x_min, x_max), max(y_min, y_max)),
        width=cols,
        height=rows,
        dstSRS=ref_proj_wkt,
        resampleAlg=gdal.GRA_Bilinear,
    )
    out_ds = gdal.Warp("", src_path, options=warp_opts)
    if out_ds is None:
        raise WindowReadError(f"Could not warp/align DEM '{os.path.basename(src_path)}' to the reference grid.")

    arr = out_ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
    nodata = out_ds.GetRasterBand(1).GetNoDataValue()
    out_ds = None

    if nodata is not None:
        arr[arr == nodata] = np.nan

    if arr.shape != (rows, cols):
        raise WindowReadError(
            f"Aligned DEM window has shape {arr.shape}, expected ({rows}, {cols})."
        )

    return arr
