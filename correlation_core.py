# -*- coding: utf-8 -*-
"""
correlation_core.py - correlation of one image pair and the helpers around it.

    parse_date_from_filename   acquisition date from Sentinel-2 / Landsat 8-9 file names
    get_deltaT                 time between two dates in years
    run_correlation            oversample, GPU block matching (block_matching.py), offsets -> px or m/yr
    get_displ_magnitude / get_displ_angle / get_aspect / get_angle_mismatch
    apply_filters              aspect, forward-backward (e_fb) and peak-correlation (cmax) filters
    naof2 / naof2_uint16       NAOF2 orientation filter (TerraTrack preprocessing)

Block size (bs), search radius (sr) and oversampling factor (osp) are arguments, not hardcoded.
The GPU kernels are imported from block_matching.py, which must sit in the same folder.
"""

import os
import re

import numpy as np
import pandas as pd
from pathlib import Path
import sys

try:
    sys.path.append(str(Path(__file__).resolve().parent))   # block_matching.py sits next to this file
    sys.path.append(str(Path(__file__).resolve().parent.parent / 'numba_cuda_block_matching'))
    from block_matching import block_matching_masked_ncc_uint_nonzero as block_match
    from block_matching import block_matching_masked_ncc_uint_nonzero_fb as block_match_fb
    _BLOCK_MATCH_IMPORT_ERROR = None
except Exception as exc:  # reported when run_correlation is called
    block_match = None
    block_match_fb = None
    _BLOCK_MATCH_IMPORT_ERROR = exc


# ---------------------------------------------------------------------------
# Date parsing from filenames
# ---------------------------------------------------------------------------

# Sentinel-2, e.g. T19PGM_20260428T145731_B03.jp2  -> 20260428
_S2_PATTERN = re.compile(r'_(\d{8})T\d{6}_')

# Landsat 8/9, e.g. LC08_L1TP_004053_20260530_20260604_02_T1_B8.TIF -> 20260530 (first date = acquisition)
# the last group accepts T1, T2 and RT (real-time) products
_LANDSAT_PATTERN = re.compile(r'_(\d{8})_\d{8}_\d{2}_[A-Z0-9]{2}')


def parse_date_from_filename(path_or_name):
    """
    Extract the acquisition date (as 'YYYYMMDD' string) from a Sentinel-2 or
    Landsat 8/9 filename.

    Raises ValueError if no known pattern matches.
    """
    name = os.path.basename(str(path_or_name))

    m = _S2_PATTERN.search(name)
    if m:
        return m.group(1)

    m = _LANDSAT_PATTERN.search(name)
    if m:
        return m.group(1)

    raise ValueError(
        f"Could not parse an acquisition date from filename '{name}'. "
        "Expected a Sentinel-2 pattern (e.g. '..._20260428T145731_...') "
        "or a Landsat 8/9 pattern (e.g. 'LC08_L1TP_004053_20260530_20260604_02_T1_...')."
    )

def try_parse_date_from_filename(path_or_name):
    """
    Same as parse_date_from_filename(), but returns None instead of ValueError when filename doesn't match the S2 or Landsat pattern
    """
    try:
        return parse_date_from_filename(path_or_name)
    except ValueError:
        return None

def get_deltaT(d1, d2):
    """Time between two dates in years: days / 365.25."""
    date1 = pd.to_datetime(d1)
    date2 = pd.to_datetime(d2)
    deltaT_y = (date2 - date1).days / 365.25
    return deltaT_y

def run_correlation(d1, d2, date1, date2, bs, sr, osp, pixel_size, output_mode, mask_in=None, use_fb=False,
                    skip=None, remove_median=True, return_all=False, block_min_valid_frac=0.5, nthreads_exp=8):
    """
    Correlate two co-registered image chips and return the displacement of every native pixel.

    Parameters
    ----------
    d1, d2 : 2D numpy arrays, same shape - image chips at native resolution, 0 = nodata
    date1, date2 : str or datetime - acquisition dates of d1 / d2
    bs : int - block WIDTH in oversampled pixels (odd; an even bs is used as bs+1)
    sr : int - search radius in oversampled pixels
    osp : int - oversampling factor
    pixel_size : float - ground sampling distance of d1/d2 in metres per pixel
    output_mode : "m_yr" or "pixel" - "m_yr" scales the native-pixel displacement by pixel_size and
                  deltaT to a rate in m/yr; "pixel" returns the displacement in native pixels (offset / osp).
    mask_in : 2D numpy array, same shape, or None
        1 = pixel is EXCLUDED: its data are set to 0 in both images (e.g. clouds). None = nothing excluded.
        Note: all-ones would remove every pixel.
    use_fb : bool - True runs the forward-backward kernel and also returns the error map efb2
    skip : 2D bool array, shape (n, n), or None
        True = do NOT compute a result at this native pixel. The pixel's DATA are kept and still used as
        neighbours of other pixels (same as the osp lattice mask below). Not the same as mask_in, which
        sets the data to 0 so the pixel is removed from every calculation (clouds).
    remove_median : bool - False skips the median subtraction of u and v
    return_all : bool - True returns ONE dict with every kernel layer instead of the 4 values below:
        u, v, cmax, cmean, cstd, sstd, tstd, efb2 (kernel names; NaN where there is no result).
        cmax/cmean/cstd are 0-1, sstd/tstd are image DN (std of the source/target block), efb2 in osp px^2.
    block_min_valid_frac : kernel min_valid_frac - share of common non-zero pixels a block needs
    nthreads_exp : kernel threads per block = 2**nthreads_exp

    Returns (return_all=False)
    -------
    u, v : 2D arrays, displacement in m/yr or native px (median removed if remove_median)
    c_best : 2D array, peak correlation (cmax) in [0, 1]
    efb2 : 2D array, forward-backward error in oversampled px^2, or None if use_fb is False
    """
    if block_match is None:
        raise ImportError(
            "Could not import block_matching_masked_ncc_uint_nonzero "
            "from block_matching.py. Make sure block_matching.py is in the same "
            "folder as correlation_core.py and that numba with CUDA is installed. "
            f"Underlying import error: {_BLOCK_MATCH_IMPORT_ERROR!r}"
        )

    import scipy.ndimage

    if d1.shape != d2.shape:
        raise ValueError(f"d1 and d2 must have the same shape, got {d1.shape} vs {d2.shape}")

    if mask_in is None:
        mask_in = np.zeros(d1.shape, dtype=int)

    p = scipy.ndimage.zoom(d1, osp, grid_mode=True, mode='grid-constant')
    q = scipy.ndimage.zoom(d2, osp, grid_mode=True, mode='grid-constant')

    # compute a result only at the oversampled pixel in the centre of each native pixel (mask False);
    # match_off = index of that centre inside each osp x osp cell
    match_off = (osp - 1) // 2
    mask = np.ones(p.shape, dtype=bool)
    mask[match_off::osp, match_off::osp] = False
    if skip is not None:
        mask[match_off::osp, match_off::osp] |= skip   # data untouched, only the result is not computed

    # excluded pixels (mask_in = 1): data set to 0 in both images and no result
    ext_mask = scipy.ndimage.zoom(mask_in, osp, order=0, grid_mode=True, mode='grid-constant')
    p[ext_mask == 1] = 0
    q[ext_mask == 1] = 0
    mask = mask | ext_mask
    mask = mask.astype(int)

    efb2 = None                                   # forward-backward error, only with use_fb

    if use_fb:
        if block_match_fb is None:
            raise ImportError(
                    "Could not import block_match_fb from block_matching.py"    
                )
        u, v, cmax8, cmean8, cstd8, sstd, tstd, efb2 = block_match_fb(
            p, q, mask, bs, sr, min_valid_frac=block_min_valid_frac, nthreads_exp=nthreads_exp)
    else:
        u, v, cmax8, cmean8, cstd8, sstd, tstd = block_match(
            p, q, mask, bs, sr, min_valid_frac=block_min_valid_frac, nthreads_exp=nthreads_exp)
    
    # keep only the native-pixel centres
    c_best = cmax8[match_off::osp, match_off::osp]    # peak correlation of the best match
    u_best = u[match_off::osp, match_off::osp]
    v_best = v[match_off::osp, match_off::osp]

    # mask at native resolution (True = no result)
    mask_or = mask[match_off::osp, match_off::osp]

    assert u_best.shape == d1.shape
    assert v_best.shape == d1.shape
    assert c_best.shape == d1.shape

    # invalid matches (-128 from the kernel) -> NaN
    u_best = u_best.astype(np.float64)
    v_best = v_best.astype(np.float64)
    invalid_match = (u_best == -128) | (v_best == -128)
    u_best[invalid_match] = np.nan
    v_best[invalid_match] = np.nan

    # oversampled-pixel offsets -> native pixels
    u_native = u_best / osp
    v_native = v_best / osp

    if output_mode == "pixel":
        u_out = u_native
        v_out = v_native
    elif output_mode == "m_yr":
        deltaT = get_deltaT(date1, date2)
        u_out = (u_native * pixel_size) / deltaT
        v_out = (v_native * pixel_size) / deltaT
    else:
        raise ValueError(f"Unknown output_mode: {output_mode!r} (expected 'm_yr' or 'pixel')")

    # pixels without a result -> NaN, then the optional median removal (co-registration offset)
    u_out[mask_or == 1] = np.nan
    v_out[mask_or == 1] = np.nan
    if remove_median:
        u_nanmedian = np.nanmedian(u_out)
        v_nanmedian = np.nanmedian(v_out)
        u_out = u_out - u_nanmedian
        v_out = v_out - v_nanmedian

    efb2_out = None
    if efb2 is not None:
        efb2_best = efb2[match_off::osp, match_off::osp]
        assert efb2_best.shape == d1.shape

        efb2_out = efb2_best.astype(np.float64)
        efb2_out[efb2_out == -128] = np.nan
        efb2_out[invalid_match] = np.nan
        efb2_out[mask_or == 1] = np.nan
        
    if return_all:
        no_result = invalid_match | (mask_or == 1)

        def layer(a, scale=1.0):
            out = a[match_off::osp, match_off::osp].astype(np.float64) / scale
            out[no_result] = np.nan
            return out

        return {"u": u_out, "v": v_out, "cmax": layer(cmax8, 255), "cmean": layer(cmean8, 255),
                "cstd": layer(cstd8, 255), "sstd": layer(sstd), "tstd": layer(tstd), "efb2": efb2_out}

    return u_out, v_out, c_best / 255, efb2_out

def get_displ_magnitude(u, v):
    return np.sqrt(u ** 2 + v ** 2)

def get_displ_angle(u, v):
    displ_angle = (np.degrees(np.arctan2(u, -v)) + 360) % 360
    return np.where((u == 0) & (v == 0), np.nan, displ_angle)      # no motion -> no direction (arctan2 would give 180)

def get_aspect(elevation_data):
    dy, dx = np.gradient(elevation_data)
    aspect_angle = np.degrees(np.arctan2(-dx, dy))
    aspect_angle = (aspect_angle + 360) % 360
    return np.where((dx == 0) & (dy == 0), np.nan, aspect_angle)   # flat -> no aspect (arctan2 would give 0 = north)

def get_angle_mismatch(displ_angle, aspect):
    # ensure wrapping to (-180, 180]
    return (displ_angle - aspect + 180) % 360 - 180



def apply_filters(u, v, aspect=None, angle_threshold=None, efb2=None, efb_threshold=None,
                  cmax=None, cmax_threshold=None):
    """
    Post-filters. A pixel is rejected (u, v, magnitude -> NaN) when
      aspect filter : |motion direction - downslope direction| > angle_threshold   [deg]
      e_fb filter   : sqrt(efb2) > efb_threshold                                   [oversampled pixels]
      cmax filter   : cmax < cmax_threshold                                        [0-1]
    The cmax filter keeps only pixels whose best correlation is strong, a direct test of match quality.
    None as a threshold switches that filter off. The angle layer itself is returned unfiltered.
    Returns u, v, magnitude, angle, n_rejected_by_aspect, n_rejected_by_efb, n_rejected_by_cmax.
    """
    magnitude = get_displ_magnitude(u, v)
    angle = get_displ_angle(u, v)
    n_asp = n_efb = n_cmax = 0
    with np.errstate(invalid="ignore"):                       # NaN comparisons give False, no warning
        if aspect is not None and angle_threshold is not None:
            reject = np.abs(get_angle_mismatch(angle, aspect)) > angle_threshold
            n_asp = int(np.sum(reject & ~np.isnan(u)))
            u, v, magnitude = (np.where(reject, np.nan, a) for a in (u, v, magnitude))
        if efb2 is not None and efb_threshold is not None:
            reject = np.sqrt(efb2) > efb_threshold
            n_efb = int(np.sum(reject & ~np.isnan(u)))
            u, v, magnitude = (np.where(reject, np.nan, a) for a in (u, v, magnitude))
        if cmax is not None and cmax_threshold is not None:
            reject = cmax < cmax_threshold                    # NaN < x is False, so NaN is left alone
            n_cmax = int(np.sum(reject & ~np.isnan(u)))
            u, v, magnitude = (np.where(reject, np.nan, a) for a in (u, v, magnitude))
    return u, v, magnitude, angle, n_asp, n_efb, n_cmax


# ---------------------------------------------------------------------------
# NAOF2 orientation filter (TerraTrack preprocessing.py -> preprocess_image_stack.naof2)
# ---------------------------------------------------------------------------

# The four discrete second-derivative kernels of TerraTrack's naof2(), unchanged.
# All four are symmetric under a 180 degree rotation, so scipy's convolve (which flips the
# kernel) gives exactly the same answer as TerraTrack's cv2.filter2D (which does not flip).
# scipy mode="mirror" is cv2's default BORDER_REFLECT_101; this was checked numerically.
_NAOF2_KERNELS = (
    np.array([[-1.0, 2.0, -1.0]]),                                  # horizontal, 0 deg
    np.array([[-1.0], [2.0], [-1.0]]),                              # vertical, 90 deg
    np.array([[-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -1.0]]),  # diagonal, 45 deg
    np.array([[0.0, 0.0, -1.0], [0.0, 2.0, 0.0], [-1.0, 0.0, 0.0]]),  # anti-diagonal, 135 deg
)

# cos(a) + sin(a) is at most sqrt(2), and naof2 adds two such terms, so its output can never
# leave [-2*sqrt(2), +2*sqrt(2)] whatever the image contains. That fixed bound is what lets us
# map every image onto one uint16 scale without looking at the data.
NAOF2_BOUND = 2.0 * np.sqrt(2.0)


def naof2(im, variant="fixed"):
    """
    TerraTrack's orientation filter: for each pixel, how strong is the local edge in each of four
    directions, expressed as an angle rather than as a brightness. Two images taken under different
    illumination give similar orientations even when their reflectance differs, which is why this is
    applied before correlation. Returns float64 in [-2*sqrt(2), +2*sqrt(2)].

    variant:
      "fixed"      - the four directions really are horizontal, vertical and the two diagonals.
      "terratrack" - reproduces TerraTrack's preprocessing.py byte for byte. There the horizontal
                     kernel is written as np.array([-1, 2, -1]), a 1-D array of shape (3,), and
                     cv2.filter2D reads a 1-D kernel as a COLUMN, so it is applied vertically. filt1
                     and filt2 then come out identical, arctan2(filt1, filt1) is pi/4 or -3pi/4, and
                     the first two of the four terms collapse to +-sqrt(2) - the sign of the vertical
                     second derivative. The horizontal direction is never measured. This was verified
                     by running both libraries side by side. Use it only to reproduce their numbers.
    """
    from scipy.ndimage import convolve                              # scipy is already required by run_correlation
    ker = list(_NAOF2_KERNELS)
    if variant == "terratrack":
        ker[0] = ker[1]                                             # what cv2 actually applies there
    elif variant != "fixed":
        raise ValueError(f"naof2 variant must be 'fixed' or 'terratrack', got {variant!r}")
    a = [convolve(im.astype(np.float64), k, mode="mirror") for k in ker]
    at1 = np.arctan2(a[0], a[1])                                    # horizontal vs vertical edge strength
    at2 = np.arctan2(a[2], a[3])                                    # diagonal vs anti-diagonal
    # cos and sin of the angle instead of the angle itself: an angle wraps at +/-pi, and that jump
    # would look like a huge difference to the correlation. cos/sin are continuous across the wrap.
    return np.cos(at1) + np.sin(at1) + np.cos(at2) + np.sin(at2)


def naof2_uint16(im, nodata_mask=None, variant="fixed"):
    """
    naof2() mapped onto the uint16 scale the GPU kernel needs (0 = nodata, data in 1..65535).

    im : 2D array, native resolution, 0 = nodata
    nodata_mask : 2D bool, True = nodata. None means (im == 0).

    The map is the FIXED interval [-2*sqrt(2), +2*sqrt(2)] -> [1, 65535], not the image's own
    min/max, so every image of every date lands on exactly the same scale. TerraTrack instead
    rescales to 0-1 and then z-scores; both are linear, and a Pearson correlation is unchanged by
    any linear map, so the three routes agree to within one uint16 level (checked numerically).

    The kernels are 3x3, so one ring of pixels around every nodata hole is contaminated by that
    hole. Those pixels are set back to 0 as well, which is why the mask is grown by one pixel.
    Returns uint16, same shape as im.
    """
    from scipy.ndimage import binary_dilation
    bad = (im == 0) if nodata_mask is None else np.asarray(nodata_mask, dtype=bool)
    out = naof2(np.where(bad, 0.0, im), variant=variant)
    scaled = 1.0 + (np.clip(out, -NAOF2_BOUND, NAOF2_BOUND) + NAOF2_BOUND) / (2.0 * NAOF2_BOUND) * 65534.0
    grown = binary_dilation(bad, structure=np.ones((3, 3), bool))   # the 3x3 kernels reach one pixel
    return np.where(grown, 0, np.rint(scaled)).astype(np.uint16)
