# Sentinel-2 feature tracking for slow-moving landslides

GPU block matching (feature tracking) of Sentinel-2 image pairs to map slow ground displacement over an area
of interest (AoI). Built for an M.Sc. internship project on slow-moving landslides in Venezuela.

For every image pair the code oversamples both images, finds the best-matching shift of every pixel with a
masked Pearson correlation on the GPU, checks it with a forward–backward match, converts it to m/yr, removes
the common co-registration offset, filters it, and finally stacks all pairs into one median displacement map.

Read the detailed report here: https://up-rs-esp.github.io/KhinSanWai_SlowMovingLandslides/#introduction

## Files

| file | what it does |
|---|---|
| `batch_tracking.py` | the pipeline: find images, make pairs, crop the AoI, GPU tracking in chunks, filters, stacking |
| `correlation_core.py` | correlation of one pair (`run_correlation`), filters, angle/aspect helpers, NAOF2 filter |
| `block_matching.py` | numba CUDA kernels: masked Pearson correlation, forward–backward matching |
| `raster_io.py` | GeoTIFF writing and DEM warping  |
| `wf1_raw.ipynb` | workflow 1: raw L2A reflectance |
| `wf2_naof2.ipynb` | workflow 2: NAOF2 orientation filter before matching (TerraTrack preprocessing) |

## Requirements

- NVIDIA GPU with CUDA, and `numba` with CUDA support
- Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`
- `GDAL` Python bindings (`osgeo`)
- `pvlib` (only for the sun-azimuth pair rule)

## Input data

- Sentinel-2 L2A single-band GeoTIFFs (uint16, 0 = nodata), all of one tile on the same pixel grid
- The file name must contain the tile and the sensing time, e.g. `RT_T19PGM_A012906_20171211T145720_B04.tif`
- AoI as a vector file (e.g. GeoPackage); a DEM is needed only for the aspect filter

## How to run

1. Put the four `.py` files in one folder and set `CODE_DIR` in the notebook to that folder.
2. Edit only the `CONFIG` cell (paths, bands, parameters, pair rules, filters).
3. Run the cells in order: prepare → (benchmark) → track → filter → stack → display.

**COMPUTE** cells write files to `out_root`; **DISPLAY** cells only read them. Finished work is skipped when a
stage runs again (unless `overwrite = True`). Restart the kernel after changing a `.py` file.

From a terminal (e.g. inside `tmux` for long GPU runs):

```
python batch_tracking.py <out_root>/config.json [prepare|benchmark|track|filter|stack|all]
```

## Main settings (values used in the project)

| key | value | meaning |
|---|---|---|
| `bands` | `["B4"]` | Sentinel-2 bands to track |
| `param_sets` | `[{"bs": 127, "sr": 7, "osp": 7}]` | block WIDTH and search radius in oversampled px, oversampling factor → block ≈ 181 m, search 10 m, step 1/7 px |
| `min_gap_days` | `2192` | at least 6 years between the two images |
| `max_sun_az_diff` | `10` | sun azimuths of the two images differ ≤ 10° |
| `preprocess` | `"none"` / `"naof2"` | raw reflectance or NAOF2 orientation filter |
| `aoi_shape` | `"bbox"` | compute the AoI bounding box (`"polygon"` = polygon only) |
| `use_fb` | `True` | forward–backward check (gives the error map `efb2`) |
| `remove_median` | `True` | remove the co-registration offset (median of u and v) |
| `filter_sets` | efb √2, aspect 45°, cmax 0.7 | post-filters; `None` switches one off |
| `stack_min_pairs` | `5` | a stacked pixel needs at least this many valid pairs |
| `nthreads_exp` | `8` | GPU threads per block = 2⁸ (10 failed on our GPU) |

## Outputs

```
out_root/
  config.json  inventory.csv  pairs.csv  plan.csv  log.txt
  T<tile>/  aoi_bbox.tif  aoi_polygon.tif  aspect_deg.tif  crop_grid.json
  T<tile>/<band>/<run tag>/<date1>_<date2>/raw/*.tif                 tracking result, not filtered
  T<tile>/<band>/<run tag>/<date1>_<date2>/filtered/<filter tag>/    filtered result
  T<tile>/<band>/<run tag>/stacked/<filter tag>/                     median over all pairs
```

Stacked layers: `u`, `v`, `magnitude`, `angle`, `n_pairs`.

## Conventions

- `u` = east–west displacement (+ east), `v` = north–south displacement in image rows (+ south)
- units: m/yr (`output_mode = "m_yr"`) or native pixels (`"pixel"`); time = days / 365.25
- `angle`: 0° = north, clockwise; NaN where there is no motion
- 0 = nodata in the input images; NaN = no result in the outputs (written as −9999 in the GeoTIFFs)

## Credits and references

- NAOF2 orientation filter: TerraTrack (Nava et al. 2026), originally from GIV (Van Wyk de Vries and Wickert 2021)
- Sun position: NREL solar position algorithm (Reda and Andreas 2004) via pvlib (Holmgren et al. 2018)
- The Numba CUDA block matching code was provided by Dr. Aljoscha Rheinwalt as part of the Big Data Analytics class.
