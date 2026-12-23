"""TASK-003 T1: tile regeneration (task record §3, fixed). Port of `testing/tiling.py::generateTile` + `saveTile`.

8-band WorldView-3 rasters: bands (5, 3, 2) = (red, green, blue) ("OR 5,3,2 for full-band imagery" in the archived code;
band 5 confirmed as the reference-pixel band by TASK-002). Stretch, constants, dtype behaviour and writer verbatim.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.image  # noqa: E402
import numpy as np  # noqa: E402
from rasterio.windows import Window  # noqa: E402

WINDOW_SIZE = 112
BANDS = (5, 3, 2)                     # red, green, blue
R_MIN, R_MAX = 53, 237                # "For CCB" constants, verbatim
G_MIN, G_MAX = 96, 223
B_MIN, B_MAX = 111, 239


def stretch(band, min, max):
    """TASK-008 S1 (DEC-008): signed floating point, clipped to [0, 255] (no wrap at either end). TASK-003/tiling.py
    computed `band - min` in uint16, which wrapped for band < min (-> 255). Identical for every value >= min."""
    output = ((np.asarray(band, dtype=np.float64) - min) / (max - min)) * 255
    output[output > 255] = 255
    output[output < 0] = 0
    return output


def generate_tile_literal(dataset, coll_off, row_off):
    """Line-by-line port of generateTile (tile part + nodata check). Returns (window uint8 HxWx3, nodata_check)."""
    window_red = dataset.read((BANDS[0]), window=Window(coll_off, row_off, WINDOW_SIZE, WINDOW_SIZE))
    window_grn = dataset.read((BANDS[1]), window=Window(coll_off, row_off, WINDOW_SIZE, WINDOW_SIZE))
    window_blu = dataset.read((BANDS[2]), window=Window(coll_off, row_off, WINDOW_SIZE, WINDOW_SIZE))
    nodata_check = False
    if 0 in window_red:
        nodata_check = True
    window_red = stretch(window_red, R_MIN, R_MAX).astype(np.uint8)
    window_grn = stretch(window_grn, G_MIN, G_MAX).astype(np.uint8)
    window_blu = stretch(window_blu, B_MIN, B_MAX).astype(np.uint8)
    window = np.dstack((window_red, window_grn, window_blu))
    return window, nodata_check


def stretch_strip(strip3):
    """strip3: raw (3, rows, width) uint16 in BANDS order -> uint8 (rows, width, 3), same per-pixel arithmetic."""
    r = stretch(strip3[0], R_MIN, R_MAX).astype(np.uint8)
    g = stretch(strip3[1], G_MIN, G_MAX).astype(np.uint8)
    b = stretch(strip3[2], B_MIN, B_MAX).astype(np.uint8)
    return np.dstack((r, g, b))


def ref_pixel(tile):
    """(bi, bj) of the brightest stretched red pixel, as generateTile (argmax = first maximum, row-major)."""
    return np.unravel_index(tile[:, :, 0].argmax(), tile[:, :, 0].shape)


def save_tile(path, tile):
    """saveTile's writer: matplotlib.image.imsave(outfile, tile)."""
    matplotlib.image.imsave(path, tile)
