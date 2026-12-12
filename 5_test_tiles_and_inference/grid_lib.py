"""TASK-002 (PROJECT_003) tile-grid regeneration. Specification: task record §3 (fixed).

`generate_ref_literal` is a line-by-line port of `testing/tiling.py::generateTile` (red band only, since only the
red band affects the reference point and the no-data check). `strip_refs` is a vectorised equivalent used for the
full regeneration; tests and `--check` runs assert it equals the literal port window by window.
Rasters are opened read-only; every pixel access is a windowed read.
"""
from __future__ import annotations

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

# Paths: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic
# unchanged. P001 and P003 are the two pan-sharpened 2021-04-24 WorldView-3 test strips.
import json as _json  # noqa: E402
import os as _os  # noqa: E402
_P = _json.load(open(_os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in _os.environ else {}
RASTERS = {
    "P001": _P.get("test_raster_P001", "<TEST_RASTER_P001>"),
    "P003": _P.get("test_raster_P003", "<TEST_RASTER_P003>"),
}
WINDOW_SIZE = 112
STRIDE = 0.75
STEP = int(WINDOW_SIZE * STRIDE)   # 84; tiling.py keeps x, y with x % 84.0 == 0 and y % 84.0 == 0
R_MIN, R_MAX = 53, 237
RED_BAND = 3


def stretch(band, min, max):  # verbatim from tiling.py (including dtype behaviour of `band - min`)
    output = ((band - min) / (max - min)) * 255
    output[output > 255] = 255
    return output


def offsets(n: int) -> np.ndarray:
    """Offsets visited by tiling.py's np.ndindex loop along one axis (x % 84.0 == 0)."""
    return np.array([v for v in range(n) if v % (WINDOW_SIZE * STRIDE) == 0], dtype=np.int64)


def transformer_for(ds) -> Transformer:
    return Transformer.from_crs(int(str(ds.crs)[5:]), 4326)   # as tiling.py: no always_xy


def generate_ref_literal(ds, col_off: int, row_off: int, tr: Transformer | None = None):
    """Port of generateTile for one window: returns (kept, (lat, lon), (bi, bj))."""
    window_red = ds.read((RED_BAND), window=Window(col_off, row_off, WINDOW_SIZE, WINDOW_SIZE))
    nodata_check = False
    if 0 in window_red:
        nodata_check = True
    window_red = stretch(window_red, R_MIN, R_MAX).astype(np.uint8)
    brightest_index = np.unravel_index(window_red.argmax(), window_red.shape)
    coordinates = rasterio.transform.xy(ds.transform, row_off + brightest_index[0], col_off + brightest_index[1])
    transformer = tr or transformer_for(ds)
    coordinates = transformer.transform(coordinates[0], coordinates[1])
    full = window_red.shape == (WINDOW_SIZE, WINDOW_SIZE)
    kept = bool(full and nodata_check == False)  # noqa: E712  (as tiling.py)
    return kept, (float(coordinates[0]), float(coordinates[1])), (int(brightest_index[0]), int(brightest_index[1]))


def strip_refs(strip_raw: np.ndarray, col_offs: np.ndarray):
    """Vectorised generateTile over the windows of one strip (rows row_off .. row_off+111, full width).

    strip_raw: raw red band, shape (112, width). col_offs: window column offsets with col_off + 112 <= width.
    Returns (has_zero[bool], bi[int], bj[int]) per window. The stretch is per pixel, so stretching the whole strip
    and slicing equals stretching each window; argmax on the row-major flattened window = first maximum.
    """
    assert strip_raw.shape[0] == WINDOW_SIZE
    st = stretch(strip_raw, R_MIN, R_MAX).astype(np.uint8)
    z = strip_raw == 0
    n = len(col_offs)
    has_zero = np.empty(n, bool)
    bi = np.empty(n, np.int64)
    bj = np.empty(n, np.int64)
    cols = np.arange(WINDOW_SIZE)
    for a in range(0, n, 256):
        c = col_offs[a:a + 256]
        idx = c[:, None] + cols[None, :]                         # (m, 112)
        win = st[:, idx].transpose(1, 0, 2).reshape(len(c), -1)  # (m, 112*112) row-major per window
        am = win.argmax(axis=1)
        bi[a:a + len(c)], bj[a:a + len(c)] = np.divmod(am, WINDOW_SIZE)
        has_zero[a:a + len(c)] = z[:, idx].any(axis=(0, 2))
    return has_zero, bi, bj


def ref_latlon(ds, rows, cols, tr: Transformer | None = None):
    """Vectorised version of tiling.py's xy + transform (pixel-centre convention of rasterio.transform.xy)."""
    xs, ys = rasterio.transform.xy(ds.transform, np.asarray(rows), np.asarray(cols))
    lat, lon = (tr or transformer_for(ds)).transform(np.asarray(xs, float), np.asarray(ys, float))
    return np.asarray(lat, float), np.asarray(lon, float)


def overlap_pairs(xc, yc, w, h, eps_report=1e-6):
    """All pairs (i<j) of axis-aligned boxes (centre xc, yc; size w, h) that overlap with positive area (strict).
    Returns (pairs, n_degenerate) where n_degenerate counts overlapping pairs whose overlap on an axis is <= eps."""
    from scipy.spatial import cKDTree
    xc, yc, w, h = (np.asarray(v, float) for v in (xc, yc, w, h))
    r = float(max(w.max(), h.max()))
    pairs = cKDTree(np.c_[xc, yc]).query_pairs(r, p=np.inf, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 2), np.int64), 0
    i, j = pairs[:, 0], pairs[:, 1]
    ox = (w[i] + w[j]) / 2 - np.abs(xc[i] - xc[j])
    oy = (h[i] + h[j]) / 2 - np.abs(yc[i] - yc[j])
    keep = (ox > 0) & (oy > 0)
    ndeg = int(np.sum(keep & ((ox <= eps_report) | (oy <= eps_report))))
    return pairs[keep].astype(np.int64), ndeg


def footprint(ds, row_off, col_off):
    """True window footprint in the raster CRS: (xmin, xmax, ymin, ymax) from the four window corners."""
    row_off = np.asarray(row_off, float); col_off = np.asarray(col_off, float)
    T = ds.transform
    xs, ys = [], []
    for dr in (0, WINDOW_SIZE):
        for dc in (0, WINDOW_SIZE):
            x = T.a * (col_off + dc) + T.b * (row_off + dr) + T.c
            y = T.d * (col_off + dc) + T.e * (row_off + dr) + T.f
            xs.append(x); ys.append(y)
    xs, ys = np.array(xs), np.array(ys)
    return xs.min(0), xs.max(0), ys.min(0), ys.max(0)
