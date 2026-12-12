"""Tests for grid_lib (TASK-002). Synthetic in-memory rasters only."""
import itertools

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

import grid_lib as gl


def _mem_raster(arr_bands, transform=None):
    nb, h, w = arr_bands.shape
    mf = MemoryFile()
    ds = mf.open(driver="GTiff", width=w, height=h, count=nb, dtype="uint16", crs="EPSG:32619",
                 transform=transform or from_origin(385143.6, 4654761.6, 0.3, 0.3))
    ds.write(arr_bands)
    ds.close()
    return mf.open()


def test_stretch_wraps_uint16_like_tiling():
    b = np.array([[0, 52, 53, 100, 237, 238, 300]], dtype=np.uint16)
    out = gl.stretch(b, 53, 237).astype(np.uint8)
    # 0 and 52 wrap (uint16 subtraction) -> clipped 255; 53 -> 0; 237 -> 255; above -> 255
    assert out.tolist() == [[255, 255, 0, int((47 / 184) * 255), 255, 255, 255]]


def test_vectorised_equals_literal_random():
    rng = np.random.default_rng(1)
    h, w = 112 + 84 * 2 + 5, 112 + 84 * 4 + 7
    bands = rng.integers(40, 260, size=(8, h, w)).astype(np.uint16)
    bands[4, rng.integers(0, h, 30), rng.integers(0, w, 30)] = 0             # zeros -> rejected windows
    bands[4, 10:20, 10:20] = 255                                             # ties
    ds = _mem_raster(bands)
    gl.RED_BAND = 5
    try:
        tr = gl.transformer_for(ds)
        co = gl.offsets(w); co = co[co + 112 <= w]
        for r in gl.offsets(h):
            if r + 112 > h:
                continue
            strip = ds.read(5, window=rasterio.windows.Window(0, int(r), w, 112))
            hz, bi, bj = gl.strip_refs(strip, co)
            lat, lon = gl.ref_latlon(ds, r + bi, co + bj, tr)
            for q, c in enumerate(co):
                kept, (la, lo), (b1, b2) = gl.generate_ref_literal(ds, int(c), int(r), tr)
                assert kept == (not hz[q])
                assert (b1, b2) == (bi[q], bj[q])
                assert la == lat[q] and lo == lon[q]
    finally:
        gl.RED_BAND = 3


def test_literal_rejects_partial_windows():
    bands = np.full((8, 150, 150), 100, np.uint16)
    ds = _mem_raster(bands)
    kept, _, _ = gl.generate_ref_literal(ds, 84, 0)
    assert kept is False                       # 150 - 84 = 66 < 112 columns
    kept, _, _ = gl.generate_ref_literal(ds, 0, 0)
    assert kept is True


def test_offsets_match_ndindex_rule():
    n = 1000
    expect = [v for v in range(n) if v % (112 * 0.75) == 0]
    assert gl.offsets(n).tolist() == expect == list(range(0, n, 84))


def test_overlap_pairs_geometry_and_bruteforce():
    s = 33.6
    # same raster: 84 px offset (25.2 m) overlaps, 168 px (50.4 m) does not; diagonal 84 px overlaps
    xc = np.array([0, 25.2, 50.4, 25.2, 0 + 33.6]); yc = np.array([0, 0, 0, 25.2, 100])
    w = np.full(5, s); h = np.full(5, s)
    p, nd = gl.overlap_pairs(xc, yc, w, h)
    assert sorted(map(tuple, p.tolist())) == [(0, 1), (0, 3), (1, 2), (1, 3), (2, 3)]
    # exactly touching (dx = 33.6) is not an overlap
    p, _ = gl.overlap_pairs(np.array([0, 33.6]), np.array([0, 0]), np.full(2, s), np.full(2, s))
    assert len(p) == 0
    rng = np.random.default_rng(7)
    for _ in range(5):
        n = 300
        xc = rng.uniform(0, 400, n); yc = rng.uniform(0, 400, n)
        w = rng.choice([33.6, 33.6000001], n); h = w.copy()
        p, _ = gl.overlap_pairs(xc, yc, w, h)
        bf = [(i, j) for i, j in itertools.combinations(range(n), 2)
              if abs(xc[i] - xc[j]) < (w[i] + w[j]) / 2 and abs(yc[i] - yc[j]) < (h[i] + h[j]) / 2]
        assert sorted(map(tuple, p.tolist())) == bf


def test_footprint_north_up():
    ds = _mem_raster(np.ones((8, 300, 300), np.uint16))
    xmin, xmax, ymin, ymax = gl.footprint(ds, np.array([84]), np.array([168]))
    assert xmin[0] == pytest.approx(385143.6 + 168 * 0.3) and xmax[0] == pytest.approx(385143.6 + 280 * 0.3)
    assert ymax[0] == pytest.approx(4654761.6 - 84 * 0.3) and ymin[0] == pytest.approx(4654761.6 - 196 * 0.3)
