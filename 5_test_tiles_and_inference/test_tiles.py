"""Tests for tile_lib (T1). Synthetic tests run anywhere; the archived-original test reads the rasters (windowed).
Run: envs/sdb python -m pytest -q test_tiles.py"""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import tile_lib as tl

# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic unchanged.
import json  # noqa: E402
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
VAL = _P.get("original_new_model_extract_root", "<ORIGINAL_NEW_MODEL_EXTRACT_ROOT>") + "/new_model/Validation"


def test_stretch_clips_both_ends():
    # TASK-008 S1 (corrected stretch): 0 and 52 -> below 0 -> 0 (the original code wrapped them to 255);
    # 53 -> 0; 145 -> 127.5 -> 127; 237 -> 255; 238 and 65535 -> above 255 -> 255
    b = np.array([[0, 52, 53, 145, 237, 238, 65535]], dtype=np.uint16)
    out = tl.stretch(b.copy(), 53, 237).astype(np.uint8)
    assert out.tolist() == [[0, 0, 0, 127, 255, 255, 255]]


def test_strip_equals_per_window():
    rng = np.random.default_rng(0)
    strip = rng.integers(0, 400, size=(3, 112, 300), dtype=np.uint16)
    full = tl.stretch_strip(strip)
    for c in (0, 84, 168):
        w = np.dstack([tl.stretch(strip[i][:, c:c + 112], *lim).astype(np.uint8)
                       for i, lim in enumerate([(53, 237), (96, 223), (111, 239)])])
        assert np.array_equal(full[:, c:c + 112], w)


def test_imsave_roundtrip_rgba():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.png")
        tl.save_tile(p, t)
        im = Image.open(p)
        assert im.mode == "RGBA" and im.size == (112, 112)
        a = np.asarray(im)
        assert np.array_equal(a[:, :, :3], t) and (a[:, :, 3] == 255).all()


def _originals():
    rows = []
    for d, strip_prefix in (("whale_tiles_BACKUP", False), ("whale_tiles", True)):
        for f in sorted(os.listdir(os.path.join(VAL, d))):
            name = f[f.index("("):] if strip_prefix else f
            rows.append((d, f, name))
    return rows


@pytest.mark.skipif(not os.path.isdir(VAL), reason="archive not present")
def test_archived_originals_pixel_identical_sample():
    """Failing-first test: 5 archived original tiles (unambiguous names) regenerate pixel-identically."""
    import rasterio
    import grid_lib as gl
    wt = pd.read_csv("results/G2_window_table.csv.gz")
    prefix = wt["name_primary"].str[:-8]
    k = prefix.map(prefix.value_counts())
    by_name = wt.assign(k=k).set_index("name_primary")
    done = 0
    for d, f, name in _originals():
        if name not in by_name.index or by_name.loc[name, "k"] != 1:
            continue
        r = by_name.loc[name]
        with rasterio.open(gl.RASTERS[r["raster"]]) as ds:
            tile, nod = tl.generate_tile_literal(ds, int(r["col_off"]), int(r["row_off"]))
        assert not nod
        orig = np.asarray(Image.open(os.path.join(VAL, d, f)))
        assert orig.shape == (112, 112, 4)
        assert np.array_equal(orig[:, :, :3], tile), name
        assert (orig[:, :, 3] == 255).all()
        done += 1
        if done == 5:
            break
    assert done == 5
