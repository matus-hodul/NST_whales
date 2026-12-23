"""Synthetic tests for water_mixed_tiles.py (no real imagery). Run from 4_detector_training/:
python -m pytest -q tests/test_water_mixed_tiles.py   (Python 3.12 with the packages in requirements/cpu_env_sdb.txt)"""
import argparse
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import water_mixed_tiles as wm  # noqa: E402

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402


def test_stretch_wraps_without_clip():
    b = np.array([[53, 145, 237, 238, 260, 52, 0]], dtype=np.uint16)
    out = wm.stretch_wrap(b, 53, 237)
    f = lambda v: int(np.floor(((v - 53) % 65536) / 184 * 255)) % 256   # noqa: E731
    assert out.dtype == np.uint8
    assert out.tolist() == [[f(int(v)) for v in b[0]]]
    assert out[0, 4] == 30          # (260 - 53) / 184 * 255 = 286.9 -> 286 -> wraps to 30, not clipped to 255


def _raster(path, h=300, w=320, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.integers(40, 400, size=(8, h, w), dtype=np.uint16)
    data[4, 250:, 300:] = 0                      # a no-data corner in band 5
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=8, dtype="uint16", crs="EPSG:32619",
                       transform=from_origin(400000.0, 4650000.0, 0.3, 0.3)) as ds:
        ds.write(data)


def test_stretch_clip_hand_values():
    # TASK-008 S1: 52 -> 0, 238 and 1000 -> 255; the original stretch wraps them (238 -> 0, 1000 -> 32)
    b = np.array([[52, 53, 54, 145, 237, 238, 1000]], dtype=np.uint16)
    assert wm.stretch_clip(b, 53, 237).tolist() == [[0, 0, 1, 127, 255, 255, 255]]
    assert wm.stretch_wrap(b, 53, 237)[0, 5:].tolist() == [0, 32]
    inr = np.arange(53, 238, dtype=np.uint16)
    assert np.array_equal(wm.stretch_clip(inr, 53, 237), wm.stretch_wrap(inr, 53, 237))


@pytest.mark.parametrize("stretch", ["wrap", "clip"])
@pytest.mark.parametrize("naming", ["brightest", "centre"])
def test_cut_then_verify_round_trip(tmp_path, monkeypatch, naming, stretch):
    r = tmp_path / "synthetic.tif"
    _raster(str(r))
    monkeypatch.setattr(wm, "RASTER", str(r))
    monkeypatch.chdir(tmp_path)
    wm.cmd_cut(argparse.Namespace(window=[0, 0, 300, 320], out="tiles", naming=naming, stretch=stretch))
    names = os.listdir(tmp_path / "tiles")
    # windows on the 84-px step that fit in 300 x 320: rows 0, 84, 168 (252 + 112 > 300); cols 0, 84, 168 (252 + 112 > 320)
    # the window at (168, 168) reaches the no-data corner (rows >= 250, cols >= 300)? 168 + 112 = 280 < 300: no.
    assert len(names) == 9
    wm.cmd_verify(argparse.Namespace(archived="tiles", stretch=stretch))
    import json
    out = json.load(open("results/water_mixed_verify.json"))
    assert out["identical"] == 9 and out["not_identical"] == 0
    assert out["naming_counts"] == {naming: 9}


def test_nodata_window_skipped(tmp_path, monkeypatch):
    r = tmp_path / "synthetic.tif"
    _raster(str(r), h=300, w=420)               # col 252 window (252..363) reaches the no-data corner at cols >= 300
    monkeypatch.setattr(wm, "RASTER", str(r))
    monkeypatch.chdir(tmp_path)
    wm.cmd_cut(argparse.Namespace(window=[168, 252, 112, 112], out="t2", naming="brightest"))
    assert os.listdir(tmp_path / "t2") == []
