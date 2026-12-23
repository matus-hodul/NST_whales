"""TASK-008 S1 (DEC-008): the corrected stretch clips to [0, 255] at both ends and equals the old code in range.
Repository copy of the TASK-008 tests/test_stretch.py. Repository edits: the old test-tile stretch is the arithmetic of
original/tiling.py, written out below (the TASK-008 test loaded it from a lab copy of the TASK-003 tile_lib.py);
water_mixed_tiles.py is imported from 4_detector_training/.
Run from 5_test_tiles_and_inference/: python -m pytest -q test_stretch.py (requirements/cpu_env_sdb.txt)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "4_detector_training"))


def old_stretch(band, min, max):  # arithmetic of original/tiling.py stretch (uint16 `band - min` wraps for band < min)
    output = ((band - min) / (max - min)) * 255
    output[output > 255] = 255
    return output


def test_tile_stretch_hand_values():
    import tile_lib as T
    b = np.array([52, 53, 54, 145, 237, 238, 1000], np.uint16)
    assert T.stretch(b, 53, 237).astype(np.uint8).tolist() == [0, 0, 1, 127, 255, 255, 255]


def test_tile_stretch_equals_old_in_range():
    import tile_lib as T
    rng = np.random.default_rng(1)
    for lo, hi in ((53, 237), (96, 223), (111, 239)):
        b = rng.integers(lo, hi + 200, size=(50, 60)).astype(np.uint16)       # in range and above max
        assert np.array_equal(T.stretch(b, lo, hi).astype(np.uint8), old_stretch(b, lo, hi).astype(np.uint8))
    b = np.array([52], np.uint16)
    assert old_stretch(b, 53, 237).astype(np.uint8)[0] == 255                    # the old wrap, documented


def test_water_stretch_hand_values():
    import water_mixed_tiles as W
    b = np.array([52, 53, 54, 145, 237, 238, 1000], np.uint16)
    assert W.stretch_clip(b, 53, 237).tolist() == [0, 0, 1, 127, 255, 255, 255]
    assert W.stretch_wrap(np.array([238], np.uint16), 53, 237)[0] == 0           # old: 256.39 -> wraps to 0


def test_water_stretch_equals_old_in_range():
    import water_mixed_tiles as W
    rng = np.random.default_rng(2)
    for lo, hi in ((53, 237), (96, 223), (111, 239)):
        b = rng.integers(lo, hi + 1, size=(50, 60)).astype(np.uint16)
        assert np.array_equal(W.stretch_clip(b, lo, hi), W.stretch_wrap(b, lo, hi))
        assert np.array_equal(W.stretch_clip(b, lo, hi), _tile_equiv(b, lo, hi))


def _tile_equiv(b, lo, hi):
    import tile_lib as T
    return T.stretch(b, lo, hi).astype(np.uint8)
