"""B1 stretch (b) (task record §6, RM L1 2026-12-06): the coded WorldView-3 constants applied with the verbatim
tiling.py arithmetic on uint16 input (TASK-003 tile_lib.stretch + .astype(uint8)). envs/sdb, CPU."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b1_domainB as b1


def test_constants():
    assert b1.TEST_CONSTANTS == dict(R=[53, 237], G=[96, 223], B=[111, 239])


def test_verbatim_uint16_behaviour():
    raw = np.array([52, 53, 54, 145, 237, 238, 1000], np.uint16)
    out = b1.stretch_coded(raw, 53, 237)
    # 52 - 53 wraps to 65535 in uint16 -> clipped to 255 (as tiling.py on the test scene)
    # 54: 1/184*255 = 1.386 -> 1; 145: 92/184*255 = 127.5 -> 127; 237 -> 255; above max -> 255
    assert out.dtype == np.uint8
    assert out.tolist() == [255, 0, 1, 127, 255, 255, 255]


def test_matches_task003_tile_lib():
    # repository edit: tile_lib.py now lives in 5_test_tiles_and_inference/ of this repository
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                    "5_test_tiles_and_inference"))
    import tile_lib
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 600, size=(50, 50), dtype=np.uint16)
    for k, (lo, hi) in b1.TEST_CONSTANTS.items():
        ref = tile_lib.stretch(raw, lo, hi).astype(np.uint8)
        assert np.array_equal(b1.stretch_coded(raw, lo, hi), ref), k
