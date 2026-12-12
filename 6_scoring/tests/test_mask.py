"""Unit tests for a2_mask.square_hits (expected values by hand). Run: python -m pytest -q tests/test_mask.py (envs/sdb).
Geometry: pixel 0.3 m; grown square half-side 195.5 px = 58.65 m; window 33.6 m (half 16.8 m).
Boxes overlap on an axis iff |d| < 58.65 + 16.8 = 75.45 m."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from a2_mask import square_hits  # noqa: E402

H = 195.5 * 0.3      # 58.65
W = 33.6


def hits(dx, dy):
    pairs, touch = square_hits([1000.0], [5000.0], [1000.0 + dx], [5000.0 + dy], [W], [W], H)
    return len(pairs), touch


def test_half_side_value():
    assert abs(H - 58.65) < 1e-12


def test_inside_and_just_inside():
    assert hits(0, 0) == (1, 0)
    assert hits(75.45 - 0.01, 0) == (1, 0)          # 1 cm overlap -> masked
    assert hits(-(75.45 - 0.01), 30.0) == (1, 0)


def test_touching_edge_not_masked_but_counted():
    assert hits(75.45, 0) == (0, 1)
    assert hits(0, -75.45) == (0, 1)
    assert hits(75.45, 75.45) == (0, 1)               # corner contact


def test_outside():
    assert hits(75.45 + 0.3, 0) == (0, 0)
    assert hits(70.0, 76.0) == (0, 0)                 # x overlaps, y does not


def test_diagonal_overlap():
    assert hits(75.0, 75.0) == (1, 0)                 # 0.45 m overlap on both axes


def test_one_stride_neighbours_of_containing_window():
    # tile anchor at the centre of a window: windows at +-1 and +-2 strides (25.2 m) and +-3 strides (75.6 m)
    xs = np.array([-75.6, -50.4, -25.2, 0.0, 25.2, 50.4, 75.6]) + 1000.0
    pairs, touch = square_hits([1000.0], [5000.0], xs, np.full(7, 5000.0), np.full(7, W), np.full(7, W), H)
    assert sorted(pairs[:, 1].tolist()) == [1, 2, 3, 4, 5] and touch == 0


def test_two_anchors_two_rasters_style():
    # two anchors; a window between them is hit by both; distinct pairs returned
    pairs, _ = square_hits([0.0, 100.0], [0.0, 0.0], [50.0, 200.0], [0.0, 0.0], [W, W], [W, W], H)
    assert sorted(map(tuple, pairs.tolist())) == [(0, 0), (1, 0)]
