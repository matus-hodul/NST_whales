"""TASK-005 unit tests (RUN_LOG §1.7): per-whale rule on hand-built toy scenes. Expected values computed by hand."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import whale_lib as wl  # noqa: E402
from whale_lib import ml, sl  # noqa: E402


def toy(labels, xy, pairs):
    """labels: list of (whale_id, window index); xy: list of (e, n) metres; pairs: list of (i, j)."""
    names = np.array([f"W{i}" for i in range(len(xy))])
    wt = pd.DataFrame([dict(whale_id=w, tile_filename=names[i], unit=ml.unit_of(w)) for w, i in labels])
    e = np.array([p[0] for p in xy], float)
    n = np.array([p[1] for p in xy], float)
    pr = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return ml.build_scene(names, e, n, wt, match="strict", pairs=pr)


def f32(*v):
    return np.array(v, dtype=np.float32)


def test_T1_one_whale_two_strips_one_detection():
    # w1 seen as A (window 0, raster 1) and B (window 1, raster 2); windows overlap -> pair (0, 1).
    # window 2: false positive far away; window 3: whale w2, low score.
    sc = toy([("w1A", 0), ("w1B", 1), ("w2", 3)], [(10, 10), (20, 15), (2500, 2500), (1500, 100)], [(0, 1)])
    oc = ml.ObjectCounter(sc, f32(0.9, 0.8, 0.7, 0.1))
    g, _ = wl.grid_eval(oc, sc, f32(0.9, 0.8, 0.7, 0.1), grid=(0.5,))
    r = g.iloc[0]
    assert (r.n_det, r.TP_det, r.FP_det) == (2, 1, 1)
    assert r.whales_found == 1 and r.obs_found == 2
    assert r.n_TP_det_multi_whale == 0 and r.n_whales_split == 0
    assert r.precision == 0.5 and r.recall == 0.5          # 1 of 2 whales
    go, _ = wl.grid_eval(oc, sc, f32(0.9, 0.8, 0.7, 0.1), unit="observation", grid=(0.5,))
    assert go.iloc[0].recall == pytest.approx(2 / 3)      # TASK-004 rule: 2 of 3 observations


def test_T2_one_detection_two_whales():
    sc = toy([("w1", 0), ("w2", 1)], [(10, 10), (20, 15)], [(0, 1)])
    s = f32(0.9, 0.8)
    g, _ = wl.grid_eval(ml.ObjectCounter(sc, s), sc, s, grid=(0.5,))
    r = g.iloc[0]
    assert (r.n_det, r.TP_det, r.FP_det) == (1, 1, 0)
    assert r.whales_found == 2 and r.recall == 1.0 and r.precision == 1.0
    assert r.n_TP_det_multi_whale == 1 and r.n_whales_split == 0


def test_T3_one_whale_split_over_two_detections():
    sc = toy([("w1A", 0), ("w1B", 1), ("w2", 2)], [(10, 10), (900, 900), (1500, 100)], [])
    s = f32(0.9, 0.8, 0.2)
    g, _ = wl.grid_eval(ml.ObjectCounter(sc, s), sc, s, grid=(0.5,))
    r = g.iloc[0]
    assert (r.n_det, r.TP_det, r.FP_det) == (2, 2, 0)
    assert r.whales_found == 1 and r.n_whales_split == 1 and r.recall == 0.5


def test_T4_found_rule_equals_direct_membership_random():
    rng = np.random.default_rng(7)
    nx = 15
    xy = [(i * 60.0 + 5, j * 60.0 + 5) for i in range(nx) for j in range(nx)]
    pairs = [(a, b) for a in range(len(xy)) for b in range(a + 1, len(xy))
             if abs(xy[a][0] - xy[b][0]) <= 60 and abs(xy[a][1] - xy[b][1]) <= 60 and rng.random() < 0.6]
    win = rng.choice(len(xy), 25, replace=False)
    labels, k = [], 0
    for u in range(10):
        for suffix in ("A", "B")[: rng.integers(1, 3)]:
            labels.append((f"w{u}{suffix}", int(win[k]))); k += 1
    sc = toy(labels, xy, pairs)
    s = rng.random(len(xy)).astype(np.float32)
    oc = ml.ObjectCounter(sc, s)
    for t in np.linspace(0.01, 0.99, 50):
        _, _, found_u, _ = oc.evaluate(float(t))
        direct, _, _ = wl.split_multi(oc, sc, float(t))
        assert np.array_equal(found_u > 0, direct)


def ap_scene():
    # w1 0.9; FP 0.8; w2 0.6; w3 0.0 (reached only at t = 0)
    sc = toy([("w1", 0), ("w2", 2), ("w3", 3)], [(10, 10), (900, 900), (1500, 100), (2500, 2500)], [])
    return sc, f32(0.9, 0.8, 0.6, 0.0)


def test_T5_whale_AP_hand_value_and_endpoint():
    sc, s = ap_scene()
    th, _, _ = ml.stepc_thresholds(s)
    _, cur, _ = wl.sweep(sc, s, th, "whale")
    h = wl.headline(cur, sc, "whale")
    # thresholds > 0: R 1/3 at P 1 (t in (0.8, 0.9]), then R 2/3 at P 2/3 (t in (0, 0.6]); t = 0 excluded
    assert h["AP"] == pytest.approx(1 / 3 + (1 / 3) * (2 / 3), abs=1e-15)
    # t = 0 adds R 1 at P 3/4 (diagnostic only)
    assert h["AP_incl_t0_diagnostic"] == pytest.approx(5 / 9 + (1 / 3) * 0.75, abs=1e-15)
    assert h["P_05"] == pytest.approx(2 / 3) and h["R_05"] == pytest.approx(2 / 3) and h["whales_found_05"] == 2


def test_T6_bootstrap_unit_weights_and_whale_recall():
    sc, s = ap_scene()
    th, _, _ = ml.stepc_thresholds(s)
    _, cur, arr = wl.sweep(sc, s, th, "whale")
    h = wl.headline(cur, sc, "whale")
    i05 = int(np.flatnonzero(th == 0.5)[0])
    one = wl.boot(sc, arr, th, np.ones((1, 3)), np.ones((1, sc.n_blocks)), "whale", cols=[i05])
    assert abs(one["AP"][0] - h["AP"]) < 1e-12
    assert abs(one[("P", i05)][0] - h["P_05"]) < 1e-12 and abs(one[("R", i05)][0] - h["R_05"]) < 1e-12
    w = np.array([[2.0, 0.0, 1.0]])                       # units w1, w2, w3: w1 x2, w2 absent, w3 x1
    b = wl.boot(sc, arr, th, w, np.ones((1, sc.n_blocks)), "whale", cols=[i05])
    assert b[("R", i05)][0] == pytest.approx(2 / 3)       # found at 0.5: w1 (weight 2) of total weight 3
    assert b[("P", i05)][0] == pytest.approx(2 / 3)       # TP credit 2 (w1 x2), FP 1


def test_T7_threshold_one_and_float32_diagnostic():
    sc = toy([("w1", 0)], [(10, 10), (900, 900), (1500, 100)], [])
    s = f32(1.0, 0.99999994, 0.9)
    g, _ = wl.grid_eval(ml.ObjectCounter(sc, s), sc, s, grid=(0.9, 0.99, 1.0))
    assert list(g["n_pos_windows"]) == [2, 2, 1]          # float32(0.9) < 0.9 in float64: not counted at 0.9
    assert list(g["n_float32_disagree"]) == [1, 0, 0]
    assert wl.float32_disagreement(f32(0.99), 0.99) == 0


def test_T8_observation_mode_equals_score_lib():
    sc = toy([("w1A", 0), ("w1B", 1), ("w2", 3)], [(10, 10), (20, 15), (2500, 2500), (1500, 100)], [(0, 1)])
    s = f32(0.9, 0.8, 0.7, 0.6)
    th, _, _ = ml.stepc_thresholds(s)
    _, a, arr_a = sl.sweep(sc, s, th)
    _, b, arr_b = wl.sweep(sc, s, th, "observation")
    assert a.equals(b.drop(columns="found_whales"))
    assert all(np.array_equal(x, y) for x, y in zip(arr_a, arr_b))
    assert sl.headline(a) == wl.headline(b, sc, "observation")
    _, c, _ = wl.sweep(sc, s, th, "whale")
    assert (c["found_whales"] <= c["found_ids"]).all()
