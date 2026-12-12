"""Unit tests for score_lib / score_windows (expected values computed by hand, not by the code under test).
Run: python -m pytest -q tests/test_score.py   (envs/sdb)"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_lib as sl  # noqa: E402
from score_lib import ml  # noqa: E402
import score_windows as sw  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inputs", "T2"))
import grid_lib as gl  # noqa: E402


def toy_scene(xc, wt_rows):
    xc = np.asarray(xc, float)
    yc = np.full_like(xc, 5000.0)
    w = np.full_like(xc, 33.6)
    pairs, _ = gl.overlap_pairs(xc, yc, w, w)
    image = np.array([f"U{i}" for i in range(len(xc))])
    wt = pd.DataFrame(wt_rows, columns=["whale_id", "tile_filename", "unit"])
    return ml.build_scene(image, xc, yc, wt, match="strict", pairs=pairs)


def test_single_whale_four_separate_units():
    # units 100 m apart (no overlap); whale w01 at U0. scores 0.9, 0.6, 0.3, 0.0
    sc = toy_scene([0, 100, 200, 300], [("w01", "U0", "w01")])
    s = np.array([0.9, 0.6, 0.3, 0.0], np.float32)
    th, _, _ = ml.stepc_thresholds(s)
    _, cur, _ = sl.sweep(sc, s, th)
    h = sl.headline(cur)
    # t = 0.5: U0, U1 positive -> 2 detections, 1 TP, 1 FP; P = 0.5, R = 1, F1 = 2/3
    assert h["n_det_05"] == 2 and h["TP_det_05"] == 1 and h["FP_det_05"] == 1
    assert h["P_05"] == 0.5 and h["R_05"] == 1.0 and abs(h["F1_05"] - 2 / 3) < 1e-15
    # recall rises 0 -> 1 at the first threshold <= 0.9, where only U0 is positive (P = 1) -> AP = 1
    assert h["AP"] == 1.0


def test_overlapping_units_merge_into_one_detection():
    # U0 and U1 overlap (10 m apart), U2 far; whale at U0. At t = 0.5: U0, U1, U2 positive -> 2 detections (1 TP, 1 FP)
    sc = toy_scene([0, 10, 500], [("w01", "U0", "w01")])
    s = np.array([0.9, 0.8, 0.7], np.float32)
    th, _, _ = ml.stepc_thresholds(s)
    _, cur, _ = sl.sweep(sc, s, th)
    h = sl.headline(cur)
    assert h["n_pos_tiles_05"] == 3 and h["n_det_05"] == 2 and h["TP_det_05"] == 1
    assert h["P_05"] == 0.5


def test_two_ids_one_missed_ap():
    # w01 at U0 (score 0.8), w02 at U2 (score 0.2); FP at U1 (score 0.6). Separate units.
    # thresholds descending: R = 0.5 first at t <= 0.8 (P = 1); then FP enters at 0.6 (P = 0.5);
    # R = 1 at t <= 0.2 with dets U0, U1, U2 -> P = 2/3. AP = 0.5 * 1 + 0.5 * 2/3 = 5/6
    sc = toy_scene([0, 100, 200], [("w01", "U0", "w01"), ("w02", "U2", "w02")])
    s = np.array([0.8, 0.6, 0.2], np.float32)
    th, _, _ = ml.stepc_thresholds(s)
    _, cur, _ = sl.sweep(sc, s, th)
    h = sl.headline(cur)
    assert abs(h["AP"] - 5 / 6) < 1e-12
    assert h["R_05"] == 0.5 and h["P_05"] == 0.5


def test_bootstrap_unit_weights_reproduce_estimate():
    sc = toy_scene([0, 100, 200], [("w01", "U0", "w01"), ("w02", "U2", "w02")])
    s = np.array([0.8, 0.6, 0.2], np.float32)
    names = {"m": "m"}
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        Hd, ARR, TH, OCS = sl.step_c(sc, {"m": s}, names, d, log=lambda *a: None)
        one = sl.boot_metrics(sc, ARR, TH, "m", np.ones((1, len(sc.units))), np.ones((1, sc.n_blocks)))
        assert abs(one["AP"][0] - 5 / 6) < 1e-12


def test_step_d_qc_accepts_undefined_precision_when_no_detections():
    # all scores < 0.5 -> 0 detections at 0.5 -> P@0.5 = NaN by metrics_lib.prf definition (headline and unit-weight
    # replay both NaN). The unit-weight QC must treat NaN == NaN as agreement (Part A2 L1 fix), not raise.
    sc = toy_scene([0, 100, 200], [("w01", "U0", "w01"), ("w02", "U2", "w02")])
    s = np.array([0.3, 0.2, 0.1], np.float32)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        Hd, ARR, TH, OCS = sl.step_c(sc, {"m": s}, {"m": "m"}, d, log=lambda *a: None)
        assert np.isnan(Hd.loc[0, "P_05"]) and Hd.loc[0, "n_det_05"] == 0
        BT, qc = sl.step_d(sc, Hd, ARR, TH, {"m": "m"}, [], d, reps=50)
        assert qc["m"]["P"] == 0.0 and qc["m"]["AP"] < 1e-12
        I = pd.read_csv(f"{d}/stepD_intervals.csv")
        r = I.loc[I["metric"] == "P@0.5"].iloc[0]
        assert r["n_valid"] == 0 and np.isnan(r["ci95_lo"]) and np.isnan(r["ci95_hi"])   # undefined in every replicate
        a = I.loc[I["metric"] == "AP"].iloc[0]
        assert a["n_valid"] == 50 and not np.isnan(a["ci95_lo"])
        sl.step_e(sc, OCS, {"m": "m"}, d, unit_label="windows")          # 0 detections at 0.5: no FP rows, must not raise
        assert len(pd.read_csv(f"{d}/stepE_missed_ids_t05.csv")) == 2


def _toy_G(xc):
    xc = np.asarray(xc, float)
    return pd.DataFrame(dict(wid=[f"U{i}" for i in range(len(xc))], xc=xc, yc=np.full_like(xc, 5000.0),
                             w=np.full_like(xc, 33.6), h=np.full_like(xc, 33.6)))


def _scene_from_G(G, wt_rows):
    pairs, _ = gl.overlap_pairs(G["xc"], G["yc"], G["w"], G["h"])
    wt = pd.DataFrame(wt_rows, columns=["whale_id", "tile_filename", "unit"])
    return ml.build_scene(G["wid"].to_numpy(), G["xc"].to_numpy(), G["yc"].to_numpy(), wt, match="strict", pairs=pairs)


def test_masked_unit_cannot_bridge_detections():
    # U0-U1-U2 at 0, 20, 40 m: U0~U1 and U1~U2 overlap, U0~U2 do not (40 > 33.6). Whale at U0, all scores 0.9.
    # Unmasked: one connected detection (TP) -> P = 1. U1 masked: U0 (TP) and U2 (FP) separate -> 2 dets, P = 0.5.
    G = _toy_G([0, 20, 40])
    s = np.full(3, 0.9, np.float32)
    sc = _scene_from_G(G, [("w01", "U0", "w01")])
    _, cur, _ = sl.sweep(sc, s, ml.stepc_thresholds(s)[0])
    h = sl.headline(cur)
    assert h["n_det_05"] == 1 and h["P_05"] == 1.0
    Gk, nm = sw.apply_mask(G, ["U1"])
    assert nm == 1 and list(Gk["wid"]) == ["U0", "U2"]
    sk = _scene_from_G(Gk, [("w01", "U0", "w01")])
    sm = np.full(2, 0.9, np.float32)
    _, cur, _ = sl.sweep(sk, sm, ml.stepc_thresholds(sm)[0])
    h = sl.headline(cur)
    assert h["n_det_05"] == 2 and h["TP_det_05"] == 1 and h["FP_det_05"] == 1 and h["P_05"] == 0.5


def test_mask_moving_block_origin_stops():
    G = _toy_G([0, 20, 40])
    import pytest
    with pytest.raises(SystemExit):
        sw.apply_mask(G, ["U0"])                    # min centre moves 0 -> 20
    Gk, _ = sw.apply_mask(G, ["U2"])               # origin unchanged
    assert len(Gk) == 2


def test_prefix():
    # repository edit: synthetic tile names (the lab copy used names derived from the licensed test image)
    assert sw.prefix("(10.5, -20.5)AbC1.png") == "(10.5, -20.5)"
    assert sw.prefix("(10.5, -20.5)a1b2.png__P001_84_168.png") == "(10.5, -20.5)"
