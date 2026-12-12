"""TASK-006 unit tests (RUN_LOG §1.6). Expected values computed by hand (in the comments)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tie_lib as tl  # noqa: E402
import whale_lib as wl  # noqa: E402
from whale_lib import ml  # noqa: E402
from tests.test_whale import toy  # noqa: E402


def f32(*v):
    return np.array(v, dtype=np.float32)


def ap_of(cur):
    pos = cur["threshold"].to_numpy() > 0                       # AP over thresholds > 0, as score_lib.headline
    return float(ml.average_precision(cur["precision"].to_numpy()[pos], cur["recall"].to_numpy()[pos]))


def rand_scene(seed, n=40):
    rng = np.random.default_rng(seed)
    xy = [(float(x), float(y)) for x, y in rng.uniform(0, 3000, size=(n, 2))]
    labels = [(f"w{i}", i) for i in range(5)] + [("w5A", 5), ("w5B", 6)]
    pairs = sorted({tuple(sorted(p)) for p in rng.integers(0, n, size=(25, 2)) if p[0] != p[1]})
    sc = toy(labels, xy, pairs)
    s = rng.choice(f32(1.0, 1.0, 0.99995, 0.9995, 0.9992, 0.97, 0.6, 0.6, 0.3, 0.01, 1e-9), size=n).astype(np.float32)
    return sc, s


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_T1_r_equals_s_reproduces_task005_sweep(seed):
    sc, s = rand_scene(seed)
    th, _, _ = ml.stepc_thresholds(s)
    _, ref, _ = wl.sweep(sc, s, th, "whale")
    _, cur, _, to, info = tl.sweep_r(sc, s, s.astype(np.float64), "whale")
    assert info["n_thresholds"] == info["n_thresholds_t005"] == len(th)
    assert np.array_equal(to, th)
    a = cur.drop(columns=["threshold_m"])
    assert list(a.columns) == list(ref.columns)
    assert a.equals(ref)


def test_T2_tie_broken_by_margin_hand_values():
    # w1 = window 0, w2 = window 1, window 2 = non-whale; no overlaps. s: w1 and FP tied at 1.0; w2 at 0.9995.
    sc = toy([("w1", 0), ("w2", 1)], [(10, 10), (1500, 1500), (2900, 100)], [])
    s = f32(1.0, 0.9995, 1.0)
    th, _, _ = ml.stepc_thresholds(s)
    _, ref, _ = wl.sweep(sc, s, th, "whale")
    # tied (TASK-005): t=1.0 -> TP1 FP1, P 1/2, R 1/2; t=0.9995 -> TP2 FP1, P 2/3, R 1. AP = 1/4 + 1/3 = 7/12
    assert ap_of(ref) == pytest.approx(7 / 12, abs=1e-15)
    # whale above the FP: m = 20 (w1), 18 (FP): AP = 1/2 * 1 + 1/2 * 2/3 = 5/6
    _, cur, _, _, info = tl.sweep_r(sc, s, np.array([20.0, 7.6, 18.0]), "whale")
    assert info["n_hi_groups_expanded"] == 1 and info["n_thresholds"] == len(th) + 1
    assert ap_of(cur) == pytest.approx(5 / 6, abs=1e-15)
    # FP above the whale: first threshold has P 0, R 0 (dr 0); then P 1/2, R 1/2; then 2/3. AP = 7/12
    _, cur2, _, _, _ = tl.sweep_r(sc, s, np.array([18.0, 7.6, 20.0]), "whale")
    assert ap_of(cur2) == pytest.approx(7 / 12, abs=1e-15)
    # rows at the softmax 0.5 threshold are identical in all three
    for c in (cur, cur2):
        r0, r1 = c[c["threshold"] == 0.5].iloc[0], ref[ref["threshold"] == 0.5].iloc[0]
        assert (r0.n_det, r0.TP_det, r0.FP_det, r0.found_whales) == (r1.n_det, r1.TP_det, r1.FP_det, r1.found_whales)


@pytest.mark.parametrize("seed", [5, 6])
def test_T3_monotone_transform_without_ties_gives_task005_ap(seed):
    sc, _ = rand_scene(seed)
    rng = np.random.default_rng(seed)
    s = np.unique(rng.uniform(0.0001, 0.99999, size=200).astype(np.float32))[:40]
    s = np.r_[s, np.float32(0.99995), np.float32(0.99993)][-40:]
    rng.shuffle(s)
    assert len(np.unique(s)) == len(s)
    th, _, _ = ml.stepc_thresholds(s)
    _, ref, _ = wl.sweep(sc, s, th, "whale")
    s64 = s.astype(np.float64)
    _, cur, _, _, _ = tl.sweep_r(sc, s, np.log(s64 / (1 - s64)), "whale")
    assert ap_of(cur) == ap_of(ref)
    assert cur.drop(columns=["threshold_m"]).equals(ref)


def test_T4_empty_threshold_maps_to_inf():
    sc = toy([("w1", 0)], [(10, 10), (900, 900)], [])
    s = f32(0.3, 0.2)
    tr, to, _ = tl.m_thresholds(s, np.array([-1.0, -2.0]))
    assert np.all(np.isinf(tr[to > 0.3])) and not np.isinf(tr[to <= 0.3]).any()
    _, cur, _, _, _ = tl.sweep_r(sc, s, np.array([-1.0, -2.0]), "whale")
    assert (cur.loc[cur["threshold"] > 0.3, "n_det"] == 0).all()
    assert tl.membership_mismatch(s, np.array([-1.0, -2.0]), 0.25) == 0
    assert tl.membership_mismatch(s, np.array([-2.0, -1.0]), 0.25) == 1   # inversion: window 1 joins


def test_T5_softmax_check():
    p = tl.softmax64(np.array([[0.0, np.log(3.0)]], np.float32))
    assert p[0] == pytest.approx([0.25, 0.75], abs=1e-7)
    z = np.array([[1.5, -2.0], [30.0, -10.0]], np.float32)
    ref = tl.softmax64(z)
    assert np.abs(tl.softmax64(z) - (ref + 2e-6)).max() > 1e-6
    assert np.abs(tl.softmax64(z) - (ref + 1e-7)).max() <= 1e-6


def test_T6_residual_ties():
    s = f32(1.0, 1.0, 1.0, 1.0, 0.5)
    is_whale = np.array([True, False, True, False, False])
    unit_of = np.array([0, -1, 1, -1, -1])
    r = np.array([20.0, 20.0, 19.0, 18.0, 0.0])      # whale 0 still tied with non-whale 1
    R = tl.residual_ties(s, r, is_whale, unit_of)
    assert len(R) == 1 and R.iloc[0].n_distinct_r == 3 and R.iloc[0].largest_residual_tie == 2
    assert R.iloc[0].n_residual_qualifying_ties == 1
    R2 = tl.residual_ties(s, np.array([20.0, 21.0, 19.0, 18.0, 0.0]), is_whale, unit_of)
    assert R2.iloc[0].n_residual_qualifying_ties == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_T7_vectorised_membership_equals_reference(seed):
    rng = np.random.default_rng(seed)
    s = rng.choice(f32(1.0, 1.0, 0.9999, 0.7, 0.7, 0.2, 1e-6), size=60).astype(np.float32)
    r = s.astype(np.float64) + rng.normal(0, 0.3 if seed else 0.0, size=60)   # seed 0: order-consistent
    th = np.array([1.0, 0.9999, 0.9, 0.7, 0.5, 0.2, 1e-6, 1e-9, 1.5])
    v = tl.membership_mismatch_all(s, r, th)
    assert v.tolist() == [tl.membership_mismatch(s, r, t) for t in th]
    if seed == 0:
        assert v.sum() == 0
    else:
        assert v.sum() > 0


def _qc_case():
    # 6 rows; masked scene = rows 0..4 (row 5 outside); whale window = scene idx 1; qualifying group score 1.0
    z = np.array([[0, 30], [0, 31], [0, 32], [0, 2], [0, -3], [0, 1]], np.float32)
    p = tl.softmax64(z).astype(np.float32)
    row = np.arange(5)
    is_whale = np.array([False, True, False, False, False])
    th = np.array([1.0, 0.9, 0.5, 0.1, 0.001])
    return z, p, p.copy(), row, is_whale, th


def test_T8_amended_qc_rule():
    z, p, stored, row, is_whale, th = _qc_case()
    q = {1.0}
    r = tl.amended_qc(z, p, stored, row, is_whale, q, th)
    assert r["PASS"] and r["n_rows_not_bitwise"] == 0
    # non-whale, untied, no threshold crossed, error 4e-6 -> PASS under the amended rule
    st = stored.copy(); st[3, 1] += 4e-6; st[3, 0] -= 4e-6
    r = tl.amended_qc(z, p, st, row, is_whale, q, th)
    assert r["max_abs_softmax_z_minus_stored_all_rows"] > 1e-6 and r["PASS"]
    assert r["n_rows_not_bitwise"] == 1 and r["n_threshold_crossings_recomputed_p"] == 0
    # row outside the masked scene differs -> PASS, counted
    st = stored.copy(); st[5, 1] += 4e-6
    r = tl.amended_qc(z, p, st, row, is_whale, q, th)
    assert r["PASS"] and r["n_rows_not_bitwise"] == 1 and r["n_not_bitwise_in_masked_scene"] == 0
    # whale window differs -> STOP
    st = stored.copy(); st[1, 0] += np.float32(1e-6)
    assert not tl.amended_qc(z, p, st, row, is_whale, q, th)["PASS"]
    # non-bitwise row whose score is a qualifying group score -> STOP
    st = stored.copy(); st[3, 0] += np.float32(1e-6)
    assert not tl.amended_qc(z, p, st, row, is_whale, {float(stored[3, 1])}, th)["PASS"]
    assert tl.amended_qc(z, p, st, row, is_whale, q, th)["PASS"]
    # bitwise-equal rows but softmax(z) far from them -> STOP (within-pass / bitwise-rows check)
    p2, st2 = p.copy(), stored.copy()
    p2[4] += np.float32(1e-4); st2[4] = p2[4]
    assert not tl.amended_qc(z, p2, st2, row, is_whale, q, th)["PASS"]
    # stored score of a differing row lies across thresholds from its m position -> window set changes -> STOP
    st = stored.copy(); st[4, 1] = 0.95; st[4, 0] = 0.05
    r = tl.amended_qc(z, p, st, row, is_whale, q, th)
    assert not r["PASS"] and r["n_thresholds_window_set_m_differs"] > 0 and r["n_threshold_crossings_recomputed_p"] > 0
