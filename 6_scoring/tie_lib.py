"""TASK-006 scoring with a ranking variable r (RUN_LOG §1.4). r = the logit margin m = z1 - z0 (float64) for the
re-inferred models; r = the stored softmax score reproduces TASK-005 (regression R-a). metrics_lib / score_lib /
whale_lib are imported unchanged; only the threshold set is transported to the r scale:
  - TASK-005 thresholds th = metrics_lib.stepc_thresholds(s) (descending, softmax scale);
  - each t that is a distinct score v > 0.999 (used only when stepc's cap allows, decided on s as in TASK-005) is
    replaced by the distinct r values of the windows with s == v, descending (tie groups broken here);
  - every other t -> mu(t) = min{r_i : s_i >= t} (+inf if no window has s >= t): the same window set as s >= t
    whenever r is order-consistent with s.
The curve keeps `threshold` = the softmax threshold (v for expanded entries) and adds `threshold_m`."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import whale_lib as wl  # noqa: E402
from whale_lib import ml  # noqa: E402


def m_thresholds(s32, r):
    """-> (thr_r, thr_orig, info): parallel arrays in evaluation order (descending)."""
    s = np.asarray(s32).astype(np.float64)
    r = np.asarray(r, np.float64)
    assert s.shape == r.shape
    th, nhi, use_hi = ml.stepc_thresholds(np.asarray(s32))
    order = np.argsort(-s, kind="stable")
    s_desc = s[order]
    cummin = np.minimum.accumulate(r[order])
    hi_groups = {}
    if use_hi:
        hi = s > 0.999
        idx = np.flatnonzero(hi)
        v, inv = np.unique(s[idx], return_inverse=True)
        for j, val in enumerate(v):
            hi_groups[float(val)] = np.unique(r[idx[inv == j]])[::-1]
    tr, to, n_expanded = [], [], 0
    for t in th:
        t = float(t)
        if t in hi_groups:
            vals = hi_groups[t]
            tr.extend(vals.tolist())
            to.extend([t] * len(vals))
            n_expanded += len(vals) > 1
        else:
            k = int(np.searchsorted(-s_desc, -t, side="right"))
            tr.append(float(cummin[k - 1]) if k > 0 else np.inf)
            to.append(t)
    tr, to = np.array(tr), np.array(to)
    assert np.all(np.diff(to) <= 0), "softmax thresholds must stay descending"
    return tr, to, dict(n_thresholds_t005=len(th), n_thresholds=len(tr), n_hi_groups_expanded=n_expanded,
                        n_distinct_scores_gt_0999=int(nhi), use_hi=bool(use_hi))


def sweep_r(scene, s32, r, unit):
    """whale_lib.sweep with ranking variable r and the transported thresholds."""
    assert unit in wl.UNITS
    tr, to, info = m_thresholds(s32, r)
    oc = ml.ObjectCounter(scene, np.asarray(r, np.float64))
    rows, TPU, FND, FPB = [], [], [], []
    for t in tr:
        res, tp_u, found_u, fp_b = oc.evaluate(float(t))
        rows.append(res); TPU.append(tp_u); FND.append(found_u); FPB.append(fp_b)
    cur = pd.DataFrame(rows)
    cur["threshold"] = to
    FND = np.array(FND)
    cur["found_whales"] = wl.found_whales(FND).sum(axis=1).astype(int)
    found = cur["found_ids"] if unit == "observation" else cur["found_whales"]
    p, rr, f1 = ml.prf(cur["TP_det"], cur["FP_det"], found, wl.n_recall_units(scene, unit))
    cur["precision"], cur["recall"], cur["F1"] = p, rr, f1
    cur["threshold_m"] = tr
    return oc, cur, (np.array(TPU), FND, np.array(FPB)), to, info


def step_c(scene, scores, ranks, names, unit, curve_dir=None, log=print):
    """whale_lib.step_c with ranking variables (headline columns identical; adds n_thresholds_m_extra)."""
    H, ARR, TH, CUR, INFO = [], {}, {}, {}, {}
    for k, s in scores.items():
        oc, cur, arrays, to, info = sweep_r(scene, s, ranks[k], unit)
        if curve_dir:
            cur.to_csv(f"{curve_dir}/curve_{k}.csv", index=False)
        _, nhi, used = ml.stepc_thresholds(s)
        h = dict(model=k, manuscript_name=names[k], n_thresholds=info["n_thresholds_t005"], n_distinct_scores_gt_0999=nhi,
                 distinct_scores_used=used, **wl.headline(cur, scene, unit),
                 max_n_TP_multi_id_any_threshold=int(cur["n_TP_multi_id"].max()),
                 max_n_TP_multi_unit_any_threshold=int(cur["n_TP_multi_unit"].max()),
                 n_fp_block_fallback_total=int(cur["n_fp_block_fallback"].sum()))
        H.append(h)
        ARR[k], TH[k], CUR[k], INFO[k] = arrays, to, cur, info
        log(k, {kk: h[kk] for kk in ("AP", "P_05", "R_05", "F1_05", "n_det_05")}, info)
    return pd.DataFrame(H), ARR, TH, CUR, INFO


def membership_mismatch(s32, r, t):
    """|{s >= t} symmetric-difference {r >= mu(t)}|, mu(t) = min r over s >= t (0 when r is order-consistent)."""
    s = np.asarray(s32).astype(np.float64)
    r = np.asarray(r, np.float64)
    a = s >= t
    if not a.any():
        return 0
    return int(np.sum(a != (r >= r[a].min())))


def membership_mismatch_all(s32, r, thresholds):
    """Vectorised membership_mismatch for many t: -> int array, |{s >= t} sym-diff {r >= mu(t)}| per t.
    {s >= t} is the top-k prefix of s (descending); mu = min r over it; {r >= mu} contains the prefix, so the
    mismatch = #{r >= mu} - k."""
    s = np.asarray(s32).astype(np.float64)
    r = np.asarray(r, np.float64)
    order = np.argsort(-s, kind="stable")
    s_desc = s[order]
    cummin = np.minimum.accumulate(r[order])
    r_sorted = np.sort(r)
    t = np.asarray(thresholds, np.float64)
    k = np.searchsorted(-s_desc, -t, side="right")
    out = np.zeros(len(t), np.int64)
    nz = k > 0
    mu = cummin[k[nz] - 1]
    n_ge = len(r) - np.searchsorted(r_sorted, mu, side="left")
    out[nz] = n_ge - k[nz]
    return out


def amended_qc(Z, P, stored, score_row, is_whale, qual_scores, thresholds, tol=1e-6):
    """Amended inference QC (RUN_LOG §4, RM decision 1 = option a). Z, P, stored: (N, 2) float32 for all windows;
    score_row: masked-scene window -> row in Z; is_whale: per masked-scene window; qual_scores: the model's qualifying
    tie-group scores (float32 values); thresholds: the model's TASK-005 AP thresholds (softmax scale).
    PASS iff within-pass |softmax(z) - p| <= tol on all rows, |softmax(z) - stored| <= tol on the rows where p is
    bitwise equal to stored, and, if any row is not bitwise equal: none of them is a whale window or carries (stored
    or recomputed) a qualifying tie-group score, and the window set is unchanged at every AP threshold."""
    sm = softmax64(Z)
    st64 = stored.astype(np.float64)
    bit = np.all(P == stored, axis=1)
    nb = np.flatnonzero(~bit)
    pos = np.full(len(Z), -1, np.int64)
    pos[np.asarray(score_row)] = np.arange(len(score_row))
    nb_scene = nb[pos[nb] >= 0]
    qs = np.asarray(sorted(qual_scores), np.float32)
    s = stored[np.asarray(score_row), 1]
    p = P[np.asarray(score_row), 1]
    m = Z[np.asarray(score_row), 1].astype(np.float64) - Z[np.asarray(score_row), 0].astype(np.float64)
    th = np.asarray(thresholds, np.float64)
    mism = membership_mismatch_all(s, m, th)
    sd, pd_ = s.astype(np.float64)[pos[nb_scene]], p.astype(np.float64)[pos[nb_scene]]
    crossings = int(sum(int(np.sum((sd[i] >= th) != (pd_[i] >= th))) for i in range(len(nb_scene))))
    out = dict(
        max_abs_softmax_z_minus_p_within_pass=float(np.abs(sm - P.astype(np.float64)).max()),
        max_abs_softmax_z_minus_stored_all_rows=float(np.abs(sm - st64).max()),
        max_abs_softmax_z_minus_stored_bitwise_rows=float(np.abs(sm[bit] - st64[bit]).max()) if bit.any() else 0.0,
        n_rows_not_bitwise=int(len(nb)), rows_not_bitwise=[int(x) for x in nb[:200]],
        n_not_bitwise_in_masked_scene=int(len(nb_scene)),
        n_not_bitwise_whale=int(is_whale[pos[nb_scene]].sum()),
        n_not_bitwise_stored_in_qualifying_group=int(np.isin(stored[nb, 1], qs).sum()),
        n_not_bitwise_recomputed_in_qualifying_group=int(np.isin(P[nb, 1], qs).sum()),
        n_ap_thresholds=int(len(th)), n_thresholds_window_set_m_differs=int(np.sum(mism != 0)),
        n_windows_window_set_m_differs_total=int(mism.sum()),
        n_threshold_crossings_recomputed_p=crossings)
    exc_ok = (out["n_rows_not_bitwise"] == 0) or (out["n_not_bitwise_whale"] == 0
                                                  and out["n_not_bitwise_stored_in_qualifying_group"] == 0
                                                  and out["n_not_bitwise_recomputed_in_qualifying_group"] == 0
                                                  and out["n_thresholds_window_set_m_differs"] == 0)
    out["within_pass_ok"] = bool(out["max_abs_softmax_z_minus_p_within_pass"] <= tol)
    out["bitwise_rows_ok"] = bool(out["max_abs_softmax_z_minus_stored_bitwise_rows"] <= tol)
    out["non_bitwise_rows_ok"] = bool(exc_ok)
    out["PASS"] = bool(out["within_pass_ok"] and out["bitwise_rows_ok"] and exc_ok)
    return out


def softmax64(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def residual_ties(s32, r, is_whale, unit_of):
    """For each tie group of s (size >= 2) holding a whale window: distinct r values; largest residual tie in r; whether
    a residual r-tie still qualifies (whale + non-whale, or > 1 whale). -> DataFrame (one row per s-group)."""
    s = np.asarray(s32)
    v, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    nw = np.bincount(inv, weights=is_whale, minlength=len(v))
    rows = []
    for g in np.flatnonzero((cnt >= 2) & (nw >= 1)):
        mem = np.flatnonzero(inv == g)
        rv, rinv, rc = np.unique(np.asarray(r)[mem], return_inverse=True, return_counts=True)
        resq = 0
        for j in np.flatnonzero(rc >= 2):
            mm = mem[rinv == j]
            w = mm[is_whale[mm]]
            if (len(w) >= 1 and len(w) < len(mm)) or len(np.unique(unit_of[w])) > 1:
                resq += 1
        rows.append(dict(score=float(v[g]), size=int(cnt[g]), n_distinct_r=int(len(rv)), largest_residual_tie=int(rc.max()),
                         n_residual_qualifying_ties=resq))
    return pd.DataFrame(rows)
