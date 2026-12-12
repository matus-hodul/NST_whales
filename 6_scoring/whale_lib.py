"""TASK-005 per-whale scoring library (RUN_LOG §1.3-§1.5). TASK-004 `score_lib` / `metrics_lib` are imported unchanged;
only the recall unit is new. unit = "observation" reproduces TASK-004 exactly (regression, RUN_LOG §1.6);
unit = "whale": a whale (A5 unit) is found at t iff any of its observation windows lies in a detection, i.e. iff
metrics_lib's found_u[u] (observation IDs of u with a window score >= t) is > 0; recall = whales found / 34."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_lib as sl  # noqa: E402  (inserts inputs/T2 on sys.path)
from score_lib import ml  # noqa: E402

UNITS = ("observation", "whale")
GRID = (0.5, 0.9, 0.99, 0.999, 0.9999, 1.0)
CHUNK = 1000                                  # as score_lib.boot_metrics


def n_recall_units(scene, unit):
    return len(scene.ids) if unit == "observation" else len(scene.units)


def found_whales(FND):
    """FND: (..., U) observation IDs found per unit -> whale-found indicator (float)."""
    return (np.asarray(FND) > 0).astype(float)


def sweep(scene, s, th_desc, unit):
    """score_lib.sweep with a recall unit. Observation mode is score_lib.sweep plus the extra column found_whales."""
    assert unit in UNITS
    oc = ml.ObjectCounter(scene, s)
    rows, TPU, FND, FPB = [], [], [], []
    for t in th_desc:
        res, tp_u, found_u, fp_b = oc.evaluate(float(t))
        rows.append(res); TPU.append(tp_u); FND.append(found_u); FPB.append(fp_b)
    cur = pd.DataFrame(rows)
    FND = np.array(FND)
    cur["found_whales"] = found_whales(FND).sum(axis=1).astype(int)
    found = cur["found_ids"] if unit == "observation" else cur["found_whales"]
    p, r, f1 = ml.prf(cur["TP_det"], cur["FP_det"], found, n_recall_units(scene, unit))
    cur["precision"], cur["recall"], cur["F1"] = p, r, f1
    return oc, cur, (np.array(TPU), FND, np.array(FPB))


def split_multi(oc, scene, t):
    """At threshold t: (whales found by the direct membership rule [bool per unit], number of units whose positive
    windows lie in >= 2 distinct detections, number of true detections holding > 1 unit)."""
    U = len(scene.units)
    k, ncomp, lab = oc.components(t)
    pm = oc.wt_rank < k
    if not pm.any():
        return np.zeros(U, bool), 0, 0
    cu = np.unique(np.c_[lab[oc.wt_rank[pm]], scene.wt_unit_idx[pm]], axis=0)
    comps_per_unit = np.bincount(cu[:, 1], minlength=U)
    units_per_comp = np.bincount(cu[:, 0], minlength=ncomp)
    return comps_per_unit > 0, int(np.sum(comps_per_unit > 1)), int(np.sum(units_per_comp > 1))


def headline(cur, scene, unit):
    h = sl.headline(cur)                                            # unchanged; uses cur["recall"] of the unit
    if unit == "whale":
        r05 = cur.loc[cur["threshold"] == sl.T05].iloc[0]
        h["whales_found_05"] = int(r05["found_whales"])
    return h


def step_c(scene, scores, names, unit, curve_dir=None, log=print):
    """score_lib.step_c with a recall unit (headline columns identical; whale mode adds whales_found_05)."""
    H, ARR, TH, OCS, CUR = [], {}, {}, {}, {}
    for k, s in scores.items():
        th, nhi, used = ml.stepc_thresholds(s)
        oc, cur, arrays = sweep(scene, s, th, unit)
        if curve_dir:
            cur.to_csv(f"{curve_dir}/curve_{k}.csv", index=False)
        h = dict(model=k, manuscript_name=names[k], n_thresholds=len(th), n_distinct_scores_gt_0999=nhi,
                 distinct_scores_used=used, **headline(cur, scene, unit),
                 max_n_TP_multi_id_any_threshold=int(cur["n_TP_multi_id"].max()),
                 max_n_TP_multi_unit_any_threshold=int(cur["n_TP_multi_unit"].max()),
                 n_fp_block_fallback_total=int(cur["n_fp_block_fallback"].sum()))
        H.append(h)
        ARR[k], TH[k], OCS[k], CUR[k] = arrays, th, oc, cur
        log(k, {kk: h[kk] for kk in ("AP", "P_05", "R_05", "F1_05", "n_det_05")})
    return pd.DataFrame(H), ARR, TH, OCS, CUR


def boot(scene, arrays, th, Wm, Vm, unit, cols=None, ap=True):
    """Bootstrap metrics (score_lib.boot_metrics generalised). Returns dict: 'AP' (reps,) over thresholds > 0 and,
    for each column index j in `cols`, P/R/F1 (reps,) at threshold index j. Same arithmetic and chunking as
    score_lib.boot_metrics; whale mode replaces the found matrix by the whale indicator and the denominator by sum(w)."""
    TPU, FND, FPB = arrays
    if unit == "observation":
        FD = FND
        nid_u = np.bincount(scene.id_unit_idx, minlength=len(scene.units)).astype(float)
    else:
        FD = found_whales(FND)
        nid_u = np.ones(len(scene.units))
    pos = np.asarray(th) > 0
    cols = list(cols or [])
    out = {"AP": []}
    for j in cols:
        out[("P", j)], out[("R", j)], out[("F1", j)] = [], [], []
    for a in range(0, len(Wm), CHUNK):
        w, v = Wm[a:a + CHUNK], Vm[a:a + CHUNK]
        tp, fp, fd = w @ TPU.T, v @ FPB.T, w @ FD.T
        nid = w @ nid_u
        p, r, f1 = ml.prf(tp, fp, fd, nid[:, None])
        if ap:
            out["AP"].append(ml.average_precision(p[:, pos], r[:, pos]))
        for j in cols:
            out[("P", j)].append(p[:, j]); out[("R", j)].append(r[:, j]); out[("F1", j)].append(f1[:, j])
    if not ap:
        del out["AP"]
    return {m: np.concatenate(v) for m, v in out.items()}


def ci(x):
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    lo, hi = sl._ci(x[ok])
    return lo, hi, (x[ok].mean() if ok.any() else np.nan), int(ok.sum())


MC = sl.MC


def step_d(scene, Hd, ARR, TH, names, unit, W, V):
    """Unit-weight QC + bootstrap + interval rows, formatted exactly as score_lib.step_d's stepD_intervals.csv."""
    U, B = len(scene.units), scene.n_blocks
    BT, qc, rows = {}, {}, []
    Hi = Hd.set_index("model")
    for k in Hd["model"]:
        i05 = int(np.flatnonzero(TH[k] == sl.T05)[0])
        one = boot(scene, ARR[k], TH[k], np.ones((1, U)), np.ones((1, B)), unit, cols=[i05])
        one = {"AP": one["AP"], "P": one[("P", i05)], "R": one[("R", i05)], "F1": one[("F1", i05)]}
        qc[k] = {m: sl._qc_absdiff(one[m][0], Hi.loc[k, c]) for m, c in MC}
        assert all(v < 1e-12 for v in qc[k].values()), (k, qc[k])
        b = boot(scene, ARR[k], TH[k], W, V, unit, cols=[i05])
        BT[k] = {"AP": b["AP"], "P": b[("P", i05)], "R": b[("R", i05)], "F1": b[("F1", i05)]}
    for k in Hd["model"]:
        for m, c in MC:
            x = BT[k][m]; ok = ~np.isnan(x)
            lo, hi = sl._ci(x[ok])
            rows.append(dict(model=k, manuscript_name=names[k], metric=m if m == "AP" else f"{m}@0.5",
                             estimate=Hi.loc[k, c], ci95_lo=lo, ci95_hi=hi,
                             boot_mean=x[ok].mean() if ok.any() else np.nan, n_valid=int(ok.sum())))
    return BT, qc, pd.DataFrame(rows)


def paired(BT, Hd, a, b, m="AP"):
    """Paired-bootstrap difference a - b (score_lib.step_d's paired rows)."""
    Hi = Hd.set_index("model")
    c = dict(MC)[m]
    d = BT[a][m] - BT[b][m]; ok = ~np.isnan(d)
    lo, hi = sl._ci(d[ok])
    return dict(estimate=Hi.loc[a, c] - Hi.loc[b, c], ci95_lo=lo, ci95_hi=hi,
                share_gt_0=float(np.mean(d[ok] > 0)) if ok.any() else np.nan,
                share_eq_0=float(np.mean(d[ok] == 0)) if ok.any() else np.nan, n_valid=int(ok.sum()))


def float32_disagreement(s32, t):
    """Number of windows on which 'float32 score >= float32(t)' differs from 'float64(score) >= t'."""
    s32 = np.asarray(s32, np.float32)
    a = s32 >= np.float32(t)
    b = s32.astype(np.float64) >= float(t)
    return int(np.sum(a != b))


def grid_eval(oc, scene, s32, unit="whale", grid=GRID):
    """Grid rows (point estimates) + arrays (TPU, FND, FPB) at the grid thresholds for the bootstrap."""
    rows, TPU, FND, FPB = [], [], [], []
    for t in grid:
        res, tp_u, found_u, fp_b = oc.evaluate(float(t))
        direct, n_split, n_multi = split_multi(oc, scene, float(t))
        assert np.array_equal(direct, found_u > 0), ("per-whale rule disagrees with direct membership", t)
        assert n_multi == res["n_TP_multi_unit"], (t, n_multi, res["n_TP_multi_unit"])
        rows.append(dict(threshold=t, n_pos_windows=res["n_pos_tiles"], n_det=res["n_det"], TP_det=res["TP_det"],
                         FP_det=res["FP_det"], whales_found=int(np.sum(found_u > 0)), obs_found=res["found_ids"],
                         n_TP_det_multi_whale=n_multi, n_whales_split=n_split,
                         n_float32_disagree=float32_disagreement(s32, t)))
        TPU.append(tp_u); FND.append(found_u); FPB.append(fp_b)
    g = pd.DataFrame(rows)
    found = g["obs_found"] if unit == "observation" else g["whales_found"]
    g["precision"], g["recall"], g["F1"] = ml.prf(g["TP_det"], g["FP_det"], found, n_recall_units(scene, unit))
    return g, (np.array(TPU), np.array(FND), np.array(FPB))
