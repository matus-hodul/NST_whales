"""A5 scoring library (task record §3 A5; RUN_LOG §2.2 A5). Steps B'-E' of TASK-002 `run_final.py`, moved verbatim
into functions so that the unit (TASK-002 names or TASK-004 windows) is the only thing that changes. Metric code is
TASK-002 `metrics_lib.py`, imported unchanged (inputs/T2/, copied with hashes). No metric definition is changed."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs", "T2"))
import metrics_lib as ml  # noqa: E402

SEED = 20261204
T05 = 0.5


def sweep(scene, s, th_desc):                                        # run_final.py lines 56-65, verbatim
    oc = ml.ObjectCounter(scene, s)
    rows, TPU, FND, FPB = [], [], [], []
    for t in th_desc:
        res, tp_u, found_u, fp_b = oc.evaluate(float(t))
        rows.append(res); TPU.append(tp_u); FND.append(found_u); FPB.append(fp_b)
    cur = pd.DataFrame(rows)
    p, r, f1 = ml.prf(cur["TP_det"], cur["FP_det"], cur["found_ids"], len(scene.ids))
    cur["precision"], cur["recall"], cur["F1"] = p, r, f1
    return oc, cur, (np.array(TPU), np.array(FND), np.array(FPB))


def headline(cur):                                                   # run_final.py lines 68-90, verbatim
    pos = cur["threshold"].to_numpy() > 0                        # AP ends at the lowest threshold > 0
    ap = float(ml.average_precision(cur["precision"].to_numpy()[pos], cur["recall"].to_numpy()[pos]))
    ap_incl0 = float(ml.average_precision(cur["precision"].to_numpy(), cur["recall"].to_numpy()))
    r05 = cur.loc[cur["threshold"] == T05].iloc[0]
    out = dict(AP=ap, AP_incl_t0_diagnostic=ap_incl0, lowest_threshold_in_AP=float(cur["threshold"][pos].min()),
               P_05=r05["precision"], R_05=r05["recall"], F1_05=r05["F1"], n_det_05=int(r05["n_det"]),
               TP_det_05=int(r05["TP_det"]), FP_det_05=int(r05["FP_det"]), found_05=int(r05["found_ids"]),
               n_pos_tiles_05=int(r05["n_pos_tiles"]),
               n_TP_multi_id_05=int(r05["n_TP_multi_id"]), n_TP_multi_unit_05=int(r05["n_TP_multi_unit"]),
               max_recall_t_gt_0=float(cur.loc[pos, "recall"].max()))
    for target in (0.80, 0.90):
        tag = f"{int(target * 100)}"
        hit = cur[cur["recall"] >= target - 1e-12]               # as TASK-001 (all thresholds incl. t = 0)
        if len(hit):
            h = hit.iloc[0]
            out[f"thr_R{tag}"], out[f"R_at_R{tag}"], out[f"P_at_R{tag}"] = float(h["threshold"]), h["recall"], h["precision"]
            out[f"ndet_at_R{tag}"] = int(h["n_det"])
            out[f"R{tag}_reached_only_at_t0"] = bool(h["threshold"] == 0)
        else:
            out[f"thr_R{tag}"], out[f"R_at_R{tag}"], out[f"P_at_R{tag}"], out[f"ndet_at_R{tag}"] = "not reached", np.nan, np.nan, np.nan
            out[f"R{tag}_reached_only_at_t0"] = False
    return out


def step_c(scene, scores, names, out_dir, log=print):
    """Step C' for every model in `scores` (dict key -> float32 whale score per unit, in scene order)."""
    H, ARR, TH, OCS = [], {}, {}, {}
    for k, s in scores.items():
        th, nhi, used = ml.stepc_thresholds(s)
        oc, cur, arrays = sweep(scene, s, th)
        cur.to_csv(f"{out_dir}/stepB_object_curves_{k}.csv", index=False)
        h = dict(model=k, manuscript_name=names[k], n_thresholds=len(th), n_distinct_scores_gt_0999=nhi,
                 distinct_scores_used=used, **headline(cur),
                 max_n_TP_multi_id_any_threshold=int(cur["n_TP_multi_id"].max()),
                 max_n_TP_multi_unit_any_threshold=int(cur["n_TP_multi_unit"].max()),
                 n_fp_block_fallback_total=int(cur["n_fp_block_fallback"].sum()))
        H.append(h)
        ARR[k], TH[k], OCS[k] = arrays, th, oc
        log(k, {kk: h[kk] for kk in ("AP", "P_05", "R_05", "F1_05", "n_det_05")})
    Hd = pd.DataFrame(H)
    Hd.to_csv(f"{out_dir}/stepC_headline.csv", index=False)
    return Hd, ARR, TH, OCS


def draw_weights(scene, reps, seed=SEED):                            # run_final.py lines 111-114, verbatim
    U, B = len(scene.units), scene.n_blocks
    rng = np.random.default_rng(seed)
    W = rng.multinomial(U, np.full(U, 1.0 / U), size=reps).astype(float)   # drawn first
    V = rng.multinomial(B, np.full(B, 1.0 / B), size=reps).astype(float)   # drawn second
    return W, V


def boot_metrics(scene, ARR, TH, k, Wm, Vm):                         # run_final.py lines 117-129, verbatim
    nid_u = np.bincount(scene.id_unit_idx, minlength=len(scene.units)).astype(float)
    TPU, FND, FPB = ARR[k]
    i05 = int(np.flatnonzero(TH[k] == T05)[0])
    pos = TH[k] > 0
    out = {m: [] for m in ("AP", "P", "R", "F1")}
    for a in range(0, len(Wm), 1000):
        w, v = Wm[a:a + 1000], Vm[a:a + 1000]
        tp, fp, fd = w @ TPU.T, v @ FPB.T, w @ FND.T
        nid = w @ nid_u
        p, r, f1 = ml.prf(tp, fp, fd, nid[:, None])
        out["AP"].append(ml.average_precision(p[:, pos], r[:, pos]))
        out["P"].append(p[:, i05]); out["R"].append(r[:, i05]); out["F1"].append(f1[:, i05])
    return {m: np.concatenate(v) for m, v in out.items()}


MC = (("AP", "AP"), ("P", "P_05"), ("R", "R_05"), ("F1", "F1_05"))


def _qc_absdiff(a, b):
    """Part A2 L1 fix (RUN_LOG §8): NaN (metrics_lib.prf: precision undefined without detections) on both sides is
    agreement (0.0); NaN on one side only stays NaN and fails the QC."""
    a, b = float(a), float(b)
    return 0.0 if (np.isnan(a) and np.isnan(b)) else abs(a - b)


def _ci(x):
    """Percentile CI over valid (non-NaN) replicates; (NaN, NaN) if none is valid (Part A2 L1 fix, RUN_LOG §8)."""
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def step_d(scene, Hd, ARR, TH, names, pairs, out_dir, reps, seed=SEED):
    """Step D' (run_final.py lines 111-164): unit-weight QC, bootstrap, intervals, paired differences."""
    U, B = len(scene.units), scene.n_blocks
    W, V = draw_weights(scene, reps, seed)
    keys = list(Hd["model"])
    qc = {}
    for k in keys:
        one = boot_metrics(scene, ARR, TH, k, np.ones((1, U)), np.ones((1, B)))
        h = Hd.set_index("model").loc[k]
        qc[k] = {m: _qc_absdiff(one[m][0], h[c]) for m, c in MC}
        assert all(v < 1e-12 for v in qc[k].values()), (k, qc[k])
    BT = {k: boot_metrics(scene, ARR, TH, k, W, V) for k in keys}
    rows = []
    for k in keys:
        h = Hd.set_index("model").loc[k]
        for m, c in MC:
            x = BT[k][m]; ok = ~np.isnan(x)
            lo, hi = _ci(x[ok])
            rows.append(dict(model=k, manuscript_name=names[k], metric=m if m == "AP" else f"{m}@0.5",
                             estimate=h[c], ci95_lo=lo, ci95_hi=hi, boot_mean=x[ok].mean() if ok.any() else np.nan, n_valid=int(ok.sum())))
    pd.DataFrame(rows).to_csv(f"{out_dir}/stepD_intervals.csv", index=False)
    rows = []
    for a, b in pairs:
        ha, hb = Hd.set_index("model").loc[a], Hd.set_index("model").loc[b]
        for m, c in MC:
            d = BT[a][m] - BT[b][m]; ok = ~np.isnan(d)
            lo, hi = _ci(d[ok])
            rows.append(dict(difference=f"{names[a]} - {names[b]}", model_a=a, model_b=b,
                             metric=m if m == "AP" else f"{m}@0.5", estimate=ha[c] - hb[c], ci95_lo=lo, ci95_hi=hi,
                             share_gt_0=float(np.mean(d[ok] > 0)) if ok.any() else np.nan,
                             share_eq_0=float(np.mean(d[ok] == 0)) if ok.any() else np.nan,
                             n_valid=int(ok.sum())))
    pd.DataFrame(rows).to_csv(f"{out_dir}/stepD_paired_differences.csv", index=False)
    return BT, qc


def step_e(scene, OCS, names, out_dir, unit_label="tile_files"):    # run_final.py lines 167-187 (unit label only)
    miss_rows, fp_rows = [], []
    idmax = pd.DataFrame(index=scene.ids)
    for k, oc in OCS.items():
        idmax[names[k]] = oc.id_max
        for i, wid in enumerate(scene.ids):
            if oc.id_max[i] < T05:
                miss_rows.append(dict(model=k, manuscript_name=names[k], whale_id=wid, max_tile_score=oc.id_max[i]))
        res, _, _, _, det = oc.evaluate(T05, details=True)
        if det is None:                      # Part A2 L1 fix (RUN_LOG §8): 0 detections at 0.5 -> no FP rows
            continue
        fpc = np.flatnonzero(~det["tp_comp"])
        top = fpc[np.argsort(-det["smax"][fpc], kind="stable")[:20]]
        clat, clon = ml.from_utm(det["ce"][top], det["cn"][top])
        for rnk, (c, la, lo) in enumerate(zip(top, clat, clon), 1):
            tiles = det["tiles"][det["lab"] == c]
            fp_rows.append({"model": k, "manuscript_name": names[k], "rank": rnk, "max_score": det["smax"][c],
                            "centre_lat": la, "centre_lon": lo, "n_tiles": len(tiles),
                            unit_label: ";".join(sorted(scene.image[tiles]))})
    pd.DataFrame(miss_rows).to_csv(f"{out_dir}/stepE_missed_ids_t05.csv", index=False)
    pd.DataFrame(fp_rows).to_csv(f"{out_dir}/stepE_top20_fp_detections_t05.csv", index=False)
    idmax.index.name = "whale_id"
    idmax.to_csv(f"{out_dir}/stepE_whale_id_max_score_by_model.csv")
