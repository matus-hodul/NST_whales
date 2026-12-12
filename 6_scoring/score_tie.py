"""TASK-006 driver (RUN_LOG §1.4-§1.6). envs/sdb, CPU. Run from the workspace root.

--mode replay : R-a. All 30 models with r = the stored softmax score through the r-scoring code -> results/regression_replay/;
                must equal TASK-005 (ref_t005/results) headline, intervals, every curve (except threshold_m) and table 3. Exit 6 = STOP.
--mode notie  : R-b. bas_s1338 with its own margin m -> results/regression_notie/; AP and rows must equal TASK-005. Exit 6.
--mode final  : all 30 models ranked by their own m -> results/ (tables 1-3, old vs new AP, tie groups broken, curves,
                median-AP seeds, runinfo). Requires R-a and R-b PASS.
The originally submitted models are never loaded."""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_whale as sh  # noqa: E402  (TASK-005 driver: build, pred_file, DETS, PAIRS, med_seed, provenance)
import score_windows as sw  # noqa: E402
import tie_lib as tl  # noqa: E402
import whale_lib as wl  # noqa: E402
from whale_lib import ml, sl  # noqa: E402

SEEDS, DETS, PAIRS, DNAME = sh.SEEDS, sh.DETS, sh.PAIRS, sh.DNAME
REF = "ref_t005/results"
RT = dict(float_precision="round_trip")
NOTIE = "bas_s1338"
# RM L1 decision 2 (RUN_LOG §4): only these 10 models (qualifying ties above 0.999) are re-inferred and ranked by m;
# NOTIE is also ranked by its own m (R-b: identical AP); the other 19 keep the stored softmax (= TASK-005, R-a).
REINFER = ("nst30_s1337", "nst30_s1338", "nst30_s1339", "nst30_s1340", "nst30_s1341", "BASchips_filtered_s1337",
           "BASchips_filtered_s1338", "BASchips_filtered_s1339", "BASchips_filtered_s1340", "bas_s1339")
M_RANKED = set(REINFER) | {NOTIE}


def stop(msg):
    print("STOP:", msg)
    raise SystemExit(6)


def load_m(det, S, Gk):
    d = np.load(f"preds_z/{det}_s{S}.npz")
    z = d["z"]
    assert z.shape == (332309, 2) and z.dtype == np.float32 and np.isfinite(z).all()
    z = z[Gk["score_row"].to_numpy()]
    return z[:, 1].astype(np.float64) - z[:, 0].astype(np.float64)       # whale (1) minus non-whale (0)


def models():
    return [(det, nmn, S) for S in SEEDS for det, nmn in DETS]


def score(Gk, scene, W, V, which, rank, out, curves=True):
    """which: list of (det, name, S); rank: 's', 'm', or a callable key -> 's'/'m'. Writes headline/intervals/curves."""
    os.makedirs(f"{out}/curves", exist_ok=True)
    scores, ranks, names, meta = {}, {}, {}, {}
    for det, nmn, S in which:
        k = f"{det}_s{S}"
        rk = rank(k) if callable(rank) else rank
        scores[k] = sw.load_preds(sh.pred_file(det, S), Gk)
        ranks[k] = scores[k].astype(np.float64) if rk == "s" else load_m(det, S, Gk)
        names[k], meta[k] = f"{nmn}, seed {S}", dict(detector=det, detector_name=nmn, seed=S, pred_file=sh.pred_file(det, S),
                                                     rank=rk)
    Hd, ARR, TH, CUR, INFO = tl.step_c(scene, scores, ranks, names, "whale", curve_dir=f"{out}/curves" if curves else None)
    Hd.insert(1, "detector", [meta[k]["detector"] for k in Hd["model"]])
    Hd.insert(2, "seed", [meta[k]["seed"] for k in Hd["model"]])
    Hd.to_csv(f"{out}/headline_whale.csv", index=False)
    BT, qc, Iv = wl.step_d(scene, Hd, ARR, TH, names, "whale", W, V)
    Iv.to_csv(f"{out}/intervals_whale.csv", index=False)
    return dict(Hd=Hd, BT=BT, qc=qc, Iv=Iv, scores=scores, ranks=ranks, meta=meta, info=INFO, CUR=CUR)


def table3(BT, Hd):
    long, summ = [], []
    for a, b in PAIRS:
        ds = []
        for S in SEEDS:
            d = wl.paired(BT, Hd, f"{a}_s{S}", f"{b}_s{S}")
            long.append(dict(pair=f"{DNAME[a]} - {DNAME[b]}", a=a, b=b, seed=S, **d))
            ds.append(d)
        est = np.array([d["estimate"] for d in ds])
        summ.append(dict(pair=f"{DNAME[a]} - {DNAME[b]}", a=a, b=b, n_seed_pairs=len(ds),
                         dAP_median=np.median(est), dAP_min=est.min(), dAP_max=est.max(),
                         n_positive=int((est > 0).sum()), n_negative=int((est < 0).sum()),
                         n_ties=int((est == 0).sum()),
                         n_ci_excludes_0=int(sum((d["ci95_lo"] > 0) or (d["ci95_hi"] < 0) for d in ds)),
                         min_n_valid=min(d["n_valid"] for d in ds),
                         **{f"{c}_s{S}": d[c] for S, d in zip(SEEDS, ds) for c in ("estimate", "ci95_lo", "ci95_hi")}))
    return pd.DataFrame(long), pd.DataFrame(summ)


def eq_csv(a, b, drop=()):
    A, B = pd.read_csv(a, **RT), pd.read_csv(b, **RT)
    A = A.drop(columns=[c for c in drop if c in A.columns])
    B = B.drop(columns=[c for c in drop if c in B.columns])
    return bool(A.shape == B.shape and list(A.columns) == list(B.columns) and A.equals(B))


def run_replay(reps):
    t0 = time.time()
    Gk, L, scene, info = sh.build()
    W, V = sl.draw_weights(scene, reps)
    out = "results/regression_replay"
    R = score(Gk, scene, W, V, models(), "s", out)
    L3, S3 = table3(R["BT"], R["Hd"])
    S3.to_csv(f"{out}/table3_paired_dAP.csv", index=False)
    L3.to_csv(f"{out}/table3_paired_dAP_per_seed.csv", index=False)
    chk = dict(headline=eq_csv(f"{out}/headline_whale.csv", f"{REF}/headline_whale.csv"),
               intervals=eq_csv(f"{out}/intervals_whale.csv", f"{REF}/intervals_whale.csv"),
               table3=eq_csv(f"{out}/table3_paired_dAP.csv", f"{REF}/table3_paired_dAP.csv"),
               table3_per_seed=eq_csv(f"{out}/table3_paired_dAP_per_seed.csv", f"{REF}/table3_paired_dAP_per_seed.csv"))
    cur = {os.path.basename(f): eq_csv(f, f"{REF}/curves/{os.path.basename(f)}", drop=("threshold_m",))
           for f in sorted(glob.glob(f"{out}/curves/*.csv"))}
    chk["curves_equal"] = int(sum(cur.values()))
    chk["curves_total"] = len(cur)
    chk["n_thresholds_expanded"] = int(sum(v["n_hi_groups_expanded"] for v in R["info"].values()))
    chk["PASS"] = bool(all(chk[k] for k in ("headline", "intervals", "table3", "table3_per_seed"))
                       and chk["curves_equal"] == chk["curves_total"] == 30 and chk["n_thresholds_expanded"] == 0)
    res = dict(check=chk, curves=cur, scene=info, reps=reps, provenance=sh.provenance(), elapsed_s=round(time.time() - t0, 1))
    json.dump(res, open(f"{out}/regression_check.json", "w"), indent=1, default=str)
    print("R-a", json.dumps(chk))
    if not chk["PASS"]:
        stop("R-a: r = stored softmax does not reproduce TASK-005 (RUN_LOG §1.6)")


def run_notie(reps):
    t0 = time.time()
    Gk, L, scene, info = sh.build()
    W, V = sl.draw_weights(scene, reps)
    out = "results/regression_notie"
    det, S = NOTIE.rsplit("_s", 1)
    S = int(S)
    R = score(Gk, scene, W, V, [(det, DNAME[det], S)], "m", out)
    H5 = pd.read_csv(f"{REF}/headline_whale.csv", **RT)
    I5 = pd.read_csv(f"{REF}/intervals_whale.csv", **RT)
    Hn = pd.read_csv(f"{out}/headline_whale.csv", **RT)
    In = pd.read_csv(f"{out}/intervals_whale.csv", **RT)
    h5 = H5[H5["model"] == NOTIE].reset_index(drop=True)
    i5 = I5[I5["model"] == NOTIE].reset_index(drop=True)
    c5 = pd.read_csv(f"{REF}/curves/curve_{NOTIE}.csv", **RT)
    cn = pd.read_csv(f"{out}/curves/curve_{NOTIE}.csv", **RT)
    s, m = R["scores"][NOTIE], R["ranks"][NOTIE]
    order = np.argsort(m, kind="stable")
    chk = dict(AP_new=float(Hn["AP"].iat[0]), AP_t005=float(h5["AP"].iat[0]),
               AP_equal=bool(Hn["AP"].iat[0] == h5["AP"].iat[0]),
               headline_row_equal=bool(Hn.equals(h5)), intervals_equal=bool(In.equals(i5)),
               curve_equal_except_threshold_m=bool(cn.drop(columns=["threshold_m"]).equals(c5)),
               n_thresholds=R["info"][NOTIE],
               masked_scene_inversions_m_vs_s=int(np.sum(np.diff(s.astype(np.float64)[order]) < 0)),
               grid_membership_mismatch={str(t): tl.membership_mismatch(s, m, t) for t in wl.GRID})
    chk["PASS"] = bool(chk["AP_equal"] and chk["headline_row_equal"] and chk["intervals_equal"]
                       and chk["curve_equal_except_threshold_m"])
    json.dump(dict(check=chk, scene=info, reps=reps, provenance=sh.provenance(), elapsed_s=round(time.time() - t0, 1)),
              open(f"{out}/regression_check.json", "w"), indent=1, default=str)
    print("R-b", json.dumps(chk, default=str))
    if not chk["PASS"]:
        stop("R-b: no-tie model's m-based scoring differs from TASK-005 (RUN_LOG §1.6)")


def run_final(reps):
    t0 = time.time()
    for f in ("results/regression_replay/regression_check.json", "results/regression_notie/regression_check.json"):
        if not json.load(open(f))["check"]["PASS"]:
            stop(f"{f} not PASS")
    Gk, L, scene, info = sh.build()
    W, V = sl.draw_weights(scene, reps)
    for k in M_RANKED:
        qc = json.load(open(f"results/z_qc_amended/{k}.json"))
        if not qc["PASS"]:
            stop(f"{k}: amended inference QC not PASS")
    if not pd.read_csv("results/no_reinfer_check_models.csv")["PASS"].all():
        stop("no_reinfer_check not PASS for all 19 models")
    R = score(Gk, scene, W, V, models(), lambda k: "m" if k in M_RANKED else "s", "results")
    Hd, BT, Iv, scores, ranks, meta = R["Hd"], R["BT"], R["Iv"], R["scores"], R["ranks"], R["meta"]
    H5 = pd.read_csv(f"{REF}/headline_whale.csv", **RT).set_index("model")
    I5 = pd.read_csv(f"{REF}/intervals_whale.csv", **RT)
    I5 = I5[I5["metric"] == "AP"].set_index("model")
    ivA = Iv[Iv["metric"] == "AP"].set_index("model")
    Hi = Hd.set_index("model")

    # Precision side at 0.5 unchanged (window set at t = 0.5 is the same when m is order-consistent with s)
    p05 = {k: bool(all((Hi.loc[k, c] == H5.loc[k, c]) or (pd.isna(Hi.loc[k, c]) and pd.isna(H5.loc[k, c]))
                       for c in ("P_05", "R_05", "n_det_05", "TP_det_05", "FP_det_05", "whales_found_05")))
           for k in Hi.index}

    # Grid: softmax scale, recomputed from s with TASK-005 code; must equal TASK-005 grid_whale.csv
    grows, mism = [], []
    U, B = len(scene.units), scene.n_blocks
    for k, s in scores.items():
        oc = ml.ObjectCounter(scene, s)
        g, arr = wl.grid_eval(oc, scene, s, unit="whale")
        gth = np.array(wl.GRID)
        cols = list(range(len(gth)))
        b = wl.boot(scene, arr, gth, W, V, "whale", cols=cols, ap=False)
        for j in cols:
            row = dict(model=k, **{c: meta[k][c] for c in ("detector", "detector_name", "seed")}, **g.iloc[j].to_dict())
            for mm, c in (("P", "precision"), ("R", "recall"), ("F1", "F1")):
                lo, hi, mean, nv = wl.ci(b[(mm, j)])
                row.update({f"{c}_ci95_lo": lo, f"{c}_ci95_hi": hi, f"{c}_n_valid": nv})
            grows.append(row)
            mism.append(dict(model=k, threshold=float(gth[j]), n_windows_membership_differs=tl.membership_mismatch(
                s, ranks[k], float(gth[j]))))
    GR = pd.DataFrame(grows)
    GR.to_csv("results/grid_whale.csv", index=False)
    pd.DataFrame(mism).to_csv("results/grid_membership_m_vs_s.csv", index=False)
    grid_equal = eq_csv("results/grid_whale.csv", f"{REF}/grid_whale.csv")

    # Table 1
    T1 = GR.copy()
    T1.insert(4, "AP", [Hi.loc[k, "AP"] for k in T1["model"]])
    T1.insert(5, "AP_ci95_lo", [ivA.loc[k, "ci95_lo"] for k in T1["model"]])
    T1.insert(6, "AP_ci95_hi", [ivA.loc[k, "ci95_hi"] for k in T1["model"]])
    T1 = T1[["model", "detector", "detector_name", "seed", "AP", "AP_ci95_lo", "AP_ci95_hi", "threshold",
             "n_pos_windows", "n_det", "TP_det", "FP_det", "whales_found", "obs_found", "n_TP_det_multi_whale",
             "n_whales_split", "precision", "precision_ci95_lo", "precision_ci95_hi", "precision_n_valid",
             "recall", "recall_ci95_lo", "recall_ci95_hi", "F1", "F1_ci95_lo", "F1_ci95_hi", "F1_n_valid"]]
    T1.to_csv("results/table1_per_model.csv", index=False)

    # Table 2
    rows = []
    for det, nmn in DETS:
        aps = Hd[Hd["detector"] == det]["AP"].to_numpy()
        for t in wl.GRID:
            sub = GR[(GR["detector"] == det) & (GR["threshold"] == t)]
            P, Rr = sub["precision"].to_numpy(float), sub["recall"].to_numpy(float)
            Pd = P[~np.isnan(P)]
            rows.append(dict(detector=det, detector_name=nmn, AP_median=np.median(aps), AP_min=aps.min(),
                             AP_max=aps.max(), threshold=t,
                             P_median=np.median(Pd) if len(Pd) else np.nan, P_min=Pd.min() if len(Pd) else np.nan,
                             P_max=Pd.max() if len(Pd) else np.nan, n_seeds_P_defined=len(Pd),
                             R_median=np.median(Rr), R_min=Rr.min(), R_max=Rr.max(),
                             whales_found_median=float(np.median(sub["whales_found"])),
                             n_det_median=float(np.median(sub["n_det"]))))
    pd.DataFrame(rows).to_csv("results/table2_per_detector.csv", index=False)

    # Table 3
    L3, S3 = table3(BT, Hd)
    L3.to_csv("results/table3_paired_dAP_per_seed.csv", index=False)
    S3.to_csv("results/table3_paired_dAP.csv", index=False)

    # Median-AP seeds (TASK-005 rule)
    med = {det: sh.med_seed({S: float(Hi.loc[f"{det}_s{S}", "AP"]) for S in SEEDS}) for det, _ in DETS}
    json.dump(med, open("results/median_ap_seed.json", "w"), indent=1)
    med5 = json.load(open(f"{REF}/median_ap_seed.json"))

    # Old vs new AP; tie groups broken
    TG = pd.read_csv("results/tie_groups/models.csv").set_index("model")
    Q = pd.read_csv("results/tie_groups/qualifying_groups.csv", **RT)
    ov = []
    for k in Hd["model"]:
        ov.append(dict(model=k, detector=meta[k]["detector"], detector_name=meta[k]["detector_name"], seed=meta[k]["seed"],
                       ranked_by=meta[k]["rank"], reinferred=k in M_RANKED,
                       reinferred_reason=("no-tie regression model" if k == NOTIE else
                                          "qualifying tie group above 0.999" if k in REINFER else
                                          "not re-inferred: qualifying groups only at <= 0.999, between consecutive AP "
                                          "thresholds (RM decision 2; results/no_reinfer_check.csv)"),
                       n_qualifying_groups=int(TG.loc[k, "n_qualifying_groups"]),
                       n_qualifying_gt_0999=int(TG.loc[k, "n_qualifying_gt_0999"]),
                       AP_t005=H5.loc[k, "AP"], AP_t005_ci95_lo=I5.loc[k, "ci95_lo"], AP_t005_ci95_hi=I5.loc[k, "ci95_hi"],
                       AP_new=Hi.loc[k, "AP"], AP_new_ci95_lo=ivA.loc[k, "ci95_lo"], AP_new_ci95_hi=ivA.loc[k, "ci95_hi"],
                       dAP_new_minus_t005=Hi.loc[k, "AP"] - H5.loc[k, "AP"], AP_identical=bool(Hi.loc[k, "AP"] == H5.loc[k, "AP"]),
                       n_thresholds_t005=int(R["info"][k]["n_thresholds_t005"]), n_thresholds_m=int(R["info"][k]["n_thresholds"]),
                       precision_side_05_unchanged=p05[k]))
    OV = pd.DataFrame(ov)
    OV.to_csv("results/old_vs_new_AP.csv", index=False)
    is_whale = np.zeros(len(Gk), bool)
    is_whale[scene.wt_tile_idx] = True
    unit_of = np.full(len(Gk), -1)
    unit_of[scene.wt_tile_idx] = scene.wt_unit_idx
    tb = []
    for k in Hd["model"]:
        rt = tl.residual_ties(scores[k], ranks[k], is_whale, unit_of)
        q = Q[Q["model"] == k]
        for _, g in q.iterrows():
            hit = rt[rt["score"] == g["score"]]
            assert len(hit) == 1, (k, g["score"])
            h = hit.iloc[0]
            mem = scores[k].astype(np.float64) == g["score"]
            wm = mem & is_whale
            mw = ranks[k][wm]
            mnw = ranks[k][mem & ~is_whale]
            if meta[k]["rank"] == "s":       # not re-inferred: group kept tied (between AP thresholds, RM decision 2)
                tb.append(dict(model=k, ranked_by="s", score=g["score"], score_repr=g["score_repr"], size=int(g["size"]),
                               n_whale_windows=int(g["n_whale_windows"]), n_nonwhale_windows=int(g["n_nonwhale_windows"]),
                               n_whales=int(g["n_whales"]),
                               order_enters_AP_thresholds=bool(g["order_enters_AP_thresholds"])))
                continue
            tb.append(dict(model=k, ranked_by="m", score=g["score"], score_repr=g["score_repr"], size=int(g["size"]),
                           n_whale_windows=int(g["n_whale_windows"]), n_nonwhale_windows=int(g["n_nonwhale_windows"]),
                           n_whales=int(g["n_whales"]), order_enters_AP_thresholds=bool(g["order_enters_AP_thresholds"]),
                           n_distinct_m=int(h["n_distinct_r"]), fully_broken=bool(h["n_distinct_r"] == g["size"]),
                           largest_residual_tie=int(h["largest_residual_tie"]),
                           n_residual_qualifying_ties=int(h["n_residual_qualifying_ties"]),
                           m_min=float(ranks[k][mem].min()), m_max=float(ranks[k][mem].max()),
                           n_nonwhale_above_all_whale_windows=int(np.sum(mnw > mw.max())) if len(mw) else 0,
                           n_nonwhale_below_all_whale_windows=int(np.sum(mnw < mw.min())) if len(mw) else 0))
    TB = pd.DataFrame(tb)
    TB.to_csv("results/tie_groups_broken.csv", index=False)

    os.makedirs("cache", exist_ok=True)
    np.savez_compressed("cache/bootstrap_AP_whale.npz", **{k: BT[k]["AP"] for k in BT})
    run = dict(scene=info, reps=reps, models=list(scores), meta=meta, pairs=PAIRS, grid=list(wl.GRID),
               qc_unit_weights_absdiff=R["qc"], thresholds=R["info"], grid_equal_t005=grid_equal,
               precision_side_05_unchanged=p05, median_ap_seed=med, median_ap_seed_t005=med5,
               median_seed_changed={d: med[d] != med5[d] for d in med},
               grid_membership_mismatch_total=int(pd.DataFrame(mism)["n_windows_membership_differs"].sum()),
               provenance=sh.provenance(), elapsed_s=round(time.time() - t0, 1))
    json.dump(run, open("results/runinfo.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250)
    print(OV[["model", "AP_t005", "AP_new", "dAP_new_minus_t005", "n_thresholds_t005", "n_thresholds_m",
              "precision_side_05_unchanged"]].to_string())
    print("grid equal TASK-005:", grid_equal, "| membership mismatches:", run["grid_membership_mismatch_total"])
    print("median-AP seeds", med, "TASK-005", med5, "elapsed", run["elapsed_s"])
    if not grid_equal:
        print("NOTE: recomputed softmax grid differs from TASK-005 (report)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "notie", "final"], required=True)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    {"replay": run_replay, "notie": run_notie, "final": run_final}[a.mode](a.reps)
