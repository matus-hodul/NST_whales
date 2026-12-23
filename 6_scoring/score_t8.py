"""TASK-008 S6/S7 scoring driver (RUN_LOG §1.6). envs/sdb, CPU. Run from the workspace root.
TASK-006 score_tie.py logic (ref_t006/score_tie.py); metrics_lib / score_lib / whale_lib / tie_lib / score_windows /
score_whale are the TASK-006 copies, unchanged. No metric definition is changed.

--mode known : known-answer check. TASK-006's inputs (TASK-004 softmax files and TASK-006 z, read-only), ranked as in
               TASK-006 (m for its 11 m-ranked models, stored softmax for the other 19) -> results/known_answer/.
               Must reproduce ref_t006/results (headline, intervals, table 1, grid, tables 2-3, median-AP seeds, M7
               lists) exactly (round-trip parser). Exit 6 = STOP.
--mode final : TASK-008 models: preds_z/<det>_s<S>.npz (z and softmax p of one pass). All 30 models ranked by
               m = z1 - z0 (thresholds transported from p, tie_lib.step_c). Requires known PASS and z_qc8 PASS for all
               30. -> results/final/: headline, intervals, curves, grid (softmax scale), tables 1-3, median-AP seeds,
               M7 lists, Figure 7 (panels (a)-(f)), report tables (vs TASK-006), S7 facts."""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_whale as sh  # noqa: E402
import score_windows as sw  # noqa: E402
import tie_lib as tl  # noqa: E402
import whale_lib as wl  # noqa: E402
from whale_lib import ml, sl  # noqa: E402

SEEDS, DETS, PAIRS, DNAME = sh.SEEDS, sh.DETS, sh.PAIRS, sh.DNAME
T6 = "../Project_003_TASK-006"
REF = "ref_t006/results"
RT = dict(float_precision="round_trip")
T6_M_RANKED = {"nst30_s1337", "nst30_s1338", "nst30_s1339", "nst30_s1340", "nst30_s1341", "BASchips_filtered_s1337",
               "BASchips_filtered_s1338", "BASchips_filtered_s1339", "BASchips_filtered_s1340", "bas_s1339", "bas_s1338"}
TRAIN_KEY = {"downaerial": "aerial_downsample", "CN15": "colour_normalized", "nst30": "nst_pad", "bas": "satellite",
             "BASchips_filtered": "satellite_rw", "CG": "cyclegan"}


def stop(msg):
    print("STOP:", msg)
    raise SystemExit(6)


def models():
    return [(det, nmn, S) for S in SEEDS for det, nmn in DETS]


# ------------------------------------------------------------------------------------------------ loaders (full rows)
def load_known(det, S):
    """TASK-006 inputs: stored softmax (TASK-004) and, for its 11 m-ranked models, its z. Returns (s_all, r_all, rank)."""
    p = np.load(f"{T6}/{sh.pred_file(det, S)}")
    assert p.shape == (332309, 2) and p.dtype == np.float32 and not np.isnan(p).any()
    k = f"{det}_s{S}"
    if k in T6_M_RANKED:
        z = np.load(f"{T6}/preds_z/{k}.npz")["z"]
        return p[:, 1], z[:, 1].astype(np.float64) - z[:, 0].astype(np.float64), "m"
    return p[:, 1], p[:, 1].astype(np.float64), "s"


def load_final(det, S):
    d = np.load(f"preds_z/{det}_s{S}.npz")
    z, p = d["z"], d["p"]
    assert z.shape == p.shape == (332309, 2) and z.dtype == p.dtype == np.float32 and np.isfinite(z).all()
    return p[:, 1], z[:, 1].astype(np.float64) - z[:, 0].astype(np.float64), "m"


# ------------------------------------------------------------------------------------------------ scoring (TASK-006)
def score_all(Gk, scene, W, V, loader, out):
    os.makedirs(f"{out}/curves", exist_ok=True)
    rows = Gk["score_row"].to_numpy()
    scores, ranks, names, meta, full = {}, {}, {}, {}, {}
    for det, nmn, S in models():
        k = f"{det}_s{S}"
        s_all, r_all, rk = loader(det, S)
        scores[k], ranks[k] = s_all[rows], r_all[rows]
        full[k] = (s_all, r_all)
        names[k], meta[k] = f"{nmn}, seed {S}", dict(detector=det, detector_name=nmn, seed=S, rank=rk)
    Hd, ARR, TH, CUR, INFO = tl.step_c(scene, scores, ranks, names, "whale", curve_dir=f"{out}/curves")
    Hd.insert(1, "detector", [meta[k]["detector"] for k in Hd["model"]])
    Hd.insert(2, "seed", [meta[k]["seed"] for k in Hd["model"]])
    Hd.to_csv(f"{out}/headline_whale.csv", index=False)
    BT, qc, Iv = wl.step_d(scene, Hd, ARR, TH, names, "whale", W, V)
    Iv.to_csv(f"{out}/intervals_whale.csv", index=False)
    return dict(Hd=Hd, BT=BT, qc=qc, Iv=Iv, scores=scores, ranks=ranks, meta=meta, info=INFO, full=full)


def tables(Gk, scene, W, V, R, out):
    Hd, BT, Iv, scores, ranks, meta = R["Hd"], R["BT"], R["Iv"], R["scores"], R["ranks"], R["meta"]
    ivA = Iv[Iv["metric"] == "AP"].set_index("model")
    Hi = Hd.set_index("model")
    grows, mism = [], []
    for k, s in scores.items():                                     # grid on the softmax scale (TASK-006)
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
            mism.append(dict(model=k, threshold=float(gth[j]),
                             n_windows_membership_differs=tl.membership_mismatch(s, ranks[k], float(gth[j]))))
    GR = pd.DataFrame(grows)
    GR.to_csv(f"{out}/grid_whale.csv", index=False)
    pd.DataFrame(mism).to_csv(f"{out}/grid_membership_m_vs_s.csv", index=False)
    T1 = GR.copy()
    T1.insert(4, "AP", [Hi.loc[k, "AP"] for k in T1["model"]])
    T1.insert(5, "AP_ci95_lo", [ivA.loc[k, "ci95_lo"] for k in T1["model"]])
    T1.insert(6, "AP_ci95_hi", [ivA.loc[k, "ci95_hi"] for k in T1["model"]])
    T1 = T1[["model", "detector", "detector_name", "seed", "AP", "AP_ci95_lo", "AP_ci95_hi", "threshold",
             "n_pos_windows", "n_det", "TP_det", "FP_det", "whales_found", "obs_found", "n_TP_det_multi_whale",
             "n_whales_split", "precision", "precision_ci95_lo", "precision_ci95_hi", "precision_n_valid",
             "recall", "recall_ci95_lo", "recall_ci95_hi", "F1", "F1_ci95_lo", "F1_ci95_hi", "F1_n_valid"]]
    T1.to_csv(f"{out}/table1_per_model.csv", index=False)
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
    pd.DataFrame(rows).to_csv(f"{out}/table2_per_detector.csv", index=False)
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
    pd.DataFrame(long).to_csv(f"{out}/table3_paired_dAP_per_seed.csv", index=False)
    pd.DataFrame(summ).to_csv(f"{out}/table3_paired_dAP.csv", index=False)
    med = {det: sh.med_seed({S: float(Hi.loc[f"{det}_s{S}", "AP"]) for S in SEEDS}) for det, _ in DETS}
    json.dump(med, open(f"{out}/median_ap_seed.json", "w"), indent=1)
    return med, int(pd.DataFrame(mism)["n_windows_membership_differs"].sum())


def m7(Gk, scene, R, med, out, MAXLIST=100):
    """TASK-005/006 m7_failures.py logic (softmax-ranked lists, as declared there) for the NST and CycleGAN median seeds."""
    miss, fps, fpw, ties = [], [], [], {}
    for det in ("nst30", "CG"):
        S = int(med[det])
        k = f"{det}_s{S}"
        s = R["scores"][k]
        oc = ml.ObjectCounter(scene, s)
        s64 = s.astype(np.float64)
        for t in (0.5, 0.99):
            for u, unit in enumerate(scene.units):
                rows = scene.wt_unit_idx == u
                umax = float(s64[scene.wt_tile_idx[rows]].max())
                if umax >= t:
                    continue
                ids = np.flatnonzero(scene.id_unit_idx == u)
                miss.append(dict(model=k, detector=det, seed=S, threshold=t, unit=unit,
                                 observation_ids=";".join(scene.ids[ids]), max_window_score=umax,
                                 per_id_max_score=";".join(f"{scene.ids[i]}={oc.id_max[i]:.9g}" for i in ids),
                                 n_windows=int(rows.sum()),
                                 windows=";".join(sorted(scene.image[np.unique(scene.wt_tile_idx[rows])]))))
        res, _, _, _, d = oc.evaluate(0.5, details=True)
        fpc = np.flatnonzero(~d["tp_comp"])
        order = fpc[np.argsort(-d["smax"][fpc], kind="stable")]
        top = order[:20]
        if not len(top):
            ties[k] = dict(n_FP_det_05=0)
            continue
        s20 = d["smax"][top[-1]]
        ties[k] = dict(n_FP_det_05=int(len(fpc)), score_rank20=float(s20),
                       n_FP_det_with_score_eq_rank20=int(np.sum(d["smax"][fpc] == s20)),
                       n_FP_det_with_score_ge_rank20=int(np.sum(d["smax"][fpc] >= s20)))
        clat, clon = ml.from_utm(d["ce"][top], d["cn"][top])
        for rnk, (c, la, lo) in enumerate(zip(top, clat, clon), 1):
            tiles = d["tiles"][d["lab"] == c]
            g0 = Gk.iloc[tiles[0]]
            fps.append(dict(model=k, detector=det, seed=S, rank=rnk, max_score=float(d["smax"][c]),
                            n_windows=len(tiles), centroid_easting=float(d["ce"][c]), centroid_northing=float(d["cn"][c]),
                            centroid_lat=float(la), centroid_lon=float(lo), max_score_window=g0["wid"],
                            max_window_xmin=g0["xmin"], max_window_ymin=g0["ymin"], max_window_xmax=g0["xmax"],
                            max_window_ymax=g0["ymax"],
                            windows=";".join(scene.image[tiles[:MAXLIST]])
                            + ("" if len(tiles) <= MAXLIST else f";...(+{len(tiles) - MAXLIST} more; see M7_top20_fp_t05_windows.csv.gz)")))
            for w in tiles:
                fpw.append(dict(model=k, rank=rnk, window=scene.image[w], score=float(s64[w])))
    pd.DataFrame(miss).to_csv(f"{out}/M7_missed_whales.csv", index=False)
    pd.DataFrame(fps).to_csv(f"{out}/M7_top20_fp_t05.csv", index=False)
    pd.DataFrame(fpw).to_csv(f"{out}/M7_top20_fp_t05_windows.csv.gz", index=False)
    json.dump(dict(median_ap_seed=med, top20_ties=ties), open(f"{out}/M7_info.json", "w"), indent=1)


def heldout_accuracy(path):
    """Accuracy line of the phase-2 classification_report in a train_detector.py record (None if absent)."""
    if not os.path.exists(path):
        return None
    rep = json.load(open(path)).get("test_report_phase2", "")
    m = re.search(r"^\s*accuracy\s+([0-9.]+)", rep, re.M)
    return float(m.group(1)) if m else None


def s7_facts(Gk, scene, R, out, acc_path):
    """S7: per model, the rank of each wrap (aircraft) window by the ranking variable (1 = highest; full scene and masked
    scene), the highest whale-window score (softmax s and m), and the held-out accuracy of the training record."""
    W = pd.read_csv("inputs/wrap_windows.csv")
    G = sw.window_units()
    rows_full = {f"{r}_{ro}_{co}": int(G.loc[G["wid"] == f"{r}_{ro}_{co}", "score_row"].iat[0])
                 for r, ro, co in zip(W.raster, W.row_off, W.col_off)}
    kept = set(Gk["wid"])
    rec = []
    for det, nmn, S in models():
        k = f"{det}_s{S}"
        s_all, r_all = R["full"][k]
        r_scene = R["ranks"][k]
        row = dict(model=k, detector=det, detector_name=nmn, seed=S, rank_variable=R["meta"][k]["rank"])
        for wid, i in rows_full.items():
            v = r_all[i]
            row[f"rank_full_{wid}"] = int((r_all > v).sum()) + 1
            row[f"rank_masked_{wid}"] = int((r_scene > v).sum()) + 1 if wid in kept else None
            row[f"softmax_{wid}"] = float(s_all[i])
        wt = np.unique(scene.wt_tile_idx)
        row.update(n_windows_full=len(r_all), n_windows_masked=len(r_scene), n_whale_windows=len(wt),
                   max_whale_window_softmax=float(R["scores"][k][wt].astype(np.float64).max()),
                   max_whale_window_rank_variable=float(r_scene[wt].max()),
                   heldout_accuracy_phase2=heldout_accuracy(acc_path(det, S)))
        rec.append(row)
    F = pd.DataFrame(rec)
    F.to_csv(f"{out}/S7_facts.csv", index=False)
    return F


def fig7(out):
    import make_figure as mf
    mf.main(results=out, figdir=f"{out}/figures")


def eq_csv(a, b, drop=()):
    A, B = pd.read_csv(a, **RT), pd.read_csv(b, **RT)
    A = A.drop(columns=[c for c in drop if c in A.columns])
    B = B.drop(columns=[c for c in drop if c in B.columns])
    return bool(A.shape == B.shape and list(A.columns) == list(B.columns) and A.equals(B))


def report_tables(out):
    """Markdown comparison with TASK-006 (results only) -> <out>/report_tables.md."""
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    f4 = lambda x: f"{x:+.4f}"  # noqa: E731
    T2, T26 = pd.read_csv(f"{out}/table2_per_detector.csv", **RT), pd.read_csv(f"{REF}/table2_per_detector.csv", **RT)
    T3, T36 = pd.read_csv(f"{out}/table3_paired_dAP.csv", **RT), pd.read_csv(f"{REF}/table3_paired_dAP.csv", **RT)
    med, med6 = json.load(open(f"{out}/median_ap_seed.json")), json.load(open(f"{REF}/median_ap_seed.json"))
    L = ["### AP per detector: median [min–max] over 5 seeds\n", "| Detector | TASK-006 | TASK-008 | median seed |", "|---|---|---|---|"]
    for det, nm in DETS:
        a, b = T26[T26.detector == det].iloc[0], T2[T2.detector == det].iloc[0]
        L.append(f"| {nm} | {f3(a.AP_median)} [{f3(a.AP_min)}–{f3(a.AP_max)}] | {f3(b.AP_median)} [{f3(b.AP_min)}–{f3(b.AP_max)}] | {med6[det]} → {med[det]} |")
    L += ["\n### Paired ΔAP (a − b), median [min–max]; n CI excludes 0 (of 5)\n", "| Pair | TASK-006 | n | TASK-008 | n |", "|---|---|---|---|---|"]
    for (_, a), (_, b) in zip(T36.iterrows(), T3.iterrows()):
        assert a.pair == b.pair
        L.append(f"| {a.pair} | {f4(a.dAP_median)} [{f4(a.dAP_min)}, {f4(a.dAP_max)}] | {a.n_ci_excludes_0} | "
                 f"{f4(b.dAP_median)} [{f4(b.dAP_min)}, {f4(b.dAP_max)}] | {b.n_ci_excludes_0} |")
    open(f"{out}/report_tables.md", "w").write("\n".join(L) + "\n")


def run(mode, reps):
    t0 = time.time()
    out = "results/known_answer" if mode == "known" else "results/final"
    if mode == "final":
        if not json.load(open("results/known_answer/check.json"))["PASS"]:
            stop("known-answer check not PASS")
        for det, _, S in models():
            q = f"results/z_qc8/{det}_s{S}.json"
            if not (os.path.exists(q) and json.load(open(q))["PASS"]):
                stop(f"{q}: inference QC missing or not PASS")
    os.makedirs(out, exist_ok=True)
    Gk, L, scene, info = sh.build()
    W, V = sl.draw_weights(scene, reps)
    R = score_all(Gk, scene, W, V, load_known if mode == "known" else load_final, out)
    med, mism = tables(Gk, scene, W, V, R, out)
    m7(Gk, scene, R, med, out)
    if mode == "known":
        acc = lambda det, S: (f"ref_t004/A3/cyclegan_CG_s{S}.json" if det == "CG" else  # noqa: E731
                              f"ref_t004/A3/{TRAIN_KEY[det]}_R1wm{'' if S == 1337 else f'_s{S}'}.json")
    else:
        acc = lambda det, S: f"results/A3/{TRAIN_KEY[det]}_t8_s{S}.json"  # noqa: E731
    F = s7_facts(Gk, scene, R, out, acc)
    fig7(out)
    report_tables(out)
    run_info = dict(mode=mode, scene=info, reps=reps, ranking={k: v["rank"] for k, v in R["meta"].items()},
                    qc_unit_weights_absdiff=R["qc"], thresholds=R["info"], grid_membership_mismatch_total=mism,
                    median_ap_seed=med, n_heldout_accuracy_found=int(F.heldout_accuracy_phase2.notna().sum()),
                    provenance=sh.provenance(), elapsed_s=round(time.time() - t0, 1))
    json.dump(run_info, open(f"{out}/runinfo.json", "w"), indent=1, default=str)
    if mode == "known":
        chk = {f: eq_csv(f"{out}/{f}", f"{REF}/{f}", drop=("threshold_m",) if f.startswith("curves") else ())
               for f in ("headline_whale.csv", "intervals_whale.csv", "table1_per_model.csv", "grid_whale.csv",
                         "table2_per_detector.csv", "table3_paired_dAP.csv", "table3_paired_dAP_per_seed.csv",
                         "M7_missed_whales.csv", "M7_top20_fp_t05.csv")}
        cur = [eq_csv(f, f"{REF}/curves/{os.path.basename(f)}") for f in sorted(glob.glob(f"{out}/curves/*.csv"))]
        chk["curves_equal"] = f"{sum(cur)}/{len(cur)}"
        chk["median_ap_seed"] = med == {k: int(v) for k, v in json.load(open(f"{REF}/median_ap_seed.json")).items()}
        chk["PASS"] = bool(all(v for k, v in chk.items() if k != "curves_equal") and sum(cur) == len(cur) == 30)
        json.dump(chk, open(f"{out}/check.json", "w"), indent=1)
        print("KNOWN-ANSWER", json.dumps(chk))
        if not chk["PASS"]:
            stop("known-answer check: TASK-006 results not reproduced")
    print(json.dumps({k: run_info[k] for k in ("mode", "median_ap_seed", "grid_membership_mismatch_total", "elapsed_s")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["known", "final"], required=True)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    run(a.mode, a.reps)
