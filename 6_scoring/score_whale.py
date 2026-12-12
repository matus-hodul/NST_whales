"""TASK-005 driver (RUN_LOG §1.2-§1.8). envs/sdb, CPU. Run from the workspace root.

--mode regression : observation recall; TASK-004 keys and names; must reproduce TASK-004 A3s/B4 stepC headline and
                    stepD intervals (non-pub rows) exactly, and the seed-matched paired dAP to 1e-12. Exit 6 = STOP.
--mode whale      : per-whale recall; 30 models; headline, intervals, grid, curves, tables 1-3, median-AP seeds.
The originally submitted models (pub_*) are never loaded."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_windows as sw  # noqa: E402  (window units, mask, load_preds; TASK-004 code, unchanged)
import whale_lib as wl  # noqa: E402
from whale_lib import ml, sl  # noqa: E402

SEEDS = [1337, 1338, 1339, 1340, 1341]
DETS = [("downaerial", "Downsampled aerial"), ("CN15", "Colour normalization"), ("nst30", "NST"),
        ("bas", "Satellite (all)"), ("BASchips_filtered", "Satellite (right whales only)"), ("CG", "CycleGAN")]
DNAME = dict(DETS)
PAIRS = [("nst30", "downaerial"), ("nst30", "CN15"), ("nst30", "bas"), ("nst30", "BASchips_filtered"), ("nst30", "CG"),
         ("CG", "downaerial"), ("CG", "CN15"), ("CG", "bas"), ("CG", "BASchips_filtered"),
         ("CN15", "downaerial"), ("BASchips_filtered", "bas")]
EXPECT = dict(n_windows=320592, n_ids=45, n_units=34, n_blocks=235)


def stop(msg, code=6):
    print("STOP:", msg)
    raise SystemExit(code)


def pred_file(det, S):
    if det == "CG":
        return f"preds/CG_s{S}.npy"
    return f"preds/R1wm_{det}.npy" if S == 1337 else f"preds/R1wm_s{S}_{det}.npy"


def build():
    G = sw.window_units()
    L = pd.read_csv("ref/A5_label_to_window.csv")
    if L["window"].isna().any():
        stop("label file without window", 5)
    M = pd.read_csv("ref/A2_mask_windows.csv")
    if set(M["window"]) & set(L["window"]):
        stop("a whale window is masked", 5)
    Gk, nm = sw.apply_mask(G, M["window"])
    scene, pairs, ndeg = sw.window_scene(Gk, L)
    info = dict(n_windows=len(Gk), n_masked=nm, n_ids=len(scene.ids), n_units=len(scene.units),
                n_blocks=scene.n_blocks, n_pairs=int(len(pairs)), n_degenerate_overlap_pairs=ndeg,
                n_label_rows=len(L), n_whale_windows=int(L["window"].nunique()), dropped=scene.dropped)
    got = {k: info[k] for k in EXPECT}
    if got != EXPECT:
        stop(f"scene counts {got} != {EXPECT}", 5)
    return Gk, L, scene, info


def provenance():
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    import scipy
    import matplotlib
    return dict(git_head=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                matplotlib=matplotlib.__version__, executable=sys.executable, argv=sys.argv,
                bootstrap_seed=sl.SEED)


def same(a, b):
    return bool(a.shape == b.shape and a.equals(b))


def run_regression(reps):
    t0 = time.time()
    Gk, L, scene, info = build()
    W, V = sl.draw_weights(scene, reps)
    out = "results/regression"
    res = dict(scene=info, reps=reps, per_seed={})
    pa = pd.read_csv("ref/A3s_paired_differences_AP.csv")
    pb = pd.read_csv("ref/B4_pair_sign_agreement.csv")
    for S in SEEDS:
        od = f"{out}/s{S}"
        os.makedirs(od, exist_ok=True)
        pre = "R1wm_" if S == 1337 else f"R1wm_s{S}_"
        sfx = "" if S == 1337 else f", seed {S}"
        cg = f"CG_s{S}"
        scores = {cg: sw.load_preds(pred_file("CG", S), Gk)}
        names = {cg: f"CycleGAN (clean water_mixed, masked, seed {S})"}
        for k, nmn in DETS[:5]:
            scores[f"{pre}{k}"] = sw.load_preds(pred_file(k, S), Gk)
            names[f"{pre}{k}"] = f"{nmn} (clean water_mixed, masked{sfx})"
        Hd, ARR, TH, _, _ = wl.step_c(scene, scores, names, "observation")
        Hd.to_csv(f"{od}/stepC_headline.csv", index=False)
        BT, qc, Iv = wl.step_d(scene, Hd, ARR, TH, names, "observation", W, V)
        Iv.to_csv(f"{od}/stepD_intervals.csv", index=False)
        r = {}
        for fn in ("stepC_headline.csv", "stepD_intervals.csv"):
            mine = pd.read_csv(f"{od}/{fn}")
            b4 = pd.read_csv(f"ref/B4/s{S}/{fn}")
            b4 = b4[~b4["model"].str.startswith("pub_")].reset_index(drop=True)
            a3 = pd.read_csv(f"ref/A3s/s{S}/{fn}")
            a3 = a3[~a3["model"].str.startswith("pub_")].reset_index(drop=True)
            r[f"B4_{fn}"] = same(b4, mine)
            r[f"A3s_{fn}"] = same(a3, mine[mine["model"] != cg].reset_index(drop=True))
        dmax = 0.0
        for _, row in pa[(pa["seed"] == S) & (pa["kind"] == "task002_pair")].iterrows():
            d = wl.paired(BT, Hd, f"{pre}{row['a']}", f"{pre}{row['b']}")
            dmax = max(dmax, *(abs(d[c] - row[c]) for c in ("estimate", "ci95_lo", "ci95_hi", "share_gt_0")))
        for _, row in pb.iterrows():
            d = wl.paired(BT, Hd, cg, f"{pre}{row['b']}")
            dmax = max(dmax, abs(d["estimate"] - row[f"dAP_s{S}"]), abs(d["ci95_lo"] - row[f"lo_s{S}"]),
                       abs(d["ci95_hi"] - row[f"hi_s{S}"]))
        r["paired_dAP_max_abs_diff"] = dmax
        r["paired_dAP_ok"] = bool(dmax <= 1e-12)
        r["n_rows_compared_headline"] = len(Hd)
        res["per_seed"][S] = r
        print(S, r, flush=True)
    res["R1_PASS"] = all(v[f"{p}_stepC_headline.csv"] for v in res["per_seed"].values() for p in ("A3s", "B4"))
    res["R2_PASS"] = all(v[f"{p}_stepD_intervals.csv"] and v["paired_dAP_ok"]
                         for v in res["per_seed"].values() for p in ("A3s", "B4"))
    res["PASS"] = res["R1_PASS"] and res["R2_PASS"]
    res["provenance"] = provenance()
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{out}/regression_check.json", "w"), indent=1, default=str)
    print("REGRESSION", "PASS" if res["PASS"] else "FAIL", res["elapsed_s"])
    if not res["PASS"]:
        stop("regression failed (RUN_LOG §1.6)")


def med_seed(aps):
    """aps: dict seed -> AP. Seed whose AP is the 3rd of 5 sorted values; ties -> lowest seed (RUN_LOG §1.9)."""
    m = sorted(aps.values())[len(aps) // 2]
    return min(S for S, v in aps.items() if v == m)


def run_whale(reps):
    t0 = time.time()
    reg = json.load(open("results/regression/regression_check.json"))
    if not reg.get("PASS"):
        stop("regression not passed; per-whale scoring not allowed")
    Gk, L, scene, info = build()
    os.makedirs("results/curves", exist_ok=True)
    W, V = sl.draw_weights(scene, reps)
    scores, names, meta = {}, {}, {}
    for S in SEEDS:
        for det, nmn in DETS:
            k = f"{det}_s{S}"
            scores[k] = sw.load_preds(pred_file(det, S), Gk)
            names[k], meta[k] = f"{nmn}, seed {S}", dict(detector=det, detector_name=nmn, seed=S,
                                                         pred_file=pred_file(det, S))
    Hd, ARR, TH, OCS, CUR = wl.step_c(scene, scores, names, "whale", curve_dir="results/curves")
    Hd.insert(1, "detector", [meta[k]["detector"] for k in Hd["model"]])
    Hd.insert(2, "seed", [meta[k]["seed"] for k in Hd["model"]])
    Hd.to_csv("results/headline_whale.csv", index=False)
    BT, qc, Iv = wl.step_d(scene, Hd, ARR, TH, names, "whale", W, V)
    Iv.to_csv("results/intervals_whale.csv", index=False)

    # Invariant: precision side unchanged vs TASK-004 (observation-mode regression output = TASK-004 values)
    inv = {}
    for S in SEEDS:
        # round_trip parser: the default parser can misread a float by 1 ulp (RUN_LOG §2, logs/diag_invariant.log)
        ref = pd.read_csv(f"results/regression/s{S}/stepC_headline.csv", float_precision="round_trip")
        ref["det"] = [m.replace(f"R1wm_s{S}_", "").replace("R1wm_", "").replace(f"CG_s{S}", "CG") for m in ref["model"]]
        for _, r in ref.iterrows():
            h = Hd.set_index("model").loc[f"{r['det']}_s{S}"]
            ok = all((h[c] == r[c]) or (pd.isna(h[c]) and pd.isna(r[c]))
                     for c in ("P_05", "n_det_05", "TP_det_05", "FP_det_05", "found_05", "n_thresholds"))
            inv[f"{r['det']}_s{S}"] = bool(ok)
    if not all(inv.values()):
        stop(f"precision-side invariant vs TASK-004 failed: {[k for k, v in inv.items() if not v]}")

    # Threshold grid
    grows, eq1 = [], []
    wt_idx, wt_unit, wt_id = scene.wt_tile_idx, scene.wt_unit_idx, scene.wt_id_idx
    U, B = len(scene.units), scene.n_blocks
    for k, s in scores.items():
        g, arr = wl.grid_eval(OCS[k], scene, s, unit="whale")
        gth = np.array(wl.GRID)
        cols = list(range(len(gth)))
        one = wl.boot(scene, arr, gth, np.ones((1, U)), np.ones((1, B)), "whale", cols=cols, ap=False)
        for j in cols:
            for m, c in (("P", "precision"), ("R", "recall"), ("F1", "F1")):
                assert sl._qc_absdiff(one[(m, j)][0], g[c].iat[j]) < 1e-12, (k, m, j)
        b = wl.boot(scene, arr, gth, W, V, "whale", cols=cols, ap=False)
        h = Hd.set_index("model").loc[k]
        r05 = g[g["threshold"] == 0.5].iloc[0]
        assert sl._qc_absdiff(r05["precision"], h["P_05"]) < 1e-12 and r05["recall"] == h["R_05"], k
        for j in cols:
            row = dict(model=k, **{c: meta[k][c] for c in ("detector", "detector_name", "seed")}, **g.iloc[j].to_dict())
            for m, c in (("P", "precision"), ("R", "recall"), ("F1", "F1")):
                lo, hi, mean, nv = wl.ci(b[(m, j)])
                row.update({f"{c}_ci95_lo": lo, f"{c}_ci95_hi": hi, f"{c}_n_valid": nv})
            grows.append(row)
        s64 = s.astype(np.float64)
        at1 = s64 == 1.0
        eq1.append(dict(model=k, **{c: meta[k][c] for c in ("detector", "seed")}, n_windows=len(s),
                        n_windows_score_eq_1=int(at1.sum()),
                        n_whale_windows_score_eq_1=int(np.unique(wt_idx[at1[wt_idx]]).size),
                        n_whales_with_window_eq_1=int(np.unique(wt_unit[at1[wt_idx]]).size),
                        n_obs_ids_with_window_eq_1=int(np.unique(wt_id[at1[wt_idx]]).size),
                        max_score_below_1=float(s64[~at1].max()) if (~at1).any() else np.nan))
    GR = pd.DataFrame(grows)
    GR.to_csv("results/grid_whale.csv", index=False)
    GR[["model", "threshold", "n_float32_disagree"]].to_csv("results/grid_float32_diagnostic.csv", index=False)
    pd.DataFrame(eq1).to_csv("results/score_eq_1_counts.csv", index=False)

    # Table 1: per model x threshold (long), AP [CI] repeated
    ivA = Iv[Iv["metric"] == "AP"].set_index("model")
    T1 = GR.copy()
    T1.insert(4, "AP", [Hd.set_index("model").loc[k, "AP"] for k in T1["model"]])
    T1.insert(5, "AP_ci95_lo", [ivA.loc[k, "ci95_lo"] for k in T1["model"]])
    T1.insert(6, "AP_ci95_hi", [ivA.loc[k, "ci95_hi"] for k in T1["model"]])
    T1 = T1[["model", "detector", "detector_name", "seed", "AP", "AP_ci95_lo", "AP_ci95_hi", "threshold",
             "n_pos_windows", "n_det", "TP_det", "FP_det", "whales_found", "obs_found", "n_TP_det_multi_whale",
             "n_whales_split", "precision", "precision_ci95_lo", "precision_ci95_hi", "precision_n_valid",
             "recall", "recall_ci95_lo", "recall_ci95_hi", "F1", "F1_ci95_lo", "F1_ci95_hi", "F1_n_valid"]]
    T1.to_csv("results/table1_per_model.csv", index=False)

    # Table 2: per detector, 5-seed median [min-max]
    rows = []
    for det, nmn in DETS:
        aps = Hd[Hd["detector"] == det]["AP"].to_numpy()
        for t in wl.GRID:
            sub = GR[(GR["detector"] == det) & (GR["threshold"] == t)]
            P, R = sub["precision"].to_numpy(float), sub["recall"].to_numpy(float)
            Pd = P[~np.isnan(P)]
            rows.append(dict(detector=det, detector_name=nmn, AP_median=np.median(aps), AP_min=aps.min(),
                             AP_max=aps.max(), threshold=t,
                             P_median=np.median(Pd) if len(Pd) else np.nan, P_min=Pd.min() if len(Pd) else np.nan,
                             P_max=Pd.max() if len(Pd) else np.nan, n_seeds_P_defined=len(Pd),
                             R_median=np.median(R), R_min=R.min(), R_max=R.max(),
                             whales_found_median=float(np.median(sub["whales_found"])),
                             n_det_median=float(np.median(sub["n_det"]))))
    pd.DataFrame(rows).to_csv("results/table2_per_detector.csv", index=False)

    # Table 3: seed-matched paired dAP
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
    pd.DataFrame(long).to_csv("results/table3_paired_dAP_per_seed.csv", index=False)
    pd.DataFrame(summ).to_csv("results/table3_paired_dAP.csv", index=False)

    med = {det: med_seed({S: float(Hd.set_index("model").loc[f"{det}_s{S}", "AP"]) for S in SEEDS}) for det, _ in DETS}
    json.dump(med, open("results/median_ap_seed.json", "w"), indent=1)
    os.makedirs("cache", exist_ok=True)
    np.savez_compressed("cache/bootstrap_AP_whale.npz", **{k: BT[k]["AP"] for k in BT})
    run = dict(scene=info, reps=reps, models=list(scores), meta=meta, pairs=PAIRS, grid=list(wl.GRID),
               qc_unit_weights_absdiff=qc, precision_invariant_vs_TASK004=inv, median_ap_seed=med,
               provenance=provenance(), elapsed_s=round(time.time() - t0, 1))
    json.dump(run, open("results/runinfo.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250)
    print(Hd[["model", "AP", "P_05", "R_05", "n_det_05", "whales_found_05"]].to_string())
    print("median-AP seeds", med, "elapsed", run["elapsed_s"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["regression", "whale"], required=True)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    {"regression": run_regression, "whale": run_whale}[a.mode](a.reps)
