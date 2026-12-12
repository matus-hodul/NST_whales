"""Part B4 tables (RUN_LOG §9.4). Reads results/B4_windows/s<S>/ (score_windows.py --mode cyclegan --seed S),
results/A3s_per_seed_table.csv, results/A3s_seed_summary.csv, the label->window table and the CG prediction files
(whale-window scores only). No metric code. envs/sdb, CPU.
Invariant (exit 3): every seed run's invariant_vs_A3s.json is PASS (ten non-CG rows equal A3s exactly).
Outputs (prefix default results/B4_):
  per_seed_table.csv      (1) CycleGAN per seed, columns as A3 table 1
  seed_summary.csv        (2) 5-seed median/min/max AP: CycleGAN + the five clean detectors (A3s) + published masked AP
  pair_sign_agreement.csv (3) per clean detector: seed-matched CG - clean dAP with paired-bootstrap 95 % CI per seed;
                              number of positive / negative / tied signs (ties = estimate exactly 0)
  invariant.json
Dry run: --dir-template results/B4_dryrun_s{s} --cg-template preds/R1wm_s{s}_nst30.npy --prefix logs/B4_dryrun_"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import score_windows as sw  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir-template", default="results/B4_windows/s{s}")
ap.add_argument("--cg-template", default="preds/CG_s{s}.npy")
ap.add_argument("--prefix", default="results/B4_")
a = ap.parse_args()

SEEDS = [1337, 1338, 1339, 1340, 1341]
KEYS = [k for k, _ in sw.PUB]
NAMES = dict(sw.PUB)
METS = ("AP", "P@0.5", "R@0.5", "F1@0.5")


def pre(s):
    return "R1wm_" if s == 1337 else f"R1wm_s{s}_"


W = sw.window_units()
L = pd.read_csv("results/A5_label_to_window.csv")
M = set(pd.read_csv("results/A2_mask_windows.csv")["window"])
whale_w = set(L["window"].dropna())
assert not (whale_w & M)
wrow = W.loc[W["wid"].isin(whale_w), "score_row"].to_numpy()
assert len(wrow) == 119

inv, rows, prow, missing = {}, [], [], []
for s in SEEDS:
    D = a.dir_template.format(s=s)
    if not os.path.exists(f"{D}/stepD_paired_differences.csv"):
        missing.append(s)
        continue
    inv[s] = json.load(open(f"{D}/invariant_vs_A3s.json"))["PASS"]
    H = pd.read_csv(f"{D}/stepC_headline.csv").set_index("model")
    I, P = pd.read_csv(f"{D}/stepD_intervals.csv"), pd.read_csv(f"{D}/stepD_paired_differences.csv")
    ri = json.load(open(f"{D}/runinfo.json"))
    m = f"CG_s{s}"
    p = np.load(a.cg_template.format(s=s))
    r = dict(detector="CycleGAN", key="cyclegan", seed=s, model=m, n_units=ri["n_units_windows"],
             det_05=int(H.loc[m, "n_det_05"]), TP_det_05=int(H.loc[m, "TP_det_05"]), FP_det_05=int(H.loc[m, "FP_det_05"]),
             found_05=int(H.loc[m, "found_05"]),
             share_ge05=ri["share_ge05"][m]["share_ge05"], n_ge05=ri["share_ge05"][m]["n_ge05"],
             max_whale_window_score=float(p[wrow, 1].max()), median_whale_window_score=float(np.median(p[wrow, 1])))
    for met in METS:
        x = I[(I["model"] == m) & (I["metric"] == met)].iloc[0]
        r[met], r[f"{met}_lo"], r[f"{met}_hi"] = x["estimate"], x["ci95_lo"], x["ci95_hi"]
    rows.append(r)
    for k in KEYS:
        x = P[(P["model_a"] == m) & (P["model_b"] == f"{pre(s)}{k}") & (P["metric"] == "AP")].iloc[0]
        prow.append(dict(key=k, seed=s, dAP=x["estimate"], lo=x["ci95_lo"], hi=x["ci95_hi"], share_gt_0=x["share_gt_0"]))
T1 = pd.DataFrame(rows)
T1.to_csv(f"{a.prefix}per_seed_table.csv", index=False)

A3 = pd.read_csv("results/A3s_seed_summary.csv")
cg = dict(key="cyclegan", detector="CycleGAN", n_seeds=len(T1), median=T1["AP"].median() if len(T1) else np.nan,
          min=T1["AP"].min() if len(T1) else np.nan, max=T1["AP"].max() if len(T1) else np.nan,
          published_masked_AP=np.nan,
          R1wm_seed1337_AP=float(T1.loc[T1["seed"] == 1337, "AP"].iloc[0]) if (T1["seed"] == 1337).any() else np.nan)
T2 = pd.concat([pd.DataFrame([cg]), A3[list(cg)]], ignore_index=True)
T2.to_csv(f"{a.prefix}seed_summary.csv", index=False)

PD = pd.DataFrame(prow)
rows = []
for k in KEYS:
    d = PD[PD["key"] == k].set_index("seed")
    r = dict(pair=f"CycleGAN - {NAMES[k]}", b=k, n_seed_pairs=len(d), n_positive=int((d["dAP"] > 0).sum()),
             n_negative=int((d["dAP"] < 0).sum()), n_ties=int((d["dAP"] == 0).sum()),
             n_ci_excludes_0=int(((d["lo"] > 0) | (d["hi"] < 0)).sum()))
    for s in d.index:
        r[f"dAP_s{s}"], r[f"lo_s{s}"], r[f"hi_s{s}"] = d.loc[s, "dAP"], d.loc[s, "lo"], d.loc[s, "hi"]
    rows.append(r)
T3 = pd.DataFrame(rows)
T3.to_csv(f"{a.prefix}pair_sign_agreement.csv", index=False)
json.dump(dict(non_CG_rows_equal_A3s=inv, seeds_missing=missing, PASS=bool(inv) and all(inv.values())),
          open(f"{a.prefix}invariant.json", "w"), indent=1)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(T1[["seed", "AP", "AP_lo", "AP_hi", "P@0.5", "R@0.5", "F1@0.5", "det_05", "TP_det_05", "FP_det_05",
          "share_ge05", "max_whale_window_score"]].to_string(index=False) if len(T1) else "no seeds")
print(T2.to_string(index=False))
print(T3.to_string(index=False))
print("invariant", inv, "missing", missing)
sys.exit(0 if inv and all(inv.values()) else 3)
