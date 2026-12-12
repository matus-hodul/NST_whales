"""Part A3 tables (RUN_LOG §8.4-8.5). Reads results/A3s_windows/s<S>/ (score_windows.py --mode masked --seed S),
results/A2_windows/ (published rows), inputs/T2/stepC_headline.csv, the label->window table and the prediction files
(max whale-window score only). No metric code. envs/sdb, CPU.

Invariant (STOP, exit 3): in every seed run the five published rows of stepC_headline and stepD_intervals equal
results/A2_windows exactly.
Outputs: results/A3s_per_seed_table.csv (table 1), results/A3s_seed_summary.csv (table 2),
         results/A3s_pair_sign_agreement.csv (table 3), results/A3s_invariant.json."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import score_windows as sw  # noqa: E402

SEEDS = [1337, 1338, 1339, 1340, 1341]
KEYS = [k for k, _ in sw.PUB]
NAMES = dict(sw.PUB)
METS = ("AP", "P@0.5", "R@0.5", "F1@0.5")


def pre(s):
    return "R1wm_" if s == 1337 else f"R1wm_s{s}_"


A2H = pd.read_csv("results/A2_windows/stepC_headline.csv")
A2I = pd.read_csv("results/A2_windows/stepD_intervals.csv")
pubH, pubI = A2H[A2H["model"].str.startswith("pub_")], A2I[A2I["model"].str.startswith("pub_")]

W = sw.window_units()
L = pd.read_csv("results/A5_label_to_window.csv")
M = set(pd.read_csv("results/A2_mask_windows.csv")["window"])
whale_w = set(L["window"].dropna())
assert not (whale_w & M)
wrow = W.loc[W["wid"].isin(whale_w), "score_row"].to_numpy()
assert len(wrow) == 119

inv, rows, missing = {}, [], []
for s in SEEDS:
    D = f"results/A3s_windows/s{s}"
    if not os.path.exists(f"{D}/stepD_intervals.csv"):
        missing.append(s)
        continue
    H, I, ri = pd.read_csv(f"{D}/stepC_headline.csv"), pd.read_csv(f"{D}/stepD_intervals.csv"), json.load(open(f"{D}/runinfo.json"))
    h, i = H[H["model"].str.startswith("pub_")].reset_index(drop=True), I[I["model"].str.startswith("pub_")].reset_index(drop=True)
    inv[s] = bool(h.equals(pubH.reset_index(drop=True)) and i.equals(pubI.reset_index(drop=True)))
    H = H.set_index("model")
    for k in KEYS:
        m = f"{pre(s)}{k}"
        p = np.load(f"preds/{m}.npy")
        r = dict(detector=NAMES[k], key=k, seed=s, model=m, n_units=ri["n_units_windows"],
                 det_05=int(H.loc[m, "n_det_05"]), TP_det_05=int(H.loc[m, "TP_det_05"]), FP_det_05=int(H.loc[m, "FP_det_05"]),
                 found_05=int(H.loc[m, "found_05"]),
                 share_ge05=ri["share_ge05"][m]["share_ge05"], n_ge05=ri["share_ge05"][m]["n_ge05"],
                 max_whale_window_score=float(p[wrow, 1].max()),
                 median_whale_window_score=float(np.median(p[wrow, 1])))
        for met in METS:
            x = I[(I["model"] == m) & (I["metric"] == met)].iloc[0]
            r[met], r[f"{met}_lo"], r[f"{met}_hi"] = x["estimate"], x["ci95_lo"], x["ci95_hi"]
        rows.append(r)
T1 = pd.DataFrame(rows)
T1.to_csv("results/A3s_per_seed_table.csv", index=False)
json.dump(dict(published_rows_equal_A2=inv, seeds_missing=missing, PASS=all(inv.values())),
          open("results/A3s_invariant.json", "w"), indent=1)

pub_ap = pubH.set_index("model")["AP"]
t2_ap = pd.read_csv("inputs/T2/stepC_headline.csv").set_index("model")["AP"]
T2 = (T1.groupby("key")["AP"].agg(n_seeds="count", median="median", min="min", max="max").reindex(KEYS).reset_index())
T2.insert(1, "detector", T2["key"].map(NAMES))
T2["published_masked_AP"] = T2["key"].map(lambda k: pub_ap[f"pub_{k}"])
T2["R1wm_seed1337_AP"] = T2["key"].map(T1[T1["seed"] == 1337].set_index("key")["AP"])
T2.to_csv("results/A3s_seed_summary.csv", index=False)

rows = []
for a, b in sw.PAIRS_T2:
    sp = np.sign(pub_ap[f"pub_{a}"] - pub_ap[f"pub_{b}"])
    st2 = np.sign(t2_ap[a] - t2_ap[b])
    A = T1.set_index(["key", "seed"])["AP"]
    d = {s: A[(a, s)] - A[(b, s)] for s in T1["seed"].unique()}
    sg = {s: np.sign(v) for s, v in d.items()}
    rows.append(dict(pair=f"{NAMES[a]} - {NAMES[b]}", a=a, b=b,
                     published_masked_dAP=pub_ap[f"pub_{a}"] - pub_ap[f"pub_{b}"], published_sign=int(sp),
                     task002_name_unit_dAP=t2_ap[a] - t2_ap[b], task002_sign=int(st2),
                     n_seed_pairs=len(d), n_agree_published=int(sum(v == sp for v in sg.values())),
                     n_agree_task002=int(sum(v == st2 for v in sg.values())),
                     n_ties=int(sum(v == 0 for v in sg.values())),
                     **{f"dAP_s{s}": d[s] for s in sorted(d)}))
T3 = pd.DataFrame(rows)
T3.to_csv("results/A3s_pair_sign_agreement.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(T1[["detector", "seed", "AP", "AP_lo", "AP_hi", "P@0.5", "R@0.5", "F1@0.5", "det_05", "TP_det_05", "FP_det_05",
          "share_ge05", "max_whale_window_score"]].to_string(index=False))
print(T2.to_string(index=False))
print(T3.to_string(index=False))
print("invariant", inv, "missing", missing)
sys.exit(0 if all(inv.values()) else 3)
