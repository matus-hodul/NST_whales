"""TASK-006 markdown tables for REPORT.md, from results/ CSVs and ref_t005/results only -> results/report_tables.md.
CPU, read-only on results. No scoring is done here."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from score_whale import DETS, SEEDS  # noqa: E402

rt = dict(float_precision="round_trip")
OV = pd.read_csv("results/old_vs_new_AP.csv", **rt)
T2 = pd.read_csv("results/table2_per_detector.csv", **rt)
T25 = pd.read_csv("ref_t005/results/table2_per_detector.csv", **rt)
T3 = pd.read_csv("results/table3_paired_dAP.csv", **rt)
T35 = pd.read_csv("ref_t005/results/table3_paired_dAP.csv", **rt)
TB = pd.read_csv("results/tie_groups_broken.csv", **rt)
med = json.load(open("results/median_ap_seed.json"))
med5 = json.load(open("ref_t005/results/median_ap_seed.json"))
f3 = lambda x: f"{x:.3f}"  # noqa: E731
f4 = lambda x: f"{x:+.4f}"  # noqa: E731
out = []

out.append("### Old vs new AP per whale (re-inferred models; ranked by m)\n")
out.append("| Model | TASK-005 AP [95 % CI] | New AP [95 % CI] | ΔAP | AP identical | thresholds old → new |")
out.append("|---|---|---|---|---|---|")
for _, r in OV[OV["reinferred"]].iterrows():
    out.append(f"| {r.detector_name}, seed {r.seed} | {f3(r.AP_t005)} [{f3(r.AP_t005_ci95_lo)}, {f3(r.AP_t005_ci95_hi)}] | "
               f"{f3(r.AP_new)} [{f3(r.AP_new_ci95_lo)}, {f3(r.AP_new_ci95_hi)}] | {f4(r.dAP_new_minus_t005)} | "
               f"{'yes' if r.AP_identical else 'no'} | {r.n_thresholds_t005} → {r.n_thresholds_m} |")
nr = OV[~OV["reinferred"]]
out.append(f"\nNot re-inferred (RM decision 2): {len(nr)} models; AP identical to TASK-005 for "
           f"{int(nr['AP_identical'].sum())}/{len(nr)}; CI identical for "
           f"{int(((nr['AP_new_ci95_lo'] == nr['AP_t005_ci95_lo']) & (nr['AP_new_ci95_hi'] == nr['AP_t005_ci95_hi'])).sum())}"
           f"/{len(nr)}.\n")

out.append("### Table 2 (AP part): per detector, median [min–max] over 5 seeds\n")
out.append("| Detector | TASK-005 | New | median seed old → new |")
out.append("|---|---|---|---|")
for det, nm in DETS:
    a = T25[T25["detector"] == det].iloc[0]
    b = T2[T2["detector"] == det].iloc[0]
    out.append(f"| {nm} | {f3(a.AP_median)} [{f3(a.AP_min)}–{f3(a.AP_max)}] | {f3(b.AP_median)} [{f3(b.AP_min)}–{f3(b.AP_max)}] | "
               f"{med5[det]} → {med[det]} |")

out.append("\n### Table 3: paired ΔAP (a − b), median [min–max] over seed pairs; CI excludes 0 (of 5)\n")
out.append("| Pair | TASK-005 ΔAP | n CI excl. 0 | New ΔAP | n CI excl. 0 | n positive old → new |")
out.append("|---|---|---|---|---|---|")
for (_, a), (_, b) in zip(T35.iterrows(), T3.iterrows()):
    assert a.pair == b.pair
    out.append(f"| {a.pair} | {f4(a.dAP_median)} [{f4(a.dAP_min)}, {f4(a.dAP_max)}] | {a.n_ci_excludes_0} | "
               f"{f4(b.dAP_median)} [{f4(b.dAP_min)}, {f4(b.dAP_max)}] | {b.n_ci_excludes_0} | {a.n_positive} → {b.n_positive} |")

out.append("\n### Tie groups broken (re-inferred models)\n")
out.append("| Model | qualifying groups (> 0.999) | windows in them | fully broken | residual qualifying ties | "
           "score-1.0 group: size (whale windows / whales), distinct m |")
out.append("|---|---|---|---|---|---|")
for _, r in OV[OV["reinferred"]].iterrows():
    g = TB[TB["model"] == r.model]
    if not len(g):
        out.append(f"| {r.detector_name}, seed {r.seed} | 0 | 0 | – | – | – |")
        continue
    hi = g[g["score"] > 0.999]
    one = g[g["score"] == 1.0]
    s1 = (f"{int(one['size'].iat[0])} ({int(one['n_whale_windows'].iat[0])}/{int(one['n_whales'].iat[0])}), "
          f"{int(one['n_distinct_m'].iat[0])}" if len(one) else "–")
    out.append(f"| {r.detector_name}, seed {r.seed} | {len(g)} ({len(hi)}) | {int(g['size'].sum())} | "
               f"{int(g['fully_broken'].sum())}/{len(g)} | {int(g['n_residual_qualifying_ties'].sum())} | {s1} |")
open("results/report_tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
