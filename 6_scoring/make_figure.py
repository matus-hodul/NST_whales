"""TASK-005 figure (RUN_LOG §1.9): per-whale precision-recall curves, six clean detectors x five seeds, from results/
CSVs only (no imagery). Curve = (recall per whale, precision) over the AP thresholds (> 0), descending; drawn as the
AP step function: precision P_n held over (R_{n-1}, R_n], starting at R = 0 with the first point's precision.
Thresholds with no detection (precision undefined) are not drawn. Grid points marked on the median-AP seed's curve.
TASK-008 copy (S6): results/figure folders as arguments. v0.5 (RM 2026-12-22, SD decision 4 of 2026-12-14): panel labels
(a)-(f) in bold at the top left of each panel, outside the axes; titles keep the detector name and AP. Nothing else changed."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from score_whale import DETS, SEEDS  # noqa: E402
from whale_lib import GRID  # noqa: E402

MARK = {0.5: "o", 0.9: "s", 0.99: "^", 0.999: "D", 0.9999: "v", 1.0: "*"}
COL = {0.5: "#1b9e77", 0.9: "#d95f02", 0.99: "#7570b3", 0.999: "#e7298a", 0.9999: "#66a61e", 1.0: "#e6ab02"}


def step_xy(cur):
    c = cur[(cur["threshold"] > 0) & cur["precision"].notna()]
    r, p = c["recall"].to_numpy(float), c["precision"].to_numpy(float)
    if not len(r):
        return np.array([]), np.array([])
    return np.r_[0.0, r], np.r_[p[0], p]


def main(results="results", figdir="figures"):
    H = pd.read_csv(f"{results}/headline_whale.csv").set_index("model")
    GR = pd.read_csv(f"{results}/grid_whale.csv")
    med = json.load(open(f"{results}/median_ap_seed.json"))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True)
    for i, (ax, (det, name)) in enumerate(zip(axes.ravel(), DETS)):
        aps = [H.loc[f"{det}_s{S}", "AP"] for S in SEEDS]
        for S in SEEDS:
            x, y = step_xy(pd.read_csv(f"{results}/curves/curve_{det}_s{S}.csv"))
            bold = S == int(med[det])
            ax.plot(x, y, drawstyle="steps-pre", color="k" if bold else "0.55", lw=1.8 if bold else 0.7,
                    zorder=3 if bold else 2)
        g = GR[(GR["model"] == f"{det}_s{med[det]}") & GR["precision"].notna()]
        for _, r in g.iterrows():
            ax.plot(r["recall"], r["precision"], marker=MARK[r["threshold"]], color=COL[r["threshold"]], ms=7,
                    mec="k", mew=0.6, ls="none", zorder=4)
        ax.text(-0.13 if i % 3 == 0 else -0.06, 1.13, f"({'abcdef'[i]})", transform=ax.transAxes, fontsize=12,
                fontweight="bold", va="bottom", ha="left")
        ax.set_title(f"{name}\nAP median {np.median(aps):.2f} [{min(aps):.2f}–{max(aps):.2f}]; bold: seed {med[det]}",
                     fontsize=9)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3, lw=0.5)
    for ax in axes[1]:
        ax.set_xlabel("Recall (whales found / 34)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Precision (true detections / detections)")
    handles = [plt.Line2D([], [], marker=MARK[t], color=COL[t], mec="k", ls="none", ms=7,
                          label=f"score ≥ {t:g}" if t < 1 else "score = 1.0") for t in GRID]
    handles += [plt.Line2D([], [], color="0.55", lw=0.7, label="other seeds"),
                plt.Line2D([], [], color="k", lw=1.8, label="median-AP seed")]
    fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    os.makedirs(figdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{figdir}/pr_curves_per_whale.{ext}", dpi=200 if ext == "png" else None)
    print(f"written {figdir}/pr_curves_per_whale.png/.pdf")


if __name__ == "__main__":
    main()
