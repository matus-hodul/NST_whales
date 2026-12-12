"""TASK-006 §3 'Which models': tie groups of the stored softmax whale score (float32, identical value) on the masked
scene, for the 30 TASK-005 models. CPU, envs/sdb. Reads the stored predictions only (no image).

A tie group = >= 2 windows with the identical float32 whale-class score. Qualifying (task record §3): contains
(>= 1 whale window and >= 1 non-whale window) or whale windows of > 1 whale (A5 unit). Whale window = a window of the
label->window table (scene membership rows). Outputs results/tie_groups/:
  qualifying_groups.csv     every qualifying group (model, score, sizes, AP-threshold relevance)
  whale_tie_groups.csv      every tie group holding >= 1 whale window (qualifying or not)
  models.csv                per model: n qualifying groups, sizes, re-infer flag; regression model choice
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_whale as sh  # noqa: E402
import score_windows as sw  # noqa: E402
from whale_lib import ml  # noqa: E402

OUT = "results/tie_groups"
os.makedirs(OUT, exist_ok=True)
Gk, L, scene, info = sh.build()
n = len(Gk)
units = np.asarray(scene.units)
w_tile, w_unit, w_id = scene.wt_tile_idx, scene.wt_unit_idx, scene.wt_id_idx
assert len(np.unique(w_tile)) == len(w_tile) == 119, "expected 119 distinct whale windows, one row each"
is_whale = np.zeros(n, bool)
is_whale[w_tile] = True
unit_of = np.full(n, -1)
unit_of[w_tile] = w_unit
rgb = Gk["sha256"].to_numpy()

qrows, wrows, mrows = [], [], []
for S in sh.SEEDS:
    for det, nmn in sh.DETS:
        k = f"{det}_s{S}"
        s = sw.load_preds(sh.pred_file(det, S), Gk)               # float32, masked-scene order
        th, nhi, use_hi = ml.stepc_thresholds(s)
        v, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
        nw = np.bincount(inv, weights=is_whale, minlength=len(v)).astype(int)
        cand = np.flatnonzero((cnt >= 2) & (nw >= 1))
        groups_q = []
        for g in cand:
            mem = np.flatnonzero(inv == g)
            wm = mem[is_whale[mem]]
            uu = np.unique(unit_of[wm])
            row = dict(model=k, detector=det, detector_name=nmn, seed=S, score=float(v[g]), score_repr=repr(float(v[g])),
                       size=int(cnt[g]), n_whale_windows=int(len(wm)), n_nonwhale_windows=int(cnt[g] - len(wm)),
                       n_whales=int(len(uu)), whales=";".join(units[uu]),
                       n_obs_ids=int(len(np.unique(w_id[np.isin(w_tile, wm)]))),
                       # diagnostic: pixel identity of the members (TASK-004 tile RGB sha256 per window; no image opened)
                       n_distinct_rgb=int(len(np.unique(rgb[mem]))),
                       nonwhale_pixel_identical_to_a_whale_window=int(np.isin(rgb[mem[~is_whale[mem]]], rgb[wm]).sum()),
                       score_gt_0999=bool(v[g] > 0.999), hi_thresholds_used=bool(use_hi),
                       order_enters_AP_thresholds=bool(v[g] > 0.999 and use_hi))
            row["qualifying"] = bool((row["n_whale_windows"] >= 1 and row["n_nonwhale_windows"] >= 1) or row["n_whales"] > 1)
            wrows.append(row)
            if row["qualifying"]:
                qrows.append(row)
                groups_q.append(row)
        # all tie groups (any composition) above 0.999: their order enters the AP threshold set (if use_hi)
        hi_tied = (v > 0.999) & (cnt >= 2)
        mrows.append(dict(model=k, detector=det, detector_name=nmn, seed=S, n_distinct_scores_gt_0999=int(nhi),
                          hi_thresholds_used=bool(use_hi), n_tie_groups_total=int(np.sum(cnt >= 2)),
                          n_windows_in_tie_groups=int(cnt[cnt >= 2].sum()),
                          n_tie_groups_gt_0999=int(hi_tied.sum()), n_windows_in_tie_groups_gt_0999=int(cnt[hi_tied].sum()),
                          n_qualifying_groups=len(groups_q),
                          qualifying_group_sizes=";".join(f"{r['size']}({r['n_whale_windows']}w/{r['n_whales']}u)@{r['score_repr']}"
                                                          for r in groups_q),
                          n_qualifying_gt_0999=sum(r["order_enters_AP_thresholds"] for r in groups_q),
                          n_qualifying_all_pixel_identical=sum(r["n_distinct_rgb"] == 1 for r in groups_q),
                          n_qualifying_not_pixel_identical=sum(r["n_distinct_rgb"] > 1 for r in groups_q),
                          n_qualifying_gt_0999_not_pixel_identical=sum(r["n_distinct_rgb"] > 1 and r["order_enters_AP_thresholds"]
                                                                       for r in groups_q),
                          reinfer=bool(groups_q)))
Q, Wt, M = pd.DataFrame(qrows), pd.DataFrame(wrows), pd.DataFrame(mrows)
Q.to_csv(f"{OUT}/qualifying_groups.csv", index=False)
Wt.to_csv(f"{OUT}/whale_tie_groups.csv", index=False)
# Regression model (task §3, second check), rule declared in RUN_LOG §1.5: among models without a qualifying group,
# the one with the most windows in tie groups with score > 0.999 (so that non-qualifying ties are broken); ties -> the
# first in table order (seed, then detector order).
nq = M[~M["reinfer"]]
reg = nq.loc[nq["n_windows_in_tie_groups_gt_0999"].idxmax(), "model"] if len(nq) else None
M["regression_no_tie_model"] = M["model"] == reg
M.to_csv(f"{OUT}/models.csv", index=False)
json.dump(dict(scene=info, n_models=len(M), models_reinfer=M.loc[M["reinfer"], "model"].tolist(),
               regression_no_tie_model=reg), open(f"{OUT}/summary.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(M[["model", "n_distinct_scores_gt_0999", "hi_thresholds_used", "n_windows_in_tie_groups_gt_0999",
         "n_qualifying_groups", "n_qualifying_gt_0999", "n_qualifying_all_pixel_identical",
         "n_qualifying_not_pixel_identical", "n_qualifying_gt_0999_not_pixel_identical"]].to_string())
print(Q[Q["n_distinct_rgb"] > 1][["model", "score_repr", "size", "n_whale_windows", "n_whales", "n_distinct_rgb",
                                   "nonwhale_pixel_identical_to_a_whale_window"]].to_string())
print("re-infer:", M.loc[M["reinfer"], "model"].tolist())
print("regression no-tie model:", reg)
