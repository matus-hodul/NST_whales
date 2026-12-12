"""TASK-006 RM L1 decision 2 (RUN_LOG §4): per-model check that the 19 models not re-inferred keep their TASK-005 AP.
For every qualifying tie group of these models (score v), on the masked scene with the model's stored scores and its
TASK-005 AP threshold set th = metrics_lib.stepc_thresholds(s) (thresholds > 0 enter AP):
  - v is not an expanded threshold (v <= 0.999, or the distinct-score cap is off), so the group is never split;
  - the consecutive AP thresholds around it: t_below = max{t in th, t > 0, t <= v} (0 / none if v < 0.001) and
    t_above = min{t in th, t > v}; at every t the group is wholly in ({s >= t}) or wholly out;
  - hence any internal order (e.g. by m) changes no window set at any AP threshold and AP is unchanged.
Also records that each of these models has no qualifying group above 0.999. CPU, read-only on inputs.
-> results/no_reinfer_check.csv (one row per group), results/no_reinfer_check_models.csv (one row per model)."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_whale as sh  # noqa: E402
import score_windows as sw  # noqa: E402
from whale_lib import ml  # noqa: E402

REINFER = {"nst30_s1337", "nst30_s1338", "nst30_s1339", "nst30_s1340", "nst30_s1341", "BASchips_filtered_s1337",
           "BASchips_filtered_s1338", "BASchips_filtered_s1339", "BASchips_filtered_s1340", "bas_s1339"}
NOTIE = "bas_s1338"

Gk, L, scene, info = sh.build()
Q = pd.read_csv("results/tie_groups/qualifying_groups.csv", float_precision="round_trip")
TG = pd.read_csv("results/tie_groups/models.csv")
rows, mrows = [], []
for _, mr in TG.iterrows():
    k = mr["model"]
    if k in REINFER or k == NOTIE:
        continue
    s = sw.load_preds(sh.pred_file(mr["detector"], int(mr["seed"])), Gk)
    s64 = s.astype(np.float64)
    th, nhi, use_hi = ml.stepc_thresholds(s)
    thp = np.sort(th[th > 0])
    q = Q[Q["model"] == k]
    ok_model = True
    for _, g in q.iterrows():
        v = float(g["score"])
        mem = s64 == v
        expanded = bool(use_hi and v > 0.999)
        below = thp[thp <= v]
        above = thp[thp > v]
        t_below = float(below.max()) if len(below) else None
        t_above = float(above.min()) if len(above) else None
        whole = bool(all(np.all(s64[mem] >= t) or np.all(s64[mem] < t) for t in th))
        ok = (not expanded) and whole and int(mem.sum()) == int(g["size"])
        ok_model &= ok
        rows.append(dict(model=k, detector=mr["detector"], seed=int(mr["seed"]), score=v, score_repr=g["score_repr"],
                         size=int(g["size"]), n_whale_windows=int(g["n_whale_windows"]), n_whales=int(g["n_whales"]),
                         score_gt_0999=bool(v > 0.999), expanded_threshold=expanded,
                         t_below=t_below, t_above=t_above, v_is_an_AP_threshold=bool(np.any(thp == v)),
                         group_wholly_in_or_out_at_every_threshold=whole, check_pass=bool(ok)))
    mrows.append(dict(model=k, detector=mr["detector"], seed=int(mr["seed"]), n_qualifying_groups=len(q),
                      n_qualifying_gt_0999=int((q["score"] > 0.999).sum()), n_AP_thresholds=int(len(th)),
                      use_hi=bool(use_hi), all_groups_between_consecutive_thresholds=bool(ok_model),
                      PASS=bool(ok_model and int((q["score"] > 0.999).sum()) == 0)))
R, M = pd.DataFrame(rows), pd.DataFrame(mrows)
R.to_csv("results/no_reinfer_check.csv", index=False)
M.to_csv("results/no_reinfer_check_models.csv", index=False)
summ = dict(n_models=len(M), n_models_pass=int(M["PASS"].sum()), n_groups=len(R), n_groups_pass=int(R["check_pass"].sum()),
            max_group_score=float(R["score"].max()), n_groups_v_is_threshold=int(R["v_is_an_AP_threshold"].sum()))
print(M.to_string())
print(json.dumps(summ))
sys.exit(0 if summ["n_models"] == 19 and summ["n_models_pass"] == 19 else 6)
