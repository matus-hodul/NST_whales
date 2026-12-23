"""SD 2026-12-21 (REV-006 F9): sensitivity check without whale w31 (Halo). RM script, CPU, envs/sdb.
Mode control: unmodified scene -> must reproduce results/final headline, intervals and table3 exactly.
Mode nohalo : w31's 4 label windows are added to the exclusion mask and its label rows dropped (33 whales);
              everything else as score_t8.py final (m-ranked, DEC-006 mask, 10,000 bootstrap draws).
Output: results/sens_noHalo/<mode>/. Run from the workspace root."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import score_t8 as st  # noqa: E402
import score_whale as sh  # noqa: E402
import score_windows as sw  # noqa: E402
from whale_lib import sl  # noqa: E402

W31 = ["P001_56364_42504", "P001_56364_42588", "P003_38976_1176", "P003_39060_1176"]


def build_nohalo():
    G = sw.window_units()
    L = pd.read_csv("ref/A5_label_to_window.csv")
    assert sorted(L.loc[L["unit"] == "w31", "window"]) == sorted(W31)
    L = L[L["unit"] != "w31"].reset_index(drop=True)
    M = pd.read_csv("ref/A2_mask_windows.csv")
    mask = pd.concat([M["window"], pd.Series(W31)], ignore_index=True)
    assert not (set(mask) & set(L["window"]))
    Gk, nm = sw.apply_mask(G, mask)
    scene, pairs, ndeg = sw.window_scene(Gk, L)
    info = dict(n_windows=len(Gk), n_masked=nm, n_ids=len(scene.ids), n_units=len(scene.units),
                n_blocks=scene.n_blocks, n_pairs=int(len(pairs)), n_whale_windows=int(L["window"].nunique()))
    assert info["n_units"] == 33 and info["n_windows"] == 320592 - 4, info
    return Gk, L, scene, info


mode = sys.argv[1]
out = f"results/sens_noHalo/{mode}"
os.makedirs(out, exist_ok=True)
Gk, L, scene, info = sh.build() if mode == "control" else build_nohalo()
W, V = sl.draw_weights(scene, 10000)
R = st.score_all(Gk, scene, W, V, st.load_final, out)
med, mism = st.tables(Gk, scene, W, V, R, out)
res = dict(mode=mode, scene=info, median_ap_seed=med, provenance=sh.provenance())
if mode == "control":
    res["equal_to_final"] = {f: st.eq_csv(f"{out}/{f}", f"results/final/{f}")
                             for f in ("headline_whale.csv", "intervals_whale.csv", "table1_per_model.csv",
                                       "table3_paired_dAP.csv")}
    res["PASS"] = all(res["equal_to_final"].values())
json.dump(res, open(f"{out}/run.json", "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in res if k != "provenance"}, default=str))
