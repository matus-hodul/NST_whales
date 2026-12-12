"""TASK-005 M7 failure lists (RUN_LOG §1.9), per whale, for the median-AP seed of NST and of CycleGAN. Lists only:
reads predictions, the label->window table and the window table; no image is opened."""
import json

import numpy as np
import pandas as pd

import score_whale as sw5
from whale_lib import ml

MAXLIST = 100


def main():
    Gk, L, scene, info = sw5.build()
    med = json.load(open("results/median_ap_seed.json"))
    miss, fps, fpw, ties = [], [], [], {}
    for det in ("nst30", "CG"):
        S = int(med[det])
        k = f"{det}_s{S}"
        s = sw5.sw.load_preds(sw5.pred_file(det, S), Gk)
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
                                 observation_ids=";".join(scene.ids[ids]),
                                 max_window_score=umax,
                                 per_id_max_score=";".join(f"{scene.ids[i]}={oc.id_max[i]:.9g}" for i in ids),
                                 n_windows=int(rows.sum()),
                                 windows=";".join(sorted(scene.image[np.unique(scene.wt_tile_idx[rows])]))))
        res, _, _, _, d = oc.evaluate(0.5, details=True)
        fpc = np.flatnonzero(~d["tp_comp"])
        order = fpc[np.argsort(-d["smax"][fpc], kind="stable")]           # as score_lib.step_e
        top = order[:20]
        s20 = d["smax"][top[-1]]
        ties[k] = dict(n_FP_det_05=int(len(fpc)), score_rank20=float(s20),
                       n_FP_det_with_score_eq_rank20=int(np.sum(d["smax"][fpc] == s20)),
                       n_FP_det_with_score_ge_rank20=int(np.sum(d["smax"][fpc] >= s20)))
        clat, clon = ml.from_utm(d["ce"][top], d["cn"][top])
        for rnk, (c, la, lo) in enumerate(zip(top, clat, clon), 1):
            tiles = d["tiles"][d["lab"] == c]                           # rank order = score descending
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
    pd.DataFrame(miss).to_csv("results/M7_missed_whales.csv", index=False)
    pd.DataFrame(fps).to_csv("results/M7_top20_fp_t05.csv", index=False)
    pd.DataFrame(fpw).to_csv("results/M7_top20_fp_t05_windows.csv.gz", index=False)
    json.dump(dict(median_ap_seed=med, top20_ties=ties, coordinates="window centroid in scene ground coordinates; lat/lon via "
                   "metrics_lib.from_utm (as TASK-004 score_lib.step_e)"), open("results/M7_info.json", "w"), indent=1)
    m = pd.DataFrame(miss)
    print(m.groupby(["model", "threshold"]).size() if len(m) else "no missed whales")
    print(ties)


if __name__ == "__main__":
    main()
