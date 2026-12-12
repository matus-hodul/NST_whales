"""TASK-006 inference QC, CPU, envs/sdb. Usage: python tools/z_qc.py <det>_s<S>
Rule (RUN_LOG §4, RM decision 1 = option a, amending §1.3): STOP (exit 6) if shape/dtype wrong, z non-finite, or
tie_lib.amended_qc fails: within-pass |softmax(z) - p| <= 1e-6 on all rows; |softmax(z) - stored| <= 1e-6 on rows
where p is bitwise equal to stored; every non-bitwise row is a non-whale window outside all qualifying tie groups and
the window set is unchanged at every TASK-005 AP threshold (masked scene).
Reports as before: un-amended max |softmax(z) - stored| (all rows), recomputed p vs stored, single-vs-batch (p, z),
inversions of m vs the stored score. Writes results/z_qc.csv, results/preds_z.sha256, results/z_qc_amended/<key>.json
(one row/file per key; a re-run replaces the key's row)."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_whale as sh  # noqa: E402
import score_windows as sw  # noqa: E402
import tie_lib as tl  # noqa: E402
from whale_lib import ml  # noqa: E402

TOL = 1e-6


def qc(key, zdir="preds_z"):
    det, S = key.rsplit("_s", 1)
    S = int(S)
    d = np.load(f"{zdir}/{key}.npz")
    info = json.load(open(f"{zdir}/{key}.json"))
    stored = np.load(sh.pred_file(det, S))
    Z, P = d["z"], d["p"]
    ok_shape = Z.shape == P.shape == stored.shape == (332309, 2) and Z.dtype == P.dtype == np.float32
    finite = bool(np.isfinite(Z).all())
    sm = tl.softmax64(Z)
    dmax = float(np.abs(sm - stored.astype(np.float64)).max())
    dpmax = float(np.abs(P.astype(np.float64) - stored.astype(np.float64)).max())
    m = Z[:, 1].astype(np.float64) - Z[:, 0].astype(np.float64)
    order = np.argsort(m, kind="stable")
    inv = int(np.sum(np.diff(stored[order, 1].astype(np.float64)) < 0))
    # amended rule, on the masked scene
    Gk, L, scene, sinfo = sh.build()
    is_whale = np.zeros(len(Gk), bool)
    is_whale[scene.wt_tile_idx] = True
    s_scene = sw.load_preds(sh.pred_file(det, S), Gk)
    th, _, _ = ml.stepc_thresholds(s_scene)
    Q = pd.read_csv("results/tie_groups/qualifying_groups.csv", float_precision="round_trip")
    qs = set(Q.loc[Q["model"] == key, "score"].tolist())
    A = tl.amended_qc(Z, P, stored, Gk["score_row"].to_numpy(), is_whale, qs, th, tol=TOL)
    A.update(key=key, n_qualifying_groups=len(qs), qc_rule="RUN_LOG §4 (RM L1 decision 1, option a)")
    os.makedirs("results/z_qc_amended", exist_ok=True)
    json.dump(A, open(f"results/z_qc_amended/{key}.json", "w"), indent=1)
    h = hashlib.sha256(open(f"{zdir}/{key}.npz", "rb").read()).hexdigest()
    row = dict(key=key, detector=det, seed=S, model=info["model"], model_sha256=info["model_sha256"], n=len(Z),
               shape_dtype_ok=ok_shape, z_finite=finite, max_abs_softmax_z_minus_stored=dmax, tol=TOL,
               softmax_check_pass=bool(dmax <= TOL),
               max_abs_p_recomputed_minus_stored=dpmax,
               n_rows_p_bitwise_equal_stored=int(np.all(P == stored, axis=1).sum()),
               single_vs_batch_p_max_abs=info["single_vs_batch"]["p_max_abs"],
               single_vs_batch_z_max_abs=info["single_vs_batch"]["z_max_abs"],
               m_min=float(m.min()), m_max=float(m.max()), n_distinct_m=int(np.unique(m).size),
               n_distinct_stored_score=int(np.unique(stored[:, 1]).size),
               n_inversions_m_vs_stored_score=inv, elapsed_s=info["elapsed_s"], npz_sha256=h,
               amended_within_pass_max=A["max_abs_softmax_z_minus_p_within_pass"],
               amended_bitwise_rows_max=A["max_abs_softmax_z_minus_stored_bitwise_rows"],
               amended_n_not_bitwise=A["n_rows_not_bitwise"],
               amended_n_not_bitwise_in_scene=A["n_not_bitwise_in_masked_scene"],
               amended_n_not_bitwise_whale=A["n_not_bitwise_whale"],
               amended_n_not_bitwise_in_qual_group=A["n_not_bitwise_stored_in_qualifying_group"]
               + A["n_not_bitwise_recomputed_in_qualifying_group"],
               amended_n_ap_thresholds=A["n_ap_thresholds"],
               amended_n_thresholds_set_differs=A["n_thresholds_window_set_m_differs"],
               amended_n_threshold_crossings_p=A["n_threshold_crossings_recomputed_p"],
               amended_PASS=A["PASS"])
    os.makedirs("results", exist_ok=True)
    fn = "results/z_qc.csv"
    T = pd.read_csv(fn) if os.path.exists(fn) else pd.DataFrame()
    if len(T):
        T = T[T["key"] != key]
    pd.concat([T, pd.DataFrame([row])], ignore_index=True).to_csv(fn, index=False)
    hl = [ln for ln in (open("results/preds_z.sha256").read().splitlines() if os.path.exists("results/preds_z.sha256")
                        else []) if not ln.endswith(f"preds_z/{key}.npz")]
    open("results/preds_z.sha256", "w").write("\n".join(hl + [f"{h}  preds_z/{key}.npz"]) + "\n")
    print(json.dumps(row, indent=1))
    return row


if __name__ == "__main__":
    r = qc(sys.argv[1])
    if not (r["shape_dtype_ok"] and r["z_finite"] and r["amended_PASS"]):
        print("STOP: inference QC failed (RUN_LOG §4 amended rule)")
        sys.exit(6)
    print("QC PASS (amended rule, RUN_LOG §4)")
