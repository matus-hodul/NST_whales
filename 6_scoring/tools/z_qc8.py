"""TASK-008 inference QC (RUN_LOG §1.6), CPU, envs/sdb. Usage: python tools/z_qc8.py <det>_s<S>
Every model is new, so there is no stored prediction to compare with (the TASK-006 rule compared against TASK-004 files).
STOP (exit 6) unless: shape 332 309 x 2 float32 for z and p; z finite; p without NaN; within-pass max
|softmax(z) - p| <= 1e-6 over all rows (z is the pre-activation of the same pass's softmax).
Reported: single-vs-batch (p, z), softmax-sum deviation, m range, distinct values, number of windows with p == 1.0.
Writes results/z_qc8/<key>.json, results/z_qc8.csv (one row per key), results/preds_z.sha256."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

TOL = 1e-6


def softmax64(z):
    z = z.astype(np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def qc(key):
    d = np.load(f"preds_z/{key}.npz")
    info = json.load(open(f"preds_z/{key}.json"))
    Z, P = d["z"], d["p"]
    ok_shape = Z.shape == P.shape == (332309, 2) and Z.dtype == P.dtype == np.float32
    finite = bool(np.isfinite(Z).all()) and not bool(np.isnan(P).any())
    dmax = float(np.abs(softmax64(Z) - P.astype(np.float64)).max()) if ok_shape and finite else float("inf")
    m = Z[:, 1].astype(np.float64) - Z[:, 0].astype(np.float64)
    h = hashlib.sha256(open(f"preds_z/{key}.npz", "rb").read()).hexdigest()
    row = dict(key=key, model=info["model"], model_sha256=info["model_sha256"], n=int(len(Z)), shape_dtype_ok=ok_shape,
               finite=finite, within_pass_max_abs_softmax_z_minus_p=dmax, tol=TOL,
               single_vs_batch_p_max_abs=info["single_vs_batch"]["p_max_abs"],
               single_vs_batch_z_max_abs=info["single_vs_batch"]["z_max_abs"],
               softmax_sum_maxdev=info["softmax_sum_maxdev"], m_min=float(m.min()), m_max=float(m.max()),
               n_distinct_m=int(np.unique(m).size), n_distinct_p=int(np.unique(P[:, 1]).size),
               n_p_eq_1=int((P[:, 1] == 1.0).sum()), preparation=info.get("preparation"),
               elapsed_s=info["elapsed_s"], npz_sha256=h)
    row["PASS"] = bool(ok_shape and finite and dmax <= TOL)
    os.makedirs("results/z_qc8", exist_ok=True)
    json.dump(row, open(f"results/z_qc8/{key}.json", "w"), indent=1)
    fn = "results/z_qc8.csv"
    T = pd.read_csv(fn) if os.path.exists(fn) else pd.DataFrame()
    if len(T):
        T = T[T["key"] != key]
    pd.concat([T, pd.DataFrame([row])], ignore_index=True).to_csv(fn, index=False)
    hl = [ln for ln in (open("results/preds_z.sha256").read().splitlines() if os.path.exists("results/preds_z.sha256")
                        else []) if not ln.endswith(f"preds_z/{key}.npz")]
    open("results/preds_z.sha256", "w").write("\n".join(hl + [f"{h}  preds_z/{key}.npz"]) + "\n")
    print(json.dumps(row))
    return row


if __name__ == "__main__":
    r = qc(sys.argv[1])
    if not r["PASS"]:
        print("STOP: inference QC failed (RUN_LOG §1.6)")
        sys.exit(6)
    print("QC PASS")
