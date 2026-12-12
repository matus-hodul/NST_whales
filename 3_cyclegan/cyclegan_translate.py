"""TASK-004 Part B3 (RUN_LOG §9.3): translate the 8 748 domain-A images with G_A (A -> B) at the final epoch (200).
Verified TF container. No augmentation; batch 1 (as in training); output uint8 = ((y + 1) / 2 * 255).astype(uint8)
(Zhu tensor2im). Weights: models/cyclegan/G_e200.npz, whose digest (G_A + G_B, cyclegan.digest) must equal
models/cyclegan/done.json G_final_sha256 (else exit 3).
Usage: python cyclegan_translate.py [--weights models/cyclegan/G_e200.npz] [--out cache/B3_translated.npz] [--limit N]
       (--weights <ckpt_latest.npz> --limit N only for the dry run on the smoke checkpoint; no digest check then)"""
import argparse
import hashlib
import json
import time

import numpy as np
import tensorflow as tf

import cyclegan as cg

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="models/cyclegan/G_e200.npz")
ap.add_argument("--done", default="models/cyclegan/done.json")
ap.add_argument("--data-a", default="cache/B1_domainA.npz")
ap.add_argument("--out", default="cache/B3_translated.npz")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--rec", default="results/B3_translate.json")
a = ap.parse_args()
t0 = time.time()
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
tf.config.experimental.enable_tensor_float_32_execution(False)
tf.config.experimental.enable_op_determinism()

z = np.load(a.weights)
gw = {k: z[k] for k in z.files if k.startswith(("G_A__", "G_B__"))}
rec = dict(weights=a.weights, n_weight_arrays=len(gw))
if a.limit is None:
    done = json.load(open(a.done))
    rec["G_digest"] = cg.digest(gw)
    rec["G_digest_done_json"] = done["G_final_sha256"]
    rec["epochs"] = done["epochs"]
    if rec["G_digest"] != done["G_final_sha256"] or done["epochs"] != 200:
        print(json.dumps(rec))
        raise SystemExit(3)

cg.keras.utils.set_random_seed(1337)
G_A = cg.build_generator("G_A")
for i, v in enumerate(G_A.weights):
    w = gw[f"G_A__{i:04d}"]
    assert tuple(w.shape) == tuple(v.shape), i
    v.assign(w)
assert all(np.array_equal(v.numpy(), gw[f"G_A__{i:04d}"]) for i, v in enumerate(G_A.weights))

za = np.load(a.data_a)
A, names = za["images"], za["names"]
if a.limit:
    A, names = A[:a.limit], names[:a.limit]


@tf.function(reduce_retracing=True)
def fwd(x):
    return G_A(x, training=False)


out = np.zeros_like(A)
for i in range(len(A)):
    y = fwd(tf.constant(cg.to_input(A[i]))).numpy()[0]
    assert np.isfinite(y).all() and y.min() >= -1.0 and y.max() <= 1.0
    out[i] = ((y + 1.0) / 2.0 * 255.0).astype(np.uint8)
# determinism check: 16 images translated again must be bitwise equal
again = np.stack([((fwd(tf.constant(cg.to_input(A[i]))).numpy()[0] + 1.0) / 2.0 * 255.0).astype(np.uint8) for i in range(16)])
rec["repeat16_equal"] = bool(np.array_equal(again, out[:16]))
np.savez(a.out, images=out, names=names)
h = hashlib.sha256()
with open(a.out, "rb") as f:
    for b in iter(lambda: f.read(1 << 22), b""):
        h.update(b)
rec.update(n=len(out), shape=list(out.shape), out=a.out, out_sha256=h.hexdigest(),
           in_mean_RGB=[round(float(A[..., c].mean()), 2) for c in range(3)],
           out_mean_std_RGB=[[round(float(out[..., c].mean()), 2), round(float(out[..., c].std()), 2)] for c in range(3)],
           out_share_0=float((out == 0).mean()), out_share_255=float((out == 255).mean()),
           tf=tf.__version__, keras=cg.keras.__version__, elapsed_s=round(time.time() - t0, 1))
json.dump(rec, open(a.rec, "w"), indent=1)
print(json.dumps(rec), flush=True)
