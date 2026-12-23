"""TASK-006 inference (RUN_LOG §1.3). Copy of TASK-004 run_A4_infer.py (ref_t004/, sha256 in inputs/copied_inputs.sha256)
with only these changes: (a) the model is wrapped as Model(inputs, [softmax output, z]) where z = Dense(2, no activation)
holding the final Dense layer's kernel and bias, applied to that layer's input (z = the softmax's pre-activation, same
forward pass); (b) output preds_z/<key>.npz with z and the recomputed softmax p (float32); (c) single-vs-batch on both.
Method unchanged: cv2 bilinear pre-224 uint8 -> float32 -> minus the reversed mean -> predict, batch 64, chunk 32
batches; TF32 off; no XLA.
TASK-008 copy (S2, DEC-008): the preparation is prep.preprocess (keras vgg16.preprocess_input: RGB -> BGR, ImageNet
mean subtracted) on the rebuilt pre-224 cache (cv2 INTER_LINEAR, prep.resize224), replacing "minus the reversed mean".
Nothing else changed.
Usage: python run_z_infer.py --key <det>_s<S> --model <TASK-004>/models/<file>.keras --cache-dir <dir> --chunk-batches 32"""
import argparse
import glob
import hashlib
import json
import os
import platform
import time

import numpy as np
import tensorflow as tf

import prep  # TASK-008 S2

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--cache-dir", required=True)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--single", type=int, default=256)
ap.add_argument("--max-shards", type=int, default=10**6)
ap.add_argument("--chunk-batches", type=int, default=1, help="batches per predict call (1 = the nst30 run)")
ap.add_argument("--out-dir", default="preds_z")
a = ap.parse_args()
t0 = time.time()
gpus = tf.config.list_physical_devices("GPU")
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)
tf.config.experimental.enable_tensor_float_32_execution(False)
import keras  # noqa: E402  (standalone Keras 3)

h = hashlib.sha256()
with open(a.model, "rb") as f:
    for blk in iter(lambda: f.read(1 << 20), b""):
        h.update(blk)
model_sha256 = h.hexdigest()
model = keras.saving.load_model(a.model)
model.jit_compile = False
classes = ["nonwhale", "whale"]
final = model.layers[-1]
assert isinstance(final, keras.layers.Dense) and final.units == 2, final
assert final.activation is keras.activations.softmax, final.activation
zl = keras.layers.Dense(2, activation=None, name="z_preactivation", dtype=final.dtype)
z_out = zl(final.input)
zl.set_weights(final.get_weights())
for w0, w1 in zip(final.get_weights(), zl.get_weights()):
    assert w0.dtype == w1.dtype and np.array_equal(w0, w1)
model2 = keras.Model(model.inputs, [model.output, z_out])
model2.jit_compile = False
shards = sorted(glob.glob(os.path.join(a.cache_dir, "pre224_*.npy")))[:a.max_shards]
outp, outz, single_diff = [], [], None
for si, sp in enumerate(shards):
    x = np.load(sp)
    p = np.empty((len(x), 2), np.float32)
    z = np.empty((len(x), 2), np.float32)
    step = a.batch * a.chunk_batches
    for b in range(0, len(x), step):
        xb = prep.preprocess(x[b:b + step])                              # TASK-008 S2
        pb, zb = model2.predict(xb, batch_size=a.batch, verbose=0)
        p[b:b + step], z[b:b + step] = pb, zb
    if si == 0 and a.single > 0:
        dp, dz = [], []
        for i in range(min(a.single, len(x))):
            image = prep.preprocess(x[i])                                # TASK-008 S2
            ps, zs = model2.predict(np.expand_dims(image, axis=0), verbose=0)
            dp.append(np.abs(ps[0].astype(np.float64) - p[i].astype(np.float64)).max())
            dz.append(np.abs(zs[0].astype(np.float64) - z[i].astype(np.float64)).max())
        single_diff = dict(n=len(dp), p_max_abs=float(np.max(dp)), p_median_abs=float(np.median(dp)),
                           z_max_abs=float(np.max(dz)), z_median_abs=float(np.median(dz)))
        print("single-vs-batch", single_diff, flush=True)
    outp.append(p)
    outz.append(z)
    print(a.key, "shard", si, len(x), f"{time.time() - t0:.0f}s", flush=True)
P, Z = np.concatenate(outp), np.concatenate(outz)
os.makedirs(a.out_dir, exist_ok=True)
np.savez(f"{a.out_dir}/{a.key}.npz", p=P, z=Z)
info = dict(key=a.key, model=a.model, model_sha256=model_sha256, cache_dir=a.cache_dir, n=int(len(P)), batch=a.batch,
            chunk_batches=a.chunk_batches, n_shards=len(shards), preparation="TASK-008 S2 prep.preprocess", single_vs_batch=single_diff, classes=classes,
            final_layer=final.name, tf=tf.__version__, keras=keras.__version__, numpy=np.__version__,
            python=platform.python_version(), gpus=[g.name for g in gpus],
            gpu_details=[tf.config.experimental.get_device_details(g) for g in gpus],
            tf32=tf.config.experimental.tensor_float_32_execution_enabled(), jit_compile=bool(model2.jit_compile),
            softmax_sum_maxdev=float(np.abs(P.sum(1) - 1).max()), n_nan_p=int(np.isnan(P).sum()),
            n_nonfinite_z=int((~np.isfinite(Z)).sum()),
            gpu_mem_peak_bytes=(tf.config.experimental.get_memory_info("GPU:0")["peak"] if gpus else None),
            elapsed_s=round(time.time() - t0, 1))
json.dump(info, open(f"{a.out_dir}/{a.key}.json", "w"), indent=1)
print(info, flush=True)
