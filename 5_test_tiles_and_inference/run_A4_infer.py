"""A4 inference (task record §3 A4; RUN_LOG §2.2, §4.1). Copy of TASK-003 run_T2_infer.py (inputs/T3/, hash in
logs/copied_inputs.sha256) with only --cache-dir added (TASK-003 cache, read-only mount; digest checked by
tools/cache_digest.py); output preds/<key>.npy with key = clean_<model key>. Method unchanged: cv2 bilinear pre-224 uint8 -> float32 ->
minus the reversed mean -> model.predict, batch 64, chunk 32 batches; TF32 off; no XLA; single-image check.
Usage: python run_A4_infer.py --key clean_<key> --model models/<key>_R1.keras --cache-dir <dir> --chunk-batches 32"""
import argparse
import glob
import json
import os
import platform
import time

import numpy as np
import tensorflow as tf

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--cache-dir", required=True)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--single", type=int, default=256)
ap.add_argument("--max-shards", type=int, default=10**6)
ap.add_argument("--chunk-batches", type=int, default=1, help="batches per predict call (1 = the nst30 run)")
a = ap.parse_args()
t0 = time.time()
gpus = tf.config.list_physical_devices("GPU")
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)
tf.config.experimental.enable_tensor_float_32_execution(False)
import keras  # noqa: E402  (standalone Keras 3)

model = keras.saving.load_model(a.model)
model.jit_compile = False
classes = ["nonwhale", "whale"]
mean = np.array([123.68, 116.779, 103.939][::-1], dtype="float32")   # as coded in inference.py
shards = sorted(glob.glob(os.path.join(a.cache_dir, "pre224_*.npy")))[:a.max_shards]
out, single_diff = [], None
for si, sp in enumerate(shards):
    x = np.load(sp)
    p = np.empty((len(x), 2), np.float32)
    step = a.batch * a.chunk_batches
    for b in range(0, len(x), step):
        xb = x[b:b + step].astype("float32") - mean
        p[b:b + step] = model.predict(xb, batch_size=a.batch, verbose=0)
    if si == 0 and a.single > 0:
        d = []
        for i in range(min(a.single, len(x))):
            image = x[i].astype("float32")
            image -= mean
            predictions = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
            d.append(np.abs(predictions.astype(np.float64) - p[i].astype(np.float64)).max())
        single_diff = dict(n=len(d), max_abs=float(np.max(d)), median_abs=float(np.median(d)))
        print("single-vs-batch", single_diff, flush=True)
    out.append(p)
    print(a.key, "shard", si, len(x), f"{time.time() - t0:.0f}s", flush=True)
P = np.concatenate(out)
os.makedirs("preds", exist_ok=True)
np.save(f"preds/{a.key}.npy", P)
info = dict(key=a.key, model=a.model, cache_dir=a.cache_dir, n=int(len(P)), batch=a.batch, chunk_batches=a.chunk_batches,
            single_vs_batch=single_diff,
            tf=tf.__version__, keras=keras.__version__, numpy=np.__version__, python=platform.python_version(),
            gpus=[g.name for g in gpus], gpu_details=[tf.config.experimental.get_device_details(g) for g in gpus],
            tf32=tf.config.experimental.tensor_float_32_execution_enabled(), jit_compile=bool(model.jit_compile),
            softmax_sum_maxdev=float(np.abs(P.sum(1) - 1).max()), n_nan=int(np.isnan(P).sum()),
            gpu_mem_peak_bytes=(tf.config.experimental.get_memory_info("GPU:0")["peak"] if gpus else None),
            elapsed_s=round(time.time() - t0, 1))
json.dump(info, open(f"preds/{a.key}.json", "w"), indent=1)
print(info, flush=True)
