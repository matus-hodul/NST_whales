"""Decode (RM §6 PIL port item; RUN_LOG §2.2 "Decode"). envs/tf_keras2 (Pillow 13 + Keras 3.15.1), CPU.
Per model and split: Pillow open -> convert('RGB') if mode != RGB -> resize((224,224), NEAREST) if size differs -> uint8,
in flow_from_directory order (class nonwhale = 0 then whale = 1, names sorted within class); labels one-hot float32.
Check on EVERY image: array == keras.utils.img_to_array(keras.utils.load_img(path, color_mode='rgb',
target_size=(224,224), interpolation='nearest')).
Usage: python decode_check.py <model_key> [...]  ->  cache/train_<key>.npz, results/decode_check_<key>.json"""
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

import keras

SPLITS_DIR, SUFFIX = "results/splits", ""        # Part A defaults; Part A2: --splits-dir <dir> --suffix _<tag>
args = sys.argv[1:]
if args[:1] == ["--splits-dir"]:
    SPLITS_DIR, SUFFIX, args = args[1], args[3], args[4:]
    assert sys.argv[3] == "--suffix"
SPLITS = json.load(open(f"{SPLITS_DIR}/summary.json"))
CLASSES = ("nonwhale", "whale")
T = (224, 224)


def decode(path):
    with open(path, "rb") as f:
        img = Image.open(f)
        img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != T:
        img = img.resize(T, Image.NEAREST)
    return np.asarray(img, dtype=np.uint8)


def main(key):
    whale_bank = SPLITS[key]["whale_bank"]
    banks = {"nonwhale": SPLITS[key].get("nonwhale_bank", "banks/water_pure_old"), "whale": whale_bank}
    out, rep = {}, dict(model=key, keras=keras.__version__, pillow=Image.__version__, n_checked=0, n_mismatch=0,
                        mismatches=[], splits={})
    for s in ("train", "val", "test"):
        xs, ys, names = [], [], []
        for ci, c in enumerate(CLASSES):
            for n in open(f"{SPLITS_DIR}/{key}/{s}_{c}.txt").read().split("\n"):
                if not n:
                    continue
                p = os.path.join(banks[c], n)
                a = decode(p)
                b = keras.utils.img_to_array(keras.utils.load_img(p, color_mode="rgb", target_size=T,
                                                                   interpolation="nearest"))
                rep["n_checked"] += 1
                if a.shape != (224, 224, 3) or not np.array_equal(a.astype(np.float32), b):
                    rep["n_mismatch"] += 1
                    rep["mismatches"].append(f"{c}/{n}")
                xs.append(a)
                ys.append(ci)
                names.append(f"{c}/{n}")
        x = np.stack(xs)
        y = np.eye(2, dtype=np.float32)[np.array(ys)]
        out[f"x_{s}"], out[f"y_{s}"], out[f"names_{s}"] = x, y, np.array(names)
        rep["splits"][s] = dict(n=len(x), n_whale=int(y[:, 1].sum()),
                                x_sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest())
    rep["mismatches"] = rep["mismatches"][:50]
    rep["PASS"] = rep["n_mismatch"] == 0
    os.makedirs("cache", exist_ok=True)
    np.savez(f"cache/train_{key}{SUFFIX}.npz", **out)
    json.dump(rep, open(f"results/decode_check_{key}{SUFFIX}.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("model", "n_checked", "n_mismatch", "PASS")}), flush=True)


if __name__ == "__main__":
    for k in args:
        main(k)
