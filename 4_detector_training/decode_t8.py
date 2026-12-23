"""TASK-008 decode (S2; RUN_LOG §1.3, §1.6). Copy of TASK-004 decode_check.py (ref_t004/) with the resize replaced by the
shared prep.resize224 (cv2 INTER_LINEAR to 224 x 224, every image) instead of Pillow NEAREST; split order, class order,
labels and output keys unchanged.
  decode <key> [--splits-dir D] [--suffix S]   envs/pdfmath (Pillow + OpenCV):
      Pillow open -> convert('RGB') if mode != RGB -> native uint8 (sha256 recorded) -> prep.resize224 -> uint8.
      -> cache/train_<key><S>.npz (x_/y_/names_ per split), results/decode_<key><S>.json, results/decode_<key><S>_native.csv.gz
  check <key> [--splits-dir D] [--suffix S]    envs/tf_keras2 (Keras 3.15.1 + Pillow 13):
      every image: keras.utils.load_img(path, color_mode='rgb') (no resize) must have the recorded native sha256.
      -> results/decode_check_<key><S>.json. Exit 6 on any mismatch (STOP)."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

CLASSES = ("nonwhale", "whale")


def decode_native(path):
    with open(path, "rb") as f:
        img = Image.open(f)
        img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def items(splits_dir, key):
    S = json.load(open(f"{splits_dir}/summary.json"))[key]
    banks = {"nonwhale": S["nonwhale_bank"], "whale": S["whale_bank"]}
    for s in ("train", "val", "test"):
        for ci, c in enumerate(CLASSES):
            for n in open(f"{splits_dir}/{key}/{s}_{c}.txt").read().split("\n"):
                if n:
                    yield s, ci, c, n, os.path.join(banks[c], n)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def cmd_decode(key, splits_dir, suffix):
    import prep
    xs = {s: [] for s in ("train", "val", "test")}
    ys, ns, rows = {s: [] for s in xs}, {s: [] for s in xs}, []
    for s, ci, c, n, p in items(splits_dir, key):
        a = decode_native(p)
        rows.append(dict(split=s, cls=c, name=n, h=a.shape[0], w=a.shape[1], native_rgb_sha256=sha(a)))
        xs[s].append(prep.resize224(a)); ys[s].append(ci); ns[s].append(f"{c}/{n}")
    out, rep = {}, dict(model=key, splits_dir=splits_dir, resize="prep.resize224 (cv2 INTER_LINEAR)", splits={})
    for s in xs:
        x = np.stack(xs[s]); y = np.eye(2, dtype=np.float32)[np.array(ys[s])]
        assert x.shape[1:] == (224, 224, 3) and x.dtype == np.uint8
        out[f"x_{s}"], out[f"y_{s}"], out[f"names_{s}"] = x, y, np.array(ns[s])
        rep["splits"][s] = dict(n=len(x), n_whale=int(y[:, 1].sum()), x_sha256=sha(x))
    rep["native_sizes"] = {f"{h}x{w}": k for (h, w), k in sorted(collections.Counter((r["h"], r["w"]) for r in rows).items())}
    os.makedirs("cache", exist_ok=True)
    np.savez(f"cache/train_{key}{suffix}.npz", **out)
    with gzip.open(f"results/decode_{key}{suffix}_native.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    json.dump(rep, open(f"results/decode_{key}{suffix}.json", "w"), indent=1)
    print(json.dumps(dict(model=key, n=len(rows), splits={s: v["n"] for s, v in rep["splits"].items()},
                          n_native_sizes=len(rep["native_sizes"]))), flush=True)


def cmd_check(key, splits_dir, suffix):
    import keras
    with gzip.open(f"results/decode_{key}{suffix}_native.csv.gz", "rt", newline="") as f:
        D = list(csv.DictReader(f))
    bad, n = [], 0
    for (s, ci, c, nm, p), r in zip(items(splits_dir, key), D):
        assert (s, c, nm) == (r["split"], r["cls"], r["name"])
        b = keras.utils.img_to_array(keras.utils.load_img(p, color_mode="rgb")).astype(np.uint8)
        n += 1
        if sha(b) != r["native_rgb_sha256"]:
            bad.append(f"{c}/{nm}")
    assert n == len(D)
    rep = dict(model=key, keras=keras.__version__, pillow=Image.__version__, n_checked=n, n_mismatch=len(bad),
               mismatches=bad[:50], PASS=not bad)
    json.dump(rep, open(f"results/decode_check_{key}{suffix}.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("model", "n_checked", "n_mismatch", "PASS")}), flush=True)
    return rep["PASS"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["decode", "check"])
    ap.add_argument("keys", nargs="+")
    ap.add_argument("--splits-dir", default="results/splits")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    ok = True
    for k in a.keys:
        if a.cmd == "decode":
            cmd_decode(k, a.splits_dir, a.suffix)
        else:
            ok = cmd_check(k, a.splits_dir, a.suffix) and ok
    sys.exit(0 if ok else 6)
