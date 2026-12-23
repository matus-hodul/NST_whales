"""T2 pre-processing (CPU, envs/pdfmath, OpenCV 4.11): per tile exactly as inference.py::classifyTile up to the uint8
resize:  image = cv2.imread(infile); image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB); image = cv2.resize(image, (224, 224)).
(The float conversion and mean subtraction are done in the GPU script, as coded.)
Output: cache/pre224_<k>.npy (uint8, n x 224 x 224 x 3) and results/T2_pre224_index.csv (shard, row, folder, name).
Usage: python run_T2_preprocess.py [--shard-size 8192]
TASK-008 copy (S2): the resize is the shared prep.resize224 (cv2 INTER_LINEAR = the cv2.resize default used here before;
equivalent call, checked bitwise against the TASK-003 cache by s1_check_cache.py)."""
import argparse
import hashlib
import json
import os
import time

import cv2
import numpy as np

import prep

ap = argparse.ArgumentParser()
ap.add_argument("--shard-size", type=int, default=8192)
a = ap.parse_args()
t0 = time.time()
files = [("tiles", f) for f in sorted(os.listdir("tiles"))] + \
        [("tiles_unassigned", f) for f in sorted(os.listdir("tiles_unassigned"))]
os.makedirs("cache", exist_ok=True)
idx_lines = ["shard,row,folder,name"]
digest = hashlib.sha256()
for s in range(0, len(files), a.shard_size):
    chunk = files[s:s + a.shard_size]
    out = np.empty((len(chunk), 224, 224, 3), np.uint8)
    for r, (folder, name) in enumerate(chunk):
        image = cv2.imread(os.path.join(folder, name))
        assert image is not None and image.shape == (112, 112, 3), (folder, name)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = prep.resize224(image)
        out[r] = image
        idx_lines.append(f'{s // a.shard_size},{r},{folder},"{name}"')
    np.save(f"cache/pre224_{s // a.shard_size:03d}.npy", out)
    digest.update(out.tobytes())
    print("shard", s // a.shard_size, len(chunk), f"{time.time() - t0:.0f}s", flush=True)
open("results/T2_pre224_index.csv", "w").write("\n".join(idx_lines) + "\n")
info = dict(n_tiles=len(files), n_named=sum(f == "tiles" for f, _ in files), shard_size=a.shard_size,
            n_shards=(len(files) + a.shard_size - 1) // a.shard_size, cv2=cv2.__version__, numpy=np.__version__,
            sha256_all_pixels=digest.hexdigest(), elapsed_s=round(time.time() - t0, 1))
json.dump(info, open("results/T2_preprocess.json", "w"), indent=1)
print(info)
