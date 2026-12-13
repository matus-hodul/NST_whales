"""Original test-tile name list (Sections 2.4.2, 2.4.3): writes cache/scores.npz, the input of run_G2_gate.py.

Re-created for the revision; verified against archived outputs: the output equals the cache/scores.npz used for the
revision array by array (10 of 10 arrays equal, names in the same order).

The names are those of the original test tiles, as listed in the original detectors' score files
(`classification_results_<key>.csv`, one row per tile, columns `image` and `model_output`). Each name starts with
the '(lat, lon)' text that the original tiling.py wrote. The script parses the names, the coordinates (also as
UTM 19N metres) and the five original whale scores, checks that all five files list the same tiles, and compares the
coordinates with `tiles_1_coordinates.csv`. Port of the step that built this file in the earlier reanalysis.
The score files are part of the original 'new_model' archive; they are not included in this repository.

Usage: python build_tile_names.py   (paths from NST_WHALES_PATHS, key original_new_model_extract_root)
Output: cache/scores.npz (image, lat, lon, e, n, and one float32 score array per detector key),
        results/tile_names_qc.json."""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from pyproj import Transformer

# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json).
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
ROOT = _P.get("original_new_model_extract_root", "<ORIGINAL_NEW_MODEL_EXTRACT_ROOT>")
NM = f"{ROOT}/new_model"
TILE_COORDS = f"{NM}/Validation/tiles_1_coordinates.csv"
MODELS = [   # key, original score file
    ("downaerial", f"{NM}/Validation/FINAL_DATA/classification_results_downaerial.csv"),
    ("CN15", f"{NM}/Validation/FINAL_DATA/classification_results_CN15.csv"),
    ("nst30", f"{NM}/Validation/FINAL_DATA/classification_results_nst30.csv"),
    ("bas", f"{NM}/Validation/FINAL_DATA/classification_results_bas.csv"),
    ("BASchips_filtered",
     f"{NM}/Paper_3_Processing/Experiments/BAS_chips_filtered/classification_results_BASchips_filtered.csv"),
]
UTM_EPSG = 32619
_WHALE_RE = r"'whale':\s*(?:np\.float32\()?\s*([^,)}\s]+)"
_NONWHALE_RE = r"'nonwhale':\s*(?:np\.float32\()?\s*([^,)}\s]+)"
_COORD_RE = r"^\(\s*([-0-9.eE+]+)\s*,\s*([-0-9.eE+]+)\s*\)"


def load_scores(path):
    """Per-tile scores. `whale` as float32 parsed via float64 (== eval(np.float32(<python float>)))."""
    df = pd.read_csv(path, dtype=str)
    w = df["model_output"].str.extract(_WHALE_RE, expand=False)
    nw = df["model_output"].str.extract(_NONWHALE_RE, expand=False)
    if w.isna().any() or nw.isna().any():
        raise ValueError(f"unparsed model_output in {path}")
    return pd.DataFrame({"image": df["image"].to_numpy(),
                         "whale": w.astype(np.float64).to_numpy().astype(np.float32),
                         "nonwhale": nw.astype(np.float64).to_numpy().astype(np.float32)})


def parse_coords(names):
    m = pd.Series(names).str.extract(_COORD_RE)
    if m.isna().any().any():
        raise ValueError("unparsed tile coordinates")
    return m[0].astype(np.float64).to_numpy(), m[1].astype(np.float64).to_numpy()


def to_utm(lat, lon):
    tr = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
    e, n = tr.transform(np.asarray(lon), np.asarray(lat))
    return np.asarray(e), np.asarray(n)


if __name__ == "__main__":
    os.makedirs("cache", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    qc, scores, image0 = {}, {}, None
    for key, path in MODELS:
        df = load_scores(path)
        d = dict(rows=int(len(df)), unique_images=int(df["image"].nunique()),
                 sum_dev_max=float(np.max(np.abs(df["whale"].astype(np.float64) + df["nonwhale"] - 1))),
                 sha256=hashlib.sha256(open(path, "rb").read()).hexdigest())
        if image0 is None:
            image0 = df["image"].to_numpy()
            d["same_order_as_first"] = True
        else:
            d["same_order_as_first"] = bool(np.array_equal(image0, df["image"].to_numpy()))
            if not d["same_order_as_first"]:
                df = df.set_index("image").loc[image0].reset_index()
        qc[f"scores_{key}"] = d
        scores[key] = df["whale"].to_numpy(np.float32)
    lat, lon = parse_coords(image0)
    tc = pd.read_csv(TILE_COORDS).set_index("filename").loc[image0]
    qc["coords_max_abs_diff_vs_tiles_1_coordinates"] = float(max(np.max(np.abs(tc["lat"].to_numpy() - lat)),
                                                                 np.max(np.abs(tc["lon"].to_numpy() - lon))))
    e, n = to_utm(lat, lon)
    np.savez_compressed("cache/scores.npz", image=image0, lat=lat, lon=lon, e=e, n=n, **scores)
    qc["n_tiles"] = int(len(image0))
    json.dump(qc, open("results/tile_names_qc.json", "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "sha256"})
                      for k, v in qc.items()}, indent=1))
