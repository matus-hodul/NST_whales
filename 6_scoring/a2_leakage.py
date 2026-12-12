"""A2 leakage check (envs/sdb). Task record §3 A2.
(1) SHA-256 of the RGB pixel bytes (uint8 112x112x3, C order; PIL convert('RGB') for water_mixed, the RGB channels of
    the RGBA test tiles, which is identical) for every water_mixed image and every regenerated test tile
    (TASK-003 tiles/ + tiles_unassigned/, read in place); exact matches reported.
(2) Tracing to the 2021-04-24 scene (P001/P003 rasters of TASK-002 grid_lib): water_mixed names are parsed for the
    '(lat, lon)' prefix that tiling.py writes (brightest-pixel centre of the window, EPSG:4326 from the raster CRS
    without always_xy); each coordinate is mapped back into each test raster and tested for
    (a) inside the raster, (b) landing on a pixel centre (|fractional offset| < 1e-6 px; a scene with another grid
    gives a uniform offset), (c) identical coordinate prefix to a test-tile name, (d) inside the footprint of a kept
    test window. Names are also scanned for date / catalogue / strip identifiers.
Output: results/A2_leakage.json, results/A2_water_mixed_trace.csv.gz, cache/tile_rgb_sha256.npz (for A5)."""
import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import Transformer

sys.path.insert(0, "inputs/T2")
import grid_lib as gl  # noqa: E402

# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic unchanged.
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
T3 = _P.get("test_tiles_workdir", "<TEST_TILES_WORKDIR>")
WM = "banks/water_mixed"


def rgb_hash(path):
    im = Image.open(path)
    a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    alpha_min = int(np.asarray(im)[:, :, 3].min()) if im.mode == "RGBA" else -1
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(), a.shape, im.mode, alpha_min


def tile_hash(args):
    folder, name = args
    im = np.asarray(Image.open(os.path.join(T3, folder, name)))
    assert im.shape == (112, 112, 4), (name, im.shape)
    return hashlib.sha256(np.ascontiguousarray(im[:, :, :3]).tobytes()).hexdigest()


if __name__ == "__main__":
    out = {}
    wm_names = sorted(os.listdir(WM))
    wm = [rgb_hash(os.path.join(WM, n)) for n in wm_names]
    wm_hash = np.array([h for h, *_ in wm])
    out["water_mixed_n"] = len(wm_names)
    out["water_mixed_shapes"] = sorted({str(s) for _, s, _, _ in wm})
    out["water_mixed_modes"] = sorted({m for _, _, m, _ in wm})
    out["water_mixed_alpha_min_values"] = sorted({a for *_, a in wm})
    out["water_mixed_duplicate_rgb"] = int(pd.Series(wm_hash).duplicated().sum())

    idx = pd.read_csv("inputs/T3/T2_pre224_index.csv")
    with Pool(4) as p:
        th = np.array(p.map(tile_hash, list(zip(idx["folder"], idx["name"])), chunksize=512))
    np.savez_compressed("cache/tile_rgb_sha256.npz", folder=idx["folder"].to_numpy(), name=idx["name"].to_numpy(),
                        sha256=th)
    out["test_tiles_n"] = int(len(th))
    out["test_tiles_distinct_rgb"] = int(len(set(th)))
    common = sorted(set(wm_hash) & set(th))
    out["exact_rgb_matches_n_hashes"] = len(common)
    out["exact_rgb_matches_water_mixed_files"] = [wm_names[i] for i in np.flatnonzero(np.isin(wm_hash, common))][:50]

    # ---- tracing by name
    pat = re.compile(r"^\(\s*([-0-9.eE+]+)\s*,\s*([-0-9.eE+]+)\s*\)(.*)$")
    rec = []
    for n in wm_names:
        m = pat.match(n)
        rec.append(dict(name=n, parsed=m is not None, lat=float(m.group(1)) if m else np.nan,
                        lon=float(m.group(2)) if m else np.nan, tail=m.group(3) if m else n))
    T = pd.DataFrame(rec)
    T["rgb_sha256"] = wm_hash
    out["names_parsed_as_coordinates"] = int(T["parsed"].sum())
    ident = re.compile(r"(20\d{2}[-_]?\d{2}[-_]?\d{2}|\d{2}[A-Z]{3}\d{2}|\d{12}_\d{2}|P00\d|M2AS|PANSHARP|WV0?\d)", re.I)
    # scanned outside the coordinate prefix (long coordinate digit runs would give spurious date-like matches)
    T["identifier_in_name"] = [";".join(ident.findall(t)) for t in T["tail"]]
    out["names_with_date_or_scene_identifier"] = int((T["identifier_in_name"] != "").sum())
    out["name_tail_patterns"] = (T["tail"].str.replace(r"[0-9a-f]", "h", regex=True).value_counts().head(5).to_dict())
    out["lat_range"], out["lon_range"] = [float(T["lat"].min()), float(T["lat"].max())], [float(T["lon"].min()),
                                                                                          float(T["lon"].max())]
    test_prefix = set(idx["name"].str.extract(r"^(\([^)]*\))", expand=False))
    T["prefix"] = T["name"].str.extract(r"^(\([^)]*\))", expand=False)
    T["prefix_equals_test_tile"] = T["prefix"].isin(test_prefix)
    out["coordinate_prefix_equal_to_a_test_tile_name"] = int(T["prefix_equals_test_tile"].sum())

    wt = pd.read_csv("inputs/T3/G2_window_table.csv.gz")
    for r, path in gl.RASTERS.items():
        with rasterio.open(path) as ds:
            crs = int(str(ds.crs)[5:])
            inv = Transformer.from_crs(4326, crs)          # inverse of tiling.py's Transformer(crs, 4326)
            x, y = inv.transform(T["lat"].to_numpy(), T["lon"].to_numpy())
            col_f, row_f = ~ds.transform * (np.asarray(x), np.asarray(y))
            col_f, row_f = np.asarray(col_f) - 0.5, np.asarray(row_f) - 0.5   # pixel centre -> integer
            inside = (col_f >= -0.5) & (row_f >= -0.5) & (col_f < ds.width - 0.5) & (row_f < ds.height - 0.5)
            fc, fr = np.abs(col_f - np.round(col_f)), np.abs(row_f - np.round(row_f))
            T[f"{r}_inside"] = inside
            T[f"{r}_frac_col"], T[f"{r}_frac_row"] = fc, fr
            T[f"{r}_on_pixel_centre"] = inside & (fc < 1e-6) & (fr < 1e-6)
            T[f"{r}_x"], T[f"{r}_y"] = x, y
            out[f"{r}_crs"] = crs
            out[f"{r}_inside_n"] = int(inside.sum())
            out[f"{r}_on_pixel_centre_n"] = int(T[f"{r}_on_pixel_centre"].sum())
            if inside.any():
                out[f"{r}_frac_offset_inside_quantiles_col"] = np.quantile(fc[inside], [0, .5, 1]).tolist()
                out[f"{r}_frac_offset_inside_quantiles_row"] = np.quantile(fr[inside], [0, .5, 1]).tolist()
            w = wt[wt["raster"] == r]
            # inside the footprint of a kept window of this raster
            from scipy.spatial import cKDTree
            xc, yc = ((w["xmin"] + w["xmax"]) / 2).to_numpy(), ((w["ymin"] + w["ymax"]) / 2).to_numpy()
            tree = cKDTree(np.c_[xc, yc])
            half = float((w["xmax"] - w["xmin"]).max()) / 2
            d, _ = tree.query(np.c_[x, y], k=1, p=np.inf)
            T[f"{r}_in_kept_window_footprint"] = d <= half
            out[f"{r}_in_kept_window_footprint_n"] = int((d <= half).sum())
    T.to_csv("results/A2_water_mixed_trace.csv.gz", index=False)
    out["STOP_exact_match"] = out["exact_rgb_matches_n_hashes"] > 0
    out["STOP_traceable"] = bool(out["coordinate_prefix_equal_to_a_test_tile_name"] > 0 or
                                 any(out[f"{r}_on_pixel_centre_n"] > 0 for r in gl.RASTERS) or
                                 out["names_with_date_or_scene_identifier"] > 0)
    json.dump(out, open("results/A2_leakage.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
