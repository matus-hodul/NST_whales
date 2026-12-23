"""T1: write every kept window of the TASK-002 window table as a PNG tile, exactly as generateTile + saveTile.
Usage: python run_T1_tiles.py --raster P001 [--check 500]
TASK-008 copy: tile_lib.stretch is the corrected (clipped) stretch (S1). The reference-pixel check may differ only in the
5 windows of inputs/wrap_windows.csv (wrapped pixels were the brightest there); names stay those of the G2 table.
Output: tiles/<name_primary>  (named windows); tiles_unassigned/<name>__<raster>_<row>_<col>.png (TASK-002 U2 windows);
        results/T1_<raster>.json (counts, checks). Rasters opened read-only; one windowed read per window row."""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import grid_lib as gl
import tile_lib as tl

ap = argparse.ArgumentParser()
ap.add_argument("--raster", required=True)
ap.add_argument("--check", type=int, default=500)
a = ap.parse_args()
t0 = time.time()
W = tl.WINDOW_SIZE
os.makedirs("tiles", exist_ok=True)
os.makedirs("tiles_unassigned", exist_ok=True)

wt = pd.read_csv("results/G2_window_table.csv.gz")
wt = wt[wt["raster"] == a.raster].sort_values(["row_off", "col_off"]).reset_index(drop=True)
# unassigned windows: the TASK-002 groups with 1 name and 2 windows (name absent in the table)
ug = pd.read_csv("../Project_003_TASK-002/results/G2_unmatched_groups.csv")
unassigned = {}
for _, g in ug.iterrows():
    for w in g["windows"].split(";"):
        r, ro, co = w.split(":")
        unassigned[(r, int(ro), int(co))] = g["names"]
n_written = n_unassigned = n_ref_mismatch = 0
ref_mismatch = []
rng = np.random.default_rng(20261204)
check_idx = set(rng.choice(len(wt), size=min(a.check, len(wt)), replace=False).tolist())
lit_bad = []
with rasterio.Env(GDAL_CACHEMAX=512), rasterio.open(gl.RASTERS[a.raster]) as ds:
    assert ds.count == 8 and str(ds.dtypes[0]) == "uint16"
    for q, (ro, grp) in enumerate(wt.groupby("row_off", sort=True)):
        strip = ds.read(list(tl.BANDS), window=Window(0, int(ro), ds.width, W))
        st = tl.stretch_strip(strip)
        for i, r in grp.iterrows():
            c = int(r["col_off"])
            tile = np.ascontiguousarray(st[:, c:c + W])
            assert tile.shape == (W, W, 3) and tile.dtype == np.uint8
            bi, bj = tl.ref_pixel(tile)
            if (int(bi), int(bj)) != (int(r["bi"]), int(r["bj"])):
                n_ref_mismatch += 1
                ref_mismatch.append((a.raster, int(ro), c))
            if not (strip[0][:, c:c + W] != 0).all():
                raise AssertionError(f"window with nodata in kept table: {a.raster} {ro} {c}")
            if isinstance(r["name_primary"], str):
                tl.save_tile(os.path.join("tiles", r["name_primary"]), tile)
                n_written += 1
            else:
                nm = unassigned[(a.raster, int(ro), c)]
                tl.save_tile(os.path.join("tiles_unassigned", f"{nm}__{a.raster}_{int(ro)}_{c}.png"), tile)
                n_unassigned += 1
            if i in check_idx:
                lt, nod = tl.generate_tile_literal(ds, c, int(ro))
                if nod or not np.array_equal(lt, tile):
                    lit_bad.append(int(i))
        if q % 50 == 0:
            print(a.raster, "row", ro, f"{q + 1}", f"{time.time() - t0:.0f}s", n_written, flush=True)
info = dict(raster=a.raster, bands=list(tl.BANDS), n_windows=len(wt), n_named_written=n_written,
            n_unassigned_written=n_unassigned, n_ref_pixel_mismatch=n_ref_mismatch, 
            literal_check_n=len(check_idx), literal_check_mismatch=len(lit_bad), elapsed_s=round(time.time() - t0, 1))
json.dump(info, open(f"results/T1_{a.raster}.json", "w"), indent=1)
print(info, flush=True)
wrapw = pd.read_csv("inputs/wrap_windows.csv")
allowed = {(r, int(ro), int(co)) for r, ro, co in zip(wrapw.raster, wrapw.row_off, wrapw.col_off)}
outside = [w for w in ref_mismatch if w not in allowed]
info.update(ref_mismatch_windows=ref_mismatch, ref_mismatch_outside_wrap_windows=outside)
json.dump(info, open(f"results/T1_{a.raster}.json", "w"), indent=1)
print("ref-pixel mismatches", ref_mismatch, "outside the wrap windows", outside, flush=True)
assert not outside and not lit_bad
