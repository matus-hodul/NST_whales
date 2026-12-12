"""Step G2 (part 1): regenerate every window of one raster (vectorised port, checked against the literal port).
Usage: python run_G2_regen.py --raster P001 [--band 5] [--row-start 0 --row-stop N] [--check 500]
Output: cache/G2_windows_<raster>_<start>_<stop>.npz (all full-size windows: kept flag, bi, bj; lat/lon for kept)."""
import argparse
import json
import time

import numpy as np
import rasterio
from rasterio.windows import Window

import grid_lib as gl

ap = argparse.ArgumentParser()
ap.add_argument("--raster", required=True)
ap.add_argument("--band", type=int, default=5)
ap.add_argument("--row-start", type=int, default=0)
ap.add_argument("--row-stop", type=int, default=10**9)
ap.add_argument("--check", type=int, default=500)
a = ap.parse_args()
gl.RED_BAND = a.band
t0 = time.time()
W = gl.WINDOW_SIZE
R, C, KEPT, BI, BJ = [], [], [], [], []
with rasterio.Env(GDAL_CACHEMAX=256), rasterio.open(gl.RASTERS[a.raster]) as ds:
    tr = gl.transformer_for(ds)
    ro = gl.offsets(ds.height)
    ro = ro[(ro + W <= ds.height) & (ro >= a.row_start) & (ro < a.row_stop)]      # non-full rows never kept
    co = gl.offsets(ds.width)
    co = co[co + W <= ds.width]
    for q, r in enumerate(ro):
        strip = ds.read(a.band, window=Window(0, int(r), ds.width, W))
        hz, bi, bj = gl.strip_refs(strip, co)
        R.append(np.full(len(co), r)); C.append(co); KEPT.append(~hz); BI.append(bi); BJ.append(bj)
        if q % 100 == 0:
            print(a.raster, "row", r, f"{q + 1}/{len(ro)}", f"{time.time() - t0:.0f}s", flush=True)
    R, C, KEPT, BI, BJ = map(np.concatenate, (R, C, KEPT, BI, BJ))
    lat = np.full(len(R), np.nan); lon = np.full(len(R), np.nan)
    k = KEPT
    lat[k], lon[k] = gl.ref_latlon(ds, R[k] + BI[k], C[k] + BJ[k], tr)
    # check against the literal port on a random sample of windows (kept and rejected)
    rng = np.random.default_rng(20261204)
    idx = rng.choice(len(R), size=min(a.check, len(R)), replace=False)
    bad = []
    for i in idx:
        kept, (la, lo), (b1, b2) = gl.generate_ref_literal(ds, int(C[i]), int(R[i]), tr)
        ok = (kept == bool(KEPT[i])) and (b1, b2) == (int(BI[i]), int(BJ[i]))
        if kept:
            ok = ok and la == lat[i] and lo == lon[i]           # bit-identical, scalar vs vectorised transform
        if not ok:
            bad.append(int(i))
    tag = f"{a.raster}_{a.row_start}_{min(a.row_stop, ds.height)}"
np.savez_compressed(f"cache/G2_windows_{tag}.npz", row_off=R, col_off=C, kept=KEPT, bi=BI, bj=BJ, lat=lat, lon=lon)
info = dict(raster=a.raster, band=a.band, row_start=a.row_start, row_stop=a.row_stop, n_rows=len(np.unique(R)),
            n_full_windows=int(len(R)), n_kept=int(KEPT.sum()), literal_check_n=int(len(idx)),
            literal_check_kept=int(KEPT[idx].sum()), literal_check_mismatch=len(bad), elapsed_s=time.time() - t0)
json.dump(info, open(f"results/G2_regen_{tag}.json", "w"), indent=1)
print(info, flush=True)
assert not bad, f"vectorised port differs from literal port at {bad[:10]}"
