"""TASK-008 S4 (RUN_LOG §1.5), envs/sdb. CycleGAN domain B (DEC-008 decision 2). Scalars only.
Whale set: the 633 Whales-from-Space chips of TASK-004 cache/B1_domainB.npz (unchanged) + one Halo chip: whale w31A,
raster P001, the 112 x 112 window centred on the brightest-pixel coordinate of its tile name (pixel at (56, 56)),
bands 5/3/2 with the corrected stretch (tile_lib.stretch, S1).
Water set: 634 tiles drawn without replacement (numpy default_rng(20261206)) from the sorted listing of banks/water_fixed
(the corrected non-whale bank, S1), RGBA -> RGB.
Output cache/S4_domainB.npz (keys as TASK-004: chips, chip_hw, chip_names, water, + water_names), results/S4_domainB.json,
results/S4_water_draw.csv."""
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.windows import Window

import grid_lib as gl
import tile_lib as tl

SEED, N_WATER, S = 20261206, 634, 112
WF = "banks/water_fixed"
SAT = "banks/satellite"   # repository edit: as extracted by a1_banks.py (was the lab path of the first-revision run)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rgb(p):
    with open(p, "rb") as f:
        im = Image.open(f)
        im.load()
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def halo_chip(rec):
    L = pd.read_csv("ref/A5_label_to_window.csv")
    w = L[L.whale_id == "w31A"]
    assert len(w) == 2 and w.tile_filename.str.split(")").str[0].nunique() == 1
    lat, lon = (float(v) for v in re.match(r"^\(\s*([-0-9.eE+]+)\s*,\s*([-0-9.eE+]+)\s*\)", w.tile_filename.iat[0]).groups())
    with rasterio.open(gl.RASTERS["P001"]) as ds:
        inv = Transformer.from_crs(4326, int(str(ds.crs)[5:]))     # inverse of tiling.py's Transformer(crs, 4326)
        x, y = inv.transform(lat, lon)
        cf, rf = ~ds.transform * (x, y)
        R, C = int(round(rf - 0.5)), int(round(cf - 0.5))
        frac = (rf - 0.5 - R, cf - 0.5 - C)
        # consistency: in both w31A label windows the stretched red argmax is this pixel
        chk = []
        for wid in w.window:
            _, ro, co = wid.split("_")
            t, _ = tl.generate_tile_literal(ds, int(co), int(ro))
            chk.append(tuple(int(v) for v in tl.ref_pixel(t)) == (R - int(ro), C - int(co)))
        raw = [ds.read(b, window=Window(C - 56, R - 56, S, S)) for b in tl.BANDS]
        mins = (tl.R_MIN, tl.G_MIN, tl.B_MIN)
        chip, nod = tl.generate_tile_literal(ds, C - 56, R - 56)
    bi, bj = tl.ref_pixel(chip)
    rec["halo"] = dict(whale="w31A", raster="P001", name_lat_lon=[lat, lon], pixel_row=R, pixel_col=C,
                       pixel_index_fraction=[float(frac[0]), float(frac[1])], window_row_off=R - 56, window_col_off=C - 56,
                       label_windows=w.window.tolist(), argmax_equals_pixel_in_label_windows=chk, nodata=bool(nod),
                       n_raw_below_min=[int((r < m).sum()) for r, m in zip(raw, mins)],
                       stretched_red_argmax=[int(bi), int(bj)], mean_rgb=[round(float(chip[..., c].mean()), 2) for c in range(3)])
    assert all(chk) and not nod and abs(int(bi) - 56) <= 3 and abs(int(bj) - 56) <= 3, rec["halo"]
    return chip, f"halo_w31A_P001_r{R}_c{C}"


def main():
    rec = dict(seed_water=SEED, n_water=N_WATER)
    zb = np.load("cache/B1_domainB.npz")
    chips, hw, cn = zb["chips"], zb["chip_hw"], [str(n) for n in zb["chip_names"]]
    lst = sorted(n for n in os.listdir(SAT) if not n.startswith("._"))
    assert cn == lst and len(cn) == 633
    assert all(np.array_equal(chips[i, :h, :w], rgb(os.path.join(SAT, n))) for i, (n, (h, w)) in enumerate(zip(cn, hw)))
    halo, hname = halo_chip(rec)
    hpad = np.zeros((1,) + chips.shape[1:], np.uint8)
    hpad[0, :S, :S] = halo
    chips2 = np.concatenate([chips, hpad])
    hw2 = np.concatenate([hw, [[S, S]]])
    names = sorted(n for n in os.listdir(WF) if not n.startswith("._"))
    assert len(names) == 6241
    pick = np.random.default_rng(SEED).choice(len(names), size=N_WATER, replace=False)
    wn = [names[i] for i in pick]
    water = np.stack([rgb(os.path.join(WF, n)) for n in wn])
    assert water.shape == (N_WATER, S, S, 3)
    pd.DataFrame(dict(draw_order=range(N_WATER), listing_index=pick, name=wn)).to_csv("results/S4_water_draw.csv", index=False)
    os.makedirs("cache", exist_ok=True)
    np.savez("cache/S4_domainB.npz", chips=chips2, chip_hw=hw2, chip_names=np.array(cn + [hname]), water=water,
             water_names=np.array(wn))
    wpt = pd.read_csv("results/S1_water_per_tile.csv.gz").set_index("name")
    rec.update(n_chips=len(chips2), n_chips_wfs=633, halo_name=hname, n_water_drawn=N_WATER, n_domainB=len(chips2) + N_WATER,
               n_drawn_with_changed_pixels=int((wpt.loc[wn, "n_changed_pixels"] > 0).sum()),
               water_u8_mean_std_RGB=[[round(float(water[..., c].mean()), 2), round(float(water[..., c].std()), 2)] for c in range(3)],
               chips_padded_shape=list(chips2.shape), domainA="cache/B1_domainA.npz (TASK-004, unchanged)",
               sha256={p: sha(p) for p in ("cache/B1_domainA.npz", "cache/S4_domainB.npz")})
    json.dump(rec, open("results/S4_domainB.json", "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
