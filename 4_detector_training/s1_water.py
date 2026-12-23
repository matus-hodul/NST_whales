"""TASK-008 S1 non-whale tiles (RUN_LOG §1.2), envs/sdb. Scalars only.
For each of the 6 241 archived water_mixed tiles (TASK-004 banks/water_mixed, read-only): origin (row0, col0) from
inputs/wm_origins.csv.gz (TASK-007 stage 5).
  control : the archived (wrapping) cut, through matplotlib imsave, must equal the archived RGBA tile (all 6 241).
  corrected: the clipped cut (water_mixed_tiles.stretch_clip), same writer, same name -> banks/water_fixed/.
Check S1-W: every changed channel value is a wrapped one (raw > max or raw < min); tiles with >= 1 changed pixel = 1 180
expected. Outputs results/S1_water.json, results/S1_water_per_tile.csv.gz. Exit 6 = STOP."""
import json
import os
import sys

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.windows import Window

import grid_lib as gl
import water_mixed_tiles as wm

# Repository edit: the archived bank as extracted by a1_banks.py (was the lab path of the first-revision run).
ARCH = "banks/water_mixed"
OUT = "banks/water_fixed"
EXPECTED_CHANGED_TILES = 1180


def main():
    O = pd.read_csv("inputs/wm_origins.csv.gz")
    names = sorted(n for n in os.listdir(ARCH) if not n.startswith("._"))
    assert len(names) == 6241 and sorted(O["name"]) == names
    os.makedirs(OUT, exist_ok=True)
    rows, ctrl_bad, outside = [], [], 0
    lo = np.array([s[0] for s in wm.STRETCH]); hi = np.array([s[1] for s in wm.STRETCH])
    with rasterio.open(gl.RASTERS["P001"]) as ds:
        for n, r0, c0 in zip(O["name"], O["row0"], O["col0"]):
            r0, c0 = int(r0), int(c0)
            raw = np.dstack([ds.read(b, window=Window(c0, r0, 112, 112)) for b in wm.BANDS])
            arch = np.asarray(Image.open(os.path.join(ARCH, n)))
            old, _, nod_o = wm.cut_window(ds, r0, c0, stretch=wm.stretch_wrap)
            if not np.array_equal(wm.png_rgba(old), arch):
                ctrl_bad.append(n)
            new, _, nod = wm.cut_window(ds, r0, c0)
            p = os.path.join(OUT, n)
            wm.matplotlib.image.imsave(p, new)
            back = np.asarray(Image.open(p))
            assert back.shape == arch.shape == (112, 112, 4) and (back[..., :3] == new).all() and (back[..., 3] == 255).all()
            wrapped = (raw > hi) | (raw < lo)
            changed = back[..., :3] != arch[..., :3]
            n_out = int((changed & ~wrapped).sum())
            outside += n_out
            rows.append(dict(name=n, row0=r0, col0=c0, nodata=nod or nod_o, n_wrapped_values=int(wrapped.sum()),
                             n_wrapped_pixels=int(wrapped.any(2).sum()), n_wrapped_below_min=int((raw < lo).sum()),
                             n_changed_values=int(changed.sum()), n_changed_pixels=int(changed.any(2).sum()),
                             n_changed_outside_wrapped=n_out, n_wrapped_unchanged=int((wrapped & ~changed).sum())))
    D = pd.DataFrame(rows)
    D.to_csv("results/S1_water_per_tile.csv.gz", index=False)
    n_ch = int((D.n_changed_pixels > 0).sum())
    res = dict(n_tiles=len(D), control_identical=len(D) - len(ctrl_bad), control_mismatch=ctrl_bad[:20],
               n_tiles_with_wrapped=int((D.n_wrapped_values > 0).sum()), n_tiles_changed=n_ch,
               expected_tiles_changed=EXPECTED_CHANGED_TILES, n_changed_values_outside_wrapped=outside,
               n_wrapped_values_total=int(D.n_wrapped_values.sum()), n_wrapped_below_min_total=int(D.n_wrapped_below_min.sum()),
               n_wrapped_values_unchanged=int(D.n_wrapped_unchanged.sum()),
               changed_pixels_per_changed_tile_median=float(D.n_changed_pixels[D.n_changed_pixels > 0].median()),
               changed_pixels_per_changed_tile_max=int(D.n_changed_pixels.max()), any_nodata=bool(D.nodata.any()),
               listing_identical=sorted(os.listdir(OUT)) == names)
    res["PASS"] = bool(not ctrl_bad and outside == 0 and n_ch == EXPECTED_CHANGED_TILES and res["listing_identical"])
    json.dump(res, open("results/S1_water.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["PASS"] else 6)


if __name__ == "__main__":
    main()
