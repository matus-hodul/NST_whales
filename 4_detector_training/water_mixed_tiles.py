"""Non-whale training tiles `water_mixed` (Section 2.4.1): 112 x 112 tiles cut from the 24 April 2021 WorldView-3
strip P001 at places without whales.

Re-created for the revision; verified against archived outputs: all 6 241 archived water_mixed tiles are re-cut
pixel-identical (RGBA) from P001 by `verify` with the original (wrapping) stretch. The choice of the areas that were tiled is not documented and is not
re-created (see README, "Known gaps").

Method (the original tiling code `tile_run.py::generateTileWV`, with its "Original teal stretch" constants):
- bands (5, 3, 2) of the 8-band pan-sharpened strip = red, green, blue;
- min-max stretch (red 53-237, green 96-223, blue 111-239). The original code did not clip (`stretch_wrap`): values
  above 255 wrap around when cast to uint8 (as NumPy's C cast does on x86), and `band - min` wraps in uint16 for values
  below the minimum. The revised results use `stretch_clip` (TASK-008 S1): values clipped to [0, 255], no wrap;
- windows on a 84-px step (112 x 0.75) from the origin of the tiled area; a window is kept if it is complete and
  band 5 has no 0 (no-data);
- written with `matplotlib.image.imsave` as RGBA PNG; name = str((lat, lon)) + 4 random hex characters + '.png',
  where (lat, lon) is the centre of the brightest stretched red pixel (EPSG:4326, pyproj without always_xy).
  An older naming (232 archived tiles) used the window centre pixel (row + 56, col + 56) and no hex suffix.

Usage (run from the training working directory; paths from NST_WHALES_PATHS, key test_raster_P001):
  python water_mixed_tiles.py cut --window ROW COL HEIGHT WIDTH [--out tiles_water] [--naming brightest|centre]
                                  [--stretch clip|wrap]
      tiles one rectangular pixel window of P001, as the original code tiled a clip of the strip
      (default --stretch clip, the corrected stretch).
  python water_mixed_tiles.py verify --archived banks/water_mixed [--stretch wrap|clip]
      locates every archived tile from its name, re-cuts it and compares pixels (default --stretch wrap, the stretch of
      the archived tiles). The --stretch options are a repository edit; the revised bank is written by s1_water.py.
      Output: results/water_mixed_verify.json (counts) and results/water_mixed_verify.csv.gz (per file).
"""
import argparse
import io
import json
import os
import re
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.image  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from PIL import Image  # noqa: E402
from pyproj import Transformer  # noqa: E402
from rasterio.windows import Window  # noqa: E402

# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json).
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
RASTER = _P.get("test_raster_P001", "<TEST_RASTER_P001>")

WINDOW_SIZE = 112
STEP = int(WINDOW_SIZE * 0.75)                    # 84
BANDS = (5, 3, 2)                                 # red, green, blue
STRETCH = ((53, 237), (96, 223), (111, 239))      # "Original teal stretch"
NAME_RE = re.compile(r"^\(\s*([-0-9.eE+]+)\s*,\s*([-0-9.eE+]+)\s*\)([0-9a-f]{4})?\.png$")


def stretch_wrap(band, mn, mx):
    """generateTileWV's stretch: ((band - min) / (max - min)) * 255, then .astype(np.uint8) with no clipping.
    `band - min` wraps in uint16; the float -> uint8 cast keeps the low 8 bits of the truncated value (x86 C cast).
    Written out explicitly so the result does not depend on the platform."""
    b = np.asarray(band, dtype=np.uint16) - np.uint16(mn)          # uint16 wrap-around, as in the original
    out = (b / (mx - mn)) * 255
    return (np.floor(out).astype(np.int64) % 256).astype(np.uint8)


def stretch_clip(band, mn, mx):
    """TASK-008 S1 (DEC-008): the same stretch in signed floating point, clipped to [0, 255] before the uint8 cast
    (no wrap at either end). Identical to stretch_wrap for every raw value in [min, max]."""
    out = ((np.asarray(band, dtype=np.float64) - mn) / (mx - mn)) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


STRETCHES = {"clip": stretch_clip, "wrap": stretch_wrap}   # repository edit: selectable in cut/verify (see below)


def cut_window(ds, row_off, col_off, stretch=stretch_clip):
    """Returns (tile uint8 HxWx3, red uint8, nodata_check) for one window, as generateTileWV.
    TASK-008: corrected stretch by default; stretch=stretch_wrap reproduces the archived tiles (control)."""
    w = Window(col_off, row_off, WINDOW_SIZE, WINDOW_SIZE)
    raw = [ds.read(b, window=w) for b in BANDS]
    nodata = bool((raw[0] == 0).any())
    ch = [stretch(r, *s) for r, s in zip(raw, STRETCH)]
    return np.dstack(ch), ch[0], nodata


def brightest(red):
    return np.unravel_index(red.argmax(), red.shape)


def name_for(ds, tr, row_off, col_off, red, naming):
    if naming == "brightest":
        bi, bj = brightest(red)
    else:                                        # older naming: window centre pixel
        bi, bj = WINDOW_SIZE // 2, WINDOW_SIZE // 2
    x, y = rasterio.transform.xy(ds.transform, row_off + bi, col_off + bj)
    coords = tr.transform(x, y)
    suffix = str(uuid.uuid4())[:4] if naming == "brightest" else ""
    return str(coords) + suffix + ".png"


def png_rgba(tile):
    """Bytes as written by matplotlib.image.imsave, decoded again (RGBA uint8)."""
    b = io.BytesIO()
    matplotlib.image.imsave(b, tile, format="png")
    return np.asarray(Image.open(io.BytesIO(b.getvalue())))


def cmd_cut(a):
    os.makedirs(a.out, exist_ok=True)
    r0, c0, h, w = a.window
    stretch = STRETCHES[getattr(a, "stretch", "clip")]
    n_kept = n_skipped = 0
    with rasterio.open(RASTER) as ds:
        tr = Transformer.from_crs(int(str(ds.crs)[5:]), 4326)
        for y in range(0, h, STEP):                # loop over the clip, as the original np.ndindex / % 84 loop
            for x in range(0, w, STEP):
                if y + WINDOW_SIZE > h or x + WINDOW_SIZE > w:
                    n_skipped += 1                 # edge window: smaller than 112 x 112 in the clip, not saved
                    continue
                tile, red, nodata = cut_window(ds, r0 + y, c0 + x, stretch=stretch)
                if nodata:
                    n_skipped += 1
                    continue
                matplotlib.image.imsave(os.path.join(a.out, name_for(ds, tr, r0 + y, c0 + x, red, a.naming)), tile)
                n_kept += 1
    print(json.dumps(dict(kept=n_kept, skipped=n_skipped)))


def cmd_verify(a):
    import pandas as pd
    names = sorted(n for n in os.listdir(a.archived) if n.endswith(".png"))
    stretch = STRETCHES[getattr(a, "stretch", "wrap")]
    rows = []
    with rasterio.open(RASTER) as ds:
        crs = int(str(ds.crs)[5:])
        inv = Transformer.from_crs(4326, crs)    # inverse of the original Transformer(crs, 4326)
        tr = Transformer.from_crs(crs, 4326)
        for n in names:
            m = NAME_RE.match(n)
            rec = dict(name=n, parsed=m is not None)
            if m is None:
                rows.append(rec)
                continue
            arch = np.asarray(Image.open(os.path.join(a.archived, n)))
            x, y = inv.transform(float(m.group(1)), float(m.group(2)))
            cf, rf = ~ds.transform * (x, y)
            col, row = int(round(cf - 0.5)), int(round(rf - 0.5))
            naming = "brightest" if m.group(3) else "centre"
            if naming == "brightest":
                bi, bj = brightest(arch[:, :, 0])
            else:
                bi, bj = WINDOW_SIZE // 2, WINDOW_SIZE // 2
            r0, c0 = row - int(bi), col - int(bj)
            tile, red, nodata = cut_window(ds, r0, c0, stretch=stretch)
            ours = png_rgba(tile)
            same = ours.shape == arch.shape and bool((ours == arch).all())
            d = np.abs(ours.astype(int) - arch.astype(int)) if ours.shape == arch.shape else None
            # does the re-created name give the same coordinate text?
            x2, y2 = rasterio.transform.xy(ds.transform, r0 + (brightest(red)[0] if naming == "brightest" else 56),
                                           c0 + (brightest(red)[1] if naming == "brightest" else 56))
            prefix = str(tr.transform(x2, y2))
            rec.update(naming=naming, row_off=r0, col_off=c0, step_phase_row=r0 % STEP, step_phase_col=c0 % STEP,
                       identical=same, max_abs=int(d.max()) if d is not None else -1, nodata=nodata,
                       name_prefix_identical=n.startswith(prefix))
            rows.append(rec)
    D = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    D.to_csv("results/water_mixed_verify.csv.gz", index=False)
    out = dict(files=len(D), names_parsed=int(D["parsed"].sum()),
               naming_counts=D["naming"].value_counts().to_dict(),
               identical=int(D["identical"].sum()), not_identical=int((~D["identical"].astype(bool)).sum()),
               max_abs=int(D["max_abs"].max()), with_nodata=int(D["nodata"].sum()),
               name_prefix_identical=int(D["name_prefix_identical"].sum()),
               duplicate_windows=int(D.duplicated(["row_off", "col_off"]).sum()),
               step_phases=int(D.groupby(["step_phase_row", "step_phase_col"]).ngroups))
    json.dump(out, open("results/water_mixed_verify.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cut")
    c.add_argument("--window", type=int, nargs=4, required=True, metavar=("ROW", "COL", "HEIGHT", "WIDTH"))
    c.add_argument("--out", default="tiles_water")
    c.add_argument("--naming", choices=("brightest", "centre"), default="brightest")
    c.add_argument("--stretch", choices=tuple(STRETCHES), default="clip")
    v = sp.add_parser("verify")
    v.add_argument("--archived", default="banks/water_mixed")
    v.add_argument("--stretch", choices=tuple(STRETCHES), default="wrap")
    a = ap.parse_args()
    cmd_cut(a) if a.cmd == "cut" else cmd_verify(a)
