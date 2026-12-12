"""TASK-004 Part B1 (RUN_LOG §9.1): CycleGAN domains. envs/sdb, CPU. Never the test scene (P001/P003, 2021-04-24).
Domain A: banks/aerial_downsample (8 748 images, 112x112). Domain B: banks/satellite (633 Whales-from-Space chips,
native size; random 112 crops + dihedral transforms are drawn in training) + 633 open-water tiles from the Gulf of St
Lawrence WV3 order 014394275030_01 (2021-09-27), pansharpened by GDAL weighted Brovey (cubic, weights 0.2 on MS bands
2-6) to the PAN grid (0.30 m = test-scene pixel size), bands 5,3,2 -> R,G,B, stretched with the coded WorldView-3
constants R 53/237, G 96/223, B 111/239 (stretch (b), RM L1 2026-12-06; verbatim tiling.py formula). The earlier Gulf
tile min-max stretch (a) is recorded only (results/B1_domainB_stretchA.json). Outputs: cache/B1_domainA.npz, cache/B1_domainB.npz
(git-ignored, LICENSED), results/B1_water_tiles.csv, results/B1_domainB.json."""
import hashlib
import json
import os

import numpy as np
import rasterio
from osgeo import gdal
from PIL import Image
from rasterio.warp import transform as warp_transform

gdal.UseExceptions()
# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic unchanged.
# The value is the WorldView-3 order folder 014394275030_01 and must end with "/".
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
D = _P.get("gulf_of_st_lawrence_order_dir", "<GULF_OF_ST_LAWRENCE_ORDER_DIR>/")
PAN = D + "014394275030_01_P001_PAN/21SEP27151226-P2AS-014394275030_01_P001.TIF"
MUL = D + "014394275030_01_P001_MUL/21SEP27151226-M2AS-014394275030_01_P001.TIF"
IMD = D + "014394275030_01_P001_PAN/21SEP27151226-P2AS-014394275030_01_P001.IMD"
SURVEY = D + "survey.txt"
S, F, R = 112, 4, 2                     # tile size (PAN px), PAN/MS ratio, MS margin for the cubic kernel
N_WATER = 633
SEED = 20261206
WEIGHTS = [0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0]   # MS bands 1..8: blue, green, yellow, red, red-edge
OUT_BANDS = (5, 3, 2)                   # R, G, B as the test tiles (TASK-003 tile_lib.BANDS)
TEST_CONSTANTS = dict(R=[53, 237], G=[96, 223], B=[111, 239])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def listing(path):
    return sorted(n for n in os.listdir(path) if not n.startswith("._"))


def decode_rgb(p):
    with Image.open(p) as im:
        im.load()
        return np.asarray(im.convert("RGB") if im.mode != "RGB" else im, dtype=np.uint8)


def stretch_coded(band, lo, hi):
    """Verbatim tiling.py stretch (TASK-003 tile_lib.stretch) + .astype(uint8). `band` uint16: band - lo wraps for
    band < lo (-> clipped to 255), exactly as the test tiles were rendered."""
    assert band.dtype == np.uint16
    output = ((band - lo) / (hi - lo)) * 255
    output[output > 255] = 255
    return output.astype(np.uint8)


def pansharpen_vrt():
    spec = "".join(f'<SpectralBand{(chr(32) + "dstBand=" + chr(34) + str(OUT_BANDS.index(b) + 1) + chr(34)) if b in OUT_BANDS else ""}>'
                   f"<SourceFilename>{MUL}</SourceFilename><SourceBand>{b}</SourceBand></SpectralBand>"
                   for b in range(1, 9) if WEIGHTS[b - 1] > 0 or b in OUT_BANDS)
    w = ",".join(str(WEIGHTS[b - 1]) for b in range(1, 9) if WEIGHTS[b - 1] > 0 or b in OUT_BANDS)
    xml = ('<VRTDataset subClass="VRTPansharpenedDataset"><PansharpeningOptions>'
           f"<Algorithm>WeightedBrovey</Algorithm><AlgorithmOptions><Weights>{w}</Weights></AlgorithmOptions>"
           "<Resampling>Cubic</Resampling>"
           f"<PanchroBand><SourceFilename>{PAN}</SourceFilename><SourceBand>1</SourceBand></PanchroBand>"
           f"{spec}</PansharpeningOptions></VRTDataset>")
    return gdal.Open(xml), xml


def main():
    for p in (PAN, MUL):
        assert "014394275030" in p and "21SEP27" in p and "Gulf_of_St_Lawrence" in p
    imd = open(IMD).read()
    first_line = [l for l in imd.splitlines() if "firstLineTime" in l][0].strip()
    assert "2021-09-27" in first_line, first_line
    rec = dict(pan=PAN, mul=MUL, pan_sha256=None, imd_firstLineTime=first_line, gdal=gdal.__version__)

    # ---- MS in memory (8 x 8335 x 8333 uint16)
    with rasterio.open(MUL) as m, rasterio.open(PAN) as p:
        assert m.crs == p.crs and m.transform.c == p.transform.c and m.transform.f == p.transform.f
        assert abs(p.transform.a - 0.3) < 1e-9 and abs(m.transform.a - 1.2) < 1e-9
        ms = m.read()
        pt, crs, (PH, PW) = p.transform, m.crs, (p.height, p.width)
    dec = ms[:, ::8, ::8]
    T = float(np.percentile(dec[6][(dec > 0).all(0)], 95))
    rec["nir1_threshold_P95_dec8"] = T
    nir_ok = ms[6] <= T
    pos_ok = (ms > 0).all(0)
    ok = nir_ok & pos_ok
    del ms

    # ---- candidate cells (outer ring excluded), open-water test on MS cell + margin
    nr, nc = PH // S, PW // S
    eligible, n_cand, n_water = [], 0, 0
    lat, lon = zip(*[(float(a), float(b)) for a, b, *_ in (l.split(",") for l in open(SURVEY).read().splitlines() if l.strip())])
    se, sn = warp_transform("EPSG:4326", crs, list(lon), list(lat))
    se, sn = np.array(se), np.array(sn)
    n_near = 0
    for r in range(1, nr - 1):
        for c in range(1, nc - 1):
            n_cand += 1
            mr, mc = r * S // F, c * S // F
            if not ok[mr - R: mr + S // F + R, mc - R: mc + S // F + R].all():
                continue
            n_water += 1
            e = pt.c + (c * S + S / 2) * pt.a
            n = pt.f + (r * S + S / 2) * pt.e
            if (np.hypot(se - e, sn - n) < 1000.0).any():
                n_near += 1
                continue
            eligible.append((r, c, e, n))
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(eligible), N_WATER, replace=False))
    cells = [eligible[i] for i in pick]
    rec.update(n_candidate_cells=n_cand, n_open_water_cells=n_water, n_excluded_near_survey=n_near,
               n_eligible=len(eligible), n_drawn=N_WATER, draw_seed=SEED, survey_points=len(se))

    # ---- pansharpen the drawn tiles
    ds, xml = pansharpen_vrt()
    rec["vrt_xml"] = xml
    assert ds.RasterXSize == PW and ds.RasterYSize == PH and ds.RasterCount == 3
    raw = np.zeros((N_WATER, S, S, 3), np.uint16)
    for i, (r, c, e, n) in enumerate(cells):
        raw[i] = np.moveaxis(ds.ReadAsArray(c * S, r * S, S, S), 0, -1)
    assert (raw > 0).all()
    mins, maxs = raw.reshape(-1, 3).min(0).astype(int), raw.reshape(-1, 3).max(0).astype(int)
    water = np.zeros_like(raw, dtype=np.uint8)
    sat = {}
    for b, k in enumerate("RGB"):            # stretch (b): coded WV3 constants, verbatim tiling.py arithmetic
        lo, hi = TEST_CONSTANTS[k]
        water[..., b] = stretch_coded(raw[..., b], lo, hi)
        sat[k] = dict(share_above_max=float((raw[..., b] > hi).mean()), share_below_min_wrapped=float((raw[..., b] < lo).mean()),
                      share_u8_255=float((water[..., b] == 255).mean()), share_u8_0=float((water[..., b] == 0).mean()))
    rec["stretch_mode"] = "b: coded WorldView-3 constants (task record §6, RM L1 2026-12-06), verbatim tiling.py formula on uint16"
    rec["stretch_constants_used"] = TEST_CONSTANTS
    rec["stretch_saturation"] = sat
    rec["stretch_constants_gulf_minmax_not_used"] = {k: [int(mins[i]), int(maxs[i])] for i, k in enumerate("RGB")}
    rec["stretch_constants_test_scene"] = TEST_CONSTANTS
    rec["raw_percentiles_RGB"] = {k: [float(v) for v in np.percentile(raw[..., i], [0.1, 1, 50, 99, 99.9])]
                                  for i, k in enumerate("RGB")}
    rec["water_u8_mean_std_RGB"] = [[round(float(water[..., b].mean()), 2), round(float(water[..., b].std()), 2)]
                                    for b in range(3)]
    with open("results/B1_water_tiles.csv", "w") as f:
        f.write("i,cell_row,cell_col,pan_row_off,pan_col_off,centre_E,centre_N,nir1_max_ms\n")
        for i, (r, c, e, n) in enumerate(cells):
            f.write(f"{i},{r},{c},{r * S},{c * S},{e:.2f},{n:.2f},{T}\n")

    # ---- chips (domain B) and domain A
    cn = listing("banks/satellite")
    chips_l = [decode_rgb(os.path.join("banks/satellite", n)) for n in cn]
    hw = np.array([a.shape[:2] for a in chips_l])
    assert len(cn) == 633 and (hw >= S).all()
    chips = np.zeros((len(cn), hw[:, 0].max(), hw[:, 1].max(), 3), np.uint8)
    for i, a in enumerate(chips_l):
        chips[i, :a.shape[0], :a.shape[1]] = a
    an = listing("banks/aerial_downsample")
    A = np.stack([decode_rgb(os.path.join("banks/aerial_downsample", n)) for n in an])
    assert A.shape == (8748, S, S, 3), A.shape
    rec.update(n_chips=len(cn), chip_sizes={f"{h}x{w}": int(((hw[:, 0] == h) & (hw[:, 1] == w)).sum())
                                            for h, w in sorted(set(map(tuple, hw)))},
               n_domainA=len(an), n_domainB=len(cn) + N_WATER,
               chips_u8_mean_RGB=[round(float(np.mean([a[..., b].mean() for a in chips_l])), 2) for b in range(3)],
               domainA_u8_mean_RGB=[round(float(A[..., b].mean()), 2) for b in range(3)])
    os.makedirs("cache", exist_ok=True)
    np.savez("cache/B1_domainA.npz", images=A, names=np.array(an))
    np.savez("cache/B1_domainB.npz", chips=chips, chip_hw=hw, chip_names=np.array(cn), water=water,
             water_cells=np.array([(r, c) for r, c, _, _ in cells]))
    rec["sha256"] = {p: sha(p) for p in ("cache/B1_domainA.npz", "cache/B1_domainB.npz")}
    rec["pan_sha256"] = "not computed (2.2 GB; path and IMD date recorded)"
    json.dump(rec, open("results/B1_domainB.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "vrt_xml"}, indent=1))


if __name__ == "__main__":
    main()
