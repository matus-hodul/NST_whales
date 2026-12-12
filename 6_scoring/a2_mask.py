"""A2-0 mask (task record §6 DEC-006 -> Part A2; RUN_LOG §7.1). envs/sdb, CPU.
Every water_mixed tile lies in a window containing its brightest-pixel location (anchor, results/A2_water_mixed_trace.csv.gz
P001_x/P001_y), so its footprint is inside the 223 x 223 px square centred on the anchor pixel. That square grown by
84 px (one stride) on every side = half-side (111.5 + 84) px. Every test window (P001 and P003, ground coordinates)
whose 112-px true footprint intersects it with positive area is excluded from A2 scoring.
Outputs: results/A2_mask_windows.csv, results/A2_mask_summary.json. STOP (exit 3) if a whale window is masked."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EPS = 1e-6           # metres; positive-area strictness as grid_lib.overlap_pairs
HALF_PX = 111.5 + 84  # half-side of the grown square in pixels (223 px square + one 84-px stride per side)


def square_hits(ax, ay, xc, yc, w, h, half, eps=EPS):
    """Pairs (anchor i, window j) whose axis-aligned boxes overlap with positive area (> eps on both axes).
    Anchor box: centre (ax, ay), half-side `half`. Window box: centre (xc, yc), size (w, h).
    Returns (pairs[int64 (n,2)], n_touching) where n_touching counts pairs with overlap within [-eps, eps] on an axis
    and >= -eps on the other (edge or corner contact, not excluded)."""
    ax, ay, xc, yc, w, h = (np.asarray(v, float) for v in (ax, ay, xc, yc, w, h))
    r = half + float(max(w.max(), h.max())) / 2 + 1.0
    tree = cKDTree(np.c_[xc, yc])
    lists = tree.query_ball_point(np.c_[ax, ay], r, p=np.inf)
    i = np.repeat(np.arange(len(ax)), [len(l) for l in lists])
    j = np.fromiter((k for l in lists for k in l), dtype=np.int64, count=len(i))
    ox = half + w[j] / 2 - np.abs(ax[i] - xc[j])
    oy = half + h[j] / 2 - np.abs(ay[i] - yc[j])
    hit = (ox > eps) & (oy > eps)
    touch = (~hit) & (ox >= -eps) & (oy >= -eps) & ((np.abs(ox) <= eps) | (np.abs(oy) <= eps))
    return np.c_[i[hit], j[hit]].astype(np.int64), int(touch.sum())


def main():
    sys.path.insert(0, "inputs/T2")
    import rasterio
    import grid_lib as gl
    import score_windows as sw

    T = pd.read_csv("results/A2_water_mixed_trace.csv.gz")
    assert len(T) == 6241 and T["parsed"].all() and T["P001_inside"].all() and T["P001_on_pixel_centre"].all()
    assert np.allclose(T["P001_x"], T["P003_x"], rtol=0, atol=1e-6) and np.allclose(T["P001_y"], T["P003_y"], rtol=0, atol=1e-6)
    crs = {k: str(rasterio.open(p).crs) for k, p in gl.RASTERS.items()}
    assert crs["P001"] == crs["P003"], crs
    G = sw.window_units()
    side = np.r_[G["w"].to_numpy(), G["h"].to_numpy()]
    assert np.allclose(side, 33.6, rtol=0, atol=1e-6)
    p = 33.6 / 112
    half = HALF_PX * p
    T = T.sort_values("name", kind="stable").reset_index(drop=True)      # reason tile = first name in sorted order
    pairs, n_touch = square_hits(T["P001_x"], T["P001_y"], G["xc"], G["yc"], G["w"], G["h"], half)
    P = pd.DataFrame(dict(tile=T["name"].to_numpy()[pairs[:, 0]], j=pairs[:, 1]))
    agg = P.groupby("j").agg(reason_tile=("tile", "first"), n_reason_tiles=("tile", "size")).reset_index()
    M = G.iloc[agg["j"]][["wid", "raster", "row_off", "col_off", "xc", "yc"]].reset_index(drop=True)
    M = M.rename(columns={"wid": "window"})
    M["reason_tile"], M["n_reason_tiles"] = agg["reason_tile"].to_numpy(), agg["n_reason_tiles"].to_numpy()
    M.to_csv("results/A2_mask_windows.csv", index=False)

    # whale windows (label -> window table of A5, pixel identity)
    L = pd.read_csv("results/A5_label_to_window.csv")
    wwin = set(L["window"].dropna())
    masked_whale = sorted(wwin & set(M["window"]))
    # 1-km blocks of the A5 grid (metrics_lib.build_scene: floor((e - e0)/1000) on window centres)
    from score_lib import ml
    e0, n0 = G["xc"].min(), G["yc"].min()
    bi = np.floor((G["xc"] - e0) / ml.BLOCK_M).astype(int)
    bj = np.floor((G["yc"] - n0) / ml.BLOCK_M).astype(int)
    blk = bi.astype(str) + "_" + bj.astype(str)
    is_m = G["wid"].isin(set(M["window"]))
    per_blk = pd.DataFrame(dict(blk=blk, m=is_m)).groupby("blk")["m"].agg(["sum", "size"])
    keep = G.loc[~is_m]
    s = dict(n_water_mixed_tiles=len(T), pixel_size_m=p, square_half_side_m=half, square_half_side_px=HALF_PX,
             eps_m=EPS, n_windows_total=len(G), n_windows_masked=int(is_m.sum()),
             n_windows_masked_by_raster=M["raster"].value_counts().to_dict(),
             n_windows_kept=int((~is_m).sum()), n_touching_pairs_not_masked=n_touch,
             n_tiles_masking_any_window=int(P["tile"].nunique()),
             n_blocks_A5=int(len(per_blk)), n_blocks_with_masked_windows=int((per_blk["sum"] > 0).sum()),
             n_blocks_fully_masked=int((per_blk["sum"] == per_blk["size"]).sum()),
             block_origin_unchanged=bool(keep["xc"].min() == e0 and keep["yc"].min() == n0),
             n_whale_windows=len(wwin), whale_windows_masked=masked_whale, crs=crs,
             masked_window_reason_count_max=int(M["n_reason_tiles"].max()))
    json.dump(s, open("results/A2_mask_summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in s.items() if k != "crs"}, default=str))
    if masked_whale:
        print("STOP: whale windows masked", masked_whale)
        sys.exit(3)


if __name__ == "__main__":
    main()
