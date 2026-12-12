"""Step G2 (part 2): match tile names to regenerated windows by coordinate; gate; assign ambiguous groups.
Inputs: cache/scores.npz (names), cache/G2_windows_<raster>_*.npz. Outputs: results/G2_match_report.json,
results/G2_unmatched_groups.csv, results/G2_window_table.csv.gz, cache/footprints.npz."""
import glob
import json

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

import grid_lib as gl

TOL = 1e-9
GATE = 0.999
z = np.load("cache/scores.npz", allow_pickle=True)
image, nlat, nlon = z["image"], z["lat"], z["lon"]
N = len(image)

# ---------------------------------------------------------------- windows (kept) of both rasters
W = []
for key in gl.RASTERS:
    files = sorted(glob.glob(f"cache/G2_windows_{key}_*.npz"))
    assert len(files) == 1, files                       # single full-raster run per raster
    d = np.load(files[0])
    k = d["kept"]
    with rasterio.open(gl.RASTERS[key]) as ds:
        xmin, xmax, ymin, ymax = gl.footprint(ds, d["row_off"][k], d["col_off"][k])
        # ref pixel centre in raster CRS (for the containment QC)
        px, py = rasterio.transform.xy(ds.transform, d["row_off"][k] + d["bi"][k], d["col_off"][k] + d["bj"][k])
    W.append(pd.DataFrame(dict(raster=key, row_off=d["row_off"][k], col_off=d["col_off"][k], bi=d["bi"][k],
                               bj=d["bj"][k], ref_lat=d["lat"][k], ref_lon=d["lon"][k], xmin=xmin, xmax=xmax,
                               ymin=ymin, ymax=ymax, ref_x=np.asarray(px), ref_y=np.asarray(py))))
W = pd.concat(W, ignore_index=True)
W = W.sort_values(["raster", "row_off", "col_off"], kind="stable").reset_index(drop=True)
assert np.all((W.ref_x > W.xmin) & (W.ref_x < W.xmax) & (W.ref_y > W.ymin) & (W.ref_y < W.ymax))

# ---------------------------------------------------------------- name groups (exact coordinate)
G, ginv, gk = np.unique(np.c_[nlat, nlon], axis=0, return_inverse=True, return_counts=True)
ginv = ginv.ravel()
tree = cKDTree(G)
dist, nn = tree.query(np.c_[W.ref_lat, W.ref_lon], k=2, p=np.inf, distance_upper_bound=TOL)
w_group = np.where(np.isfinite(dist[:, 0]), nn[:, 0], -1)
n_double = int(np.isfinite(dist[:, 1]).sum())
gm = np.bincount(w_group[w_group >= 0], minlength=len(G))
ok_group = gm == gk
strict_matched = int(gk[ok_group].sum())
minkm = int(np.minimum(gk, gm).sum())
rep = dict(n_names=N, n_name_groups=len(G), n_windows_kept=len(W),
           windows_by_raster=W.raster.value_counts().to_dict(), n_windows_no_name=int((w_group < 0).sum()),
           n_windows_two_groups=n_double, n_groups_m_ne_k=int((~ok_group).sum()),
           names_matched_strict=strict_matched, names_matched_strict_rate=strict_matched / N,
           names_matched_min_k_m=minkm, gate_threshold=GATE, gate_pass=bool(strict_matched / N >= GATE),
           group_size_hist={int(a): int(b) for a, b in zip(*np.unique(gk, return_counts=True))})
bad = np.flatnonzero(~ok_group)
ub = []
for g in bad:
    names = image[ginv == g]
    ws = W.index[w_group == g]
    ub.append(dict(group=int(g), lat=G[g, 0], lon=G[g, 1], k_names=int(gk[g]), m_windows=int(gm[g]),
                   names=";".join(sorted(names)),
                   windows=";".join(f"{W.raster[i]}:{W.row_off[i]}:{W.col_off[i]}" for i in ws)))
pd.DataFrame(ub).to_csv("results/G2_unmatched_groups.csv", index=False)
nw = W[w_group < 0]
nw.to_csv("results/G2_windows_without_name.csv", index=False)
print(json.dumps(rep, indent=1))
json.dump(rep, open("results/G2_match_report.json", "w"), indent=1, default=str)
if not rep["gate_pass"]:
    raise SystemExit("G2 GATE FAILED: stop; apply fallback (c) and escalate")

# ---------------------------------------------------------------- assignment (primary + reversed)
assign = {}
for order in ("primary", "reversed"):
    win_of_name = np.full(N, -1, np.int64)
    # windows grouped: W is sorted by (raster,row_off,col_off) so window indices ascending = sorted order
    wsort = np.argsort(w_group, kind="stable")
    wg = w_group[wsort]
    nsort = np.lexsort((image, ginv))                                   # by group, then name ascending
    if order == "reversed":
        # names descending within group: sort by group asc, name desc
        rank_name = pd.Series(image).rank(method="first").to_numpy()
        nsort = np.lexsort((-rank_name, ginv))
    ng = ginv[nsort]
    okn = ok_group[ng]
    okw = (wg >= 0) & ok_group[np.clip(wg, 0, None)]
    # for ok groups, the ordered name list and ordered window list have equal lengths per group
    names_ok, wins_ok = nsort[okn], wsort[okw]
    assert np.array_equal(ginv[names_ok], w_group[wins_ok])
    win_of_name[names_ok] = wins_ok
    assign[order] = win_of_name

n_unmatched = int((assign["primary"] < 0).sum())
rep["n_names_unassigned"] = n_unmatched
rep["n_names_ambiguous_k_ge_2"] = int(gk[ok_group & (gk >= 2)].sum())
rep["n_names_assignment_differs_reversed"] = int(np.sum(assign["primary"] != assign["reversed"]))

# ---------------------------------------------------------------- footprint arrays aligned with `image`
def fp_arrays(win_of_name):
    xc = np.full(N, np.nan); yc = np.full(N, np.nan); w = np.full(N, np.nan); h = np.full(N, np.nan)
    src = np.full(N, "", dtype=object)
    m = win_of_name >= 0
    ww = W.iloc[win_of_name[m]]
    xc[m] = ((ww.xmin + ww.xmax) / 2).to_numpy(); yc[m] = ((ww.ymin + ww.ymax) / 2).to_numpy()
    w[m] = (ww.xmax - ww.xmin).to_numpy(); h[m] = (ww.ymax - ww.ymin).to_numpy()
    src[m] = ww.raster.to_numpy()
    if (~m).any():   # declared L1 placeholder: 33.6 m square centred on the name coordinate
        e, n = z["e"][~m], z["n"][~m]
        xc[~m], yc[~m], w[~m], h[~m], src[~m] = e, n, 33.6, 33.6, "placeholder"
    return xc, yc, w, h, src


out = {}
for order, won in assign.items():
    xc, yc, w, h, src = fp_arrays(won)
    out.update({f"{order}_xc": xc, f"{order}_yc": yc, f"{order}_w": w, f"{order}_h": h,
                f"{order}_src": src.astype(str), f"{order}_win": won})
np.savez_compressed("cache/footprints.npz", image=image, **out)
rep["footprint_size_m"] = dict(w_min=float(np.nanmin(out["primary_w"])), w_max=float(np.nanmax(out["primary_w"])),
                               h_min=float(np.nanmin(out["primary_h"])), h_max=float(np.nanmax(out["primary_h"])))
# QC: true centre vs name coordinate offset (UTM, name coordinate projected as in TASK-001)
dx = z["e"] - out["primary_xc"]; dy = z["n"] - out["primary_yc"]
rep["name_to_true_centre_offset_m"] = dict(max_abs_dx=float(np.nanmax(np.abs(dx))),
                                          max_abs_dy=float(np.nanmax(np.abs(dy))),
                                          median_dist=float(np.nanmedian(np.hypot(dx, dy))))
# window table (results): every kept window with its assigned name(s)
W["name_primary"] = ""; W["name_reversed"] = ""
for order in ("primary", "reversed"):
    won = assign[order]; m = won >= 0
    W.loc[won[m], f"name_{order}"] = image[m]
W.drop(columns=["ref_x", "ref_y"]).to_csv("results/G2_window_table.csv.gz", index=False)
json.dump(rep, open("results/G2_match_report.json", "w"), indent=1, default=str)
print(json.dumps({k: rep[k] for k in ("n_names_unassigned", "n_names_ambiguous_k_ge_2",
                                      "n_names_assignment_differs_reversed", "footprint_size_m",
                                      "name_to_true_centre_offset_m")}, indent=1))
