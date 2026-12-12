"""A5 driver (task record §3 A5 + RM notes after REV-002; RUN_LOG §2.2, §6). envs/sdb, CPU.

--mode invariant : TASK-002 name units (TASK-002 cache/scores.npz + footprints.npz, primary order, casefold) through
                   score_lib; must reproduce TASK-002 results/final (stepC headline, stepD intervals and paired
                   differences) exactly. -> results/A5_invariant/
--mode labels    : window units + whale windows by pixel identity only (no scores). -> results/A5_label_to_window.csv,
                   results/A5_units.json
--mode windows   : window units; models = published (TASK-003 preds) and, if present, clean (preds/clean_<key>.npy).
                   -> results/A5_windows/ (stepB-E, as TASK-002), plus clean - published paired differences.
Units: the 332 309 windows of G2_window_table (key raster_row_col), true footprints (xmin..ymax) -> centre, size;
adjacency = positive-area overlap (grid_lib.overlap_pairs); blocks on window centres (metrics_lib.build_scene).
Whale windows: every file of TASK-002's whale-tile folder (metrics_lib.load_whale_tiles: whale IDs, A/B units) is
assigned to the window(s) of its name group (same '(lat, lon)' prefix) whose RGB pixels equal it. A file with no such
window stops the run."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

import score_lib as sl
from score_lib import ml

sys.path.insert(0, "inputs/T2")
import grid_lib as gl  # noqa: E402

T2WS = "../Project_003_TASK-002"
PUB = [("downaerial", "Downsampled aerial"), ("CN15", "Colour normalization"), ("nst30", "NST"),
       ("bas", "Satellite (all)"), ("BASchips_filtered", "Satellite (right whales only)")]
PAIRS_T2 = [("nst30", "CN15"), ("nst30", "downaerial"), ("nst30", "bas"), ("CN15", "downaerial")]


def prefix(name):
    return name.split(")")[0] + ")"


def window_units():
    """Window table in G2 order with the score row (pre224 index) of each window and the window's tile file name."""
    G = pd.read_csv("inputs/T3/G2_window_table.csv.gz")
    G["wid"] = G["raster"] + "_" + G["row_off"].astype(str) + "_" + G["col_off"].astype(str)
    assert G["wid"].is_unique and len(G) == 332309
    idx = pd.read_csv("inputs/T3/T2_pre224_index.csv")
    hz = np.load("cache/tile_rgb_sha256.npz", allow_pickle=True)
    assert (hz["name"] == idx["name"].to_numpy()).all() and (hz["folder"] == idx["folder"].to_numpy()).all()
    idx["sha256"] = hz["sha256"]
    named = idx[idx["folder"] == "tiles"]
    un = idx[idx["folder"] == "tiles_unassigned"]
    by_name = pd.Series(np.arange(len(G)), index=G["name_primary"])
    assert by_name.index.dropna().is_unique
    wrow = np.full(len(idx), -1)
    wrow[named.index] = by_name.loc[named["name"]].to_numpy()
    suf = un["name"].str.extract(r"__(P00\d)_(\d+)_(\d+)\.png$")
    wid_un = suf[0] + "_" + suf[1] + "_" + suf[2]
    wrow[un.index] = pd.Series(np.arange(len(G)), index=G["wid"]).loc[wid_un].to_numpy()
    assert (wrow >= 0).all() and len(np.unique(wrow)) == len(G), "pre224 rows are not a bijection onto windows"
    G["score_row"] = -1
    G.loc[wrow, "score_row"] = np.arange(len(idx))
    G["tile_name"] = idx["name"].to_numpy()[G["score_row"].to_numpy()]
    G["tile_folder"] = idx["folder"].to_numpy()[G["score_row"].to_numpy()]
    G["sha256"] = idx["sha256"].to_numpy()[G["score_row"].to_numpy()]
    G["xc"], G["yc"] = (G["xmin"] + G["xmax"]) / 2, (G["ymin"] + G["ymax"]) / 2
    G["w"], G["h"] = G["xmax"] - G["xmin"], G["ymax"] - G["ymin"]
    G["group"] = G["tile_name"].map(prefix)
    return G


def rgb_sha(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def label_windows(G):
    """Label -> window table by pixel identity, restricted to the file's name group."""
    wt = ml.load_whale_tiles()
    by_sha = G.groupby("sha256").indices
    rows = []
    for _, r in wt.iterrows():
        fname = os.listdir(ml.WHALE_TILES_DIR)[r["listdir_order"]]
        sha = rgb_sha(os.path.join(ml.WHALE_TILES_DIR, fname))
        allm = by_sha.get(sha, np.array([], int))
        ing = [i for i in allm if G["group"].iat[i] == prefix(r["tile_filename"])]
        rec = dict(whale_id=r["whale_id"], unit=r["unit"], file=fname, tile_filename=r["tile_filename"],
                   rgb_sha256=sha, n_pixel_matches_all_windows=len(allm), n_pixel_matches_in_group=len(ing),
                   n_group_windows=int((G["group"] == prefix(r["tile_filename"])).sum()))
        if not ing:
            rows.append(dict(rec, window=None))
        for i in ing:
            tn = G["tile_name"].iat[i]
            rows.append(dict(rec, window=G["wid"].iat[i], window_tile_name=tn, window_score_row=int(G["score_row"].iat[i]),
                             name_equal_exact=tn == r["tile_filename"],
                             name_equal_casefold=tn.lower() == r["tile_filename"].lower(),
                             primary_name_of_window=G["name_primary"].iat[i], reversed_name_of_window=G["name_reversed"].iat[i]))
    L = pd.DataFrame(rows)
    return wt, L


def window_scene(G, L):
    pairs, ndeg = gl.overlap_pairs(G["xc"].to_numpy(), G["yc"].to_numpy(), G["w"].to_numpy(), G["h"].to_numpy())
    wtw = L.dropna(subset=["window"]).rename(columns={"window": "tile_filename_w"})
    wtw = pd.DataFrame(dict(whale_id=wtw["whale_id"], tile_filename=wtw["tile_filename_w"], unit=wtw["unit"]))
    scene = ml.build_scene(G["wid"].to_numpy(), G["xc"].to_numpy(), G["yc"].to_numpy(), wtw, match="strict",
                           pairs=pairs)
    return scene, pairs, ndeg


def run_invariant(reps):
    out = "results/A5_invariant"
    os.makedirs(out, exist_ok=True)
    z = np.load(f"{T2WS}/cache/scores.npz", allow_pickle=True)
    f = np.load(f"{T2WS}/cache/footprints.npz", allow_pickle=True)
    assert np.array_equal(f["image"], z["image"])
    pairs, _ = gl.overlap_pairs(f["primary_xc"], f["primary_yc"], f["primary_w"], f["primary_h"])
    scene = ml.build_scene(z["image"], f["primary_xc"], f["primary_yc"], ml.load_whale_tiles(), match="casefold",
                           pairs=pairs)
    names = dict(PUB)
    Hd, ARR, TH, OCS = sl.step_c(scene, {k: z[k] for k, _ in PUB}, names, out)
    sl.step_d(scene, Hd, ARR, TH, names, PAIRS_T2, out, reps)
    sl.step_e(scene, OCS, names, out)
    res = {}
    for fn in ("stepC_headline.csv", "stepD_intervals.csv", "stepD_paired_differences.csv"):
        a, b = pd.read_csv(f"inputs/T2/{fn}"), pd.read_csv(f"{out}/{fn}")
        res[fn] = bool(a.shape == b.shape and a.equals(b))
        if not res[fn]:
            num = a.select_dtypes("number").columns
            res[fn + "_max_abs_diff"] = float(np.nanmax(np.abs(a[num].to_numpy() - b[num].to_numpy())))
    res["PASS"] = all(v for k, v in res.items() if not k.endswith("diff"))
    json.dump(res, open(f"{out}/invariant_check.json", "w"), indent=1)
    print("invariant", res)
    return res


def run_labels():
    G = window_units()
    wt, L = label_windows(G)
    L.to_csv("results/A5_label_to_window.csv", index=False)
    u = dict(n_windows=len(G), n_label_files=len(wt), n_ids=wt["whale_id"].nunique(), n_units=wt["unit"].nunique(),
             n_files_no_window=int(L["window"].isna().sum()),
             files_no_window=L.loc[L["window"].isna(), "file"].tolist(),
             n_files_multi_window=int((L.groupby("file").size() > 1).sum()),
             n_label_windows=int(L["window"].dropna().nunique()),
             n_files_name_equal_exact=int(L.dropna(subset=["window"]).groupby("file")["name_equal_exact"].any().sum()),
             n_files_name_equal_casefold_only=int((L.dropna(subset=["window"]).groupby("file")["name_equal_casefold"].any()
                                                   & ~L.dropna(subset=["window"]).groupby("file")["name_equal_exact"].any()).sum()),
             n_files_window_differs_from_name=int((~L.dropna(subset=["window"]).groupby("file")["name_equal_casefold"].any()).sum()),
             n_files_pixel_match_outside_group=int((L.drop_duplicates("file")["n_pixel_matches_all_windows"]
                                                    > L.drop_duplicates("file")["n_pixel_matches_in_group"]).sum()))
    json.dump(u, open("results/A5_units.json", "w"), indent=1)
    print("labels", u)
    return G, L, u


def run_windows(reps, require_clean):
    out = "results/A5_windows"
    os.makedirs(out, exist_ok=True)
    G, L, u = run_labels()
    if u["n_files_no_window"]:
        raise SystemExit(f"STOP: whale files without a pixel-identical window: {u['files_no_window']}")
    scene, pairs, ndeg = window_scene(G, L)
    sr = G["score_row"].to_numpy()
    scores, names = {}, {}
    for k, nm in PUB:
        p = np.load(f"preds_published/{k}.npy")
        assert p.shape == (332309, 2) and p.dtype == np.float32
        scores[f"pub_{k}"], names[f"pub_{k}"] = p[sr, 1], f"{nm} (published)"
    have_clean = all(os.path.exists(f"preds/clean_{k}.npy") for k, _ in PUB)
    if require_clean and not have_clean:
        raise SystemExit("clean predictions missing")
    if have_clean:
        for k, nm in PUB:
            p = np.load(f"preds/clean_{k}.npy")
            assert p.shape == (332309, 2) and p.dtype == np.float32
            scores[f"clean_{k}"], names[f"clean_{k}"] = p[sr, 1], f"{nm} (clean)"
    pairs_d = [(f"pub_{a}", f"pub_{b}") for a, b in PAIRS_T2]
    if have_clean:
        pairs_d = [(f"clean_{a}", f"clean_{b}") for a, b in PAIRS_T2] + pairs_d + \
                  [(f"clean_{k}", f"pub_{k}") for k, _ in PUB]                       # last 5: diagnostic, labelled
    log = dict(n_units_windows=len(G), n_pairs=int(len(pairs)), n_degenerate_overlap_pairs=ndeg, n_ids=len(scene.ids),
               n_units=len(scene.units), n_blocks=scene.n_blocks, dropped=scene.dropped, reps=reps, seed=sl.SEED,
               models=list(scores), paired_differences=pairs_d, clean_present=have_clean, **{"labels": u})
    Hd, ARR, TH, OCS = sl.step_c(scene, scores, names, out)
    BT, qc = sl.step_d(scene, Hd, ARR, TH, names, pairs_d, out, reps)
    sl.step_e(scene, OCS, names, out, unit_label="windows")
    np.savez_compressed("cache/A5_bootstrap_replicates.npz", **{f"{k}_{m}": v for k in BT for m, v in BT[k].items()})
    log["qc_bootstrap_unit_weights_absdiff"] = qc
    json.dump(log, open(f"{out}/runinfo.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250)
    print(Hd[["model", "AP", "P_05", "R_05", "F1_05", "n_det_05"]].to_string())


def apply_mask(G, masked_ids):
    """Part A2 (RUN_LOG §7.3): drop masked windows BEFORE adjacency, detections and blocks are formed. The 1-km block
    grid origin (min window centre, metrics_lib.build_scene) must not move; otherwise STOP."""
    m = G["wid"].isin(set(masked_ids))
    Gk = G.loc[~m].reset_index(drop=True)
    if not (Gk["xc"].min() == G["xc"].min() and Gk["yc"].min() == G["yc"].min()):
        raise SystemExit("STOP: masking moves the 1-km block grid origin")
    return Gk, int(m.sum())


def score_set(G, L, scores, names, pairs_d, out, reps, extra_log=None):
    """A5 scoring of `scores` (key -> full-length per-window score in G2 order, already indexed by score_row) on the
    window set G (possibly masked). Identical to run_windows' scoring calls."""
    os.makedirs(out, exist_ok=True)
    scene, pairs, ndeg = window_scene(G, L)
    log = dict(n_units_windows=len(G), n_pairs=int(len(pairs)), n_degenerate_overlap_pairs=ndeg, n_ids=len(scene.ids),
               n_units=len(scene.units), n_blocks=scene.n_blocks, dropped=scene.dropped, reps=reps, seed=sl.SEED,
               models=list(scores), paired_differences=pairs_d, **(extra_log or {}))
    Hd, ARR, TH, OCS = sl.step_c(scene, scores, names, out)
    BT, qc = sl.step_d(scene, Hd, ARR, TH, names, pairs_d, out, reps)
    sl.step_e(scene, OCS, names, out, unit_label="windows")
    log["qc_bootstrap_unit_weights_absdiff"] = qc
    lw = set(L["window"].dropna())
    isw = G["wid"].isin(lw).to_numpy()
    log["share_ge05"] = {k: dict(n_windows=len(s), n_ge05=int((s >= 0.5).sum()), share_ge05=float((s >= 0.5).mean()),
                                 median_all=float(np.median(s)), median_whale_windows=float(np.median(s[isw])))
                         for k, s in scores.items()}
    json.dump(log, open(f"{out}/runinfo.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250)
    print(Hd[["model", "AP", "P_05", "R_05", "F1_05", "n_det_05"]].to_string())
    return Hd


def load_preds(path, G):
    p = np.load(path)
    assert p.shape == (332309, 2) and p.dtype == np.float32 and not np.isnan(p).any(), path
    return p[G["score_row"].to_numpy(), 1]


def run_masked(reps, seed=None):
    """A2-2: R1wm (water_mixed non-whale bank) and published models on the masked scene.
    Part A3 (RUN_LOG §8.1): `seed` = training seed; None = A2-2 unchanged. 1337 = the R1wm files (prefix R1wm_),
    other seeds prefix R1wm_s<seed>_; output results/A3s_windows/s<seed>/. Everything else identical."""
    G, L, u = run_labels()
    if u["n_files_no_window"]:
        raise SystemExit(f"STOP: whale files without a pixel-identical window: {u['files_no_window']}")
    M = pd.read_csv("results/A2_mask_windows.csv")
    if set(M["window"]) & set(L["window"].dropna()):
        raise SystemExit("STOP: a whale window is masked")
    Gk, nm = apply_mask(G, M["window"])
    pre = "R1wm_" if seed in (None, 1337) else f"R1wm_s{seed}_"
    sfx = "" if seed in (None, 1337) else f", seed {seed}"
    out = "results/A2_windows" if seed is None else f"results/A3s_windows/s{seed}"
    scores, names = {}, {}
    for k, nmn in PUB:
        scores[f"{pre}{k}"], names[f"{pre}{k}"] = load_preds(f"preds/{pre}{k}.npy", Gk), f"{nmn} (clean water_mixed, masked{sfx})"
    for k, nmn in PUB:
        scores[f"pub_{k}"], names[f"pub_{k}"] = load_preds(f"preds_published/{k}.npy", Gk), f"{nmn} (published, masked)"
    pairs_d = [(f"{pre}{a}", f"{pre}{b}") for a, b in PAIRS_T2] + [(f"{pre}{k}", f"pub_{k}") for k, _ in PUB]
    extra = dict(n_windows_masked=nm, mask_file="results/A2_mask_windows.csv")
    if seed is not None:
        extra["training_seed"] = seed
    score_set(Gk, L, scores, names, pairs_d, out, reps, extra)


def run_cndiag(reps):
    """A2-3: CN-diag detector and the DEC-005 clean CN detector on the full, unmasked scene (A5 units)."""
    G, L, u = run_labels()
    if u["n_files_no_window"]:
        raise SystemExit(f"STOP: whale files without a pixel-identical window: {u['files_no_window']}")
    scores = {"CNdiag_CN15": load_preds("preds/CNdiag_CN15.npy", G), "clean_CN15": load_preds("preds/clean_CN15.npy", G)}
    names = {"CNdiag_CN15": "Colour normalization (CN-diag: water_pure_old histogram-matched)",
             "clean_CN15": "Colour normalization (clean, DEC-005)"}
    score_set(G, L, scores, names, [("CNdiag_CN15", "clean_CN15")], "results/A2_cndiag", reps)


def run_cyclegan(reps, seed, cg_file=None, out=None):
    """Part B4 (RUN_LOG §9.4): CycleGAN detector CG_s<seed> + the five clean seed-matched detectors (A3 files) + the five
    published models, on the masked scene exactly as run_masked. Pairs: CG - each clean detector (seed-matched).
    Invariant: the ten non-CG rows of stepC headline and stepD intervals equal results/A3s_windows/s<seed>/ exactly
    (else STOP, exit 6). `cg_file`/`out` only for the pipeline dry run (RUN_LOG §9.7)."""
    G, L, u = run_labels()
    if u["n_files_no_window"]:
        raise SystemExit(f"STOP: whale files without a pixel-identical window: {u['files_no_window']}")
    M = pd.read_csv("results/A2_mask_windows.csv")
    if set(M["window"]) & set(L["window"].dropna()):
        raise SystemExit("STOP: a whale window is masked")
    Gk, nm = apply_mask(G, M["window"])
    pre = "R1wm_" if seed == 1337 else f"R1wm_s{seed}_"
    sfx = "" if seed == 1337 else f", seed {seed}"
    out = out or f"results/B4_windows/s{seed}"
    cg = f"CG_s{seed}"
    scores = {cg: load_preds(cg_file or f"preds/{cg}.npy", Gk)}
    names = {cg: f"CycleGAN (clean water_mixed, masked, seed {seed})"}
    for k, nmn in PUB:
        scores[f"{pre}{k}"], names[f"{pre}{k}"] = load_preds(f"preds/{pre}{k}.npy", Gk), f"{nmn} (clean water_mixed, masked{sfx})"
    for k, nmn in PUB:
        scores[f"pub_{k}"], names[f"pub_{k}"] = load_preds(f"preds_published/{k}.npy", Gk), f"{nmn} (published, masked)"
    pairs_d = [(cg, f"{pre}{k}") for k, _ in PUB]
    extra = dict(n_windows_masked=nm, mask_file="results/A2_mask_windows.csv", training_seed=seed,
                 cg_file=cg_file or f"preds/{cg}.npy")
    score_set(Gk, L, scores, names, pairs_d, out, reps, extra)
    ref = f"results/A3s_windows/s{seed}"
    inv = {}
    for fn in ("stepC_headline.csv", "stepD_intervals.csv"):
        a, b = pd.read_csv(f"{ref}/{fn}"), pd.read_csv(f"{out}/{fn}")
        b = b[b["model"] != cg].reset_index(drop=True)          # same model order as A3s (clean, then published)
        inv[fn] = bool(a.shape == b.shape and a.equals(b))
    inv["PASS"] = all(inv.values())
    json.dump(inv, open(f"{out}/invariant_vs_A3s.json", "w"), indent=1)
    print("invariant vs A3s", inv)
    if not inv["PASS"]:
        raise SystemExit(6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["invariant", "labels", "windows", "masked", "cndiag", "cyclegan"], required=True)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="--mode masked/cyclegan: training seed (RUN_LOG §8.1, §9.4)")
    ap.add_argument("--cg-file", default=None, help="--mode cyclegan dry run only: predictions file standing in for CG")
    ap.add_argument("--out", default=None, help="--mode cyclegan dry run only: output folder")
    a = ap.parse_args()
    t0 = time.time()
    {"invariant": lambda: run_invariant(a.reps), "labels": run_labels,
     "windows": lambda: run_windows(a.reps, a.require_clean), "masked": lambda: run_masked(a.reps, a.seed),
     "cndiag": lambda: run_cndiag(a.reps),
     "cyclegan": lambda: run_cyclegan(a.reps, a.seed, a.cg_file, a.out)}[a.mode]()
    print("elapsed", round(time.time() - t0, 1))
