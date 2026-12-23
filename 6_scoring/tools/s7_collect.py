"""TASK-008 phase 2, S7 (RUN_LOG §3.3): every item of dispatch/phase2_S7_list.md with its source file.
CPU, envs/sdb, run from the workspace root after score_t8.py --mode final. Reads results/final/*, results/A3,
results/S4_*, logs/chain.log, split summaries; loads preds_z/*.npz only for direct counts on the scored (masked) scene.
Writes results/S7_facts.json, results/S7_facts.md, results/S7_compare_t006.md. Prints scalars only."""
import hashlib
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import score_whale as sh  # noqa: E402

F = "results/final"
REF = "ref_t006/results"
KA = "results/known_answer"   # TASK-006 inputs through the same scorer (aircraft ranks / max whale score)
RT = dict(float_precision="round_trip")
SEEDS, DETS, DNAME = sh.SEEDS, sh.DETS, sh.DNAME
WRAP = {"P001": ["P001_56280_42336", "P001_56280_42420"],
        "P003": ["P003_37800_2940", "P003_37884_2940", "P003_37968_2940"]}

T1 = pd.read_csv(f"{F}/table1_per_model.csv", **RT)
GR = pd.read_csv(f"{F}/grid_whale.csv", **RT)
T2 = pd.read_csv(f"{F}/table2_per_detector.csv", **RT)
T3 = pd.read_csv(f"{F}/table3_paired_dAP.csv", **RT)
SF = pd.read_csv(f"{F}/S7_facts.csv", **RT).set_index("model")
M7 = pd.read_csv(f"{F}/M7_top20_fp_t05.csv", **RT)
RI = json.load(open(f"{F}/runinfo.json"))
MED = {k: int(v) for k, v in json.load(open(f"{F}/median_ap_seed.json")).items()}


def rng(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), n=int(len(v))) if len(v) else None


def g(model, t, col):
    r = GR[(GR.model == model) & (GR.threshold == t)]
    assert len(r) == 1
    return r[col].iat[0]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


facts = {}
# ---- 1 Table 1 per detector
it1 = {}
for det, nm in DETS:
    aps = [float(T1[(T1.model == f"{det}_s{S}") & (T1.threshold == 0.5)].AP.iat[0]) for S in SEEDS]
    ms = f"{det}_s{MED[det]}"
    r = T1[(T1.model == ms) & (T1.threshold == 0.5)].iloc[0]
    at05 = {c: rng([g(f"{det}_s{S}", 0.5, c) for S in SEEDS]) for c in ("precision", "recall", "whales_found", "n_det")}
    it1[det] = dict(name=nm, AP=rng(aps), AP_per_seed=dict(zip(map(str, SEEDS), aps)), median_seed=MED[det],
                    median_run_AP=float(r.AP), median_run_AP_ci95=[float(r.AP_ci95_lo), float(r.AP_ci95_hi)],
                    at_0_5=at05, source=f"{F}/table1_per_model.csv (threshold 0.5), median_ap_seed.json")
facts["1_table1"] = it1

# ---- 2 paired dAP
facts["2_paired_dAP"] = [dict(pair=r.pair, median=float(r.dAP_median), min=float(r.dAP_min), max=float(r.dAP_max),
                              n_positive=int(r.n_positive), n_ci_excludes_0=int(r.n_ci_excludes_0),
                              source=f"{F}/table3_paired_dAP.csv") for r in T3.itertuples()]

# ---- scene rows for direct counts
Gk, _, scene, _ = sh.build()
rows = Gk["score_row"].to_numpy()
wid_rows = Gk["wid"].to_numpy()
n_scored = len(rows)


def preds(det, S):
    d = np.load(f"preds_z/{det}_s{S}.npz")
    z, p = d["z"][rows], d["p"][rows]
    return p[:, 1], z[:, 1].astype(np.float64) - z[:, 0].astype(np.float64)


# ---- 3 NST
nst, top = {}, {}
for det, _ in DETS:
    for S in SEEDS:
        k = f"{det}_s{S}"
        s, m = preds(det, S)
        mx = m.max()
        itop = np.flatnonzero(m == mx)
        top[k] = dict(top_window=str(wid_rows[itop[0]]), n_tied_at_top=int(len(itop)),
                      top_is_wrap_window=bool(any(w in sum(WRAP.values(), []) for w in wid_rows[itop])))
        if det != "nst30":
            continue
        n05, n1 = int((s >= np.float32(0.5)).sum()), int((s == np.float32(1.0)).sum())
        nst[k] = dict(share_ge_0_5=n05 / n_scored, n_ge_0_5=n05, grid_n_pos_windows_0_5=int(g(k, 0.5, "n_pos_windows")),
                      FP_det_0_5=int(g(k, 0.5, "FP_det")), recall_0_999=float(g(k, 0.999, "recall")),
                      precision_0_9999=float(g(k, 0.9999, "precision")),
                      n_tiles_eq_1_float32=n1, grid_n_pos_windows_1_0=int(g(k, 1.0, "n_pos_windows")),
                      whales_found_1_0=int(g(k, 1.0, "whales_found")), n_det_1_0=int(g(k, 1.0, "n_det")),
                      precision_1_0=float(g(k, 1.0, "precision")), recall_1_0=float(g(k, 1.0, "recall")))
km = f"nst30_s{MED['nst30']}"
m7 = M7[M7.model == km]
facts["3_nst"] = dict(
    n_scored_tiles=n_scored, per_run=nst,
    ranges={c: rng([v[c] for v in nst.values()]) for c in
            ("share_ge_0_5", "FP_det_0_5", "recall_0_999", "precision_0_9999", "n_tiles_eq_1_float32",
             "whales_found_1_0", "precision_1_0", "recall_1_0")},
    crosscheck_direct_eq_grid=all(v["n_ge_0_5"] == v["grid_n_pos_windows_0_5"]
                                  and v["n_tiles_eq_1_float32"] == v["grid_n_pos_windows_1_0"] for v in nst.values()),
    M7_median_run=dict(model=km, n_listed=int(len(m7)), size_tiles_min=int(m7.n_windows.min()),
                       size_tiles_max=int(m7.n_windows.max()), lowest_score=float(m7.max_score.min()),
                       lowest_score_float32_eq_1=bool(np.float32(m7.max_score.min()) == np.float32(1.0))),
    source=f"preds_z/nst30_s*.npz (p, scored rows), {F}/grid_whale.csv, {F}/M7_top20_fp_t05.csv")

# ---- 4 detector-specific
da = {f"downaerial_s{S}": float(SF.loc[f"downaerial_s{S}", "max_whale_window_softmax"]) for S in SEEDS}
cn0 = [S for S in SEEDS if int(g(f"CN15_s{S}", 0.5, "whales_found")) == 0]
t2 = T2[T2.threshold == 0.5].set_index("detector")
facts["4_detectors"] = dict(
    downaerial_max_whale_tile_softmax=da, downaerial_n_runs_below_0_001=int(sum(v < 0.001 for v in da.values())),
    CN_runs_no_whale_at_0_5=cn0, CN_whales_found_0_5_per_seed={S: int(g(f"CN15_s{S}", 0.5, "whales_found")) for S in SEEDS},
    whales_found_0_5_median={d: float(t2.loc[d, "whales_found_median"]) for d in ("CG", "bas", "BASchips_filtered")},
    whales_found_0_5_per_seed={d: {S: int(g(f"{d}_s{S}", 0.5, "whales_found")) for S in SEEDS}
                               for d in ("CG", "bas", "BASchips_filtered")},
    source=f"{F}/S7_facts.csv (max_whale_window_softmax), {F}/grid_whale.csv, {F}/table2_per_detector.csv")

# ---- 5 held-out accuracy
facts["5_heldout_accuracy"] = dict(per_model={k: SF.loc[k, "heldout_accuracy_phase2"] for k in SF.index},
                                   note="phase-2 classification report, printed to 2 decimals",
                                   source="results/A3/<key>_t8_s<S>.json via " + f"{F}/S7_facts.csv")

# ---- 6 aircraft ranks
ac = {}
for k in SF.index:
    r = {w: int(SF.loc[k, f"rank_masked_{w}"]) for w in sum(WRAP.values(), [])}
    best = {sw: min(r[w] for w in ws) for sw, ws in WRAP.items()}
    bestw = {sw: min(ws, key=lambda w: r[w]) for sw, ws in WRAP.items()}
    ac[k] = dict(rank=r, best_rank_per_swath=best, best_window_per_swath=bestw, **top[k])
facts["6_aircraft"] = dict(
    per_model=ac, rank_rule="1 + number of scored tiles with strictly larger m = z1 - z0",
    nst_top_ranked_is_aircraft={k: ac[k]["top_is_wrap_window"] for k in ac if k.startswith("nst30")},
    all_wrap_windows_scored=bool(SF[[f"rank_masked_{w}" for w in sum(WRAP.values(), [])]].notna().all().all()),
    source=f"{F}/S7_facts.csv (rank_masked_*), preds_z (top tile and ties)")

# ---- 7 translator
L = pd.read_csv("results/S4_cyclegan_losses.csv", **RT)
tj = json.load(open("results/S4_translate.json"))
log = open("logs/chain.log").read().splitlines()
ts = lambda l: datetime.strptime(l[:19], "%Y-%m-%d %H:%M:%S")  # noqa: E731
t_first = ts(next(l for l in log if "start B_translator" in l))
t_last = ts(next(l for l in log if " B_call_100 rc=0" in l))
ct0 = ts(next(l for l in log if "start C_translate" in l))
ct1 = ts(next(l for l in log if "done  C_translate" in l))
last = L.iloc[-1]
facts["7_translator"] = dict(
    epochs=int(L.epoch.max()), iterations_per_epoch=int(L.iters.iat[0]),
    seconds_per_epoch=rng(L.epoch_s), training_gpu_hours_sum_epoch_s=float(L.epoch_s.sum() / 3600),
    wall_hours_first_call_start_to_epoch200=float((t_last - t_first).total_seconds() / 3600),
    wall_note="wall time includes gate waits (stall 2026-12-16 18:18 to 2026-12-18 ~08:00) and per-call overheads",
    final_epoch_losses=dict(cyc_A=float(last.cyc_A), cyc_B=float(last.cyc_B), G_B_adv=float(last.G_B),
                            D_B=float(last.D_B), G_A_adv=float(last.G_A), D_A=float(last.D_A),
                            idt_A=float(last.idt_A), idt_B=float(last.idt_B)),
    translation_n_images=int(tj["n"]), translation_elapsed_s=float(tj["elapsed_s"]),
    translation_chain_step_wall_s=float((ct1 - ct0).total_seconds()),
    source="results/S4_cyclegan_losses.csv, models/cyclegan/done.json, logs/chain.log, results/S4_translate.json")

# ---- 8 constants
sp = json.load(open("results/splits/summary.json"))
spc = json.load(open("results/splits_cg/summary.json"))
sc = RI["scene"]
n_full = int(SF.n_windows_full.iloc[0])
tr = {k: int(v["train_size"]) for k, v in sp.items()}
tr["cyclegan"] = int(spc["cyclegan"]["train_size"])
facts["8_constants"] = dict(
    n_tiles=n_full, n_masked=int(sc["n_masked"]), n_scored=int(sc["n_windows"]), n_observations=int(sc["n_ids"]),
    n_whales=int(sc["n_units"]), train_per_class=tr,
    match_stated=dict(tiles=n_full == 332309, masked=sc["n_masked"] == 11717, obs=sc["n_ids"] == 45,
                      whales=sc["n_units"] == 34,
                      train=tr["aerial_downsample"] == 4369 and tr["satellite"] == 444 and tr["satellite_rw"] == 182),
    source=f"{F}/runinfo.json (scene), {F}/S7_facts.csv, results/splits*/summary.json")

# ---- 9 Figure 7
fig = f"{F}/figures/pr_curves_per_whale"
H = pd.read_csv(f"{F}/headline_whale.csv", **RT).set_index("model")
panels = []
for i, (det, nm) in enumerate(DETS):
    aps = [H.loc[f"{det}_s{S}", "AP"] for S in SEEDS]
    panels.append(f"({'abcdef'[i]}) {nm}; AP median {np.median(aps):.2f} [{min(aps):.2f}–{max(aps):.2f}]; bold: seed {MED[det]}")
facts["9_figure7"] = dict(png=f"{fig}.png", pdf=f"{fig}.pdf", png_sha256=sha(f"{fig}.png"), pdf_sha256=sha(f"{fig}.pdf"),
                          panels=panels, curves=f"{F}/curves/curve_<det>_s<S>.csv (30)",
                          n_curves=len([f for f in os.listdir(f"{F}/curves") if f.endswith(".csv")]),
                          source="make_figure.py (TASK-006 code + panel labels) on results/final")

json.dump(facts, open("results/S7_facts.json", "w"), indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else str(o))

# ------------------------------------------------------------------------------------------------ readable tables
f3 = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"  # noqa: E731
mmm = lambda d, f=f3: "n/a" if d is None else f"{f(d['median'])} [{f(d['min'])}–{f(d['max'])}]"  # noqa: E731
fi = lambda x: f"{x:g}"  # noqa: E731
M = ["#### S7-1 Table 1 (median [min–max] over 5 runs; at score ≥ 0.5)\n",
     "| Detector | AP | median seed | AP median run [95% CI] | precision | recall | whales found (/34) | detections |",
     "|---|---|---|---|---|---|---|---|"]
for det, v in it1.items():
    a = v["at_0_5"]
    M.append(f"| {v['name']} | {mmm(v['AP'])} | {v['median_seed']} | {f3(v['median_run_AP'])} [{f3(v['median_run_AP_ci95'][0])}–{f3(v['median_run_AP_ci95'][1])}] | "
             f"{mmm(a['precision'])}{'' if a['precision'] is None or a['precision']['n'] == 5 else ' (n=' + str(a['precision']['n']) + ')'} | {mmm(a['recall'])} | "
             f"{mmm(a['whales_found'], fi)} | {mmm(a['n_det'], fi)} |")
M += ["\nSource: `results/final/table1_per_model.csv`, `median_ap_seed.json`.\n",
      "#### S7-2 Paired ΔAP (a − b), 5 seed pairs\n", "| Pair | median | min | max | n > 0 | n CI excl. 0 |", "|---|---|---|---|---|---|"]
for r in facts["2_paired_dAP"]:
    M.append(f"| {r['pair']} | {r['median']:+.4f} | {r['min']:+.4f} | {r['max']:+.4f} | {r['n_positive']} | {r['n_ci_excludes_0']} |")
M += ["\nSource: `results/final/table3_paired_dAP.csv`.\n",
      f"#### S7-3 NST (scored tiles = {n_scored})\n",
      "| Run | share ≥ 0.5 | FP det. @0.5 | recall @0.999 | precision @0.9999 | tiles p = 1.0 (float32) | whales in them | detections @1.0 | P @1.0 | R @1.0 |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for k, v in nst.items():
    M.append(f"| {k} | {v['share_ge_0_5']:.5f} ({v['n_ge_0_5']}) | {v['FP_det_0_5']} | {f3(v['recall_0_999'])} | {f3(v['precision_0_9999'])} | "
             f"{v['n_tiles_eq_1_float32']} | {v['whales_found_1_0']} | {v['n_det_1_0']} | {f3(v['precision_1_0'])} | {f3(v['recall_1_0'])} |")
R3 = facts["3_nst"]["ranges"]
M3 = facts["3_nst"]["M7_median_run"]
M += [f"\nRanges over runs: share ≥ 0.5 {R3['share_ge_0_5']['min']:.5f}–{R3['share_ge_0_5']['max']:.5f}; FP detections @0.5 "
      f"{R3['FP_det_0_5']['min']:g}–{R3['FP_det_0_5']['max']:g}; tiles = 1.0 {R3['n_tiles_eq_1_float32']['min']:g}–{R3['n_tiles_eq_1_float32']['max']:g}; "
      f"whales in them {R3['whales_found_1_0']['min']:g}–{R3['whales_found_1_0']['max']:g}; P @1.0 {mmm(R3['precision_1_0'])}; R @1.0 {mmm(R3['recall_1_0'])}. "
      f"Direct counts = grid `n_pos_windows`: {facts['3_nst']['crosscheck_direct_eq_grid']}.",
      f"M7 top-20 false detections of the median run ({M3['model']}, {M3['n_listed']} listed): size {M3['size_tiles_min']}–{M3['size_tiles_max']} tiles; "
      f"lowest score {M3['lowest_score']:.9g}.",
      "Source: `preds_z/nst30_s*.npz` (direct counts), `results/final/grid_whale.csv`, `M7_top20_fp_t05.csv`.\n",
      "#### S7-4 Detector-specific\n",
      "Downsampled aerial, highest whale-tile softmax per run: " + "; ".join(f"s{k[-4:]} {v:.3g}" for k, v in da.items())
      + f" (runs below 0.001: {facts['4_detectors']['downaerial_n_runs_below_0_001']}).",
      f"CN runs with no whale found at 0.5: {cn0 if cn0 else 'none'} (whales found per seed {facts['4_detectors']['CN_whales_found_0_5_per_seed']}).",
      "Whales found at 0.5, median [per seed]: " + "; ".join(
          f"{DNAME[d]} {facts['4_detectors']['whales_found_0_5_median'][d]:g} {list(facts['4_detectors']['whales_found_0_5_per_seed'][d].values())}"
          for d in ("CG", "bas", "BASchips_filtered")) + ".",
      "Source: `results/final/S7_facts.csv`, `grid_whale.csv`, `table2_per_detector.csv`.\n",
      "#### S7-5 Held-out accuracy (phase-2 report, 2 decimals)\n", "| Detector | " + " | ".join(f"s{S}" for S in SEEDS) + " |",
      "|---|" + "---|" * 5]
for det, nm in DETS:
    M.append(f"| {nm} | " + " | ".join(f"{SF.loc[f'{det}_s{S}', 'heldout_accuracy_phase2']:.2f}" for S in SEEDS) + " |")
M += ["\nSource: `results/A3/<key>_t8_s<S>.json`.\n",
      "#### S7-6 Aircraft (wrap) windows: rank by m among scored tiles (1 = top)\n",
      "| Model | " + " | ".join(sum(WRAP.values(), [])) + " | best P001 | best P003 | top tile | top = aircraft |",
      "|---|" + "---|" * 9]
for k, v in ac.items():
    M.append(f"| {k} | " + " | ".join(str(v["rank"][w]) for w in sum(WRAP.values(), [])) +
             f" | {v['best_rank_per_swath']['P001']} | {v['best_rank_per_swath']['P003']} | {v['top_window']}"
             f"{'' if v['n_tied_at_top'] == 1 else ' (' + str(v['n_tied_at_top']) + ' tied)'} | {'yes' if v['top_is_wrap_window'] else 'no'} |")
T7 = facts["7_translator"]
lo = T7["final_epoch_losses"]
C8 = facts["8_constants"]
M += ["\nSource: `results/final/S7_facts.csv` (`rank_masked_*`), `preds_z` (top tile).\n",
      "#### S7-7 Translator\n",
      f"Epochs {T7['epochs']} ({T7['iterations_per_epoch']} iterations each); seconds per epoch median {T7['seconds_per_epoch']['median']:.1f} "
      f"[{T7['seconds_per_epoch']['min']:.1f}–{T7['seconds_per_epoch']['max']:.1f}]; GPU training time {T7['training_gpu_hours_sum_epoch_s']:.1f} h "
      f"(sum of epoch times); wall time first call to epoch 200 {T7['wall_hours_first_call_start_to_epoch200']:.1f} h (incl. gate stall). "
      f"Final epoch: cycle A {lo['cyc_A']:.4f}, cycle B {lo['cyc_B']:.4f}, G_B adversarial {lo['G_B_adv']:.4f}, D_B {lo['D_B']:.4f} "
      f"(G_A {lo['G_A_adv']:.4f}, D_A {lo['D_A']:.4f}). Translation of {T7['translation_n_images']} photographs: "
      f"{T7['translation_elapsed_s']:.1f} s (chain step {T7['translation_chain_step_wall_s']:.0f} s wall).",
      "Source: `results/S4_cyclegan_losses.csv`, `logs/chain.log`, `results/S4_translate.json`.\n",
      "#### S7-8 Constants\n",
      f"Tiles {C8['n_tiles']}; masked {C8['n_masked']}; scored {C8['n_scored']}; observations {C8['n_observations']}; whales {C8['n_whales']}; "
      f"training per class {C8['train_per_class']}. Match the stated values: {C8['match_stated']}.",
      "Source: `results/final/runinfo.json`, `S7_facts.csv`, `results/splits*/summary.json`.\n",
      "#### S7-9 Figure 7\n",
      f"`{facts['9_figure7']['png']}` / `.pdf` from {facts['9_figure7']['n_curves']} curves; panels:"] + \
     [f"- {p}" for p in panels] + [f"sha256 png {facts['9_figure7']['png_sha256'][:16]}…, pdf {facts['9_figure7']['pdf_sha256'][:16]}…\n"]
open("results/S7_facts.md", "w").write("\n".join(M) + "\n")

# ------------------------------------------------------------------------------------------------ vs TASK-006
T26 = pd.read_csv(f"{REF}/table2_per_detector.csv", **RT)
G6 = pd.read_csv(f"{REF}/grid_whale.csv", **RT)
med6 = {k: int(v) for k, v in json.load(open(f"{REF}/median_ap_seed.json")).items()}
K6 = pd.read_csv(f"{KA}/S7_facts.csv", **RT).set_index("model")
C = ["| Detector | AP median [min–max] T6 → T8 | median seed T6 → T8 | whales found @0.5 median [min–max] T6 → T8 | detections @0.5 median T6 → T8 | precision @0.5 median T6 → T8 |",
     "|---|---|---|---|---|---|"]
for det, nm in DETS:
    a = T26[(T26.detector == det) & (T26.threshold == 0.5)].iloc[0]
    b = T2[(T2.detector == det) & (T2.threshold == 0.5)].iloc[0]
    w6 = [int(G6[(G6.model == f"{det}_s{S}") & (G6.threshold == 0.5)].whales_found.iat[0]) for S in SEEDS]
    w8 = [int(g(f"{det}_s{S}", 0.5, "whales_found")) for S in SEEDS]
    C.append(f"| {nm} | {f3(a.AP_median)} [{f3(a.AP_min)}–{f3(a.AP_max)}] → {f3(b.AP_median)} [{f3(b.AP_min)}–{f3(b.AP_max)}] | "
             f"{med6[det]} → {MED[det]} | {np.median(w6):g} [{min(w6)}–{max(w6)}] → {np.median(w8):g} [{min(w8)}–{max(w8)}] | "
             f"{a.n_det_median:g} → {b.n_det_median:g} | {f3(a.P_median)} → {f3(b.P_median)} |")
C += ["", "Downsampled aerial, highest whale-tile softmax per seed (TASK-006 = TASK-004 models through the same scorer, `results/known_answer/S7_facts.csv`):",
      "| Seed | TASK-006 | TASK-008 |", "|---|---|---|"]
for S in SEEDS:
    C.append(f"| {S} | {K6.loc[f'downaerial_s{S}', 'max_whale_window_softmax']:.3g} | {da[f'downaerial_s{S}']:.3g} |")
C += ["", "Best aircraft-window rank per swath, NST runs (TASK-006 from `results/known_answer/S7_facts.csv`, m-ranked there too):",
      "| Run | P001 T6 → T8 | P003 T6 → T8 |", "|---|---|---|"]
for S in SEEDS:
    k = f"nst30_s{S}"
    b6 = {sw: min(int(K6.loc[k, f"rank_masked_{w}"]) for w in ws) for sw, ws in WRAP.items()}
    C.append(f"| {k} | {b6['P001']} → {ac[k]['best_rank_per_swath']['P001']} | {b6['P003']} → {ac[k]['best_rank_per_swath']['P003']} |")
open("results/S7_compare_t006.md", "w").write("\n".join(C) + "\n")
print(json.dumps(dict(n_scored=n_scored, crosscheck=facts["3_nst"]["crosscheck_direct_eq_grid"],
                      constants_match=C8["match_stated"], all_wrap_scored=facts["6_aircraft"]["all_wrap_windows_scored"],
                      nst_top_is_aircraft=facts["6_aircraft"]["nst_top_ranked_is_aircraft"])))
print("written results/S7_facts.json, results/S7_facts.md, results/S7_compare_t006.md")
