# NST_whales

Code for the paper "Satellite-based whale detector training with aerial images using neural style transfer"
by Hodul, Knudby, James, Palacios and Bird (Marine Mammal Science).

This repository holds code only.
It holds no imagery, tiles, labels, geographic whale locations, models, scores or results.
Two scripts name a few test tiles by their pixel offsets in the test image (`6_scoring/tools/sens_noHalo.py`, `6_scoring/tools/s7_collect.py`).
The aerial and satellite imagery belongs to the Center for Coastal Studies and Maxar Technologies and is not public.
To run the code you need your own copies of the inputs listed below.

## Folders

| Folder | Manuscript section | What it does | Origin |
|---|---|---|---|
| `1_nst/` | 2.2 | Neural style transfer of the aerial photographs, then padding | Original code, unchanged |
| `2_aerial_preprocessing/` | 2.3.1, 2.3.2, 2.4.3 | Padding of the aerial photographs, downsampling, colour normalization, right-whale subset of the satellite chips | Original code, unchanged; `downsample.py` re-created; `s3_cn.py` written for the revision |
| `3_cyclegan/` | 2.3.4 | CycleGAN satellite domain, translator training, translation | Written for the revision |
| `4_detector_training/` | 2.4.1, 2.4.3 | Non-whale tiles, training banks, splits, image preparation, detector training | Port of the original recipe, written for the revision; `water_mixed_tiles.py` re-created |
| `4_detector_training/original/` | 2.4.1 | Original training notebook, for reference | Original code, unchanged |
| `5_test_tiles_and_inference/` | 2.4.2, 2.4.3 | Original tile names, test tile grid, test tiles, detector scores | Written for the revision; `build_tile_names.py` re-created |
| `5_test_tiles_and_inference/original/` | 2.4.3 | Original tiling and inference scripts, for reference | Original code, unchanged |
| `6_scoring/` | 2.4.2, 2.4.3, Table 1, Figure 7 | Mask, whale tiles, detections, precision and recall, AP, bootstrap, paired differences, tables, figure | Written for the revision |
| `config/` | | Path template | |
| `requirements/` | | Environments and package lists | |

"Original code" is the code of the first submission.
"Written for the revision" is the code that produced the numbers of the revised paper.
"Re-created" is code written for the revision to replace original code that was not found.
Each re-created script was checked against the original outputs. The result is in its header.
"First revision" is an earlier run of the revision, with the uncorrected code. Its numbers are not in the paper; some of its outputs were reused (marked below). Its training and inference code is in the git history (commit 6fa3b34).

## Corrections in the revised results

The revised results come from a corrected run. It changed four things. The code comments call them S1 to S4.

- S1: the contrast stretch of the test tiles and the non-whale tiles clips values to 0-255. Nothing wraps (see "Stretch wrap (fixed)").
- S2: training and inference prepare images the same way: bilinear resize to 224 px, then the Keras VGG16 `preprocess_input` (`prep.py`).
- S3: the colour-normalization reference is the NST style image `31A.jpg` (`s3_cn.py`).
- S4: the CycleGAN satellite domain is the satellite chips, a tile of the whale Halo and water tiles, all but the chips cut from the test image (`s4_domainB.py`).

All 30 detectors (6 types, 5 seeds) were retrained and scored again.
All are ranked by the difference between the two raw outputs (`score_t8.py`).
The NST was not re-run. The revised results use the NST images of the first submission.

## Inputs (not included)

- Aerial photographs: Center for Coastal Studies survey of 24 April 2021, and the Kaggle right whale identification set.
- `Whale_Annotations.csv`: photograph scale and rotated whale box per photograph (used by the original scripts).
- The original code archive `SARDA_Code.zip`. It holds the style image `31A.jpg` and the wider view `30CM_31A.jpg` of the same scene,
  both cut from the 24 April 2021 WorldView-3 image. `31A.jpg` is the colour-normalization reference of the revised results.
  The original notebook used `30CM_31A.jpg`; `s3_cn.py` uses it only as a check.
- Training banks: downsampled aerial, colour normalized (the original bank, used only as a check), NST, satellite chips (all and right whales only), and the non-whale tiles `water_mixed`.
- Whales from Space satellite chips and their table `WhaleFromSpaceDB_Whales.csv` (Cubaynes and Fretwell, 2022).
- The two pan-sharpened WorldView-3 test strips of 24 April 2021 (P001 and P003).
- The labelled whale tiles of the original validation (`new_model/Validation/whale_tiles`).
- The public VGG16 ImageNet weight file `vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5`.

The CycleGAN satellite domain now comes from the test image.
The Gulf of St Lawrence image of 27 September 2021 is no longer an input of the results.
`b1_domainB.py` still reads it as written, but the revised run does not use its water tiles (step 3).

## Setup

1. Copy `config/paths.example.json`, fill in your paths, and set `NST_WHALES_PATHS` to the copy.
2. CPU steps: Python 3.12 with the packages in `requirements/`.
3. GPU steps: the TensorFlow container named in `requirements/environments.txt`, started by `tools/crun.sh`.
   Set `NSTW_WORKDIR`, `NSTW_TEST_TILES_WORKDIR`, `NSTW_VGG16_WEIGHTS_DIR` and, for `5_test_tiles_and_inference/tools/crun.sh`, `NSTW_TRAINING_WORKDIR`.
4. The original scripts have the authors' own paths at the top. Edit them before use.

The revised run used one working directory for steps 3 to 6.
It held the scripts of folders 3 to 6, `s3_cn.py`, and the folders `banks/`, `cache/`, `inputs/`, `models/`, `preds_z/`, `ref/` and `results/`.
The scripts import each other (`prep.py`, `tile_lib.py`, `grid_lib.py`) and read each other's outputs by relative path.
`6_scoring/inputs/T2/` goes to `inputs/T2/` there.
The comments in the code refer to internal run logs and task records. These are not part of the repository.

## Run order of the revised results

1. Test tiles and their 224-px cache (step 5, first part).
2. Training banks: extract, non-whale tiles with the fixed stretch, colour normalization (steps 4 and 2).
3. Whale-tile labels and the scoring mask (step 6, first part; built in the first revision and reused).
4. CycleGAN domain, translator and translated bank (step 3).
5. Splits, decoding and training of the 30 detectors (step 4).
6. Scores of the test tiles (step 5, last part).
7. Scoring, tables, Figure 7, facts in the text, Halo check (step 6).

## How to run

### 1. NST (`1_nst/`, Section 2.2)

- `nst_processing.py` runs the NST on every photograph in the input folder, with one style image.
  It writes each output at one tenth of the photograph's pixel size.
- `padding.py` (with `SIMULATED = True`) pads each NST output to a square by mirroring open water.
  It needs `Whale_Annotations.csv` in the working directory.
- Run: `python nst_processing.py`, then `python padding.py`.

### 2. Aerial preprocessing (`2_aerial_preprocessing/`, Sections 2.3.1, 2.3.2, 2.4.3)

- `padding.py` (with `SIMULATED = False`) pads each annotated photograph to a square of 33.6 m by mirroring open water.
  It works at full resolution. It skips the photographs with no room to pad on either side of the whale.
- `python downsample.py --in <padded folder> --out images` then resizes each padded photograph to 112 x 112 px
  (OpenCV bilinear, `INTER_LINEAR`). Add `--check <archived bank>` to compare with an existing bank.
- `colour_normalization.ipynb` is the original colour normalization. It matches the colour histogram of each 112-px photograph
  to the reference image named in the notebook (`30CM_31A.jpg`).
- `python s3_cn.py` is the colour normalization of the revised results. Run it in the shared working directory after `a1_banks.py` (step 4).
  It matches each downsampled photograph to `31A.jpg` and writes `banks/colour_normalized_31A/` (8,730 tiles, original names).
  It also checks that the notebook's method with `30CM_31A.jpg` reproduces every original tile, and exits with code 6 if not.
- Test: `python tests/test_downsample.py` (`requirements/cpu_env_opencv.txt`).
- `satellite_rw_filtering.ipynb` deletes the "Possible" chips from a copy of the southern right whale chips.
  Run it in a copy of that folder, because it deletes files.

### 3. CycleGAN (`3_cyclegan/`, Section 2.3.4)

- `python b1_domainB.py` writes domain A (`cache/B1_domainA.npz`, the 8,748 downsampled photographs)
  and the 633 satellite chips (`cache/B1_domainB.npz`). It reads `banks/aerial_downsample` and `banks/satellite` (step 4).
  As written it also cuts Gulf of St Lawrence water tiles into the same file. The revised run does not use them.
- `python s4_domainB.py` builds the satellite domain of the revised run, `cache/S4_domainB.npz`:
  the 633 chips, the 112 x 112 tile of the whale Halo (whale `w31A`, strip P001, fixed stretch),
  and 634 tiles drawn from `banks/water_fixed` (seed 20261206).
  It needs `banks/water_fixed` and `results/S1_water_per_tile.csv.gz` (step 4), `ref/A5_label_to_window.csv` (step 6),
  and `tile_lib.py` and `grid_lib.py` (step 5).
- `tools/crun.sh --gpu cyclegan.py --data-a cache/B1_domainA.npz --data-b cache/S4_domainB.npz --out models/cyclegan --losses-csv results/S4_cyclegan_losses.csv --budget 3480 --stop-rule divergence`
  trains the translator. Each call stops before the time budget and saves a checkpoint.
  Repeat the call until `models/cyclegan/done.json` exists.
- `tools/crun.sh --gpu cyclegan_translate.py --data-a cache/B1_domainA.npz --out cache/S4_translated.npz --rec results/S4_translate.json`
  translates every photograph with the final generator.
- `python b3_write.py --npz cache/S4_translated.npz --bank banks/cyclegan --rec results/S4_translated.json --sheet licensed_outputs/S4_contact_sheet.png`
  writes the translated bank to `banks/cyclegan/`, and a contact sheet of translated photographs.
- Tests: `tools/crun.sh --gpu -m pytest -q tests/test_cyclegan.py` and `python -m pytest -q tests/test_b1_stretch.py`.

### 4. Detector training (`4_detector_training/`, Section 2.4.1)

- `python a1_banks.py` extracts the original training banks into `banks/`.
- Non-whale tiles with the fixed stretch:
  - `python water_mixed_tiles.py verify --archived banks/water_mixed` re-cuts every original tile from its name, with the original stretch, and compares.
    It writes the position of each tile to `results/water_mixed_verify.csv.gz`.
  - Save the columns `name`, `row_off`, `col_off` of that file as `inputs/wm_origins.csv.gz`, with the names `name`, `row0`, `col0`.
  - `python s1_water.py` re-cuts the 6,241 tiles at those positions with the fixed stretch and writes `banks/water_fixed/` (same names).
    It also checks that the original stretch reproduces every original tile, and that only wrapped values change.
    It expects 1,180 changed tiles. In the revised run it found 1,181 and exited with code 6.
    The extra tile has no-data pixels that wrapped below the minimum. Its bank was used.
  - `python water_mixed_tiles.py cut --window ROW COL HEIGHT WIDTH` cuts non-whale tiles from one rectangular area of
    test strip P001, as the original code did for `water_mixed`, with the fixed stretch (`--stretch wrap` for the original one).
  - Test: `python -m pytest -q tests/test_water_mixed_tiles.py`.
- `python make_splits.py --nonwhale water_fixed --out results/splits` writes the 70/20/10 split lists.
  The colour-normalized key reads `banks/colour_normalized_31A` (step 2).
- `python decode_t8.py decode <model keys>` (`requirements/cpu_env_opencv.txt`) decodes each image and resizes it to 224 px
  with `prep.resize224` (bilinear). It writes `cache/train_<model key>.npz`.
  `python decode_t8.py check <model keys>` (`requirements/cpu_env_decode.txt`) checks the decoding against Keras `load_img`.
- `tools/crun.sh --gpu train_detector.py --key <model key> --tag t8_s<S> --data cache/train_<model key>.npz --seed <S> --phase all`
  trains one detector, for S = 1337 to 1341.
  For `aerial_downsample`, `colour_normalized`, `nst_pad` and `cyclegan`, run `--phase 1` and then `--phase 2`.
  The generators apply `prep.preprocess` (Keras VGG16 `preprocess_input`) after augmentation.
- Model keys: `aerial_downsample`, `colour_normalized`, `nst_pad`, `satellite`, `satellite_rw`.
- CycleGAN, after step 3: `python make_splits.py --nonwhale water_fixed --out results/splits_cg --only cyclegan`,
  then `decode_t8.py decode cyclegan --splits-dir results/splits_cg` and `check` the same way,
  then `train_detector.py --key cyclegan --tag t8_s<S> --data cache/train_cyclegan.npz --seed <S>` (`--phase 1`, then `--phase 2`).
- The held-out accuracy of each detector is in its record `results/A3/<model key>_t8_s<S>.json`.
- `tools/crun.sh weights_check.py` checks the VGG16 weight file against the original detectors (optional).
- `original/NOTE.md` explains the bug in the original training notebook and how the retrained version differs.
- Tests: `python -m pytest -q tests/`. `tests/test_prep.py` has two halves:
  the resize half needs OpenCV, the `preprocess` half needs Keras. Each half is skipped where its package is missing.
  Add pytest to the OpenCV environment to run the resize half.

### 5. Test tiles and scores (`5_test_tiles_and_inference/`, Sections 2.4.2, 2.4.3)

- Built in the first revision and reused (window positions and names did not change):
  - `python run_G2_regen.py --raster P001 --band 5` and `--raster P003` rebuild the original tile grid of each test strip.
  - `python build_tile_names.py` writes the original tile-name list `cache/scores.npz` from the original score files.
  - `python run_G2_gate.py` matches the grid to the original tile names and writes `results/G2_window_table.csv.gz`.
- `python run_T1_tiles.py --raster P001` and `--raster P003` write every test tile as the original `tiling.py`, with the fixed stretch.
  It reads `G2_unmatched_groups.csv` from the `results/` folder of the grid step (relative path near the top of the script).
  It also reads `inputs/wrap_windows.csv` (columns `raster`, `row_off`, `col_off`): the five windows with wrapped pixels,
  named `WRAP` in `6_scoring/tools/s7_collect.py`. The brightest pixel may move only inside them.
- `python run_T2_preprocess.py` resizes the tiles to 224 px with `prep.resize224` (`requirements/cpu_env_opencv.txt`).
  It writes `cache/pre224_*.npy` and `results/T2_pre224_index.csv`.
- `tools/crun.sh --gpu run_z_infer.py --key <score key>_s<S> --model models/<model key>_t8_s<S>.keras --cache-dir cache --chunk-batches 32`
  scores every test tile with `prep.preprocess`. It writes `preds_z/<score key>_s<S>.npz`:
  the two raw outputs and the softmax score of the same pass.
- `python tools/z_qc8.py <score key>_s<S>` (in `6_scoring/tools/`) checks each file. `score_t8.py` needs this check for all 30.
- Score keys: `downaerial`, `CN15`, `nst30`, `bas` (Satellite, all), `BASchips_filtered` (Satellite, right whales only), `CG` (CycleGAN).
- Tests: `python -m pytest -q test_grid.py test_tiles.py test_tile_names.py test_stretch.py`.

### 6. Scoring (`6_scoring/`, Sections 2.4.2, 2.4.3, Table 1, Figure 7)

Inputs in the working directory: `inputs/T3/G2_window_table.csv.gz` and `inputs/T3/T2_pre224_index.csv` from step 5,
`inputs/wrap_windows.csv`, `preds_z/`, `results/z_qc8/`, the training records `results/A3/`, and the `banks/water_mixed` folder.

- Built in the first revision and reused, because no whale tile and no window position changed:
  - `python a2_leakage.py` hashes every test tile (`cache/tile_rgb_sha256.npz`) and locates every non-whale training tile in the test image.
  - `python score_windows.py --mode labels` assigns the labelled whale tiles to test tiles by pixel identity.
  - `python a2_mask.py` lists the test tiles within one tile step of a non-whale training tile. They are not scored.
  - Copy `results/A5_label_to_window.csv` and `results/A2_mask_windows.csv` to `ref/`.
- `python score_t8.py --mode known` is a check. It scores the detectors of the first revision run and must reproduce that run's results.
  It needs that run's score files and results (`../Project_003_TASK-006`, `ref_t006/results`, `ref_t004/A3`), which are not included.
  Without them, `known` stops, and so `final` cannot be run as written.
- `python score_t8.py --mode final --reps 10000` scores the 30 revised detectors. It runs only after the `known` check and `z_qc8.py` passed.
  It ranks the tiles by the difference between the two raw outputs and writes `results/final/`:
  Table 1's numbers (`table1_per_model.csv`, `table2_per_detector.csv`, `table3_paired_dAP.csv`), bootstrap intervals,
  curves, the missed whales and top false detections, `S7_facts.csv`, and Figure 7 (`figures/pr_curves_per_whale.png`, `.pdf`, drawn by `make_figure.py`).
  Its `report_tables.md` compares with the first revision run and reads `ref_t006/results`.
- `python tools/s7_collect.py` collects the numbers quoted in the text (`results/S7_facts.json`, `.md`),
  including the translator training time. It also reads the log of the GPU steps (`logs/chain.log`, not included) and the first revision results, and stops without them.
- `python tools/sens_noHalo.py control`, then `python tools/sens_noHalo.py nohalo`, is the check without whale w31 (Halo), quoted in the response letter.
  `control` must reproduce `results/final`. `nohalo` removes Halo's tiles from scoring (33 whales). Output: `results/sens_noHalo/`.
- The other scripts of this folder produced the first revision results, which `score_t8.py --mode known` reproduces.
  `score_t8.py` uses their libraries unchanged (`score_lib.py`, `whale_lib.py`, `tie_lib.py`, `score_windows.py`, `score_whale.py`, `inputs/T2/`).
- Tests: `python -m pytest -q tests/`.

## Stretch wrap (fixed)

The original tiling code did not clip the contrast stretch.
In the test tiles, pixels darker than the stretch minimum wrapped to full brightness.
These were 635 pixels, all on the survey aircraft, in five non-whale windows. No whale tile was affected.
In about one in five non-whale training tiles, a few pixels wrapped. Most were very bright pixels that came out nearly black.
The originally submitted detectors used the unfixed stretch.
The revised results use the fixed stretch: `tile_lib.stretch` and `water_mixed_tiles.stretch_clip` clip values to 0-255.
`water_mixed_tiles.stretch_wrap` keeps the original stretch, to check the original tiles.

## Changes made for this repository

- Absolute paths of the lab machine were replaced by values from the path file (`NST_WHALES_PATHS`):
  `grid_lib.py` (both copies), `metrics_lib.py`, `train_detector.py`, `weights_check.py`, `a1_banks.py`,
  `a2_leakage.py`, `b1_domainB.py`, `test_tiles.py`, `s3_cn.py`.
- Lab folders of earlier runs were replaced by the repository's `banks/` folder: `s1_water.py`, `s3_cn.py`, `s4_domainB.py`, `make_splits.py`.
- `water_mixed_tiles.py`: `cut` and `verify` take `--stretch`, so that `verify` still checks the original tiles.
- Tests: `tests/test_b1_stretch.py` now finds `tile_lib.py` in `5_test_tiles_and_inference/`, and compares with it only at or above the minimum;
  `test_stretch.py` writes out the original stretch instead of loading a lab copy.
- `tools/crun.sh` (both copies) takes its paths and the user id from environment variables, and passes the path file to the container.
- `6_scoring/tests/test_score.py`: two test file names derived from the test image were replaced by synthetic names.
- `train_detector.py`: three lines that set an unused mean were removed. They had no effect.
- Notebook outputs were cleared.
- Lab-only code is not included: GPU scheduling and memory checks, the driver of the GPU steps, and checks against lab copies of earlier outputs.
  The commands above include the steps that driver ran, with its arguments.
- Nothing else was changed. `prep.py` and `grid_lib.py` are each the same file in their two folders.

## Re-created code

Three pieces of original code were not found. They were written again for the revision and checked against the original outputs:

- `2_aerial_preprocessing/downsample.py` reproduces every tile of the original 112-px aerial bank exactly.
- `4_detector_training/water_mixed_tiles.py` re-cuts every original `water_mixed` tile exactly from test strip P001, with the original stretch.
- `5_test_tiles_and_inference/build_tile_names.py` reproduces the original tile-name list exactly.

## Known gaps

- Which areas of P001 were cut into `water_mixed` tiles is not recorded. Most tiles are every tile of a few rectangular areas.
  The rest were picked one by one. The script cuts a given area, but the choice of areas cannot be re-created.
- The random 4-character ending of the `water_mixed` file names cannot be re-created.
- The tile-name list is built from the original detectors' score files, which are not included.

## Licence

The code is released under the MIT License (`LICENSE`). Third-party code and material are listed in `NOTICE`:

- `1_nst/nst_processing.py` is adapted from the Keras example "Neural style transfer" by F. Chollet
  (keras.io/examples/generative/neural_style_transfer), published in the keras-io repository under the Apache License 2.0.
  The adapted parts remain under that licence.
- The training and inference code follows the Keras fine-tuning tutorials of PyImageSearch (A. Rosebrock); several comments match them.
- `3_cyclegan/cyclegan.py` re-implements the design of Zhu et al. (2017). No code was copied.
- The VGG16 and VGG19 ImageNet weights are not included. Keras downloads VGG19 itself; VGG16 is read from a local file.
