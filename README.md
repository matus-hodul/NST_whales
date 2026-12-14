# NST_whales

Code for the paper "Satellite-based whale detector training with aerial images using neural style transfer"
by Hodul, Knudby, James, Palacios and Bird (Marine Mammal Science).

This repository holds code only.
It holds no imagery, tiles, labels, whale locations, models, scores or results.
The aerial and satellite imagery belongs to the Center for Coastal Studies and Maxar Technologies and is not public.
To run the code you need your own copies of the inputs listed below.

## Folders

| Folder | Manuscript section | What it does | Origin |
|---|---|---|---|
| `1_nst/` | 2.2 | Neural style transfer of the aerial photographs, then padding | Original code, unchanged |
| `2_aerial_preprocessing/` | 2.3.1, 2.3.2, 2.4.3 | Padding of the aerial photographs, downsampling, colour normalization, right-whale subset of the satellite chips | Original code, unchanged; `downsample.py` re-created |
| `3_cyclegan/` | 2.3.4 | CycleGAN satellite domain, translator training, translation | Written for the revision |
| `4_detector_training/` | 2.4.1, 2.4.3 | Non-whale tiles, training banks, splits, detector training | Port of the original recipe, written for the revision; `water_mixed_tiles.py` re-created |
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

## Inputs (not included)

- Aerial photographs: Center for Coastal Studies survey of 24 April 2021, and the Kaggle right whale identification set.
- `Whale_Annotations.csv`: photograph scale and rotated whale box per photograph (used by the original scripts).
- The style image and the colour reference image (crops of the 24 April 2021 WorldView-3 image).
- Training banks: downsampled aerial, colour normalized, NST, satellite chips (all and right whales only), and the non-whale tiles `water_mixed`.
- Whales from Space satellite chips and their table `WhaleFromSpaceDB_Whales.csv` (Cubaynes and Fretwell, 2022).
- The two pan-sharpened WorldView-3 test strips of 24 April 2021 (P001 and P003).
- The WorldView-3 image of the Gulf of St Lawrence of 27 September 2021 (CycleGAN domain only).
- The labelled whale tiles of the original validation (`new_model/Validation/whale_tiles`).
- The public VGG16 ImageNet weight file `vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5`.

## Setup

1. Copy `config/paths.example.json`, fill in your paths, and set `NST_WHALES_PATHS` to the copy.
2. CPU steps: Python 3.12 with the packages in `requirements/`.
3. GPU steps: the TensorFlow container named in `requirements/environments.txt`, started by `tools/crun.sh`.
   Set `NSTW_WORKDIR`, `NSTW_TEST_TILES_WORKDIR`, `NSTW_VGG16_WEIGHTS_DIR` and, for inference, `NSTW_TRAINING_WORKDIR`.
4. The original scripts have the authors' own paths at the top. Edit them before use.

Each lab script is run from its working directory and reads and writes relative folders there
(`banks/`, `cache/`, `models/`, `preds/`, `results/`).
The comments in the code refer to internal run logs and task records. These are not part of the repository.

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
- `colour_normalization.ipynb` matches the colour histogram of each 112-px padded photograph (the `images` folder above)
  to the reference image named in the notebook.
- Test: `python tests/test_downsample.py` (`requirements/cpu_env_opencv.txt`).
- `satellite_rw_filtering.ipynb` deletes the "Possible" chips from a copy of the southern right whale chips.
  Run it in a copy of that folder, because it deletes files.

### 3. CycleGAN (`3_cyclegan/`, Section 2.3.4)

Run steps 3 and 4 in one working directory, with the files of both folders, as in the original run.
Step 4's `a1_banks.py` must run first, because step 3 reads `banks/aerial_downsample` and `banks/satellite`.

- `python b1_domainB.py` builds the two image domains (aerial photographs; satellite chips plus open-water tiles).
- `tools/crun.sh --gpu cyclegan.py --data-a cache/B1_domainA.npz --data-b cache/B1_domainB.npz --out models/cyclegan --losses-csv results/B2_cyclegan_losses.csv --budget 3480 --stop-rule divergence`
  trains the translator. Each call stops before the time budget and saves a checkpoint. Repeat the call until training is done.
- `tools/crun.sh --gpu cyclegan_translate.py` translates every photograph with the final generator.
- `python b3_write.py` writes the translated bank to `banks/cyclegan/`.
- Tests: `tools/crun.sh --gpu -m pytest -q tests/test_cyclegan.py` and `python -m pytest -q tests/test_b1_stretch.py`.

### 4. Detector training (`4_detector_training/`, Section 2.4.1)

- `python water_mixed_tiles.py cut --window ROW COL HEIGHT WIDTH` cuts non-whale tiles from one rectangular area of
  test strip P001, as the original code did for `water_mixed`.
  `python water_mixed_tiles.py verify --archived banks/water_mixed` re-cuts every archived tile from its name and compares.
  Test: `python -m pytest -q tests/test_water_mixed_tiles.py`.
- `python a1_banks.py` extracts the training banks into `banks/`.
- `python make_splits.py --nonwhale water_mixed --out results/splits_R1wm` writes the 70/20/10 split lists.
  For CycleGAN: `python make_splits.py --nonwhale water_mixed --out results/splits_B --only cyclegan`.
- `python decode_check.py --splits-dir results/splits_R1wm --suffix _R1wm <model keys>` decodes the images
  and checks them against Keras `load_img` (`requirements/cpu_env_decode.txt`).
- `tools/crun.sh --gpu train_detector.py --key <model key> --tag R1wm_s<S> --data cache/train_<model key>_R1wm.npz --seed <S> --phase all`
  trains one detector, for S = 1338 to 1341. For seed 1337 the tag is `R1wm`.
  For the large banks, run `--phase 1` and then `--phase 2`.
- Model keys: `aerial_downsample`, `colour_normalized`, `nst_pad`, `satellite`, `satellite_rw`.
- CycleGAN: `python decode_check.py --splits-dir results/splits_B --suffix _B cyclegan`, then
  `train_detector.py --key cyclegan --tag CG_s<S> --data cache/train_cyclegan_B.npz --seed <S>`.
- The held-out accuracy of each detector is in its record `results/A3/<model key>_<tag>.json`.
- `tools/crun.sh weights_check.py` checks the VGG16 weight file against the original detectors (optional).
- `original/NOTE.md` explains the bug in the original training notebook and how the retrained version differs.

### 5. Test tiles and scores (`5_test_tiles_and_inference/`, Sections 2.4.2, 2.4.3)

- `python run_G2_regen.py --raster P001 --band 5` and `--raster P003` rebuild the original tile grid of each test strip.
- `python build_tile_names.py` writes the original tile-name list `cache/scores.npz` from the original score files.
- `python run_G2_gate.py` matches the grid to the original tile names and writes `results/G2_window_table.csv.gz`.
- `python run_T1_tiles.py --raster P001` and `--raster P003` write every test tile exactly as the original `tiling.py`.
  It reads `G2_unmatched_groups.csv` from the `results/` folder of the grid step (relative path at the top of the script).
- `python run_T2_preprocess.py` resizes the tiles to 224 px as the original `inference.py` (`requirements/cpu_env_opencv.txt`).
- Run the two inference scripts from the scoring working directory (step 6), so that their outputs land there:
  - `tools/crun.sh --gpu run_A4_infer.py --key R1wm_s<S>_<score key> --model <training dir>/models/<model key>_R1wm_s<S>.keras --cache-dir <test tile dir>/cache --chunk-batches 32`
    writes the softmax scores to `preds/`. For seed 1337 the key is `R1wm_<score key>`; for CycleGAN it is `CG_s<S>`.
  - `tools/crun.sh --gpu run_z_infer.py --key <score key>_s<S> --model <...>.keras --cache-dir <test tile dir>/cache --chunk-batches 32`
    writes the scores before the softmax to `preds_z/`. These rank the tiles for AP.
- Score keys: `downaerial`, `CN15`, `nst30`, `bas` (Satellite, all), `BASchips_filtered` (Satellite, right whales only).
- Tests: `python -m pytest -q test_grid.py test_tiles.py test_tile_names.py`.

### 6. Scoring (`6_scoring/`, Sections 2.4.2, 2.4.3, Table 1, Figure 7)

Inputs in the working directory: `inputs/T3/G2_window_table.csv.gz` and `inputs/T3/T2_pre224_index.csv` from step 5,
and the `banks/water_mixed` folder from step 4.

- `python a2_leakage.py` hashes every test tile and locates every non-whale training tile in the test image.
- `python score_windows.py --mode labels` assigns the labelled whale tiles to test tiles by pixel identity.
- `python a2_mask.py` lists the test tiles within one tile step of a non-whale training tile. They are not scored.
- `python score_windows.py --mode masked --seed <S>` and `--mode cyclegan --seed <S>` score each run per tile
  (detections, precision, recall, AP, bootstrap). These modes also score the originally submitted detectors
  from `preds_published/` as a reference. The paper does not report them, and they are not included.
- `python a3s_summary.py` and `python b4_summary.py` summarise the runs (share of tiles at or above 0.5,
  highest whale-tile score). They also check the rows of the originally submitted detectors
  (`results/A2_windows/`, `inputs/T2/stepC_headline.csv`), which are not included.
- Copy `results/A5_label_to_window.csv` and `results/A2_mask_windows.csv` to `ref/`, with the reference
  tables that `score_whale.py` checks against (`ref/A3s/`, `ref/B4/`).
- `python score_whale.py --mode regression`, then `--mode whale`, count recall per whale.
- Copy the `results/` of that run to `ref_t005/results/`.
- `python tools/tie_groups.py` and `python tools/check_below0999.py` find the tied scores.
  `python tools/z_qc.py <score key>_s<S>` checks each `preds_z/` file.
- `python score_tie.py --mode replay`, `--mode notie`, then `--mode final` rank the tiles by the scores before the softmax
  and write Table 1's numbers (`results/table1_per_model.csv`, `table2_per_detector.csv`, `table3_paired_dAP.csv`).
- `python make_figure.py` draws Figure 7. `python m7_failures.py` lists the missed whales and the top false detections.
- `python tools/tie_report_tables.py` writes the tables as markdown.
- Tests: `python -m pytest -q tests/`.

## Changes made for this repository

- Absolute paths of the lab machine were replaced by values from the path file (`NST_WHALES_PATHS`):
  `grid_lib.py` (both copies), `metrics_lib.py`, `train_detector.py`, `weights_check.py`, `a1_banks.py`,
  `a2_leakage.py`, `b1_domainB.py`, `test_tiles.py`.
- `tests/test_b1_stretch.py` now finds `tile_lib.py` in `5_test_tiles_and_inference/`.
- `tools/crun.sh` (both copies) takes its paths and the user id from environment variables, and passes the path file to the container.
- `6_scoring/tests/test_score.py`: two test file names derived from the test image were replaced by synthetic names.
- Notebook outputs were cleared.
- Nothing else was changed. `6_scoring/inputs/T2/grid_lib.py` is the same file as `5_test_tiles_and_inference/grid_lib.py`.

## Re-created code

Three pieces of original code were not found. They were written again for the revision and checked against the original outputs:

- `2_aerial_preprocessing/downsample.py` reproduces every tile of the original 112-px aerial bank exactly.
- `4_detector_training/water_mixed_tiles.py` re-cuts every original `water_mixed` tile exactly from test strip P001.
- `5_test_tiles_and_inference/build_tile_names.py` reproduces the original tile-name list exactly.

## Known gaps

- Which areas of P001 were cut into `water_mixed` tiles is not recorded. Most tiles are every tile of a few rectangular areas.
  The rest were picked one by one. The script cuts a given area, but the choice of areas cannot be re-created.
- The random 4-character ending of the `water_mixed` file names cannot be re-created.
- The original code brightened the `water_mixed` tiles without capping values at 255. In about one tile in five, a few very bright pixels
  (median 2 per tile) therefore came out nearly black. `water_mixed_tiles.py` keeps this, so that it reproduces the original tiles.
- The original test tiling (`tiling.py`, kept in `tile_lib.py`) subtracts the stretch minimum in unsigned 16-bit arithmetic,
  so a pixel darker than the minimum wraps to a large value and comes out fully bright. This affects 635 of about 2.4 billion pixels of the test image
  and none of the whale tiles. The code keeps it, so that it reproduces the original tiles.
- The tile-name list is built from the original detectors' score files, which are not included.

## Licence

The code is released under the MIT License (`LICENSE`). Third-party code and material are listed in `NOTICE`:

- `1_nst/nst_processing.py` is adapted from the Keras example "Neural style transfer" by F. Chollet
  (keras.io/examples/generative/neural_style_transfer), published in the keras-io repository under the Apache License 2.0.
  The adapted parts remain under that licence.
- The training and inference code follows the Keras fine-tuning tutorials of PyImageSearch (A. Rosebrock); several comments match them.
- `3_cyclegan/cyclegan.py` re-implements the design of Zhu et al. (2017). No code was copied.
- The VGG16 and VGG19 ImageNet weights are not included. Keras downloads VGG19 itself; VGG16 is read from a local file.
