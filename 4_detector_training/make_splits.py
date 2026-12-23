"""Split (task record §3 + RM §6 port item + DEC-005 + RM L1 2026-12-05; RUN_LOG §2.2, §4.1, §6).
Coded cell 2 of the archived training notebook, without copying files:
  listing = sorted(os.listdir(bank)) minus macOS '._*'  (non-whale: water_pure_old minus the A2c exclusions)
  total = min(|whale listing|, |non-whale listing|); test = int(.1 total); val = int(.2 total); train = rest
  imageExtraction: random.seed(1337); random.shuffle(listing); first `total`   (reseeded for each bank, as coded)
  createSplits: train = [0:train], val = [train:train+val], test = [train+val:]
Then, as flow_from_directory / imutils.list_images would see the copied folders: entries whose extension is not an
image extension are dropped; files sorted by name within class (class order nonwhale = 0, whale = 1).
Outputs: results/splits/<model>/<split>_<class>.txt and results/splits/summary.json.  envs/sdb, CPU."""
import argparse
import json
import os
import random

MODELS = {  # model key -> whale bank folder (banks/<key>/ extracted by a1_banks.py)
    "satellite_rw": "banks/satellite_rw",
    "satellite": "banks/satellite",
    "aerial_downsample": "banks/aerial_downsample",
    # TASK-008 (S3): the colour-normalized bank rebuilt with the style image 31A.jpg by s3_cn.py (same names)
    "colour_normalized": "banks/colour_normalized_31A",
    "nst_pad": "banks/nst_pad",
}
NONWHALE_BANK = "banks/water_pure_old"
IMG_EXT = ("png", "jpg", "jpeg", "bmp", "ppm", "tif", "tiff")   # keras legacy white_list_formats (imutils: subset)


def listing(path):
    return sorted(n for n in os.listdir(path) if not n.startswith("._"))


def image_extraction(names, amount):
    images = list(names)
    random.seed(1337)
    random.shuffle(images)
    return images[0:amount]


def create_splits(inlist, train_size, val_size):
    return inlist[0:train_size], inlist[train_size:train_size + val_size], inlist[train_size + val_size:len(inlist)]


def nonwhale_listing():
    kept = [n for n in open("results/A2c_kept_names.txt").read().split("\n") if n]
    full = listing(NONWHALE_BANK)
    assert set(kept) <= set(full) and len(full) == 7752
    return [n for n in full if n in set(kept)]          # = sorted listing minus the A2c exclusions


def main():
    """Default = Part A (DEC-005). Part A2 (RUN_LOG §7.2/7.4): --nonwhale water_mixed (full listing, no exclusion) or
    water_pure_old_cnmatched (kept names + '.jpg'), --out <dir>, --only <model keys>."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonwhale", default="water_pure_old")
    ap.add_argument("--out", default="results/splits")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.nonwhale == "water_pure_old":
        nw, nw_bank = nonwhale_listing(), NONWHALE_BANK
        assert len(nw) == 7443, len(nw)
    elif a.nonwhale == "water_mixed":
        nw_bank = "banks/water_mixed"
        nw = listing(nw_bank)
        assert len(nw) == 6241, len(nw)
    elif a.nonwhale == "water_fixed":                  # TASK-008 S1 corrected non-whale bank (same names)
        nw_bank = "banks/water_fixed"
        nw = listing(nw_bank)
        assert len(nw) == 6241, len(nw)
    elif a.nonwhale == "water_pure_old_cnmatched":
        nw_bank = "banks/water_pure_old_cnmatched"
        nw = listing(nw_bank)
        assert nw == [n + ".jpg" for n in nonwhale_listing()], "cnmatched listing != kept names + .jpg"
    else:
        raise SystemExit(a.nonwhale)
    summary = {}
    models = dict(MODELS)
    if a.only and "cyclegan" in a.only:               # Part B4 (RUN_LOG §9.4): only on request; default unchanged
        models["cyclegan"] = "banks/cyclegan"
    for key, bank in models.items():
        if a.only and key not in a.only:
            continue
        wl = listing(bank)
        total = min(len(wl), len(nw))
        test_size, val_size = int(total * 0.1), int(total * 0.2)
        train_size = total - (test_size + val_size)
        lists = {"nonwhale": create_splits(image_extraction(nw, total), train_size, val_size),
                 "whale": create_splits(image_extraction(wl, total), train_size, val_size)}
        d = os.path.join(a.out, key)
        os.makedirs(d, exist_ok=True)
        rec = dict(whale_bank=bank, nonwhale_bank=nw_bank, n_whale_listing=len(wl), n_nonwhale_listing=len(nw), total_size=total,
                   train_size=train_size, val_size=val_size, test_size=test_size, dropped_non_image={}, n_images={})
        for c, (tr, va, te) in lists.items():
            for s, lst in (("train", tr), ("val", va), ("test", te)):
                imgs = sorted(n for n in lst if n.lower().endswith(IMG_EXT))
                dropped = sorted(set(lst) - set(imgs))
                if dropped:
                    rec["dropped_non_image"][f"{s}_{c}"] = dropped
                assert len(set(imgs)) == len(imgs)
                rec["n_images"][f"{s}_{c}"] = len(imgs)
                open(os.path.join(d, f"{s}_{c}.txt"), "w").write("\n".join(imgs) + "\n")
            assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        for s in ("train", "val", "test"):
            rec["n_images"][s] = rec["n_images"][f"{s}_nonwhale"] + rec["n_images"][f"{s}_whale"]
        summary[key] = rec
        print(key, json.dumps({k: rec[k] for k in ("total_size", "n_images", "dropped_non_image")}))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
