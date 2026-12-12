"""TASK-004 Part B3 (RUN_LOG §9.3), envs/sdb, CPU. From cache/B3_translated.npz:
- banks/cyclegan/<stem>.png: lossless PNG per translated image, same stem as the aerial name (git-ignored, LICENSED);
  every PNG is decoded again and must equal the array; the sorted listing must map 1:1 onto the sorted aerial listing.
- licensed_outputs/B3_contact_sheet.png: 48 random pairs (numpy default_rng(20261206)), before | after, 8 rows x 6
  pairs, 4-px white gaps (git-ignored; for the SD only; the agent does not open it).
- results/B3_translated.json: counts, hashes, sample indices.
Usage: python b3_write.py [--npz cache/B3_translated.npz] [--bank banks/cyclegan] [--sheet licensed_outputs/B3_contact_sheet.png]
       [--rec results/B3_translated.json]"""
import argparse
import hashlib
import json
import os

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="cache/B3_translated.npz")
ap.add_argument("--data-a", default="cache/B1_domainA.npz")
ap.add_argument("--bank", default="banks/cyclegan")
ap.add_argument("--sheet", default="licensed_outputs/B3_contact_sheet.png")
ap.add_argument("--rec", default="results/B3_translated.json")
a = ap.parse_args()

z, za = np.load(a.npz), np.load(a.data_a)
T, names = z["images"], [str(n) for n in z["names"]]
A = za["images"][:len(T)]
assert [str(n) for n in za["names"][:len(T)]] == names
stems = [os.path.splitext(n)[0] for n in names]
assert len(set(stems)) == len(stems), "duplicate stems"
os.makedirs(a.bank, exist_ok=True)
assert not [n for n in os.listdir(a.bank) if n not in {s + ".png" for s in stems}], "foreign files in bank"
h_all = hashlib.sha256()
for s, img in zip(stems, T):
    p = os.path.join(a.bank, s + ".png")
    Image.fromarray(img, "RGB").save(p, format="PNG")
    back = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    assert np.array_equal(back, img), p
    h_all.update(img.tobytes())
listing = sorted(n for n in os.listdir(a.bank) if not n.startswith("._"))
order_ok = [os.path.splitext(n)[0] for n in listing] == [os.path.splitext(n)[0] for n in sorted(names)]

rng = np.random.default_rng(20261206)
idx = np.sort(rng.choice(len(T), min(48, len(T)), replace=False))
S, gap, cols = T.shape[1], 4, 6
rows = int(np.ceil(len(idx) / cols))
pw = 2 * S + gap                                   # one pair: before | gap | after
W = cols * pw + (cols + 1) * 3 * gap
H = rows * S + (rows + 1) * 3 * gap
sheet = np.full((H, W, 3), 255, np.uint8)
for j, i in enumerate(idx):
    r, c = divmod(j, cols)
    y = 3 * gap + r * (S + 3 * gap)
    x = 3 * gap + c * (pw + 3 * gap)
    sheet[y:y + S, x:x + S] = A[i]
    sheet[y:y + S, x + S + gap:x + pw] = T[i]
os.makedirs(os.path.dirname(a.sheet), exist_ok=True)
Image.fromarray(sheet, "RGB").save(a.sheet, format="PNG")
rec = dict(n_png=len(stems), bank=a.bank, pixels_sha256_concat=h_all.hexdigest(), listing_count=len(listing),
           listing_order_equals_aerial=order_ok, contact_sheet=a.sheet, contact_sheet_shape=list(sheet.shape),
           contact_sheet_layout="8 rows x 6 pairs; each pair = aerial (left) | translated (right)",
           contact_sheet_seed=20261206, contact_sheet_indices=[int(i) for i in idx],
           contact_sheet_names=[names[i] for i in idx])
json.dump(rec, open(a.rec, "w"), indent=1)
print(json.dumps({k: v for k, v in rec.items() if k not in ("contact_sheet_indices", "contact_sheet_names")}))
assert order_ok
