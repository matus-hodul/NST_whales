"""Downsampling of the padded aerial photographs to the 112-px aerial bank (Section 2.3.1).

Re-created for the revision; verified against archived outputs: 8 748 of 8 748 tiles of the archived bank
(Training_Data/Aerial_Downsample/images.zip) are reproduced pixel-identical (decoded JPEG, max abs difference 0).

Order: padding first, at full resolution (padding.py, SIMULATED = False, writes 'pad_<photo>' JPEGs), then this
script. padding.py pads each photograph to a square of 112 x 0.30 m = 33.6 m on a side, using the photograph's pixel
size from Whale_Annotations.csv (RESOLUTION). Resizing that square to 112 x 112 px therefore gives 0.30 m pixels
(the effective scale equals RESOLUTION / 0.30 within 0.1 % for all but 7 photographs).

Method, as found by reproducing the archived bank:
- cv2.imread of the padded JPEG (BGR);
- cv2.resize to (112, 112) with cv2.INTER_LINEAR (OpenCV bilinear);
  the variants INTER_LINEAR_EXACT, and resizing by the factor RESOLUTION / 0.30 instead of to 112 x 112,
  do not reproduce the bank;
- cv2.imwrite as JPEG (OpenCV default quality 95, 4:2:0), same file name.
The 12 photographs for which padding.py fails (no room to pad on either side of the whale) are not in the bank.

Usage: python downsample.py --in <folder of pad_*.jpg> --out images [--check <archived images.zip or folder>]
--check compares every output with the archived tile of the same name (decoded) and prints counts."""
import argparse
import os
import zipfile

import cv2
import numpy as np

TARGET_TILESIZE = 112


def downsample(image):
    return cv2.resize(image, (TARGET_TILESIZE, TARGET_TILESIZE), interpolation=cv2.INTER_LINEAR)


def archived_reader(path):
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        idx = {os.path.basename(i.filename): i for i in z.infolist()
               if not i.is_dir() and not os.path.basename(i.filename).startswith("._")}
        return lambda n: (cv2.imdecode(np.frombuffer(z.read(idx[n]), np.uint8), cv2.IMREAD_COLOR) if n in idx else None)
    return lambda n: cv2.imread(os.path.join(path, n)) if os.path.exists(os.path.join(path, n)) else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="images")
    ap.add_argument("--check", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = sorted(n for n in os.listdir(a.inp) if n.lower().endswith(".jpg"))
    for n in names:
        image = cv2.imread(os.path.join(a.inp, n))
        cv2.imwrite(os.path.join(a.out, n), downsample(image))
    print("written", len(names))
    if a.check:
        read = archived_reader(a.check)
        n_ok = n_missing = n_size = 0
        max_abs = 0
        for n in names:
            ref = read(n)
            ours = cv2.imread(os.path.join(a.out, n))
            if ref is None:
                n_missing += 1
                continue
            if ref.shape != ours.shape:
                n_size += 1
                continue
            d = int(np.abs(ref.astype(int) - ours.astype(int)).max())
            max_abs = max(max_abs, d)
            n_ok += int(d == 0)
        print(f"identical {n_ok}, not in archive {n_missing}, size differs {n_size}, max abs difference {max_abs}")
