"""A1: extract the six training banks (LICENSED) into banks/<key>/ and inventory them (envs/sdb, PIL).
Each zip holds one top folder; its direct entries are written flat into banks/<key>/ (os.listdir of that folder is
what the coded split counts). Output: results/A1_bank_inventory.csv, results/A1_bank_files.csv.gz."""
import collections
import hashlib
import io
import os
import zipfile

import pandas as pd
from PIL import Image

# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic unchanged.
import json  # noqa: E402
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
TD = _P.get("training_data_dir", "<TRAINING_DATA_DIR>")
BANKS = {
    "aerial_downsample": "Aerial_Downsample/images.zip",
    "colour_normalized": "Colour_Normalized/images.zip",
    "nst_pad": "NST/NST_pad.zip",
    "satellite": "Satellite/images.zip",
    "satellite_rw": "Satellite_rw/images.zip",
    "water_mixed": "Non_Whale/water_mixed.zip",
}
EXPECTED_IMAGES = {"aerial_downsample": 8748, "colour_normalized": 8730, "nst_pad": 8747, "satellite": 633,
                   "satellite_rw": 260, "water_mixed": 6241}
rows, inv = [], []
for key, rel in BANKS.items():
    zp = os.path.join(TD, rel)
    zsha = hashlib.sha256(open(zp, "rb").read()).hexdigest()
    out = os.path.join("banks", key)
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        tops = {i.filename.split("/")[0] for i in files}
        assert len(tops) == 1, (key, tops)
        for i in files:
            parts = i.filename.split("/")
            assert len(parts) == 2, (key, i.filename)   # flat folder, no sub-directories
            data = z.read(i)
            name = parts[1]
            with open(os.path.join(out, name), "wb") as f:
                f.write(data)
            rec = dict(bank=key, name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                       zip_date="%04d-%02d-%02d" % i.date_time[:3])
            try:
                im = Image.open(io.BytesIO(data))
                rec.update(is_image=True, width=im.size[0], height=im.size[1], mode=im.mode, format=im.format)
            except Exception:  # noqa: BLE001 - non-image member
                rec.update(is_image=False)
            rows.append(rec)
    d = pd.DataFrame([r for r in rows if r["bank"] == key])
    im = d[d["is_image"]]
    assert sorted(os.listdir(out)) == sorted(d["name"]), key
    inv.append(dict(bank=key, zip=rel, zip_sha256=zsha, n_entries=len(d), n_images=len(im),
                    expected_images=EXPECTED_IMAGES[key], images_as_expected=len(im) == EXPECTED_IMAGES[key],
                    extensions=";".join(f"{k}:{v}" for k, v in collections.Counter(
                        os.path.splitext(n)[1].lower() for n in d["name"]).most_common()),
                    sizes_top=";".join(f"{w}x{h}:{c}" for (w, h), c in collections.Counter(
                        zip(im["width"], im["height"])).most_common(6)),
                    n_distinct_sizes=int(im[["width", "height"]].drop_duplicates().shape[0]),
                    modes=";".join(f"{k}:{v}" for k, v in collections.Counter(im["mode"]).most_common()),
                    bytes_total=int(d["bytes"].sum()), n_duplicate_file_sha256=int(d["sha256"].duplicated().sum()),
                    zip_date_min=d["zip_date"].min(), zip_date_max=d["zip_date"].max()))
    print(inv[-1], flush=True)
pd.DataFrame(inv).to_csv("results/A1_bank_inventory.csv", index=False)
pd.DataFrame(rows).to_csv("results/A1_bank_files.csv.gz", index=False)
print("ALL_AS_EXPECTED", all(r["images_as_expected"] for r in inv))
