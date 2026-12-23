"""TASK-008 S3 (RUN_LOG §1.4), envs/sdb (skimage 0.26, Pillow). Scalars only.
The stage-5 re-created colour normalization (TASK-007 stage5/s2a_cn.py; colour_normalization.ipynb) with only the
reference changed: match_histograms(aerial_RGB, ref_RGB, channel_axis=-1) -> clip(rint) uint8 -> Pillow JPEG q95 4:2:0.
Members: the aerial counterparts of the 8 730 archived CN tiles (name 'normalized_' + aerial name).
  control : reference 30CM_31A.jpg must reproduce every archived CN tile exactly (decoded pixels). Else exit 6 (STOP).
  rebuild : reference 31A.jpg -> banks/colour_normalized_31A/normalized_<aerial name>.
Outputs results/S3_cn.json, results/S3_cn_files.csv.gz (name, file sha256, decoded RGB sha256)."""
import hashlib
import io
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from skimage import __version__ as skv
from skimage.exposure import match_histograms

# Repository edit, logic unchanged: the banks as extracted by a1_banks.py (banks/aerial_downsample and the archived
# banks/colour_normalized), and the code archive that holds the style image, from the JSON file named by NST_WHALES_PATHS.
T4 = "banks"
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
SARDA = _P.get("sarda_code_zip", "<SARDA_CODE_ZIP>")
PFX = "SARDA_Code/1_Simulation/style_reference/"
OUT = "banks/colour_normalized_31A"


def rgb_bytes(b):
    with Image.open(io.BytesIO(b)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def rgb_file(p):
    with open(p, "rb") as f:
        return rgb_bytes(f.read())


def jpeg_bytes(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="JPEG", quality=95, subsampling=2)
    return b.getvalue()


def cn(a, ref):
    return np.clip(np.rint(match_histograms(a, ref, channel_axis=-1)), 0, 255).astype(np.uint8)


REFS = {}


def init():
    z = zipfile.ZipFile(SARDA)
    for n in ("30CM_31A.jpg", "31A.jpg"):
        REFS[n] = rgb_bytes(z.read(PFX + n))


def work(an):
    a = rgb_file(os.path.join(T4, "aerial_downsample", an))
    arch = rgb_file(os.path.join(T4, "colour_normalized", "normalized_" + an))
    ctrl = rgb_bytes(jpeg_bytes(cn(a, REFS["30CM_31A.jpg"])))
    jb = jpeg_bytes(cn(a, REFS["31A.jpg"]))
    p = os.path.join(OUT, "normalized_" + an)
    open(p, "wb").write(jb)
    dec = rgb_file(p)
    return dict(name="normalized_" + an, control_identical=bool(np.array_equal(ctrl, arch)),
                control_max_abs=int(np.abs(ctrl.astype(int) - arch.astype(int)).max()),
                file_sha256=hashlib.sha256(jb).hexdigest(), rgb_sha256=hashlib.sha256(dec.tobytes()).hexdigest(),
                mean_abs_vs_archived=float(np.abs(dec.astype(int) - arch.astype(int)).mean()),
                mean_rgb=[round(float(dec[..., c].mean()), 3) for c in range(3)])


def main():
    arch = sorted(n for n in os.listdir(os.path.join(T4, "colour_normalized")) if not n.startswith("._"))
    aer = set(n for n in os.listdir(os.path.join(T4, "aerial_downsample")) if not n.startswith("._"))
    assert len(arch) == 8730 and all(n.startswith("normalized_") for n in arch)
    names = [n[len("normalized_"):] for n in arch]
    assert set(names) <= aer and len(aer) == 8748
    os.makedirs(OUT, exist_ok=True)
    with Pool(8, initializer=init) as p:
        rows = p.map(work, names, chunksize=64)
    D = pd.DataFrame(rows)
    D.drop(columns=["mean_rgb"]).to_csv("results/S3_cn_files.csv.gz", index=False)
    m = np.array(D["mean_rgb"].tolist())
    res = dict(skimage=skv, pillow=Image.__version__, n_members=len(D), aerial_without_cn=len(aer) - len(names),
               control_reference="30CM_31A.jpg", control_identical=int(D.control_identical.sum()),
               control_max_abs=int(D.control_max_abs.max()), reference="31A.jpg",
               new_bank_mean_RGB=[round(float(v), 2) for v in m.mean(0)],
               new_vs_archived_mean_abs_median=float(D.mean_abs_vs_archived.median()),
               n_distinct_rgb=int(D.rgb_sha256.nunique()),
               listing_identical_to_archived=sorted(os.listdir(OUT)) == arch)
    res["PASS"] = bool(res["control_identical"] == 8730 and res["listing_identical_to_archived"])
    json.dump(res, open("results/S3_cn.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["PASS"] else 6)


if __name__ == "__main__":
    main()
