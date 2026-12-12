"""Weights check (RM §6): the supplied VGG16 ImageNet notop file, loaded as VGG16(weights=<file>), must equal block1-block4
conv kernels and biases of every archived .keras model bitwise. Container, CPU. Block5 compared as a diagnostic only
(fine-tuned in phase 2, expected to differ). -> results/weights_check.json"""
import glob
import hashlib
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import keras  # noqa: E402
import numpy as np  # noqa: E402

# Paths: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic unchanged.
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
WF = _P.get("vgg16_weights_notop_h5", "<VGG16_WEIGHTS_NOTOP_H5>")
ARCH = _P.get("original_model_archive_dir", "<ORIGINAL_MODEL_ARCHIVE_DIR>")

raw = open(WF, "rb").read()
out = dict(file=WF, md5=hashlib.md5(raw).hexdigest(), sha256=hashlib.sha256(raw).hexdigest(),
           md5_expected="6d6bbae143d832006294945121d1f1fc", keras=keras.__version__)
out["md5_ok"] = out["md5"] == out["md5_expected"]
base = keras.applications.VGG16(weights=WF, include_top=False, input_tensor=keras.Input((224, 224, 3)))
ref = {l.name: [np.asarray(w) for w in l.get_weights()] for l in base.layers if l.name.startswith("block") and "conv" in l.name}
B14 = [n for n in ref if n[:6] in ("block1", "block2", "block3", "block4")]
models = sorted(glob.glob(os.path.join(ARCH, "**", "*.keras"), recursive=True))
out["n_models"], out["models"] = len(models), {}
for p in models:
    m = keras.saving.load_model(p, compile=False)
    lw = {l.name: [np.asarray(w) for w in l.get_weights()] for l in m.layers}
    eq = {n: all(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))
                 for a, b in zip(ref[n], lw[n])) for n in ref}
    out["models"][os.path.relpath(p, ARCH)] = dict(block1_4_bitwise_equal=all(eq[n] for n in B14),
                                                   block5_equal={n: eq[n] for n in ref if n.startswith("block5")},
                                                   failed_layers=[n for n in B14 if not eq[n]])
    print(os.path.basename(p), out["models"][os.path.relpath(p, ARCH)]["block1_4_bitwise_equal"], flush=True)
    del m
    keras.backend.clear_session()
out["n_conv_layers_checked_per_model"] = len(B14)
out["PASS"] = out["md5_ok"] and len(models) == 13 and all(v["block1_4_bitwise_equal"] for v in out["models"].values())
json.dump(out, open("results/weights_check.json", "w"), indent=1)
print("PASS" if out["PASS"] else "FAIL", out["md5"], out["sha256"])
