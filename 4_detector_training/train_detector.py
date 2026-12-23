"""A3 training (task record §3 common recipe + RM L1 decisions §6; RUN_LOG §2.2, §6). Verified TF container (Keras 3.3.2).
Archived notebook cells 3-5 ported: the only changes are the declared port items (images decoded by Pillow outside the
container and fed through the same legacy ImageDataGenerator via .flow(); local VGG16 ImageNet weight file; fresh
inputs per model) and technical settings (op determinism, seed 1337, TF32 off, no XLA, GPU memory growth).

Usage: python train_detector.py --key <model> --tag <run> --phase all|1|2
  all : phase 1 and phase 2 in one process (R1/R2).
  1   : phase 1, then save a phase-boundary checkpoint (all variables, NumPy/Python/TF-context RNG states, iterator
        states, history, counters) and exit.
  2   : restore the checkpoint and continue exactly where the coded notebook continues (warm-up test report,
        reset, unfreeze, new SGD, re-compile, phase 2).
Checks (STOP on failure, exit code 3): visible optimizer updates per phase = coded value; saved counter = coded value
+ one per even epoch (Keras 3.3.2 artefact); phantom step changes no model or optimizer variable (bitwise, every
epoch). Outputs: models/<key>_<tag>.keras, models/<key>_<tag>_weights_sha256.json, results/A3/<key>_<tag>.json.
TASK-008 copy (S2, DEC-008): the generators apply prep.preprocess (keras vgg16.preprocess_input: RGB -> BGR, ImageNet
mean subtracted) as preprocessing_function, after augmentation; the decoded npz holds bilinear (cv2 INTER_LINEAR)
224 x 224 images (decode_t8.py). Nothing else changed; data and bank paths come by argument."""
import argparse
import hashlib
import json
import os
import pickle
import random
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--phase", choices=["all", "1", "2"], default="all")
ap.add_argument("--data", default=None, help="decoded split npz (default cache/train_<key>.npz; Part A2 RUN_LOG §7.2)")
ap.add_argument("--seed", type=int, default=1337, help="training seed for keras.utils.set_random_seed (Part A3 RUN_LOG §8.1)")
args = ap.parse_args()

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import keras  # noqa: E402
from keras.src.legacy.preprocessing.image import ImageDataGenerator  # noqa: E402
from keras.applications import VGG16  # noqa: E402
from keras.layers import Dropout, Flatten, Dense, Input  # noqa: E402
from keras.models import Model  # noqa: E402
from keras.optimizers import SGD  # noqa: E402
from sklearn.metrics import classification_report  # noqa: E402
from tensorflow.python.eager import context as tf_context  # noqa: E402

import prep  # noqa: E402  (TASK-008 S2)

T0 = time.time()
# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic unchanged.
_P = json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
WF = _P.get("vgg16_weights_notop_h5", "<VGG16_WEIGHTS_NOTOP_H5>")
BATCH_SIZE = 90
SEED = args.seed
EPOCHS = (50, 20)
CK = f"models/ckpt_{args.key}_{args.tag}.pkl"
os.makedirs("models", exist_ok=True)
os.makedirs("results/A3", exist_ok=True)

# ----------------------------------------------------------------------------------------- technical settings (L1)
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
tf.config.experimental.enable_tensor_float_32_execution(False)
keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

# ----------------------------------------------------------------------------------------- data (cells 1, 3)
DATA = args.data or f"cache/train_{args.key}.npz"
z = np.load(DATA)
x_train, y_train = z["x_train"], z["y_train"]
x_val, y_val = z["x_val"], z["y_val"]
x_test, y_test = z["x_test"], z["y_test"]
totalTrain, totalVal, totalTest = len(x_train), len(x_val), len(x_test)
classes = ["nonwhale", "whale"]
trainAug = ImageDataGenerator(rotation_range=30, zoom_range=0.15, width_shift_range=0.2, height_shift_range=0.2,
                              shear_range=0.15, horizontal_flip=True, vertical_flip=True, fill_mode="nearest",
                              preprocessing_function=prep.preprocess)                 # TASK-008 S2
valAug = ImageDataGenerator(preprocessing_function=prep.preprocess)                  # TASK-008 S2
mean = np.array([123.68, 116.779, 103.939], dtype="float32")
trainAug.mean = mean
valAug.mean = mean
trainGen = trainAug.flow(x_train, y_train, shuffle=True, batch_size=BATCH_SIZE)
valGen = valAug.flow(x_val, y_val, shuffle=False, batch_size=BATCH_SIZE)
testGen = valAug.flow(x_test, y_test, shuffle=False, batch_size=BATCH_SIZE)
testGen.classes = np.argmax(y_test, axis=1)          # flow_from_directory attribute used by the coded report
testGen.class_indices = {"nonwhale": 0, "whale": 1}
del z

# ----------------------------------------------------------------------------------------- model (cell 4)
baseModel = VGG16(weights=WF, include_top=False, input_tensor=Input(shape=(224, 224, 3)))
headModel = baseModel.output
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(512, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(len(classes), activation="softmax")(headModel)
model = Model(inputs=baseModel.input, outputs=headModel)
for layer in baseModel.layers:
    layer.trainable = False


# ----------------------------------------------------------------------------------------- checks (RM option a)
def coded_visible(n, epochs):
    """Coded recipe under Keras >= 3.10 (and 3.3.2 visibly): odd epochs n//B steps, even epochs the 1 left-over batch."""
    spe, nb = n // BATCH_SIZE, -(-n // BATCH_SIZE)
    assert nb == spe + 1, "N divisible by B: formula not derived for this case"
    return (epochs // 2) * nb + (epochs % 2) * spe


def bits(v):
    a = v.numpy() if hasattr(v, "numpy") else np.asarray(v)
    return a.view(np.uint8).tobytes() if a.dtype != object else pickle.dumps(a)


def classify(path):
    """weight = model weight (trainable or not); momentum / other_optimizer = optimizer variable; rng = seed-generator
    state (not a weight, not an optimizer slot); other = anything else."""
    if path in WEIGHT_PATHS:
        return "weight"
    if path in OPT_PATHS:
        return "momentum" if "momentum" in path else "other_optimizer"
    return "rng" if "seed_generator" in path else "other"


WEIGHT_PATHS, OPT_PATHS = set(), set()


class Checks(keras.callbacks.Callback):
    def __init__(self, phase):
        super().__init__()
        self.phase, self.visible, self.iters, self.phantom_bad, self.epoch_steps = phase, 0, [], [], []
        self.phantom_rng_only, self.changed_detail = [], []
        self._n = 0

    def _vars(self):
        opt = [v for v in self.model.optimizer.variables if "iteration" not in v.path]
        return list(self.model.variables) + opt

    def on_train_begin(self, logs=None):
        WEIGHT_PATHS.clear(); OPT_PATHS.clear()
        WEIGHT_PATHS.update(v.path for v in self.model.weights)
        OPT_PATHS.update(v.path for v in self.model.optimizer.variables)

    def on_epoch_begin(self, epoch, logs=None):
        self._n = 0

    def on_train_batch_end(self, batch, logs=None):
        self.visible += 1
        self._n += 1
        self.snap = [tf.identity(v.value) for v in self._vars()]

    def on_epoch_end(self, epoch, logs=None):
        cur = self._vars()
        changed = []
        for a, b in zip(self.snap, cur):
            if not bool(tf.reduce_all(tf.equal(tf.bitcast(tf.reshape(a, [-1]), tf.uint8),
                                               tf.bitcast(tf.reshape(b.value, [-1]), tf.uint8)))):
                d = np.abs(np.asarray(b.numpy(), np.float64) - np.asarray(a.numpy(), np.float64))
                changed.append(dict(path=b.path, dtype=str(b.dtype), n_changed=int((d != 0).sum()),
                                    max_abs=float(d.max()), before=a.numpy().ravel()[:4].tolist(),
                                    after=b.numpy().ravel()[:4].tolist()))
        self.changed_detail.append(dict(epoch=epoch, changed=changed))
        kinds = {classify(c["path"]) for c in changed}
        if kinds & {"weight", "momentum", "other_optimizer", "other"}:
            self.phantom_bad.append(epoch)
        elif changed:
            self.phantom_rng_only.append(epoch)
        self.iters.append(int(self.model.optimizer.iterations.numpy()))
        self.epoch_steps.append(self._n)


class ValReset(keras.callbacks.Callback):
    """Port fix (L1, RUN_LOG §6.3): Keras >= 3.4 calls `epoch_iterator.reset()` at the start of every evaluate(), so
    each epoch's validation reads the first validation_steps batches of a fresh iterator (archived Keras 3.10 log:
    val_accuracy in multiples of 1/90). Keras 3.3.2 keeps the cached eval iterator and crashes when it runs dry
    (val_logs None). This callback applies the same reset at on_test_begin (before enumeration). Monitoring only."""
    n = 0

    def on_test_begin(self, logs=None):
        it = getattr(self.model, "_eval_epoch_iterator", None)
        if it is not None:
            it._current_iterator = None
            ValReset.n += 1


def weights_digest(m):
    h = hashlib.sha256()
    for v in m.variables:
        h.update(v.path.encode()); h.update(np.ascontiguousarray(v.numpy()).tobytes())
    return h.hexdigest()


def opt_digest(o):
    h = hashlib.sha256()
    for v in o.variables:
        h.update(v.path.encode()); h.update(np.ascontiguousarray(v.numpy()).tobytes())
    return h.hexdigest()


def it_state(it):
    return dict(index_array=None if it.index_array is None else it.index_array.copy(), batch_index=it.batch_index,
                total_batches_seen=it.total_batches_seen)


def set_it_state(it, s):
    it.index_array, it.batch_index, it.total_batches_seen = s["index_array"], s["batch_index"], s["total_batches_seen"]


def report(tag):
    testGen.reset()
    predIdxs = model.predict(x=testGen, steps=(totalTest // BATCH_SIZE) + 1, verbose=0)
    predIdxs = np.argmax(predIdxs, axis=1)
    r = classification_report(testGen.classes, predIdxs, target_names=testGen.class_indices.keys())
    print(f"[{tag}]\n{r}", flush=True)
    return r


rec = dict(key=args.key, tag=args.tag, data=DATA, phase_arg=args.phase, N_train=totalTrain, N_val=totalVal, N_test=totalTest,
           tf=tf.__version__, keras=keras.__version__, numpy=np.__version__, seed=SEED, batch=BATCH_SIZE,
           gpus=[d.name for d in tf.config.list_physical_devices("GPU")], tf32=False, jit_compile=False,
           op_determinism=True, checks={}, preparation="TASK-008 S2: prep.preprocess (vgg16.preprocess_input)")
fail = []


def check_phase(ph, cb, epochs):
    exp_vis = coded_visible(totalTrain, epochs)
    exp_cnt = exp_vis + epochs // 2
    c = dict(visible_updates=cb.visible, coded_visible=exp_vis, saved_counter=cb.iters[-1], expected_counter=exp_cnt,
             per_epoch_counter=cb.iters, per_epoch_visible_steps=cb.epoch_steps, phantom_changed_epochs=cb.phantom_bad,
             phantom_rng_state_only_epochs=cb.phantom_rng_only,
             phantom_changed_detail=[d for d in cb.changed_detail if d["changed"]][:4],
             phantom_changed_paths=sorted({c["path"] for d in cb.changed_detail for c in d["changed"]}),
             variable_classes={p: classify(p) for p in sorted(WEIGHT_PATHS | OPT_PATHS)})
    c["visible_ok"] = cb.visible == exp_vis
    c["counter_ok"] = cb.iters[-1] == exp_cnt
    c["phantom_ok"] = not cb.phantom_bad
    rec["checks"][f"phase{ph}"] = c
    for k in ("visible_ok", "counter_ok", "phantom_ok"):
        if not c[k]:
            fail.append(f"phase{ph}:{k}")
    print(f"phase {ph} checks", {k: c[k] for k in c if not k.startswith("per_epoch")}, flush=True)


# ----------------------------------------------------------------------------------------- phase 1 (cell 4-5)
if args.phase in ("all", "1"):
    opt = SGD(learning_rate=1e-4, momentum=0.9)
    model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"], jit_compile=False)
    cb1 = Checks(1)
    print("[INFO] training head...", flush=True)
    H = model.fit(x=trainGen, steps_per_epoch=totalTrain // BATCH_SIZE, validation_data=valGen,
                  validation_steps=totalVal // BATCH_SIZE, epochs=EPOCHS[0], callbacks=[cb1, ValReset()], verbose=2)
    rec["history_phase1"] = {k: [float(x) for x in v] for k, v in H.history.items()}
    check_phase(1, cb1, EPOCHS[0])
    rec["t_phase1_s"] = time.time() - T0
    if args.phase == "1":
        st = dict(vars={v.path: v.numpy() for v in model.variables},
                  np_state=np.random.get_state(), py_state=random.getstate(),
                  tfctx_state=tf_context.context()._rng.getstate(),
                  train_it=it_state(trainGen), val_it=it_state(valGen), test_it=it_state(testGen), rec=rec)
        pickle.dump(st, open(CK, "wb"))
        rec["checkpoint"] = CK
        json.dump(rec, open(f"results/A3/{args.key}_{args.tag}_phase1.json", "w"), indent=1, default=str)
        print("checkpoint saved", CK, "fail" if fail else "ok", flush=True)
        sys.exit(3 if fail else 0)

if args.phase == "2":
    st = pickle.load(open(CK, "rb"))
    opt0 = SGD(learning_rate=1e-4, momentum=0.9)                     # phase-1 compile state, as in the original
    model.compile(loss="binary_crossentropy", optimizer=opt0, metrics=["accuracy"], jit_compile=False)
    byp = {v.path: v for v in model.variables}
    assert set(byp) == set(st["vars"]), "variable set differs from checkpoint"
    for p, a in st["vars"].items():
        byp[p].assign(a)
    np.random.set_state(st["np_state"]); random.setstate(st["py_state"]); tf_context.context()._rng.setstate(st["tfctx_state"])
    set_it_state(trainGen, st["train_it"]); set_it_state(valGen, st["val_it"]); set_it_state(testGen, st["test_it"])
    prev = st["rec"]
    rec["history_phase1"], rec["checks"], rec["t_phase1_s"] = prev["history_phase1"], prev["checks"], prev["t_phase1_s"]
    rec["resumed_from"] = CK
    fail += [f"phase1:{k}" for k in ("visible_ok", "counter_ok", "phantom_ok") if not prev["checks"]["phase1"][k]]

# ----------------------------------------------------------------------------------------- phase 2 (cell 5)
print("[INFO] evaluating after fine-tuning network head...", flush=True)
rec["test_report_phase1"] = report("phase 1")
trainGen.reset()
valGen.reset()
for layer in baseModel.layers[15:]:
    layer.trainable = True
rec["trainable_layers_phase2"] = [l.name for l in baseModel.layers if l.trainable]
print("[INFO] re-compiling model...", flush=True)
opt = SGD(learning_rate=1e-4, momentum=0.9)
model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"], jit_compile=False)
cb2 = Checks(2)
H = model.fit(x=trainGen, steps_per_epoch=totalTrain // BATCH_SIZE, validation_data=valGen,
              validation_steps=totalVal // BATCH_SIZE, epochs=EPOCHS[1], callbacks=[cb2, ValReset()], verbose=2)
rec["history_phase2"] = {k: [float(x) for x in v] for k, v in H.history.items()}
check_phase(2, cb2, EPOCHS[1])
print("[INFO] evaluating after fine-tuning network...", flush=True)
rec["test_report_phase2"] = report("phase 2")
print("[INFO] serializing network...", flush=True)
out = f"models/{args.key}_{args.tag}.keras"
model.save(out)
rec["model_file"] = out
rec["saved_optimizer_iterations"] = int(model.optimizer.iterations.numpy())
rec["weights_sha256"] = weights_digest(model)
rec["optimizer_sha256"] = opt_digest(model.optimizer)
rec["t_total_s"] = time.time() - T0
rec["val_resets_this_process"] = ValReset.n
rec["fail"] = fail
rec["PASS"] = not fail
json.dump(rec, open(f"results/A3/{args.key}_{args.tag}.json", "w"), indent=1, default=str)
print("DONE", out, rec["weights_sha256"], "saved counter", rec["saved_optimizer_iterations"],
      "PASS" if not fail else f"FAIL {fail}", f"{rec['t_total_s']:.0f}s", flush=True)
sys.exit(3 if fail else 0)
