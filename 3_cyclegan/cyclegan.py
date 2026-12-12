"""TASK-004 Part B2: CycleGAN (Zhu et al. 2017), own TF/Keras implementation (RUN_LOG §9.2). Verified TF container.
No downloaded code or weights. ResNet generator (6 blocks), 70x70 PatchGAN, instance norm (no affine), LSGAN, cycle 10,
identity 5, Adam 2e-4 (beta1 0.5), batch 1, image pool 50, 100 constant + 100 linearly decaying epochs.

Exact checkpoint/resume: at the end of every epoch all model and optimizer variables, the NumPy generator state (the only
source of randomness after initialisation: data order, crops, flips, pool), both image pools and the history are saved
atomically to <out>/ckpt_latest.npz; a new call restores them and continues. A call stops at an epoch boundary when the
time budget would be exceeded.

Usage: python cyclegan.py --data-a cache/B1_domainA.npz --data-b cache/B1_domainB.npz --out models/cyclegan
       [--losses-csv results/B2_cyclegan_losses.csv] [--budget 3300] [--epochs-const 100] [--epochs-decay 100]
       [--max-iters N] [--stop-after-epoch N] [--seed 1337]
Exit codes: 0 progress or done (<out>/done.json written when the last epoch is complete); 5 non-convergence STOP."""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import tensorflow as tf
import keras
from keras import layers

def INIT():
    """A fresh N(0, 0.02) initializer per layer, created after keras.utils.set_random_seed: Keras 3 fixes an unseeded
    initializer's seed from Python `random` at construction, and one shared instance would give every same-shaped
    layer identical weights."""
    return keras.initializers.RandomNormal(0.0, 0.02)
ZERO = keras.initializers.Zeros()
LR, BETA1, BETA2, EPS = 2e-4, 0.5, 0.999, 1e-8
LAMBDA_CYC, LAMBDA_IDT = 10.0, 0.5            # identity weight = 0.5 * 10 = 5 (Zhu: lambda_identity * lambda_A/B)
POOL_SIZE = 50
SNAP_EPOCHS = (50, 100, 150, 200)


# ----------------------------------------------------------------------------------------------- layers and models
class InstanceNorm(layers.Layer):
    """nn.InstanceNorm2d(affine=False, track_running_stats=False): per sample and channel over H, W; biased variance."""
    def __init__(self, eps=1e-5, **kw):
        super().__init__(**kw)
        self.eps = eps

    def call(self, x):
        mean, var = tf.nn.moments(x, axes=[1, 2], keepdims=True)
        return (x - mean) * tf.math.rsqrt(var + self.eps)


class ReflectPad(layers.Layer):
    def __init__(self, p, **kw):
        super().__init__(**kw)
        self.p = p

    def call(self, x):
        p = self.p
        return tf.pad(x, [[0, 0], [p, p], [p, p], [0, 0]], mode="REFLECT")


def conv(ch, k, s=1, name=None):
    return layers.Conv2D(ch, k, strides=s, padding="valid", use_bias=True, kernel_initializer=INIT(),
                         bias_initializer=ZERO, name=name)


def build_generator(name, ngf=64, n_blocks=6):
    """Zhu ResnetGenerator (resnet_6blocks, norm=instance, no dropout, padding_type=reflect)."""
    inp = keras.Input((None, None, 3))
    x = ReflectPad(3)(inp)
    x = layers.ReLU()(InstanceNorm()(conv(ngf, 7)(x)))
    for mult in (1, 2):                                            # d128, d256: k3 s2, zero pad 1
        x = layers.ZeroPadding2D(1)(x)
        x = layers.ReLU()(InstanceNorm()(conv(ngf * mult * 2, 3, 2)(x)))
    for _ in range(n_blocks):
        y = ReflectPad(1)(x)
        y = layers.ReLU()(InstanceNorm()(conv(ngf * 4, 3)(y)))
        y = ReflectPad(1)(y)
        y = InstanceNorm()(conv(ngf * 4, 3)(y))
        x = layers.Add()([x, y])
    for ch in (ngf * 2, ngf):                                      # ConvTranspose2d(k3, s2, p1, output_padding 1)
        x = layers.Conv2DTranspose(ch, 3, strides=2, padding="valid", use_bias=True, kernel_initializer=INIT(),
                                   bias_initializer=ZERO)(x)       # (n-1)*2+3 = 2n+1
        x = layers.Cropping2D(((1, 0), (1, 0)))(x)                 # PyTorch keeps full-output indices 1..2n
        x = layers.ReLU()(InstanceNorm()(x))
    x = ReflectPad(3)(x)
    out = layers.Activation("tanh")(conv(3, 7)(x))
    return keras.Model(inp, out, name=name)


def build_discriminator(name, ndf=64):
    """Zhu NLayerDiscriminator (basic, n_layers=3, kw 4, padw 1, instance norm, LeakyReLU 0.2)."""
    inp = keras.Input((None, None, 3))
    x = layers.LeakyReLU(0.2)(conv(ndf, 4, 2)(layers.ZeroPadding2D(1)(inp)))
    for ch, s in ((ndf * 2, 2), (ndf * 4, 2), (ndf * 8, 1)):
        x = layers.LeakyReLU(0.2)(InstanceNorm()(conv(ch, 4, s)(layers.ZeroPadding2D(1)(x))))
    out = conv(1, 4, 1)(layers.ZeroPadding2D(1)(x))
    return keras.Model(inp, out, name=name)


def n_params(m):
    return int(sum(np.prod(v.shape) for v in m.weights))


# ----------------------------------------------------------------------------------------------- helpers
def lr_factor(e, n_const=100, n_decay=100):
    """0-based epoch e: 1 for e < n_const, then linear decay (Zhu lambda rule)."""
    return 1.0 - max(0, e + 1 - n_const) / float(n_decay + 1)


def mse(x, target):
    return tf.reduce_mean(tf.square(x - target))


def l1(a, b):
    return tf.reduce_mean(tf.abs(a - b))


class ImagePool:
    """Zhu ImagePool (pool_size 50, batch 1). Randomness from the given NumPy generator."""
    def __init__(self, size=POOL_SIZE):
        self.size, self.images = size, []

    def query(self, img, rng):
        if self.size == 0:
            return img
        if len(self.images) < self.size:
            self.images.append(img.copy())
            return img
        if rng.random() > 0.5:
            i = int(rng.integers(0, self.size))
            tmp = self.images[i].copy()
            self.images[i] = img.copy()
            return tmp
        return img

    def state(self):
        return np.stack(self.images) if self.images else np.zeros((0,), np.float32)

    def load(self, arr):
        self.images = [a.copy() for a in arr] if arr.ndim > 1 else []     # stored items are (1, S, S, 3)


def dihedral(x, rng):
    x = np.rot90(x, int(rng.integers(0, 4)))
    if rng.random() < 0.5:
        x = x[:, ::-1]
    return x


def to_input(u8):
    return (np.ascontiguousarray(u8, dtype=np.float32) / 127.5 - 1.0)[None]


class Data:
    """Domain A: uint8 (nA, S, S, 3). Domain B: chips (padded uint8 + sizes) then water tiles (S x S)."""
    def __init__(self, a_npz, b_npz):
        za, zb = np.load(a_npz), np.load(b_npz)
        self.A = za["images"]
        self.S = self.A.shape[1]
        self.chips, self.chip_hw, self.water = zb["chips"], zb["chip_hw"], zb["water"]
        self.nA, self.nC, self.nW = len(self.A), len(self.chips), len(self.water)
        self.nB = self.nC + self.nW
        assert self.water.shape[1:] == (self.S, self.S, 3) and (self.chip_hw >= self.S).all()

    def sample_a(self, i, rng):
        x = self.A[i]
        if rng.random() < 0.5:                                    # Zhu default: random horizontal flip
            x = x[:, ::-1]
        return to_input(x)

    def sample_b(self, rng):
        j = int(rng.integers(0, self.nB))
        if j < self.nC:
            h, w = (int(v) for v in self.chip_hw[j])
            y0, x0 = int(rng.integers(0, h - self.S + 1)), int(rng.integers(0, w - self.S + 1))
            x = self.chips[j, y0:y0 + self.S, x0:x0 + self.S]
        else:
            x = self.water[j - self.nC]
        return to_input(dihedral(x, rng))


# ----------------------------------------------------------------------------------------------- trainer
class CycleGAN:
    def __init__(self, seed=1337):
        keras.utils.set_random_seed(seed)
        self.G_A, self.G_B = build_generator("G_A"), build_generator("G_B")      # G_A: A -> B ; G_B: B -> A
        self.D_A, self.D_B = build_discriminator("D_A"), build_discriminator("D_B")  # D_A judges B ; D_B judges A
        self.gv = self.G_A.trainable_variables + self.G_B.trainable_variables
        self.dv = self.D_A.trainable_variables + self.D_B.trainable_variables
        self.opt_G = keras.optimizers.Adam(LR, beta_1=BETA1, beta_2=BETA2, epsilon=EPS)
        self.opt_D = keras.optimizers.Adam(LR, beta_1=BETA1, beta_2=BETA2, epsilon=EPS)
        self.opt_G.build(self.gv)
        self.opt_D.build(self.dv)
        self.pool_A, self.pool_B = ImagePool(), ImagePool()               # fake_A pool (D_B), fake_B pool (D_A)

    @tf.function(reduce_retracing=True)
    def g_step(self, real_A, real_B):
        with tf.GradientTape() as tape:
            fake_B = self.G_A(real_A, training=True)
            rec_A = self.G_B(fake_B, training=True)
            fake_A = self.G_B(real_B, training=True)
            rec_B = self.G_A(fake_A, training=True)
            idt_A = self.G_A(real_B, training=True)
            idt_B = self.G_B(real_A, training=True)
            loss_idt_A = l1(idt_A, real_B) * LAMBDA_CYC * LAMBDA_IDT
            loss_idt_B = l1(idt_B, real_A) * LAMBDA_CYC * LAMBDA_IDT
            loss_G_A = mse(self.D_A(fake_B, training=True), 1.0)
            loss_G_B = mse(self.D_B(fake_A, training=True), 1.0)
            loss_cyc_A = l1(rec_A, real_A) * LAMBDA_CYC
            loss_cyc_B = l1(rec_B, real_B) * LAMBDA_CYC
            loss_G = loss_G_A + loss_G_B + loss_cyc_A + loss_cyc_B + loss_idt_A + loss_idt_B
        grads = tape.gradient(loss_G, self.gv)
        self.opt_G.apply_gradients(zip(grads, self.gv))
        return fake_A, fake_B, tf.stack([loss_G_A, loss_G_B, loss_cyc_A, loss_cyc_B, loss_idt_A, loss_idt_B])

    @tf.function(reduce_retracing=True)
    def d_step(self, real_A, real_B, pooled_fake_A, pooled_fake_B):
        with tf.GradientTape() as tape:
            loss_D_A = 0.5 * (mse(self.D_A(real_B, training=True), 1.0) + mse(self.D_A(pooled_fake_B, training=True), 0.0))
            loss_D_B = 0.5 * (mse(self.D_B(real_A, training=True), 1.0) + mse(self.D_B(pooled_fake_A, training=True), 0.0))
            loss_D = loss_D_A + loss_D_B
        grads = tape.gradient(loss_D, self.dv)
        self.opt_D.apply_gradients(zip(grads, self.dv))
        return tf.stack([loss_D_A, loss_D_B])

    def set_lr(self, f):
        self.opt_G.learning_rate.assign(LR * f)
        self.opt_D.learning_rate.assign(LR * f)

    def run_epoch(self, data, rng, max_iters=None):
        n = max(data.nA, data.nB)
        if max_iters:
            n = min(n, max_iters)
        perm = rng.permutation(data.nA)
        acc = np.zeros(8, np.float64)
        for it in range(n):
            ra = data.sample_a(int(perm[it % data.nA]), rng)
            rb = data.sample_b(rng)
            fa, fb, lg = self.g_step(tf.constant(ra), tf.constant(rb))
            pfb = self.pool_B.query(fb.numpy(), rng)
            pfa = self.pool_A.query(fa.numpy(), rng)
            ld = self.d_step(tf.constant(ra), tf.constant(rb), tf.constant(pfa), tf.constant(pfb))
            acc[:6] += lg.numpy()
            acc[6:] += ld.numpy()
        return acc / n, n

    # --- state
    def groups(self):
        return {"G_A": self.G_A.weights, "G_B": self.G_B.weights, "D_A": self.D_A.weights, "D_B": self.D_B.weights,
                "opt_G": self.opt_G.variables, "opt_D": self.opt_D.variables}

    def state_arrays(self, rng):
        st = {}
        for g, vs in self.groups().items():
            for i, v in enumerate(vs):
                st[f"{g}__{i:04d}"] = np.asarray(v.numpy())
        st["pool_A"], st["pool_B"] = self.pool_A.state(), self.pool_B.state()
        st["rng_state"] = np.array(json.dumps(rng.bit_generator.state))
        return st

    def load_state(self, z, rng):
        for g, vs in self.groups().items():
            for i, v in enumerate(vs):
                a = z[f"{g}__{i:04d}"]
                assert tuple(a.shape) == tuple(v.shape), (g, i)
                v.assign(a)
        self.pool_A.load(z["pool_A"])
        self.pool_B.load(z["pool_B"])
        rng.bit_generator.state = json.loads(str(z["rng_state"]))


def digest(st):
    h = hashlib.sha256()
    for k in sorted(st):
        a = np.ascontiguousarray(st[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_npz_atomic(path, arrays):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def save_checkpoint(out, st, epoch, history):
    """st = model.state_arrays(rng) whose digest is history[-1]['digest']. Written to a temp file (fsync), then
    latest -> prev and temp -> latest, so a complete checkpoint exists at every moment."""
    st = dict(st)
    st["epoch"] = np.array(epoch)
    st["history"] = np.array(json.dumps(history))
    latest, prev = os.path.join(out, "ckpt_latest.npz"), os.path.join(out, "ckpt_prev.npz")
    tmp = os.path.join(out, "ckpt_new.npz")
    save_npz_atomic(tmp, st)
    if os.path.exists(latest):
        os.replace(latest, prev)
    os.replace(tmp, latest)


def generator_weights(model):
    return {f"{g}__{i:04d}": np.asarray(v.numpy()) for g in ("G_A", "G_B") for i, v in enumerate(model.groups()[g])}


def nonconvergence(history, window=20):
    """True if no epoch among the last `window` has a cycle loss (A+B) below the minimum of all earlier epochs."""
    c = [h["cyc_A"] + h["cyc_B"] for h in history]
    if len(c) <= window:
        return False
    return min(c[-window:]) >= min(c[:-window])


def divergence(history, window=10, factor=1.5):
    """RM L1 rule (2026-12-07): True if any loss is non-finite, or the mean cycle loss (A+B) of the last `window`
    epochs exceeds `factor` x the minimum of all earlier epochs (training falling apart, not a plateau)."""
    if any(not math.isfinite(h[k]) for h in history for k in KEYS):
        return True
    c = [h["cyc_A"] + h["cyc_B"] for h in history]
    if len(c) <= window:
        return False
    return sum(c[-window:]) / window > factor * min(c[:-window])


KEYS = ["G_A", "G_B", "cyc_A", "cyc_B", "idt_A", "idt_B", "D_A", "D_B"]


def write_losses(path, history):
    cols = ["epoch", "lr_factor", "iters"] + KEYS + ["epoch_s", "digest"]
    with open(path + ".tmp", "w") as f:
        f.write(",".join(cols) + "\n")
        for h in history:
            f.write(",".join(str(h[c]) for c in cols) + "\n")
    os.replace(path + ".tmp", path)


def train(args):
    t0 = time.time()
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.config.experimental.enable_op_determinism()
    os.makedirs(args.out, exist_ok=True)
    n_epochs = args.epochs_const + args.epochs_decay
    if os.path.exists(os.path.join(args.out, "done.json")):
        print("already complete", flush=True)
        return 0
    data = Data(args.data_a, args.data_b)
    model = CycleGAN(args.seed)
    rng = np.random.default_rng(args.seed)
    history, start = [], 0
    ck = os.path.join(args.out, "ckpt_latest.npz")
    if not os.path.exists(ck) and os.path.exists(os.path.join(args.out, "ckpt_prev.npz")):
        ck = os.path.join(args.out, "ckpt_prev.npz")           # interrupted between the two renames
    if os.path.exists(ck):
        z = np.load(ck)
        model.load_state(z, rng)
        start, history = int(z["epoch"]), json.loads(str(z["history"]))
        assert digest(model.state_arrays(rng)) == history[-1]["digest"], "restored state digest mismatch"
        print(f"resumed at epoch {start} (digest {history[-1]['digest'][:12]})", flush=True)
    else:
        print(f"fresh start: nA {data.nA} nB {data.nB} (chips {data.nC}, water {data.nW}), size {data.S}; "
              f"params G {n_params(model.G_A)} D {n_params(model.D_A)}", flush=True)
    last = None
    for e in range(start, n_epochs):
        if args.stop_after_epoch is not None and e >= args.stop_after_epoch:
            break
        if last is not None and time.time() - t0 + 1.2 * last > args.budget:
            print(f"budget stop before epoch {e + 1}", flush=True)
            break
        te = time.time()
        f = lr_factor(e, args.epochs_const, args.epochs_decay)
        model.set_lr(f)
        means, n = model.run_epoch(data, rng, args.max_iters)
        rec = dict(epoch=e + 1, lr_factor=f, iters=n, **{k: float(v) for k, v in zip(KEYS, means)})
        rec["epoch_s"] = round(time.time() - te, 2)
        st = model.state_arrays(rng)
        rec["digest"] = digest(st)
        history.append(rec)
        save_checkpoint(args.out, st, e + 1, history)
        if e + 1 in SNAP_EPOCHS or e + 1 == n_epochs:
            save_npz_atomic(os.path.join(args.out, f"G_e{e + 1:03d}.npz"), generator_weights(model))
        if args.losses_csv:
            write_losses(args.losses_csv, history)
        last = time.time() - te
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if args.stop_rule == "plateau" and nonconvergence(history):
            print(f"STOP: cycle loss not decreasing over 20 epochs (epoch {e + 1})", flush=True)
            return 5
        if args.stop_rule == "divergence" and divergence(history):
            print(f"STOP: divergence (non-finite loss or cycle loss > 1.5x earlier minimum) (epoch {e + 1})", flush=True)
            return 5
    if len(history) == n_epochs:
        g = generator_weights(model)
        json.dump(dict(epochs=n_epochs, final_digest=history[-1]["digest"], G_final_sha256=digest(g),
                       finished=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(args.out, "done.json"), "w"), indent=1)
        print("done", flush=True)
    print(f"call elapsed {time.time() - t0:.1f} s; epochs {len(history)}/{n_epochs}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-a", required=True)
    ap.add_argument("--data-b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--losses-csv", default=None)
    ap.add_argument("--budget", type=float, default=3300)
    ap.add_argument("--epochs-const", type=int, default=100)
    ap.add_argument("--epochs-decay", type=int, default=100)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--stop-rule", choices=["plateau", "divergence"], default="plateau")
    sys.exit(train(ap.parse_args()))
