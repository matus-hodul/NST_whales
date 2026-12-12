"""Tests for cyclegan.py (RUN_LOG §9.2). Container, CPU: python tests/test_cyclegan.py (also pytest-compatible).
Expected values are independent of the implementation: Zhu et al.'s printed parameter counts (resnet_6blocks 7.837 M,
basic D 2.765 M), PyTorch ConvTranspose2d index arithmetic, hand-computed losses and lr factors, and the bitwise
equality of an uninterrupted run with an interrupted-and-resumed run (separate processes, as in production)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import cyclegan as cg  # noqa: E402
import tensorflow as tf  # noqa: E402


def test_param_counts():
    g, d = cg.build_generator("g"), cg.build_discriminator("d")
    assert cg.n_params(g) == 7837699, cg.n_params(g)          # resnet_6blocks, hand count (no IN parameters)
    assert cg.n_params(d) == 2764737, cg.n_params(d)          # Zhu prints "Total number of parameters : 2.765 M"
    assert f"{cg.n_params(d) / 1e6:.3f}" == "2.765"
    g9 = cg.build_generator("g9", n_blocks=9)                 # Zhu prints 11.378 M for the default resnet_9blocks
    assert f"{cg.n_params(g9) / 1e6:.3f}" == "11.378", cg.n_params(g9)


def test_init_distinct_and_seeded():
    """Every conv kernel gets its own draw (no shared seed); N(0, 0.02); biases 0; reproducible under the same seed."""
    import keras
    keras.utils.set_random_seed(1337)
    g = cg.build_generator("gi")
    ks = [w.numpy() for w in g.weights if w.name.endswith("kernel") and tuple(w.shape) == (3, 3, 256, 256)]
    assert len(ks) == 12
    assert all(not np.array_equal(ks[0], k) for k in ks[1:])
    assert abs(float(ks[0].std()) - 0.02) < 0.001 and abs(float(ks[0].mean())) < 0.001
    assert all(not w.numpy().any() for w in g.weights if w.name.endswith("bias"))
    keras.utils.set_random_seed(1337)
    g2 = cg.build_generator("gi2")
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(g.weights, g2.weights))


def test_shapes_and_range():
    g, d = cg.build_generator("g2"), cg.build_discriminator("d2")
    x = tf.random.uniform((1, 112, 112, 3), -1, 1, seed=1)
    y = g(x)
    assert y.shape == (1, 112, 112, 3)
    assert float(tf.reduce_max(tf.abs(y))) <= 1.0
    assert d(x).shape == (1, 12, 12, 1)
    assert g(tf.zeros((1, 32, 32, 3))).shape == (1, 32, 32, 3)


def test_transposed_conv_matches_pytorch_indexing():
    """ConvTranspose2d(k3, s2, p1, output_padding 1): full[i*2+k] += x[i] w[k]; output = full[1 : 1 + 2n]."""
    n, k = 4, 3
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, n)).astype(np.float32)
    w = rng.normal(size=(k, k)).astype(np.float32)
    full = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
    for i in range(n):
        for j in range(n):
            full[2 * i:2 * i + k, 2 * j:2 * j + k] += x[i, j] * w
    ref = full[1:1 + 2 * n, 1:1 + 2 * n]
    inp = tf.keras.Input((n, n, 1)) if hasattr(tf, "keras") else None
    import keras
    inp = keras.Input((n, n, 1))
    ct = keras.layers.Conv2DTranspose(1, 3, strides=2, padding="valid", use_bias=False)
    out = keras.layers.Cropping2D(((1, 0), (1, 0)))(ct(inp))
    m = keras.Model(inp, out)
    ct.kernel.assign(w.reshape(k, k, 1, 1))
    got = m(x.reshape(1, n, n, 1)).numpy()[0, :, :, 0]
    assert got.shape == (2 * n, 2 * n)
    assert np.allclose(got, ref, atol=1e-5), np.abs(got - ref).max()


def test_instance_norm():
    x = tf.constant(np.arange(2 * 3 * 3 * 2, dtype=np.float32).reshape(2, 3, 3, 2))
    y = cg.InstanceNorm()(x).numpy()
    a = x.numpy()[1, :, :, 0]
    ref = (a - a.mean()) / np.sqrt(a.var() + 1e-5)                # biased variance, as PyTorch
    assert np.allclose(y[1, :, :, 0], ref, atol=1e-5)


def test_losses():
    assert abs(float(cg.mse(tf.fill((1, 12, 12, 1), 0.5), 1.0)) - 0.25) < 1e-7
    assert abs(float(cg.mse(tf.fill((1, 12, 12, 1), 0.5), 0.0)) - 0.25) < 1e-7
    assert abs(float(cg.l1(tf.fill((1, 2, 2, 3), 0.25), tf.fill((1, 2, 2, 3), -0.5))) - 0.75) < 1e-7
    assert cg.LAMBDA_CYC == 10.0 and cg.LAMBDA_CYC * cg.LAMBDA_IDT == 5.0


def test_lr_factor():
    assert cg.lr_factor(0) == 1.0 and cg.lr_factor(99) == 1.0
    assert abs(cg.lr_factor(100) - 100 / 101) < 1e-12
    assert abs(cg.lr_factor(199) - 1 / 101) < 1e-12


def test_pool():
    rng = np.random.default_rng(3)
    p = cg.ImagePool(50)
    imgs = [np.full((1, 2, 2, 3), i, np.float32) for i in range(200)]
    for i in range(50):
        assert p.query(imgs[i], rng) is imgs[i]
    n_new = 0
    for i in range(50, 200):
        before = {float(a[0, 0, 0, 0]) for a in p.images}
        r = p.query(imgs[i], rng)
        v = float(r[0, 0, 0, 0])
        assert v == i or v in before
        n_new += v == i
        assert len(p.images) == 50
    assert 40 < n_new < 110                                   # p = 0.5 of 150


def test_nonconvergence():
    h = [dict(cyc_A=1.0 / (i + 1), cyc_B=0.0) for i in range(40)]
    assert not cg.nonconvergence(h)
    h2 = [dict(cyc_A=1.0, cyc_B=0.0)] * 5 + [dict(cyc_A=0.5, cyc_B=0.0)] + [dict(cyc_A=0.6, cyc_B=0.0)] * 20
    assert cg.nonconvergence(h2)
    assert not cg.nonconvergence(h2[:-1])


def _tiny_data(d):
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (5, 32, 32, 3), dtype=np.uint8)
    chips = np.zeros((3, 40, 40, 3), np.uint8)
    hw = np.array([[40, 36], [33, 40], [32, 32]])
    for i, (h, w) in enumerate(hw):
        chips[i, :h, :w] = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    water = rng.integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
    np.savez(os.path.join(d, "a.npz"), images=a, names=np.array([f"a{i}" for i in range(5)]))
    np.savez(os.path.join(d, "b.npz"), chips=chips, chip_hw=hw, water=water)


def _run(d, out, stop):
    cmd = [sys.executable, os.path.join(HERE, "cyclegan.py"), "--data-a", os.path.join(d, "a.npz"), "--data-b",
           os.path.join(d, "b.npz"), "--out", out, "--epochs-const", "2", "--epochs-decay", "2",
           "--stop-after-epoch", str(stop)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, "STDOUT " + r.stdout[-1000:] + " STDERR " + r.stderr[-1500:]
    return r.stdout


def test_resume_exact():
    with tempfile.TemporaryDirectory(dir=os.path.join(HERE, "cache")) as d:
        _tiny_data(d)
        s, r = os.path.join(d, "straight"), os.path.join(d, "resumed")
        _run(d, s, 3)                                         # epochs 1-3 in one process
        _run(d, r, 1)                                         # epoch 1, exit
        o = _run(d, r, 3)                                     # restore, epochs 2-3
        assert "resumed at epoch 1" in o
        zs, zr = np.load(os.path.join(s, "ckpt_latest.npz")), np.load(os.path.join(r, "ckpt_latest.npz"))
        assert sorted(zs.files) == sorted(zr.files)
        ds = [h["digest"][:12] for h in json.loads(str(zs["history"]))]
        dr = [h["digest"][:12] for h in json.loads(str(zr["history"]))]
        assert ds == dr, f"per-epoch digests straight {ds} resumed {dr}"
        for k in zs.files:
            if k == "history":
                hs, hr = json.loads(str(zs[k])), json.loads(str(zr[k]))
                for a, b in zip(hs, hr):
                    a.pop("epoch_s"), b.pop("epoch_s")
                assert hs == hr, (hs, hr)
            else:
                assert zs[k].dtype == zr[k].dtype and np.array_equal(zs[k], zr[k]), k
        hs = json.loads(str(zs["history"]))
        assert len(hs) == 3 and [h["epoch"] for h in hs] == [1, 2, 3]
        assert [h["lr_factor"] for h in hs] == [1.0, 1.0, 1 - 1 / 3]
        assert zs["pool_A"].shape == (15, 1, 32, 32, 3) and zs["pool_B"].shape == (15, 1, 32, 32, 3)   # 3 x 5 iters
        print("resume digest", hs[-1]["digest"][:16])


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("PASS", name, flush=True)
        except Exception as ex:  # noqa: BLE001
            fails += 1
            print("FAIL", name, repr(ex)[:3000], flush=True)
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)


def test_divergence():
    base = dict(G_A=1.0, G_B=1.0, idt_A=0.1, idt_B=0.1, D_A=0.1, D_B=0.1)
    mk = lambda cs: [dict(base, cyc_A=c, cyc_B=0.0) for c in cs]
    assert not cg.divergence(mk([2.0] * 5))
    assert not cg.divergence(mk([2.0] * 20 + [1.0] * 30 + [1.4] * 10))   # plateau above minimum: no stop
    assert cg.divergence(mk([2.0] * 20 + [1.0] * 30 + [1.6] * 10))       # mean 1.6 > 1.5 x 1.0
    h = mk([1.0] * 3); h[-1]["D_B"] = float("nan")
    assert cg.divergence(h)
