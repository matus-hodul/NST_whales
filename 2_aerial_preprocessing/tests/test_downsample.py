"""Synthetic tests for downsample.py (no real photographs). Needs OpenCV (requirements/cpu_env_opencv.txt).
Run from 2_aerial_preprocessing/: python -m pytest -q tests/test_downsample.py, or python tests/test_downsample.py"""
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import downsample as ds  # noqa: E402


def test_shape_and_constant():
    a = np.full((4334, 4334, 3), (10, 120, 200), np.uint8)
    o = ds.downsample(a)
    assert o.shape == (112, 112, 3) and o.dtype == np.uint8
    assert (o == np.array([10, 120, 200], np.uint8)).all()


def test_bilinear_not_exact_variant():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (1035, 1037, 3), dtype=np.uint8)
    o = ds.downsample(a)
    assert np.array_equal(o, cv2.resize(a, (112, 112), interpolation=cv2.INTER_LINEAR))
    assert o.shape == (112, 112, 3)          # non-square input is resized to 112 x 112 as well


def test_script_and_check():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(os.path.join(t, "padded"))
        os.makedirs(os.path.join(t, "ref"))
        for i in range(3):
            a = rng.integers(0, 256, (600, 600, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(t, "padded", f"pad_{i}.jpg"), a)
            cv2.imwrite(os.path.join(t, "ref", f"pad_{i}.jpg"),
                        cv2.resize(cv2.imread(os.path.join(t, "padded", f"pad_{i}.jpg")), (112, 112),
                                   interpolation=cv2.INTER_LINEAR))
        r = subprocess.run([sys.executable, os.path.join(HERE, "..", "downsample.py"), "--in", "padded", "--out", "images",
                            "--check", "ref"], cwd=t, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "identical 3, not in archive 0, size differs 0, max abs difference 0" in r.stdout


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "ok")
