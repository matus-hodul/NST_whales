"""TASK-008 S2 unit tests for prep.py. resize tests run where cv2 exists (envs/pdfmath); preprocess tests where Keras
exists (container). Each half is skipped in the other environment."""
import os
import sys

import importlib
import importlib.util

import numpy as np


def _need(mod):
    """pytest.importorskip without needing pytest (envs/pdfmath has none): skip under pytest, plain return otherwise."""
    if importlib.util.find_spec(mod) is None:
        try:
            import pytest
            pytest.skip(f"{mod} not in this environment")
        except ImportError:
            return None
        return None
    return importlib.import_module(mod)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import prep  # noqa: E402


def test_resize224_bilinear_any_size():
    cv2 = _need("cv2")
    if cv2 is None:
        return
    rng = np.random.default_rng(0)
    for h, w in ((112, 112), (149, 131), (442, 370)):
        x = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        y = prep.resize224(x)
        assert y.shape == (224, 224, 3) and y.dtype == np.uint8
        assert np.array_equal(y, cv2.resize(x, (224, 224)))                   # INTER_LINEAR = cv2 default
        assert not np.array_equal(y, cv2.resize(x, (224, 224), interpolation=cv2.INTER_NEAREST))


def test_preprocess_bgr_mean_copy_and_batch():
    if _need("keras") is None:
        return
    x = np.zeros((2, 4, 4, 3), np.uint8)
    x[..., 0], x[..., 1], x[..., 2] = 10, 20, 30                                 # R, G, B
    x0 = x.copy()
    y = prep.preprocess(x)
    assert y.dtype == np.float32 and np.array_equal(x, x0)                      # input untouched
    np.testing.assert_array_equal(y[0, 0, 0], np.float32([30 - 103.939, 20 - 116.779, 10 - 123.68]))
    assert np.array_equal(prep.preprocess(x[1]), y[1])                            # single = batch
