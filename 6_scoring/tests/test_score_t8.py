"""TASK-008 unit tests for the new pieces of the scorer and QC (hand-built inputs)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))


def test_heldout_accuracy_parse(tmp_path):
    import score_t8
    rep = ("              precision    recall  f1-score   support\n\n    nonwhale       1.00      0.98      0.99       624\n"
           "       whale       0.98      1.00      0.99       624\n\n    accuracy                           0.99      1248\n")
    p = tmp_path / "r.json"
    p.write_text(json.dumps(dict(test_report_phase2=rep)))
    assert score_t8.heldout_accuracy(str(p)) == 0.99
    assert score_t8.heldout_accuracy(str(tmp_path / "missing.json")) is None


def test_softmax64_and_tolerance():
    import z_qc8
    z = np.array([[0.0, 0.0], [10.0, -10.0], [-3.0, 2.5]], np.float32)
    p = z_qc8.softmax64(z)
    assert np.allclose(p.sum(1), 1) and p[0, 1] == 0.5 and p[1, 0] > p[1, 1]
    q = p.astype(np.float32).copy()
    assert np.abs(z_qc8.softmax64(z) - q).max() <= z_qc8.TOL
    q[2, 1] += 2e-6
    assert np.abs(z_qc8.softmax64(z) - q.astype(np.float64)).max() > z_qc8.TOL
