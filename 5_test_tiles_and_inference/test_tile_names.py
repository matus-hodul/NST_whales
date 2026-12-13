"""Synthetic test for build_tile_names.py (made-up tile names and scores, no real data).
Run: python -m pytest -q test_tile_names.py   (Python 3.12 with the packages in requirements/cpu_env_sdb.txt)"""
import json
import os
import runpy

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["downaerial", "CN15", "nst30", "bas", "BASchips_filtered"]


def _write(root, order_last=None):
    names = [f"({10.0 + i * 0.001}, {-20.0 - i * 0.002})abc{i}.png" for i in range(6)]
    val = os.path.join(root, "new_model", "Validation")
    os.makedirs(os.path.join(val, "FINAL_DATA"))
    os.makedirs(os.path.join(root, "new_model", "Paper_3_Processing", "Experiments", "BAS_chips_filtered"))
    pd.DataFrame({"filename": names, "lat": [10.0 + i * 0.001 for i in range(6)],
                  "lon": [-20.0 - i * 0.002 for i in range(6)]}).to_csv(os.path.join(val, "tiles_1_coordinates.csv"))
    for k, key in enumerate(KEYS):
        w = [0.1 * i + 0.01 * k for i in range(6)]
        rows = [dict(image=n, model_output=f"{{'nonwhale': np.float32({1 - x!r}), 'whale': np.float32({x!r})}}")
                for n, x in zip(names, w)]
        if key == order_last:
            rows = rows[::-1]                     # a file in another row order is re-ordered to the first file
        d = (os.path.join(root, "new_model", "Paper_3_Processing", "Experiments", "BAS_chips_filtered")
             if key == "BASchips_filtered" else os.path.join(val, "FINAL_DATA"))
        pd.DataFrame(rows).to_csv(os.path.join(d, f"classification_results_{key}.csv"), index=False)
    return names


def test_build(tmp_path, monkeypatch):
    names = _write(str(tmp_path / "x"), order_last="bas")
    p = tmp_path / "paths.json"
    p.write_text(json.dumps({"original_new_model_extract_root": str(tmp_path / "x")}))
    monkeypatch.setenv("NST_WHALES_PATHS", str(p))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(os.path.join(HERE, "build_tile_names.py"), run_name="__main__")
    z = np.load("cache/scores.npz", allow_pickle=True)
    assert list(z["image"]) == names
    assert np.allclose(z["lat"], [10.0 + i * 0.001 for i in range(6)], rtol=0, atol=1e-12)
    for k, key in enumerate(KEYS):
        assert z[key].dtype == np.float32
        assert np.array_equal(z[key], np.array([0.1 * i + 0.01 * k for i in range(6)], dtype=np.float64).astype(np.float32))
    assert z["e"].shape == (6,) and np.all(np.isfinite(z["n"]))
    qc = json.load(open("results/tile_names_qc.json"))
    assert qc["scores_bas"]["same_order_as_first"] is False
    assert qc["coords_max_abs_diff_vs_tiles_1_coordinates"] < 1e-9
