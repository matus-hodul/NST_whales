"""TASK-001 (PROJECT_003) detector-metric library. Specification: task record §5 (fixed).

Pure functions plus loaders. No network, no writes outside the workspace.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Path: read from the JSON file named by NST_WHALES_PATHS (see config/paths.example.json); repository edit, logic
# unchanged. ROOT is the folder holding the extracted original 'new_model' archive (whale-tile labels in
# new_model/Validation/whale_tiles).
import json as _json  # noqa: E402
_P = _json.load(open(os.environ["NST_WHALES_PATHS"])) if "NST_WHALES_PATHS" in os.environ else {}
ROOT = _P.get("original_new_model_extract_root", "<ORIGINAL_NEW_MODEL_EXTRACT_ROOT>")
NM = f"{ROOT}/new_model"
WHALE_TILES_DIR = f"{NM}/Validation/whale_tiles"
TILE_COORDS = f"{NM}/Validation/tiles_1_coordinates.csv"

# key, manuscript name, per-tile file, published curve stem
MODELS = [
    ("downaerial", "Downsampled aerial", f"{NM}/Validation/FINAL_DATA/classification_results_downaerial.csv", "DownAerial"),
    ("CN15", "Colour normalization", f"{NM}/Validation/FINAL_DATA/classification_results_CN15.csv", "ColourNormalization"),
    ("nst30", "NST", f"{NM}/Validation/FINAL_DATA/classification_results_nst30.csv", "NST"),
    ("bas", "Satellite (all)", f"{NM}/Validation/FINAL_DATA/classification_results_bas.csv", "Satellite"),
    ("BASchips_filtered", "Satellite (right whales only)",
     f"{NM}/Paper_3_Processing/Experiments/BAS_chips_filtered/classification_results_BASchips_filtered.csv", "SatelliteRW"),
]
PUBLISHED_DIR = f"{ROOT}/paper3_curves"
FINAL_DATA_DIR = f"{NM}/Validation/FINAL_DATA"

TILE_SIZE_M = 33.6       # 112 px x 0.30 m
UTM_EPSG = 32619         # WGS 84 / UTM zone 19N (L1 projection choice)
BLOCK_M = 1000.0
FLOOR = 0.1              # plotCurves score floor (Step A only)

_WHALE_RE = r"'whale':\s*(?:np\.float32\()?\s*([^,)}\s]+)"
_NONWHALE_RE = r"'nonwhale':\s*(?:np\.float32\()?\s*([^,)}\s]+)"
_COORD_RE = r"^\(\s*([-0-9.eE+]+)\s*,\s*([-0-9.eE+]+)\s*\)"


# ----------------------------------------------------------------------------- loading
def load_scores(path: str) -> pd.DataFrame:
    """Per-tile scores. `whale` as float32 parsed via float64 (== eval(np.float32(<python float>)))."""
    df = pd.read_csv(path, dtype=str)
    w = df["model_output"].str.extract(_WHALE_RE, expand=False)
    nw = df["model_output"].str.extract(_NONWHALE_RE, expand=False)
    if w.isna().any() or nw.isna().any():
        bad = df.loc[w.isna() | nw.isna(), "model_output"].head(3).tolist()
        raise ValueError(f"unparsed model_output in {path}: {bad}")
    out = pd.DataFrame({
        "image": df["image"].to_numpy(),
        "whale": w.astype(np.float64).to_numpy().astype(np.float32),
        "nonwhale": nw.astype(np.float64).to_numpy().astype(np.float32),
    })
    return out


def parse_coords(names) -> tuple[np.ndarray, np.ndarray]:
    m = pd.Series(names).str.extract(_COORD_RE)
    if m.isna().any().any():
        raise ValueError("unparsed tile coordinates")
    return m[0].astype(np.float64).to_numpy(), m[1].astype(np.float64).to_numpy()


def to_utm(lat, lon):
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
    e, n = tr.transform(np.asarray(lon), np.asarray(lat))
    return np.asarray(e), np.asarray(n)


def from_utm(e, n):
    from pyproj import Transformer
    tr = Transformer.from_crs(UTM_EPSG, 4326, always_xy=True)
    lon, lat = tr.transform(np.asarray(e), np.asarray(n))
    return np.asarray(lat), np.asarray(lon)


def unit_of(whale_id: str) -> str:
    return re.sub(r"[AB]$", "", whale_id)


def load_whale_tiles(folder: str = WHALE_TILES_DIR) -> pd.DataFrame:
    """Rows in os.listdir order (as plotCurves). Split exactly as plotCurves does."""
    rows = []
    for i, tile in enumerate(os.listdir(folder)):
        whale_id = tile.split("(")[0]
        tile_filename = "(" + tile.split("(")[1]
        rows.append((i, whale_id, tile_filename, unit_of(whale_id)))
    return pd.DataFrame(rows, columns=["listdir_order", "whale_id", "tile_filename", "unit"])


# ----------------------------------------------------------------------------- Step A
def plotcurves_thresholds() -> np.ndarray:
    return np.array(np.arange(0.01, 1.0, 0.001).tolist(), dtype=np.float64)


def plotcurves_counts(scores32: np.ndarray, image: np.ndarray, wt: pd.DataFrame,
                      thresholds: np.ndarray) -> pd.DataFrame:
    """Exact re-implementation of plotCurves/getCounts.

    scores32: float32 whale scores; image: tile names (same order); wt: whale-tile table in listdir order.
    """
    s = scores32.astype(np.float64)
    s = np.where(s < FLOOR, 0.0, s)
    # whale_id assignment: first match in listdir order (values[0])
    first = wt.drop_duplicates("tile_filename", keep="first").set_index("tile_filename")["whale_id"]
    assigned = pd.Series(image).map(first)            # NaN -> 'none'
    is_none = assigned.isna().to_numpy()
    ids = wt["whale_id"].unique()
    # per-ID max floored score over tiles assigned to that ID (no tiles -> -inf, never TP)
    idmax = pd.Series(s[~is_none]).groupby(assigned[~is_none].to_numpy()).max()
    idmax = np.array([idmax.get(i, -np.inf) for i in ids])
    s_sorted = np.sort(s)
    fp_sorted = np.sort(s[is_none])
    rows = []
    for t in thresholds:
        n = len(s_sorted) - np.searchsorted(s_sorted, t, side="left")      # s >= t
        fp = len(fp_sorted) - np.searchsorted(fp_sorted, t, side="left")
        tp = int(np.sum(idmax >= t))
        rows.append((t, tp, fp, len(ids) - tp, n))
    cd = pd.DataFrame(rows, columns=["threshold", "TP", "FP", "FN", "n_tiles"]).astype(
        {"TP": float, "FP": float, "FN": float, "n_tiles": float})
    with np.errstate(invalid="ignore", divide="ignore"):
        cd["precision"] = cd["TP"] / (cd["TP"] + cd["FP"])
        cd["recall"] = cd["TP"] / (cd["TP"] + cd["FN"])
        cd["F1"] = 2 * cd["precision"] * cd["recall"] / (cd["precision"] + cd["recall"])
    return cd


def peak_f1(cd: pd.DataFrame) -> tuple[float, float]:
    m = cd["F1"].max()
    return float(m), float(cd.loc[cd["F1"] == m, "threshold"].values[0])


# ----------------------------------------------------------------------------- Step B
def neighbour_pairs(e: np.ndarray, n: np.ndarray, r: float = TILE_SIZE_M) -> np.ndarray:
    """All pairs (i<j) with |dE| < r and |dN| < r (strict)."""
    tree = cKDTree(np.c_[e, n])
    pairs = tree.query_pairs(r, p=np.inf, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    i, j = pairs[:, 0], pairs[:, 1]
    keep = (np.abs(e[i] - e[j]) < r) & (np.abs(n[i] - n[j]) < r)
    return pairs[keep].astype(np.int64)


@dataclass
class Scene:
    """Precomputed geometry + labels, model independent."""
    image: np.ndarray        # tile names, canonical order
    e: np.ndarray
    n: np.ndarray
    pairs: np.ndarray        # (m,2) neighbour pairs in canonical index
    wt_tile_idx: np.ndarray  # whale-tile membership rows: tile index
    wt_id_idx: np.ndarray    # ... ID index into ids
    wt_unit_idx: np.ndarray  # ... unit index into units
    ids: np.ndarray
    units: np.ndarray
    id_unit_idx: np.ndarray  # unit index of each ID
    block_of_tile: np.ndarray  # frame-block index of each tile
    block_ij: np.ndarray     # (B,2) grid cell (i,j) of each frame block
    block_grid: np.ndarray   # (i,j) -> frame-block index or -1
    e0: float
    n0: float
    dropped: list
    radius: float
    match: str

    @property
    def n_blocks(self):
        return len(self.block_ij)


def build_scene(image, e, n, wt: pd.DataFrame, match: str = "strict", radius: float = TILE_SIZE_M,
                pairs: np.ndarray | None = None) -> Scene:
    """match: 'strict' (raise if a whale tile is absent), 'exact' (drop absent tiles; recorded in scene.dropped),
    'casefold' (match names case-insensitively; TASK-002 main per RM L1 decision on F2).
    pairs: TASK-002 — precomputed adjacency (true-footprint overlap); if None, TASK-001 centre-distance rule."""
    image = np.asarray(image)
    pos = pd.Series(np.arange(len(image)), index=image)
    wt = wt.copy()
    all_ids = set(wt["whale_id"])
    if match == "casefold":
        low = pd.Series(image, index=pd.Series(image).str.lower())
        wt["tile_filename"] = wt["tile_filename"].map(lambda f: low.get(f.lower(), f))
    missing = ~wt["tile_filename"].isin(pos.index)
    dropped = wt.loc[missing, ["whale_id", "tile_filename"]].values.tolist()
    if missing.any():
        if match == "strict":
            raise ValueError(f"whale tiles missing from per-tile output: {dropped}")
        wt = wt.loc[~missing]
    # IDs and units come from the full label set (an ID whose every tile were absent would stay, always FN)
    ids = np.array(sorted(all_ids))
    units = np.array(sorted({unit_of(i) for i in all_ids}))
    id_ix = {v: k for k, v in enumerate(ids)}
    u_ix = {v: k for k, v in enumerate(units)}
    mem = wt.drop_duplicates(["tile_filename", "whale_id"])
    e0, n0 = float(e.min()), float(n.min())
    bi = np.floor((e - e0) / BLOCK_M).astype(np.int64)
    bj = np.floor((n - n0) / BLOCK_M).astype(np.int64)
    cells, inv = np.unique(np.c_[bi, bj], axis=0, return_inverse=True)
    grid = np.full((cells[:, 0].max() + 1, cells[:, 1].max() + 1), -1, dtype=np.int64)
    grid[cells[:, 0], cells[:, 1]] = np.arange(len(cells))
    id_unit = np.array([u_ix[unit_of(i)] for i in ids])
    return Scene(image=image, e=e, n=n, pairs=neighbour_pairs(e, n, radius) if pairs is None else pairs,
                 wt_tile_idx=pos[mem["tile_filename"]].to_numpy(),
                 wt_id_idx=mem["whale_id"].map(id_ix).to_numpy(),
                 wt_unit_idx=mem["unit"].map(u_ix).to_numpy(),
                 ids=ids, units=units, id_unit_idx=id_unit,
                 block_of_tile=inv.ravel(), block_ij=cells, block_grid=grid, e0=e0, n0=n0,
                 dropped=dropped, radius=radius, match=match)


def block_index(scene: Scene, e, n):
    """Frame-block index of points; -1 if the 1 km cell holds no tile centre (or lies outside the grid)."""
    bi = np.floor((np.asarray(e) - scene.e0) / BLOCK_M).astype(np.int64)
    bj = np.floor((np.asarray(n) - scene.n0) / BLOCK_M).astype(np.int64)
    g = scene.block_grid
    ok = (bi >= 0) & (bj >= 0) & (bi < g.shape[0]) & (bj < g.shape[1])
    out = np.full(len(bi), -1, dtype=np.int64)
    out[ok] = g[bi[ok], bj[ok]]
    return out


class ObjectCounter:
    """Object-level (D1) counting for one model at arbitrary thresholds (score >= t, inclusive)."""

    def __init__(self, scene: Scene, scores32: np.ndarray):
        self.sc = scene
        self.s = scores32.astype(np.float64)
        order = np.argsort(-self.s, kind="stable")            # rank -> tile
        self.order = order
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))                    # tile -> rank
        self.rank = rank
        self.s_desc = self.s[order]
        p = scene.pairs
        ri, rj = rank[p[:, 0]], rank[p[:, 1]]
        emin = np.minimum(self.s[p[:, 0]], self.s[p[:, 1]])
        eo = np.argsort(-emin, kind="stable")
        self.edge_r = np.c_[ri[eo], rj[eo]]
        self.edge_min_desc = emin[eo]
        # whale-tile membership in rank space
        self.wt_rank = rank[scene.wt_tile_idx]
        # per-ID max score (raw) -> found if >= t
        self.id_max = np.full(len(scene.ids), -np.inf)
        np.maximum.at(self.id_max, scene.wt_id_idx, self.s[scene.wt_tile_idx])
        self.is_whale_rank = np.zeros(len(order), bool)
        self.is_whale_rank[self.wt_rank] = True
        self.n_nonfallback_fp = 0

    def _k(self, t):  # number of tiles with s >= t (s_desc descending -> -s_desc ascending)
        return int(np.searchsorted(-self.s_desc, -t, side="right"))

    def components(self, t):
        k = self._k(t)
        m = int(np.searchsorted(-self.edge_min_desc, -t, side="right"))  # edges with both ends >= t
        ed = self.edge_r[:m]
        g = csr_matrix((np.ones(m, np.int8), (ed[:, 0], ed[:, 1])), shape=(k, k))
        ncomp, lab = connected_components(g, directed=False)
        return k, ncomp, lab

    def evaluate(self, t, details=False):
        sc = self.sc
        k, ncomp, lab = self.components(t)
        U, B = len(sc.units), sc.n_blocks
        res = dict(threshold=t, n_pos_tiles=k, n_det=ncomp)
        found_id = self.id_max >= t
        res["found_ids"] = int(found_id.sum())
        found_u = np.bincount(sc.id_unit_idx, weights=found_id.astype(float), minlength=U)
        tp_u = np.zeros(U)
        fp_b = np.zeros(B)
        if k == 0:
            res.update(TP_det=0, FP_det=0, n_TP_multi_id=0, n_TP_multi_unit=0, n_fp_block_fallback=0)
            return (res, tp_u, found_u, fp_b, None) if details else (res, tp_u, found_u, fp_b)
        # whale membership rows that are positive
        pm = self.wt_rank < k
        comp_w = lab[self.wt_rank[pm]]
        id_w = sc.wt_id_idx[pm]
        unit_w = sc.wt_unit_idx[pm]
        tp_comp = np.zeros(ncomp, bool)
        tp_comp[comp_w] = True
        cid = np.unique(np.c_[comp_w, id_w], axis=0) if len(comp_w) else np.zeros((0, 2), int)
        cun = np.unique(np.c_[comp_w, unit_w], axis=0) if len(comp_w) else np.zeros((0, 2), int)
        nid_per = np.bincount(cid[:, 0], minlength=ncomp) if len(cid) else np.zeros(ncomp, int)
        nun_per = np.bincount(cun[:, 0], minlength=ncomp) if len(cun) else np.zeros(ncomp, int)
        if len(cun):
            np.add.at(tp_u, cun[:, 1], 1.0 / nun_per[cun[:, 0]])
        res["TP_det"] = int(tp_comp.sum())
        res["FP_det"] = int(ncomp - tp_comp.sum())
        res["n_TP_multi_id"] = int(np.sum(nid_per > 1))
        res["n_TP_multi_unit"] = int(np.sum(nun_per > 1))
        # FP detections -> block of centroid
        tiles = self.order[:k]
        cnt = np.bincount(lab, minlength=ncomp)
        ce = np.bincount(lab, weights=sc.e[tiles], minlength=ncomp) / cnt
        cn = np.bincount(lab, weights=sc.n[tiles], minlength=ncomp) / cnt
        fpc = np.flatnonzero(~tp_comp)
        blk = block_index(sc, ce[fpc], cn[fpc])
        nfb = int(np.sum(blk < 0))
        if nfb:  # centroid in a cell with no tile centre: block of the member tile nearest the centroid
            for q in np.flatnonzero(blk < 0):
                c = fpc[q]
                mem = tiles[lab == c]
                d = (sc.e[mem] - ce[c]) ** 2 + (sc.n[mem] - cn[c]) ** 2
                blk[q] = sc.block_of_tile[mem[np.argmin(d)]]
        res["n_fp_block_fallback"] = nfb
        np.add.at(fp_b, blk, 1.0)
        if not details:
            return res, tp_u, found_u, fp_b
        smax = np.full(ncomp, -np.inf)
        np.maximum.at(smax, lab, self.s_desc[:k])
        det = dict(lab=lab, tiles=tiles, tp_comp=tp_comp, ce=ce, cn=cn, cnt=cnt, smax=smax)
        return res, tp_u, found_u, fp_b, det


def prf(tp, fp, found, nid):
    """Precision, recall, F1 (vectorised; NaN precision if no detections)."""
    tp, fp, found, nid = (np.asarray(x, float) for x in (tp, fp, found, nid))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        r = found / nid
        f = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
        f = np.where(np.isnan(p), np.nan, f)
    return p, r, f


def average_precision(p_desc, r_desc):
    """AP = sum (R_n - R_{n-1}) P_n over thresholds in DESCENDING order, R_0 = 0. Works on last axis."""
    p_desc = np.asarray(p_desc, float)
    r_desc = np.asarray(r_desc, float)
    r_prev = np.concatenate([np.zeros(r_desc.shape[:-1] + (1,)), r_desc[..., :-1]], axis=-1)
    dr = r_desc - r_prev
    if np.any((dr != 0) & np.isnan(p_desc)):
        raise ValueError("recall changed at a threshold with no detections")
    contrib = np.where(dr != 0, dr * np.nan_to_num(p_desc, nan=0.0), 0.0)
    return contrib.sum(axis=-1)


def stepc_thresholds(scores32: np.ndarray, cap: int = 5000):
    grid = np.round(np.arange(1000) * 0.001, 3)
    extra = 1.0 - 10.0 ** -np.arange(4, 9)
    s = np.unique(scores32.astype(np.float64))
    hi = s[s > 0.999]
    use_hi = len(hi) < cap
    th = np.unique(np.concatenate([grid, extra] + ([hi] if use_hi else [])))
    return th[::-1], len(hi), use_hi
