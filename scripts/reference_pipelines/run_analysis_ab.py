#!/usr/bin/env python3
"""Adendo 07 — Análises A (coorte prospectiva N=10.741) e B (baseline tático + calibração).

Execução 100% remota na CPU do <compute-node>:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    <repo-root>/experiments/15-temporal-models/runs/20261108-tabular-foundation-01/runtime/venv/bin/python \
    <repo-root>/experiments/15-temporal-models/runs/20261129-reviewer-sensitivity-01/run_analysis_ab.py
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "2"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

RUN = Path(__file__).resolve().parent
RUNS = RUN.parent
ROOT = RUN.parents[3]
IN_DIR = RUN / "inputs"

G_SRC = RUNS / "20261101-sequences-exploration-01"
P_REF = RUNS / "20261101-pl-four-cut-01"
ARMS_REF = RUNS / "20261124-ball-arms-all-01"
AD05_REF = RUNS / "20261128-strike-multileague-01"
AD06_REF = RUNS / "20261128-tactical-and-shot-01"

N_BOOT = 1000
SEED_A = 20261129

SIMPLE_FEATURES = [
    "start_x_norm",
    "start_y_abs",
    "dist_byline_m",
    "dist_goal_axis_m",
    "teammates_in_box",
    "opp_outfield_in_box",
    "box_balance",
    "nearest_opponent_m",
]

MAIN_COMPETITIONS = [
    "premier-league/2023-2024",
    "premier-league/2024-2025",
    "brasileirao/2023",
    "champions-league/2023-2024",
]
DOMESTIC_LEAGUES = [
    "premier-league/2023-2024",
    "premier-league/2024-2025",
    "brasileirao/2023",
]

LR_GRID = [
    {"C": 0.1, "solver": "liblinear", "tol": 1e-6, "max_iter": 2000},
    {"C": 1.0, "solver": "liblinear", "tol": 1e-6, "max_iter": 2000},
]
XGB_GRID = [
    {
        "n_estimators": 200, "max_depth": 2, "learning_rate": 0.05,
        "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1,
    },
    {
        "n_estimators": 200, "max_depth": 3, "learning_rate": 0.05,
        "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1,
    },
]


def load_rep_module():
    spec = importlib.util.spec_from_file_location("frozen_rep", G_SRC / "representation.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["frozen_rep"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ Scalers
def numeric_columns(view: str):
    if view == "summary_matched":
        return np.arange(98), np.arange(98, 196)
    if view == "sequence_tabular":
        idx = np.array([t * 66 + c for t in range(14) for c in range(32)])
        return idx, idx + 32
    raise ValueError(view)


class ObservedScaler:
    """Idêntico ao runner.py congelado."""
    def __init__(self, view: str):
        self.view = view
        self.num, self.mask = numeric_columns(view)

    def fit(self, x: np.ndarray):
        values = x[:, self.num]
        observed = x[:, self.mask].astype(bool)
        self.count = observed.sum(0)
        self.mean = np.divide(np.where(observed, values, 0.0).sum(0), self.count,
                              out=np.zeros(len(self.num)), where=self.count > 0)
        v = np.divide(np.where(observed, (values - self.mean) ** 2, 0.0).sum(0), self.count,
                      out=np.zeros(len(self.num)), where=self.count > 0)
        self.scale = np.sqrt(v)
        self.scale[self.scale == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = x.copy()
        z[:, self.num] = np.where(x[:, self.mask].astype(bool), (x[:, self.num] - self.mean) / self.scale, 0.0)
        assert np.isfinite(z).all()
        return z.astype(np.float32)


class SimpleScaler:
    """Imputação por mediana do treino + padronização no treino."""
    def fit(self, x: np.ndarray):
        self.med = np.nanmedian(x, axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        imp = np.where(np.isfinite(x), x, self.med[None, :])
        self.mean = imp.mean(axis=0)
        self.scale = imp.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        imp = np.where(np.isfinite(x), x, self.med[None, :])
        z = (imp - self.mean) / self.scale
        assert np.isfinite(z).all()
        return z.astype(np.float32)


class CombinedScaler:
    """Concatena SimpleScaler (primeiras k colunas) + ObservedScaler (restante)."""
    def __init__(self, n_simple: int, map_view: str):
        self.n_simple = n_simple
        self.s_scaler = SimpleScaler()
        self.m_scaler = ObservedScaler(map_view)

    def fit(self, x: np.ndarray):
        self.s_scaler.fit(x[:, :self.n_simple])
        self.m_scaler.fit(x[:, self.n_simple:])
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        a = self.s_scaler.transform(x[:, :self.n_simple])
        b = self.m_scaler.transform(x[:, self.n_simple:])
        return np.hstack([a, b]).astype(np.float32)


def make_scaler(kind: str):
    if kind in ("sequence_tabular", "summary_matched"):
        return ObservedScaler(kind)
    if kind == "simple":
        return SimpleScaler()
    if kind == "combined_seq":
        return CombinedScaler(len(SIMPLE_FEATURES), "sequence_tabular")
    if kind == "combined_sum":
        return CombinedScaler(len(SIMPLE_FEATURES), "summary_matched")
    raise ValueError(kind)


# ------------------------------------------------------------------ CV & Calibration
def choose(losses) -> int:
    a = np.asarray(losses, float)
    return int(np.flatnonzero(a <= a.min() + 1e-6)[0])


def seed_for(seed: int, outer: int, phase: int, j: int) -> int:
    return int(seed + 10000 * outer + 100 * phase + 10 * j)


def calibrate(p: np.ndarray, y: np.ndarray):
    cal = LogisticRegression(C=1e6, tol=1e-8, max_iter=1000, solver="lbfgs")
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        cal.fit(logit(np.clip(p, 1e-7, 1.0 - 1e-7)).reshape(-1, 1), y)
    conv = not any(issubclass(w.category, ConvergenceWarning) for w in ws) and int(cal.n_iter_.max()) < 1000
    return cal, {"converged": conv, "slope": float(cal.coef_[0, 0]), "intercept": float(cal.intercept_[0])}


def apply_cal(cal, p: np.ndarray) -> np.ndarray:
    return cal.predict_proba(logit(np.clip(p, 1e-7, 1.0 - 1e-7)).reshape(-1, 1))[:, 1]


def run_cv_fit(
    df: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    scaler_kind: str,
    family: str,
    front: str,
    seeds: list[int],
) -> dict:
    """Executa o pipeline congelado (seleção interna 3-fold + calibração OOF + predição externa)."""
    n_outer = 1 if front == "P" else 5
    grid = LR_GRID if family == "lr" else XGB_GRID
    frames = []
    train_oof_frames = []
    records = []

    def fit_one(outer, seed, phase, j, cand_idx, tr_idx, te_idx):
        assert not (set(tr_idx) & set(te_idx))
        assert not (set(df.iloc[tr_idx]["match_id"]) & set(df.iloc[te_idx]["match_id"]))
        sc = make_scaler(scaler_kind).fit(X[tr_idx])
        xt, xp = sc.transform(X[tr_idx]), sc.transform(X[te_idx])
        derived = seed_for(seed, outer, {"select": 0, "cal": 1, "external": 2}[phase], j)
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
            warnings.simplefilter("always")
            if family == "lr":
                m = LogisticRegression(**grid[cand_idx], random_state=42).fit(xt, y[tr_idx])
                pr = m.predict_proba(xp)[:, 1]
                assert int(m.n_iter_.max()) < grid[cand_idx]["max_iter"]
            else:
                m = XGBClassifier(
                    **grid[cand_idx],
                    tree_method="hist", device="cpu", n_jobs=2, random_state=derived,
                    objective="binary:logistic", eval_metric="logloss", verbosity=0,
                ).fit(xt, y[tr_idx])
                pr = m.predict_proba(xp)[:, 1]
        assert not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return np.asarray(pr, float)

    for outer in range(n_outer):
        if front == "P":
            fold = np.where(df["comp_season"].to_numpy() == "premier-league/2024-2025", 0, 1)
            inner = df["pl_inner_fold"].to_numpy()
        else:
            fold = df["outer_fold"].to_numpy()
            inner = df[f"inner_for_outer_{outer}"].to_numpy()

        outer_test = fold == outer
        train_ext = np.flatnonzero(~outer_test)
        test = np.flatnonzero(outer_test)

        def get_rot(j):
            tr = np.flatnonzero((~outer_test) & (inner == (j + 1) % 3))
            va = np.flatnonzero((~outer_test) & (inner == (j + 2) % 3))
            ca = np.flatnonzero((~outer_test) & (inner == j))
            return tr, va, ca

        rotations = []
        for j in range(3):
            tr, va, _ = get_rot(j)
            losses = []
            for ci in range(len(grid)):
                pr = fit_one(outer, 42, "select", j, ci, tr, va)
                losses.append(float(log_loss(y[va], pr, labels=[0, 1])))
            rotations.append({"rotation": j, "candidate": choose(losses), "losses": losses})
        mean_losses = np.mean([r["losses"] for r in rotations], axis=0)
        ext_cand = choose(mean_losses)

        for seed in seeds:
            internal = np.full(len(df), np.nan)
            for j in range(3):
                tr, va, ca = get_rot(j)
                refit = np.sort(np.r_[tr, va])
                internal[ca] = fit_one(outer, seed, "cal", j, rotations[j]["candidate"], refit, ca)
            assert np.isfinite(internal[train_ext]).all() and np.isnan(internal[test]).all()
            cal, info = calibrate(internal[train_ext], y[train_ext])
            assert info["converged"]
            raw = fit_one(outer, seed, "external", 3, ext_cand, train_ext, test)
            p_cal = apply_cal(cal, raw)
            frames.append(
                pd.DataFrame(
                    {
                        "source_row": df["source_row"].to_numpy()[test],
                        "outer_fold": outer,
                        "seed": seed,
                        "p_raw": raw,
                        "p_calibrated": p_cal,
                    }
                )
            )
            if front == "P":
                train_oof_frames.append(
                    pd.DataFrame(
                        {
                            "source_row": df["source_row"].to_numpy()[train_ext],
                            "seed": seed,
                            "p_raw": internal[train_ext],
                            "p_calibrated": apply_cal(cal, internal[train_ext]),
                        }
                    )
                )
            records.append(
                {
                    "outer": outer, "seed": seed, "external_candidate": ext_cand,
                    "cal_slope": info["slope"], "cal_intercept": info["intercept"],
                }
            )

    preds = pd.concat(frames, ignore_index=True)
    train_oof = pd.concat(train_oof_frames, ignore_index=True) if train_oof_frames else None
    return {"preds": preds, "train_oof": train_oof, "records": records}


# ------------------------------------------------------------------ Bootstrap & Metrics
def make_match_weights(match_ids: np.ndarray, saved_pool: Path | None = None, seed: int = SEED_A, n_boot: int = N_BOOT) -> np.ndarray:
    m_str = match_ids.astype(str)
    if saved_pool is not None:
        with np.load(saved_pool, allow_pickle=False) as z:
            pool_mids = z["match_id"].astype(str)
            pool_counts = z["counts"]
        order = {m: i for i, m in enumerate(pool_mids)}
        idx = np.array([order[m] for m in m_str], dtype=np.int64)
        counts = pool_counts[:, idx].astype(float)
    else:
        uniq = np.sort(np.unique(m_str))
        m_to_i = {m: i for i, m in enumerate(uniq)}
        idx = np.array([m_to_i[m] for m in m_str], dtype=np.int64)
        n_m = len(uniq)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_m, size=(n_boot, n_m))
        mc = np.zeros((n_boot, n_m), dtype=np.int64)
        for b in range(n_boot):
            mc[b] = np.bincount(draws[b], minlength=n_m)
        counts = mc[:, idx].astype(float)
    return np.vstack([np.ones(len(m_str), dtype=float), counts])


def weighted_auc_vec(y: np.ndarray, p: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Exact weighted ROC-AUC across all B+1 rows of W, with exact tie handling."""
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    # Sort ascending by score; group exact ties
    order = np.argsort(p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    W_s = W[:, order]  # (B+1, N)

    # Identify unique score groups
    chg = np.concatenate(([True], p_s[1:] != p_s[:-1]))
    grp_starts = np.flatnonzero(chg)
    n_g = len(grp_starts)
    if n_g == len(p_s):
        w_pos = W_s * (y_s == 1)[None, :]
        w_neg = W_s * (y_s == 0)[None, :]
        cum_neg = np.cumsum(w_neg, axis=1) - w_neg
        num = (w_pos * cum_neg).sum(axis=1)
        tot_pos = w_pos.sum(axis=1)
        tot_neg = w_neg.sum(axis=1)
    else:
        w_pos_raw = W_s * (y_s == 1)[None, :]
        w_neg_raw = W_s * (y_s == 0)[None, :]
        w_pos = np.add.reduceat(w_pos_raw, grp_starts, axis=1)
        w_neg = np.add.reduceat(w_neg_raw, grp_starts, axis=1)
        cum_neg_strict = np.cumsum(w_neg, axis=1) - w_neg
        num = (w_pos * (cum_neg_strict + 0.5 * w_neg)).sum(axis=1)
        tot_pos = w_pos.sum(axis=1)
        tot_neg = w_neg.sum(axis=1)
    den = tot_pos * tot_neg
    out = np.full(W.shape[0], np.nan, dtype=np.float64)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def weighted_brier_skill_vec(y: np.ndarray, p: np.ndarray, W: np.ndarray):
    y = y.astype(np.float64)
    p = p.astype(np.float64)
    w_sum = W.sum(axis=1)
    brier = (W @ ((p - y) ** 2)) / w_sum
    pbar = (W @ y) / w_sum
    clim = pbar * (1.0 - pbar)
    skill = np.where(clim > 0, 1.0 - brier / clim, np.nan)
    return brier, skill


def weighted_ece_vec(y: np.ndarray, p: np.ndarray, W: np.ndarray, strategy: str = "uniform", n_bins: int = 10) -> np.ndarray:
    y = y.astype(np.float64)
    p = np.clip(p.astype(np.float64), 0.0, 1.0)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        b_idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, n_bins - 1)
    else:
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        b_idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, n_bins - 1)
    w_tot = W.sum(axis=1)
    ece = np.zeros(W.shape[0], dtype=np.float64)
    for b in range(n_bins):
        sel = b_idx == b
        if not np.any(sel):
            continue
        wb = W[:, sel].sum(axis=1)
        diff = np.abs((W[:, sel] @ y[sel]) - (W[:, sel] @ p[sel]))
        ece += np.where(wb > 0, diff, 0.0)
    return np.where(w_tot > 0, ece / w_tot, np.nan)


def weighted_cal_intercept_slope_vec(y: np.ndarray, p: np.ndarray, W: np.ndarray):
    """Vectorized weighted logistic regression y ~ 1 + logit(p) across all B+1 draws via Newton-Raphson."""
    y = y.astype(np.float64)
    z = logit(np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6))
    B = W.shape[0]
    a = np.zeros(B, dtype=np.float64)
    b = np.ones(B, dtype=np.float64)
    for _ in range(15):
        eta = np.clip(a[:, None] + b[:, None] * z[None, :], -30.0, 30.0)
        mu = expit(eta)
        r = y[None, :] - mu
        v = mu * (1.0 - mu)
        wv = W * v
        g0 = (W * r).sum(axis=1)
        g1 = (W * r * z[None, :]).sum(axis=1)
        h00 = wv.sum(axis=1) + 1e-9
        h01 = (wv * z[None, :]).sum(axis=1)
        h11 = (wv * (z[None, :] ** 2)).sum(axis=1) + 1e-9
        det = h00 * h11 - h01 * h01
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a += da
        b += db
        if max(float(np.max(np.abs(da))), float(np.max(np.abs(db)))) < 1e-10:
            break
    # Verify row 0 against sklearn LogisticRegression(C=1e6)
    lr_chk = LogisticRegression(C=1e6, tol=1e-10, max_iter=1000, solver="lbfgs").fit(z.reshape(-1, 1), y)
    assert abs(a[0] - float(lr_chk.intercept_[0])) < 1e-4, (a[0], lr_chk.intercept_[0])
    assert abs(b[0] - float(lr_chk.coef_[0, 0])) < 1e-4, (b[0], lr_chk.coef_[0, 0])
    # Also calibration-in-the-large: mean(y) - mean(p)
    w_tot = W.sum(axis=1)
    citl = ((W @ y) - (W @ p)) / w_tot
    return a, b, citl


def ci_dict(arr: np.ndarray, digits: int = 5) -> dict:
    draws = arr[1:]
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": round(float(arr[0]), digits), "lo": round(float(lo), digits), "hi": round(float(hi), digits)}


def eval_model_metrics(y: np.ndarray, p_seeds: list[np.ndarray], W: np.ndarray) -> dict:
    """Computes metrics averaged across seeds WITHIN each bootstrap draw (exact paper convention)."""
    aucs = np.mean([weighted_auc_vec(y, p, W) for p in p_seeds], axis=0)
    briers, skills = [], []
    eces_u, eces_q = [], []
    ints, slopes, citls = [], [], []
    for p in p_seeds:
        br, sk = weighted_brier_skill_vec(y, p, W)
        briers.append(br)
        skills.append(sk)
        eces_u.append(weighted_ece_vec(y, p, W, "uniform", 10))
        eces_q.append(weighted_ece_vec(y, p, W, "quantile", 10))
        a, b, c = weighted_cal_intercept_slope_vec(y, p, W)
        ints.append(a)
        slopes.append(b)
        citls.append(c)
    return {
        "auc": ci_dict(aucs),
        "brier": ci_dict(np.mean(briers, axis=0)),
        "brier_skill": ci_dict(np.mean(skills, axis=0)),
        "ece_10bin_uniform": ci_dict(np.mean(eces_u, axis=0)),
        "ece_10bin_quantile": ci_dict(np.mean(eces_q, axis=0)),
        "cal_intercept": ci_dict(np.mean(ints, axis=0)),
        "cal_slope": ci_dict(np.mean(slopes, axis=0)),
        "cal_in_the_large": ci_dict(np.mean(citls, axis=0)),
        "_auc_draws": aucs,
    }


def wmean_vec(W: np.ndarray, v: np.ndarray, sel: np.ndarray) -> np.ndarray:
    ok = sel & np.isfinite(v)
    num = W[:, ok] @ v[ok]
    den = W[:, ok].sum(axis=1)
    out = np.full(W.shape[0], np.nan, dtype=np.float64)
    m = den > 0
    out[m] = num[m] / den[m]
    return out


def compute_bands_metrics(
    y_succ: np.ndarray,
    y_shot: np.ndarray,
    p: np.ndarray,
    bands: np.ndarray,
    W: np.ndarray,
) -> dict:
    per_band = []
    for b in range(5):
        sel = bands == b
        per_band.append(
            {
                "band": b + 1,
                "n": int(sel.sum()),
                "share": round(float(sel.mean()), 5),
                "mean_score": round(float(p[sel].mean()), 5) if sel.any() else None,
                "success": ci_dict(wmean_vec(W, y_succ.astype(float), sel)),
                "shot": ci_dict(wmean_vec(W, y_shot.astype(float), sel)),
            }
        )
    s5 = wmean_vec(W, y_succ.astype(float), bands == 4)
    s1 = wmean_vec(W, y_succ.astype(float), bands == 0)
    sh5 = wmean_vec(W, y_shot.astype(float), bands == 4)
    sh1 = wmean_vec(W, y_shot.astype(float), bands == 0)
    return {
        "per_band": per_band,
        "band5_minus_band1_success": ci_dict(s5 - s1),
        "band5_minus_band1_shot": ci_dict(sh5 - sh1),
    }


def assign_oof_fold_bands(scores: np.ndarray, outer_folds: np.ndarray) -> tuple[np.ndarray, dict]:
    bands = np.empty(len(scores), dtype=np.int64)
    edges_map = {}
    for f in sorted(np.unique(outer_folds)):
        tr = outer_folds != f
        te = outer_folds == f
        edges = np.quantile(scores[tr], [0.2, 0.4, 0.6, 0.8], method="linear")
        bands[te] = np.searchsorted(edges, scores[te], side="right")
        edges_map[str(int(f))] = [round(float(e), 6) for e in edges]
    return bands, edges_map


def assign_direct_quintiles(scores: np.ndarray) -> np.ndarray:
    ranks = pd.Series(scores).rank(method="first").to_numpy()
    return pd.qcut(ranks, 5, labels=False).astype(np.int64)


def compute_pl_yoy_and_home_away(df: pd.DataFrame, score_col: str, seed_base: int) -> dict:
    """Reproduz exatamente a metodologia de estabilidade YoY e Casa/Fora do Adendo 05."""
    out = {}
    # PL YoY (17 common clubs, plus 16 clubs >=20 matches in both)
    d23 = df[df["comp_season"] == "premier-league/2023-2024"].copy()
    d24 = df[df["comp_season"] == "premier-league/2024-2025"].copy()
    common_teams = sorted(set(d23["team"].unique()) & set(d24["team"].unique()))
    assert len(common_teams) == 17, f"Expected 17 common PL clubs, got {len(common_teams)}"

    rows_club = []
    for t in common_teams:
        g23 = d23[d23["team"] == t]
        g24 = d24[d24["team"] == t]
        rows_club.append(
            {
                "team": t,
                "n_2324": int(len(g23)),
                "matches_2324": int(g23["match_id"].nunique()),
                "mean_score_2324": float(g23[score_col].mean()),
                "success_2324": float(g23["y_success"].mean()),
                "resid_2324": float(g23["y_success"].mean() - g23[score_col].mean()),
                "n_2425": int(len(g24)),
                "matches_2425": int(g24["match_id"].nunique()),
                "mean_score_2425": float(g24[score_col].mean()),
                "success_2425": float(g24["y_success"].mean()),
                "resid_2425": float(g24["y_success"].mean() - g24[score_col].mean()),
            }
        )
    cdf = pd.DataFrame(rows_club).sort_values("mean_score_2425", ascending=False).reset_index(drop=True)

    # Match-bootstrap CI for PL YoY (independent match resamples in 23/24 and 24/25)
    W23 = make_match_weights(d23["match_id"].to_numpy(), seed=seed_base + 11)
    W24 = make_match_weights(d24["match_id"].to_numpy(), seed=seed_base + 12)
    s23 = d23[score_col].to_numpy(float)
    s24 = d24[score_col].to_numpy(float)
    y23 = d23["y_success"].to_numpy(float)
    y24 = d24["y_success"].to_numpy(float)

    def yoy_corr_block(team_list: list[str]):
        mat_s23 = np.column_stack([wmean_vec(W23, s23, (d23["team"] == t).to_numpy()) for t in team_list])
        mat_s24 = np.column_stack([wmean_vec(W24, s24, (d24["team"] == t).to_numpy()) for t in team_list])
        mat_y23 = np.column_stack([wmean_vec(W23, y23, (d23["team"] == t).to_numpy()) for t in team_list])
        mat_y24 = np.column_stack([wmean_vec(W24, y24, (d24["team"] == t).to_numpy()) for t in team_list])
        mat_r23 = mat_y23 - mat_s23
        mat_r24 = mat_y24 - mat_s24

        def boot_corr(A, B):
            rho_p, p_s = spearmanr(A[0], B[0])
            r_p, p_r = pearsonr(A[0], B[0])
            rhos = np.array([spearmanr(A[b], B[b]).statistic for b in range(1, A.shape[0])])
            rs = np.array([pearsonr(A[b], B[b]).statistic for b in range(1, A.shape[0])])
            rhos = rhos[np.isfinite(rhos)]
            rs = rs[np.isfinite(rs)]
            return {
                "n_teams": len(team_list),
                "spearman_rho": round(float(rho_p), 5),
                "spearman_p": round(float(p_s), 6),
                "spearman_ci95": [round(float(np.quantile(rhos, 0.025)), 5), round(float(np.quantile(rhos, 0.975)), 5)],
                "pearson_r": round(float(r_p), 5),
                "pearson_p": round(float(p_r), 6),
                "pearson_ci95": [round(float(np.quantile(rs, 0.025)), 5), round(float(np.quantile(rs, 0.975)), 5)],
            }

        return {
            "mean_score": boot_corr(mat_s23, mat_s24),
            "success_rate": boot_corr(mat_y23, mat_y24),
            "residual": boot_corr(mat_r23, mat_r24),
        }

    teams_16 = [r["team"] for r in rows_club if r["matches_2324"] >= 20 and r["matches_2425"] >= 20]
    out["pl_yoy_17"] = yoy_corr_block(common_teams)
    out["pl_yoy_16_ge20"] = yoy_corr_block(teams_16)
    out["pl_yoy_table"] = cdf.to_dict(orient="records")

    # Home / Away stability in domestic leagues (matches >= 20 & crosses >= 60)
    ha = {}
    for li, comp in enumerate(DOMESTIC_LEAGUES):
        dc = df[df["comp_season"] == comp].copy()
        agg = dc.groupby("team").agg(n=("cross_id", "count"), m=("match_id", "nunique"))
        elig = sorted(agg[(agg["m"] >= 20) & (agg["n"] >= 60)].index.tolist())
        Wc = make_match_weights(dc["match_id"].to_numpy(), seed=seed_base + 30 + li)
        sc = dc[score_col].to_numpy(float)
        yc = dc["y_success"].to_numpy(float)
        is_h = dc["is_home"].to_numpy(bool)
        mh_s = np.column_stack([wmean_vec(Wc, sc, ((dc["team"] == t).to_numpy() & is_h)) for t in elig])
        ma_s = np.column_stack([wmean_vec(Wc, sc, ((dc["team"] == t).to_numpy() & (~is_h))) for t in elig])
        mh_y = np.column_stack([wmean_vec(Wc, yc, ((dc["team"] == t).to_numpy() & is_h)) for t in elig])
        ma_y = np.column_stack([wmean_vec(Wc, yc, ((dc["team"] == t).to_numpy() & (~is_h))) for t in elig])
        mh_r = mh_y - mh_s
        ma_r = ma_y - ma_s

        def ha_block(A, B):
            rho0, p0 = spearmanr(A[0], B[0])
            rhos = np.array([spearmanr(A[b], B[b]).statistic for b in range(1, A.shape[0])])
            rhos = rhos[np.isfinite(rhos)]
            return {
                "n_teams": len(elig),
                "spearman_rho": round(float(rho0), 5),
                "spearman_p": round(float(p0), 6),
                "spearman_ci95": [round(float(np.quantile(rhos, 0.025)), 5), round(float(np.quantile(rhos, 0.975)), 5)],
            }

        ha[comp] = {
            "n_eligible_teams": len(elig),
            "mean_score": ha_block(mh_s, ma_s),
            "success_rate": ha_block(mh_y, ma_y),
            "residual": ha_block(mh_r, ma_r),
        }
    out["home_away"] = ha
    return out


def align_preds(preds_df: pd.DataFrame, target_source_rows: np.ndarray, seeds: list[int]) -> list[np.ndarray]:
    out = []
    for s in seeds:
        sub = preds_df[preds_df["seed"] == s].set_index("source_row").loc[target_source_rows]
        out.append(sub["p_calibrated"].to_numpy(float))
    return out


def main() -> None:
    t0 = time.monotonic()
    rep = load_rep_module()

    # Load frozen prefix_p0p0.npz and situations_all_10741.parquet
    with np.load(IN_DIR / "prefix_p0p0.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    seq_all_10871 = rep.encode(arrays, 0.0, arrays["cutoff_times_s"])
    sit_all = pd.read_parquet(IN_DIR / "situations_all_10741.parquet").sort_values("source_row").reset_index(drop=True)
    assert len(sit_all) == 10741

    src_all = sit_all["source_row"].to_numpy(np.int64)
    seq_10741 = seq_all_10871[src_all]
    X_seq_10741 = rep.as_tabular(seq_10741)
    X_sum_10741 = rep.matched_summary(seq_10741)
    X_sim_10741 = sit_all[SIMPLE_FEATURES].to_numpy(np.float64)

    open_mask = sit_all["cohort_common_0p6"].to_numpy(bool)
    sit_open = sit_all[open_mask].reset_index(drop=True)
    assert len(sit_open) == 10147

    pl_all_mask = sit_all["comp_season"].isin(["premier-league/2023-2024", "premier-league/2024-2025"]).to_numpy()
    pl_open_mask = open_mask & pl_all_mask
    sit_pl_all = sit_all[pl_all_mask].reset_index(drop=True)
    sit_pl_open = sit_all[pl_open_mask].reset_index(drop=True)
    assert len(sit_pl_all) == 3037 + 4239
    assert len(sit_pl_open) == 2877 + 3987

    # Sanity check weighted_auc_vec against sklearn roc_auc_score
    rng_chk = np.random.default_rng(123)
    w_chk = rng_chk.integers(0, 4, size=(5, 100)).astype(float)
    y_chk = rng_chk.integers(0, 2, size=100)
    p_chk = np.round(rng_chk.random(100), 2)  # deliberate ties
    got_auc = weighted_auc_vec(y_chk, p_chk, w_chk)
    exp_auc = np.array([roc_auc_score(y_chk, p_chk, sample_weight=w_chk[i]) for i in range(5)])
    assert np.max(np.abs(got_auc - exp_auc)) < 1e-12, f"AUC check failed: {got_auc} vs {exp_auc}"

    # ========================================================================
    # 0. REPLICATION GATES (must pass <= 1e-5 before reading new results)
    # ========================================================================
    print("[0/3] Running replication gates...", flush=True)
    gates = {}
    for front_name, df_f, mask_f in [("G", sit_open, open_mask), ("P", sit_pl_open, pl_open_mask)]:
        for view_name, X_full in [("sequence_tabular", X_seq_10741), ("summary_matched", X_sum_10741)]:
            fit_res = run_cv_fit(df_f, X_full[mask_f], df_f["y_success"].to_numpy(int), view_name, "lr", front_name, [42])
            saved = pd.read_parquet(ARMS_REF / "cells" / f"{front_name}__p0p0__ref__lr__{view_name}.parquet")
            m = fit_res["preds"].merge(saved, on=["source_row", "outer_fold", "seed"], suffixes=("_new", "_ref"))
            assert len(m) == len(saved)
            max_diff_raw = float((m["p_raw_new"] - m["p_raw_ref"]).abs().max())
            max_diff_cal = float((m["p_calibrated_new"] - m["p_calibrated_ref"]).abs().max())
            gates[f"{front_name}__{view_name}"] = {
                "n": int(len(m)),
                "max_abs_diff_raw": max_diff_raw,
                "max_abs_diff_cal": max_diff_cal,
                "passed": bool(max_diff_cal <= 1e-5),
            }
            assert max_diff_cal <= 1e-5, f"Replication gate failed for {front_name}/{view_name}: {max_diff_cal}"
    print("Replication gates PASSED:", json.dumps(gates), flush=True)

    # ========================================================================
    # 1. ANALYSIS A: FULL PROSPECTIVE STRIKE-TIME COHORT (N=10,741 vs N=10,147)
    # ========================================================================
    print("[1/3] Running Analysis A (N=10,741 vs N=10,147)...", flush=True)
    W_g_open = make_match_weights(sit_open["match_id"].to_numpy(), saved_pool=AD05_REF / "a73782db1fbf91c3.npz")
    W_g_all = make_match_weights(sit_all["match_id"].to_numpy(), seed=SEED_A)

    sit_pl_open_te = sit_pl_open[sit_pl_open["comp_season"] == "premier-league/2024-2025"].reset_index(drop=True)
    sit_pl_all_te = sit_pl_all[sit_pl_all["comp_season"] == "premier-league/2024-2025"].reset_index(drop=True)
    W_p_open = make_match_weights(sit_pl_open_te["match_id"].to_numpy(), saved_pool=P_REF / "bootstrap_partida.npz")
    W_p_all = make_match_weights(sit_pl_all_te["match_id"].to_numpy(), seed=SEED_A + 1)

    analysis_a = {"replication_gates": gates, "cohorts": {}, "multileague": {}, "pl_yoy_and_home_away": {}, "short_crosses": {}}
    a_summary_rows = []
    a_ml_rows = []
    a_yoy_rows = []

    saved_preds_a = {}
    for cohort_label, mask_g, df_g, W_g, mask_p, df_p, df_p_te, W_p in [
        ("open_10147", open_mask, sit_open, W_g_open, pl_open_mask, sit_pl_open, sit_pl_open_te, W_p_open),
        ("all_10741", np.ones(len(sit_all), dtype=bool), sit_all, W_g_all, pl_all_mask, sit_pl_all, sit_pl_all_te, W_p_all),
    ]:
        cohort_out = {"global": {}, "pl_holdout": {}}
        for view_name, X_full in [("sequence_tabular", X_seq_10741), ("summary_matched", X_sum_10741)]:
            # Global: y_success & y_shot
            g_succ = run_cv_fit(df_g, X_full[mask_g], df_g["y_success"].to_numpy(int), view_name, "lr", "G", [42])
            g_shot = run_cv_fit(df_g, X_full[mask_g], df_g["y_shot"].to_numpy(int), view_name, "lr", "G", [42])
            p_g_succ = align_preds(g_succ["preds"], df_g["source_row"].to_numpy(), [42])[0]
            p_g_shot = align_preds(g_shot["preds"], df_g["source_row"].to_numpy(), [42])[0]
            saved_preds_a[(cohort_label, "G", view_name, "y_success")] = p_g_succ
            saved_preds_a[(cohort_label, "G", view_name, "y_shot")] = p_g_shot

            m_g_succ = eval_model_metrics(df_g["y_success"].to_numpy(int), [p_g_succ], W_g)
            m_g_shot_cross = eval_model_metrics(df_g["y_shot"].to_numpy(int), [p_g_succ], W_g)
            m_g_shot_direct = eval_model_metrics(df_g["y_shot"].to_numpy(int), [p_g_shot], W_g)

            bands_g_oof, edges_g_oof = assign_oof_fold_bands(p_g_succ, df_g["outer_fold"].to_numpy())
            bands_g_dir = assign_direct_quintiles(p_g_succ)
            b_g_oof = compute_bands_metrics(df_g["y_success"].to_numpy(int), df_g["y_shot"].to_numpy(int), p_g_succ, bands_g_oof, W_g)
            b_g_dir = compute_bands_metrics(df_g["y_success"].to_numpy(int), df_g["y_shot"].to_numpy(int), p_g_succ, bands_g_dir, W_g)

            cohort_out["global"][view_name] = {
                "n": int(len(df_g)),
                "matches": int(df_g["match_id"].nunique()),
                "prevalence_success": round(float(df_g["y_success"].mean()), 5),
                "prevalence_shot": round(float(df_g["y_shot"].mean()), 5),
                "eval_success": {k: v for k, v in m_g_succ.items() if not k.startswith("_")},
                "eval_shot_from_success_model": {k: v for k, v in m_g_shot_cross.items() if not k.startswith("_")},
                "eval_shot_direct_model": {k: v for k, v in m_g_shot_direct.items() if not k.startswith("_")},
                "bands_oof_edges": edges_g_oof,
                "bands_oof": b_g_oof,
                "bands_direct": b_g_dir,
            }
            for ev_tag, mobj in [
                ("y_success_direct", m_g_succ),
                ("y_shot_cross_from_success", m_g_shot_cross),
                ("y_shot_direct", m_g_shot_direct),
            ]:
                a_summary_rows.append(
                    {
                        "cohort": cohort_label, "front": "Global_5fold", "view": view_name, "evaluation": ev_tag,
                        "n": int(len(df_g)), "matches": int(df_g["match_id"].nunique()),
                        "auc": mobj["auc"]["estimate"], "auc_lo": mobj["auc"]["lo"], "auc_hi": mobj["auc"]["hi"],
                        "brier": mobj["brier"]["estimate"], "brier_skill": mobj["brier_skill"]["estimate"],
                        "ece_uniform": mobj["ece_10bin_uniform"]["estimate"], "ece_quantile": mobj["ece_10bin_quantile"]["estimate"],
                        "cal_intercept": mobj["cal_intercept"]["estimate"], "cal_slope": mobj["cal_slope"]["estimate"],
                        "b5_m_b1_succ": b_g_oof["band5_minus_band1_success"]["estimate"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_succ_lo": b_g_oof["band5_minus_band1_success"]["lo"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_succ_hi": b_g_oof["band5_minus_band1_success"]["hi"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_shot": b_g_oof["band5_minus_band1_shot"]["estimate"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_shot_lo": b_g_oof["band5_minus_band1_shot"]["lo"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_shot_hi": b_g_oof["band5_minus_band1_shot"]["hi"] if ev_tag == "y_success_direct" else np.nan,
                    }
                )

            # PL temporal holdout: y_success & y_shot
            p_succ = run_cv_fit(df_p, X_full[mask_p], df_p["y_success"].to_numpy(int), view_name, "lr", "P", [42])
            p_shot = run_cv_fit(df_p, X_full[mask_p], df_p["y_shot"].to_numpy(int), view_name, "lr", "P", [42])
            p_pl_succ = align_preds(p_succ["preds"], df_p_te["source_row"].to_numpy(), [42])[0]
            p_pl_shot = align_preds(p_shot["preds"], df_p_te["source_row"].to_numpy(), [42])[0]
            tr_oof_succ = p_succ["train_oof"]["p_calibrated"].to_numpy(float)
            saved_preds_a[(cohort_label, "P", view_name, "y_success")] = p_pl_succ
            saved_preds_a[(cohort_label, "P", view_name, "y_shot")] = p_pl_shot

            m_p_succ = eval_model_metrics(df_p_te["y_success"].to_numpy(int), [p_pl_succ], W_p)
            m_p_shot_cross = eval_model_metrics(df_p_te["y_shot"].to_numpy(int), [p_pl_succ], W_p)
            m_p_shot_direct = eval_model_metrics(df_p_te["y_shot"].to_numpy(int), [p_pl_shot], W_p)

            pl_edges = np.quantile(tr_oof_succ, [0.2, 0.4, 0.6, 0.8], method="linear")
            bands_p_tr = np.searchsorted(pl_edges, p_pl_succ, side="right")
            bands_p_dir = assign_direct_quintiles(p_pl_succ)
            b_p_tr = compute_bands_metrics(df_p_te["y_success"].to_numpy(int), df_p_te["y_shot"].to_numpy(int), p_pl_succ, bands_p_tr, W_p)
            b_p_dir = compute_bands_metrics(df_p_te["y_success"].to_numpy(int), df_p_te["y_shot"].to_numpy(int), p_pl_succ, bands_p_dir, W_p)

            cohort_out["pl_holdout"][view_name] = {
                "n_train": int(len(df_p) - len(df_p_te)),
                "n_test": int(len(df_p_te)),
                "matches_test": int(df_p_te["match_id"].nunique()),
                "prevalence_success_test": round(float(df_p_te["y_success"].mean()), 5),
                "prevalence_shot_test": round(float(df_p_te["y_shot"].mean()), 5),
                "train_oof_edges": [round(float(e), 6) for e in pl_edges],
                "eval_success": {k: v for k, v in m_p_succ.items() if not k.startswith("_")},
                "eval_shot_from_success_model": {k: v for k, v in m_p_shot_cross.items() if not k.startswith("_")},
                "eval_shot_direct_model": {k: v for k, v in m_p_shot_direct.items() if not k.startswith("_")},
                "bands_train_edges": b_p_tr,
                "bands_direct": b_p_dir,
            }
            for ev_tag, mobj in [
                ("y_success_direct", m_p_succ),
                ("y_shot_cross_from_success", m_p_shot_cross),
                ("y_shot_direct", m_p_shot_direct),
            ]:
                a_summary_rows.append(
                    {
                        "cohort": cohort_label, "front": "PL_2425_holdout", "view": view_name, "evaluation": ev_tag,
                        "n": int(len(df_p_te)), "matches": int(df_p_te["match_id"].nunique()),
                        "auc": mobj["auc"]["estimate"], "auc_lo": mobj["auc"]["lo"], "auc_hi": mobj["auc"]["hi"],
                        "brier": mobj["brier"]["estimate"], "brier_skill": mobj["brier_skill"]["estimate"],
                        "ece_uniform": mobj["ece_10bin_uniform"]["estimate"], "ece_quantile": mobj["ece_10bin_quantile"]["estimate"],
                        "cal_intercept": mobj["cal_intercept"]["estimate"], "cal_slope": mobj["cal_slope"]["estimate"],
                        "b5_m_b1_succ": b_p_tr["band5_minus_band1_success"]["estimate"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_succ_lo": b_p_tr["band5_minus_band1_success"]["lo"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_succ_hi": b_p_tr["band5_minus_band1_success"]["hi"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_shot": b_p_tr["band5_minus_band1_shot"]["estimate"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_shot_lo": b_p_tr["band5_minus_band1_shot"]["lo"] if ev_tag == "y_success_direct" else np.nan,
                        "b5_m_b1_shot_hi": b_p_tr["band5_minus_band1_shot"]["hi"] if ev_tag == "y_success_direct" else np.nan,
                    }
                )

        analysis_a["cohorts"][cohort_label] = cohort_out

        # Multi-league Band 5 - Band 1 and YoY/Home-Away on primary sequence_tabular Global OOF
        df_ml = df_g.copy()
        df_ml["p_seq"] = saved_preds_a[(cohort_label, "G", "sequence_tabular", "y_success")]
        bands_all_oof, _ = assign_oof_fold_bands(df_ml["p_seq"].to_numpy(float), df_ml["outer_fold"].to_numpy())
        df_ml["band_oof"] = bands_all_oof
        ml_res = {}
        for ci, comp in enumerate(MAIN_COMPETITIONS):
            dc = df_ml[df_ml["comp_season"] == comp].reset_index(drop=True)
            Wc = make_match_weights(dc["match_id"].to_numpy(), seed=SEED_A + 100 + ci)
            mc_s = eval_model_metrics(dc["y_success"].to_numpy(int), [dc["p_seq"].to_numpy(float)], Wc)
            mc_sh = eval_model_metrics(dc["y_shot"].to_numpy(int), [dc["p_seq"].to_numpy(float)], Wc)
            bc_oof = compute_bands_metrics(dc["y_success"].to_numpy(int), dc["y_shot"].to_numpy(int),
                                           dc["p_seq"].to_numpy(float), dc["band_oof"].to_numpy(int), Wc)
            bc_dir = compute_bands_metrics(dc["y_success"].to_numpy(int), dc["y_shot"].to_numpy(int),
                                           dc["p_seq"].to_numpy(float), assign_direct_quintiles(dc["p_seq"].to_numpy(float)), Wc)
            ml_res[comp] = {
                "n": int(len(dc)), "matches": int(dc["match_id"].nunique()),
                "auc_success": mc_s["auc"], "auc_shot": mc_sh["auc"],
                "bands_oof": bc_oof, "bands_direct": bc_dir,
            }
            a_ml_rows.append(
                {
                    "cohort": cohort_label, "comp_season": comp,
                    "n": int(len(dc)), "matches": int(dc["match_id"].nunique()),
                    "auc_success": mc_s["auc"]["estimate"], "auc_success_lo": mc_s["auc"]["lo"], "auc_success_hi": mc_s["auc"]["hi"],
                    "auc_shot": mc_sh["auc"]["estimate"], "auc_shot_lo": mc_sh["auc"]["lo"], "auc_shot_hi": mc_sh["auc"]["hi"],
                    "b5_m_b1_succ": bc_oof["band5_minus_band1_success"]["estimate"],
                    "b5_m_b1_succ_lo": bc_oof["band5_minus_band1_success"]["lo"],
                    "b5_m_b1_succ_hi": bc_oof["band5_minus_band1_success"]["hi"],
                    "b5_m_b1_shot": bc_oof["band5_minus_band1_shot"]["estimate"],
                    "b5_m_b1_shot_lo": bc_oof["band5_minus_band1_shot"]["lo"],
                    "b5_m_b1_shot_hi": bc_oof["band5_minus_band1_shot"]["hi"],
                    "b5_m_b1_succ_direct": bc_dir["band5_minus_band1_success"]["estimate"],
                    "b5_m_b1_shot_direct": bc_dir["band5_minus_band1_shot"]["estimate"],
                }
            )
        analysis_a["multileague"][cohort_label] = ml_res

        yoy_res = compute_pl_yoy_and_home_away(df_ml, "p_seq", seed_base=SEED_A + (200 if cohort_label == "open_10147" else 300))
        analysis_a["pl_yoy_and_home_away"][cohort_label] = yoy_res
        for r in yoy_res["pl_yoy_table"]:
            a_yoy_rows.append({"cohort": cohort_label, **r})

    # Short crosses diagnostic (how the ALL-trained model scores the 594 short crosses in Global & 252 in PL 24/25)
    p_all_g = saved_preds_a[("all_10741", "G", "sequence_tabular", "y_success")]
    bands_all_g, _ = assign_oof_fold_bands(p_all_g, sit_all["outer_fold"].to_numpy())
    short_g = ~sit_all["cohort_common_0p6"].to_numpy(bool)

    def short_diag(df_sub, p_vec, b_vec, is_short_vec, W_sub):
        res = {}
        for lbl, m in [("short", is_short_vec), ("open", ~is_short_vec)]:
            band_counts = {f"band_{b+1}": int(((b_vec == b) & m).sum()) for b in range(5)}
            band_shares = {f"band_{b+1}_share": round(float(((b_vec == b) & m).sum() / m.sum()), 5) for b in range(5)}
            y_s = df_sub["y_success"].to_numpy(int)
            y_sh = df_sub["y_shot"].to_numpy(int)
            # Sub-AUC (only rows in m)
            W_m = W_sub[:, m]
            auc_s = ci_dict(weighted_auc_vec(y_s[m], p_vec[m], W_m))
            auc_sh = ci_dict(weighted_auc_vec(y_sh[m], p_vec[m], W_m))
            res[lbl] = {
                "n": int(m.sum()),
                "success_n": int(y_s[m].sum()),
                "success_rate": round(float(y_s[m].mean()), 5),
                "shot_n": int(y_sh[m].sum()),
                "shot_rate": round(float(y_sh[m].mean()), 5),
                "pred_mean": round(float(p_vec[m].mean()), 5),
                "pred_median": round(float(np.median(p_vec[m])), 5),
                "pred_q25": round(float(np.quantile(p_vec[m], 0.25)), 5),
                "pred_q75": round(float(np.quantile(p_vec[m], 0.75)), 5),
                "band_counts": band_counts,
                "band_shares": band_shares,
                "auc_success": auc_s,
                "auc_shot": auc_sh,
            }
        # Also test difference in mean predicted probability (open - short)
        diff_p = wmean_vec(W_sub, p_vec, ~is_short_vec) - wmean_vec(W_sub, p_vec, is_short_vec)
        res["open_minus_short_mean_pred"] = ci_dict(diff_p)
        # Rank AUC of p_vec for identifying whether a cross is open vs short (future survival)
        res["auc_predicting_survival_gt_0p6s"] = ci_dict(weighted_auc_vec((~is_short_vec).astype(int), p_vec, W_sub))
        return res

    analysis_a["short_crosses"]["global_all10741_seq_lr"] = short_diag(sit_all, p_all_g, bands_all_g, short_g, W_g_all)

    p_all_p = saved_preds_a[("all_10741", "P", "sequence_tabular", "y_success")]
    pl_edges_all = analysis_a["cohorts"]["all_10741"]["pl_holdout"]["sequence_tabular"]["train_oof_edges"]
    bands_all_p = np.searchsorted(pl_edges_all, p_all_p, side="right")
    short_p = ~sit_pl_all_te["cohort_common_0p6"].to_numpy(bool)
    analysis_a["short_crosses"]["pl_all4239_seq_lr"] = short_diag(sit_pl_all_te, p_all_p, bands_all_p, short_p, W_p_all)

    # Save Analysis A CSVs
    pd.DataFrame(a_summary_rows).to_csv(RUN / "analysis_a_summary.csv", index=False)
    pd.DataFrame(a_ml_rows).to_csv(RUN / "analysis_a_multileague.csv", index=False)
    pd.DataFrame(a_yoy_rows).to_csv(RUN / "analysis_a_pl_yoy_clubs.csv", index=False)

    # ========================================================================
    # 2. ANALYSIS B: SIMPLE TACTICAL BASELINE VS SPATIAL MAPS + CALIBRATION
    # ========================================================================
    print("[2/3] Running Analysis B (Simple Tactical Baseline + Combined + Calibration)...", flush=True)
    X_comb_seq_10741 = np.hstack([X_sim_10741, X_seq_10741])
    X_comb_sum_10741 = np.hstack([X_sim_10741, X_sum_10741])

    ad06_preds = pd.read_parquet(AD06_REF / "predictions.parquet")

    b_models_rows = []
    b_contrasts_rows = []
    b_cal_rows = []
    analysis_b = {"models": {}, "contrasts": {}, "calibration": {}}

    for cohort_label, mask_g, df_g, W_g, mask_p, df_p, df_p_te, W_p in [
        ("open_10147", open_mask, sit_open, W_g_open, pl_open_mask, sit_pl_open, sit_pl_open_te, W_p_open),
        ("all_10741", np.ones(len(sit_all), dtype=bool), sit_all, W_g_all, pl_all_mask, sit_pl_all, sit_pl_all_te, W_p_all),
    ]:
        for front_name, mask_f, df_f, df_eval, W_f in [
            ("G", mask_g, df_g, df_g, W_g),
            ("P", mask_p, df_p, df_p_te, W_p),
        ]:
            eval_sr = df_eval["source_row"].to_numpy(np.int64)
            for target_col in ("y_success", "y_shot"):
                y_tr = df_f[target_col].to_numpy(int)
                y_ev = df_eval[target_col].to_numpy(int)

                for family, seeds in [("lr", [42]), ("xgb", [42, 43, 44])]:
                    # 1. Simple tactical (8 features)
                    res_sim = run_cv_fit(df_f, X_sim_10741[mask_f], y_tr, "simple", family, front_name, seeds)
                    p_sim = align_preds(res_sim["preds"], eval_sr, seeds)

                    # 2. Spatial maps (reuse saved frozen predictions when cohort==open_10147 & available!)
                    if cohort_label == "open_10147" and target_col == "y_success":
                        sq_df = pd.read_parquet(ARMS_REF / "cells" / f"{front_name}__p0p0__ref__{family}__sequence_tabular.parquet")
                        sm_df = pd.read_parquet(ARMS_REF / "cells" / f"{front_name}__p0p0__ref__{family}__summary_matched.parquet")
                        p_seq = align_preds(sq_df, eval_sr, seeds)
                        p_sum = align_preds(sm_df, eval_sr, seeds)
                    elif cohort_label == "open_10147" and target_col == "y_shot" and family == "lr":
                        sq_df = ad06_preds[
                            (ad06_preds["part"] == "B")
                            & (ad06_preds["front"] == front_name)
                            & (ad06_preds["target"] == "y_shot")
                            & (ad06_preds["cut"] == "p0p0")
                            & (ad06_preds["arm"] == "ref")
                            & (ad06_preds["family"] == "lr")
                            & (ad06_preds["view"] == "sequence_tabular")
                        ]
                        p_seq = align_preds(sq_df, eval_sr, seeds)
                        p_sum = [saved_preds_a[(cohort_label, front_name, "summary_matched", "y_shot")]]
                    elif family == "lr":
                        p_seq = [saved_preds_a[(cohort_label, front_name, "sequence_tabular", target_col)]]
                        p_sum = [saved_preds_a[(cohort_label, front_name, "summary_matched", target_col)]]
                    else:
                        # XGB for open_10147/y_shot or all_10741
                        res_sq = run_cv_fit(df_f, X_seq_10741[mask_f], y_tr, "sequence_tabular", family, front_name, seeds)
                        res_sm = run_cv_fit(df_f, X_sum_10741[mask_f], y_tr, "summary_matched", family, front_name, seeds)
                        p_seq = align_preds(res_sq["preds"], eval_sr, seeds)
                        p_sum = align_preds(res_sm["preds"], eval_sr, seeds)

                    # 3. Combined: Simple + Spatial (seq and sum)
                    res_cseq = run_cv_fit(df_f, X_comb_seq_10741[mask_f], y_tr, "combined_seq", family, front_name, seeds)
                    p_cseq = align_preds(res_cseq["preds"], eval_sr, seeds)
                    res_csum = run_cv_fit(df_f, X_comb_sum_10741[mask_f], y_tr, "combined_sum", family, front_name, seeds)
                    p_csum = align_preds(res_csum["preds"], eval_sr, seeds)

                    model_map = {
                        "simple_tactical": p_sim,
                        "spatial_seq_t0": p_seq,
                        "spatial_sum_t0": p_sum,
                        "combined_seq_t0": p_cseq,
                        "combined_sum_t0": p_csum,
                    }

                    # Also include clean +0.6s strike_frozen LR on open_10147 for formal calibration table
                    if cohort_label == "open_10147" and family == "lr":
                        if target_col == "y_success":
                            sf_df = pd.read_parquet(ARMS_REF / "cells" / f"{front_name}__p0p6__strike_frozen__lr__sequence_tabular.parquet")
                        else:
                            sf_df = ad06_preds[
                                (ad06_preds["part"] == "B")
                                & (ad06_preds["front"] == front_name)
                                & (ad06_preds["target"] == "y_shot")
                                & (ad06_preds["cut"] == "p0p6")
                                & (ad06_preds["arm"] == "strike_frozen")
                                & (ad06_preds["family"] == "lr")
                                & (ad06_preds["view"] == "sequence_tabular")
                            ]
                        model_map["spatial_seq_p0p6_clean"] = align_preds(sf_df, eval_sr, [42])

                    evals = {}
                    for mname, plist in model_map.items():
                        ev = eval_model_metrics(y_ev, plist, W_f)
                        evals[mname] = ev
                        key = f"{cohort_label}__{front_name}__{target_col}__{family}__{mname}"
                        analysis_b["models"][key] = {k: v for k, v in ev.items() if not k.startswith("_")}
                        row = {
                            "cohort": cohort_label, "front": front_name, "target": target_col,
                            "family": family, "model": mname, "n": int(len(df_eval)),
                            "auc": ev["auc"]["estimate"], "auc_lo": ev["auc"]["lo"], "auc_hi": ev["auc"]["hi"],
                            "brier": ev["brier"]["estimate"], "brier_lo": ev["brier"]["lo"], "brier_hi": ev["brier"]["hi"],
                            "brier_skill": ev["brier_skill"]["estimate"], "brier_skill_lo": ev["brier_skill"]["lo"], "brier_skill_hi": ev["brier_skill"]["hi"],
                            "ece_uniform": ev["ece_10bin_uniform"]["estimate"], "ece_uniform_lo": ev["ece_10bin_uniform"]["lo"], "ece_uniform_hi": ev["ece_10bin_uniform"]["hi"],
                            "ece_quantile": ev["ece_10bin_quantile"]["estimate"],
                            "cal_intercept": ev["cal_intercept"]["estimate"], "cal_intercept_lo": ev["cal_intercept"]["lo"], "cal_intercept_hi": ev["cal_intercept"]["hi"],
                            "cal_slope": ev["cal_slope"]["estimate"], "cal_slope_lo": ev["cal_slope"]["lo"], "cal_slope_hi": ev["cal_slope"]["hi"],
                            "cal_in_the_large": ev["cal_in_the_large"]["estimate"],
                        }
                        b_models_rows.append(row)
                        if cohort_label == "open_10147":
                            b_cal_rows.append(row)

                    # Paired contrasts
                    pairs = [
                        ("spatial_seq_t0", "simple_tactical"),
                        ("spatial_sum_t0", "simple_tactical"),
                        ("combined_seq_t0", "spatial_seq_t0"),
                        ("combined_seq_t0", "simple_tactical"),
                        ("combined_sum_t0", "spatial_sum_t0"),
                        ("combined_sum_t0", "simple_tactical"),
                    ]
                    for a_name, b_name in pairs:
                        diff = evals[a_name]["_auc_draws"] - evals[b_name]["_auc_draws"]
                        cd = ci_dict(diff)
                        ckey = f"{cohort_label}__{front_name}__{target_col}__{family}__{a_name}_minus_{b_name}"
                        analysis_b["contrasts"][ckey] = cd
                        b_contrasts_rows.append(
                            {
                                "cohort": cohort_label, "front": front_name, "target": target_col,
                                "family": family, "contrast": f"{a_name} - {b_name}",
                                "delta_auc": cd["estimate"], "ci_lo": cd["lo"], "ci_hi": cd["hi"],
                                "excludes_zero": bool(cd["lo"] > 0 or cd["hi"] < 0),
                            }
                        )
                    print(
                        f"  [B] {cohort_label} {front_name} {target_col} {family}: "
                        f"sim={evals['simple_tactical']['auc']['estimate']:.4f}, "
                        f"seq={evals['spatial_seq_t0']['auc']['estimate']:.4f}, "
                        f"comb={evals['combined_seq_t0']['auc']['estimate']:.4f}",
                        flush=True,
                    )

    pd.DataFrame(b_models_rows).to_csv(RUN / "analysis_b_models.csv", index=False)
    pd.DataFrame(b_contrasts_rows).to_csv(RUN / "analysis_b_contrasts.csv", index=False)
    pd.DataFrame(b_cal_rows).to_csv(RUN / "analysis_b_calibration.csv", index=False)

    out_json = {
        "protocol_sha256": sha256(IN_DIR / "BALLFREE_PROTOCOL_ADENDO07.md"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "analysis_a": analysis_a,
        "analysis_b": analysis_b,
    }
    (RUN / "metrics_ab.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n")
    print(f"[DONE] Analyses A & B completed in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
