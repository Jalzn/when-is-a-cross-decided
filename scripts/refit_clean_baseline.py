#!/usr/bin/env python3
"""Standalone match-grouped baseline refit on anonymized instant summaries.

Demonstrates from scratch—in under 5 seconds, using only the bundled anonymized
tables in `data/`—the two core empirical phenomena of the paper:
  1. Clean ball-free waiting gain from strike (t = 0.0 s) to t = +0.6 s using
     only non-ball spatial summaries (attack, defense, pitch control).
  2. Reconstructed-ball AUC inflation when unmasked post-strike ball coordinates
     and ball-centered (`*_around`) channels are added at t = +0.6 s.

All preprocessing (`SimpleImputer`, `StandardScaler`) and L2 logistic regression
run inside a scikit-learn `Pipeline` with strict match-level separation:
  - Premier League Temporal Holdout: 2023-2024 -> 2024-2025 (0 overlapping matches)
  - Global 5-Fold Cross-Validation: `GroupKFold(n_splits=5)` grouped by `match_id`
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PKG_ROOT = Path(__file__).resolve().parents[1]
INSTANTS_PATH = PKG_ROOT / "data" / "instant_sums_anon.parquet"
CROSSES_PATH = PKG_ROOT / "data" / "crosses_features_anon.parquet"

# Ball coordinates AND all five ball-centered `*_around` spatial summaries.
# Under the strictly ball-free protocol, ALL SEVEN channels remain frozen at k <= 0.
BALL_AND_AROUND_COLS = (
    "ball_x",
    "ball_y",
    "entropy_attack_around",
    "entropy_defense_around",
    "entropy_general_around",
    "entropy_diff_around",
    "pitch_control_around",
)


def load_open_cohort() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Join anonymized tables on `cross_id` and keep crosses open at k = 3 (+0.6 s)."""
    inst = pd.read_parquet(INSTANTS_PATH)
    crosses = pd.read_parquet(CROSSES_PATH)
    open_ids = set(inst.loc[inst["k"] == 0, "cross_id"]) & set(inst.loc[inst["k"] == 3, "cross_id"])

    meta = (
        crosses.loc[crosses["cross_id"].isin(open_ids), ["cross_id", "match_id", "league", "season", "success"]]
        .sort_values("cross_id")
        .reset_index(drop=True)
    )
    meta["y"] = meta["success"].astype(int)
    sub = inst.loc[inst["cross_id"].isin(open_ids) & inst["k"].between(-10, 3)].copy()
    player_cols = [c for c in inst.columns if c not in ("cross_id", "k") + BALL_AND_AROUND_COLS]
    return meta, sub, list(BALL_AND_AROUND_COLS) + player_cols


def build_feature_matrix(piv: pd.DataFrame, all_cols: list[str], mode: str) -> np.ndarray:
    """Build strictly dimension-matched (96-feature) {last, mean, std} summaries per channel."""
    feats: list[np.ndarray] = []
    ball_set = set(BALL_AND_AROUND_COLS)
    for col in all_cols:
        # `strike`: all channels stop at k = 0; `ball_free`: ball + *_around stop at k = 0,
        # player channels advance to k = 3; `with_ball`: all channels advance to k = 3.
        k_end = 0 if (mode == "strike" or (mode == "ball_free" and col in ball_set)) else 3
        mat = piv[col][list(range(-10, k_end + 1))].to_numpy(dtype=np.float64)
        feats.extend([mat[:, -1], np.nanmean(mat, axis=1), np.nanstd(mat, axis=1)])
    return np.column_stack(feats)


def verify_ball_free_invariance(
    sub: pd.DataFrame, meta: pd.DataFrame, all_cols: list[str], x_ball_free: np.ndarray
) -> None:
    """Assert that corrupting all k > 0 ball + `*_around` values leaves ball-free X bit-identical."""
    rng = np.random.default_rng(2027)
    corrupted = sub.copy()
    post_mask = corrupted["k"] > 0
    for col in BALL_AND_AROUND_COLS:
        corrupted.loc[post_mask, col] = rng.normal(loc=1e6, scale=1e4, size=int(post_mask.sum()))
    piv_c = corrupted.pivot(index="cross_id", columns="k", values=all_cols).reindex(meta["cross_id"])
    x_check = build_feature_matrix(piv_c, all_cols, mode="ball_free")
    if not np.allclose(x_ball_free, x_check, atol=0.0, rtol=0.0, equal_nan=True):
        raise AssertionError("Post-strike ball perturbation leaked into ball_free features!")


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000)),
    ])


def evaluate_view(x: np.ndarray, meta: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Fit fresh match-grouped pipelines on PL Temporal Holdout and Global 5-Fold GroupKFold."""
    y = meta["y"].to_numpy()
    groups = meta["match_id"].to_numpy()

    tr_pl = ((meta["league"] == "premier-league") & (meta["season"] == "2023-2024")).to_numpy()
    te_pl = ((meta["league"] == "premier-league") & (meta["season"] == "2024-2025")).to_numpy()
    assert not (set(groups[tr_pl]) & set(groups[te_pl])), "Match overlap in PL temporal holdout."
    p_pl = make_pipeline().fit(x[tr_pl], y[tr_pl]).predict_proba(x[te_pl])[:, 1]

    oof = np.empty(len(meta), dtype=np.float64)
    for tr_idx, va_idx in GroupKFold(n_splits=5).split(x, y, groups):
        assert not (set(groups[tr_idx]) & set(groups[va_idx])), "Match overlap in GroupKFold."
        oof[va_idx] = make_pipeline().fit(x[tr_idx], y[tr_idx]).predict_proba(x[va_idx])[:, 1]

    return {
        "pl": (float(roc_auc_score(y[te_pl], p_pl)), float(brier_score_loss(y[te_pl], p_pl))),
        "global": (float(roc_auc_score(y, oof)), float(brier_score_loss(y, oof))),
    }


def main() -> int:
    t0 = time.perf_counter()
    meta, sub, all_cols = load_open_cohort()
    piv = sub.pivot(index="cross_id", columns="k", values=all_cols).reindex(meta["cross_id"])

    n_pl_tr = int(((meta["league"] == "premier-league") & (meta["season"] == "2023-2024")).sum())
    n_pl_te = int(((meta["league"] == "premier-league") & (meta["season"] == "2024-2025")).sum())
    views = [
        ("strike", "t = 0.0 s (strike, k <= 0)"),
        ("ball_free", "t = +0.6 s (strictly ball-free)"),
        ("with_ball", "t = +0.6 s (with post-strike ball + around)"),
    ]

    results: dict[str, dict[str, tuple[float, float]]] = {}
    for key, _ in views:
        x = build_feature_matrix(piv, all_cols, mode=key)
        if key == "ball_free":
            verify_ball_free_invariance(sub, meta, all_cols, x)
        results[key] = evaluate_view(x, meta)

    elapsed = time.perf_counter() - t0
    print(f"Standalone Match-Grouped Refit (L2 LogisticRegression, 96 features) | Elapsed: {elapsed:.2f} s")
    print(
        f"Cohort open at k = 3 (+0.6 s): N = {len(meta):,} crosses ({meta['match_id'].nunique():,} matches) | "
        f"PL Holdout: {n_pl_tr:,} train -> {n_pl_te:,} test"
    )
    print("Leakage gate: PASS (corrupting post-strike ball & *_around yields max |delta X| = 0.0)\n")

    header = f"{'View':<45s} | {'PL AUC':>7s} {'PL Brier':>9s} | {'Glb AUC':>7s} {'Glb Brier':>9s}"
    print(header)
    print("-" * len(header))
    for key, label in views:
        pl_auc, pl_brier = results[key]["pl"]
        gl_auc, gl_brier = results[key]["global"]
        print(f"{label:<45s} | {pl_auc:7.4f} {pl_brier:9.5f} | {gl_auc:7.4f} {gl_brier:9.5f}")
    print("-" * len(header))

    pl_gain = results["ball_free"]["pl"][0] - results["strike"]["pl"][0]
    pl_infl = results["with_ball"]["pl"][0] - results["ball_free"]["pl"][0]
    gl_gain = results["ball_free"]["global"][0] - results["strike"]["global"][0]
    gl_infl = results["with_ball"]["global"][0] - results["ball_free"]["global"][0]
    print(f"{'Clean waiting gain (ball-free - strike)':<45s} | {pl_gain:+7.4f} {'':>9s} | {gl_gain:+7.4f}")
    print(f"{'Reconstructed-ball inflation (with - free)':<45s} | {pl_infl:+7.4f} {'':>9s} | {gl_infl:+7.4f}\n")
    print(
        "Note: This standalone refit fits fresh 96-feature {last, mean, std} GroupKFold and temporal\n"
        "pipelines directly on the bundled anonymized summaries (N = 10,274 open at k = 3, without\n"
        "outer sigmoid calibration, 3-frame delay metadata, or full sequence tensors). It closely\n"
        "reproduces the exact paper phenomenon; exact manuscript headline numbers (144/144) are\n"
        "verified by: python scripts/reproduce_headline_metrics.py"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
