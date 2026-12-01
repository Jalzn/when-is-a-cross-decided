"""Replicação Multi-Liga do Escore na Batida, Controle Casa/Fora e Mapa Tático (Adendo 05 / 1B).

Executa apenas sobre predições OOF congeladas (zero treino, zero GPU).
Projetado para rodar na CPU do servidor <compute-node> a partir de:
  - situations_global.parquet (10.147 cruzamentos, 1.037 partidas)
  - bootstrap_global_pool.npz (sorteios agrupados por partida de 20261101-grouped-baselines-01)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

SEED_MAIN = 20261128
N_BOOT = 1000
N_SPLITS = 1000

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
DESCRIPTORS = [
    "dist_byline_m",
    "dist_goal_axis_m",
    "teammates_in_box",
    "opp_outfield_in_box",
    "box_balance",
    "nearest_opponent_m",
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wmean(w: np.ndarray, v: np.ndarray, sel: np.ndarray) -> np.ndarray:
    ok = sel & np.isfinite(v)
    num = w[:, ok] @ v[ok]
    den = w[:, ok].sum(axis=1)
    out = np.full(w.shape[0], np.nan, dtype=float)
    valid = den > 0
    out[valid] = num[valid] / den[valid]
    return out


def summarize_ci(arr: np.ndarray, digits: int = 5) -> dict[str, float]:
    draws = arr[1:]
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "estimate": round(float(arr[0]), digits),
        "lo": round(float(lo), digits),
        "hi": round(float(hi), digits),
        "n_valid_draws": int(len(draws)),
    }


def make_match_bootstrap_weights(
    match_ids: np.ndarray,
    saved_pool: tuple[np.ndarray, np.ndarray] | None = None,
    seed: int | None = None,
    n_boot: int = N_BOOT,
) -> np.ndarray:
    """Retorna matriz (n_boot + 1, n_rows) com linha 0 = pesos unitários e linhas 1..B = bootstrap por partida."""
    m_str = match_ids.astype(str)
    if saved_pool is not None:
        pool_mids, pool_counts = saved_pool
        order = {m: i for i, m in enumerate(pool_mids.astype(str))}
        idx = np.array([order[m] for m in m_str], dtype=np.int64)
        counts = pool_counts[:, idx].astype(float)
    else:
        uniq = np.sort(np.unique(m_str))
        m_to_i = {m: i for i, m in enumerate(uniq)}
        idx = np.array([m_to_i[m] for m in m_str], dtype=np.int64)
        n_m = len(uniq)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_m, size=(n_boot, n_m))
        # Count occurrences per match in each draw
        match_counts = np.zeros((n_boot, n_m), dtype=np.int64)
        for b in range(n_boot):
            match_counts[b] = np.bincount(draws[b], minlength=n_m)
        counts = match_counts[:, idx].astype(float)
    return np.vstack([np.ones(len(m_str), dtype=float), counts])


def assign_oof_train_fold_bands(scores: np.ndarray, outer_folds: np.ndarray) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Para cada outer_fold, calcula os 4 limites de quintil nos outros 4 folds e aplica ao fold atual."""
    bands = np.empty(len(scores), dtype=np.int64)
    edges_by_fold: dict[str, list[float]] = {}
    for f in sorted(np.unique(outer_folds)):
        tr_mask = outer_folds != f
        te_mask = outer_folds == f
        edges = np.quantile(scores[tr_mask], [0.2, 0.4, 0.6, 0.8], method="linear")
        bands[te_mask] = np.searchsorted(edges, scores[te_mask], side="right")
        edges_by_fold[str(int(f))] = [round(float(e), 6) for e in edges]
    return bands, edges_by_fold


def compute_scope_part_a(
    d: pd.DataFrame,
    score_col: str,
    band_oof_col: str,
    w: np.ndarray,
    include_descriptors: bool = True,
) -> dict:
    y = d["y_success"].to_numpy(dtype=float)
    shot = d["y_shot"].to_numpy(dtype=float)
    score = d[score_col].to_numpy(dtype=float)
    band_oof = d[band_oof_col].to_numpy(dtype=np.int64)
    band_direct = pd.qcut(pd.Series(score).rank(method="first"), 5, labels=False).to_numpy(dtype=np.int64)

    res: dict = {
        "n": int(len(d)),
        "matches": int(d["match_id"].nunique()),
        "teams": int(d["team"].nunique()),
        "mean_score": round(float(score.mean()), 5),
        "success_rate_overall": round(float(y.mean()), 5),
        "shot_rate_overall": round(float(shot.mean()), 5),
        "shot_rate_given_success": round(float(shot[y == 1].mean()), 5) if (y == 1).any() else None,
        "shot_rate_given_failure": round(float(shot[y == 0].mean()), 5) if (y == 0).any() else None,
        "brier_success": round(float(brier_score_loss(y, score)), 5),
        "bands_train_fold_edges": {},
        "bands_direct_quintiles": {},
    }

    for key, b_arr in (("bands_train_fold_edges", band_oof), ("bands_direct_quintiles", band_direct)):
        block: dict = {}
        for b in range(5):
            sel = b_arr == b
            n_b = int(sel.sum())
            block[str(b)] = {
                "n": n_b,
                "share": round(float(n_b / len(d)), 5),
                "mean_score": round(float(score[sel].mean()), 5) if n_b > 0 else None,
                "success_rate": summarize_ci(wmean(w, y, sel)) if n_b > 0 else None,
                "shot_rate": summarize_ci(wmean(w, shot, sel)) if n_b > 0 else None,
            }
        block["top_minus_bottom_success"] = summarize_ci(wmean(w, y, b_arr == 4) - wmean(w, y, b_arr == 0))
        block["top_minus_bottom_shot"] = summarize_ci(wmean(w, shot, b_arr == 4) - wmean(w, shot, b_arr == 0))
        res[key] = block

    auc_s = np.array([roc_auc_score(y, score, sample_weight=row) for row in w])
    auc_sh = np.array([roc_auc_score(shot, score, sample_weight=row) for row in w])
    res["auc_success"] = summarize_ci(auc_s)
    res["auc_shot"] = summarize_ci(auc_sh)

    if include_descriptors:
        desc_out: dict = {}
        for name in DESCRIPTORS:
            v = d[name].to_numpy(dtype=float)
            desc_out[name] = {
                "by_band_mean": {str(b): round(float(np.nanmean(v[band_oof == b])), 4) for b in range(5)},
                "bottom": summarize_ci(wmean(w, v, band_oof == 0), digits=4),
                "top": summarize_ci(wmean(w, v, band_oof == 4), digits=4),
                "top_minus_bottom": summarize_ci(wmean(w, v, band_oof == 4) - wmean(w, v, band_oof == 0), digits=4),
            }
        res["descriptors_by_band"] = desc_out
    return res


def team_metrics_table(d: pd.DataFrame, score_col: str, band_col: str) -> pd.DataFrame:
    df_tmp = pd.DataFrame(
        {
            "team": d["team"].to_numpy(),
            "match_id": d["match_id"].to_numpy(),
            "score": d[score_col].to_numpy(dtype=float),
            "bottom": (d[band_col].to_numpy() == 0).astype(float),
            "top": (d[band_col].to_numpy() == 4).astype(float),
            "y": d["y_success"].to_numpy(dtype=float),
            "shot": d["y_shot"].to_numpy(dtype=float),
            "resid": d["y_success"].to_numpy(dtype=float) - d[score_col].to_numpy(dtype=float),
        }
    )
    g = df_tmp.groupby("team", sort=True)
    return pd.DataFrame(
        {
            "matches": g["match_id"].nunique(),
            "n": g.size(),
            "mean_score": g["score"].mean(),
            "share_bottom": g["bottom"].mean(),
            "share_top": g["top"].mean(),
            "success_rate": g["y"].mean(),
            "shot_rate": g["shot"].mean(),
            "residual": g["resid"].mean(),
        }
    )


def fast_team_split_corrs(
    d: pd.DataFrame,
    score_col: str,
    band_col: str,
    seed: int = SEED_MAIN,
    n_splits: int = N_SPLITS,
) -> dict:
    """Calcula metades cronológicas (ímpares vs pares) e 1.000 divisões aleatórias por time."""
    metrics = ["mean_score", "share_bottom", "residual", "success_rate"]
    # Pre-aggregate per (team, match_id) for super fast & exact split-half computation
    tmp = pd.DataFrame(
        {
            "team": d["team"].to_numpy(),
            "match_id": d["match_id"].to_numpy(),
            "date": d["date"].to_numpy(),
            "score": d[score_col].to_numpy(dtype=float),
            "bottom": (d[band_col].to_numpy() == 0).astype(float),
            "y": d["y_success"].to_numpy(dtype=float),
            "resid": d["y_success"].to_numpy(dtype=float) - d[score_col].to_numpy(dtype=float),
        }
    )
    pm = (
        tmp.groupby(["team", "match_id", "date"], sort=False)
        .agg(
            n=("score", "size"),
            sum_score=("score", "sum"),
            sum_bottom=("bottom", "sum"),
            sum_y=("y", "sum"),
            sum_resid=("resid", "sum"),
        )
        .reset_index()
        .sort_values(["team", "date", "match_id"])
        .reset_index(drop=True)
    )

    teams = sorted(pm["team"].unique().tolist())
    n_t = len(teams)
    # Store per-team arrays of shape (n_matches_team, 5): [n, sum_score, sum_bottom, sum_resid, sum_y]
    team_mats = []
    for t in teams:
        sub = pm[pm["team"] == t]
        arr = sub[["n", "sum_score", "sum_bottom", "sum_resid", "sum_y"]].to_numpy(dtype=float)
        team_mats.append(arr)

    def eval_split(indices_a: list[np.ndarray]) -> dict[str, float]:
        va = np.empty((n_t, 4), dtype=float)
        vb = np.empty((n_t, 4), dtype=float)
        for i, mat in enumerate(team_mats):
            mask_a = np.zeros(len(mat), dtype=bool)
            mask_a[indices_a[i]] = True
            sa = mat[mask_a].sum(axis=0)
            sb = mat[~mask_a].sum(axis=0)
            va[i] = sa[1:] / sa[0]
            vb[i] = sb[1:] / sb[0]
        return {m: float(spearmanr(va[:, j], vb[:, j]).statistic) for j, m in enumerate(metrics)}

    chrono_idx = [np.arange(0, len(mat), 2) for mat in team_mats]
    chrono = eval_split(chrono_idx)

    rng = np.random.default_rng(seed)
    rand_vals = {m: np.empty(n_splits, dtype=float) for m in metrics}
    for s in range(n_splits):
        idx_list = [rng.permutation(len(mat))[: len(mat) // 2] for mat in team_mats]
        res = eval_split(idx_list)
        for m in metrics:
            rand_vals[m][s] = res[m]

    out = {}
    for m in metrics:
        vals = rand_vals[m]
        vals = vals[np.isfinite(vals)]
        out[m] = {
            "chronological_odd_even": round(float(chrono[m]), 4),
            "random_median": round(float(np.median(vals)), 4),
            "random_p2.5": round(float(np.quantile(vals, 0.025)), 4),
            "random_p97.5": round(float(np.quantile(vals, 0.975)), 4),
            "n_valid_splits": int(len(vals)),
        }
    return out


def compute_home_away_control(
    d: pd.DataFrame,
    score_col: str,
    band_col: str,
    seed: int = SEED_MAIN + 101,
    n_boot: int = N_BOOT,
) -> dict:
    """Correlação de Spearman Casa vs Fora por time + IC 95% via bootstrap por partida."""
    metrics = ["mean_score", "share_bottom", "residual", "success_rate"]
    th = team_metrics_table(d[d["is_home"]], score_col, band_col)
    ta = team_metrics_table(d[~d["is_home"]], score_col, band_col)
    common = th.index.intersection(ta.index)
    th = th.loc[common]
    ta = ta.loc[common]

    # Pre-aggregate per (match_id, team, is_home) for fast match-level bootstrap of home-away Spearman
    tmp = pd.DataFrame(
        {
            "match_id": d["match_id"].astype(str).to_numpy(),
            "team": d["team"].to_numpy(),
            "is_home": d["is_home"].to_numpy(dtype=bool),
            "score": d[score_col].to_numpy(dtype=float),
            "bottom": (d[band_col].to_numpy() == 0).astype(float),
            "y": d["y_success"].to_numpy(dtype=float),
            "resid": d["y_success"].to_numpy(dtype=float) - d[score_col].to_numpy(dtype=float),
        }
    )
    tmp = tmp[tmp["team"].isin(set(common))]
    pm = (
        tmp.groupby(["match_id", "team", "is_home"], sort=False)
        .agg(
            n=("score", "size"),
            sum_score=("score", "sum"),
            sum_bottom=("bottom", "sum"),
            sum_resid=("resid", "sum"),
            sum_y=("y", "sum"),
        )
        .reset_index()
    )

    uniq_m = np.sort(pm["match_id"].unique())
    m_to_i = {m: i for i, m in enumerate(uniq_m)}
    team_list = sorted(common.tolist())
    t_to_i = {t: i for i, t in enumerate(team_list)}
    n_m, n_t = len(uniq_m), len(team_list)

    # Tensors: (n_m, n_t, 5) for home and away
    H = np.zeros((n_m, n_t, 5), dtype=float)
    A = np.zeros((n_m, n_t, 5), dtype=float)
    for row in pm.itertuples(index=False):
        mi = m_to_i[row.match_id]
        ti = t_to_i[row.team]
        vec = [row.n, row.sum_score, row.sum_bottom, row.sum_resid, row.sum_y]
        if row.is_home:
            H[mi, ti] += vec
        else:
            A[mi, ti] += vec

    rng = np.random.default_rng(seed)
    boot_rhos = {m: [] for m in metrics}
    boot_diff_score = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_m, size=n_m)
        cnt = np.bincount(draw, minlength=n_m).astype(float)
        hs = np.tensordot(cnt, H, axes=([0], [0]))  # (n_t, 5)
        as_ = np.tensordot(cnt, A, axes=([0], [0]))
        ok = (hs[:, 0] > 0) & (as_[:, 0] > 0)
        if ok.sum() < 4:
            continue
        hv = hs[ok, 1:] / hs[ok, 0:1]
        av = as_[ok, 1:] / as_[ok, 0:1]
        for j, m in enumerate(metrics):
            r = spearmanr(hv[:, j], av[:, j]).statistic
            if np.isfinite(r):
                boot_rhos[m].append(float(r))
        boot_diff_score.append(float(np.mean(hv[:, 0] - av[:, 0])))

    out: dict = {
        "n_teams": int(len(common)),
        "home_matches_per_team_min": int(th["matches"].min()),
        "away_matches_per_team_min": int(ta["matches"].min()),
        "home_crosses_per_team_min": int(th["n"].min()),
        "away_crosses_per_team_min": int(ta["n"].min()),
        "mean_score_home_avg": round(float(th["mean_score"].mean()), 5),
        "mean_score_away_avg": round(float(ta["mean_score"].mean()), 5),
        "mean_score_home_minus_away": {
            "estimate": round(float((th["mean_score"] - ta["mean_score"]).mean()), 5),
            "lo": round(float(np.quantile(boot_diff_score, 0.025)), 5),
            "hi": round(float(np.quantile(boot_diff_score, 0.975)), 5),
        },
        "correlations": {},
    }
    for m in metrics:
        sp = spearmanr(th[m], ta[m])
        pe = pearsonr(th[m], ta[m])
        lo, hi = np.quantile(boot_rhos[m], [0.025, 0.975])
        out["correlations"][m] = {
            "spearman_rho": round(float(sp.statistic), 4),
            "spearman_p": round(float(sp.pvalue), 5),
            "pearson_r": round(float(pe.statistic), 4),
            "match_boot_lo": round(float(lo), 4),
            "match_boot_hi": round(float(hi), 4),
        }
    return out


def compute_variance_decomposition(teams_df: pd.DataFrame) -> dict:
    """Decompõe Var(success_rate) entre times em mistura de situações (mean_score) vs resíduo."""
    y = teams_df["success_rate"].to_numpy(dtype=float)
    p = teams_df["mean_score"].to_numpy(dtype=float)
    r = teams_df["residual"].to_numpy(dtype=float)
    n = teams_df["n"].to_numpy(dtype=float)

    var_y = float(np.var(y, ddof=1))
    var_p = float(np.var(p, ddof=1))
    var_r = float(np.var(r, ddof=1))
    cov_pr = float(np.cov(p, r, ddof=1)[0, 1])

    # OLS y = a + b * p
    slope, intercept = np.polyfit(p, y, 1)
    y_hat = intercept + slope * p
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2_ols = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    # Weighted OLS by n crosses
    w = n / n.sum()
    p_w = float(np.sum(w * p))
    y_w = float(np.sum(w * y))
    cov_py_w = float(np.sum(w * (p - p_w) * (y - y_w)))
    var_p_w = float(np.sum(w * (p - p_w) ** 2))
    var_y_w = float(np.sum(w * (y - y_w) ** 2))
    r2_weighted = float((cov_py_w ** 2) / (var_p_w * var_y_w)) if (var_p_w > 0 and var_y_w > 0) else np.nan

    # Expected binomial sampling variance under calibrated probabilities: mean(p_i * (1 - p_i) / n_i)
    expected_binom_noise = float(np.mean(p * (1.0 - p) / n))

    sp = spearmanr(p, y)
    pe = pearsonr(p, y)
    return {
        "n_teams": int(len(teams_df)),
        "var_success": round(var_y, 7),
        "var_mean_score": round(var_p, 7),
        "var_residual": round(var_r, 7),
        "cov_score_residual": round(cov_pr, 7),
        "identity_check_diff": round(abs(var_y - (var_p + var_r + 2.0 * cov_pr)), 10),
        "share_var_score_over_success": round(var_p / var_y, 4) if var_y > 0 else None,
        "share_var_residual_over_success": round(var_r / var_y, 4) if var_y > 0 else None,
        "ols_r2_score_to_success": round(r2_ols, 4),
        "ols_slope": round(float(slope), 4),
        "ols_intercept": round(float(intercept), 4),
        "weighted_r2_score_to_success": round(r2_weighted, 4),
        "pearson_r_score_vs_success": round(float(pe.statistic), 4),
        "pearson_p": round(float(pe.pvalue), 5),
        "spearman_rho_score_vs_success": round(float(sp.statistic), 4),
        "spearman_p": round(float(sp.pvalue), 5),
        "expected_binomial_noise_var": round(expected_binom_noise, 7),
        "ratio_expected_noise_to_var_residual": round(expected_binom_noise / var_r, 4) if var_r > 0 else None,
        "ratio_expected_noise_to_var_success": round(expected_binom_noise / var_y, 4) if var_y > 0 else None,
    }


def compute_pl_yoy(
    df: pd.DataFrame,
    score_col: str,
    band_col: str,
    seed: int = SEED_MAIN + 202,
    n_boot: int = N_BOOT,
) -> tuple[dict, pd.DataFrame]:
    """Consistência ano-contra-ano na Premier League (2023/24 x 2024/25) nos 17 times comuns."""
    metrics = ["mean_score", "share_bottom", "residual", "success_rate", "shot_rate"]
    d23 = df[df["comp_season"] == "premier-league/2023-2024"]
    d24 = df[df["comp_season"] == "premier-league/2024-2025"]
    t23 = team_metrics_table(d23, score_col, band_col)
    t24 = team_metrics_table(d24, score_col, band_col)
    common = sorted(t23.index.intersection(t24.index).tolist())
    merged = t23.loc[common].add_suffix("_2324").join(t24.loc[common].add_suffix("_2425"))

    # Match-level bootstrap separately within 23/24 and 24/25
    def prep_season_tensor(d_sub: pd.DataFrame) -> tuple[np.ndarray, int]:
        tmp = pd.DataFrame(
            {
                "match_id": d_sub["match_id"].astype(str).to_numpy(),
                "team": d_sub["team"].to_numpy(),
                "score": d_sub[score_col].to_numpy(dtype=float),
                "bottom": (d_sub[band_col].to_numpy() == 0).astype(float),
                "resid": d_sub["y_success"].to_numpy(dtype=float) - d_sub[score_col].to_numpy(dtype=float),
                "y": d_sub["y_success"].to_numpy(dtype=float),
                "shot": d_sub["y_shot"].to_numpy(dtype=float),
            }
        )
        tmp = tmp[tmp["team"].isin(set(common))]
        pm = (
            tmp.groupby(["match_id", "team"], sort=False)
            .agg(
                n=("score", "size"),
                sum_score=("score", "sum"),
                sum_bottom=("bottom", "sum"),
                sum_resid=("resid", "sum"),
                sum_y=("y", "sum"),
                sum_shot=("shot", "sum"),
            )
            .reset_index()
        )
        um = np.sort(pm["match_id"].unique())
        m_i = {m: i for i, m in enumerate(um)}
        t_i = {t: i for i, t in enumerate(common)}
        T = np.zeros((len(um), len(common), 6), dtype=float)
        for row in pm.itertuples(index=False):
            T[m_i[row.match_id], t_i[row.team]] += [
                row.n,
                row.sum_score,
                row.sum_bottom,
                row.sum_resid,
                row.sum_y,
                row.sum_shot,
            ]
        return T, len(um)

    T23, m23 = prep_season_tensor(d23)
    T24, m24 = prep_season_tensor(d24)
    rng = np.random.default_rng(seed)
    boot_rhos = {m: [] for m in metrics}
    for _ in range(n_boot):
        c23 = np.bincount(rng.integers(0, m23, size=m23), minlength=m23).astype(float)
        c24 = np.bincount(rng.integers(0, m24, size=m24), minlength=m24).astype(float)
        s23 = np.tensordot(c23, T23, axes=([0], [0]))
        s24 = np.tensordot(c24, T24, axes=([0], [0]))
        ok = (s23[:, 0] > 0) & (s24[:, 0] > 0)
        if ok.sum() < 4:
            continue
        v23 = s23[ok, 1:] / s23[ok, 0:1]
        v24 = s24[ok, 1:] / s24[ok, 0:1]
        for j, m in enumerate(metrics):
            r = spearmanr(v23[:, j], v24[:, j]).statistic
            if np.isfinite(r):
                boot_rhos[m].append(float(r))

    out = {"n_common_teams": int(len(common)), "teams": common, "correlations": {}, "sensitivity_ge20_both": {}}
    for m in metrics:
        sp = spearmanr(merged[f"{m}_2324"], merged[f"{m}_2425"])
        pe = pearsonr(merged[f"{m}_2324"], merged[f"{m}_2425"])
        lo, hi = np.quantile(boot_rhos[m], [0.025, 0.975])
        out["correlations"][m] = {
            "spearman_rho": round(float(sp.statistic), 4),
            "spearman_p": round(float(sp.pvalue), 5),
            "pearson_r": round(float(pe.statistic), 4),
            "match_boot_lo": round(float(lo), 4),
            "match_boot_hi": round(float(hi), 4),
        }

    # Sensitivity excluding teams with <20 matches in either season (e.g., Newcastle 19m in 23/24)
    elig = merged[(merged["matches_2324"] >= 20) & (merged["matches_2425"] >= 20)]
    out["sensitivity_ge20_both"]["n_teams"] = int(len(elig))
    for m in metrics:
        sp = spearmanr(elig[f"{m}_2324"], elig[f"{m}_2425"])
        out["sensitivity_ge20_both"][m] = {
            "spearman_rho": round(float(sp.statistic), 4),
            "spearman_p": round(float(sp.pvalue), 5),
        }
    return out, merged


def compute_part_c(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Grade espacial 5m x 5m e matriz faixa de distância à linha de fundo x saldo na área."""
    d = df.copy()
    # 5m x 5m grid: byline [-5, 0), [0, 5), ..., [35, 40) and |y| [20, 25), [25, 30), [30, 35), [35, 40)
    byline_edges = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    y_edges = [20.0, 25.0, 30.0, 35.0, 40.0]
    d["byline_lo"] = pd.cut(d["dist_byline_m"], bins=byline_edges, right=False, labels=byline_edges[:-1]).astype(float)
    d["y_lo"] = pd.cut(d["dist_goal_axis_m"], bins=y_edges, right=False, labels=y_edges[:-1]).astype(float)

    grid = (
        d.dropna(subset=["byline_lo", "y_lo"])
        .groupby(["byline_lo", "y_lo"], sort=True)
        .agg(
            n=("cross_id", "size"),
            mean_score_seq=("p_seq_oof", "mean"),
            mean_score_sum=("p_sum_oof", "mean"),
            success_rate=("y_success", "mean"),
            shot_rate=("y_shot", "mean"),
            mean_box_balance=("box_balance", "mean"),
            mean_teammates_in_box=("teammates_in_box", "mean"),
            mean_opp_outfield_in_box=("opp_outfield_in_box", "mean"),
            mean_nearest_opp_m=("nearest_opponent_m", "mean"),
        )
        .reset_index()
    )
    grid["byline_hi"] = grid["byline_lo"] + 5.0
    grid["y_hi"] = grid["y_lo"] + 5.0
    grid["byline_bin"] = grid.apply(lambda r: f"[{int(r.byline_lo)},{int(r.byline_hi)})", axis=1)
    grid["y_abs_bin"] = grid.apply(lambda r: f"[{int(r.y_lo)},{int(r.y_hi)})", axis=1)
    grid["meets_n30"] = grid["n"] >= 30
    grid = grid[
        [
            "byline_bin",
            "byline_lo",
            "byline_hi",
            "y_abs_bin",
            "y_lo",
            "y_hi",
            "n",
            "meets_n30",
            "mean_score_seq",
            "mean_score_sum",
            "success_rate",
            "shot_rate",
            "mean_box_balance",
            "mean_teammates_in_box",
            "mean_opp_outfield_in_box",
            "mean_nearest_opp_m",
        ]
    ]

    # Matrix: byline distance zone x box_balance
    def byline_zone(x: float) -> str:
        if x < 5.0:
            return "00-05m (<=5m)"
        if x < 10.0:
            return "05-10m"
        if x < 15.0:
            return "10-15m"
        if x < 20.0:
            return "15-20m"
        if x < 25.0:
            return "20-25m"
        return "25m+"

    def bal_bin(b: float) -> str:
        bi = int(round(b))
        if bi <= -4:
            return "<=-4"
        if bi >= 0:
            return ">=0"
        return str(bi)

    zone_order = ["00-05m (<=5m)", "05-10m", "10-15m", "15-20m", "20-25m", "25m+"]
    bal_order = ["<=-4", "-3", "-2", "-1", ">=0"]
    d["byline_zone"] = pd.Categorical(d["dist_byline_m"].map(byline_zone), categories=zone_order, ordered=True)
    d["box_balance_bin"] = pd.Categorical(d["box_balance"].map(bal_bin), categories=bal_order, ordered=True)

    mat = (
        d.groupby(["byline_zone", "box_balance_bin"], observed=False)
        .agg(
            n=("cross_id", "size"),
            mean_score_seq=("p_seq_oof", "mean"),
            mean_score_sum=("p_sum_oof", "mean"),
            success_rate=("y_success", "mean"),
            shot_rate=("y_shot", "mean"),
        )
        .reset_index()
    )
    mat["meets_n30"] = mat["n"] >= 30

    # Cross-league spatial stability check: PL (23/24 + 24/25) vs Brasileirão 2023 on 5m x 5m grid
    pl_mask = d["league"] == "premier-league"
    br_mask = d["league"] == "brasileirao"
    g_pl = (
        d[pl_mask]
        .dropna(subset=["byline_lo", "y_lo"])
        .groupby(["byline_lo", "y_lo"])
        .agg(n_pl=("cross_id", "size"), score_pl=("p_seq_oof", "mean"), succ_pl=("y_success", "mean"), shot_pl=("y_shot", "mean"))
    )
    g_br = (
        d[br_mask]
        .dropna(subset=["byline_lo", "y_lo"])
        .groupby(["byline_lo", "y_lo"])
        .agg(n_br=("cross_id", "size"), score_br=("p_seq_oof", "mean"), succ_br=("y_success", "mean"), shot_br=("y_shot", "mean"))
    )
    g_ov = g_pl.join(g_br, how="inner")
    g_ov20 = g_ov[(g_ov["n_pl"] >= 20) & (g_ov["n_br"] >= 20)]

    # Calibration across grid cells with N >= 30
    g30 = grid[grid["meets_n30"]]
    m30 = mat[mat["meets_n30"]]

    summary = {
        "total_crosses": int(len(d)),
        "grid_total_cells": int(len(grid)),
        "grid_cells_n_ge_30": int(len(g30)),
        "grid_crosses_in_n_ge_30": int(g30["n"].sum()),
        "grid_coverage_share_n_ge_30": round(float(g30["n"].sum() / len(d)), 4),
        "grid_n30_score_min": round(float(g30["mean_score_seq"].min()), 4),
        "grid_n30_score_max": round(float(g30["mean_score_seq"].max()), 4),
        "grid_n30_success_min": round(float(g30["success_rate"].min()), 4),
        "grid_n30_success_max": round(float(g30["success_rate"].max()), 4),
        "grid_n30_shot_min": round(float(g30["shot_rate"].min()), 4),
        "grid_n30_shot_max": round(float(g30["shot_rate"].max()), 4),
        "grid_n30_spearman_score_vs_success": round(float(spearmanr(g30["mean_score_seq"], g30["success_rate"]).statistic), 4),
        "grid_n30_spearman_score_vs_shot": round(float(spearmanr(g30["mean_score_seq"], g30["shot_rate"]).statistic), 4),
        "grid_n30_mae_score_vs_success": round(float((g30["mean_score_seq"] - g30["success_rate"]).abs().mean()), 4),
        "matrix_cells_n_ge_30": int(len(m30)),
        "matrix_total_cells": int(len(mat)),
        "matrix_n30_score_min": round(float(m30["mean_score_seq"].min()), 4),
        "matrix_n30_score_max": round(float(m30["mean_score_seq"].max()), 4),
        "matrix_n30_success_min": round(float(m30["success_rate"].min()), 4),
        "matrix_n30_success_max": round(float(m30["success_rate"].max()), 4),
        "matrix_n30_shot_min": round(float(m30["shot_rate"].min()), 4),
        "matrix_n30_shot_max": round(float(m30["shot_rate"].max()), 4),
        "matrix_n30_spearman_score_vs_success": round(float(spearmanr(m30["mean_score_seq"], m30["success_rate"]).statistic), 4),
        "matrix_n30_spearman_score_vs_shot": round(float(spearmanr(m30["mean_score_seq"], m30["shot_rate"]).statistic), 4),
        "cross_league_grid_stability_pl_vs_br_n20": {
            "n_cells": int(len(g_ov20)),
            "spearman_score": round(float(spearmanr(g_ov20["score_pl"], g_ov20["score_br"]).statistic), 4),
            "pearson_score": round(float(pearsonr(g_ov20["score_pl"], g_ov20["score_br"]).statistic), 4),
            "spearman_success": round(float(spearmanr(g_ov20["succ_pl"], g_ov20["succ_br"]).statistic), 4),
            "spearman_shot": round(float(spearmanr(g_ov20["shot_pl"], g_ov20["shot_br"]).statistic), 4),
        },
    }
    return grid, mat, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--bootstrap-pool", type=Path, required=True)
    args = ap.parse_args()

    wd = args.work_dir.resolve()
    pq_path = wd / "situations_global.parquet"
    df = pd.read_parquet(pq_path)
    assert len(df) == 10147, f"Expected 10147 rows, got {len(df)}"

    # Load saved global bootstrap pool (1,037 matches)
    z = np.load(args.bootstrap_pool, allow_pickle=True)
    saved_pool = (z["match_id"], z["counts"])
    assert len(saved_pool[0]) == df["match_id"].nunique()
    assert set(saved_pool[0].astype(str)) == set(df["match_id"].astype(str))

    # Leak-free train-fold quintile bands for both primary (p_seq_oof) and sensitivity (p_sum_oof)
    df["band_seq_oof"], edges_seq = assign_oof_train_fold_bands(
        df["p_seq_oof"].to_numpy(dtype=float), df["outer_fold"].to_numpy()
    )
    df["band_sum_oof"], edges_sum = assign_oof_train_fold_bands(
        df["p_sum_oof"].to_numpy(dtype=float), df["outer_fold"].to_numpy()
    )

    # Precompute match-level bootstrap weights per scope
    weights_by_scope: dict[str, np.ndarray] = {}
    weights_by_scope["global"] = make_match_bootstrap_weights(df["match_id"].to_numpy(), saved_pool=saved_pool)
    for idx_c, cs in enumerate(MAIN_COMPETITIONS):
        sub = df[df["comp_season"] == cs]
        weights_by_scope[cs] = make_match_bootstrap_weights(
            sub["match_id"].to_numpy(), saved_pool=None, seed=SEED_MAIN + idx_c + 1, n_boot=N_BOOT
        )

    # ---------------- PART A ----------------
    part_a: dict = {
        "train_fold_edges_primary_seq": edges_seq,
        "train_fold_edges_sensitivity_sum": edges_sum,
        "primary_seq_oof": {},
        "sensitivity_sum_oof": {},
        "descriptive_small_scopes": {},
    }

    rep_rows = []
    for arm_key, score_col, band_col in (
        ("primary_seq_oof", "p_seq_oof", "band_seq_oof"),
        ("sensitivity_sum_oof", "p_sum_oof", "band_sum_oof"),
    ):
        for scope in ["global"] + MAIN_COMPETITIONS:
            sub = df if scope == "global" else df[df["comp_season"] == scope]
            inc_desc = arm_key == "primary_seq_oof"
            res = compute_scope_part_a(sub, score_col, band_col, weights_by_scope[scope], include_descriptors=inc_desc)
            part_a[arm_key][scope] = res

            b_tr = res["bands_train_fold_edges"]
            b_di = res["bands_direct_quintiles"]
            rep_rows.append(
                dict(
                    arm=arm_key,
                    scope=scope,
                    n=res["n"],
                    matches=res["matches"],
                    teams=res["teams"],
                    mean_score=res["mean_score"],
                    success_overall=res["success_rate_overall"],
                    shot_overall=res["shot_rate_overall"],
                    auc_success=res["auc_success"]["estimate"],
                    auc_success_lo=res["auc_success"]["lo"],
                    auc_success_hi=res["auc_success"]["hi"],
                    auc_shot=res["auc_shot"]["estimate"],
                    auc_shot_lo=res["auc_shot"]["lo"],
                    auc_shot_hi=res["auc_shot"]["hi"],
                    brier_success=res["brier_success"],
                    band1_n=b_tr["0"]["n"],
                    band1_success=b_tr["0"]["success_rate"]["estimate"],
                    band1_shot=b_tr["0"]["shot_rate"]["estimate"],
                    band5_n=b_tr["4"]["n"],
                    band5_success=b_tr["4"]["success_rate"]["estimate"],
                    band5_shot=b_tr["4"]["shot_rate"]["estimate"],
                    diff_b5_b1_success=b_tr["top_minus_bottom_success"]["estimate"],
                    diff_b5_b1_success_lo=b_tr["top_minus_bottom_success"]["lo"],
                    diff_b5_b1_success_hi=b_tr["top_minus_bottom_success"]["hi"],
                    diff_b5_b1_shot=b_tr["top_minus_bottom_shot"]["estimate"],
                    diff_b5_b1_shot_lo=b_tr["top_minus_bottom_shot"]["lo"],
                    diff_b5_b1_shot_hi=b_tr["top_minus_bottom_shot"]["hi"],
                    direct_diff_b5_b1_success=b_di["top_minus_bottom_success"]["estimate"],
                    direct_diff_b5_b1_shot=b_di["top_minus_bottom_shot"]["estimate"],
                )
            )

    for small_cs in ["bundesliga/2025-2026", "unknown/2024-2025"]:
        sub = df[df["comp_season"] == small_cs]
        if len(sub) > 0:
            part_a["descriptive_small_scopes"][small_cs] = {
                "n": int(len(sub)),
                "matches": int(sub["match_id"].nunique()),
                "teams": int(sub["team"].nunique()),
                "mean_score_seq": round(float(sub["p_seq_oof"].mean()), 5),
                "mean_score_sum": round(float(sub["p_sum_oof"].mean()), 5),
                "success_rate": round(float(sub["y_success"].mean()), 5),
                "shot_rate": round(float(sub["y_shot"].mean()), 5),
                "auc_success_seq": round(float(roc_auc_score(sub["y_success"], sub["p_seq_oof"])), 5)
                if sub["y_success"].nunique() > 1
                else None,
                "auc_shot_seq": round(float(roc_auc_score(sub["y_shot"], sub["p_seq_oof"])), 5)
                if sub["y_shot"].nunique() > 1
                else None,
            }

    pd.DataFrame(rep_rows).to_csv(wd / "replication_by_league.csv", index=False)

    # ---------------- PART B ----------------
    part_b: dict = {"primary_seq_oof": {}, "sensitivity_sum_oof": {}}
    teams_export_rows = []

    for arm_key, score_col, band_col in (
        ("primary_seq_oof", "p_seq_oof", "band_seq_oof"),
        ("sensitivity_sum_oof", "p_sum_oof", "band_sum_oof"),
    ):
        arm_b: dict = {"by_league": {}, "pl_yoy": {}, "variance_decomposition_pooled_domestic": {}}
        pooled_domestic_tables = []

        for idx_l, cs in enumerate(MAIN_COMPETITIONS):
            sub = df[df["comp_season"] == cs]
            tbl_all = team_metrics_table(sub, score_col, band_col)
            th_all = team_metrics_table(sub[sub["is_home"]], score_col, band_col)
            ta_all = team_metrics_table(sub[~sub["is_home"]], score_col, band_col)

            if cs in DOMESTIC_LEAGUES:
                elig_teams = tbl_all[(tbl_all["matches"] >= 20) & (tbl_all["n"] >= 60)].index.tolist()
                rule_desc = "matches >= 20 and crosses >= 60"
            else:
                # UCL sensitivity: >= 6 matches
                elig_teams = tbl_all[tbl_all["matches"] >= 6].index.tolist()
                rule_desc = "matches >= 6 (UCL sensitivity)"

            sub_elig = sub[sub["team"].isin(set(elig_teams))]
            tbl_elig = tbl_all.loc[elig_teams].sort_values("mean_score")

            if cs in DOMESTIC_LEAGUES:
                pooled_domestic_tables.append(tbl_elig.assign(comp_season=cs))

            split_half = fast_team_split_corrs(sub_elig, score_col, band_col, seed=SEED_MAIN, n_splits=N_SPLITS)
            home_away = compute_home_away_control(
                sub_elig, score_col, band_col, seed=SEED_MAIN + 100 + idx_l, n_boot=N_BOOT
            )
            var_dec = compute_variance_decomposition(tbl_elig)

            league_block = {
                "eligibility_rule": rule_desc,
                "total_teams_in_league": int(len(tbl_all)),
                "eligible_teams": int(len(tbl_elig)),
                "excluded_teams": sorted(set(tbl_all.index) - set(elig_teams)),
                "crosses_per_eligible_team": {"min": int(tbl_elig["n"].min()), "max": int(tbl_elig["n"].max())},
                "matches_per_eligible_team": {
                    "min": int(tbl_elig["matches"].min()),
                    "max": int(tbl_elig["matches"].max()),
                },
                "range": {
                    k: {
                        "min": round(float(tbl_elig[k].min()), 4),
                        "max": round(float(tbl_elig[k].max()), 4),
                        "team_min": str(tbl_elig[k].idxmin()),
                        "team_max": str(tbl_elig[k].idxmax()),
                    }
                    for k in ["mean_score", "share_bottom", "share_top", "success_rate", "shot_rate", "residual"]
                },
                "split_half_spearman": split_half,
                "home_away_control": home_away,
                "variance_decomposition": var_dec,
            }

            # Sensitivity on all 20 teams for PL 23/24 and >=14 matches for Brasileirão 23
            if cs == "premier-league/2023-2024":
                league_block["sensitivity_all_20_teams"] = {
                    "n_teams": int(len(tbl_all)),
                    "split_half_spearman": fast_team_split_corrs(
                        sub, score_col, band_col, seed=SEED_MAIN + 50, n_splits=N_SPLITS
                    ),
                    "home_away_control": compute_home_away_control(
                        sub, score_col, band_col, seed=SEED_MAIN + 150, n_boot=N_BOOT
                    ),
                    "variance_decomposition": compute_variance_decomposition(tbl_all),
                }
            elif cs == "brasileirao/2023":
                elig14 = tbl_all[tbl_all["matches"] >= 14].index.tolist()
                sub14 = sub[sub["team"].isin(set(elig14))]
                league_block["sensitivity_ge14_matches"] = {
                    "n_teams": int(len(elig14)),
                    "split_half_spearman": fast_team_split_corrs(
                        sub14, score_col, band_col, seed=SEED_MAIN + 60, n_splits=N_SPLITS
                    ),
                    "home_away_control": compute_home_away_control(
                        sub14, score_col, band_col, seed=SEED_MAIN + 160, n_boot=N_BOOT
                    ),
                    "variance_decomposition": compute_variance_decomposition(tbl_all.loc[elig14]),
                }

            arm_b["by_league"][cs] = league_block

            # Collect full team table with real names (once for primary, enriched with sensitivity score)
            if arm_key == "primary_seq_oof":
                tbl_sum = team_metrics_table(sub, "p_sum_oof", "band_sum_oof")
                for team_name, row in tbl_all.sort_values("mean_score").iterrows():
                    h_row = th_all.loc[team_name] if team_name in th_all.index else None
                    a_row = ta_all.loc[team_name] if team_name in ta_all.index else None
                    s_row = tbl_sum.loc[team_name]
                    teams_export_rows.append(
                        dict(
                            comp_season=cs,
                            league=cs.split("/")[0],
                            season=cs.split("/")[1],
                            team=team_name,
                            eligible_main=bool(team_name in set(elig_teams)),
                            matches=int(row["matches"]),
                            crosses=int(row["n"]),
                            home_matches=int(h_row["matches"]) if h_row is not None else 0,
                            home_crosses=int(h_row["n"]) if h_row is not None else 0,
                            away_matches=int(a_row["matches"]) if a_row is not None else 0,
                            away_crosses=int(a_row["n"]) if a_row is not None else 0,
                            mean_score_seq=round(float(row["mean_score"]), 5),
                            mean_score_seq_home=round(float(h_row["mean_score"]), 5) if h_row is not None else np.nan,
                            mean_score_seq_away=round(float(a_row["mean_score"]), 5) if a_row is not None else np.nan,
                            share_bottom_seq=round(float(row["share_bottom"]), 5),
                            share_top_seq=round(float(row["share_top"]), 5),
                            success_rate=round(float(row["success_rate"]), 5),
                            shot_rate=round(float(row["shot_rate"]), 5),
                            residual_seq=round(float(row["residual"]), 5),
                            residual_seq_home=round(float(h_row["residual"]), 5) if h_row is not None else np.nan,
                            residual_seq_away=round(float(a_row["residual"]), 5) if a_row is not None else np.nan,
                            mean_score_sum=round(float(s_row["mean_score"]), 5),
                            residual_sum=round(float(s_row["residual"]), 5),
                        )
                    )

        # Pooled domestic variance decomposition (team-seasons)
        pooled_df = pd.concat(pooled_domestic_tables, axis=0)
        arm_b["variance_decomposition_pooled_domestic"] = compute_variance_decomposition(pooled_df)

        # PL Year-over-Year
        yoy_dict, yoy_df = compute_pl_yoy(df, score_col, band_col, seed=SEED_MAIN + 202, n_boot=N_BOOT)
        arm_b["pl_yoy"] = yoy_dict
        if arm_key == "primary_seq_oof":
            yoy_df.reset_index().rename(columns={"index": "team"}).to_csv(wd / "pl_yoy_teams.csv", index=False)

        part_b[arm_key] = arm_b

    pd.DataFrame(teams_export_rows).to_csv(wd / "teams_by_league.csv", index=False)

    # ---------------- PART C ----------------
    grid_df, mat_df, part_c_summary = compute_part_c(df)
    grid_df.to_csv(wd / "spatial_grid.csv", index=False)
    mat_df.to_csv(wd / "zone_balance_matrix.csv", index=False)

    # ---------------- DECISION RULE READING (ADENDO 05) ----------------
    pa_seq = part_a["primary_seq_oof"]
    pb_seq = part_b["primary_seq_oof"]["by_league"]
    dom_checks = {}
    all_dom_pass = True
    for cs in DOMESTIC_LEAGUES:
        b51_succ = pa_seq[cs]["bands_train_fold_edges"]["top_minus_bottom_success"]
        b51_shot = pa_seq[cs]["bands_train_fold_edges"]["top_minus_bottom_shot"]
        sh_score = pb_seq[cs]["split_half_spearman"]["mean_score"]
        sh_resid = pb_seq[cs]["split_half_spearman"]["residual"]
        ha_score = pb_seq[cs]["home_away_control"]["correlations"]["mean_score"]
        ha_resid = pb_seq[cs]["home_away_control"]["correlations"]["residual"]

        cond_band = (b51_succ["lo"] > 0) and (b51_shot["lo"] > 0)
        cond_split = (sh_score["random_p2.5"] > 0) and (sh_score["random_median"] > sh_resid["random_median"])
        cond_ha = (ha_score["spearman_rho"] > 0) and (ha_score["spearman_rho"] > ha_resid["spearman_rho"])
        passed = bool(cond_band and cond_split and cond_ha)
        dom_checks[cs] = {
            "band5_minus_band1_excludes_zero_success_and_shot": bool(cond_band),
            "split_half_score_positive_and_gt_residual": bool(cond_split),
            "home_away_score_positive_and_gt_residual": bool(cond_ha),
            "passed": passed,
        }
        if not passed:
            all_dom_pass = False

    readings = {
        "criterion_adendo05_consistent_replication": (
            "replicacao consistente nas 3 ligas domesticas" if all_dom_pass else "replicacao parcial ou nao demonstrada"
        ),
        "by_domestic_league": dom_checks,
    }

    out = {
        "run_id": "20261128-strike-multileague-01",
        "new_fits": 0,
        "bootstrap_draws": N_BOOT,
        "random_splits": N_SPLITS,
        "seed": SEED_MAIN,
        "execution_host": platform.node(),
        "inputs": {
            "situations_global_sha256": sha256(pq_path),
            "bootstrap_pool_sha256": sha256(args.bootstrap_pool),
        },
        "part_A": part_a,
        "part_B": part_b,
        "part_C": part_c_summary,
        "readings": readings,
    }
    (wd / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("DONE! metrics.json written successfully.")
    print(json.dumps(readings, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
