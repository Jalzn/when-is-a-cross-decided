#!/usr/bin/env python3
"""Reproduce and cross-verify all headline metrics of the SSAC27 paper.

Reads exclusively from files inside this open-source release package
(`data/` and `results/`), recomputing AUCs, Brier scores, quintile lifts,
and rank correlations directly from anonymized row-level prediction tables
and verifying agreement against the frozen result summaries.

Usage (from the package root directory):
    python scripts/reproduce_headline_metrics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PKG_ROOT / "data"
PRED_DIR = DATA_DIR / "predictions"
RES_DIR = PKG_ROOT / "results"


def roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC AUC via Mann-Whitney U / mid-ranks (matches scikit-learn to 1e-12)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Cannot compute ROC AUC with a single class.")
    ranks = rankdata(s, method="average")
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def brier_exact(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check_close(self, label: str, actual: float, expected: float, tol: float = 1e-4) -> None:
        diff = abs(float(actual) - float(expected))
        if np.isfinite(diff) and diff <= tol:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append(f"FAIL [{label}]: actual={actual:.6f}, expected={expected:.6f}, |diff|={diff:.2e} > {tol:.1e}")

    def check_true(self, label: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append(f"FAIL [{label}]: {detail}")


def verify_section_1_four_feeds(v: Verifier) -> None:
    print("\n=== 1. Multi-Feed Ball Linearity Audit (4 Feeds) ===")
    audit_sum = json.loads((RES_DIR / "ball_audit/20261124-ball-interpolation-audit-01/summary.json").read_text())
    mf_csv = pd.read_csv(RES_DIR / "ball_audit/20261128-multifeed-audit-01/feed_comparison.csv")

    v.check_close("Commercial full linear share (10,274 crosses)", audit_sum["frame_level"]["share_full_window_exact_linear"], 0.912303, 1e-5)
    v.check_close("Commercial 0->+0.6s linear share", audit_sum["frame_level"]["share_exact_linear_through_0p6"], 0.990948, 1e-5)
    v.check_close("Commercial model slots 0->+0.6s linear share", audit_sum["model_input_slots"]["share_exact_linear_given_valid"], 0.994078, 1e-5)

    # Check key rows in feed_comparison.csv
    def _pick(feed_sub: str, subset_sub: str) -> pd.Series:
        m = mf_csv[mf_csv["feed"].str.contains(feed_sub, regex=False) & mf_csv["subset"].str.contains(subset_sub, regex=False)]
        assert len(m) == 1, f"Expected 1 row for ({feed_sub}, {subset_sub}), got {len(m)}"
        return m.iloc[0]

    r_comm = _pick("Commercial Broadcast Tracking (ref. congelada)", "Cruzamentos abertos")
    r_comm_non = _pick("Commercial Broadcast Tracking (bruto 2 jogos)", "Aéreos não-cruzamento (max_z>=2m, >0,6s, ballsSmoothed)")
    r_sc = _pick("SkillCorner Open Data", "Passes aéreos (max_z>=2m, >0,6s)")
    r_dfl = _pick("DFL / TRACAB Gen5", "P1 chutes aéreos")
    r_met_raw = _pick("Metrica Sports Open Data", "Todos os passes >0,6 s [Start, End]")
    r_met_int = _pick("Metrica Sports Open Data", "Todos os passes >0,6 s [Start+1, End]")

    v.check_close("Commercial crosses full <=1.05cm", r_comm["full_le_1p05cm"], 0.9123, 1e-4)
    v.check_close("Commercial non-cross aerials 0->0.6s <=1.05cm", r_comm_non["p06_le_1p05cm"], 0.9867, 1e-4)
    v.check_close("SkillCorner aerials full <=1.05cm", r_sc["full_le_1p05cm"], 0.0, 1e-6)
    v.check_close("SkillCorner aerials median d_inf (m)", r_sc["full_dinf_p50_m"], 2.9135, 1e-3)
    v.check_close("DFL P1 aerials full <=1.05cm", r_dfl["full_le_1p05cm"], 0.0, 1e-6)
    v.check_close("DFL P1 aerials median d_inf (m)", r_dfl["full_dinf_p50_m"], 3.0289, 1e-3)
    v.check_close("Metrica [Start, End] full <=1.05cm", r_met_raw["full_le_1p05cm"], 0.0261, 1e-4)
    v.check_close("Metrica [Start+1, End] full <=1.05cm", r_met_int["full_le_1p05cm"], 0.7942, 1e-4)
    v.check_close("Metrica [Start+1, End] full <=2.5cm", r_met_int["full_le_2p5cm"], 0.9735, 1e-4)
    v.check_close("Metrica interior speed ratio", r_met_int["interior_speed_ratio_p50"], 1.0, 1e-6)

    for label, row in [
        ("Commercial crosses (n=10,274)", r_comm),
        ("Commercial non-cross aerials (n=452)", r_comm_non),
        ("SkillCorner Open Data aerials (n=2,463)", r_sc),
        ("DFL / TRACAB Gen5 P1 aerials (n=958)", r_dfl),
        ("Metrica Open Data [Start, End] (n=2,678)", r_met_raw),
        ("Metrica Open Data [Start+1, End] (n=2,678)", r_met_int),
    ]:
        print(
            f"  {label:44s}: full<=1.05cm={row['full_le_1p05cm']*100:5.1f}%, "
            f"<=2.5cm={row['full_le_2p5cm']*100:5.1f}%, p50={row['full_dinf_p50_m']:.4f} m"
        )


def verify_section_2_pl_curve(v: Verifier) -> None:
    print("\n=== 2. Premier League Temporal Curve (Holdout 2024/25, N=3,987) ===")
    preds = pd.read_parquet(PRED_DIR / "ballfree_pl_test_anon.parquet")
    frozen = pd.read_csv(RES_DIR / "temporal_models/20261124-ballfree-pl-01/metrics.csv")

    def _recompute(arm: str, cut: str) -> tuple[float, float]:
        sub = preds[(preds["arm"] == arm) & (preds["view"] == "sequence_tabular") & (preds["cut"] == cut)]
        assert len(sub) == 3987, f"Expected 3987 rows, got {len(sub)}"
        return roc_auc_exact(sub["y_success"], sub["p_calibrated"]), brier_exact(sub["y_success"], sub["p_calibrated"])

    def _frozen(arm: str, cut: str, metric: str = "auc") -> float:
        sub = frozen[(frozen["arm"] == arm) & (frozen["view"] == "sequence_tabular") & (frozen["cut"] == cut) & (frozen["mode"] == "calibrated") & (frozen["metric"] == metric)]
        return float(sub["value"].iloc[0])

    auc_p0, brier_p0 = _recompute("strike_frozen", "p0p0")
    auc_sf_p6, brier_sf_p6 = _recompute("strike_frozen", "p0p6")
    auc_ref_p6, brier_ref_p6 = _recompute("ref", "p0p6")

    v.check_close("PL p0p0 strike_frozen AUC vs frozen", auc_p0, _frozen("strike_frozen", "p0p0"), 1e-6)
    v.check_close("PL p0p6 strike_frozen AUC vs frozen", auc_sf_p6, _frozen("strike_frozen", "p0p6"), 1e-6)
    v.check_close("PL p0p6 ref AUC vs frozen", auc_ref_p6, _frozen("ref", "p0p6"), 1e-6)
    v.check_close("PL p0p0 headline 0.581", auc_p0, 0.5812, 5e-4)
    v.check_close("PL p0p6 ball-free headline 0.618", auc_sf_p6, 0.6175, 5e-4)
    v.check_close("PL p0p6 with reconstructed ball headline 0.666", auc_ref_p6, 0.6658, 5e-4)

    print(f"  t=0.0 s (strike)              : AUC = {auc_p0:.4f}, Brier = {brier_p0:.5f}")
    print(f"  t=+0.6 s (ball-free frozen)   : AUC = {auc_sf_p6:.4f}, Brier = {brier_sf_p6:.5f} (clean gain = +{auc_sf_p6 - auc_p0:.4f})")
    print(f"  t=+0.6 s (with smoothed ball) : AUC = {auc_ref_p6:.4f}, Brier = {brier_ref_p6:.5f} (ball artifact = +{auc_ref_p6 - auc_sf_p6:.4f})")


def verify_section_3_global_curve(v: Verifier) -> None:
    print("\n=== 3. Global 5-Fold Temporal Curve (Summary-Matched LogReg, N=10,147) ===")
    preds = pd.read_parquet(PRED_DIR / "ballfree_global_logreg_oof_anon.parquet")
    frozen = pd.read_csv(RES_DIR / "temporal_models/20261124-ballfree-global-01/model_metrics.csv")

    def _recompute(view: str, cut: str) -> tuple[float, float]:
        sub = preds[(preds["view"] == view) & (preds["cut"] == cut)]
        assert len(sub) == 10147, f"Expected 10147 rows, got {len(sub)}"
        return roc_auc_exact(sub["y"], sub["p"]), brier_exact(sub["y"], sub["p"])

    def _frozen(view: str, cut: str) -> float:
        sub = frozen[(frozen["view"] == view) & (frozen["model"] == "logreg") & (frozen["cut"] == cut)]
        return float(sub["auc"].iloc[0])

    auc_p0, brier_p0 = _recompute("union_strikefrozen", "p0p0")
    auc_sf_p6, brier_sf_p6 = _recompute("union_strikefrozen", "p0p6")
    auc_ref_p6, brier_ref_p6 = _recompute("union_ref", "p0p6")

    v.check_close("Global p0p0 union_strikefrozen vs frozen", auc_p0, _frozen("union_strikefrozen", "p0p0"), 1e-6)
    v.check_close("Global p0p6 union_strikefrozen vs frozen", auc_sf_p6, _frozen("union_strikefrozen", "p0p6"), 1e-6)
    v.check_close("Global p0p6 union_ref vs frozen", auc_ref_p6, _frozen("union_ref", "p0p6"), 1e-6)
    v.check_close("Global p0p0 headline 0.597", auc_p0, 0.5966, 5e-4)
    v.check_close("Global p0p6 ball-free headline 0.625", auc_sf_p6, 0.6248, 5e-4)
    v.check_close("Global p0p6 with reconstructed ball headline 0.669", auc_ref_p6, 0.6692, 5e-4)

    print(f"  t=0.0 s (strike)              : AUC = {auc_p0:.4f}, Brier = {brier_p0:.5f}")
    print(f"  t=+0.6 s (ball-free frozen)   : AUC = {auc_sf_p6:.4f}, Brier = {brier_sf_p6:.5f} (clean gain = +{auc_sf_p6 - auc_p0:.4f})")
    print(f"  t=+0.6 s (with smoothed ball) : AUC = {auc_ref_p6:.4f}, Brier = {brier_ref_p6:.5f} (ball artifact = +{auc_ref_p6 - auc_sf_p6:.4f})")


def verify_section_4_tabicl_and_all_families(v: Verifier) -> None:
    print("\n=== 4. Multi-Family Ball Arms & TabICLv2 Selective Inflation (p0p6) ===")
    ba = pd.read_parquet(PRED_DIR / "ball_arms_all_p0p0_p0p6_anon.parquet")
    sm = pd.read_parquet(PRED_DIR / "strike_multileague_situations_anon.parquet")[["source_row", "y_success"]]
    rd = pd.read_csv(RES_DIR / "temporal_models/20261124-ball-arms-all-01/readings_p0p6.csv")

    def _mean_seed_auc(front: str, family: str, view: str, arm: str, cut: str = "p0p6") -> float:
        sub = ba[(ba["front"] == front) & (ba["family"] == family) & (ba["view"] == view) & (ba["cut"] == cut) & (ba["arm"] == arm)]
        aucs = []
        for _, g in sub.groupby("seed"):
            mg = g.merge(sm, on="source_row", how="inner")
            aucs.append(roc_auc_exact(mg["y_success"], mg["p_calibrated"]))
        return float(np.mean(aucs))

    # Headline TabICLv2 (D) Global: 0.788 (line_xy) / 0.785 (ref) -> 0.660 (strike_frozen)
    for front, fam, view, label in [
        ("G", "tabicl", "D", "Global TabICLv2 (D)"),
        ("P", "tabicl", "D", "PL TabICLv2 (D)"),
        ("G", "lr", "sequence_tabular", "Global LR (sequence)"),
        ("P", "lr", "sequence_tabular", "PL LR (sequence)"),
        ("G", "transformer", "sequence_tabular", "Global Transformer (sequence)"),
        ("G", "tcn", "sequence_tabular", "Global TCN (sequence)"),
        ("G", "xgb", "sequence_tabular", "Global XGBoost (sequence)"),
    ]:
        a_sf = _mean_seed_auc(front, fam, view, "strike_frozen")
        a_ld = _mean_seed_auc(front, fam, view, "line_dir")
        a_lx = _mean_seed_auc(front, fam, view, "line_xy")
        a_rf = _mean_seed_auc(front, fam, view, "ref")
        row = rd[(rd["front"] == front) & (rd["family"] == fam) & (rd["view"] == view)].iloc[0]
        v.check_close(f"{label} strike_frozen vs frozen", a_sf, row["auc_strike_frozen"], 2e-5)
        v.check_close(f"{label} line_dir vs frozen", a_ld, row["auc_line_dir"], 2e-5)
        v.check_close(f"{label} line_xy vs frozen", a_lx, row["auc_line_xy"], 2e-5)
        v.check_close(f"{label} ref vs frozen", a_rf, row["auc_ref"], 2e-5)
        print(
            f"  {label:30s}: strike_frozen={a_sf:.4f} -> line_dir={a_ld:.4f} -> "
            f"line_xy={a_lx:.4f} (ref={a_rf:.4f}, drop={a_lx - a_sf:+.4f})"
        )

    v.check_close("Headline TabICLv2 Global line_xy 0.788", _mean_seed_auc("G", "tabicl", "D", "line_xy"), 0.7880, 5e-4)
    v.check_close("Headline TabICLv2 Global strike_frozen 0.660", _mean_seed_auc("G", "tabicl", "D", "strike_frozen"), 0.6598, 5e-4)


def verify_section_5_and_6_tactical_and_shot(v: Verifier) -> None:
    print("\n=== 5. Tactical Decomposition (Defense vs. Attack, Adendo 06 Part A) ===")
    ts_p = pd.read_parquet(PRED_DIR / "tactical_and_shot_oof_anon.parquet")
    sm = pd.read_parquet(PRED_DIR / "strike_multileague_situations_anon.parquet")[["source_row", "y_success", "y_shot"]]
    frozen = pd.read_csv(RES_DIR / "temporal_models/20261128-tactical-and-shot-01/metrics.csv")

    def _auc_ts(part: str, target: str, front: str, family: str, view: str, cut: str, arm: str) -> float:
        sub = ts_p[
            (ts_p["part"] == part) & (ts_p["target"] == target) & (ts_p["front"] == front)
            & (ts_p["family"] == family) & (ts_p["view"] == view) & (ts_p["cut"] == cut) & (ts_p["arm"] == arm)
        ]
        mg = sub.merge(sm, on="source_row", how="inner")
        return roc_auc_exact(mg[target], mg["p_calibrated"])

    def _frozen_ts(part: str, target: str, front: str, family: str, view: str, cut: str, arm: str) -> float:
        sub = frozen[
            (frozen["part"] == part) & (frozen["target"] == target) & (frozen["front"] == front)
            & (frozen["family"] == family) & (frozen["view"] == view) & (frozen["cut"] == cut)
            & (frozen["arm"] == arm) & (frozen["metric"] == "auc")
        ]
        return float(sub["value"].iloc[0])

    for front, fname in [("P", "Premier League"), ("G", "Global")]:
        a0 = _auc_ts("A", "y_success", front, "lr", "sequence_tabular", "p0p0", "ref")
        asf = _auc_ts("A", "y_success", front, "lr", "sequence_tabular", "p0p6", "strike_frozen")
        adef = _auc_ts("A", "y_success", front, "lr", "sequence_tabular", "p0p6", "post_defense_only")
        aatt = _auc_ts("A", "y_success", front, "lr", "sequence_tabular", "p0p6", "post_attack_only")
        apc = _auc_ts("A", "y_success", front, "lr", "sequence_tabular", "p0p6", "post_pitch_control_only")
        aad = _auc_ts("A", "y_success", front, "lr", "sequence_tabular", "p0p6", "post_attack_and_defense")

        for arm_name, val in [
            ("post_defense_only", adef),
            ("post_attack_only", aatt),
            ("post_pitch_control_only", apc),
            ("post_attack_and_defense", aad),
        ]:
            v.check_close(f"Part A {front} LR {arm_name} vs frozen", val, _frozen_ts("A", "y_success", front, "lr", "sequence_tabular", "p0p6", arm_name), 2e-5)

        clean_gain = asf - a0
        def_share = (adef - a0) / clean_gain
        att_share = (aatt - a0) / clean_gain
        pc_share = (apc - a0) / clean_gain
        ad_share = (aad - a0) / clean_gain
        v.check_true(f"Part A {front} defense > attack > pitch_control", adef > aatt > apc, f"{adef:.4f}, {aatt:.4f}, {apc:.4f}")
        print(
            f"  {fname:15s} LR clean gain (+{clean_gain:.4f}): "
            f"Defense={def_share*100:5.1f}% ({adef:.4f}), Attack={att_share*100:5.1f}% ({aatt:.4f}), "
            f"PitchCtrl={pc_share*100:5.1f}% ({apc:.4f}), Att+Def={ad_share*100:5.1f}% ({aad:.4f})"
        )

    print("\n=== 6. Target Robustness: shot_in_window (Adendo 06 Part B, p0p6) ===")
    for front, fam, view, label in [
        ("G", "lr", "sequence_tabular", "Global LR (shot_in_window)"),
        ("G", "tabicl", "D", "Global TabICLv2 (shot_in_window)"),
        ("P", "lr", "sequence_tabular", "PL LR (shot_in_window)"),
        ("P", "tabicl", "D", "PL TabICLv2 (shot_in_window)"),
    ]:
        a_sf = _auc_ts("B", "y_shot", front, fam, view, "p0p6", "strike_frozen")
        a_ld = _auc_ts("B", "y_shot", front, fam, view, "p0p6", "line_dir")
        a_lx = _auc_ts("B", "y_shot", front, fam, view, "p0p6", "line_xy")
        a_rf = _auc_ts("B", "y_shot", front, fam, view, "p0p6", "ref")
        v.check_close(f"{label} strike_frozen vs frozen", a_sf, _frozen_ts("B", "y_shot", front, fam, view, "p0p6", "strike_frozen"), 2e-5)
        v.check_close(f"{label} line_xy vs frozen", a_lx, _frozen_ts("B", "y_shot", front, fam, view, "p0p6", "line_xy"), 2e-5)
        v.check_true(f"{label} ordering strike_frozen < line_dir < line_xy", a_sf < a_ld < a_lx, f"{a_sf:.4f}, {a_ld:.4f}, {a_lx:.4f}")
        print(
            f"  {label:33s}: strike_frozen={a_sf:.4f} -> line_dir={a_ld:.4f} -> "
            f"line_xy={a_lx:.4f} (ref={a_rf:.4f}, line_total={a_lx - a_sf:+.4f})"
        )


def verify_section_7_dfl_external(v: Verifier) -> None:
    print("\n=== 7. External Optical Validation: DFL / TRACAB Gen5 (7 matches) ===")
    oof = pd.read_parquet(PRED_DIR / "dfl_oof_predictions.parquet")
    fl = pd.read_parquet(PRED_DIR / "dfl_flights.parquet")[["flight_id", "success"]]
    tab = pd.read_csv(RES_DIR / "dfl_external/20261124-dfl-reconstruction-01/table_D_auc.csv")

    for pop, feat, arm, cut_s, est in [
        ("P1", "S2", "real", 0.6, "hgb"),
        ("P1", "S2", "line", 0.6, "hgb"),
        ("P1", "S2", "drag", 0.6, "hgb"),
        ("P1", "S2", "real", 0.2, "hgb"),
        ("P1", "S2", "line", 0.2, "hgb"),
        ("P3", "S2", "real", 0.6, "hgb"),
        ("P3", "S2", "line", 0.6, "hgb"),
    ]:
        cut_fr = int(round(cut_s * 25))
        cfg_name = f"{feat}|{arm}|{cut_fr}|{est}"
        sub = oof[(oof["population"] == pop) & (oof["config"] == cfg_name)].merge(fl, on="flight_id", how="inner")
        auc_calc = roc_auc_exact(sub["success"], sub["pred"])
        row = tab[(tab["population"] == pop) & (tab["features"] == feat) & (tab["arm"] == arm) & (tab["cut_s"] == cut_s) & (tab["estimator"] == est)].iloc[0]
        v.check_close(f"DFL {pop} {cfg_name} AUC vs table_D", auc_calc, row["auc"], 1e-4)
        print(f"  DFL {pop} {feat} {est.upper()} {arm:4s} t=+{cut_s:.1f}s (n={len(sub):4d}): AUC = {auc_calc:.4f} (frozen = {row['auc']:.4f})")


def verify_section_8_early_rule(v: Verifier) -> None:
    print("\n=== 8. Early-Decision Rule Without Post-Strike Ball (PL Holdout) ===")
    dec = pd.read_parquet(PRED_DIR / "early_rule_pl_test_anon.parquet")
    esum = json.loads((RES_DIR / "temporal_models/20261125-early-rule-ballfree-01/summary.json").read_text())

    sf = dec[dec["arm"] == "strike_frozen"]
    delta_brier = brier_exact(sf["y_success"], sf["cal_policy"]) - brier_exact(sf["y_success"], sf["cal_p0p6"])
    v.check_close("Early rule strike_frozen delta_brier vs summary.json", delta_brier, esum["primary_delta_brier"]["estimate"], 1e-6)
    print(f"  strike_frozen early-rule delta Brier vs t=+0.6s: +{delta_brier:.6f} (frozen = +{esum['primary_delta_brier']['estimate']:.6f})")


def verify_section_9_pre_strike_multileague(v: Verifier) -> None:
    print("\n=== 9. Pre-Strike Decision Score: 4-League Replication & PL Year-over-Year ===")
    sd_pl = pd.read_parquet(PRED_DIR / "strike_decision_pl_anon.parquet")
    sd_m = json.loads((RES_DIR / "pre_strike_application/20261125-strike-decision-01/metrics.json").read_text())
    sm = pd.read_parquet(PRED_DIR / "strike_multileague_situations_anon.parquet")
    rbl = pd.read_csv(RES_DIR / "pre_strike_application/20261128-strike-multileague-01/replication_by_league.csv")
    yoy = pd.read_csv(RES_DIR / "pre_strike_application/20261128-strike-multileague-01/pl_yoy_teams.csv")
    ml_m = json.loads((RES_DIR / "pre_strike_application/20261128-strike-multileague-01/metrics.json").read_text())

    # 9a. PL strict temporal holdout (2023/24 -> 2024/25)
    pl_hold_auc = roc_auc_exact(sd_pl["y"], sd_pl["score"])
    pl_hold_shot_auc = roc_auc_exact(sd_pl["shot"], sd_pl["score"])
    b1_succ = sd_pl[sd_pl["band"] == 0]["y"].mean()
    b5_succ = sd_pl[sd_pl["band"] == 4]["y"].mean()
    v.check_close("PL holdout pre-strike AUC success vs frozen", pl_hold_auc, sd_m["B1"]["auc_success"]["estimate"], 1e-5)
    v.check_close("PL holdout pre-strike AUC shot vs frozen", pl_hold_shot_auc, sd_m["B1"]["auc_shot"]["estimate"], 1e-5)
    v.check_close("PL holdout Band5-Band1 success lift", b5_succ - b1_succ, sd_m["B1"]["bands"]["top_minus_bottom_success"]["estimate"], 1e-4)
    print(
        f"  PL temporal holdout (n={len(sd_pl):4d}): AUC_succ={pl_hold_auc:.4f}, AUC_shot={pl_hold_shot_auc:.4f}, "
        f"Band1->Band5={b1_succ*100:.1f}%->{b5_succ*100:.1f}% ({(b5_succ-b1_succ)*100:+.1f} pp)"
    )

    # 9b. 4-league OOF replication
    p_rbl = rbl[rbl["arm"] == "primary_seq_oof"]
    for scope in [
        "global",
        "premier-league/2023-2024",
        "premier-league/2024-2025",
        "brasileirao/2023",
        "champions-league/2023-2024",
    ]:
        sub = sm if scope == "global" else sm[sm["comp_season"] == scope]
        auc_s = roc_auc_exact(sub["y_success"], sub["p_seq_oof"])
        auc_sh = roc_auc_exact(sub["y_shot"], sub["p_seq_oof"])
        row = p_rbl[p_rbl["scope"] == scope].iloc[0]
        v.check_close(f"4-league {scope} AUC_success vs frozen", auc_s, row["auc_success"], 1e-4)
        v.check_close(f"4-league {scope} AUC_shot vs frozen", auc_sh, row["auc_shot"], 1e-4)
        print(
            f"  {scope:28s} (n={len(sub):5d}): AUC_succ={auc_s:.4f}, AUC_shot={auc_sh:.4f}, "
            f"dF5-F1_succ={row['diff_b5_b1_success']*100:+.1f} pp, dF5-F1_shot={row['diff_b5_b1_shot']*100:+.1f} pp"
        )

    # 9c. PL Year-over-Year persistence (17 common clubs)
    rho_score, p_score = spearmanr(yoy["mean_score_2324"], yoy["mean_score_2425"])
    r_score, _ = pearsonr(yoy["mean_score_2324"], yoy["mean_score_2425"])
    rho_resid, p_resid = spearmanr(yoy["residual_2324"], yoy["residual_2425"])
    rho_raw, p_raw = spearmanr(yoy["success_rate_2324"], yoy["success_rate_2425"])

    v.check_true("PL YoY common clubs count == 17", len(yoy) == 17, f"len={len(yoy)}")
    v.check_close("PL YoY mean_score Spearman rho", rho_score, 0.5196, 1e-3)
    v.check_close("PL YoY mean_score Pearson r", r_score, 0.6596, 1e-3)
    v.check_close("PL YoY residual Spearman rho", rho_resid, 0.2157, 1e-3)
    v.check_close("PL YoY raw success Spearman rho", rho_raw, 0.2525, 1e-3)
    print(
        f"  PL YoY (17 common clubs)    : mean_score rho={rho_score:+.3f} (p={p_score:.3f}, r={r_score:+.3f}) | "
        f"residual rho={rho_resid:+.3f} (p={p_resid:.3f}) | raw success rho={rho_raw:+.3f} (p={p_raw:.3f})"
    )

    # 9d. Home vs Away check from metrics.json
    b_team = ml_m["part_B"]["primary_seq_oof"]["by_league"]
    ha_2324 = b_team["premier-league/2023-2024"]["home_away_control"]["correlations"]["mean_score"]["spearman_rho"]
    ha_2425 = b_team["premier-league/2024-2025"]["home_away_control"]["correlations"]["mean_score"]["spearman_rho"]
    v.check_close("PL 2023/24 Home/Away mean_score rho", ha_2324, 0.7007, 1e-3)
    v.check_close("PL 2024/25 Home/Away mean_score rho", ha_2425, 0.4271, 1e-3)
    print(f"  PL Home vs. Away stability  : 2023/24 rho={ha_2324:+.3f}, 2024/25 rho={ha_2425:+.3f}")


def verify_section_10_adendo07_sensitivity(v: Verifier) -> None:
    print("\n=== 10. Reviewer Sensitivity & Robustness Checks (Adendo 07) ===")
    ad07_dir = RES_DIR / "temporal_models/20261129-reviewer-sensitivity-01"
    m = json.loads((ad07_dir / "metrics.json").read_text())
    a_sum = pd.read_csv(ad07_dir / "analysis_a_summary.csv")
    a_yoy = pd.read_csv(ad07_dir / "analysis_a_pl_yoy_clubs.csv")
    b_mod = pd.read_csv(ad07_dir / "analysis_b_models.csv")
    b_con = pd.read_csv(ad07_dir / "analysis_b_contrasts.csv")
    b_cal = pd.read_csv(ad07_dir / "analysis_b_calibration.csv")
    c2 = pd.read_csv(ad07_dir / "analysis_c2_stratification.csv")
    c3 = pd.read_csv(ad07_dir / "analysis_c3_raw_players_chord.csv")
    c4 = pd.read_csv(ad07_dir / "analysis_c4_dfl_optical.csv")

    # 10a. Full prospective clock-valid cohort (N=10,741)
    r_g_all = a_sum[
        (a_sum["cohort"] == "all_10741")
        & (a_sum["front"] == "Global_5fold")
        & (a_sum["view"] == "sequence_tabular")
        & (a_sum["evaluation"] == "y_success_direct")
    ].iloc[0]
    r_p_all = a_sum[
        (a_sum["cohort"] == "all_10741")
        & (a_sum["front"] == "PL_2425_holdout")
        & (a_sum["view"] == "sequence_tabular")
        & (a_sum["evaluation"] == "y_success_direct")
    ].iloc[0]

    v.check_true("Adendo 07 full cohort Global N == 10741", int(r_g_all["n"]) == 10741, f"n={r_g_all['n']}")
    v.check_close("Adendo 07 full cohort Global AUC 0.6191", r_g_all["auc"], 0.6191, 1e-4)
    v.check_true("Adendo 07 full cohort PL N == 4239", int(r_p_all["n"]) == 4239, f"n={r_p_all['n']}")
    v.check_close("Adendo 07 full cohort PL AUC 0.5882", r_p_all["auc"], 0.58824, 1e-4)
    v.check_close("Adendo 07 full cohort PL B5-B1 +22.44 pp", r_p_all["b5_m_b1_succ"], 0.22438, 1e-4)

    yoy_all = a_yoy[a_yoy["cohort"] == "all_10741"]
    rho_all, _ = spearmanr(yoy_all["mean_score_2324"], yoy_all["mean_score_2425"])
    yoy_frozen = m["analysis_a"]["pl_yoy_and_home_away"]["all_10741"]["pl_yoy_17"]["mean_score"]["spearman_rho"]
    v.check_true("Adendo 07 full cohort PL YoY clubs == 17", len(yoy_all) == 17, f"len={len(yoy_all)}")
    v.check_close("Adendo 07 full cohort PL YoY rho vs frozen", rho_all, yoy_frozen, 1e-4)
    v.check_close("Adendo 07 full cohort PL YoY rho 0.517", rho_all, 0.51716, 5e-4)

    sc_diag = m["analysis_a"]["short_crosses"]["global_all10741_seq_lr"]
    v.check_true("Adendo 07 short crosses N == 594", int(sc_diag["short"]["n"]) == 594, f"n={sc_diag['short']['n']}")
    v.check_close("Adendo 07 short crosses pred_mean 0.3128", sc_diag["short"]["pred_mean"], 0.31283, 1e-4)
    v.check_close("Adendo 07 open crosses pred_mean 0.3546", sc_diag["open"]["pred_mean"], 0.35457, 1e-4)
    print(
        f"  Prospective N=10,741        : Global AUC={r_g_all['auc']:.4f}, PL AUC={r_p_all['auc']:.4f} "
        f"(B5-B1={r_p_all['b5_m_b1_succ']*100:+.2f} pp), PL YoY rho={rho_all:+.3f}, "
        f"short mean={sc_diag['short']['pred_mean']:.4f} vs open={sc_diag['open']['pred_mean']:.4f}"
    )

    # 10b. 8-feature simple tactical baseline vs spatial maps & calibration
    def _pick_b_mod(cohort: str, front: str, target: str, family: str, model: str) -> pd.Series:
        sub = b_mod[
            (b_mod["cohort"] == cohort)
            & (b_mod["front"] == front)
            & (b_mod["target"] == target)
            & (b_mod["family"] == family)
            & (b_mod["model"] == model)
        ]
        return sub.iloc[0]

    def _pick_b_con(cohort: str, front: str, target: str, family: str, contrast: str) -> pd.Series:
        sub = b_con[
            (b_con["cohort"] == cohort)
            & (b_con["front"] == front)
            & (b_con["target"] == target)
            & (b_con["family"] == family)
            & (b_con["contrast"] == contrast)
        ]
        return sub.iloc[0]

    g_sim = _pick_b_mod("open_10147", "G", "y_success", "lr", "simple_tactical")
    g_spa = _pick_b_mod("open_10147", "G", "y_success", "lr", "spatial_seq_t0")
    g_con = _pick_b_con("open_10147", "G", "y_success", "lr", "spatial_seq_t0 - simple_tactical")
    p_sim = _pick_b_mod("open_10147", "P", "y_success", "lr", "simple_tactical")
    p_spa = _pick_b_mod("open_10147", "P", "y_success", "lr", "spatial_seq_t0")
    p_con = _pick_b_con("open_10147", "P", "y_success", "lr", "spatial_seq_t0 - simple_tactical")

    v.check_close("Simple tactical Global LR AUC 0.5491", g_sim["auc"], 0.5491, 1e-4)
    v.check_close("Spatial seq t0 Global LR AUC 0.6123", g_spa["auc"], 0.61226, 1e-4)
    v.check_close("Spatial - Simple Global LR delta +0.0632", g_con["delta_auc"], 0.06317, 1e-4)
    v.check_close("Spatial - Simple Global exact diff", g_spa["auc"] - g_sim["auc"], g_con["delta_auc"], 1e-4)
    v.check_close("Simple tactical PL LR AUC 0.5427", p_sim["auc"], 0.54267, 1e-4)
    v.check_close("Spatial seq t0 PL LR AUC 0.5812", p_spa["auc"], 0.58117, 1e-4)
    v.check_close("Spatial - Simple PL LR delta +0.0385", p_con["delta_auc"], 0.0385, 1e-4)
    v.check_close("Spatial - Simple PL exact diff", p_spa["auc"] - p_sim["auc"], p_con["delta_auc"], 1e-4)

    cal_g_open = b_cal[
        (b_cal["cohort"] == "open_10147") & (b_cal["front"] == "G")
        & (b_cal["target"] == "y_success") & (b_cal["family"] == "lr") & (b_cal["model"] == "spatial_seq_t0")
    ].iloc[0]
    cal_p_open = b_cal[
        (b_cal["cohort"] == "open_10147") & (b_cal["front"] == "P")
        & (b_cal["target"] == "y_success") & (b_cal["family"] == "lr") & (b_cal["model"] == "spatial_seq_t0")
    ].iloc[0]
    v.check_close("Calibration ECE Global open 0.0176", cal_g_open["ece_uniform"], 0.0176, 1e-4)
    v.check_close("Calibration ECE PL open 0.0244", cal_p_open["ece_uniform"], 0.02437, 1e-4)
    v.check_close("Calibration ECE PL full N=4239 0.0202", r_p_all["ece_uniform"], 0.02022, 1e-4)
    print(
        f"  Simple 8-feat vs Spatial    : Global {g_sim['auc']:.4f} vs {g_spa['auc']:.4f} (delta={g_con['delta_auc']:+.4f}) | "
        f"PL {p_sim['auc']:.4f} vs {p_spa['auc']:.4f} (delta={p_con['delta_auc']:+.4f})"
    )
    print(
        f"  Calibration 10-bin ECE      : Global open={cal_g_open['ece_uniform']:.4f}, "
        f"PL open={cal_p_open['ece_uniform']:.4f}, PL full={r_p_all['ece_uniform']:.4f}"
    )

    # 10c. Player visibility stratification (C2), raw player chord linearity (C3), and DFL optical player-only (C4)
    for front, stratum, exp_share in [
        ("G", "players_at_strike_eq_22", 0.8480),
        ("P", "players_at_strike_eq_22", 0.7985),
        ("G", "dist_byline_le_15m_near_box", 0.8061),
        ("P", "dist_byline_le_15m_near_box", 0.7939),
    ]:
        row = c2[(c2["front"] == front) & (c2["stratum"] == stratum)].iloc[0]
        v.check_true(f"C2 {front} {stratum} def>att>pc", bool(row["order_def_gt_att_gt_pc"]), str(row.to_dict()))
        v.check_close(f"C2 {front} {stratum} def_share", row["def_share"], exp_share, 1e-3)

    c3_full = c3["d_inf_sm_full"].dropna()
    c3_def_box = c3[(c3["role"] == "defender") & (c3["in_box"] == True)]["d_inf_sm_full"].dropna()
    c3_all_share = float((c3_full <= 0.0105).mean())
    c3_def_share = float((c3_def_box <= 0.0105).mean())
    c3_json = m["analysis_c"]["c3_raw_players_audit"]["chord_linearity"]
    v.check_close("C3 raw players all full<=1.05cm vs frozen", c3_all_share, c3_json["all"]["sm_full_le_1p05cm"], 1e-4)
    v.check_close("C3 raw players in-box defenders full<=1.05cm == 0.0", c3_def_share, 0.0, 1e-6)

    c4_hgb_all = c4[(c4["population"] == "P1") & (c4["estimator"] == "hgb") & (c4["arm"] == "t06_all")].iloc[0]
    c4_hgb_def = c4[(c4["population"] == "P1") & (c4["estimator"] == "hgb") & (c4["arm"] == "t06_def_only")].iloc[0]
    c4_hgb_att = c4[(c4["population"] == "P1") & (c4["estimator"] == "hgb") & (c4["arm"] == "t06_att_only")].iloc[0]
    c4_lr_def = c4[(c4["population"] == "P1") & (c4["estimator"] == "lr") & (c4["arm"] == "t06_def_only")].iloc[0]
    c4_lr_att = c4[(c4["population"] == "P1") & (c4["estimator"] == "lr") & (c4["arm"] == "t06_att_only")].iloc[0]
    c4_p1_json = m["analysis_c"]["c4_dfl_optical_players_only"]["populations"]["P1"]["estimators"]

    v.check_close("C4 DFL P1 HGB player-only t06_all +0.0207", c4_hgb_all["delta_auc"], 0.0207, 1e-4)
    v.check_true("C4 DFL P1 HGB t06_all 6/7 matches positive", int(c4_hgb_all["matches_positive"]) == 6, f"m={c4_hgb_all['matches_positive']}")
    v.check_close("C4 DFL P1 HGB def_only +0.0310", c4_hgb_def["delta_auc"], 0.0310, 1e-4)
    v.check_close("C4 DFL P1 HGB def-att +0.0253", c4_p1_json["hgb"]["def_minus_att"]["delta_auc"], 0.0253, 1e-4)
    v.check_close("C4 DFL P1 HGB def-att CSV consistency", c4_hgb_def["auc_arm"] - c4_hgb_att["auc_arm"], 0.0253, 2e-4)
    v.check_close("C4 DFL P1 LR def-att +0.0221", c4_p1_json["lr"]["def_minus_att"]["delta_auc"], 0.0221, 1e-4)
    v.check_close("C4 DFL P1 LR def-att CSV consistency", c4_lr_def["auc_arm"] - c4_lr_att["auc_arm"], 0.0221, 2e-4)
    print(
        f"  C3 Raw player linearity     : all={c3_all_share*100:.2f}% (n={len(c3_full)}), "
        f"in-box defenders={c3_def_share*100:.2f}% (n={len(c3_def_box)})"
    )
    print(
        f"  C4 DFL optical players-only : HGB t06_all={c4_hgb_all['delta_auc']:+.4f} ({int(c4_hgb_all['matches_positive'])}/7+), "
        f"HGB def-att={c4_p1_json['hgb']['def_minus_att']['delta_auc']:+.4f}, "
        f"LR def-att={c4_p1_json['lr']['def_minus_att']['delta_auc']:+.4f}"
    )


def main() -> int:
    print(f"Reproducing SSAC27 headline metrics from package root: {PKG_ROOT}")
    v = Verifier()
    verify_section_1_four_feeds(v)
    verify_section_2_pl_curve(v)
    verify_section_3_global_curve(v)
    verify_section_4_tabicl_and_all_families(v)
    verify_section_5_and_6_tactical_and_shot(v)
    verify_section_7_dfl_external(v)
    verify_section_8_early_rule(v)
    verify_section_9_pre_strike_multileague(v)
    verify_section_10_adendo07_sensitivity(v)

    print("\n" + "=" * 72)
    print(f"VERIFICATION SUMMARY: {v.passed} passed, {v.failed} failed")
    if v.failures:
        for msg in v.failures:
            print("  " + msg)
        return 1
    print("ALL HEADLINE METRICS REPRODUCED AND VERIFIED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
