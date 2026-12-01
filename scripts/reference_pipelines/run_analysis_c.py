#!/usr/bin/env python3
"""Adendo 07 — Análise C: Visibilidade dos jogadores e sensibilidade à suavização não-causal.

Partes:
  C1: Consolidação das métricas existentes de visibilidade dos jogadores.
  C2: Estratificação do ganho limpo (0 -> +0,6 s) e dominância tática (defesa > ataque > PC) em N=10.147 e PL.
  C3: Auditoria quadro a quadro bruto vs. suavizado dos jogadores nas 2 partidas brutas (match_A e match_B).
  C4: Ganho limpo de esperar somente com jogadores (zero bola pós-batida) nas 7 partidas ópticas DFL / TRACAB Gen5.

Execução 100% remota na CPU do <compute-node>:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    <repo-root>/experiments/15-temporal-models/runs/20261108-tabular-foundation-01/runtime/venv/bin/python \
    <repo-root>/experiments/15-temporal-models/runs/20261129-reviewer-sensitivity-01/run_analysis_c.py
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "2"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import bz2
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RUN = Path(__file__).resolve().parent
RUNS = RUN.parent
ROOT = RUN.parents[3]
IN_DIR = RUN / "inputs"

G_SRC = RUNS / "20261101-sequences-exploration-01"
P_REF = RUNS / "20261101-pl-four-cut-01"
AD05_REF = RUNS / "20261128-strike-multileague-01"
AD06_REF = RUNS / "20261128-tactical-and-shot-01"

RAW_BASE = ROOT / "<commercial-raw-dir>"
RAW_FILES = {
    "match_A": RAW_BASE / "match_A.jsonl.bz2",
    "match_B": RAW_BASE / "match_B.jsonl.bz2",
}

N_BOOT = 1000
SEED_C = 20261129


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_match_weights(match_ids: np.ndarray, saved_pool: Path | None = None, seed: int = SEED_C, n_boot: int = N_BOOT) -> np.ndarray:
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
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_s, y_s, W_s = p[order], y[order], W[:, order]
    chg = np.concatenate(([True], p_s[1:] != p_s[:-1]))
    grp_starts = np.flatnonzero(chg)
    if len(grp_starts) == len(p_s):
        w_pos = W_s * (y_s == 1)[None, :]
        w_neg = W_s * (y_s == 0)[None, :]
        cum_neg = np.cumsum(w_neg, axis=1) - w_neg
        num = (w_pos * cum_neg).sum(axis=1)
        tot_pos, tot_neg = w_pos.sum(axis=1), w_neg.sum(axis=1)
    else:
        w_pos = np.add.reduceat(W_s * (y_s == 1)[None, :], grp_starts, axis=1)
        w_neg = np.add.reduceat(W_s * (y_s == 0)[None, :], grp_starts, axis=1)
        cum_neg = np.cumsum(w_neg, axis=1) - w_neg
        num = (w_pos * (cum_neg + 0.5 * w_neg)).sum(axis=1)
        tot_pos, tot_neg = w_pos.sum(axis=1), w_neg.sum(axis=1)
    den = tot_pos * tot_neg
    out = np.full(W.shape[0], np.nan, dtype=np.float64)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def ci_dict(arr: np.ndarray, digits: int = 5) -> dict:
    draws = arr[1:]
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return {"estimate": round(float(arr[0]), digits) if np.isfinite(arr[0]) else None, "lo": None, "hi": None}
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": round(float(arr[0]), digits), "lo": round(float(lo), digits), "hi": round(float(hi), digits)}


def q_stats(a: np.ndarray, digits: int = 4) -> dict:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0}
    q10, q25, q50, q75, q90 = np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), digits),
        "p10": round(float(q10), digits),
        "p25": round(float(q25), digits),
        "p50": round(float(q50), digits),
        "p75": round(float(q75), digits),
        "p90": round(float(q90), digits),
    }


# ========================================================================
# C1 & C2: EXISTING VISIBILITY + STRATIFICATION ON N=10,147 & PL
# ========================================================================
def run_c1_c2() -> tuple[dict, pd.DataFrame]:
    print("[C1-C2] Running existing visibility synthesis and waiting-gain stratification...", flush=True)
    raw_sum = json.loads((IN_DIR / "summary.json").read_text())
    c1 = {
        "source": "20261124-raw-ball-check-01/summary.json (2 raw broadcast matches, 359,970 frames, 20 cohort crosses)",
        "match_level_players_visible_share_smoothed": round(float(raw_sum["match_level"]["players_visible_share"]["smoothed"]), 5),
        "match_level_players_visible_share_raw": round(float(raw_sum["match_level"]["players_visible_share"]["raw"]), 5),
        "crosses_full_pitch_visible_pre2s_median": round(float(raw_sum["crosses"]["players_visible_share_pre2s_median"]), 5),
        "crosses_full_pitch_visible_post06_median": round(float(raw_sum["crosses"]["players_visible_share_post06_median"]), 5),
        "crosses_full_pitch_visible_post06_min_max": [round(float(x), 5) for x in raw_sum["crosses"]["players_visible_share_post06_min_max"]],
        "crosses_box_visible_pre2s_median": round(float(raw_sum["crosses"]["box_visible_share_pre2s_median"]), 5),
        "crosses_box_visible_post06_median": round(float(raw_sum["crosses"]["box_visible_share_post06_median"]), 5),
        "crosses_box_visible_post06_min_max": [round(float(x), 5) for x in raw_sum["crosses"]["box_visible_share_post06_min_max"]],
        "crosses_with_box_visible_post06_below_half": int(raw_sum["crosses"]["crosses_with_box_visible_share_post06_below_half"]),
        "n_cohort_crosses_audited": int(raw_sum["crosses"]["n"]),
    }

    sit = pd.read_parquet(IN_DIR / "situations_all_10741.parquet")
    sit = sit[sit["cohort_common_0p6"]].sort_values("source_row").reset_index(drop=True)
    assert len(sit) == 10147
    sit["box_total"] = sit["teammates_in_box"] + sit["opp_outfield_in_box"]

    # Load field mask completeness from sequence_bank.npz (order aligns with 20261101-sequences-exploration-01/cohort.parquet)
    coh_g = pd.read_parquet(G_SRC / "cohort.parquet")
    assert np.array_equal(coh_g["source_row"].to_numpy(), sit["source_row"].to_numpy())
    with np.load(G_SRC / "sequence_bank.npz", allow_pickle=False) as bank:
        fm = bank["field_mask"]  # (10147, 14, 30)
        # k = -10..0 is indices 0..10 (note k=0 is excluded by f+3 at p0p0, so pre-strike valid slots are k=-10..-1 = indices 0..9)
        slot_any = fm.any(axis=2)  # (10147, 14)
        sit["pre_field_slots"] = slot_any[:, :10].sum(axis=1).astype(int)
        sit["post_field_slots"] = slot_any[:, 10:14].sum(axis=1).astype(int)  # k=0,1,2,3 (at p0p6, k=0,1,2 are available)

    ad06 = pd.read_parquet(AD06_REF / "predictions.parquet")
    ad06_a = ad06[(ad06["part"] == "A") & (ad06["target"] == "y_success") & (ad06["family"] == "lr") & (ad06["view"] == "sequence_tabular")]

    W_g = make_match_weights(sit["match_id"].to_numpy(), saved_pool=AD05_REF / "a73782db1fbf91c3.npz")
    pl_te = sit[sit["comp_season"] == "premier-league/2024-2025"].reset_index(drop=True)
    W_p = make_match_weights(pl_te["match_id"].to_numpy(), saved_pool=P_REF / "bootstrap_partida.npz")

    c2_rows = []
    c2_dict = {"G": {}, "P": {}}

    arms = [
        ("p0p0", "ref", "p0p0"),
        ("p0p6", "strike_frozen", "sf"),
        ("p0p6", "post_defense_only", "def"),
        ("p0p6", "post_attack_only", "att"),
        ("p0p6", "post_pitch_control_only", "pc"),
        ("p0p6", "post_attack_and_defense", "att_def"),
    ]

    for front_name, df_f, W_f in [("G", sit, W_g), ("P", pl_te, W_p)]:
        sr = df_f["source_row"].to_numpy()
        y = df_f["y_success"].to_numpy(int)
        preds = {}
        for cut, arm, alias in arms:
            sub = ad06_a[(ad06_a["front"] == front_name) & (ad06_a["cut"] == cut) & (ad06_a["arm"] == arm)]
            preds[alias] = sub.set_index("source_row").loc[sr]["p_calibrated"].to_numpy(float)

        strata = [
            ("all", np.ones(len(df_f), dtype=bool)),
            ("players_at_strike_eq_22", (df_f["players_at_strike"] == 22).to_numpy()),
            ("players_at_strike_lt_22", (df_f["players_at_strike"] < 22).to_numpy()),
            ("players_at_strike_ge_21", (df_f["players_at_strike"] >= 21).to_numpy()),
            ("dist_byline_le_15m_near_box", (df_f["dist_byline_m"] <= 15.0).to_numpy()),
            ("dist_byline_gt_15m_deep_flank", (df_f["dist_byline_m"] > 15.0).to_numpy()),
            ("box_total_ge_9_dense", (df_f["box_total"] >= 9).to_numpy()),
            ("box_total_lt_9_sparse", (df_f["box_total"] < 9).to_numpy()),
            ("pre_field_slots_full_10", (df_f["pre_field_slots"] == 10).to_numpy()),
            ("pre_field_slots_partial_lt10", (df_f["pre_field_slots"] < 10).to_numpy()),
        ]
        if front_name == "G":
            for comp in ["premier-league/2023-2024", "premier-league/2024-2025", "brasileirao/2023", "champions-league/2023-2024"]:
                strata.append((f"comp_{comp}", (df_f["comp_season"] == comp).to_numpy()))

        for sname, smask in strata:
            n_s = int(smask.sum())
            if n_s < 25:
                continue
            m_s = int(df_f.loc[smask, "match_id"].nunique())
            W_s = W_f[:, smask]
            y_s = y[smask]
            aucs = {alias: weighted_auc_vec(y_s, preds[alias][smask], W_s) for _, _, alias in arms}
            d_sf = aucs["sf"] - aucs["p0p0"]
            d_def = aucs["def"] - aucs["p0p0"]
            d_att = aucs["att"] - aucs["p0p0"]
            d_pc = aucs["pc"] - aucs["p0p0"]
            d_ad = aucs["att_def"] - aucs["p0p0"]
            def_vs_att = aucs["def"] - aucs["att"]
            def_vs_pc = aucs["def"] - aucs["pc"]
            def_share = float(d_def[0] / d_sf[0]) if d_sf[0] > 1e-6 else np.nan
            order_ok = bool(aucs["def"][0] > aucs["att"][0] > aucs["pc"][0])

            rec = {
                "front": front_name, "stratum": sname, "n": n_s, "matches": m_s,
                "auc_p0p0": ci_dict(aucs["p0p0"]),
                "auc_sf": ci_dict(aucs["sf"]),
                "delta_sf": ci_dict(d_sf),
                "delta_def": ci_dict(d_def),
                "delta_att": ci_dict(d_att),
                "delta_pc": ci_dict(d_pc),
                "delta_att_def": ci_dict(d_ad),
                "def_share_of_clean_gain": round(def_share, 4) if np.isfinite(def_share) else None,
                "def_minus_att": ci_dict(def_vs_att),
                "def_minus_pc": ci_dict(def_vs_pc),
                "order_def_gt_att_gt_pc": order_ok,
            }
            c2_dict[front_name][sname] = rec
            c2_rows.append(
                {
                    "front": front_name, "stratum": sname, "n": n_s, "matches": m_s,
                    "auc_p0p0": rec["auc_p0p0"]["estimate"],
                    "auc_sf": rec["auc_sf"]["estimate"],
                    "delta_sf": rec["delta_sf"]["estimate"], "delta_sf_lo": rec["delta_sf"]["lo"], "delta_sf_hi": rec["delta_sf"]["hi"],
                    "delta_def": rec["delta_def"]["estimate"], "delta_att": rec["delta_att"]["estimate"], "delta_pc": rec["delta_pc"]["estimate"],
                    "def_share": rec["def_share_of_clean_gain"],
                    "def_minus_att": rec["def_minus_att"]["estimate"], "def_minus_att_lo": rec["def_minus_att"]["lo"], "def_minus_att_hi": rec["def_minus_att"]["hi"],
                    "def_minus_pc": rec["def_minus_pc"]["estimate"], "def_minus_pc_lo": rec["def_minus_pc"]["lo"], "def_minus_pc_hi": rec["def_minus_pc"]["hi"],
                    "order_def_gt_att_gt_pc": order_ok,
                }
            )
    return {"c1_existing_visibility": c1, "c2_stratification": c2_dict}, pd.DataFrame(c2_rows)


# ========================================================================
# C3: RAW VS SMOOTHED PLAYER AUDIT ON 2 RAW COMMERCIAL MATCHES
# ========================================================================
def chord_d_inf(xy: np.ndarray) -> float:
    """Max coordinate deviation from constant-speed straight chord between first & last point."""
    n = len(xy)
    if n < 3:
        return np.nan
    w = np.linspace(0.0, 1.0, n)[:, None]
    chord = xy[0] + w * (xy[-1] - xy[0])
    return float(np.abs(xy - chord).max())


def run_c3_raw_players() -> tuple[dict, pd.DataFrame]:
    print("[C3] Streaming 2 raw commercial matches for player smoothing & causality audit...", flush=True)
    raw20 = pd.read_csv(IN_DIR / "raw_20_crosses.csv", dtype={"cross_id": str, "match_id": str})
    raw20["is_home_crosser"] = raw20["crosser_team_id"].astype(int) == raw20["home_team_id"].astype(int)

    # First pass: collect frame windows for the 20 cohort crosses AND identify all CR aerial segments
    # AND collect contiguous 45,000-frame blocks per match for lag/lead + re-entry causality audit!
    fps = 29.97
    n_post06 = 18  # 0.6s at 29.97 Hz
    n_pre2 = 60    # 2.0s at 29.97 Hz

    cohort_by_match = defaultdict(list)
    for r in raw20.itertuples():
        cohort_by_match[str(r.match_id)].append(r)

    disc_records = []     # raw vs smoothed discrepancy records (frame-level aggregated per player-cross)
    chord_records = []    # chord linearity records per player-cross
    pull_records = []     # future ball arrival pull records per player-cross
    lag_stats_all = {"VISIBLE": defaultdict(list), "ESTIMATED": defaultdict(list)}
    vel_corr_lags = {"VISIBLE": defaultdict(list), "ESTIMATED": defaultdict(list)}
    reentry_curves = defaultdict(list)  # offset_frames (-20..+20) -> list of dist_to_reentry_raw

    for match_id, path in RAW_FILES.items():
        print(f"  Streaming match {match_id} ({path.name})...", flush=True)
        # Build needed frame set for cohort crosses in this match
        c_rows = cohort_by_match[match_id]
        needed_frames = set()
        for r in c_rows:
            for fn in range(int(r.start_frame) - n_pre2, int(r.end_frame) + 5):
                needed_frames.add(fn)

        # Store frames for cohort crosses
        cross_frames: dict[int, dict] = {}
        # Also track contiguous first-half trajectories for lag/lead + re-entry analysis (up to 40,000 frames)
        # Map player_key -> list of (frame_idx, raw_x, raw_y, sm_x, sm_y, vis_bool)
        # Sample 15,000 active frames in period 1 (frames 10000..25000 of period 1) -> ~500s of continuous play!
        p1_count = 0
        cont_raw = defaultdict(list)
        cont_sm = defaultdict(list)
        cont_vis = defaultdict(list)
        cont_fnum = defaultdict(list)

        # Also detect all CR aerial segments on the fly
        cr_events = []  # (pe_id, first_f, last_f, pe_type)
        last_pe_id = None
        last_pe_type = None
        last_pe_f = None
        # For aerial CR segments, also keep player snapshots if pe_type == 'CR'
        # Better: keep rolling buffer of last 120 frames during CR events? Wait: 20 cohort crosses ALREADY have exact ground-truth start_frame, end_frame, crosser_team_id, start_x, end_x!
        # Let's audit ALL 20 cohort crosses in complete detail AND check all CR event segments too!

        with bz2.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                fr = json.loads(line)
                fnum = fr.get("frameNum")
                if fnum is None:
                    continue
                fnum = int(fnum)
                per = fr.get("period")

                # Extract raw & smoothed players dictionary when needed
                in_cross = fnum in needed_frames
                in_cont = (per == 1) and (15000 <= p1_count < 30000)
                if per == 1:
                    p1_count += 1

                if not (in_cross or in_cont):
                    continue

                def parse_players(key_h, key_a):
                    d = {}
                    for side, k in (("home", key_h), ("away", key_a)):
                        for pl in fr.get(k) or []:
                            jn = pl.get("jerseyNum")
                            x, y = pl.get("x"), pl.get("y")
                            if jn is None or x is None or y is None:
                                continue
                            d[(side, str(jn))] = (float(x), float(y), pl.get("visibility") == "VISIBLE")
                    return d

                pr_raw = parse_players("homePlayers", "awayPlayers")
                pr_sm = parse_players("homePlayersSmoothed", "awayPlayersSmoothed")

                if in_cross:
                    bs = fr.get("ballsSmoothed") or {}
                    if isinstance(bs, list):
                        bs = bs[0] if bs else {}
                    cross_frames[fnum] = {
                        "raw": pr_raw,
                        "sm": pr_sm,
                        "bx": float(bs["x"]) if bs.get("x") is not None else np.nan,
                        "by": float(bs["y"]) if bs.get("y") is not None else np.nan,
                    }

                if in_cont:
                    for pk in set(pr_raw) & set(pr_sm):
                        rx, ry, rvis = pr_raw[pk]
                        sx, sy, svis = pr_sm[pk]
                        cont_fnum[pk].append(fnum)
                        cont_raw[pk].append((rx, ry))
                        cont_sm[pk].append((sx, sy))
                        cont_vis[pk].append(rvis)

        # ---- 1. Lag/lead causality & ESTIMATED->VISIBLE re-entry test on continuous play ----
        lags = list(range(-15, 16))
        for pk in cont_fnum:
            fn_arr = np.asarray(cont_fnum[pk], dtype=np.int64)
            if len(fn_arr) < 500:
                continue
            R = np.asarray(cont_raw[pk], dtype=np.float64)
            S = np.asarray(cont_sm[pk], dtype=np.float64)
            V = np.asarray(cont_vis[pk], dtype=bool)
            # Only contiguous runs (step == 1)
            contig = np.diff(fn_arr) == 1
            # Velocity vectors (central 2-frame step)
            valid_v = contig[:-1] & contig[1:]
            # Evaluate lag RMSE and velocity correlation on strictly VISIBLE vs strictly ESTIMATED windows
            n = len(fn_arr)
            pad = 16
            if n < 2 * pad + 50:
                continue
            for vlabel, vflag in [("VISIBLE", True), ("ESTIMATED", False)]:
                # Core indices where visibility is constant in [-15, +15] and frame step == 1
                idx_list = []
                # Fast vectorized check via prefix sums
                is_ok_step = np.concatenate(([False], np.diff(fn_arr) == 1))
                bad_step_cs = np.cumsum(~is_ok_step)
                bad_vis_cs = np.cumsum(V != vflag)
                core = np.arange(pad, n - pad)
                same_contig = (bad_step_cs[core + 15] - bad_step_cs[core - 15]) == 0
                same_vis = (bad_vis_cs[core + 15] - bad_vis_cs[core - 16]) == 0
                ok = core[same_contig & same_vis]
                if len(ok) < 50:
                    continue
                # Velocity of smoothed at t: S[t+1] - S[t-1]
                vs = S[ok + 1] - S[ok - 1]
                vs_norm = np.linalg.norm(vs, axis=1)
                moving = vs_norm > 0.05  # moving > 0.75 m/s
                for L in lags:
                    err = np.linalg.norm(S[ok] - R[ok + L], axis=1)
                    lag_stats_all[vlabel][L].append(float(np.mean(err)))
                    if moving.sum() >= 30:
                        vr = R[ok[moving] + L + 1] - R[ok[moving] + L - 1]
                        # Cosine / Pearson correlation across x and y components concatenated
                        a_flat = vs[moving].ravel()
                        b_flat = vr.ravel()
                        if np.std(a_flat) > 1e-6 and np.std(b_flat) > 1e-6:
                            c_val = float(np.corrcoef(a_flat, b_flat)[0, 1])
                            vel_corr_lags[vlabel][L].append(c_val)

            # Re-entry transitions: ESTIMATED for >= 20 frames, then VISIBLE for >= 20 frames!
            for t in range(25, n - 25):
                if (fn_arr[t + 20] - fn_arr[t - 20]) != 40:
                    continue
                if (not V[t - 20:t].any()) and V[t:t + 20].all():
                    # Check if there is a meaningful jump between raw(t-1) and raw(t) (>= 1.5 m)
                    jump = float(np.linalg.norm(R[t] - R[t - 1]))
                    if jump < 1.5:
                        continue
                    # Measure normalized progress of S(t+k) from R(t-1) toward R(t):
                    # proj = <S(t+k) - R(t-1), R(t) - R(t-1)> / ||R(t) - R(t-1)||^2
                    u = R[t] - R[t - 1]
                    u2 = float(np.dot(u, u))
                    for k in range(-20, 21):
                        prog = float(np.dot(S[t + k] - R[t - 1], u) / u2)
                        reentry_curves[k].append(prog)

        # ---- 2. Detailed player audit on the 20 cohort crosses ----
        for r in c_rows:
            sf = int(r.start_frame)
            ef = int(r.end_frame)
            if ef - sf < n_post06:
                continue
            att_side_team = "home" if bool(r.is_home_crosser) else "away"
            # Determine attacking direction (+1 or -1) from smoothed ball end_x (since crosses enter attacking box)
            # Use raw_20_crosses.csv start_x/end_x sign (crosses attack toward the box where end_x has larger |x|)
            # Check smoothed ball position at sf and ef from raw file directly!
            fr_sf = cross_frames.get(sf)
            fr_ef = cross_frames.get(ef)
            if not fr_sf or not fr_ef:
                continue
            end_x, end_y = fr_ef["bx"], fr_ef["by"]
            start_x, start_y = fr_sf["bx"], fr_sf["by"]
            if not (np.isfinite(end_x) and np.isfinite(start_x)):
                continue
            attack_sign = 1.0 if end_x >= 0 else -1.0
            p_end = np.array([end_x, end_y], dtype=np.float64)
            p_start = np.array([start_x, start_y], dtype=np.float64)

            # Collect all players present in [sf, sf + n_post06]
            post_fnums = [f for f in range(sf, sf + n_post06 + 1) if f in cross_frames]
            pre_fnums = [f for f in range(sf - n_pre2, sf + 1) if f in cross_frames]
            full_fnums = [f for f in range(sf, ef + 1) if f in cross_frames]
            if len(post_fnums) < 15:
                continue

            pkeys = set(cross_frames[sf]["sm"].keys()) & set(cross_frames[sf]["raw"].keys())
            for pk in pkeys:
                side, jn = pk
                role = "attacker" if side == att_side_team else "defender"

                # Extract post06 trajectories
                raw_pts, sm_pts, vis_flags = [], [], []
                for f in post_fnums:
                    cf = cross_frames[f]
                    if pk in cf["raw"] and pk in cf["sm"]:
                        rx, ry, rv = cf["raw"][pk]
                        sx, sy, sv = cf["sm"][pk]
                        raw_pts.append((rx, ry))
                        sm_pts.append((sx, sy))
                        vis_flags.append(rv)
                if len(raw_pts) < 15:
                    continue
                R06 = np.asarray(raw_pts, dtype=np.float64)
                S06 = np.asarray(sm_pts, dtype=np.float64)
                V06 = np.asarray(vis_flags, dtype=bool)
                vis_share = float(V06.mean())
                vis_cat = "all_visible" if vis_share == 1.0 else ("all_estimated" if vis_share == 0.0 else "mixed")

                # Inside attacked box at strike or during post06?
                in_box = bool(np.any((attack_sign * S06[:, 0] >= 36.0) & (np.abs(S06[:, 1]) <= 20.16)))

                # Raw vs Smoothed distance in post06 and pre2s
                dist_post06 = np.linalg.norm(S06 - R06, axis=1)
                pre_dists = []
                for f in pre_fnums:
                    cf = cross_frames[f]
                    if pk in cf["raw"] and pk in cf["sm"]:
                        rx, ry, _ = cf["raw"][pk]
                        sx, sy, _ = cf["sm"][pk]
                        pre_dists.append(float(np.hypot(sx - rx, sy - ry)))

                disc_records.append(
                    {
                        "cross_id": r.cross_id, "match_id": match_id, "role": role,
                        "in_box": in_box, "vis_cat": vis_cat, "vis_share_post06": vis_share,
                        "dist_post06_median": float(np.median(dist_post06)),
                        "dist_post06_mean": float(np.mean(dist_post06)),
                        "dist_pre2s_median": float(np.median(pre_dists)) if pre_dists else np.nan,
                    }
                )

                # Chord linearity test on [0, +0.6s] and full flight [0, T]
                disp_sm_06 = float(np.linalg.norm(S06[-1] - S06[0]))
                disp_raw_06 = float(np.linalg.norm(R06[-1] - R06[0]))
                d_sm_06 = chord_d_inf(S06) if disp_sm_06 >= 1.0 else np.nan
                d_raw_06 = chord_d_inf(R06) if disp_raw_06 >= 1.0 else np.nan

                # Full flight trajectory
                raw_full, sm_full = [], []
                for f in full_fnums:
                    cf = cross_frames[f]
                    if pk in cf["raw"] and pk in cf["sm"]:
                        raw_full.append(cf["raw"][pk][:2])
                        sm_full.append(cf["sm"][pk][:2])
                d_sm_full = d_raw_full = np.nan
                if len(sm_full) >= 18:
                    SF = np.asarray(sm_full, dtype=np.float64)
                    RF = np.asarray(raw_full, dtype=np.float64)
                    if np.linalg.norm(SF[-1] - SF[0]) >= 1.0:
                        d_sm_full = chord_d_inf(SF)
                    if np.linalg.norm(RF[-1] - RF[0]) >= 1.0:
                        d_raw_full = chord_d_inf(RF)

                # Speed ratio (first half vs second half of post06)
                mid = len(S06) // 2
                v1 = np.linalg.norm(S06[mid] - S06[0])
                v2 = np.linalg.norm(S06[-1] - S06[mid])
                spd_ratio_06 = float(v1 / v2) if v2 > 0.2 else np.nan

                chord_records.append(
                    {
                        "cross_id": r.cross_id, "match_id": match_id, "role": role,
                        "in_box": in_box, "vis_cat": vis_cat,
                        "disp_sm_06": disp_sm_06, "d_inf_sm_06": d_sm_06, "d_inf_raw_06": d_raw_06,
                        "d_inf_sm_full": d_sm_full, "d_inf_raw_full": d_raw_full,
                        "spd_ratio_06": spd_ratio_06,
                    }
                )

                # Future ball arrival pull test: projection of delta = S06 - R06 onto unit vector toward p_end
                delta = S06 - R06  # (T, 2)
                to_end = p_end[None, :] - R06
                norm_end = np.linalg.norm(to_end, axis=1)
                valid_e = norm_end > 1.0
                if valid_e.sum() >= 10:
                    u_end = to_end[valid_e] / norm_end[valid_e, None]
                    u_perp = np.column_stack([-u_end[:, 1], u_end[:, 0]])
                    proj_end = float(np.mean((delta[valid_e] * u_end).sum(axis=1)))
                    proj_perp = float(np.mean((delta[valid_e] * u_perp).sum(axis=1)))
                    # Also check projection of change in smoothing error: (delta_end - delta_start) toward p_end
                    delta_chg = delta[-1] - delta[0]
                    u0 = p_end - R06[0]
                    u0_n = float(np.linalg.norm(u0))
                    proj_chg = float(np.dot(delta_chg, u0 / u0_n)) if u0_n > 1.0 else np.nan
                    pull_records.append(
                        {
                            "cross_id": r.cross_id, "match_id": match_id, "role": role,
                            "in_box": in_box, "vis_cat": vis_cat, "vis_share_post06": vis_share,
                            "proj_toward_pend_m": proj_end,
                            "proj_perp_m": proj_perp,
                            "proj_delta_chg_toward_pend_m": proj_chg,
                        }
                    )

    df_disc = pd.DataFrame(disc_records)
    df_chord = pd.DataFrame(chord_records)
    df_pull = pd.DataFrame(pull_records)

    # Summarize C3 results
    def summarize_chord(sub: pd.DataFrame) -> dict:
        s06 = sub["d_inf_sm_06"].dropna().to_numpy()
        r06 = sub["d_inf_raw_06"].dropna().to_numpy()
        sf = sub["d_inf_sm_full"].dropna().to_numpy()
        rf = sub["d_inf_raw_full"].dropna().to_numpy()
        return {
            "n_06_moving1m": int(len(s06)),
            "sm_06_le_1p05cm": round(float((s06 <= 0.0105).mean()), 5) if len(s06) else None,
            "sm_06_le_5cm": round(float((s06 <= 0.05).mean()), 5) if len(s06) else None,
            "sm_06_d_inf_m": q_stats(s06),
            "raw_06_d_inf_m": q_stats(r06),
            "n_full_moving1m": int(len(sf)),
            "sm_full_le_1p05cm": round(float((sf <= 0.0105).mean()), 5) if len(sf) else None,
            "sm_full_le_5cm": round(float((sf <= 0.05).mean()), 5) if len(sf) else None,
            "sm_full_d_inf_m": q_stats(sf),
            "raw_full_d_inf_m": q_stats(rf),
        }

    def summarize_pull(sub: pd.DataFrame) -> dict:
        v = sub["proj_toward_pend_m"].dropna().to_numpy()
        vc = sub["proj_delta_chg_toward_pend_m"].dropna().to_numpy()
        p_val = float(wilcoxon(v).pvalue) if len(v) >= 10 else None
        p_val_c = float(wilcoxon(vc).pvalue) if len(vc) >= 10 else None
        return {
            "n": int(len(v)),
            "mean_proj_toward_pend_m": round(float(v.mean()), 4) if len(v) else None,
            "median_proj_toward_pend_m": round(float(np.median(v)), 4) if len(v) else None,
            "share_positive": round(float((v > 0).mean()), 4) if len(v) else None,
            "wilcoxon_p": round(p_val, 6) if p_val is not None else None,
            "mean_delta_chg_toward_pend_m": round(float(vc.mean()), 4) if len(vc) else None,
            "median_delta_chg_toward_pend_m": round(float(np.median(vc)), 4) if len(vc) else None,
            "wilcoxon_p_delta_chg": round(p_val_c, 6) if p_val_c is not None else None,
        }

    lag_summary = {}
    for vlabel in ("VISIBLE", "ESTIMATED"):
        errs = {int(L): round(float(np.mean(lag_stats_all[vlabel][L])), 4) for L in sorted(lag_stats_all[vlabel]) if lag_stats_all[vlabel][L]}
        vcorrs = {int(L): round(float(np.mean(vel_corr_lags[vlabel][L])), 4) for L in sorted(vel_corr_lags[vlabel]) if vel_corr_lags[vlabel][L]}
        best_err_lag = min(errs, key=errs.get) if errs else None
        best_vcorr_lag = max(vcorrs, key=vcorrs.get) if vcorrs else None
        lag_summary[vlabel] = {
            "n_player_tracks": len(lag_stats_all[vlabel][0]) if lag_stats_all[vlabel][0] else 0,
            "best_pos_err_lag_frames": best_err_lag,
            "best_pos_err_lag_s": round(best_err_lag / fps, 4) if best_err_lag is not None else None,
            "best_pos_err_m": errs.get(best_err_lag) if best_err_lag is not None else None,
            "lag0_pos_err_m": errs.get(0),
            "best_vel_corr_lag_frames": best_vcorr_lag,
            "best_vel_corr_lag_s": round(best_vcorr_lag / fps, 4) if best_vcorr_lag is not None else None,
            "best_vel_corr": vcorrs.get(best_vcorr_lag) if best_vcorr_lag is not None else None,
            "lag0_vel_corr": vcorrs.get(0),
            "pos_err_by_lag_frames": {str(k): v for k, v in errs.items() if k in (-15, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 15)},
            "vel_corr_by_lag_frames": {str(k): v for k, v in vcorrs.items() if k in (-15, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 15)},
        }

    reentry_summary = {
        "n_transitions": len(reentry_curves[0]),
        "median_progress_by_offset_frames": {
            str(k): round(float(np.median(reentry_curves[k])), 4)
            for k in (-20, -15, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 15, 20)
            if reentry_curves[k]
        },
    }

    c3 = {
        "n_player_cross_tracks": int(len(df_disc)),
        "discrepancy_raw_vs_smooth_post06_m": {
            "all": q_stats(df_disc["dist_post06_median"]),
            "all_visible": q_stats(df_disc.loc[df_disc["vis_cat"] == "all_visible", "dist_post06_median"]),
            "mixed": q_stats(df_disc.loc[df_disc["vis_cat"] == "mixed", "dist_post06_median"]),
            "all_estimated": q_stats(df_disc.loc[df_disc["vis_cat"] == "all_estimated", "dist_post06_median"]),
            "in_box_all": q_stats(df_disc.loc[df_disc["in_box"], "dist_post06_median"]),
            "in_box_defenders": q_stats(df_disc.loc[df_disc["in_box"] & (df_disc["role"] == "defender"), "dist_post06_median"]),
            "in_box_attackers": q_stats(df_disc.loc[df_disc["in_box"] & (df_disc["role"] == "attacker"), "dist_post06_median"]),
            "outside_box": q_stats(df_disc.loc[~df_disc["in_box"], "dist_post06_median"]),
        },
        "chord_linearity": {
            "all": summarize_chord(df_chord),
            "all_visible": summarize_chord(df_chord[df_chord["vis_cat"] == "all_visible"]),
            "all_estimated": summarize_chord(df_chord[df_chord["vis_cat"] == "all_estimated"]),
            "in_box_defenders": summarize_chord(df_chord[df_chord["in_box"] & (df_chord["role"] == "defender")]),
            "in_box_attackers": summarize_chord(df_chord[df_chord["in_box"] & (df_chord["role"] == "attacker")]),
        },
        "future_ball_arrival_pull": {
            "all": summarize_pull(df_pull),
            "all_visible": summarize_pull(df_pull[df_pull["vis_cat"] == "all_visible"]),
            "all_estimated": summarize_pull(df_pull[df_pull["vis_cat"] == "all_estimated"]),
            "in_box_defenders": summarize_pull(df_pull[df_pull["in_box"] & (df_pull["role"] == "defender")]),
            "in_box_attackers": summarize_pull(df_pull[df_pull["in_box"] & (df_pull["role"] == "attacker")]),
        },
        "filter_causality_lag_lead": lag_summary,
        "estimated_to_visible_reentry": reentry_summary,
    }
    return c3, df_chord


# ========================================================================
# C4: DFL / TRACAB GEN5 OPTICAL PLAYER-ONLY WAITING GAIN (ZERO POST-BALL)
# ========================================================================
def dfl_extract_player_features(xy_all: np.ndarray, rel_all: np.ndarray, attack: np.ndarray, p0x: np.ndarray, p0y: np.ndarray):
    """Computes strictly ball-free player feature blocks at t=0 (ci=0) and t=+0.6s (ci=3).
    Only strike-time ball coordinate p0 is used; zero post-strike ball info.
    """
    N = len(attack)
    att_s = attack.astype(np.float64)
    p0x_n = att_s * p0x.astype(np.float64)
    p0y_n = p0y.astype(np.float64)
    p0_block = np.column_stack([p0x_n, np.abs(p0y_n), 52.5 - p0x_n])

    # Fixed spatial evaluation grids in attacking half (x in [0, 52.5], y in [-34, 34]) & box (x in [36, 52.5], y in [-20.16, 20.16])
    gx_h, gy_h = np.meshgrid(np.linspace(5.0, 50.0, 8), np.linspace(-28.0, 28.0, 8))
    grid_half = np.column_stack([gx_h.ravel(), gy_h.ravel()])  # (64, 2)
    gx_b, gy_b = np.meshgrid(np.linspace(37.0, 51.5, 5), np.linspace(-18.0, 18.0, 5))
    grid_box = np.column_stack([gx_b.ravel(), gy_b.ravel()])   # (25, 2)
    inv_2s2 = 1.0 / (2.0 * (6.0 ** 2))

    def block_at_cut(ci: int):
        att_feats = np.zeros((N, 14), dtype=np.float64)
        def_feats = np.zeros((N, 14), dtype=np.float64)
        int_feats = np.zeros((N, 6), dtype=np.float64)
        goal = np.array([52.5, 0.0], dtype=np.float64)

        for i in range(N):
            pts = xy_all[i, ci].astype(np.float64)
            r = rel_all[i]
            ok = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
            ax = att_s[i] * pts[:, 0]
            ay = pts[:, 1]
            p0i = np.array([p0x_n[i], p0y_n[i]], dtype=np.float64)

            m_att = ok & (r == 1)
            m_def = ok & (r == -1)
            A = np.column_stack([ax[m_att], ay[m_att]])
            D = np.column_stack([ax[m_def], ay[m_def]])

            # Helper for single team block
            def team_stats(P: np.ndarray, is_att: bool):
                if len(P) == 0:
                    return np.zeros(14, dtype=np.float64), np.zeros(len(grid_half)), np.zeros(len(grid_box))
                xs, ys = P[:, 0], P[:, 1]
                dg = np.hypot(xs - goal[0], ys - goal[1])
                dp0 = np.hypot(xs - p0i[0], ys - p0i[1])
                in_half = (xs > 0.0).sum()
                in_third = (xs > 17.5).sum()
                in_box = ((xs >= 36.0) & (np.abs(ys) <= 20.16)).sum()
                # Gaussian density on attacking half & box
                d2_h = ((grid_half[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
                dens_h = np.exp(-d2_h * inv_2s2).sum(axis=1)
                p_h = dens_h / (dens_h.sum() + 1e-12)
                ent_h = float(-(p_h * np.log(p_h + 1e-12)).sum())
                d2_b = ((grid_box[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
                dens_b = np.exp(-d2_b * inv_2s2).sum(axis=1)
                if is_att:
                    q1, q2, q3 = np.quantile(xs, [0.75, 0.90, 1.0])
                    extra_p0 = float(dp0.mean())
                else:
                    q1, q2, q3 = np.quantile(xs, [0.10, 0.25, 0.75])
                    extra_p0 = float(dp0.min())
                vec = np.array([
                    float(xs.mean()), float(np.abs(ys).mean()), float(xs.std()), float(ys.std()),
                    float(q1), float(q2), float(q3),
                    float(in_half), float(in_third), float(in_box),
                    float(dg.mean()), float(dg.min()), extra_p0, ent_h,
                ], dtype=np.float64)
                return vec, dens_h, dens_b

            av, ad_h, ad_b = team_stats(A, True)
            dv, dd_h, dd_b = team_stats(D, False)
            att_feats[i] = av
            def_feats[i] = dv

            # Interaction features
            box_bal = av[9] - dv[9]
            third_bal = av[8] - dv[8]
            att_ah = A[A[:, 0] > 0.0] if len(A) else A
            if len(att_ah) > 0 and len(D) > 0:
                dm = np.sqrt(((att_ah[:, None, :] - D[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
                mark_mean, mark_min = float(dm.mean()), float(dm.min())
            else:
                mark_mean, mark_min = 15.0, 15.0
            pc_box = float((ad_b / (ad_b + dd_b + 1e-6)).mean())
            pc_half = float((ad_h / (ad_h + dd_h + 1e-6)).mean())
            int_feats[i] = [box_bal, third_bal, mark_mean, mark_min, pc_box, pc_half]

        return att_feats, def_feats, int_feats

    att0, def0, int0 = block_at_cut(0)
    att6, def6, int6 = block_at_cut(3)
    return {
        "p0": p0_block,
        "t0_all": np.hstack([p0_block, att0, def0, int0]),
        "t06_def_only": np.hstack([p0_block, att0, def0, int0, def6, def6 - def0]),
        "t06_att_only": np.hstack([p0_block, att0, def0, int0, att6, att6 - att0]),
        "t06_all": np.hstack([p0_block, att0, def0, int0, att6, def6, int6, att6 - att0, def6 - def0, int6 - int0]),
    }


def run_c4_dfl_optical() -> tuple[dict, pd.DataFrame]:
    print("[C4] Running player-only (zero post-strike ball) optical waiting gain on 7 DFL matches...", flush=True)
    d = np.load(IN_DIR / "dfl_player_cuts.npz", allow_pickle=False)
    xy = d["xy"]
    rel = d["rel"]
    attack = d["attack"]
    p0x, p0y = d["p0x"], d["p0y"]
    y_all = d["success"].astype(int)
    match_all = d["match"].astype(str)

    feats = dfl_extract_player_features(xy, rel, attack, p0x, p0y)

    # Perturbation gate: perturbing post-strike attackers must not change t06_def_only; perturbing defenders must not change t06_att_only
    rng_p = np.random.default_rng(777)
    xy_pa = xy.copy()
    mask_att_all = rel == 1
    xy_pa[:, 3][mask_att_all] += 50.0
    feats_pa = dfl_extract_player_features(xy_pa[:20], rel[:20], attack[:20], p0x[:20], p0y[:20])
    assert np.allclose(feats_pa["t06_def_only"], feats["t06_def_only"][:20], atol=0.0, rtol=0.0)
    assert np.allclose(feats_pa["t0_all"], feats["t0_all"][:20], atol=0.0, rtol=0.0)
    assert not np.allclose(feats_pa["t06_att_only"], feats["t06_att_only"][:20])

    xy_pd = xy.copy()
    mask_def_all = rel == -1
    xy_pd[:, 3][mask_def_all] += 50.0
    feats_pd = dfl_extract_player_features(xy_pd[:20], rel[:20], attack[:20], p0x[:20], p0y[:20])
    assert np.allclose(feats_pd["t06_att_only"], feats["t06_att_only"][:20], atol=0.0, rtol=0.0)
    assert np.allclose(feats_pd["t0_all"], feats["t0_all"][:20], atol=0.0, rtol=0.0)
    assert not np.allclose(feats_pd["t06_def_only"], feats["t06_def_only"][:20])
    print("  DFL perturbation gates PASSED (exact 0.0).", flush=True)

    def lomo_oof(X: np.ndarray, y: np.ndarray, grp: np.ndarray, est: str) -> np.ndarray:
        pred = np.full(len(y), np.nan, dtype=np.float64)
        uniq = sorted(np.unique(grp))
        for g in uniq:
            te = grp == g
            tr = ~te
            if est == "lr":
                # Inner LOMO selection over C in {0.1, 1.0}
                best_c, best_loss = 1.0, np.inf
                for c_val in (0.1, 1.0):
                    in_p = np.full(tr.sum(), np.nan)
                    tr_idx = np.flatnonzero(tr)
                    for ig in sorted(np.unique(grp[tr])):
                        iva = grp[tr] == ig
                        itr = ~iva
                        m = make_pipeline(StandardScaler(), LogisticRegression(C=c_val, max_iter=2000)).fit(X[tr_idx[itr]], y[tr_idx[itr]])
                        in_p[iva] = m.predict_proba(X[tr_idx[iva]])[:, 1]
                    ll = float(log_loss(y[tr], in_p, labels=[0, 1]))
                    if ll < best_loss - 1e-6:
                        best_loss, best_c = ll, c_val
                model = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=2000)).fit(X[tr], y[tr])
            else:
                model = HistGradientBoostingClassifier(
                    max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=0
                ).fit(X[tr], y[tr])
            pred[te] = model.predict_proba(X[te])[:, 1]
        return pred

    def simple_auc(y: np.ndarray, s: np.ndarray) -> float:
        n1 = int(y.sum())
        n0 = len(y) - n1
        if n1 == 0 or n0 == 0:
            return np.nan
        r = rankdata(s)
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

    matches = sorted(np.unique(match_all))
    rng = np.random.default_rng(20261124)  # exact same seed & 2,000 draws as 20261124-dfl-reconstruction-01
    draws = rng.integers(0, len(matches), size=(2000, len(matches)))

    c4_out = {"perturbation_gate_passed": True, "n_matches": len(matches), "bootstrap_draws": 2000, "populations": {}}
    c4_rows = []
    conds = ["t0_all", "t06_def_only", "t06_att_only", "t06_all"]

    for pop in ("P1", "P3", "P2b"):
        sel = d[pop].astype(bool)
        y = y_all[sel]
        grp = match_all[sel]
        by_m = {m: np.flatnonzero(grp == m) for m in matches}
        boot_idx = [np.concatenate([by_m[matches[j]] for j in dr]) for dr in draws]

        pop_res = {"n": int(sel.sum()), "success_rate": round(float(y.mean()), 4), "estimators": {}}
        for est in ("lr", "hgb"):
            preds = {c: lomo_oof(feats[c][sel], y, grp, est) for c in conds}
            est_res = {"auc": {}, "contrasts_vs_t0": {}}
            for c in conds:
                a0 = simple_auc(y, preds[c])
                bvals = np.array([simple_auc(y[ix], preds[c][ix]) for ix in boot_idx])
                bvals = bvals[np.isfinite(bvals)]
                est_res["auc"][c] = {
                    "auc": round(a0, 4),
                    "ci95": [round(float(np.quantile(bvals, 0.025)), 4), round(float(np.quantile(bvals, 0.975)), 4)],
                }
            for c in ("t06_all", "t06_def_only", "t06_att_only"):
                da0 = simple_auc(y, preds[c]) - simple_auc(y, preds["t0_all"])
                bvals = np.array([simple_auc(y[ix], preds[c][ix]) - simple_auc(y[ix], preds["t0_all"][ix]) for ix in boot_idx])
                bvals = bvals[np.isfinite(bvals)]
                pm = [simple_auc(y[by_m[m]], preds[c][by_m[m]]) - simple_auc(y[by_m[m]], preds["t0_all"][by_m[m]]) for m in matches]
                pm_valid = [v for v in pm if np.isfinite(v)]
                est_res["contrasts_vs_t0"][c] = {
                    "delta_auc": round(da0, 4),
                    "ci95": [round(float(np.quantile(bvals, 0.025)), 4), round(float(np.quantile(bvals, 0.975)), 4)],
                    "matches_positive": int(sum(v > 0 for v in pm_valid)),
                    "matches_evaluated": int(len(pm_valid)),
                    "per_match": [round(float(v), 4) if np.isfinite(v) else None for v in pm],
                }
                c4_rows.append(
                    {
                        "population": pop, "n": int(sel.sum()), "estimator": est, "arm": c,
                        "auc_t0": est_res["auc"]["t0_all"]["auc"],
                        "auc_arm": est_res["auc"][c]["auc"],
                        "delta_auc": round(da0, 4),
                        "ci_lo": round(float(np.quantile(bvals, 0.025)), 4),
                        "ci_hi": round(float(np.quantile(bvals, 0.975)), 4),
                        "matches_positive": int(sum(v > 0 for v in pm_valid)),
                        "matches_evaluated": int(len(pm_valid)),
                    }
                )
            # Also direct contrast def_only vs att_only
            da_da = simple_auc(y, preds["t06_def_only"]) - simple_auc(y, preds["t06_att_only"])
            bvals_da = np.array([simple_auc(y[ix], preds["t06_def_only"][ix]) - simple_auc(y[ix], preds["t06_att_only"][ix]) for ix in boot_idx])
            bvals_da = bvals_da[np.isfinite(bvals_da)]
            est_res["def_minus_att"] = {
                "delta_auc": round(da_da, 4),
                "ci95": [round(float(np.quantile(bvals_da, 0.025)), 4), round(float(np.quantile(bvals_da, 0.975)), 4)],
            }
            pop_res["estimators"][est] = est_res
            print(
                f"  [DFL {pop} n={sel.sum()} {est}] t0={est_res['auc']['t0_all']['auc']:.4f} -> "
                f"t06_all={est_res['auc']['t06_all']['auc']:.4f} (Δ={est_res['contrasts_vs_t0']['t06_all']['delta_auc']:+.4f} "
                f"{est_res['contrasts_vs_t0']['t06_all']['ci95']}, {est_res['contrasts_vs_t0']['t06_all']['matches_positive']}/7+)",
                flush=True,
            )
        c4_out["populations"][pop] = pop_res

    return c4_out, pd.DataFrame(c4_rows)


def main() -> None:
    t0 = time.monotonic()
    c12_res, c2_df = run_c1_c2()
    c3_res, c3_df = run_c3_raw_players()
    c4_res, c4_df = run_c4_dfl_optical()

    c2_df.to_csv(RUN / "analysis_c2_stratification.csv", index=False)
    c3_df.to_csv(RUN / "analysis_c3_raw_players_chord.csv", index=False)
    c4_df.to_csv(RUN / "analysis_c4_dfl_optical.csv", index=False)

    out = {
        "protocol_sha256": sha256(IN_DIR / "BALLFREE_PROTOCOL_ADENDO07.md"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        **c12_res,
        "c3_raw_players_audit": c3_res,
        "c4_dfl_optical_players_only": c4_res,
    }
    (RUN / "metrics_c.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"[DONE] Analysis C completed in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
