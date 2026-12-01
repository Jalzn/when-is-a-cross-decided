#!/usr/bin/env python3
"""Auditoria SkillCorner Open Data (20 partidas A-League 2024/25, 10 Hz, CPU remota).

Lê as 20 partidas baixadas em `/tmp/ssac27-multifeed-20261128/`:
  - Metadados e dynamic_events.csv do clone `skillcorner-opendata`
  - Tracking real (LFS baixado e verificado por SHA256) em `skillcorner-tracking/`

Regra de segmentos congelada antes da execução (PROTOCOL_MULTIFEED.md):
  1. Passes > 0,6 s definidos por `dynamic_events.csv` (`event_type == 'player_possession'`,
     `end_type == 'pass'`, `game_interruption_after` ausente, mesmo `period` da posse
     seguinte, `7 <= frame_start[i+1] - frame_end[i] <= 80`, isto é, 0,7 s a 8,0 s a 10 Hz).
     Janelas: `[frame_end[i], frame_start[i+1]]` (sensibilidade: `[frame_end[i], frame_start[i+1]-1]`).
     Exige >= 4 amostras válidas (x, y não nulos) no segmento inteiro e em `0 -> +0,6 s` (`+0..+6` frames).
  2. Estratificação obrigatória por `is_detected`:
     - `all_detected` (100% `is_detected == True` no segmento)
     - `all_not_detected` (100% `is_detected == False` no segmento)
     - `mixed_detection` (misto de True e False)
     tanto em todos os passes quanto nos subconjuntos aéreos (`max_z >= 2.0 m`, `high_pass == True`),
     passes longos (`>= 20 m`) e rasteiros (`max_z < 0.3 m`).
  3. Teste complementar de trechos contíguos `is_detected == False` (> 0,6 s, >= 7 frames,
     com bola não-nula e ancorados nos frames `is_detected == True` imediatamente adjacentes)
     para diagnosticar exatamente o mecanismo de preenchimento de lacunas do fornecedor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10.0
CUT_FRAMES = 6  # +0,6 s exato a 10 Hz (frames 0..6 = 7 amostras)
MIN_SPAN_FRAMES = 7  # > 0,6 s (0,7 s)
MAX_SPAN_FRAMES = 80  # 8,0 s (mesmo teto temporal que 240 frames / 30 fps na commercial_feed)
AERIAL_Z = 2.0
GROUND_Z = 0.3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def d_inf(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    if len(t) < 4 or t[-1] == t[0]:
        return float("nan")
    w = (t - t[0]) / (t[-1] - t[0])
    dx = np.abs(x - (x[0] + w * (x[-1] - x[0]))).max()
    dy = np.abs(y - (y[0] + w * (y[-1] - y[0]))).max()
    return float(max(dx, dy))


def decimal_precision_stats(values: list[str]) -> dict:
    decs = []
    for s in values:
        if "." in s:
            frac = s.split(".", 1)[1].rstrip("0")
            decs.append(len(frac))
        else:
            decs.append(0)
    if not decs:
        return {"n_sampled": 0}
    arr = np.array(decs)
    return {
        "n_sampled": int(len(arr)),
        "max_decimals": int(arr.max()),
        "share_le_2_decimals": float((arr <= 2).mean()),
        "share_eq_2_decimals": float((arr == 2).mean()),
    }


def summarize_group(df: pd.DataFrame, group_name: str, full_col: str = "dinf_full_m", p06_col: str = "dinf_0p6_m") -> dict:
    n = len(df)
    full = df[full_col].dropna().to_numpy(float) if full_col in df else np.array([])
    p06 = df[p06_col].dropna().to_numpy(float) if p06_col in df else np.array([])
    sr = df["interior_speed_ratio"].dropna().to_numpy(float) if "interior_speed_ratio" in df else np.array([])

    def stats(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {
                "n_valid": 0,
                "share_le_1p05cm": None,
                "share_le_2p5cm": None,
                "share_le_5p0cm": None,
                "p10_m": None,
                "p50_m": None,
                "p90_m": None,
            }
        return {
            "n_valid": int(len(arr)),
            "share_le_1p05cm": float((arr <= 0.0105).mean()),
            "share_le_2p5cm": float((arr <= 0.025).mean()),
            "share_le_5p0cm": float((arr <= 0.050).mean()),
            "p10_m": float(np.quantile(arr, 0.10)),
            "p50_m": float(np.quantile(arr, 0.50)),
            "p90_m": float(np.quantile(arr, 0.90)),
        }

    return {
        "group": group_name,
        "n": int(n),
        "duration_s_median": float(df["duration_s"].median()) if n and "duration_s" in df else None,
        "disp_m_median": float(df["disp_m"].median()) if n and "disp_m" in df else None,
        "max_z_m_median": float(df["max_z_m"].median()) if n and "max_z_m" in df else None,
        "detected_share_mean": float(df["detected_share"].mean()) if n and "detected_share" in df else None,
        "valid_ball_share_mean": float(df["valid_ball_share"].mean()) if n and "valid_ball_share" in df else None,
        "interior_speed_ratio_p50": float(np.median(sr)) if len(sr) else None,
        "full": stats(full),
        "first_0p6s": stats(p06),
    }


def parse_match_tracking(path: Path, sample_x: list[str], sample_z: list[str]) -> tuple[pd.DataFrame, dict]:
    frames, periods, xs, ys, zs, dets = [], [], [], [], [], []
    dt_check = []
    prev_p, prev_f = None, None
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            fr = d.get("frame")
            per = d.get("period")
            b = d.get("ball_data") or {}
            x, y, z, det = b.get("x"), b.get("y"), b.get("z"), b.get("is_detected")
            if x is not None and len(sample_x) < 100000:
                sample_x.append(str(x))
            if z is not None and len(sample_z) < 100000:
                sample_z.append(str(z))
            if prev_p is not None and per == prev_p and per in (1, 2):
                dt_check.append(fr - prev_f)
            prev_p, prev_f = per, fr
            frames.append(fr)
            periods.append(per)
            xs.append(np.nan if x is None else float(x))
            ys.append(np.nan if y is None else float(y))
            zs.append(np.nan if z is None else float(z))
            # det: 1 = True, 0 = False, -1 = None
            dets.append(1 if det is True else (0 if det is False else -1))

    df = pd.DataFrame({
        "frame": np.array(frames, dtype=np.int64),
        "period": pd.array(periods, dtype="Int64"),
        "x": np.array(xs, dtype=np.float64),
        "y": np.array(ys, dtype=np.float64),
        "z": np.array(zs, dtype=np.float64),
        "det": np.array(dets, dtype=np.int8),
    })
    df = df.sort_values("frame").reset_index(drop=True)
    in_period = df[df["period"].isin([1, 2])]
    has_xy = in_period["x"].notna() & in_period["y"].notna()
    valid = in_period[has_xy]
    z_valid = valid[valid["z"].notna()]
    stats = {
        "n_frames_total": int(len(df)),
        "n_frames_in_period": int(len(in_period)),
        "n_frames_ball_non_null": int(len(valid)),
        "n_frames_ball_detected_true": int((valid["det"] == 1).sum()),
        "n_frames_ball_detected_false": int((valid["det"] == 0).sum()),
        "n_frames_ball_detected_none": int((valid["det"] == -1).sum()),
        "n_frames_z_lt_0p3": int((z_valid["z"] < GROUND_Z).sum()),
        "n_det_z_lt_0p3": int(((z_valid["z"] < GROUND_Z) & (z_valid["det"] == 1)).sum()),
        "n_frames_z_0p3_2": int(((z_valid["z"] >= GROUND_Z) & (z_valid["z"] < AERIAL_Z)).sum()),
        "n_det_z_0p3_2": int((((z_valid["z"] >= GROUND_Z) & (z_valid["z"] < AERIAL_Z)) & (z_valid["det"] == 1)).sum()),
        "n_frames_z_ge_2": int((z_valid["z"] >= AERIAL_Z).sum()),
        "n_det_z_ge_2": int(((z_valid["z"] >= AERIAL_Z) & (z_valid["det"] == 1)).sum()),
        "frame_step_mode_eq_1_share": float((np.array(dt_check) == 1).mean()) if dt_check else None,
    }
    return df, stats


def extract_contiguous_not_detected_runs(df: pd.DataFrame, match_id: str) -> list[dict]:
    """Extrai corridas contíguas de is_detected==False (>=7 frames, com bola não nula),
    avaliando tanto os pontos internos quanto ancorando nos frames is_detected==True adjacentes."""
    runs = []
    in_p = df[df["period"].isin([1, 2])].reset_index(drop=True)
    fr = in_p["frame"].to_numpy()
    per = in_p["period"].to_numpy()
    x = in_p["x"].to_numpy()
    y = in_p["y"].to_numpy()
    z = in_p["z"].to_numpy()
    det = in_p["det"].to_numpy()
    has_xy = np.isfinite(x) & np.isfinite(y)
    is_extrap = has_xy & (det == 0)

    n = len(in_p)
    i = 0
    while i < n:
        if not is_extrap[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_extrap[j + 1] and per[j + 1] == per[i] and fr[j + 1] == fr[j] + 1:
            j += 1
        span_frames = int(fr[j] - fr[i])
        if MIN_SPAN_FRAMES <= span_frames <= MAX_SPAN_FRAMES:
            # Anchored with adjacent detected frames if immediately contiguous
            a = i - 1 if (i > 0 and per[i - 1] == per[i] and fr[i - 1] == fr[i] - 1 and has_xy[i - 1] and det[i - 1] == 1) else i
            b = j + 1 if (j + 1 < n and per[j + 1] == per[i] and fr[j + 1] == fr[j] + 1 and has_xy[j + 1] and det[j + 1] == 1) else j
            anchored = (a == i - 1) and (b == j + 1)
            t_in = fr[i : j + 1].astype(float)
            x_in, y_in, z_in = x[i : j + 1], y[i : j + 1], z[i : j + 1]
            t_anc = fr[a : b + 1].astype(float)
            x_anc, y_anc = x[a : b + 1], y[a : b + 1]
            disp = float(np.hypot(x_in[-1] - x_in[0], y_in[-1] - y_in[0]))
            runs.append({
                "match_id": match_id,
                "start_frame": int(fr[i]),
                "end_frame": int(fr[j]),
                "duration_s": float(span_frames / FPS),
                "disp_m": disp,
                "max_z_m": float(np.nanmax(z_in)) if np.isfinite(z_in).any() else float("nan"),
                "detected_share": 0.0,
                "valid_ball_share": 1.0,
                "anchored_both_ends": bool(anchored),
                "dinf_full_m": d_inf(t_in, x_in, y_in),
                "dinf_0p6_m": d_inf(t_in[: CUT_FRAMES + 1], x_in[: CUT_FRAMES + 1], y_in[: CUT_FRAMES + 1]),
                "dinf_anchored_full_m": d_inf(t_anc, x_anc, y_anc) if anchored else float("nan"),
            })
        i = j + 1
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--tracking-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    commit_sha = subprocess.check_output(
        ["git", "-C", str(args.repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    match_dirs = sorted([d for d in (args.repo_dir / "data/matches").iterdir() if d.is_dir()])
    sample_x: list[str] = []
    sample_z: list[str] = []
    provenance = {}
    match_stats_list = []
    pass_rows = []
    gap_runs = []
    pass_drop_reasons = {
        "total_pass_pairs_same_period_no_interruption": 0,
        "span_gt_0p6s_and_le_8s": 0,
        "dropped_lt4_valid_full": 0,
        "dropped_lt4_valid_0p6": 0,
        "kept_valid": 0,
    }

    for d in match_dirs:
        mid = d.name
        tr_path = args.tracking_dir / f"{mid}_tracking_extrapolated.jsonl"
        ev_path = d / f"{mid}_dynamic_events.csv"
        mj_path = d / f"{mid}_match.json"
        mj = json.loads(mj_path.read_text(encoding="utf-8"))
        provenance[mid] = {
            "tracking_size_bytes": int(tr_path.stat().st_size),
            "tracking_sha256": sha256_file(tr_path),
            "events_sha256": sha256_file(ev_path),
            "pitch_length": mj.get("pitch_length"),
            "pitch_width": mj.get("pitch_width"),
        }

        tr, mstats = parse_match_tracking(tr_path, sample_x, sample_z)
        mstats["match_id"] = mid
        match_stats_list.append(mstats)

        # Contiguous extrapolated runs
        gap_runs.extend(extract_contiguous_not_detected_runs(tr, mid))

        # Index tracking by frame for fast slicing
        tr_idx = tr.set_index("frame")

        de = pd.read_csv(ev_path, low_memory=False)
        pp = (
            de[de["event_type"] == "player_possession"]
            .sort_values(["period", "frame_start", "frame_end"])
            .reset_index(drop=True)
        )

        for idx in range(len(pp) - 1):
            cur = pp.iloc[idx]
            nxt = pp.iloc[idx + 1]
            if cur["end_type"] != "pass":
                continue
            if cur["period"] != nxt["period"]:
                continue
            if pd.notna(cur.get("game_interruption_after")):
                continue
            pass_drop_reasons["total_pass_pairs_same_period_no_interruption"] += 1

            f0 = int(cur["frame_end"])
            f1 = int(nxt["frame_start"])
            span = f1 - f0
            if not (MIN_SPAN_FRAMES <= span <= MAX_SPAN_FRAMES):
                continue
            pass_drop_reasons["span_gt_0p6s_and_le_8s"] += 1

            seg = tr_idx.loc[f0:f1]
            valid = seg[seg["x"].notna() & seg["y"].notna()]
            if len(valid) < 4:
                pass_drop_reasons["dropped_lt4_valid_full"] += 1
                continue

            seg06 = tr_idx.loc[f0 : f0 + CUT_FRAMES]
            valid06 = seg06[seg06["x"].notna() & seg06["y"].notna()]
            if len(valid06) < 4:
                pass_drop_reasons["dropped_lt4_valid_0p6"] += 1
                continue
            pass_drop_reasons["kept_valid"] += 1

            # Sensitivity: [f0, f1 - 1]
            seg_excl = tr_idx.loc[f0 : f1 - 1]
            valid_excl = seg_excl[seg_excl["x"].notna() & seg_excl["y"].notna()]

            t_full = valid.index.to_numpy(float)
            x_full = valid["x"].to_numpy(float)
            y_full = valid["y"].to_numpy(float)
            z_full = valid["z"].to_numpy(float)
            det_full = valid["det"].to_numpy()

            t_06 = valid06.index.to_numpy(float)
            x_06 = valid06["x"].to_numpy(float)
            y_06 = valid06["y"].to_numpy(float)
            det_06 = valid06["det"].to_numpy()

            det_share_full = float((det_full == 1).mean())
            det_share_06 = float((det_06 == 1).mean())
            valid_share_full = float(len(valid) / max(len(seg), 1))

            if det_share_full == 1.0:
                det_cat = "all_detected"
            elif det_share_full == 0.0:
                det_cat = "all_not_detected"
            else:
                det_cat = "mixed_detection"

            if det_share_06 == 1.0:
                det_cat_06 = "all_detected"
            elif det_share_06 == 0.0:
                det_cat_06 = "all_not_detected"
            else:
                det_cat_06 = "mixed_detection"

            disp = float(np.hypot(x_full[-1] - x_full[0], y_full[-1] - y_full[0]))
            pass_dist = float(cur["pass_distance"]) if pd.notna(cur.get("pass_distance")) else float("nan")
            high_pass = cur.get("high_pass")
            high_pass_bool = bool(high_pass) if pd.notna(high_pass) else None

            # Post-hoc diagnostic: interior [f0+1, f1-1] & early/late speed ratio
            dinf_int_full = d_inf(t_full[1:-1], x_full[1:-1], y_full[1:-1]) if len(t_full) >= 6 else float("nan")
            seg06_int = tr_idx.loc[f0 + 1 : min(f1 - 1, f0 + 1 + CUT_FRAMES)]
            valid06_int = seg06_int[seg06_int["x"].notna() & seg06_int["y"].notna()]
            dinf_int_06 = d_inf(
                valid06_int.index.to_numpy(float),
                valid06_int["x"].to_numpy(float),
                valid06_int["y"].to_numpy(float),
            ) if len(valid06_int) >= 4 else float("nan")
            sr_val = float("nan")
            if len(t_full) >= 10:
                v_early = np.hypot(x_full[4] - x_full[1], y_full[4] - y_full[1]) / ((t_full[4] - t_full[1]) / FPS)
                v_late = np.hypot(x_full[-2] - x_full[-5], y_full[-2] - y_full[-5]) / ((t_full[-2] - t_full[-5]) / FPS)
                if v_late > 1.0:
                    sr_val = float(v_early / v_late)

            pass_rows.append({
                "match_id": mid,
                "event_id": str(cur["event_id"]),
                "period": int(cur["period"]),
                "frame_start": f0,
                "frame_end": f1,
                "span_frames": span,
                "duration_s": float(span / FPS),
                "n_valid_full": int(len(valid)),
                "n_valid_0p6": int(len(valid06)),
                "valid_ball_share": valid_share_full,
                "detected_share": det_share_full,
                "detected_share_0p6": det_share_06,
                "det_cat": det_cat,
                "det_cat_0p6": det_cat_06,
                "disp_m": disp,
                "pass_distance_ev_m": pass_dist,
                "high_pass": high_pass_bool,
                "pass_outcome": str(cur.get("pass_outcome")),
                "max_z_m": float(np.nanmax(z_full)) if np.isfinite(z_full).any() else float("nan"),
                "dinf_full_m": d_inf(t_full, x_full, y_full),
                "dinf_0p6_m": d_inf(t_06, x_06, y_06),
                "dinf_excl_end_m": d_inf(
                    valid_excl.index.to_numpy(float),
                    valid_excl["x"].to_numpy(float),
                    valid_excl["y"].to_numpy(float),
                ) if len(valid_excl) >= 4 else float("nan"),
                "dinf_int_full_m": dinf_int_full,
                "dinf_int_0p6_m": dinf_int_06,
                "interior_speed_ratio": sr_val,
            })

    passes_df = pd.DataFrame(pass_rows)
    gaps_df = pd.DataFrame(gap_runs)

    # Aggregate match-level tracking stats
    ms_df = pd.DataFrame(match_stats_list)
    tot_in_period = int(ms_df["n_frames_in_period"].sum())
    tot_non_null = int(ms_df["n_frames_ball_non_null"].sum())
    tot_det_true = int(ms_df["n_frames_ball_detected_true"].sum())
    tot_det_false = int(ms_df["n_frames_ball_detected_false"].sum())
    frame_level = {
        "n_matches": int(len(ms_df)),
        "n_frames_total": int(ms_df["n_frames_total"].sum()),
        "n_frames_in_period": tot_in_period,
        "n_frames_ball_non_null": tot_non_null,
        "share_in_period_ball_non_null": float(tot_non_null / tot_in_period),
        "share_in_period_ball_missing": float(1.0 - tot_non_null / tot_in_period),
        "share_non_null_detected_true": float(tot_det_true / tot_non_null),
        "share_non_null_detected_false": float(tot_det_false / tot_non_null),
        "share_in_period_detected_true": float(tot_det_true / tot_in_period),
        "share_in_period_detected_false": float(tot_det_false / tot_in_period),
        "detected_by_height": {
            "z<0.3": float(ms_df["n_det_z_lt_0p3"].sum() / ms_df["n_frames_z_lt_0p3"].sum()),
            "0.3<=z<2": float(ms_df["n_det_z_0p3_2"].sum() / ms_df["n_frames_z_0p3_2"].sum()),
            "z>=2": float(ms_df["n_det_z_ge_2"].sum() / ms_df["n_frames_z_ge_2"].sum()),
        },
        "n_frames_by_height": {
            "z<0.3": int(ms_df["n_frames_z_lt_0p3"].sum()),
            "0.3<=z<2": int(ms_df["n_frames_z_0p3_2"].sum()),
            "z>=2": int(ms_df["n_frames_z_ge_2"].sum()),
        },
    }

    # Build summary groups
    groups_spec = [
        ("all_passes_gt0p6s", passes_df),
        ("all_passes_all_detected", passes_df[passes_df["det_cat"] == "all_detected"]),
        ("all_passes_mixed_detection", passes_df[passes_df["det_cat"] == "mixed_detection"]),
        ("all_passes_all_not_detected", passes_df[passes_df["det_cat"] == "all_not_detected"]),
        ("all_passes_p06_all_detected", passes_df[passes_df["det_cat_0p6"] == "all_detected"]),
        ("all_passes_p06_mixed_detection", passes_df[passes_df["det_cat_0p6"] == "mixed_detection"]),
        ("all_passes_p06_all_not_detected", passes_df[passes_df["det_cat_0p6"] == "all_not_detected"]),
        ("aerial_max_z_ge_2m", passes_df[passes_df["max_z_m"] >= AERIAL_Z]),
        ("aerial_max_z_ge_2m_all_detected", passes_df[(passes_df["max_z_m"] >= AERIAL_Z) & (passes_df["det_cat"] == "all_detected")]),
        ("aerial_max_z_ge_2m_mixed", passes_df[(passes_df["max_z_m"] >= AERIAL_Z) & (passes_df["det_cat"] == "mixed_detection")]),
        ("aerial_max_z_ge_2m_all_not_detected", passes_df[(passes_df["max_z_m"] >= AERIAL_Z) & (passes_df["det_cat"] == "all_not_detected")]),
        ("high_pass_flag_true", passes_df[passes_df["high_pass"] == True]),
        ("high_pass_flag_true_all_detected", passes_df[(passes_df["high_pass"] == True) & (passes_df["det_cat"] == "all_detected")]),
        ("high_pass_flag_true_mixed", passes_df[(passes_df["high_pass"] == True) & (passes_df["det_cat"] == "mixed_detection")]),
        ("high_pass_flag_true_all_not_detected", passes_df[(passes_df["high_pass"] == True) & (passes_df["det_cat"] == "all_not_detected")]),
        ("long_pass_disp_ge_20m", passes_df[passes_df["disp_m"] >= 20.0]),
        ("ground_max_z_lt_0p3m", passes_df[passes_df["max_z_m"] < GROUND_Z]),
        ("ground_max_z_lt_0p3m_all_detected", passes_df[(passes_df["max_z_m"] < GROUND_Z) & (passes_df["det_cat"] == "all_detected")]),
        ("ground_max_z_lt_0p3m_all_not_detected", passes_df[(passes_df["max_z_m"] < GROUND_Z) & (passes_df["det_cat"] == "all_not_detected")]),
        # Sensitivity: [f0, f1-1]
        ("sensitivity_excl_end_all_passes", passes_df),
        ("sensitivity_excl_end_aerial_z_ge_2m", passes_df[passes_df["max_z_m"] >= AERIAL_Z]),
        # Post-hoc diagnostic: interior [f0+1, f1-1]
        ("posthoc_interior_all_passes", passes_df),
        ("posthoc_interior_aerial_z_ge_2m", passes_df[passes_df["max_z_m"] >= AERIAL_Z]),
    ]

    summary_rows = []
    for name, g in groups_spec:
        if name.startswith("sensitivity_excl_end_"):
            summary_rows.append(summarize_group(g, name, full_col="dinf_excl_end_m", p06_col="dinf_0p6_m"))
        elif name.startswith("posthoc_interior_"):
            summary_rows.append(summarize_group(g, name, full_col="dinf_int_full_m", p06_col="dinf_int_0p6_m"))
        else:
            summary_rows.append(summarize_group(g, name))

    # Contiguous not_detected runs
    if len(gaps_df):
        summary_rows.append(summarize_group(gaps_df, "contiguous_not_detected_runs_gt0p6s_all"))
        summary_rows.append(summarize_group(gaps_df[gaps_df["disp_m"] >= 5.0], "contiguous_not_detected_runs_gt0p6s_moving5m"))
        summary_rows.append(summarize_group(gaps_df[gaps_df["max_z_m"] >= AERIAL_Z], "contiguous_not_detected_runs_gt0p6s_z_ge_2m"))
        anc = gaps_df[gaps_df["anchored_both_ends"]]
        summary_rows.append(summarize_group(anc, "contiguous_not_detected_runs_anchored_full", full_col="dinf_anchored_full_m", p06_col="dinf_0p6_m"))
        summary_rows.append(summarize_group(anc[anc["disp_m"] >= 5.0], "contiguous_not_detected_runs_anchored_moving5m", full_col="dinf_anchored_full_m", p06_col="dinf_0p6_m"))

    flat_rows = []
    for r in summary_rows:
        flat_rows.append({
            "group": r["group"],
            "n": r["n"],
            "duration_s_median": r["duration_s_median"],
            "disp_m_median": r["disp_m_median"],
            "max_z_m_median": r["max_z_m_median"],
            "detected_share_mean": r["detected_share_mean"],
            "valid_ball_share_mean": r["valid_ball_share_mean"],
            "interior_speed_ratio_p50": r["interior_speed_ratio_p50"],
            "full_le_1p05cm": r["full"]["share_le_1p05cm"],
            "full_le_2p5cm": r["full"]["share_le_2p5cm"],
            "full_le_5p0cm": r["full"]["share_le_5p0cm"],
            "full_dinf_p10_m": r["full"]["p10_m"],
            "full_dinf_p50_m": r["full"]["p50_m"],
            "full_dinf_p90_m": r["full"]["p90_m"],
            "p06_le_1p05cm": r["first_0p6s"]["share_le_1p05cm"],
            "p06_le_2p5cm": r["first_0p6s"]["share_le_2p5cm"],
            "p06_le_5p0cm": r["first_0p6s"]["share_le_5p0cm"],
            "p06_dinf_p10_m": r["first_0p6s"]["p10_m"],
            "p06_dinf_p50_m": r["first_0p6s"]["p50_m"],
            "p06_dinf_p90_m": r["first_0p6s"]["p90_m"],
        })

    pd.DataFrame(flat_rows).to_csv(args.out_dir / "skillcorner_summary.csv", index=False)
    payload = {
        "feed": "SkillCorner_OpenData_20matches",
        "repo_url": "https://github.com/SkillCorner/opendata",
        "commit_sha": commit_sha,
        "fps": FPS,
        "cut_frames_0p6s": CUT_FRAMES,
        "coordinate_precision": {
            "x": decimal_precision_stats(sample_x),
            "z": decimal_precision_stats(sample_z),
        },
        "frame_level": frame_level,
        "pass_selection_counts": pass_drop_reasons,
        "provenance": provenance,
        "groups": summary_rows,
    }
    (args.out_dir / "skillcorner_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print("FRAME LEVEL:", json.dumps(frame_level, indent=2))
    print("PASS COUNTS:", json.dumps(pass_drop_reasons, indent=2))
    print(pd.DataFrame(flat_rows)[["group", "n", "detected_share_mean", "full_le_1p05cm", "full_dinf_p50_m", "p06_le_1p05cm", "p06_dinf_p50_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
