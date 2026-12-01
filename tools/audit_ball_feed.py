#!/usr/bin/env python3
"""Audit soccer tracking ball feeds for constant-velocity linear interpolation.

Detects whether post-strike ball trajectories in a tracking feed are physically
measured (exhibiting aerodynamic drag and curvature) or reconstructed by
piecewise constant-velocity linear interpolation between events/endpoints.

Supported input formats (--format):
  - generic     : CSV or Parquet table with configurable segment/time/x/y/(z)/(detected) columns.
  - dfl         : Derived DFL / TRACAB Gen5 .npz (+ optional .json) match files (25 Hz).
  - skillcorner : SkillCorner Open Data tracking JSONL + dynamic_events CSV (10 Hz).
  - metrica     : Metrica Sports Open Data RawTrackingData CSV + RawEventsData CSV (25 Hz),
                  or Sample_Game_3 tracking.txt + events.json.

Outputs (written to --out-dir):
  - summary.json : Aggregate distribution, threshold shares, speed ratio, and diagnostic flags.
  - segments.csv : Per-segment geometric and kinematic metrics.
  - Optional --plot PATH : Log-scale empirical CDF of d_inf (full, interior, prefix).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# Reference tolerances from the frozen multi-feed audit protocol (in meters)
TOLERANCES_M = (0.0105, 0.025, 0.050)
DEFAULT_MIN_DURATION_S = 0.6
DEFAULT_MAX_DURATION_S = 8.0
DEFAULT_PREFIX_S = 0.6
MIN_VALID_SAMPLES = 4


def compute_d_inf(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Maximum coordinate-wise deviation from the constant-velocity chord (meters).

    d_inf = max_t max(|x(t) - x_hat(t)|, |y(t) - y_hat(t)|)
    where x_hat(t) = x(t0) + ((t - t0) / (t1 - t0)) * (x(t1) - x(t0)).
    """
    if len(t) < MIN_VALID_SAMPLES:
        return float("nan")
    dt = float(t[-1] - t[0])
    if not math.isfinite(dt) or dt <= 0.0:
        return float("nan")
    w = (t - t[0]) / dt
    dx = np.abs(x - (x[0] + w * (x[-1] - x[0]))).max()
    dy = np.abs(y - (y[0] + w * (y[-1] - y[0]))).max()
    return float(max(dx, dy))


def compute_interior_speed_ratio(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    window_s: float = 0.2,
    min_late_speed_mps: float = 1.0,
) -> float:
    """Ratio of early to late horizontal speed strictly inside [t0+1, t1-1].

    Physical trajectories decelerate under aerodynamic drag (ratio > 1.0,
    typically 1.2-1.8 for aerial kicks/passes), whereas constant-velocity
    linear interpolation yields ratio ~= 1.0.
    """
    if len(t) < 6:
        return float("nan")
    ti, xi, yi = t[1:-1], x[1:-1], y[1:-1]
    m = len(ti)
    if m < 4 or (ti[-1] - ti[0]) <= 0.0:
        return float("nan")

    # Select an early sub-window starting at ti[0] spanning >= window_s (or first third)
    target_early = ti[0] + window_s - 1e-9
    early_candidates = np.flatnonzero(ti >= target_early)
    if len(early_candidates) > 0 and early_candidates[0] < m - 1:
        k_early = int(early_candidates[0])
    else:
        k_early = max(1, m // 3)

    # Select a late sub-window ending at ti[-1] spanning >= window_s (or last third)
    target_late = ti[-1] - window_s + 1e-9
    late_candidates = np.flatnonzero(ti <= target_late)
    if len(late_candidates) > 0 and late_candidates[-1] > 0:
        k_late = int(late_candidates[-1])
    else:
        k_late = min(m - 2, m - 1 - max(1, m // 3))

    # Avoid degenerate overlapping windows on very short segments
    if k_early >= m - 1 or k_late <= 0:
        return float("nan")
    if k_early > k_late:
        half = max(1, (m - 1) // 2)
        k_early = half
        k_late = m - 1 - half
        if k_early <= 0 or k_late >= m - 1:
            return float("nan")

    dt_early = float(ti[k_early] - ti[0])
    dt_late = float(ti[-1] - ti[k_late])
    if dt_early <= 0.0 or dt_late <= 0.0:
        return float("nan")

    v_early = float(math.hypot(xi[k_early] - xi[0], yi[k_early] - yi[0]) / dt_early)
    v_late = float(math.hypot(xi[-1] - xi[k_late], yi[-1] - yi[k_late]) / dt_late)
    if not (math.isfinite(v_early) and math.isfinite(v_late)) or v_late <= min_late_speed_mps:
        return float("nan")
    return float(v_early / v_late)


def evaluate_segment(
    segment_id: str,
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray | None = None,
    detected: np.ndarray | None = None,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    prefix_s: float = DEFAULT_PREFIX_S,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute linearity and kinematic audit metrics for one trajectory segment."""
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(t) < MIN_VALID_SAMPLES:
        return None

    # Sort by time if needed
    if np.any(np.diff(t) < 0):
        order = np.argsort(t, kind="mergesort")
        t, x, y = t[order], x[order], y[order]
        if z is not None:
            z = np.asarray(z, dtype=np.float64)[order]
        if detected is not None:
            detected = np.asarray(detected)[order]

    valid_mask = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    n_total = len(t)
    n_valid = int(valid_mask.sum())
    if n_valid < MIN_VALID_SAMPLES:
        return None

    tv, xv, yv = t[valid_mask], x[valid_mask], y[valid_mask]
    duration_s = float(tv[-1] - tv[0])
    if duration_s < min_duration_s - 1e-9 or duration_s > max_duration_s + 1e-9:
        return None

    # Full window [t0, t1]
    dinf_full = compute_d_inf(tv, xv, yv)

    # Interior window [t0+1, t1-1] (removes 1 sample from start and end to catch 1-frame offsets)
    if len(tv) >= MIN_VALID_SAMPLES + 2:
        dinf_interior = compute_d_inf(tv[1:-1], xv[1:-1], yv[1:-1])
    else:
        dinf_interior = float("nan")

    # Prefix window [t0, t0 + prefix_s]
    pref_mask = tv <= (tv[0] + prefix_s + 1e-9)
    n_prefix = int(pref_mask.sum())
    if n_prefix >= MIN_VALID_SAMPLES:
        dinf_prefix = compute_d_inf(tv[pref_mask], xv[pref_mask], yv[pref_mask])
    else:
        dinf_prefix = float("nan")

    # Interior prefix [t0+1, min(t1-1, t0+1 + prefix_s)]
    if len(tv) >= MIN_VALID_SAMPLES + 2:
        ti, xi, yi = tv[1:-1], xv[1:-1], yv[1:-1]
        ipref_mask = ti <= (ti[0] + prefix_s + 1e-9)
        dinf_interior_prefix = (
            compute_d_inf(ti[ipref_mask], xi[ipref_mask], yi[ipref_mask])
            if int(ipref_mask.sum()) >= MIN_VALID_SAMPLES
            else float("nan")
        )
    else:
        dinf_interior_prefix = float("nan")

    speed_ratio = compute_interior_speed_ratio(tv, xv, yv)
    disp_m = float(math.hypot(xv[-1] - xv[0], yv[-1] - yv[0]))

    max_z_m = float("nan")
    if z is not None:
        zv = np.asarray(z, dtype=np.float64)[valid_mask]
        finite_z = zv[np.isfinite(zv)]
        if len(finite_z) > 0:
            max_z_m = float(finite_z.max())

    detected_share = float("nan")
    detection_stratum = "unknown"
    if detected is not None:
        det_arr = np.asarray(detected)[valid_mask]
        det_bool = _coerce_detected(det_arr)
        valid_det = det_bool >= 0
        if valid_det.any():
            detected_share = float((det_bool[valid_det] == 1).mean())
            if detected_share == 1.0:
                detection_stratum = "all_detected"
            elif detected_share == 0.0:
                detection_stratum = "all_not_detected"
            else:
                detection_stratum = "mixed_detection"

    row: dict[str, Any] = {
        "segment_id": str(segment_id),
        "t0_s": float(tv[0]),
        "t1_s": float(tv[-1]),
        "duration_s": duration_s,
        "n_samples_total": int(n_total),
        "n_samples_valid": n_valid,
        "n_samples_prefix": n_prefix,
        "valid_share": float(n_valid / max(n_total, 1)),
        "disp_m": disp_m,
        "max_z_m": max_z_m,
        "detected_share": detected_share,
        "detection_stratum": detection_stratum,
        "dinf_full_m": dinf_full,
        "dinf_interior_m": dinf_interior,
        "dinf_prefix_m": dinf_prefix,
        "dinf_interior_prefix_m": dinf_interior_prefix,
        "interior_speed_ratio": speed_ratio,
    }
    if extra:
        row.update(extra)
    return row


def _coerce_detected(arr: np.ndarray) -> np.ndarray:
    """Map booleans/ints/strings to {1: detected, 0: not detected, -1: missing}."""
    out = np.full(len(arr), -1, dtype=np.int8)
    for i, val in enumerate(arr):
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        if isinstance(val, (bool, np.bool_)):
            out[i] = 1 if bool(val) else 0
        elif isinstance(val, (int, np.integer, float, np.floating)):
            out[i] = 1 if float(val) != 0.0 else 0
        else:
            s = str(val).strip().lower()
            if s in ("true", "1", "yes", "visible", "detected"):
                out[i] = 1
            elif s in ("false", "0", "no", "estimated", "extrapolated", "not_detected"):
                out[i] = 0
    return out


def _window_stats(values: np.ndarray) -> dict[str, Any]:
    arr = values[np.isfinite(values)]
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


def summarize_segments(df: pd.DataFrame, group_name: str = "all") -> dict[str, Any]:
    n = int(len(df))
    if n == 0:
        return {
            "group": group_name,
            "n_segments": 0,
            "duration_s_median": None,
            "disp_m_median": None,
            "interior_speed_ratio": {"n_valid": 0, "p10": None, "p50": None, "p90": None},
            "full": _window_stats(np.array([], dtype=float)),
            "interior": _window_stats(np.array([], dtype=float)),
            "prefix": _window_stats(np.array([], dtype=float)),
            "interior_prefix": _window_stats(np.array([], dtype=float)),
        }

    sr = df["interior_speed_ratio"].to_numpy(dtype=float)
    sr_v = sr[np.isfinite(sr)]
    sr_stats = (
        {
            "n_valid": int(len(sr_v)),
            "p10": float(np.quantile(sr_v, 0.10)),
            "p50": float(np.quantile(sr_v, 0.50)),
            "p90": float(np.quantile(sr_v, 0.90)),
        }
        if len(sr_v) > 0
        else {"n_valid": 0, "p10": None, "p50": None, "p90": None}
    )

    return {
        "group": group_name,
        "n_segments": n,
        "duration_s_median": float(df["duration_s"].median()),
        "disp_m_median": float(df["disp_m"].median()),
        "detected_share_mean": (
            float(df["detected_share"].dropna().mean())
            if df["detected_share"].notna().any()
            else None
        ),
        "interior_speed_ratio": sr_stats,
        "full": _window_stats(df["dinf_full_m"].to_numpy(dtype=float)),
        "interior": _window_stats(df["dinf_interior_m"].to_numpy(dtype=float)),
        "prefix": _window_stats(df["dinf_prefix_m"].to_numpy(dtype=float)),
        "interior_prefix": _window_stats(df["dinf_interior_prefix_m"].to_numpy(dtype=float)),
    }


def diagnose_summary(overall: dict[str, Any]) -> dict[str, Any]:
    """Produce transparent heuristic diagnostic flags from summary statistics."""
    full_105 = overall["full"]["share_le_1p05cm"] or 0.0
    full_25 = overall["full"]["share_le_2p5cm"] or 0.0
    int_105 = overall["interior"]["share_le_1p05cm"] or 0.0
    int_25 = overall["interior"]["share_le_2p5cm"] or 0.0
    pref_105 = overall["prefix"]["share_le_1p05cm"] or 0.0
    sr_p50 = overall["interior_speed_ratio"]["p50"]

    full_linear_flag = (full_105 >= 0.50) or (full_25 >= 0.50) or (pref_105 >= 0.50)
    interior_linear_flag = (int_105 >= 0.50) or (int_25 >= 0.50)
    boundary_offset_flag = (not full_linear_flag) and interior_linear_flag
    drag_absent_flag = (sr_p50 is not None) and (0.95 <= sr_p50 <= 1.05)

    if full_linear_flag:
        classification = "exact_linear_interpolation_detected"
    elif boundary_offset_flag:
        classification = "exact_linear_interpolation_with_boundary_offset"
    elif (overall["full"]["p50_m"] is not None) and (overall["full"]["p50_m"] > 0.05):
        classification = "nonlinear_physical_or_smoothed_trajectory"
    else:
        classification = "inconclusive"

    return {
        "classification": classification,
        "full_or_prefix_linear_flag": bool(full_linear_flag),
        "interior_linear_flag": bool(interior_linear_flag),
        "boundary_offset_flag": bool(boundary_offset_flag),
        "drag_absent_flag": bool(drag_absent_flag),
    }


# ---------------------------------------------------------------------------
# Format loaders
# ---------------------------------------------------------------------------


def load_generic_segments(
    path: Path,
    segment_col: str,
    time_col: str,
    x_col: str,
    y_col: str,
    z_col: str | None,
    detected_col: str | None,
    fps: float | None,
    min_duration_s: float,
    max_duration_s: float,
    prefix_s: float,
) -> list[dict[str, Any]]:
    if path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    for col in (segment_col, time_col, x_col, y_col):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in {path.name}; available: {list(df.columns)}")

    if z_col is None and "z" in df.columns:
        z_col = "z"

    rows: list[dict[str, Any]] = []
    for seg_id, g in df.groupby(segment_col, sort=False):
        t = g[time_col].to_numpy(dtype=np.float64)
        if fps is not None and fps > 0:
            t = t / float(fps)
        x = g[x_col].to_numpy(dtype=np.float64)
        y = g[y_col].to_numpy(dtype=np.float64)
        z = g[z_col].to_numpy(dtype=np.float64) if (z_col and z_col in g.columns) else None
        det = g[detected_col].to_numpy() if (detected_col and detected_col in g.columns) else None
        rec = evaluate_segment(
            segment_id=str(seg_id),
            t=t,
            x=x,
            y=y,
            z=z,
            detected=det,
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
            prefix_s=prefix_s,
        )
        if rec is not None:
            rows.append(rec)
    return rows


def _detect_dfl_contacts(
    p: np.ndarray,
    status: np.ndarray,
    players: np.ndarray,
    fps: float = 25.0,
    dv_min: float = 3.0,
    player_radius: float = 2.0,
    z_max_contact: float = 3.0,
    nms_frames: int = 3,
) -> np.ndarray:
    """Detect ball-player contact frames following the frozen DFL protocol."""
    n = len(p)
    if n < 5:
        return np.array([], dtype=int)
    vf = np.full((n, 2), np.nan)
    vb = np.full((n, 2), np.nan)
    step = (p[2:, :2] - p[:-2, :2]) * (fps / 2.0)
    vf[:-2], vb[2:] = step, step
    dv = np.linalg.norm(vf - vb, axis=1)
    dv[~np.isfinite(dv)] = 0.0

    diff = players - p[:, None, :2]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    dist_f = np.where(np.isnan(dist), np.inf, dist)
    near = dist_f.min(axis=1)

    active = status == 1
    cand = np.flatnonzero((dv >= dv_min) & (near <= player_radius) & (p[:, 2] <= z_max_contact) & active)
    if len(cand) == 0:
        return np.array([], dtype=int)
    contacts = [
        int(i)
        for i in cand
        if dv[i] == dv[max(0, i - nms_frames) : i + nms_frames + 1].max()
    ]
    return np.array(contacts, dtype=int)


def load_dfl_segments(
    path: Path,
    fps: float,
    min_duration_s: float,
    max_duration_s: float,
    prefix_s: float,
    max_frames: int | None = None,
    min_max_z: float | None = None,
) -> list[dict[str, Any]]:
    npz_files = [path] if path.is_file() else sorted(path.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found at {path}")

    rows: list[dict[str, Any]] = []
    for npz_path in npz_files:
        match_id = npz_path.stem
        json_path = npz_path.with_suffix(".json")
        if json_path.exists():
            info = json.loads(json_path.read_text(encoding="utf-8"))
            match_id = str(info.get("match", match_id))

        with np.load(npz_path) as data:
            sections = [
                sec
                for sec in ("firstHalf", "secondHalf")
                if f"{sec}_ball" in data.files and f"{sec}_ball_status" in data.files
            ]
            for sec in sections:
                p = data[f"{sec}_ball"]
                status = data[f"{sec}_ball_status"]
                players = data[f"{sec}_players"]
                if max_frames is not None and max_frames > 0:
                    p = p[:max_frames]
                    status = status[:max_frames]
                    players = players[:max_frames]

                contacts = _detect_dfl_contacts(p, status, players, fps=fps)
                active = status == 1
                for idx, (a, b) in enumerate(zip(contacts[:-1], contacts[1:])):
                    if active[a : b + 1].all():
                        e, kind = int(b), "touch"
                    else:
                        off = np.flatnonzero(~active[a : b + 1])
                        e, kind = int(a + off[0] - 1), "out"
                    if e - a < MIN_VALID_SAMPLES - 1:
                        continue
                    seg_p = p[a : e + 1]
                    if min_max_z is not None and float(np.nanmax(seg_p[:, 2])) < min_max_z:
                        continue
                    t = np.arange(a, e + 1, dtype=np.float64) / float(fps)
                    rec = evaluate_segment(
                        segment_id=f"{match_id}:{sec}:{a}-{e}",
                        t=t,
                        x=seg_p[:, 0],
                        y=seg_p[:, 1],
                        z=seg_p[:, 2],
                        detected=np.ones(len(t), dtype=np.int8),
                        min_duration_s=min_duration_s,
                        max_duration_s=max_duration_s,
                        prefix_s=prefix_s,
                        extra={"match_id": match_id, "section": sec, "end_kind": kind},
                    )
                    if rec is not None:
                        rows.append(rec)
    return rows


def _parse_skillcorner_tracking(path: Path) -> pd.DataFrame:
    frames, periods, xs, ys, zs, dets = [], [], [], [], [], []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            fr = d.get("frame")
            if fr is None:
                continue
            per = d.get("period")
            b = d.get("ball_data") or {}
            x, y, z, det = b.get("x"), b.get("y"), b.get("z"), b.get("is_detected")
            frames.append(int(fr))
            periods.append(-1 if per is None else int(per))
            xs.append(np.nan if x is None else float(x))
            ys.append(np.nan if y is None else float(y))
            zs.append(np.nan if z is None else float(z))
            dets.append(1 if det is True else (0 if det is False else -1))
    return (
        pd.DataFrame(
            {
                "frame": np.array(frames, dtype=np.int64),
                "period": np.array(periods, dtype=np.int64),
                "x": np.array(xs, dtype=np.float64),
                "y": np.array(ys, dtype=np.float64),
                "z": np.array(zs, dtype=np.float64),
                "det": np.array(dets, dtype=np.int8),
            }
        )
        .sort_values("frame")
        .reset_index(drop=True)
    )


def load_skillcorner_segments(
    tracking_path: Path,
    events_path: Path,
    fps: float,
    min_duration_s: float,
    max_duration_s: float,
    prefix_s: float,
) -> list[dict[str, Any]]:
    tr = _parse_skillcorner_tracking(tracking_path)
    tr_idx = tr.set_index("frame")
    de = pd.read_csv(events_path, low_memory=False)

    pp = (
        de[de["event_type"] == "player_possession"]
        .sort_values(["period", "frame_start", "frame_end"])
        .reset_index(drop=True)
    )
    rows: list[dict[str, Any]] = []
    match_id = tracking_path.stem.replace("_tracking_extrapolated", "")
    for idx in range(len(pp) - 1):
        cur = pp.iloc[idx]
        nxt = pp.iloc[idx + 1]
        if cur.get("end_type") != "pass":
            continue
        if cur["period"] != nxt["period"]:
            continue
        if "game_interruption_after" in pp.columns and pd.notna(cur["game_interruption_after"]):
            continue
        f0 = int(cur["frame_end"])
        f1 = int(nxt["frame_start"])
        if f1 <= f0:
            continue
        seg = tr_idx.loc[f0:f1]
        if len(seg) < MIN_VALID_SAMPLES:
            continue
        rec = evaluate_segment(
            segment_id=f"{match_id}:{cur.get('event_id', idx)}",
            t=seg.index.to_numpy(dtype=np.float64) / float(fps),
            x=seg["x"].to_numpy(dtype=np.float64),
            y=seg["y"].to_numpy(dtype=np.float64),
            z=seg["z"].to_numpy(dtype=np.float64),
            detected=seg["det"].to_numpy(dtype=np.int8),
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
            prefix_s=prefix_s,
            extra={
                "match_id": match_id,
                "period": int(cur["period"]),
                "high_pass": bool(cur["high_pass"]) if ("high_pass" in pp.columns and pd.notna(cur["high_pass"])) else None,
            },
        )
        if rec is not None:
            rows.append(rec)
    return rows


def _parse_metrica_tracking_csv(path: Path, pitch_length: float, pitch_width: float) -> pd.DataFrame:
    frames, periods, xs, ys = [], [], [], []
    with path.open("r", encoding="utf-8") as fh:
        # Skip Metrica's 3-row header (Team, Player, Column names)
        for _ in range(3):
            next(fh, None)
        for line in fh:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) < 5:
                continue
            periods.append(int(parts[0]))
            frames.append(int(parts[1]))
            bx, by = parts[-2].strip(), parts[-1].strip()
            try:
                xv, yv = float(bx), float(by)
            except ValueError:
                xv, yv = np.nan, np.nan
            xs.append(xv * pitch_length)
            ys.append(yv * pitch_width)
    return (
        pd.DataFrame(
            {
                "frame": np.array(frames, dtype=np.int64),
                "period": np.array(periods, dtype=np.int64),
                "x_m": np.array(xs, dtype=np.float64),
                "y_m": np.array(ys, dtype=np.float64),
            }
        )
        .sort_values("frame")
        .reset_index(drop=True)
    )


def _parse_metrica_tracking_txt(path: Path, pitch_length: float, pitch_width: float) -> pd.DataFrame:
    frames, xs, ys = [], [], []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(":")
            fr = int(parts[0])
            bx, by = parts[-1].split(",")
            try:
                xv, yv = float(bx), float(by)
            except ValueError:
                xv, yv = np.nan, np.nan
            frames.append(fr)
            xs.append(xv * pitch_length)
            ys.append(yv * pitch_width)
    return (
        pd.DataFrame(
            {
                "frame": np.array(frames, dtype=np.int64),
                "period": np.ones(len(frames), dtype=np.int64),
                "x_m": np.array(xs, dtype=np.float64),
                "y_m": np.array(ys, dtype=np.float64),
            }
        )
        .sort_values("frame")
        .reset_index(drop=True)
    )


def load_metrica_segments(
    tracking_path: Path,
    events_path: Path,
    fps: float,
    pitch_length: float,
    pitch_width: float,
    min_duration_s: float,
    max_duration_s: float,
    prefix_s: float,
) -> list[dict[str, Any]]:
    if tracking_path.suffix.lower() == ".txt":
        tr = _parse_metrica_tracking_txt(tracking_path, pitch_length, pitch_width)
    else:
        tr = _parse_metrica_tracking_csv(tracking_path, pitch_length, pitch_width)
    tr_idx = tr.set_index("frame")

    passes: list[tuple[int, int, int, str]] = []
    if events_path.suffix.lower() == ".json":
        ev_json = json.loads(events_path.read_text(encoding="utf-8"))
        for e in ev_json.get("data", []):
            if (e.get("type") or {}).get("name") != "PASS":
                continue
            st, en = e.get("start") or {}, e.get("end") or {}
            if st.get("frame") is None or en.get("frame") is None:
                continue
            sub = e.get("subtypes")
            if isinstance(sub, list):
                sub_str = "|".join(s.get("name", "") for s in sub if isinstance(s, dict))
            elif isinstance(sub, dict):
                sub_str = str(sub.get("name", ""))
            else:
                sub_str = ""
            passes.append((int(e.get("period", 1)), int(st["frame"]), int(en["frame"]), sub_str))
    else:
        ev = pd.read_csv(events_path)
        ev_pass = ev[ev["Type"] == "PASS"]
        for _, row in ev_pass.iterrows():
            passes.append(
                (
                    int(row["Period"]),
                    int(row["Start Frame"]),
                    int(row["End Frame"]),
                    "" if pd.isna(row.get("Subtype", "")) else str(row.get("Subtype", "")),
                )
            )

    rows: list[dict[str, Any]] = []
    game_name = tracking_path.stem
    for idx, (period, f0, f1, subtype) in enumerate(passes):
        if f1 <= f0:
            continue
        seg = tr_idx.loc[f0:f1]
        if len(seg) < MIN_VALID_SAMPLES:
            continue
        rec = evaluate_segment(
            segment_id=f"{game_name}:pass_{idx}:{f0}-{f1}",
            t=seg.index.to_numpy(dtype=np.float64) / float(fps),
            x=seg["x_m"].to_numpy(dtype=np.float64),
            y=seg["y_m"].to_numpy(dtype=np.float64),
            z=None,
            detected=None,
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
            prefix_s=prefix_s,
            extra={"game": game_name, "period": period, "subtype": subtype},
        )
        if rec is not None:
            rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def save_cdf_plot(df: pd.DataFrame, plot_path: Path, title: str | None = None) -> None:
    """Save a publication-ready log-scale empirical CDF plot of d_inf."""
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = str(plot_path.parent / ".mplconfig")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    series = [
        ("dinf_full_m", "Full segment [t0, t1]", "#1f77b4", "-"),
        ("dinf_interior_m", "Interior [t0+1, t1-1]", "#d62728", "--"),
        ("dinf_prefix_m", "Early prefix [t0, t0+0.6 s]", "#2ca02c", "-."),
    ]
    floor_m = 1e-4  # 0.1 mm floor for log axis display of exact zeros
    plotted = False
    for col, label, color, ls in series:
        if col not in df.columns:
            continue
        vals = df[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        xs = np.sort(np.maximum(vals, floor_m))
        ys = np.arange(1, len(xs) + 1) / float(len(xs))
        ax.plot(xs, ys, label=f"{label} (n={len(xs)})", color=color, linestyle=ls, linewidth=2.0)
        plotted = True

    for tol, lbl, col in (
        (0.0105, "1.05 cm", "#444444"),
        (0.025, "2.5 cm", "#777777"),
        (0.050, "5.0 cm", "#aaaaaa"),
    ):
        ax.axvline(tol, color=col, linestyle=":", linewidth=1.2)
        ax.text(tol * 1.08, 0.04, lbl, rotation=90, va="bottom", ha="left", fontsize=8, color=col)

    ax.set_xscale("log")
    ax.set_xlim(floor_m, 30.0)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel(r"Max chord deviation $d_\infty$ (meters, log scale)")
    ax.set_ylabel("Empirical CDF (share of segments)")
    ax.set_title(title or "Ball Trajectory Constant-Velocity Linearity Audit")
    ax.grid(True, which="both", alpha=0.25)
    if plotted:
        ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audit soccer tracking ball trajectories for constant-velocity linear interpolation."
    )
    p.add_argument(
        "--format",
        required=True,
        choices=("generic", "dfl", "skillcorner", "metrica"),
        help="Input feed format.",
    )
    p.add_argument("--input", type=Path, help="Input file (generic CSV/Parquet) or file/dir (dfl).")
    p.add_argument("--tracking", type=Path, help="Tracking file (skillcorner JSONL or metrica CSV/TXT).")
    p.add_argument("--events", type=Path, help="Events file (skillcorner dynamic_events CSV or metrica events CSV/JSON).")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for summary.json and segments.csv.")
    p.add_argument("--plot", type=Path, default=None, help="Optional output path for log-scale CDF PNG.")

    # Generic column mapping
    p.add_argument("--segment-col", default="segment_id", help="Segment identifier column (generic format).")
    p.add_argument("--time-col", default="time_s", help="Timestamp or frame column (generic format).")
    p.add_argument("--x-col", default="x", help="Ball x-coordinate column in meters (generic format).")
    p.add_argument("--y-col", default="y", help="Ball y-coordinate column in meters (generic format).")
    p.add_argument("--z-col", default=None, help="Optional ball z-coordinate column in meters (generic format).")
    p.add_argument("--detected-col", default=None, help="Optional detection flag column (generic format).")

    # Feed / window parameters
    p.add_argument("--fps", type=float, default=None, help="Sampling rate in Hz (defaults: dfl=25, skillcorner=10, metrica=25; generic=None meaning time-col is already seconds).")
    p.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION_S, help="Minimum segment duration in seconds (default: 0.6).")
    p.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION_S, help="Maximum segment duration in seconds (default: 8.0).")
    p.add_argument("--prefix-duration", type=float, default=DEFAULT_PREFIX_S, help="Prefix window duration in seconds (default: 0.6).")
    p.add_argument("--pitch-length", type=float, default=105.0, help="Pitch length in meters for Metrica normalized coordinates (default: 105.0).")
    p.add_argument("--pitch-width", type=float, default=68.0, help="Pitch width in meters for Metrica normalized coordinates (default: 68.0).")
    p.add_argument("--max-frames", type=int, default=None, help="Optional max frames per half for quick DFL slice audits.")
    p.add_argument("--min-max-z", type=float, default=None, help="Optional minimum peak ball height (meters) filter.")
    return p


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    fmt = args.format
    if fmt == "generic":
        if args.input is None:
            raise ValueError("--input is required for --format generic")
        rows = load_generic_segments(
            path=args.input,
            segment_col=args.segment_col,
            time_col=args.time_col,
            x_col=args.x_col,
            y_col=args.y_col,
            z_col=args.z_col,
            detected_col=args.detected_col,
            fps=args.fps,
            min_duration_s=args.min_duration,
            max_duration_s=args.max_duration,
            prefix_s=args.prefix_duration,
        )
    elif fmt == "dfl":
        target = args.input or args.tracking
        if target is None:
            raise ValueError("--input (file or directory of .npz) is required for --format dfl")
        rows = load_dfl_segments(
            path=target,
            fps=args.fps if args.fps is not None else 25.0,
            min_duration_s=args.min_duration,
            max_duration_s=args.max_duration,
            prefix_s=args.prefix_duration,
            max_frames=args.max_frames,
            min_max_z=args.min_max_z,
        )
    elif fmt == "skillcorner":
        if args.tracking is None or args.events is None:
            raise ValueError("--tracking and --events are required for --format skillcorner")
        rows = load_skillcorner_segments(
            tracking_path=args.tracking,
            events_path=args.events,
            fps=args.fps if args.fps is not None else 10.0,
            min_duration_s=args.min_duration,
            max_duration_s=args.max_duration,
            prefix_s=args.prefix_duration,
        )
    elif fmt == "metrica":
        if args.tracking is None or args.events is None:
            raise ValueError("--tracking and --events are required for --format metrica")
        rows = load_metrica_segments(
            tracking_path=args.tracking,
            events_path=args.events,
            fps=args.fps if args.fps is not None else 25.0,
            pitch_length=args.pitch_length,
            pitch_width=args.pitch_width,
            min_duration_s=args.min_duration,
            max_duration_s=args.max_duration,
            prefix_s=args.prefix_duration,
        )
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    df = pd.DataFrame(rows)
    if args.min_max_z is not None and len(df) > 0 and "max_z_m" in df.columns:
        df = df[df["max_z_m"] >= args.min_max_z].reset_index(drop=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seg_csv = args.out_dir / "segments.csv"
    df.to_csv(seg_csv, index=False)

    overall = summarize_segments(df, "all")
    strata: dict[str, Any] = {}
    if len(df) > 0 and "detection_stratum" in df.columns:
        for stratum in ("all_detected", "mixed_detection", "all_not_detected"):
            sub = df[df["detection_stratum"] == stratum]
            if len(sub) > 0:
                strata[stratum] = summarize_segments(sub, stratum)
    if len(df) > 0 and "max_z_m" in df.columns and df["max_z_m"].notna().any():
        aerial = df[df["max_z_m"] >= 2.0]
        if len(aerial) > 0:
            strata["aerial_max_z_ge_2m"] = summarize_segments(aerial, "aerial_max_z_ge_2m")
        ground = df[df["max_z_m"] < 0.3]
        if len(ground) > 0:
            strata["ground_max_z_lt_0p3m"] = summarize_segments(ground, "ground_max_z_lt_0p3m")
    if len(df) > 0:
        long_pass = df[df["disp_m"] >= 20.0]
        if len(long_pass) > 0:
            strata["long_disp_ge_20m"] = summarize_segments(long_pass, "long_disp_ge_20m")

    summary = {
        "format": fmt,
        "parameters": {
            "min_duration_s": float(args.min_duration),
            "max_duration_s": float(args.max_duration),
            "prefix_duration_s": float(args.prefix_duration),
            "tolerances_m": list(TOLERANCES_M),
        },
        "overall": overall,
        "diagnostics": diagnose_summary(overall),
        "strata": strata,
    }
    summary_json = args.out_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.plot is not None and len(df) > 0:
        save_cdf_plot(df, args.plot, title=f"Ball Linearity Audit ({fmt}, n={len(df)})")

    return summary


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = run_audit(args)
    ov = summary["overall"]
    diag = summary["diagnostics"]
    print(f"Format: {summary['format']} | Segments: {ov['n_segments']} | Verdict: {diag['classification']}")
    if ov["n_segments"] > 0:
        print(
            f"  Full     [t0, t1]       : <=1.05cm={ov['full']['share_le_1p05cm']:.3f}, "
            f"<=2.5cm={ov['full']['share_le_2p5cm']:.3f}, <=5.0cm={ov['full']['share_le_5p0cm']:.3f}, "
            f"p50={ov['full']['p50_m']:.4f} m"
        )
        if ov["interior"]["n_valid"] > 0:
            print(
                f"  Interior [t0+1, t1-1]   : <=1.05cm={ov['interior']['share_le_1p05cm']:.3f}, "
                f"<=2.5cm={ov['interior']['share_le_2p5cm']:.3f}, <=5.0cm={ov['interior']['share_le_5p0cm']:.3f}, "
                f"p50={ov['interior']['p50_m']:.4f} m"
            )
        if ov["prefix"]["n_valid"] > 0:
            print(
                f"  Prefix   [t0, t0+{summary['parameters']['prefix_duration_s']:.1f}s] : "
                f"<=1.05cm={ov['prefix']['share_le_1p05cm']:.3f}, p50={ov['prefix']['p50_m']:.4f} m"
            )
        if ov["interior_speed_ratio"]["p50"] is not None:
            print(f"  Interior speed ratio p50: {ov['interior_speed_ratio']['p50']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
