#!/usr/bin/env python3
"""Auditoria Metrica Sports Open Data (3 partidas, tracking óptico 25 Hz, CPU remota).

Lê as 3 partidas de `/tmp/ssac27-multifeed-20261128/metrica-sample-data/data/`:
  - Sample_Game_1 (CSV)
  - Sample_Game_2 (CSV)
  - Sample_Game_3 (tracking.txt + events.json + metadata.xml)

Converte coordenadas normalizadas [0, 1] para metros usando campo padrão 105 m x 68 m
(confirmado em Sample_Game_3_metadata.xml). Aplica o critério único d_inf do protocolo
(segmento inteiro e 0->+0,6 s; tolerâncias 1,05 cm, 2,5 cm, 5,0 cm; P10/P50/P90)
a todos os passes > 0,6 s e ao subconjunto de passes longos >= 20 m.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 25.0
CUT_FRAMES = 15  # +0,6 s exato a 25 Hz (frames 0..15 = 16 amostras)
MIN_SPAN_FRAMES = 16  # > 0,6 s (16/25 = 0,64 s)
MAX_SPAN_FRAMES = 200  # 8,0 s
PITCH_X = 105.0
PITCH_Y = 68.0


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
        s = s.strip()
        if not s or s.lower() == "nan":
            continue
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
        "share_le_5_decimals": float((arr <= 5).mean()),
        "approx_step_x_m": float(PITCH_X * (10.0 ** (-int(arr.max())))),
        "approx_step_y_m": float(PITCH_Y * (10.0 ** (-int(arr.max())))),
    }


def summarize_group(
    df: pd.DataFrame,
    group_name: str,
    full_col: str = "dinf_full_m",
    p06_col: str = "dinf_0p6_m",
) -> dict:
    n = len(df)
    full = df[full_col].dropna().to_numpy(float)
    p06 = df[p06_col].dropna().to_numpy(float)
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
        "duration_s_median": float(df["duration_s"].median()) if n else None,
        "disp_m_median": float(df["disp_m"].median()) if n else None,
        "valid_ball_share_mean": float(df["valid_ball_share"].mean()) if n else None,
        "share_complete_ball": float((df["valid_ball_share"] == 1.0).mean()) if n else None,
        "interior_speed_ratio_p50": float(np.median(sr)) if len(sr) else None,
        "full": stats(full),
        "first_0p6s": stats(p06),
    }


def load_csv_game(game_dir: Path, game_num: int, sample_x: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tr_path = game_dir / f"Sample_Game_{game_num}_RawTrackingData_Home_Team.csv"
    ev_path = game_dir / f"Sample_Game_{game_num}_RawEventsData.csv"

    frames, periods, xs, ys = [], [], [], []
    with tr_path.open("r", encoding="utf-8") as fh:
        for _ in range(3):
            next(fh)  # 3 header rows
        for line in fh:
            parts = line.rstrip("\n").split(",")
            periods.append(int(parts[0]))
            frames.append(int(parts[1]))
            bx, by = parts[-2], parts[-1]
            if len(sample_x) < 50000 and bx and bx.lower() != "nan":
                sample_x.append(bx)
            try:
                xv = float(bx)
                yv = float(by)
            except ValueError:
                xv, yv = np.nan, np.nan
            xs.append(xv * PITCH_X)
            ys.append(yv * PITCH_Y)

    tr = pd.DataFrame({
        "frame": np.array(frames, dtype=np.int64),
        "period": np.array(periods, dtype=np.int64),
        "x_m": np.array(xs, dtype=np.float64),
        "y_m": np.array(ys, dtype=np.float64),
    }).sort_values("frame").reset_index(drop=True)

    ev = pd.read_csv(ev_path)
    passes = ev[ev["Type"] == "PASS"].copy()
    passes_norm = pd.DataFrame({
        "game": f"Sample_Game_{game_num}",
        "period": passes["Period"].astype(int),
        "start_frame": passes["Start Frame"].astype(int),
        "end_frame": passes["End Frame"].astype(int),
        "subtype": passes["Subtype"].fillna("").astype(str),
    })

    prov = {
        "tracking_path": str(tr_path.name),
        "tracking_sha256": sha256_file(tr_path),
        "events_path": str(ev_path.name),
        "events_sha256": sha256_file(ev_path),
        "n_frames": int(len(tr)),
        "n_frames_ball_valid": int((tr["x_m"].notna() & tr["y_m"].notna()).sum()),
        "ball_valid_share": float((tr["x_m"].notna() & tr["y_m"].notna()).mean()),
    }
    return tr, passes_norm, prov


def load_game3(game_dir: Path, sample_x: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tr_path = game_dir / "Sample_Game_3_tracking.txt"
    ev_path = game_dir / "Sample_Game_3_events.json"

    frames, xs, ys = [], [], []
    with tr_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(":")
            fr = int(parts[0])
            ball_str = parts[-1]
            bx, by = ball_str.split(",")
            if len(sample_x) < 50000 and bx and bx.lower() != "nan":
                sample_x.append(bx)
            try:
                xv = float(bx)
                yv = float(by)
            except ValueError:
                xv, yv = np.nan, np.nan
            frames.append(fr)
            xs.append(xv * PITCH_X)
            ys.append(yv * PITCH_Y)

    tr = pd.DataFrame({
        "frame": np.array(frames, dtype=np.int64),
        "period": np.ones(len(frames), dtype=np.int64),  # frame is globally unique in Game 3
        "x_m": np.array(xs, dtype=np.float64),
        "y_m": np.array(ys, dtype=np.float64),
    }).sort_values("frame").reset_index(drop=True)

    ev_json = json.loads(ev_path.read_text(encoding="utf-8"))
    rows = []
    for e in ev_json["data"]:
        if (e.get("type") or {}).get("name") != "PASS":
            continue
        st = e.get("start") or {}
        en = e.get("end") or {}
        if st.get("frame") is None or en.get("frame") is None:
            continue
        sub = e.get("subtypes")
        if isinstance(sub, list):
            sub_str = "|".join(s.get("name", "") for s in sub if isinstance(s, dict))
        elif isinstance(sub, dict):
            sub_str = sub.get("name", "")
        else:
            sub_str = ""
        rows.append({
            "game": "Sample_Game_3",
            "period": int(e.get("period", 1)),
            "start_frame": int(st["frame"]),
            "end_frame": int(en["frame"]),
            "subtype": sub_str,
        })
    passes_norm = pd.DataFrame(rows)

    prov = {
        "tracking_path": str(tr_path.name),
        "tracking_sha256": sha256_file(tr_path),
        "events_path": str(ev_path.name),
        "events_sha256": sha256_file(ev_path),
        "n_frames": int(len(tr)),
        "n_frames_ball_valid": int((tr["x_m"].notna() & tr["y_m"].notna()).sum()),
        "ball_valid_share": float((tr["x_m"].notna() & tr["y_m"].notna()).mean()),
    }
    return tr, passes_norm, prov


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    commit_sha = subprocess.check_output(
        ["git", "-C", str(args.repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    data_dir = args.repo_dir / "data"
    sample_x: list[str] = []
    provenance = {}
    pass_rows = []
    drop_counts = {
        "total_pass_events": 0,
        "span_gt_0p6s_and_le_8s": 0,
        "span_gt_8s": 0,
        "dropped_lt4_valid_full": 0,
        "dropped_lt4_valid_0p6": 0,
        "kept_valid": 0,
    }

    loaders = [
        ("Sample_Game_1", lambda: load_csv_game(data_dir / "Sample_Game_1", 1, sample_x)),
        ("Sample_Game_2", lambda: load_csv_game(data_dir / "Sample_Game_2", 2, sample_x)),
        ("Sample_Game_3", lambda: load_game3(data_dir / "Sample_Game_3", sample_x)),
    ]

    for gname, fn in loaders:
        tr, passes, prov = fn()
        provenance[gname] = prov
        tr_idx = tr.set_index("frame")

        for r in passes.itertuples():
            drop_counts["total_pass_events"] += 1
            f0, f1 = int(r.start_frame), int(r.end_frame)
            span = f1 - f0
            if span > MAX_SPAN_FRAMES:
                drop_counts["span_gt_8s"] += 1
                continue
            if span < MIN_SPAN_FRAMES:
                continue
            drop_counts["span_gt_0p6s_and_le_8s"] += 1

            seg = tr_idx.loc[f0:f1]
            valid = seg[seg["x_m"].notna() & seg["y_m"].notna()]
            if len(valid) < 4:
                drop_counts["dropped_lt4_valid_full"] += 1
                continue

            seg06 = tr_idx.loc[f0 : f0 + CUT_FRAMES]
            valid06 = seg06[seg06["x_m"].notna() & seg06["y_m"].notna()]
            if len(valid06) < 4:
                drop_counts["dropped_lt4_valid_0p6"] += 1
                continue
            drop_counts["kept_valid"] += 1

            t_full = valid.index.to_numpy(float)
            x_full = valid["x_m"].to_numpy(float)
            y_full = valid["y_m"].to_numpy(float)
            t_06 = valid06.index.to_numpy(float)
            x_06 = valid06["x_m"].to_numpy(float)
            y_06 = valid06["y_m"].to_numpy(float)

            # Post-hoc diagnostic: Metrica Start Frame is 1 frame before the linear knot
            valid_int = valid.iloc[1:]
            t_int = valid_int.index.to_numpy(float)
            x_int = valid_int["x_m"].to_numpy(float)
            y_int = valid_int["y_m"].to_numpy(float)
            dinf_int_full = d_inf(t_int, x_int, y_int)

            seg06_int = tr_idx.loc[f0 + 1 : min(f1, f0 + 1 + CUT_FRAMES)]
            valid06_int = seg06_int[seg06_int["x_m"].notna() & seg06_int["y_m"].notna()]
            dinf_int_06 = d_inf(
                valid06_int.index.to_numpy(float),
                valid06_int["x_m"].to_numpy(float),
                valid06_int["y_m"].to_numpy(float),
            ) if len(valid06_int) >= 4 else float("nan")

            # Early vs late speed ratio in interior [f0+1, f1-1] (0.2s window each)
            sr_val = float("nan")
            if len(t_full) >= 12:
                v_early = np.hypot(x_full[6] - x_full[1], y_full[6] - y_full[1]) / ((t_full[6] - t_full[1]) / FPS)
                v_late = np.hypot(x_full[-2] - x_full[-7], y_full[-2] - y_full[-7]) / ((t_full[-2] - t_full[-7]) / FPS)
                if v_late > 1.0:
                    sr_val = float(v_early / v_late)

            disp = float(np.hypot(x_full[-1] - x_full[0], y_full[-1] - y_full[0]))
            pass_rows.append({
                "game": gname,
                "period": int(r.period),
                "start_frame": f0,
                "end_frame": f1,
                "span_frames": span,
                "duration_s": float(span / FPS),
                "subtype": r.subtype,
                "n_valid_full": int(len(valid)),
                "n_valid_0p6": int(len(valid06)),
                "valid_ball_share": float(len(valid) / max(len(seg), 1)),
                "disp_m": disp,
                "dinf_full_m": d_inf(t_full, x_full, y_full),
                "dinf_0p6_m": d_inf(t_06, x_06, y_06),
                "dinf_int_full_m": dinf_int_full,
                "dinf_int_0p6_m": dinf_int_06,
                "interior_speed_ratio": sr_val,
            })

    df = pd.DataFrame(pass_rows)
    tot_frames = sum(p["n_frames"] for p in provenance.values())
    tot_valid = sum(p["n_frames_ball_valid"] for p in provenance.values())
    frame_level = {
        "n_matches": 3,
        "n_frames_total": int(tot_frames),
        "n_frames_ball_valid": int(tot_valid),
        "ball_valid_share": float(tot_valid / tot_frames),
    }

    groups = [
        ("all_passes_gt0p6s", df),
        ("long_passes_ge_20m_gt0p6s", df[df["disp_m"] >= 20.0]),
        ("short_medium_passes_lt_20m_gt0p6s", df[df["disp_m"] < 20.0]),
        ("passes_complete_ball_gt0p6s", df[df["valid_ball_share"] == 1.0]),
        ("long_passes_ge_20m_complete_ball", df[(df["disp_m"] >= 20.0) & (df["valid_ball_share"] == 1.0)]),
        ("subtype_cross_or_long_proxy", df[df["subtype"].str.contains("CROSS|GOAL KICK|DEEP BALL", case=False, na=False)]),
        ("game_1_all_passes", df[df["game"] == "Sample_Game_1"]),
        ("game_2_all_passes", df[df["game"] == "Sample_Game_2"]),
        ("game_3_all_passes", df[df["game"] == "Sample_Game_3"]),
        ("game_1_long_ge_20m", df[(df["game"] == "Sample_Game_1") & (df["disp_m"] >= 20.0)]),
        ("game_2_long_ge_20m", df[(df["game"] == "Sample_Game_2") & (df["disp_m"] >= 20.0)]),
        ("game_3_long_ge_20m", df[(df["game"] == "Sample_Game_3") & (df["disp_m"] >= 20.0)]),
    ]

    summary_rows = [summarize_group(g, name) for name, g in groups]

    # Post-hoc diagnostic groups: interior [Start Frame + 1, End Frame]
    posthoc_groups = [
        ("posthoc_f0p1_all_passes_gt0p6s", df),
        ("posthoc_f0p1_long_passes_ge_20m_gt0p6s", df[df["disp_m"] >= 20.0]),
        ("posthoc_f0p1_short_medium_passes_lt_20m", df[df["disp_m"] < 20.0]),
        ("posthoc_f0p1_subtype_cross_or_long_proxy", df[df["subtype"].str.contains("CROSS|GOAL KICK|DEEP BALL", case=False, na=False)]),
        ("posthoc_f0p1_game_1_all_passes", df[df["game"] == "Sample_Game_1"]),
        ("posthoc_f0p1_game_2_all_passes", df[df["game"] == "Sample_Game_2"]),
        ("posthoc_f0p1_game_3_all_passes", df[df["game"] == "Sample_Game_3"]),
    ]
    for name, g in posthoc_groups:
        summary_rows.append(summarize_group(g, name, full_col="dinf_int_full_m", p06_col="dinf_int_0p6_m"))

    flat_rows = []
    for r in summary_rows:
        flat_rows.append({
            "group": r["group"],
            "n": r["n"],
            "duration_s_median": r["duration_s_median"],
            "disp_m_median": r["disp_m_median"],
            "valid_ball_share_mean": r["valid_ball_share_mean"],
            "share_complete_ball": r["share_complete_ball"],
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

    pd.DataFrame(flat_rows).to_csv(args.out_dir / "metrica_summary.csv", index=False)
    payload = {
        "feed": "Metrica_OpenData_3matches",
        "repo_url": "https://github.com/metrica-sports/sample-data",
        "commit_sha": commit_sha,
        "fps": FPS,
        "cut_frames_0p6s": CUT_FRAMES,
        "pitch_m": [PITCH_X, PITCH_Y],
        "coordinate_precision": decimal_precision_stats(sample_x),
        "frame_level": frame_level,
        "pass_selection_counts": drop_counts,
        "provenance": provenance,
        "groups": summary_rows,
    }
    (args.out_dir / "metrica_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print("FRAME LEVEL:", json.dumps(frame_level, indent=2))
    print("PASS COUNTS:", json.dumps(drop_counts, indent=2))
    print(pd.DataFrame(flat_rows)[["group", "n", "disp_m_median", "full_le_1p05cm", "full_dinf_p50_m", "p06_le_1p05cm", "p06_dinf_p50_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
