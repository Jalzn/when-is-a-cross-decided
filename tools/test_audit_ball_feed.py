#!/usr/bin/env python3
"""Unit and integration tests for audit_ball_feed.py.

Covers:
  (a) Exact constant-velocity linear trajectory rounded to 1 cm -> detected as linear.
  (b) Physical trajectory under quadratic aerodynamic drag -> rejected as nonlinear.
  (c) Linear trajectory with a 1-frame start offset (Metrica Sports pattern) -> caught by interior [t0+1, t1-1].
  (d) Real execution on a local DFL / TRACAB Gen5 derived match slice (when present).
  (e) End-to-end CLI tests for generic, skillcorner, metrica formats and CDF plotting.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import audit_ball_feed as abf


def _simulate_quadratic_drag(
    v0_x: float = 24.0,
    v0_y: float = 6.0,
    duration_s: float = 1.6,
    fps: float = 25.0,
    drag_coeff_per_m: float = 0.014,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate dv/dt = -k |v| v with small RK4 substeps, sampled at fps."""
    n_steps = int(round(duration_s * fps))
    dt = 1.0 / fps
    sub = 10
    h = dt / sub
    t = np.arange(n_steps + 1, dtype=np.float64) * dt
    x = np.zeros(n_steps + 1, dtype=np.float64)
    y = np.zeros(n_steps + 1, dtype=np.float64)
    vx, vy = v0_x, v0_y
    px, py = 0.0, 0.0
    for i in range(1, n_steps + 1):
        for _ in range(sub):
            speed = float(np.hypot(vx, vy))
            ax = -drag_coeff_per_m * speed * vx
            ay = -drag_coeff_per_m * speed * vy
            px += vx * h + 0.5 * ax * h * h
            py += vy * h + 0.5 * ay * h * h
            vx += ax * h
            vy += ay * h
        x[i], y[i] = px, py
    return t, x, y


def _find_dfl_sample_npz() -> Path | None:
    """Locate a local derived DFL .npz relative to this test file (no hardcoded host paths)."""
    here = Path(__file__).resolve()
    rel = Path("data/external/dfl-idsse/figshare-28196177-v1/derived-20261124-01/DFL-MAT-J03WMX.npz")
    for parent in here.parents:
        cand = parent / rel
        if cand.is_file():
            return cand
    return None


class TestAuditBallFeed(unittest.TestCase):
    def test_a_exact_linear_rounded_to_1cm_detected(self) -> None:
        """(a) Exact linear trajectory rounded to 1 cm -> d_inf <= 1.05 cm, speed ratio ~= 1.0."""
        fps = 25.0
        t = np.arange(0, 41, dtype=np.float64) / fps  # 1.6 s
        x = np.round(10.0 + 18.0 * t, 2)
        y = np.round(-5.0 + 9.5 * t, 2)

        rec = abf.evaluate_segment("lin_1cm", t, x, y)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertLessEqual(rec["dinf_full_m"], 0.0105)
        self.assertLessEqual(rec["dinf_interior_m"], 0.0105)
        self.assertLessEqual(rec["dinf_prefix_m"], 0.0105)
        self.assertAlmostEqual(rec["interior_speed_ratio"], 1.0, delta=0.03)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "linear.csv"
            pd.DataFrame({"segment_id": "lin_1cm", "time_s": t, "x": x, "y": y}).to_csv(csv_path, index=False)
            out_dir = tmp_path / "out"
            plot_path = out_dir / "cdf.png"
            rc = abf.main(
                [
                    "--format", "generic",
                    "--input", str(csv_path),
                    "--out-dir", str(out_dir),
                    "--plot", str(plot_path),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["diagnostics"]["classification"], "exact_linear_interpolation_detected")
            self.assertAlmostEqual(summary["overall"]["full"]["share_le_1p05cm"], 1.0)
            self.assertTrue(plot_path.is_file() and plot_path.stat().st_size > 1000)

    def test_b_physical_quadratic_drag_rejected(self) -> None:
        """(b) Physical trajectory with quadratic drag -> d_inf >> 1.05 cm, speed ratio > 1.2."""
        t, x, y = _simulate_quadratic_drag(v0_x=24.0, v0_y=6.0, duration_s=1.6, fps=25.0, drag_coeff_per_m=0.014)
        rec = abf.evaluate_segment("drag_phys", t, x, y)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertGreater(rec["dinf_full_m"], 0.25)
        self.assertGreater(rec["dinf_interior_m"], 0.20)
        self.assertGreater(rec["dinf_prefix_m"], 0.05)
        self.assertGreater(rec["interior_speed_ratio"], 1.2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pq_path = tmp_path / "drag.parquet"
            pd.DataFrame({"seg": "drag_phys", "ts": t, "bx": x, "by": y}).to_parquet(pq_path, index=False)
            out_dir = tmp_path / "out"
            rc = abf.main(
                [
                    "--format", "generic",
                    "--input", str(pq_path),
                    "--segment-col", "seg",
                    "--time-col", "ts",
                    "--x-col", "bx",
                    "--y-col", "by",
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["diagnostics"]["classification"], "nonlinear_physical_or_smoothed_trajectory")
            self.assertEqual(summary["overall"]["full"]["share_le_1p05cm"], 0.0)
            self.assertGreater(summary["overall"]["interior_speed_ratio"]["p50"], 1.2)

    def test_c_one_frame_start_offset_caught_by_interior(self) -> None:
        """(c) Linear trajectory with 1-frame start offset (Metrica pattern) -> caught by interior [t0+1, t1-1]."""
        fps = 25.0
        n = 41  # 1.6 s
        t = np.arange(n, dtype=np.float64) / fps
        # Exact linear motion starts at frame 1 (t[1]); frame 0 stays stuck at the pre-kick location
        x = np.empty(n, dtype=np.float64)
        y = np.empty(n, dtype=np.float64)
        x[0], y[0] = 0.0, 0.0
        x[1:] = np.round(0.0 + 18.0 * (t[1:] - t[1]), 3)
        y[1:] = np.round(0.0 + 6.0 * (t[1:] - t[1]), 3)

        rec = abf.evaluate_segment("metrica_offset", t, x, y)
        self.assertIsNotNone(rec)
        assert rec is not None
        # Full window is fooled by the 1-frame kink at t0 (deviation ~ 0.68 m)
        self.assertGreater(rec["dinf_full_m"], 0.15)
        # Interior [t0+1, t1-1] immediately reveals exact linearity
        self.assertLessEqual(rec["dinf_interior_m"], 0.0105)
        self.assertAlmostEqual(rec["interior_speed_ratio"], 1.0, delta=0.02)

        # Also test via the --format metrica CSV loader
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tr_csv = tmp_path / "Sample_Game_1_RawTrackingData_Home_Team.csv"
            ev_csv = tmp_path / "Sample_Game_1_RawEventsData.csv"
            lines = [
                "Home,,,,Ball,",
                "Period,Frame,Time [s],Player1_x,Player1_y,Ball_x,Ball_y",
                "Period,Frame,Time [s],x,y,x,y",
            ]
            for i in range(n):
                bx = x[i] / 105.0
                by = y[i] / 68.0
                lines.append(f"1,{100 + i},{t[i]:.2f},0.5,0.5,{bx:.5f},{by:.5f}")
            tr_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ev_csv.write_text(
                "Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s]\n"
                f"Home,PASS,,1,100,0.00,{100 + n - 1},{t[-1]:.2f}\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "metrica_out"
            rc = abf.main(
                [
                    "--format", "metrica",
                    "--tracking", str(tr_csv),
                    "--events", str(ev_csv),
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["overall"]["n_segments"], 1)
            self.assertEqual(
                summary["diagnostics"]["classification"],
                "exact_linear_interpolation_with_boundary_offset",
            )
            self.assertTrue(summary["diagnostics"]["boundary_offset_flag"])
            self.assertEqual(summary["overall"]["full"]["share_le_1p05cm"], 0.0)
            self.assertEqual(summary["overall"]["interior"]["share_le_1p05cm"], 1.0)

    def test_d_real_dfl_match_slice(self) -> None:
        """(d) Real execution on a slice of one local DFL / TRACAB Gen5 derived match."""
        npz_path = _find_dfl_sample_npz()
        if npz_path is None:
            self.skipTest("Local derived DFL .npz file not present in this checkout.")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dfl_out"
            rc = abf.main(
                [
                    "--format", "dfl",
                    "--input", str(npz_path),
                    "--max-frames", "15000",  # 10 minutes per half -> fast, representative slice
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            seg_df = pd.read_csv(out_dir / "segments.csv")

            # Must detect dozens of real ball flights > 0.6 s in a 20-minute slice
            self.assertGreaterEqual(summary["overall"]["n_segments"], 50)
            self.assertEqual(len(seg_df), summary["overall"]["n_segments"])
            # DFL is physically measured optical tracking -> NOT constant-velocity linear
            self.assertEqual(
                summary["diagnostics"]["classification"],
                "nonlinear_physical_or_smoothed_trajectory",
            )
            self.assertLess(summary["overall"]["full"]["share_le_1p05cm"], 0.02)
            self.assertLess(summary["overall"]["interior"]["share_le_1p05cm"], 0.02)
            self.assertGreater(summary["overall"]["full"]["p50_m"], 0.20)
            # Physical deceleration present in aerial/long flights
            if "aerial_max_z_ge_2m" in summary["strata"]:
                aer = summary["strata"]["aerial_max_z_ge_2m"]
                self.assertEqual(aer["full"]["share_le_1p05cm"], 0.0)
                self.assertGreater(aer["full"]["p50_m"], 0.50)

    def test_e_skillcorner_loader_and_detection_stratification(self) -> None:
        """(e) Synthetic SkillCorner JSONL + dynamic_events CSV loader with is_detected stratification."""
        t, x, y = _simulate_quadratic_drag(v0_x=20.0, v0_y=4.0, duration_s=1.5, fps=10.0, drag_coeff_per_m=0.015)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tr_jsonl = tmp_path / "1001_tracking_extrapolated.jsonl"
            ev_csv = tmp_path / "1001_dynamic_events.csv"

            lines = []
            for idx in range(len(t)):
                rec = {
                    "frame": 500 + idx,
                    "period": 1,
                    "ball_data": {
                        "x": round(float(x[idx]), 2),
                        "y": round(float(y[idx]), 2),
                        "z": round(float(3.0 * np.sin(np.pi * idx / max(len(t) - 1, 1))), 2),
                        "is_detected": True,
                    },
                }
                lines.append(json.dumps(rec))
            tr_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            pd.DataFrame(
                [
                    {
                        "event_id": "ev_1",
                        "event_type": "player_possession",
                        "period": 1,
                        "frame_start": 495,
                        "frame_end": 500,
                        "end_type": "pass",
                        "game_interruption_after": np.nan,
                        "high_pass": True,
                    },
                    {
                        "event_id": "ev_2",
                        "event_type": "player_possession",
                        "period": 1,
                        "frame_start": 500 + len(t) - 1,
                        "frame_end": 500 + len(t) + 5,
                        "end_type": "carry",
                        "game_interruption_after": np.nan,
                        "high_pass": False,
                    },
                ]
            ).to_csv(ev_csv, index=False)

            out_dir = tmp_path / "sc_out"
            rc = abf.main(
                [
                    "--format", "skillcorner",
                    "--tracking", str(tr_jsonl),
                    "--events", str(ev_csv),
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["overall"]["n_segments"], 1)
            self.assertIn("all_detected", summary["strata"])
            self.assertIn("aerial_max_z_ge_2m", summary["strata"])
            self.assertEqual(summary["diagnostics"]["classification"], "nonlinear_physical_or_smoothed_trajectory")


if __name__ == "__main__":
    unittest.main(verbosity=2)
