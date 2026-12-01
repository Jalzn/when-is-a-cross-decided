# When Is a Cross Predictable? Uncovering Temporal Leakage in Soccer Tracking Data (SSAC27 Release)

Open-source replication package, standalone model refit, and ball-feed audit CLI accompanying the MIT Sloan Sports Analytics Conference (SSAC27) research paper *When Is a Cross Predictable? Uncovering Temporal Leakage in Soccer Tracking Data*.

<p align="center">
  <img src="figures/fig1_timeline.png" alt="Figure 1: Predictability of a cross over time with and without reconstructed post-strike ball tracks" width="92%">
  <br>
  <em><strong>Figure 1.</strong> Clean predictability curve (solid blue, zero post-strike ball information) versus adding reconstructed post-strike ball tracks (dashed green) across the full cohort and Premier League holdout.</em>
</p>

<p align="center">
  <img src="figures/fig2_multifeed_audit.png" alt="Figure 2: Multi-feed ball linearity audit across four tracking feeds" width="92%">
  <br>
  <em><strong>Figure 2.</strong> Multi-feed ℓ<sub>∞</sub> chord audit across four tracking feeds: constant-velocity straight-line reconstruction (commercial broadcast &amp; Metrica optical interior) versus physically curved, drag-decelerated flights (DFL / TRACAB Gen5 optical &amp; SkillCorner broadcast aerials).</em>
</p>

---

## Quickstart (< 15 Seconds End-to-End)

All four steps below run out-of-the-box on the bundled files—no external downloads, GPUs, or licensed raw feeds required:

```bash
# 1. Create a virtual environment and install lightweight dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify all 144 manuscript headline metrics from anonymized predictions & frozen summaries
python scripts/reproduce_headline_metrics.py

# 3. Refit fresh match-grouped models from scratch on 201,619 instant summaries (< 3 s)
python scripts/refit_clean_baseline.py

# 4. Run the ball-feed audit CLI on the bundled demo sample + run the full CLI test suite
python tools/audit_ball_feed.py \
  --format generic \
  --input tools/sample_ball_segments.csv \
  --out-dir audit_out \
  --plot audit_out/cdf.png
python -m unittest discover -s tools -p "test_*.py" -v
```

---

## Paper Figures & Tables → Exact Files

Every figure and table in the main manuscript and Appendix maps directly to frozen tables and row-level anonymized predictions in this package:

| Manuscript Item | Content | Exact Package Files |
|---|---|---|
| **Figure 1** | Temporal predictability curve (Global 5-fold & PL holdout, clean vs. reconstructed ball) | `figures/fig1_timeline.png`, `data/predictions/ballfree_global_logreg_oof_anon.parquet`, `data/predictions/ballfree_pl_test_anon.parquet`, `results/temporal_models/20261124-ballfree-global-01/model_metrics.csv`, `results/temporal_models/20261124-ballfree-pl-01/metrics.csv` |
| **Figure 2** | 4-feed $\ell_\infty$ linearity audit & player-track control | `figures/fig2_multifeed_audit.png`, `results/ball_audit/20261128-multifeed-audit-01/feed_comparison.csv`, `results/ball_audit/20261124-ball-interpolation-audit-01/summary.json`, `results/temporal_models/20261129-reviewer-sensitivity-01/analysis_c3_raw_players_chord.csv` |
| **Figure 3** | Model rankings across 18 combinations, `shot_in_window` robustness, & tactical decomposition | `data/predictions/ball_arms_all_p0p0_p0p6_anon.parquet`, `data/predictions/tactical_and_shot_oof_anon.parquet`, `results/temporal_models/20261124-ball-arms-all-01/readings_p0p6.csv`, `results/temporal_models/20261128-tactical-and-shot-01/metrics.csv` |
| **Figure 4** | Pre-strike spatial score heatmap & club-level selection workflow | `data/predictions/strike_multileague_situations_anon.parquet`, `results/pre_strike_application/20261128-strike-multileague-01/spatial_grid.csv`, `results/pre_strike_application/20261128-strike-multileague-01/pl_yoy_teams.csv` |
| **Table 1** | 2 × 2 cross-feed & multi-play $\ell_\infty$ chord audit (4 feeds) | `results/ball_audit/20261128-multifeed-audit-01/feed_comparison.csv`, `results/ball_audit/20261128-multifeed-audit-01/metrics.json` |
| **Table 2** | Tactical source decomposition of clean waiting gain (`0 -> +0.6 s`) | `results/temporal_models/20261128-tactical-and-shot-01/metrics.csv`, `results/temporal_models/20261128-tactical-and-shot-01/contrasts.csv`, `data/predictions/tactical_and_shot_oof_anon.parquet` |
| **Table 3** | Cross-league replication of the pre-strike score (`t = 0`, 4 competitions) | `results/pre_strike_application/20261128-strike-multileague-01/replication_by_league.csv`, `results/pre_strike_application/20261125-strike-decision-01/metrics.json`, `data/predictions/strike_multileague_situations_anon.parquet` |
| **Table 4** | Club-level consistency (mean score vs. residuals, Home/Away, YoY, binomial variance ratio) | `results/pre_strike_application/20261128-strike-multileague-01/metrics.json`, `results/pre_strike_application/20261128-strike-multileague-01/pl_yoy_teams.csv` |
| **Table A1** | Commercial broadcast linearity by competition season | `results/ball_audit/20261124-ball-interpolation-audit-01/by_league.csv`, `results/ball_audit/20261124-ball-interpolation-audit-01/by_end_event.csv` |
| **Table A2** | Complete multi-feed & multi-play $\ell_\infty$ audit (all tolerances, quantiles, speed ratios) | `results/ball_audit/20261128-multifeed-audit-01/commercial_multitype.csv`, `skillcorner_summary.csv`, `metrica_summary.csv`, `feed_comparison.csv` |
| **Table A3** | DFL / TRACAB Gen5 optical verification (`real` vs. `line` vs. `drag`, $n = 958$) | `results/dfl_external/20261124-dfl-reconstruction-01/table_D_auc.csv`, `table_D_contrasts.csv`, `data/predictions/dfl_flights.parquet`, `data/predictions/dfl_oof_predictions.parquet` |
| **Table A4** | Full cohort (98 summary features, 5-fold match CV) ROC AUC across time cuts | `results/temporal_models/20261124-ballfree-global-01/model_metrics.csv`, `paired_contrasts.csv`, `data/predictions/ballfree_global_logreg_oof_anon.parquet` |
| **Table A5** | Premier League holdout (2024/25, sequence LR) clean, ball, & no-ball-ever controls | `results/temporal_models/20261124-ballfree-pl-01/metrics.csv`, `contrasts.csv`, `data/predictions/ballfree_pl_test_anon.parquet` |
| **Table A6** | ROC AUC at strike and `+0.6 s` across all 18 model-cohort combinations | `results/temporal_models/20261124-ball-arms-all-01/metrics.csv`, `readings_p0p6.csv`, `data/predictions/ball_arms_all_p0p0_p0p6_anon.parquet` |
| **Table A7** | Paired $\Delta\text{AUC}$ at `+0.6 s` (waiting gain, bearing step, timing step, bearing share) | `results/temporal_models/20261124-ball-arms-all-01/contrasts.csv`, `results/temporal_models/20261124-ball-direction-01/contrasts.csv`, `data/predictions/ball_direction_pl_test_anon.parquet` |
| **Table A8** | Five-second shot (`shot_in_window`) robustness at `+0.6 s` (LR & TabICLv2) | `results/temporal_models/20261128-tactical-and-shot-01/metrics.csv`, `contrasts.csv`, `data/predictions/tactical_and_shot_oof_anon.parquet` |
| **Table A9** | Tactical source decomposition at `+0.6 s` (LR & TabICLv2) + early-emission rule | `results/temporal_models/20261128-tactical-and-shot-01/metrics.csv`, `results/temporal_models/20261125-early-rule-ballfree-01/metrics.csv`, `data/predictions/early_rule_pl_test_anon.parquet` |
| **Table A10** | Premier League year-over-year club crossing profiles (17 common clubs) | `results/pre_strike_application/20261128-strike-multileague-01/pl_yoy_teams.csv`, `teams_by_league.csv` |
| **Table A11** | Prospective sensitivity ($N = 10,741$), 8-feature baseline, calibration, visibility, player smoothing, & DFL optical players-only | `results/temporal_models/20261129-reviewer-sensitivity-01/analysis_a_summary.csv`, `analysis_b_models.csv`, `analysis_b_calibration.csv`, `analysis_c2_stratification.csv`, `analysis_c3_raw_players_chord.csv`, `analysis_c4_dfl_optical.csv` |
| **Table A12** | Mapping from preliminary flight-fraction estimates to audited manuscript results | `results/temporal_models/20261124-ballfree-global-01/refit_vs_reference_metrics.csv`, `results/temporal_models/20261124-ballfree-pl-01/metrics.csv`, `results/ball_audit/20261124-ball-interpolation-audit-01/summary.json` |

---

## Data Dictionary & Refitting Notes

- **Anonymized instant time series (`data/instant_sums_anon.parquet`):** `201,619` rows × `34` columns spanning `10,871` unique crosses across time grid `k = -10..+24` in `0.2 s` steps (`k = 0` is strike; `k = 3` is `+0.6 s`). Joins `10,871 / 10,871` (`100%`) on `cross_id` with `data/crosses_features_anon.parquet` (`10,871` rows × `96` columns, including `match_id`, `league`, `season`, `success`, and `shot_in_window`); `10,274` crosses remain open at `k = 3`.
- **Mandatory ball-free freezing rule:** `instant_sums_anon.parquet` contains 2 ball-coordinate columns (`ball_x`, `ball_y`), **5 ball-centered spatial summary channels** (`entropy_attack_around`, `entropy_defense_around`, `entropy_general_around`, `entropy_diff_around`, `pitch_control_around`), and 25 ball-free spatial channels (`*_in_first_post`, `*_in_second_post`, `*_in_center_box`, `*_sum`, `*_grad_towards_goal`). Any strictly ball-free post-strike evaluation **must freeze both `ball_x`/`ball_y` AND all 5 `*_around` channels at `k <= 0`**—otherwise the moving ball-centered window leaks the reconstructed post-strike ball trajectory. `scripts/refit_clean_baseline.py` enforces this rule and verifies it at runtime via a perturbation invariance gate (`max |delta X| = 0.0`).
- **Standalone scripts vs. archival reference pipelines:**
  - **Run standalone out-of-the-box:** `scripts/reproduce_headline_metrics.py` (`144/144` headline verification), `scripts/refit_clean_baseline.py` (fresh match-grouped L2 logistic regression refit in `< 3 s`), and `tools/audit_ball_feed.py` (reusable ball-feed CLI + `tools/sample_ball_segments.csv` + unit/integration tests).
  - **Archival reference sources:** `scripts/reference_pipelines/` contains sanitized copies of the full compute-environment scripts (GPU neural/TabICLv2 training, raw spatial-map extraction, public-feed ingestion) documenting exact mathematical definitions, while `protocols/` provides English translations of all 10 dated pre-registered protocols and addenda (`BALLFREE_PROTOCOL.md`, Addenda 01–07, `DFL_MEASURED_BALL_PROTOCOL.md`, `PROTOCOL_MULTIFEED.md`), with all hypotheses, sample filters, tolerances, and decision rules preserved faithfully and internal workspace log links omitted for standalone release.

---

## Using `tools/audit_ball_feed.py` on Your Own Tracking Feed

The CLI computes the maximum coordinate-wise chord deviation $d_\infty$ for every trajectory segment exceeding `--min-duration` (default `0.6 s`) on three windows:
- **Full segment** $[t_0, t_1]$
- **Interior** $[t_0 + 1, t_1 - 1]$ (trims 1 sample from each endpoint to expose 1-frame event-boundary offsets such as the Metrica Sports pass-start offset)
- **Early prefix** $[t_0, t_0 + 0.6\text{ s}]$

It reports shares below `1.05 cm`, `2.5 cm`, and `5.0 cm`, quantiles (`P10`, `P50`, `P90`), and the interior early-to-late speed ratio (near `1.0` under constant-velocity linear interpolation; `> 1.2` under physical aerodynamic drag). The bundled `tools/sample_ball_segments.csv` contains three synthetic 25 Hz segments (`seg_linear_exact`, `seg_linear_offset1`, `seg_physical_drag`) illustrating all three diagnostic regimes.

```bash
# Bundled synthetic demo (3 regimes: exact linear, 1-frame offset linear, physical drag)
python tools/audit_ball_feed.py \
  --format generic \
  --input tools/sample_ball_segments.csv \
  --out-dir audit_out/ --plot audit_out/cdf.png

# Your own generic CSV or Parquet tracking segments
python tools/audit_ball_feed.py \
  --format generic \
  --input my_ball_segments.parquet \
  --segment-col pass_id --time-col time_s --x-col ball_x --y-col ball_y --z-col ball_z \
  --out-dir audit_out/ --plot audit_out/cdf.png

# DFL / TRACAB Gen5 derived .npz match file or directory
python tools/audit_ball_feed.py \
  --format dfl \
  --input /path/to/DFL-MAT-J03WMX.npz \
  --out-dir audit_dfl/ --plot audit_dfl/cdf.png

# SkillCorner Open Data (10 Hz tracking JSONL + dynamic_events CSV)
python tools/audit_ball_feed.py \
  --format skillcorner \
  --tracking 1886347_tracking_extrapolated.jsonl \
  --events 1886347_dynamic_events.csv \
  --out-dir audit_sc/ --plot audit_sc/cdf.png

# Metrica Sports Open Data (25 Hz RawTrackingData CSV + RawEventsData CSV)
python tools/audit_ball_feed.py \
  --format metrica \
  --tracking Sample_Game_1_RawTrackingData_Home_Team.csv \
  --events Sample_Game_1_RawEventsData.csv \
  --out-dir audit_metrica/ --plot audit_metrica/cdf.png
```

---

## Public Open Datasets Credited

- **DFL / TRACAB Gen5** (CC-BY 4.0, DOI `10.6084/m9.figshare.28196177`, 7 matches, 25 Hz optical tracking) — derived flight table and OOF predictions included in `data/predictions/dfl_*.parquet`.
- **SkillCorner Open Data** (MIT License, `https://github.com/SkillCorner/opendata`, 20 A-League 2024/25 matches, 10 Hz broadcast tracking) — audit summaries included in `results/ball_audit/20261128-multifeed-audit-01/`.
- **Metrica Sports Open Data** (`https://github.com/metrica-sports/sample-data`, 3 matches, 25 Hz optical tracking) — audit summaries included in `results/ball_audit/20261128-multifeed-audit-01/`.
- **Primary commercial dataset:** only anonymized derived summary tables (`data/crosses_features_anon.parquet`, `data/instant_sums_anon.parquet`) and anonymized row-level predictions (`data/predictions/*.parquet`) are included; no raw licensed tracking, raw JSONL files, or broadcast videos are distributed.

---

## Summary of Headline Metrics Verified by `reproduce_headline_metrics.py`

| Topic | Key Verified Result |
|---|---|
| **4-Feed Linearity Audit** | Commercial crosses: **91.2%** exact linear full (`99.1%` in `0 -> +0.6 s`); Commercial non-cross aerials: **74.3%** full (`98.7%` in `0 -> +0.6 s`); SkillCorner Open Data aerials: **0.0%** (`p50 = 2.91 m`); DFL / TRACAB Gen5 P1 aerials: **0.0%** (`p50 = 3.03 m`); Metrica Sports Open Data: **2.6%** on `[Start, End]` jumping to **79.4%** (`<= 1.05 cm`) / **97.3%** (`<= 2.5 cm`, `p50 = 0.9 mm`, `speed_ratio = 1.000`) on `[Start+1, End]`. |
| **Premier League Curve (`N = 3,987`)** | Ball-free AUC rises **0.581 -> 0.618** (`+0.036`) from `t = 0.0 s` to `t = +0.6 s`, versus **0.666** with reconstructed post-strike ball (`+0.048` artifact). |
| **Global 5-Fold Curve (`N = 10,147`)** | Summary-matched LogReg ball-free AUC rises **0.597 -> 0.625** (`+0.028`), versus **0.669** with reconstructed post-strike ball (`+0.044` artifact). |
| **Selective Model Inflation (TabICLv2)** | Global TabICLv2 (view `D`, `t = +0.6 s`) drops from **0.788** (`line_xy`; `0.785` `ref`) to **0.660** (`strike_frozen`), a `-0.128` AUC collapse. |
| **Tactical Decomposition (Defense vs. Attack)** | In `lr / sequence_tabular`, post-strike defensive dynamics capture **79.4%** (PL) and **84.3%** (Global) of the clean ball-free gain, outperforming attack-only (`64.4%` / `43.4%`) and pitch-control-only (`38.7%` / `36.2%`). |
| **`shot_in_window` Target Robustness** | Ordering `strike_frozen < line_dir < line_xy` holds in **4/4** cells (PL & Global; LR & TabICLv2); on Global `p0p6`, TabICLv2 and LR tie without post-strike ball (`0.662` vs. `0.662`), while TabICLv2 gains `+0.0785` vs. `+0.0296` from the linear ball chord. |
| **External Optical Validation (DFL)** | Measured optical flights (`P1`, `S2`, HGB, `t = +0.6 s`): `real = 0.6527`, `line = 0.6589`, `drag = 0.6610`; at `t = +0.2 s`, `real = 0.6108` vs. `line = 0.6524`. |
| **Pre-Strike Score: 4 Leagues & PL YoY** | Quintile 5 vs. Quintile 1 success lift replicates across all 4 competitions (`+24.7` to `+27.9 pp`, shot lift `+17.0` to `+26.6 pp`). In Premier League, club mean score is stable Home vs. Away (`rho = +0.701` in 2023/24; `+0.427` in 2024/25) and persists year-over-year across 17 common clubs (`Spearman rho = +0.520`, `Pearson r = +0.660`), whereas residuals (`rho = +0.216`) and raw success rates (`rho = +0.252`) are dominated by finite-sample binomial noise. |
| **Prospective Cohort (`N = 10,741`, Adendo 07)** | Removing the `+0.6 s` survival filter (`+594` short crosses, `mean_pred = 0.3128` vs. `0.3546` open) increases Global AUC to **0.6191** and PL holdout AUC to **0.5882** (`B5 - B1 = +22.44 pp`), preserving PL YoY persistence (`Spearman rho = +0.517`). |
| **Simple 8-Feature Baseline & Calibration** | Strike-time spatial maps beat an 8-feature tactical baseline by **+0.0632** AUC globally (`0.6123` vs. `0.5491`) and **+0.0385** on PL holdout (`0.5812` vs. `0.5427`); 10-bin uniform ECE is **0.0176** (Global open), **0.0244** (PL open), and **0.0202** (PL full `N = 4,239`). |
| **Visibility Controls & DFL Optical Players-Only** | Clean waiting gain and defensive dominance hold on 22-player (`84.8%` Global / `79.8%` PL) and near-byline (`<= 15 m`) strata; raw player tracks are non-linear (`0.29%` `<= 1.05 cm` end-to-end, `0.00%` in-box defenders); 100%-visible DFL optical tracking (`P1`, zero post-strike ball) replicates player-only waiting gain (HGB **+0.0207**, `6/7` matches positive) and defense > attack (HGB **+0.0253**, LR **+0.0221**). |

---

## Package Structure & Integrity

- `MANIFEST.json` — Complete machine-readable inventory of files, byte sizes, and SHA-256 digests.
- `SHA256SUMS` — SHA-256 checksum list (`shasum -a 256 -c SHA256SUMS`).
- `LICENSE` — MIT License for code; data attribution and usage terms.
