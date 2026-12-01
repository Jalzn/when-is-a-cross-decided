# Addendum 07 — Reviewer Sensitivity Analyses: Full Prospective Cohort, Simple Tactical Baseline, Calibration, and Player-Visibility / Optical Controls

> *English translation of the pre-registered research protocol frozen on 2026-11-29 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 29, 2026, prior to any model fitting or computation. Target run: `20261129-reviewer-sensitivity-01`. All statistical modeling and audits run on CPU in the read-only frozen compute environment without modifying prior runs.

## 1. Motivation & Research Questions

1. **Analysis A — Full prospective strike-time cohort (`N = 10,741`):** The primary open cohort (`N = 10,147`) excludes `594` clock-valid crosses terminating at or before `+0.6 s` (completion rate `24/594 = 4.04%`; five-second shot rate `46/594 = 7.74%`), conditioning on future window survival unavailable at `t = 0`. We test whether training and evaluating prospectively on **all `10,741` clock-valid crosses** (zero post-strike survival filter) changes discrimination, calibration, extreme-band lift (Global, PL temporal holdout, multi-league), or club-level year-over-year and Home/Away persistence, and inspect how the prospective model scores the `594` short crosses at `t = 0`.
2. **Analysis B — Interpretable 8-feature tactical baseline vs. spatial maps & formal calibration:** What incremental predictive value do strike-time spatial maps (positional entropy + pitch control) provide over a compact 8-feature geometric/count tactical baseline at `t = 0`, and what is gained by combining both? We also report formal calibration metrics (10-bin ECE, Brier score, Brier skill score, calibration slope, and calibration intercept) across the tactical baseline and spatial-map models at `t = 0` and `+0.6 s`.
3. **Analysis C — Player visibility, raw-vs-smoothed player trajectory audit, and 100%-visible optical replication:** Could the clean waiting gain (`0 -> +0.6 s`, zero post-strike ball: `+0.036` PL, `+0.053` Global; `defense > attack > pitch control`) be an artifact of broadcast camera panning or non-causal player smoothing? We test this via four convergent checks: (C1) synthesis of existing visibility audits; (C2) stratification of clean gain and tactical blocks by player completeness and proximity to the byline; (C3) frame-by-frame audit of raw vs. smoothed player tracks on two full raw commercial matches (`d_inf` linearity, lead/lag cross-correlation, and drift toward future ball arrival); and (C4) a **strictly player-only (zero post-strike ball)** waiting-gain replication on the **7 DFL / TRACAB Gen5 optical matches** (100% full-pitch camera visibility, zero broadcast framing occlusion).

---

## 2. Analysis A — Full Prospective Cohort at Strike (`N = 10,741`)

### 2.1 Cohorts & Splits

- **Frozen source:** `20261031-causal-prefixes-01/prefix_p0p0.npz` (`10,871` total crosses; `cohort_clock_ok == True` defines `N = 10,741` across `1,038` matches: `10,147` open `> +0.6 s` in `1,037` matches plus `594` short `<= +0.6 s`, all with `cohort_at_risk == True` at `t = 0`).
- **Global 5-fold CV (5 outer × 3 inner match-grouped folds):** uses the exact frozen `outer_fold` and `inner_for_outer_0..4` assignments from `20261101-grouped-baselines-01`, which already cover all `10,871` crosses with zero match leakage.
- **Premier League temporal holdout (`2023/24` train -> `2024/25` test):**
  - *Open `> +0.6 s` (reference):* `2,877` train (`293` matches) -> `3,987` test (`374` matches).
  - *Full prospective (`cohort_clock_ok`):* `3,037` train (`2,877` open + `160` short across the exact same `293` matches, inheriting 100% of frozen inner validation folds by `match_id`) -> `4,239` test (`3,987` open + `252` short across `375` matches: the `374` original matches plus `1` match containing `1` short cross).
- **Targets:** `y_success` (primary) and `y_shot` (`shot_in_window`, secondary).
- **Models at `t = 0`:** L2 Logistic Regression on `sequence_tabular` (primary) and `summary_matched` (sensitivity), matching the frozen pipeline (`ObservedScaler` fit on train only; `C ∈ {0.1, 1.0}`, `solver="liblinear"`, `tol=1e-6`, `max_iter=2000`, `random_state=42`; inner 3-fold log-loss selection with `1e-6` tie-break favoring stronger regularization; sigmoid calibration via `LogisticRegression(C=1e6, tol=1e-8, max_iter=1000, solver="lbfgs")` on honest inner OOF logits).

### 2.2 Blocking Replication Gate

Before inspecting prospective metrics, run the identical code on the open cohort (`N = 10,147` Global; `2,877 -> 3,987` PL) and verify that calibrated predictions reproduce `20261124-ball-arms-all-01` within `max|Δp| <= 1e-5`.

### 2.3 Paired Metrics & Reports (Open `N = 10,147` vs. Prospective `N = 10,741`)

1. **Global 5-fold OOF:** ROC AUC (`y_success`, `y_shot`), Brier, Brier skill (`1 - Brier / Brier_clim`), 10-bin ECE (uniform bins on `[0, 1]` + decile sensitivity), calibration slope, and intercept (95% match-level bootstrap CIs, `1,000` resamples, seed `20261129`).
2. **PL `2024/25` temporal holdout:** ROC AUC (`y_success`, `y_shot`), `Band 5 - Band 1` lift on completion and five-second shots (quintile cutpoints fit strictly on `2023/24` training OOF + test-quintile sensitivity), Brier, Brier skill, ECE, calibration slope, and intercept.
3. **Multi-league replication:** leak-free `Band 5 - Band 1` lift across all four primary competition seasons (`PL 23/24`, `PL 24/25`, `Brasileirão 23`, `UCL 23/24`).
4. **Club stability (`PL 23/24` vs. `24/25` and Home/Away):** Spearman $\rho$, p-value, match-bootstrap 95% CI, and Pearson $r$ across the `17` common PL clubs (plus `16`-club `>= 20`-match sensitivity), Home/Away $\rho$, and full club rankings.
5. **Short-cross diagnostics (`594` global; `252` PL `2024/25`):** strike-time predicted probability distribution for short vs. open crosses, share of short crosses assigned to `Band 1` vs. `Bands 2–5`, and stratified ROC AUC on open and short subsets.

---

## 3. Analysis B — Simple 8-Feature Tactical Baseline vs. Spatial Maps & Calibration

### 3.1 Cohort & Features

- **Primary cohort (strictly paired):** `N = 10,147` Global (`1,037` matches, 5 folds) and `2,877 -> 3,987` PL (`374` test matches), enabling exact pairing with frozen spatial-map predictions (`20261124-ball-arms-all-01`, `20261128-tactical-and-shot-01`) and frozen bootstrap pools.
- **Prospective sensitivity:** identical comparison on `N = 10,741` Global and `3,037 -> 4,239` PL.
- **Simple tactical baseline (`8` strike-frame descriptors, zero spatial maps or temporal trajectories):**
  `start_x_norm`, `start_y_abs`, `dist_byline_m`, `dist_goal_axis_m`, `teammates_in_box`, `opp_outfield_in_box`, `box_balance`, `nearest_opponent_m`.  
  *(Transparency note: `dist_goal_axis_m == start_y_abs` and `box_balance == teammates_in_box - opp_outfield_in_box`; both L2-regularized LR and tree models handle exact collinearity cleanly, and this redundancy is explicitly documented.)*

### 3.2 Models & Input Sets

Fit on CPU with identical match-grouped inner validation (training-only median imputation, standardization, inner log-loss selection, and inner OOF sigmoid calibration):
- **L2 Logistic Regression (`lr`):** `C ∈ {0.1, 1.0}`, `solver="liblinear"`, `tol=1e-6`, `max_iter=2000`, `random_state=42`.
- **XGBoost (`xgb`):** frozen reference grid (`n_estimators=200`, `max_depth ∈ {2, 3}`, `learning_rate=0.05`, `min_child_weight=3`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1`, `tree_method="hist"`, seeds `[42, 43, 44]` averaged within each bootstrap resample).

Three `t = 0` input sets (evaluated on `y_success` and `y_shot`, Global and PL):
1. `simple_tactical` (`8` strike-frame tactical descriptors);
2. `spatial_maps` (`sequence_tabular` and `summary_matched` at `p0p0/ref`);
3. `combined` (`simple_tactical` + `sequence_tabular` at `t = 0`; plus `simple_tactical` + `summary_matched` sensitivity).

### 3.3 Contrasts & Calibration Table

- **Paired $\Delta\text{AUC}$ [95% match-bootstrap CI]:** `spatial_maps - simple_tactical`, `combined - spatial_maps`, `combined - simple_tactical`.
- **Formal calibration metrics (Global OOF and PL `2024/25` holdout; `y_success` and `y_shot`):** 10-bin ECE (uniform and quantile), Brier, Brier skill, calibration slope, and calibration intercept across `simple_tactical (LR, XGB)`, `sequence_tabular LR (p0p0/ref)`, `sequence_tabular LR (p0p6/strike_frozen)`, `summary_matched LR (p0p0/ref)`, and `combined LR (p0p0)`.

---

## 4. Analysis C — Player Visibility, Smoothing Audit, and Optical Replication

### 4.1 C1 — Consolidation of Existing Visibility Audits

Consolidate exact player-visibility rates (full pitch vs. attacked penalty box; pre-strike vs. post-strike) from `20261124-raw-ball-check-01` and `20261128-multifeed-audit-01`.

### 4.2 C2 — Stratification of Clean Waiting Gain & Tactical Blocks

Using strictly frozen `lr (sequence_tabular)` predictions (`p0p0/ref`, `p0p6/strike_frozen`, `post_defense_only`, `post_attack_only`, `post_pitch_control_only`, `post_attack_and_defense`), stratify $\Delta\text{AUC}(0 \to +0.6\text{ s})$, defensive share, and `defense - attack` / `defense - pitch_control` contrasts (95% match-bootstrap CI) by:
1. **Player completeness at strike:** `players_at_strike == 22` (`N = 9,576`) vs. `< 22` (`N = 571`), plus `>= 21` vs. `<= 20` sensitivity.
2. **Origin proximity to attacked byline (camera framing proxy at `t = 0`):** `dist_byline_m <= 15 m` (box already framed at strike) vs. `> 15 m` (deeper crosses requiring greater post-strike camera pan).
3. **Penalty-box player density at strike:** `box_total = teammates_in_box + opp_outfield_in_box`.
4. **Temporal slot completeness** across pre-strike (`k <= 0`) and post-strike (`k > 0`) slots.
5. **Competition season:** `PL 23/24`, `PL 24/25`, `Brasileirão 23`, `UCL 23/24`.

### 4.3 C3 — Frame-by-Frame Raw vs. Smoothed Player Audit (2 Raw Commercial Matches)

Read-only audit across two full raw broadcast tracking matches (`match_A.jsonl.bz2`, Brasileirão `2023`; `match_B.jsonl.bz2`, Bundesliga `2025/26`), covering `20` cohort crosses and `62` aerial cross segments (`pe_type == 'CR'`, `max_z >= 2 m`):
1. **Raw vs. smoothed offset (`homePlayers` vs. `homePlayersSmoothed`, `awayPlayers` vs. `awayPlayersSmoothed`):** P50/P75/P90 of `||p_smooth - p_raw||` in `[-2.0, 0 s]` and `[0, +0.6 s]`, stratified by `VISIBLE` vs. `ESTIMATED`, inside vs. outside the box, and defenders vs. attackers.
2. **Player chord-linearity test (`d_inf`):** compute `d_inf` and shares `<= 1.05 cm` and `<= 5.0 cm` over `[0, +0.6 s]` and full flight `[0, T]` for players moving `>= 1 m`, comparing raw vs. smoothed, `VISIBLE` vs. `ESTIMATED`, and in-box defenders vs. attackers.
3. **Filter-causality lead/lag cross-correlation:** correlate velocity (and position residuals) of `smooth(t)` against `raw(t + Δt)` for `Δt ∈ [-0.5 s, +0.5 s]` in 1-frame steps (`~0.033 s`), separately for `VISIBLE` and `ESTIMATED` players (causal Kalman filter peaks at `Δt < 0`; symmetric bidirectional smoother peaks at `Δt = 0`).
4. **Attraction toward future ball landing point (`p_end`):** over `[0, +0.6 s]`, test whether the smoothing correction vector `δ(t) = p_smooth(t) - p_raw(t)` projects systematically along the unit vector toward `p_end` (`median`, `mean`, sign/Wilcoxon test across player-crosses, stratified by visibility and role).

### 4.4 C4 — Strictly Player-Only Waiting Gain on 100%-Visible Optical Tracking (DFL / TRACAB Gen5, 7 Matches)

- **Data:** the `7` optical DFL / TRACAB Gen5 matches (`20261124-dfl-reconstruction-01`), where overhead optical cameras track 100% of players continuously with zero broadcast framing occlusion.
- **Populations (identical to DFL protocol):**
  - **Primary `P1`:** `958` aerial kicks (`z_max >= 2 m`, `z_0 <= 0.5 m`, duration `> +0.6 s`).
  - **Higher-power sensitivity `P3`:** `2,030` all aerial flights (`z_max >= 2 m`, duration `> +0.6 s`).
  - **Descriptive `P2b`:** `127` open aerial crosses `> +0.6 s` (post-hoc subset, low statistical power).
- **Strict zero post-strike ball contract:** only the kick origin `p0 = (p0x, p0y)` at `t = 0` (attack-normalized) is permitted; zero ball coordinates at `t > 0` enter any feature.
- **Player features (at `t = 0` and `t = +0.6 s`, zero leakage):**
  - Attacking block (kicker's teammates, excluding kicker): centroid `(x, y)`, std `(x, y)`, `q75`/`q90` of `x`, counts in attacking third (`x > 17.5 m`) and penalty box (`x >= 36.0 m`, `|y| <= 20.16 m`), mean/min distance to box/goal center, and attacking-half Gaussian positional entropy.
  - Defensive block (opponents): matched spatial summaries + nearest-opponent distance to `p0`, mean/min marking distance from attacking-half attackers to nearest defender, box numerical balance (`att_box - def_box`), and Gaussian pitch control in box and attacking half.
  - Conditions (Leave-One-Match-Out CV across `7` matches; `LR` with `StandardScaler` + `C ∈ {0.1, 1.0}` and `HGB` with frozen `20261124-dfl-reconstruction-01` hyperparameters):
    1. `t0_all`: `p0` + player state at `t = 0`;
    2. `t06_def_only`: `t = 0` state + `+0.6 s` update and `Δ(0 -> +0.6 s)` for **defenders only** (attackers frozen at `t = 0`);
    3. `t06_att_only`: `t = 0` state + `+0.6 s` update and `Δ(0 -> +0.6 s)` for **attackers only** (defenders frozen at `t = 0`);
    4. `t06_all`: `t = 0` state + `+0.6 s` update and `Δ(0 -> +0.6 s)` for **all players** (attack + defense + interaction), zero post-strike ball.
- **Inference:** pooled LOMO OOF ROC AUC, `ΔAUC(+0.6 s - 0 s)` with 95% CI via `2,000` match-level resamples (seed `20261124`), and count of positive matches out of `7` (explicitly noting statistical-power limitations with `7` matches).

---

## 5. Reporting Standards & Integrity

- Refer generically to the *"commercial broadcast tracking provider"* / *"commercial feed"* throughout public-facing artifacts.
- Archive all scripts, `metrics.json`, structured CSV tables for Analyses A, B, and C, and input SHA-256 hashes inside `20261129-reviewer-sensitivity-01`.
- Report all negative findings, wide confidence intervals, and limitations without altering pre-registered criteria after inspecting results.
