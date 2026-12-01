# Addendum 06 — Tactical Decomposition of the Clean Waiting Gain and `shot_in_window` Target Robustness

> *English translation of the pre-registered research protocol frozen on 2026-11-28 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 28, 2026, prior to fitting any models. Target run: `20261128-tactical-and-shot-01`. Executed on the GPU/CPU compute node using the read-only frozen environment (CPU for logistic regression, GPU for TabICLv2).

## 1. Research Questions

1. **Tactical source of the clean post-strike gain (Part A):** Between `0` and `+0.6 s` with zero post-strike ball information (`strike_frozen`), which player spatial block accounts for the legitimate waiting gain (`+0.036` PL, `+0.053` Global in sequence LR) — **attacking positional entropy**, **defensive positional entropy**, or **pitch control (attack × defense spatial interaction)**?
2. **Robustness to the five-second shot target `shot_in_window` (Part B):** Do the ordering `strike_frozen < line_dir < line_xy` and the disproportionate inflation of TabICLv2 under reconstructed ball tracks also hold when predicting **`shot_in_window`** (a shot by the crossing team at the closing event or within `5 s`), a target distinct from the closing touch definition?

## 2. Cohorts, Partitions, and Models (Identical to Addendum 03)

- **Cohorts:**
  - **P (Premier League):** `2023/24` train (`2,877` crosses / `293` matches), `2024/25` test (`3,987` crosses / `374` matches).
  - **G (Global):** `10,147` crosses / `1,037` matches, `5` outer × `3` inner match-grouped folds.
- **Targets:**
  - Part A: `y_success`.
  - Part B: `y_shot` (`shot_in_window`).
- **Estimators and views (the paper's two primary representatives):**
  - `lr` on `sequence_tabular` (linear reference, seed `42`, CPU).
  - `tabicl` on compact view `D` (tabular foundation model showing the largest reconstructed-ball sensitivity in Addendum 03, seed `42`, GPU).
- **Cuts:** `p0p0` (strike) and `p0p6` (`+0.6 s`), plus `p0p2` (`+0.2 s`) on cohort P in Part B to keep GPU runtime compact.

## 3. Exact Definition of Part A Sub-Arms (All Identical at `k <= 0`)

In the canonical `(N, 14, 66)` tensor, slots `k <= 0` are **bit-identical** to `ref` across every sub-arm (same strike-time information). At post-strike slots (`k > 0`), ball coordinates (`[0, 1]` + masks `[32, 33]`) and `around` summaries (`[2..6]` + masks `[34..38]`) are always zeroed. Only the released non-ball player channels at `k > 0` vary:

- `strike_only` (`p0p0` baseline): nothing released at `k > 0`.
- `post_attack_only`: releases only the `5` `entropy_attack_*` channels (`[7, 12, 17, 22, 27]` + masks `[39, 44, 49, 54, 59]`).
- `post_defense_only`: releases only the `5` `entropy_defense_*` channels (`[8, 13, 18, 23, 28]` + masks `[40, 45, 50, 55, 60]`).
- `post_pitch_control_only`: releases only the `5` `pitch_control_*` channels (`[11, 16, 21, 26, 31]` + masks `[43, 48, 53, 58, 63]`).
- `post_attack_and_defense`: releases the `10` attack + defense channels (excluding `pitch_control`, `general`, and `diff`).
- `strike_frozen` (full ball-free reference from Addendum 03): releases all `25` non-ball player channels at `k > 0`.

Time channels (`64, 65`) are preserved on any slot containing at least one valid observation, matching Addendum 03's convention.

## 4. Exact Definition of Part B (`y_shot`)

Uses the identical four arms from Addendum 03 (`strike_frozen`, `line_dir`, `line_xy`, `ref`) and exact same tensor construction (`v0 = 17.893885990262138 m/s`), swapping only the target vector to `y_shot` (with hyperparameter selection and sigmoid calibration fit strictly on `y_shot` in training folds).

## 5. Validation, Inference, and Resource Controls

1. **Replication gate:** before inspecting new cells, confirm that `strike_frozen` and `ref` on `y_success` reproduce the saved Addendum 03 predictions (`20261124-ball-arms-all-01`) within `1e-4` probability.
2. **Perturbation leakage checks:** verify that corrupting all blocked channels at `k > 0` produces exact zero (`0.0`) difference in every Part A sub-arm tensor.
3. **Inference:** `1,000` frozen match-level paired bootstrap resamples (cohorts P and G), reporting calibrated ROC AUC, Brier score, and paired 95% CIs.
4. **GPU scheduling:** run TabICLv2 fits sequentially (one process at a time on GPU; expected runtime ~`10–15` minutes) without modifying the frozen environment.
5. **Archival preservation:** write outputs exclusively to the run directory (`20261128-tactical-and-shot-01`) without altering prior runs.
