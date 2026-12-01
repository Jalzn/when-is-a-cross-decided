# Addendum 03 — Four Ball Arms Across All Five Model Families and Both Cohorts

> *English translation of the pre-registered research protocol frozen on 2026-11-24 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 24, 2026, prior to fitting any models in this campaign. Extends [BALLFREE_PROTOCOL.md](BALLFREE_PROTOCOL.md) and Addenda [01](BALLFREE_PROTOCOL_ADENDO01.md) and [02](BALLFREE_PROTOCOL_ADENDO02.md). This is a post-hoc replication campaign scaling the four-arm decomposition of Addendum 02 to all model families and the full global cohort; it does not alter the primary readout of Addendum 02.

## Research Question

Does the ordering observed in Addendum 02 on the Premier League holdout with logistic regression (`strike_frozen < line_dir < line_xy / ref`) replicate across all five model families and across the full global cohort?

## Experimental Design

| Component | Specification |
|---|---|
| Cohorts | **P (Premier League):** `2023/24` train (`2,877` crosses) and `2024/25` test (`3,987` crosses), matching `20261101-pl-four-cut-01`. **G (Global):** `10,147` crosses across `1,037` matches, `5` outer × `3` inner match-grouped folds, using the sequence bank from `20261101-sequences-exploration-01`. |
| Cuts | Strike (`p0p0`, `ref` only), `+0.2 s` (`p0p2`), and `+0.6 s` (`p0p6`). |
| Arms | `ref`, `strike_frozen`, `line_dir`, and `line_xy`, following Addendum 02 rules. Constant speed `v0 = 17.893885990262138 m/s` in both cohorts (measured without labels on PL train; not recomputed per fold in G). |
| Model Families | Logistic Regression, XGBoost, TCN, Transformer, and TabICLv2. |
| Views | `sequence_tabular` (`924` columns) and `summary_matched` (`672` columns) for LR, XGBoost, and TabICLv2; `(14, 66)` sequence tensor for TCN and Transformer; compact view `D` (`540` columns) for TabICLv2 only. |
| Random Seeds | `42` for LR and TabICLv2; `42, 43, 44` for XGBoost, TCN, and Transformer (sharing hyperparameter selections from seed `42`). |

- **Training harness:** inner rotations, candidate selection, epochs, sigmoid calibration, and seeding follow the frozen reference runners (`20261101-pl-four-cut-01`, `20261101-sequences-training-01`, `20261108-tabular-foundation-01`, and `20261108-tabicl-time-compact-01`). Candidate grids: `C ∈ {0.1, 1.0}`, `max_depth ∈ {2, 3}`, learning rate `∈ {1e-3, 3e-4}`. No new hyperparameter search.
- **Arm view rules:** in `summary_matched`, the `around` snapshot follows the `strike_frozen` rule (Addendum 02). In compact view `D`, last value and rate per channel are computed directly from the arm tensor without extra rules.
- **Identical inputs:** cells whose input tensor coincides bit-for-bit with another arm at the same cut and cohort are fit once and share predictions.
- **Cells without prior references:** XGBoost and TCN on P, TabICLv2 on G, view `D` outside `+0.6 s`, and G estimators outside `+0.6 s` run with the frozen configuration without a historical replication gate.

Excluded from this campaign: the `players` arm, `-0.2 s` and `+0.4 s` cuts, and the `98`-feature global matrix (`strike_frozen` is refit here on the sequence-bank views). No additional arms, estimators, views, cuts, candidates, or seeds are permitted.

## Execution Environment

Executed on the GPU compute node using the read-only frozen environment (Python `3.12.14`, PyTorch `2.9.1+cu128`, TabICL `2.2.0`, XGBoost `3.4.1`, scikit-learn `1.9.1`), without installing packages or modifying prior runs.

- **Wall-clock cap:** `12` hours. If reached, incomplete coverage is reported transparently without altering the design.
- Per-fit model checkpoints are not retained except external neural network fits; predictions, selected hyperparameters, calibrators, runtimes, and hashes are archived.

## Pre-Inspection Verification Checks

1. **Construction checks (both cohorts):** `line_dir` speed invariance, dual-route equivalence, speed equal to `v0`, non-ball channels unaltered, identity with `strike_frozen` at strike (tolerance `1e-9`), and perturbation invariance proving that modifying ball and `around` at `k > 0` leaves `strike_frozen` bit-identical (`0.0`).
2. **Logistic regression gate (blocking, `max|Δp| <= 1e-4`):** `ref` against saved P predictions (strike, `+0.2 s`, `+0.6 s`) and G predictions (`+0.6 s`); `strike_frozen`, `line_dir`, and `line_xy` on P against `20261124-ballfree-pl-01` and `20261124-ball-direction-01`.
3. **Other model families (`ref` vs. saved references):** XGBoost and neural nets on G at `+0.6 s`; Transformer on P across all three cuts; TabICLv2 on P (`sequence_tabular` and `summary_matched` across three cuts; `D` at `+0.6 s`). Differences are reported; if mean seed AUC differs from reference by more than `0.01` in any cell, that estimator's arms are withheld until the cause is resolved.

All cross-arm contrasts compare models fit inside this single run only.

## Metrics & Interpretation

Calibrated ROC AUC and Brier score (on G, computed over pooled out-of-fold predictions across all five outer folds). For three-seed estimators, metrics are averaged across seeds within each bootstrap resample. Paired 95% CIs use the `1,000` saved match-level bootstrap resamples for each cohort.

For every `(cohort, estimator, view, cut)` cell: `line_dir - strike_frozen` (bearing step), `line_xy - line_dir` (closing-event timing/speed step), `line_xy - strike_frozen`, `ref - line_xy`, bearing share, and `0 -> +0.6 s` gain per arm.

Every `(cohort, estimator, view)` combination at `+0.6 s` is classified using the Addendum 02 readout table (direction; speed; both; neither if both CIs include zero). Counts per class are reported without joint testing or multiple-comparisons adjustment. All results, including unfavorable ones, are recorded.

**Headline-model rule:** this campaign does not retroactively pick the paper's headline model based on test performance.

## Declared Limitations

- Inherits Addendum 02's limitation: chord direction points exactly to the closing touch and is not equivalent to a noisy, curved real flight.
- Cohorts P and G are not independent: Premier League crosses are a subset of the global cohort.
- Arms and estimators were specified post-hoc on data already used during development.
- Bootstrap intervals condition on fixed fitted models and partitions; random seeds are not independent sampling units.

## Deliverables

Self-contained run (`20261124-ball-arms-all-01`) with code, row-level predictions, construction/replication checks, metrics, paired contrasts, and summary tables.
