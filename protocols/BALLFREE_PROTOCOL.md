# Temporal Predictability Curve Without Interpolated Ball Tracking

> *English translation of the pre-registered research protocol frozen on 2026-11-24 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Pre-registered on November 24, 2026, prior to fitting any new models or inspecting any metrics for the arms defined below, as the follow-up to the ball interpolation audit (`20261124-ball-interpolation-audit-01`).

## Research Question

How much of the post-strike predictive gain remains once models no longer receive the post-strike ball trajectory, which in the commercial broadcast tracking feed is linearly interpolated to the closing event?

## Prior Knowledge at Protocol Freeze

From saved predictions of the global baseline (`10,147` crosses, logistic regression): spatial fields alone achieved `0.592` ROC AUC at strike and `0.631` at `+0.6 s`; the union (fields + ball) achieved `0.597` and `0.669`. However, the spatial-fields view still included the `around` summary channels, which are centered on the instantaneous ball position. Pre-registered expectation: the post-strike gain of the union drops from roughly `+0.07` to `+0.04` or less (recorded as an expectation, not a pass/fail criterion).

## Ball-Dependent Inputs

Verified directly in the frozen feature-extraction code (`20261031-causal-prefixes-01`):

- Positional entropy and pitch-control maps use player positions and velocities only (`entropy`, `pitch_control`).
- The spatial regions `in_first_post`, `in_second_post`, `in_center_box`, `sum`, and `grad_towards_goal` are fixed in the standardized crossing coordinate frame.
- Only the `around` region is a `10 m` radius circle centered on the ball at each instant (`around_mask`).
- The `ball` block (`8` tabular columns; `2` channels per time slot in sequence format) encodes ball coordinates.

Accordingly, each instant has `25` spatial summaries that depend solely on players and `5` `around` summaries that also depend on the ball. All `around` channel indices are resolved explicitly by feature name rather than assumed positional indices.

## Experimental Arms

Nominal time slots `k = -10..3` in `0.2 s` steps; `k = 0` is the strike frame. "Post-strike" means `k > 0`.

| Arm | Definition |
|---|---|
| `players` | Only the `25` non-`around` spatial summaries at all cuts. No ball or `around` values or validity masks. |
| `strike_frozen` | Player summaries up to the cut, plus ball and `around` summaries strictly from slots `k <= 0`. At cuts `<= 0`, identical to the original union. |
| `ref` | Original views, refit in the same environment for the replication gate and paired contrasts. |

**Monotonicity rule:** information available at a cut remains available at subsequent cuts. In tabular summaries for `strike_frozen`, the `around` columns (snapshot, mean, and range) at cuts `> 0` are computed exclusively over the `k <= 0` slots already released at the cut; for cuts `>= +0.2 s`, this coincides with the `around` columns available at strike. The ball block at cuts `> 0` is frozen to cut `0`.

In the sequence representation `(N, 14, 66)`, arms are implemented as pure masks over the cut tensor: zeroing both value and mask channels for ball and `around` at all slots (`players`) or at slots `k > 0` (`strike_frozen`), and emitting time channels only where at least one arm observation remains valid. The `924`-column flattened shape is preserved.

## Global Study (`20261124-ballfree-global-01`)

Read-only reference: `20261101-grouped-baselines-01` and its frozen baseline protocol.

- Primary cohort: `common_quality` (`10,147` crosses, `1,037` matches), target `success`, seven cuts, identical outer and inner match-grouped folds.
- Estimators, preprocessing, seeds, and nested calibration from the frozen reference code (`baselines.py`, hash-matched to the reference run).
- Views: `fields_noaround` (`75` columns, `players` arm), `union_strikefrozen` (`strike_frozen` arm), `fields_ref`, and `union_ref`.
- Declared deviation: XGBoost runs on CPU whereas the reference used CUDA; therefore `fields_ref` and `union_ref` are refit on CPU and all XGBoost contrasts use these CPU refits.
- **Replication gate:** logistic regression on `fields_ref` and `union_ref` must reproduce the saved reference predictions across all seven cuts within `max|Δp| <= 1e-4` and `|ΔAUC| <= 1e-4`. CPU-vs-CUDA differences for XGBoost are reported transparently.
- Uncertainty: the `1,000` saved match-level cluster bootstrap resamples (`bootstrap_pools/a73782db1fbf91c3.npz`).

Contrasts per estimator (calibrated ROC AUC and Brier score, paired 95% CI):

1. Full curve of each view across all seven cuts.
2. Each cut minus strike, per view.
3. `union_ref - union_strikefrozen` at `+0.2`, `+0.4`, and `+0.6 s`.
4. `union_strikefrozen - fields_noaround` across all seven cuts.
5. `fields_ref - fields_noaround` across all seven cuts.
6. XGBoost minus logistic regression, per view and cut.

## Premier League Holdout Study (`20261124-ballfree-pl-01`)

Read-only reference: `20261101-pl-four-cut-01` and its frozen protocol.

- Train: Premier League `2023/24` (`2,877` crosses / `293` matches); test: Premier League `2024/25` (`3,987` crosses / `374` matches); cuts `-0.2`, `0`, `+0.2`, and `+0.6 s`; identical IDs, inner split maps, and selection rotations.
- Logistic regression on `sequence_tabular`, `summary_matched`, and the `visibility_time` control, using candidates `C ∈ {0.1, 1.0}`, `ObservedScaler`, sigmoid calibration, and seeds from the reference protocol (no Transformer in this run).
- Arms: `ref`, `players`, and `strike_frozen`. In `summary_matched` under `strike_frozen`, the `around` snapshot comes from the tensor restricted to `k <= 0`, per the monotonicity rule.
- **Replication gate:** `ref` must reproduce, across all `12` logistic cells, the selected candidates in every rotation, training OOF scores, calibrators, and saved external predictions within `max|Δp| <= 1e-4` and `|ΔAUC| <= 1e-4`.
- Save raw and calibrated training OOF scores by cut, view, and arm (required downstream for the early-emission rule).
- Uncertainty: the `1,000` saved match-level bootstrap resamples (`bootstrap_partida.npz`) from the reference run.

Contrasts (ROC AUC, Brier score, and log loss; calibrated is primary, raw is sensitivity):

1. Four time points per arm and view.
2. `0 -> +0.6 s` gain per arm and view.
3. Sequence minus summary-matched per cut and arm, and difference-in-gains (`ΔΔ`) per arm.
4. `ref - strike_frozen`, `ref - players`, and `strike_frozen - players` per cut and view.

## Common Rules

- **Gate before reading arms:** if replication fails, stop and report without fitting or inspecting the new arms.
- **Perturbation leakage test:** corrupt all ball and `around` values at `k > 0` in the inputs and verify that the `strike_frozen` feature matrices are bit-identical (`0.0` difference). For `players`, corrupt ball values at all slots.
- **Dual-route equivalence:** two independent construction paths for `strike_frozen` tabular matrices (cross-cut column composition vs. re-encoding from masked sequences) must agree exactly.
- No hyperparameter tuning beyond the pre-specified grid and no new arms added after viewing results. Any follow-up analysis is explicitly labeled exploratory.
- Environment: Python `3.12.14` (`numpy 2.5.3`, `pandas 3.0.6`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `xgboost 3.4.1`), matching the reference training package versions.

## Scope & Limitations

The arms measure predictive contribution conditioned on the evaluation design. `players` is immune to ball interpolation at every cut. At pre-strike cuts, `strike_frozen` and `ref` still receive commercial ball positions that may be interpolated toward the strike point (`31%` of cases in `-0.6` to `0 s`). Neither arm measures performance with real optical ball tracking. Smoothing of player tracks by the commercial provider remains uncertified in this protocol. Retrospective cohort selection, target definition, and test season match the reference protocols.

## Completion Criteria

1. Replication gates passed in both studies.
2. Perturbation leakage tests and dual-route equivalence checks passed.
3. Full OOF coverage, metrics, and paired contrasts computed with saved bootstrap pools.
4. Independent verification of feature matrices and summary metrics.
