# Addendum 04 — Ball-Free Early-Emission Rule and Pre-Strike Decision Score

> *English translation of the pre-registered research protocol frozen on 2026-11-25 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 25, 2026, prior to computing any of the results below. Extends [BALLFREE_PROTOCOL.md](BALLFREE_PROTOCOL.md) and Addenda [01](BALLFREE_PROTOCOL_ADENDO01.md)–[03](BALLFREE_PROTOCOL_ADENDO03.md). This is a post-hoc analysis on a test season already used during development.

No new models or calibrators are fit. All calculations use saved predictions and local derived tables on CPU.

## Prior Knowledge at Protocol Freeze

- ROC AUC by cut and arm and `0 -> +0.6 s` waiting gains from `20261124-ballfree-pl-01` and `20261124-ball-arms-all-01`.
- Early-emission rule performance with the reconstructed commercial ball (`20261108-early-decision-01`): `0.229 s` mean time saved at a Brier cost of `+0.00327`.
- Completion rates in the extreme quintiles of the strike-time score defined on the test set: `29.1%` vs. `47.7%`.

Not previously inspected: the early-emission rule under ball-free arms, five-second shot rates across score bands, tactical situation descriptors by score band, or any team-level results.

## Common Inputs

- Premier League holdout predictions from `20261124-ballfree-pl-01`: logistic regression (`sequence_tabular`), `2023/24` train (`2,877` crosses, `293` matches, OOF predictions) and `2024/25` test (`3,987` crosses, `374` matches, external test predictions).
- Uncertainty: the `1,000` saved match-level bootstrap resamples from `20261101-pl-four-cut-01` (`bootstrap_partida.npz`), paired across conditions (2.5th and 97.5th percentiles), conditional on fixed models, calibrators, thresholds, and splits.

## Part A — Early-Emission Rule Without Post-Strike Ball (`20261125-early-rule-ballfree-01`)

**Rule.** Identical to the original early-decision protocol (`20261108-early-decision-01`):

1. Confidence `c = max(p, 1 - p)` from calibrated probability `p`. On training OOF predictions, `t0` is the `0.75` linear quantile of `c` at strike (`0 s`). Emit at strike if `c >= t0`.
2. Among remaining crosses, `t2` is the `max(0, 1 - 0.25 * N / N_remaining)` linear quantile of `c` at `+0.2 s`. Emit at `+0.2 s` if `c >= t2`. All remaining crosses emit at `+0.6 s`.
3. Apply fixed training thresholds `(t0, t2)` to the test set (inclusive inequalities, no tolerance, no coverage adjustment; binary decision at `p >= 0.5`).

Thresholds are computed separately for each arm using that arm's training OOF predictions only.

**Arms.** `strike_frozen` is primary (ball and `around` summaries frozen at strike; curve `0.581 -> 0.618`); `players` is sensitivity (player channels only); `ref` serves as the replication gate.

**Replication gate.** `ref` must reproduce the original run: thresholds within `1e-4`, test emission counts within `5` cases per stage, and primary Brier contrast within `1e-4` (tolerances reflect cross-machine refit precision `max|Δp| <= 1e-4`). If the gate fails, ball-free arms are not read.

**Estimands.**

- Primary: calibrated Brier score of the early-emission rule minus calibrated Brier score of fixed emission at `+0.6 s`, under `strike_frozen` (positive = probabilistic cost).
- Mandatory companion metrics: mean effective time saved relative to `+0.6 s`, emission share by stage, and early coverage (effective time computed from each match's frame rate, as in the original protocol).
- Secondary (unadjusted for multiplicity): ROC AUC, log loss, and binary error vs. each fixed cut; outcome composition by stage; identical metrics under `players`; raw probabilities under the same stopping times.
- Cross-arm contrast: paired Brier cost under `ref` minus Brier cost under `strike_frozen`.

**Decision rules.**

- *"Early emission incurs a probabilistic cost without the post-strike ball"* if the primary 95% CI lies strictly above zero.
- *"Cost not demonstrated"* if the primary 95% CI includes zero (no equivalence margin; does not assert zero cost).
- *"The cost is smaller without the ball than with the reconstructed line"* if the cross-arm contrast 95% CI lies strictly above zero.

## Part B — Pre-Strike Crossing Decision Score (`20261125-strike-decision-01`)

**Score.** Calibrated strike-time probability (`ref`, cut `0 s` — identical to `strike_frozen` at strike, using zero post-strike information) on the `3,987` Premier League `2024/25` test crosses.

**Bands.** Five bands defined by the `20th`, `40th`, `60th`, and `80th` percentiles of calibrated training OOF scores applied to the test set (sensitivity: test-set quintiles).

**B1. Outcomes by band.** Sample size, mean predicted probability, cross completion rate (`success`), and five-second shot rate (`shot_in_window`, secondary target). Top-minus-bottom band difference (`Band 5 - Band 1`) for both rates, plus ROC AUC of the strike-time score for `shot_in_window` (external readout, as the model was trained for `success`).

**B2. Strike-frame tactical descriptors.** Computed without labels from derived tracking tables at the strike frame:

- Distance from cross origin to the attacked byline and to the central goal axis;
- Teammates inside the attacked penalty box (excluding the crosser);
- Opposing outfield players inside the box (excluding the goalkeeper) and box numerical balance (`teammates - opponents`);
- Distance from the crosser to the nearest opponent;
- Set-piece share.

Penalty box: `16.5 m` from the attacked byline and `20.16 m` on each side of the goal axis (pitch length from match metadata). Attacked goal is identified by the opposing goalkeeper's side at strike (or cross origin side if goalkeeper is absent). Report means and `Band 5 - Band 1` differences with CIs (medians descriptive only). Purely associative; no causal claim.

**B3. Team profiles.** Per crossing team in the test season: cross volume, mean pre-strike score, shares in bottom and top bands, observed completion rate, and residual (`observed - predicted`).

Split-half consistency: each team's matches ordered chronologically (odd vs. even matches); Spearman correlation across teams for mean score, bottom-band share, and residual. Sensitivity: `1,000` random match split-halves per team (seed `20261125`), reporting median and 2.5th–97.5th percentiles (describing split-half dispersion, not a sampling confidence interval).

**Decision rules.**

- *"Strike-time separation generalizes to five-second shots"* if the `Band 5 - Band 1` shot-rate 95% CI excludes zero.
- *"Situation selection distinguishes teams in this season"* if chronological split-half Spearman `rho >= 0.5` for mean score AND the 2.5th percentile of random splits is `> 0`; otherwise *"not demonstrated"*.
- Residuals are reported with the same computation without a pass/fail rule (low stability does not prove absence of skill).
- B2 is descriptive.

## Declared Limitations

- Does not establish that withholding a cross would have yielded higher value: the non-crossing counterfactual is unobserved.
- Completion is an event-based proxy; `shot_in_window` uses the paper's five-second post-cross window.
- Single test season previously used during development, with overlapping clubs and players from training.
- With `20` clubs, split-half correlations are noisy, motivating the dual-criterion threshold.
- Pre-strike ball coordinates come from the commercial smoothed field; at cut `0 s` they depend only on events up to strike, not on the closing touch.
- No additional thresholds, cuts, arms, or estimators are permitted in this addendum.
