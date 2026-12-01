# Protocol — Does Endpoint-Anchored Reconstruction Match a Measured Optical Ball?

> *English translation of the pre-registered research protocol frozen on 2026-11-24 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 24, 2026, prior to computing any outcomes or predictive comparisons (`20261124-dfl-reconstruction-01`).

## Research Question

On physically measured aerial ball flights, how close is a trajectory reconstructed solely from start position, end position, and flight duration (either a constant-velocity straight chord or a drag-adjusted chord) to the real measured ball during the first `0.2` to `0.6 s`? Do the discrepancies depend on which team makes the next touch, and does the reconstructed trajectory predict that touch better than the physically measured ball?

This study does not measure optical-ball accuracy on the commercial broadcast cohort; rather, it isolates on an independent public optical dataset what distinguishes a physically measured ball from an endpoint-anchored reconstruction.

## Data Source

[DFL Open Tracking & Event Dataset](https://doi.org/10.6084/m9.figshare.28196177) (Bassek et al., *Scientific Data* 12:195, 2025; CC-BY 4.0): `7` Bundesliga and 2. Bundesliga `2022/23` matches with `25 Hz` TRACAB Gen5 optical tracking (including 3D ball height `z`) and official match events. The source publication notes that raw tracking undergoes vendor outlier filtering and smoothing (without a published ball-accuracy spec) and that event timestamps exhibit annotation offset (`-0.37 ± 1.82 s` relative to authors' synchronization).

Because of event-timestamp offset, **flight timestamps are detected directly from tracking rather than event logs**. Event logs are used solely to tag crosses and verify completion labels.

## Prior Exploratory Checks Before Protocol Freeze

Inspected without labels or outcomes on a single match (`J03WOH`): XML schema; ball altitude and horizontal speed during aerial arcs (fitted vertical acceleration `10–11 m/s²` and monotonic horizontal deceleration); free-flight horizontal speed-change distribution (99.9th percentile `1.8 m/s` above `z = 3.5 m`); share of large impulses with a player within `1.5 m` (`92%–94%`); and detected aerial-kick counts (`147` flights). No reconstruction errors or outcome labels were computed prior to freezing.

## Flight Detection Rules

Per match half, given ball position `p(i)` at `25 Hz`:

1. Horizontal velocity change at frame `i`: `dv(i) = ||[p(i+2) - p(i)] - [p(i) - p(i-2)]|| * 25/2` (in `x, y` only).
2. **Contact:** active ball (`BallStatus = 1`), `dv >= 3.0 m/s`, nearest player within `2.0 m` horizontally, ball height `z <= 3.0 m`, and `dv` is a local maximum within `±3` frames.
3. **Flight:** interval between two consecutive contacts with continuous `BallStatus = 1`. If the ball becomes inactive before the next contact, the flight terminates at the last active frame and is marked out-of-play.
4. `t0` is the first contact frame, `t1` the terminating frame; `p0 = p(t0)`, `p1 = p(t1)`, `T = (t1 - t0)/25`, `D = ||p1 - p0||` (horizontal).
5. Kicker is the player nearest the ball at `t0`; receiver is the player nearest the ball at `t1`.

## Populations

- **P1 (primary — aerial kicks):** `z(t0) <= 0.5 m`, `max z >= 2.0 m`, `t1 - t0 > 15` frames (window open beyond `+0.6 s`, matching the primary manuscript cohort).
- **P2 (descriptive — open-play crosses):** flights of any height with `t1 - t0 > 15` whose kicker matches the `Player` of an open-play `Cross` event (`FromOpenPlay = true`) with `EventTime` within `5 s` of `t0` (1-to-1 nearest match).
- **P3 (sensitivity — all aerial flights):** same as P1 without the `z(t0) <= 0.5 m` ground-launch filter.

## Target Label

`success = 1` if the flight ends in contact with a teammate of the kicker; `0` if contacted by an opponent or out-of-play (analogous to the primary manuscript target).

## Experimental Arms

Horizontal ball position at cuts `k ∈ {5, 10, 15}` frames (`+0.2`, `+0.4`, `+0.6 s`):

- **`real`:** measured optical ball `p(t0 + k)`.
- **`line`:** constant-velocity chord `p0 + (p1 - p0) * k / (t1 - t0)` (the commercial linear reconstruction, and in plan view a drag-free parabola).
- **`drag`:** chord-aligned aerodynamic-drag profile `s(t) = ln(1 + κ v0 t) / κ`, where `v0 = (exp(κ D) - 1) / (κ T)` and `κ = ρ C_d A / (2 m) = 0.01326 m⁻¹` (`ρ = 1.2 kg/m³`, `C_d = 0.25`, `A = 0.038 m²`, `m = 0.43 kg`), with sensitivity at `C_d ∈ {0.15, 0.35}`.

## Pre-Specified Measurements

**A. Linearity check on measured ball.** Maximum coordinate-wise chord deviation `d_inf` with `1.05 cm` threshold (matching the commercial audit; DFL coordinates are stored to `1 cm`), reporting exact-linear shares over full flight and `[0, +0.6 s]`, plus fitted vertical acceleration on non-bouncing flights.

**B. Reconstruction error vs. measured ball** (per cut and arm): Euclidean position error; along-chord error (positive when the real ball leads the reconstruction) and lateral error; bearing difference `Δβ` between real displacement `p(t0+k) - p0` and the chord; implied lateral miss at landing `D * |sin Δβ|`; and ratio of real early speed to chord speed `D/T` (median, IQR, P90).

**C. Outcome dependence (descriptive):** Part B errors stratified by `success`, univariate ROC AUC of each discrepancy for `success`, and Spearman correlation between speed ratio and flight duration `T`.

**D. Paired predictive comparison.** Identical flights and splits, varying only the ball arm:
- **Feature set S1 (ball only):** start position `p0` and displacement to the cut, normalized so the kicking team attacks `+x`.
- **Feature set S2 (ball + players):** S1 plus, separately for teammates (excluding kicker) and opponents, minimum perpendicular distance to the ray emitted from `p0` along the arm's bearing (among players with ray projection in `[3 m, 70 m]`), and along-ray coordinate of that nearest player (defaulting to `30 m` distance and `0` projection if none eligible). Player positions come from the cut frame and are identical across arms.
- Start-only reference (`p0` only).
- Estimators (no tuning): logistic regression (`StandardScaler`, `C = 1`) and `HistGradientBoostingClassifier` (`max_depth=3`, `learning_rate=0.05`, `max_iter=200`, `l2_regularization=1`, `random_state=0`).
- Validation: Leave-One-Match-Out CV (`7` folds), evaluating pooled OOF ROC AUC.
- Uncertainty: `2,000` paired match-level bootstrap resamples across the `7` matches (fixed models). Because 7-cluster CIs are approximate, per-match contrasts and positive-match sign counts are always reported alongside CIs.

**Primary contrast:** `AUC(line) - AUC(real)` on feature set `S2`, gradient boosting (`HGB`), cut `+0.6 s`, population `P1`. All other combinations (`S1`, logistic regression, `+0.2/+0.4 s`, `drag`, `P3`) are secondary without multiple-testing adjustment. On `P2`, Part D is fit only if `n >= 200`; otherwise `P2` is restricted to Parts A–C.

## Reading Rules

- **Reconstruction carries outcome information beyond the measured ball:** primary contrast positive, 95% CI strictly above zero, and positive in at least `6/7` matches.
- **Equivalent within sample precision:** `|primary contrast| <= 0.01` with 95% CI contained inside `[-0.03, +0.03]`.
- **Inconclusive:** all other cases.

Conclusions apply to aerial kicks in DFL optical tracking; transferring conclusions to the commercial cross cohort is a hypothesis requiring separate protocols (see [BALLFREE_PROTOCOL.md](BALLFREE_PROTOCOL.md)).

## Validation Gates

1. **Conversion:** per-match frame counts must match Table 1 of Bassek et al. (2025) (total `1,002,644` frames).
2. **Detection (blocking):** at least `70%` of `Play` events with `Height = high` must match a detected flight (any duration/height) initiated by the same player within `5 s`; if below `70%`, stop and revise detection before inspecting outcomes.
3. **Label agreement (informative):** on flights matched to `Play` events, check agreement `>= 75%` between tracking-derived `success` and event `Evaluation` (`successfullyCompleted` vs. `unsuccessful`); report transparently without altering detection if below threshold.

## Declared Limitations

- Seven matches, five sharing the same home club (inter-match dependence beyond match-level bootstrap).
- DFL ball tracks undergo vendor smoothing without a published accuracy bound.
- Contact detection can miss soft touches or mistake a bounce near a player for a touch.
- Feature set `S2` is compact and does not replicate the paper's full spatial maps; a null result in Part D does not prove richer architectures would not exploit reconstruction artifacts.
- Different league, season, tracking system, and action mix than the primary cross cohort.
