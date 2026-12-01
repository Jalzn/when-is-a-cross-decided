# Addendum 02 — Post-Strike Chord Direction Without Closing-Event Speed

> *English translation of the pre-registered research protocol frozen on 2026-11-24 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 24, 2026, prior to fitting any of the new arms. Extends [BALLFREE_PROTOCOL.md](BALLFREE_PROTOCOL.md) and [Addendum 01](BALLFREE_PROTOCOL_ADENDO01.md). This is a post-hoc follow-up designed after observing the initial ball-free results (`20261124-ballfree-pl-01` and `20261124-ballfree-global-01`), on a test season already used during development.

## Hypothesis

A linear post-strike ball reconstruction supplies two distinct quantities already at the first post-strike sample:

- **Direction (bearing)** from strike toward the next touch point, which a real optical tracker would approximate within the first tenths of a second;
- **Chord speed** `D/T` (distance to the next touch divided by total flight duration), which is not the launch speed of the kick and depends directly on the future closing-touch timestamp.

This addendum measures how much of the reconstructed line's predictive gain survives when only the chord direction is retained while chord speed is removed.

## Experimental Arms

Premier League study (`2023/24` train, `2024/25` test), logistic regression, identical harness, candidates, inner rotations, scaler, calibrator, and seed as the main protocol. Views: `sequence_tabular` and `summary_matched`. Cuts: `+0.2 s` and `+0.6 s` (at cuts up to strike, the new arms are identical to `strike_frozen` and are not refit).

| Arm | Post-strike ball `(x, y)` slots | Post-strike `around` summaries |
|---|---|---|
| `strike_frozen` (reference) | zeroed | zeroed |
| `line_xy` (new comparator) | as in `ref` | zeroed |
| `line_dir` (new) | same direction, fixed constant speed `v0` | zeroed |
| `ref` (reference) | as in `ref` | as in `ref` |

- **`line_dir`:** anchor is the first slot with a valid ball position at `k >= 0`; direction is the unit vector from the anchor to the next valid post-strike slot; every subsequent valid slot receives `anchor + direction * v0 * (t_k - t_anchor)`. Masks and timestamps match `ref`. If fewer than two valid slots exist in `k >= 0`, or displacement is zero, the row is left unchanged.
- **`v0`:** median first-step post-strike speed across training crosses with valid `k = 0` and `k = 1` (`17.893885990262138 m/s`). Uses neither labels nor test data. As a single global scalar shared across all rows, it is held constant across inner rotations.
- **`line_xy`:** serves strictly as the matched comparator without `around` summaries, since `around` channels are evaluated around the original line coordinates (which encode speed) and cannot track `line_dir` without recomputing spatial maps.
- In `summary_matched`, the `around` snapshot follows the `strike_frozen` rule.

No additional arms, estimators, cuts, or noise levels are included in this addendum.

## Pre-Inspection Verification Checks

1. **Replication gate:** refit `ref` and `strike_frozen` must reproduce the calibrated external predictions of `20261124-ballfree-pl-01` within `max|Δp| <= 1e-4` across all eight cells.
2. **Speed invariance:** rescaling each row's post-strike displacement by a random factor in `[0.3, 3.0]` must leave the `line_dir` tensor unchanged (tolerance `1e-9`).
3. **Dual-route construction:** vectorized and row-by-row constructions of `line_dir` must coincide (tolerance `1e-9`), with direction preserved and speed equal to `v0` in all modified slots.
4. **Pre-strike identity:** at the strike cut (`0 s`), `line_xy` and `line_dir` tensors must be identical to `strike_frozen`.

If any check fails, the new arms are not inspected.

## Contrasts & Reading Rule

Calibrated test ROC AUC and Brier score, with paired 95% CIs over the `1,000` saved match-level bootstrap resamples at `+0.2 s` and `+0.6 s` in both views:

- `line_xy - strike_frozen`: total contribution of reconstructed post-strike line positions;
- `line_dir - strike_frozen`: contribution of direction alone;
- `line_xy - line_dir`: incremental contribution of closing-event speed `D/T`;
- `ref - line_xy`: incremental contribution of post-strike `around` summaries;
- Direction share `(line_dir - strike_frozen) / (line_xy - strike_frozen)`, with bootstrap CI.

**Primary readout:** `sequence_tabular` at `+0.6 s`, calibrated ROC AUC.

| Outcome | Interpretation |
|---|---|
| `line_dir - strike_frozen` excludes zero and `line_xy - line_dir` includes zero | Gain from the reconstructed line comes from direction |
| `line_dir - strike_frozen` includes zero and `line_xy - line_dir` excludes zero | Gain from the reconstructed line comes from closing-event speed |
| Any other outcome | Both components contribute; report the direction share |

All outcomes are recorded regardless of direction.

## Declared Limitations

- The chord direction points directly to the exact future touch location; a real aerial kick curves, decelerates, and carries measurement noise, which this test cannot quantify. A favorable direction result supports—but does not prove—equivalence to real ball tracking.
- Arms were defined after inspecting the initial ball-free results, without multiple-testing adjustments.
- Restricted to the Premier League holdout and logistic regression.
- Does not dictate which curve appears as the main manuscript figure.

## Deliverables

Self-contained run (`20261124-ball-direction-01`) with code, predictions, verification checks, metrics, and paired contrasts.
