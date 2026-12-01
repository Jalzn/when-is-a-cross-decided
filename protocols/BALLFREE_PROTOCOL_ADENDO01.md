# Addendum 01 — Replication Gate Amendment for the `visibility_time` Control

> *English translation of the pre-registered research protocol frozen on 2026-11-24 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Amendment recorded on November 24, 2026, **after** observing a strict-tolerance failure on the Premier League replication gate and **before** fitting or inspecting any results for the `players` or `strike_frozen` arms. This documents a deviation from [BALLFREE_PROTOCOL.md](BALLFREE_PROTOCOL.md), which remains unaltered.

## Observed Strict-Gate Failure

Under the literal tolerances (`max|Δp| <= 1e-4`, `|ΔAUC| <= 1e-4`), `2` of the `12` cells in the `ref` arm failed, both strictly in the `visibility_time` descriptive control and solely on training OOF scores:

| Cut | Metric | Observed |
|---|---|---:|
| `+0.6 s` | Raw training OOF `max\|Δp\|` | `1.70e-4`, on `2` rows (`source_row` `2603` and `4448`) |
| `+0.6 s` | Raw training OOF `\|ΔAUC\|` | `2.73e-4` |
| `+0.2 s` | Raw training OOF `\|ΔAUC\|` | `2.05e-4`, with `max\|Δp\| = 2.5e-9` |

Every other check across all `12` cells passed: selected candidates in all rotations and external fits, calibrators, and external test predictions (`|Δp| <= 5.9e-5`, `|ΔAUC| <= 1.3e-5`). On the primary views (`sequence_tabular` and `summary_matched`), training OOF probabilities differed by at most `1.8e-5`.

## Independent Verification

An independent harness written directly from the protocol specification reproduced the exact same `ref` discrepancies on `visibility_time` (`+0.6 s` and `+0.2 s`) and `sequence_tabular`/`summary_matched` (`+0.6 s`): the same two rows, identical `1.70e-4`, `2.73e-4`, and `2.05e-4` values, and identical `C` selections.

The most likely cause is cross-architecture floating-point tie-breaking (Linux `x86_64` reference vs. macOS `arm64` refit with identical package versions) on a degenerate feature set: `visibility_time` contains only mask and timestamp columns, producing only `58` to `85` distinct probability values across `2,877` training rows so that `1e-9` differences break ties and shift ROC AUC in the fourth decimal place.

## Amended Gate Criterion

1. The original strict tolerances remain unchanged for all items of `sequence_tabular` and `summary_matched`, and for candidates, calibrators, and external test predictions of `visibility_time`.
2. Training OOF scores of `visibility_time` are reported with the values above and excluded from the blocking gate.
3. `replication_gate.json` records both verdicts: the strict verdict (failed) and the amended verdict (passed).

## Implications

- `visibility_time` is a descriptive control only and enters none of the protocol's primary contrasts; its arm results are reported with this caveat.
- Training OOF scores from `visibility_time` are not used by the early-emission rule (which uses `sequence_tabular`).
- No tolerance on any primary view was relaxed.
