# Addendum 05 — Multi-League Pre-Strike Replication, Home/Away Control, and Tactical Map

> *English translation of the pre-registered research protocol frozen on 2026-11-28 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 28, 2026, prior to any computation. Target run: `20261128-strike-multileague-01`. Extends Part B of [Addendum 04](BALLFREE_PROTOCOL_ADENDO04.md) (`20261125-strike-decision-01`) across all competitions in the global cohort without fitting any new models or calibrators.

## 1. Research Question

Do the applied pre-strike findings from the `2024/25` Premier League holdout (separation in completion and five-second shot rates between extreme score bands; stronger club-level consistency for situation selection than for outcome residuals) replicate across all other available competition seasons, survive a Home vs. Away control, and produce a stable attacking-third spatial map?

## 2. Frozen Read-Only Inputs (Zero New Training)

- **Calibrated out-of-fold strike-time predictions (`p0p0`):**
  - **Primary global source (sequence LR, `10,147` crosses, `5` match-grouped outer folds):** `G__p0p0__ref__lr__sequence_tabular` from `20261124-ball-arms-all-01` (identical to `strike_frozen` at `p0p0`, as no post-strike inputs exist at strike).
  - **Global sensitivity (98-summary LR, `10,147` crosses):** `common_quality__success__union_ref__logreg__p0p0` from `20261124-ballfree-global-01`.
  - **Premier League `2024/25` temporal holdout reference:** `20261125-strike-decision-01` (for cross-check consistency).
- **Metadata, club IDs, Home/Away status, coordinates, and strike-frame descriptors:** derived tables across `premier-league/2023-2024`, `premier-league/2024-2025`, `brasileirao/2023`, `champions-league/2023-2024`, and `bundesliga/2025-2026`, together with the saved global match-level bootstrap pools (`20261101-grouped-baselines-01`).

## 3. Pre-Specified Analyses

### A. Cross-Competition Replication
Analyze each of the four competition seasons with sufficient volume (`N >= 800`) separately:
1. **Premier League `2023/24`**
2. **Premier League `2024/25`**
3. **Brasileirão `2023`**
4. **UEFA Champions League `2023/24`**
*(Bundesliga `2025/26`, with ~`262` crosses / `23` matches, enters the pooled global cohort and descriptive notes only, without club-level ranking.)*

Within each competition season and globally:
- Partition crosses into **5 quintile bands** of the calibrated strike-time score (`p0p0`), reporting both leak-free training-fold band edges and explicit global quintiles.
- Measure per band: **completion rate** (`success`), **five-second shot rate** (`shot_in_window`), `Band 5 - Band 1` difference with 95% CI from `1,000` match-level bootstrap resamples, and strike-time ROC AUC for both `success` and `shot_in_window`.

### B. Club-Level Consistency, Home/Away Split, and Year-over-Year Persistence
For full domestic league seasons (`PL 2023/24`, `PL 2024/25`, `Brasileirão 2023`, requiring `>= 20` matches and `>= 60` crosses per club; UCL sensitivity restricted to clubs with `>= 6` matches):
1. **Chronological split-halves** (odd vs. even matches per club) and **`1,000` random splits** (seed `20261128`): Spearman rank correlation ($\rho$) across clubs for:
   - mean strike-time score (situation quality);
   - bottom-band share;
   - outcome residual (observed completion minus predicted score);
   - raw observed completion rate.
2. **Home vs. Away control:** Spearman correlation between each club's mean pre-strike score at **Home** vs. **Away** (and the same for residuals). If club differences were a stadium-geometry artifact, Home–Away correlation would collapse; if they reflect persistent team style, it remains positive.
3. **Premier League year-over-year persistence:** across the `17` clubs appearing in both `PL 2023/24` and `PL 2024/25`, compute year-over-year Spearman $\rho$ (and Pearson $r$) for mean pre-strike score vs. residuals and raw completion rate.
4. **Between-club variance decomposition:** fraction of observed between-club residual variance accounted for by expected finite-sample binomial sampling noise versus situation-selection variance.

### C. Pre-Strike Spatial Map (Attacking Third)
Across all `10,147` global crosses (coordinates normalized to attack in `+x`, lateral coordinate folded to `|y|` for left/right symmetry):
- `5 m × 5 m` attacking-third spatial grid (distance to attacked byline × distance to goal axis, minimum `30` crosses per cell) plus a **byline-distance band × box numerical balance** (`teammates_in_box - opp_outfield_in_box`) matrix.
- Report per cell: sample count $N$, mean pre-strike score, observed completion rate, and five-second shot rate.

## 4. Reading Criteria & Limitations

- Replication is judged **consistent** if across all three domestic leagues (`PL 23/24`, `PL 24/25`, `Brasileirão 23`): (i) `Band 5 - Band 1` 95% CIs exclude zero for both completion and five-second shots, and (ii) split-half and Home/Away $\rho$ for mean pre-strike score are substantially positive and exceed residual $\rho$.
- **Mandatory caveats:** global predictions are match-grouped cross-validation OOF scores (mixed seasons inside outer training folds, not a prospective holdout); always distinguish global OOF from the Premier League temporal holdout.
- **Execution:** run bootstraps and aggregations on the compute node or with strict CPU thread limits (`OMP_NUM_THREADS=2`).
