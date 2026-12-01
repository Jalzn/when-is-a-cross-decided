# Protocol — Multi-Feed and Multi-Play Ball Trajectory Linearity Audit

> *English translation of the pre-registered research protocol frozen on 2026-11-28 (all hypotheses, definitions, sample filters, and decision rules preserved faithfully; internal workspace log links omitted for standalone release).*

Frozen on November 28, 2026, prior to downloading public feeds or running any audit (`20261128-multifeed-audit-01`). Executed on CPU without modifying any prior runs.

## 1. Research Question

Is the exact constant-velocity linear interpolation observed in post-strike ball trajectories of the commercial broadcast tracking feed (`91.2%` of full cross windows and `99.1%` over `0 -> +0.6 s` in `20261124-ball-interpolation-audit-01`):

1. specific to **crosses**, or does it also occur across **non-cross aerial passes** in the same commercial feed?
2. specific to **one provider**, or does it appear in an **independent public broadcast tracking feed** (SkillCorner Open Data) as well as **public optical tracking feeds** (DFL / TRACAB Gen5 and Metrica Sports Open Data)?

## 2. Data Sources

1. **Commercial broadcast feed — crosses (reference):** frozen audit `20261124-ball-interpolation-audit-01` (`10,274` open cross windows).
2. **Commercial broadcast feed — multi-play audit (raw):** two full raw matches (`match_A.jsonl.bz2` and `match_B.jsonl.bz2`, read-only), partitioning inter-event segments with duration `> 0.6 s` into:
   - **Non-cross aerials** (`max_z >= 2.0 m`, excluding cross events);
   - **Cross-initiated aerials** (`max_z >= 2.0 m`);
   - **Ground passes** (`max_z < 0.3 m`).
3. **SkillCorner Open Data (second broadcast tracking feed, MIT License):** `https://github.com/SkillCorner/opendata` (all available matches with `tracking_extrapolated.jsonl` and `dynamic_events.csv`).
   - Document explicitly: sampling rate (`Hz`), coordinate storage precision, presence of ball `is_detected` flag, and share of detected vs. extrapolated/missing frames.
   - Audit flight/pass segments open beyond `+0.6 s` defined by available possession/pass events.
4. **Metrica Sports Open Data (second optical tracking feed, `25 Hz`):** `https://github.com/metrica-sports/sample-data` (Sample Games 1, 2, and 3).
   - Audit pass segments with duration `> 0.6 s` (separating long passes `>= 20 m` as an aerial proxy since Metrica omits `z`, alongside all passes `> 0.6 s`).
5. **DFL / TRACAB Gen5 (first optical tracking feed, reference):** frozen results from `20261124-dfl-reconstruction-01` (`958` aerial kicks; `12,245` all flights `> 0.6 s`).

## 3. Unified Geometric Criterion (Pre-Specified)

For any horizontal ball trajectory segment $b(t) = (x(t), y(t))$ between start frame $t_0$ and end frame $t_1$ (with $t_1 - t_0 > 0.6\text{ s}$ and at least `4` valid samples):

$$d_\infty = \max_{t \in [t_0, t_1]} \max\left(|x(t) - \hat{x}(t)|,\ |y(t) - \hat{y}(t)|\right)$$

where $\hat{b}(t) = b(t_0) + \frac{t - t_0}{t_1 - t_0}(b(t_1) - b(t_0))$ is the constant-velocity chord connecting the endpoints.

- **Primary tolerance:** $\tau = 1.05\text{ cm}$ (`0.0105 m`), matching the original audit (calibrated to `1 cm` coordinate storage precision).
- **Mandatory precision sensitivity:** report shares at $\tau = 2.5\text{ cm}$ and $\tau = 5.0\text{ cm}$, plus **median (P50) and P10/P90 quantiles** of $d_\infty$ (in meters), ensuring rounding or frame-rate differences never mask or exaggerate linearity.
- Evaluate both the **full segment** ($t_0 \to t_1$) and the **early prefix** ($t_0 \to t_0 + 0.6\text{ s}$).
- On SkillCorner, explicitly stratify segments where the ball is flagged **not detected (`is_detected == False`)** vs. **detected (`is_detected == True`)**.

## 4. Validation Gates & Reading Criteria

1. **Replication gate (raw commercial feed):** reproduce the exact counts from `20261124-raw-ball-check-01` across the 2 raw matches (`516` aerial segments, `986` ground segments, `20` cohort crosses) prior to reporting non-cross aerial linearity.
2. **Provenance:** record repository commit / SHA-256 checksums for all downloaded SkillCorner and Metrica files.
3. **Reading:** purely descriptive and transparent — report the exact empirical behavior of each feed (exact linear interpolation, missing/NaN gaps, spline smoothing, or physical drag-decelerated curved flight). No predictive models are fit in this run.
4. **Preservation:** do not modify any prior audit or DFL run artifacts.
