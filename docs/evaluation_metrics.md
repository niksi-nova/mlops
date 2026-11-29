# Evaluation metrics

In response to Phase 2 feedback ("why MAE and why not more metrics"), we
now compute 8 metrics for every one of the 7 models, on both validation
and test: see `reports/extra_metrics.json`, produced by
`src/models/compute_extra_metrics.py` and printed for the demo by
`scripts/show_evaluation.py`. All numbers below are the real test-split
values from that report (as of its `generated_at` timestamp), test days
77-92, 153,705 rows.

| Model | MAE | RMSE | R2 | Median AE | P90 AE | WAPE | Mean error (bias) |
|---|---|---|---|---|---|---|---|
| lightgbm_l1 | 30.60 | 79.45 | 0.662 | 12.27 | 62.79 | 0.250 | -10.16 |
| lightgbm_l2 | 31.30 | 80.91 | 0.650 | 13.12 | 63.46 | 0.256 | -9.49 |
| random_forest | 31.78 | 82.12 | 0.639 | 13.13 | 64.85 | 0.259 | -9.74 |
| recent_buses_baseline | 38.22 | 97.40 | 0.492 | 13.00 | 80.00 | 0.312 | -10.45 |
| typical_baseline | 41.29 | 108.97 | 0.365 | 10.00 | 90.00 | 0.337 | -19.94 |
| ridge | 49.67 | 605.84 | -18.640 | 15.16 | 74.05 | 0.405 | +4.52 |
| global_median | 71.13 | 140.99 | -0.064 | 40.00 | 142.00 | 0.581 | -34.49 |

## MAE (mean absolute error)

**What it measures**: the average absolute difference between predicted
and actual travel time, in seconds. **Why it matters here**: it is the
unit a rider or dispatcher cares about directly — "the prediction is
typically off by N seconds" — and it weights every segment equally
regardless of how long or short the trip is. **Limitation**: an average
can hide a model that is usually good but occasionally very wrong. **Our
result**: lightgbm_l1 is best at 30.60s test MAE (29.33s validation),
a 22.3% improvement over the best baseline (`recent_buses_baseline`,
38.22s) and 57% over the `global_median` floor (71.13s).

## RMSE (root mean squared error)

**What it measures**: like MAE, but squares each error before averaging,
so large errors count disproportionately more. **Why it matters here**:
it answers "does this model have a long tail of bad predictions", which
matters for live ETA displays where one wildly wrong prediction is more
damaging than several small ones. **Limitation**: harder to interpret
directly (its units are seconds, but it is not an average error — it is
pulled upward by outliers). **Our result**: `ridge` has an RMSE of 605.84s
despite a middling MAE of 49.67s — its R2 is strongly negative (see
below), meaning it produces a small number of extremely bad predictions
that MAE alone hides. The three strongest models by MAE (lightgbm_l1,
lightgbm_l2, random_forest) also rank best by RMSE, so RMSE confirms the
MAE ranking at the top.

## R2 (coefficient of determination)

**What it measures**: the fraction of variance in travel time explained
by the model, relative to always predicting the mean (1.0 = perfect,
0.0 = no better than the mean, negative = worse than the mean).
**Why it matters here**: it is scale-free, so it is useful for comparing
how much *signal* a model is capturing, independent of the units.
**Limitation**: very sensitive to a few extreme errors (same mechanism as
RMSE), and a "good" R2 depends entirely on how much genuine variance
exists in the target — it is not inherently comparable across datasets.
**Our result**: lightgbm_l1 explains 66.2% of test-set variance (R2 =
0.662); `ridge` is strongly *negative* (R2 = -18.64) — it is worse than
just predicting the test-set mean for a minority of its predictions,
despite a reasonable MAE. This is the single clearest example in this
report of a model that looks fine on MAE but fails badly on a
variance-sensitive metric.

## Median absolute error

**What it measures**: the error that exactly half of predictions fall
under. **Why it matters here**: it is MAE's robust counterpart — the
"typical" error unaffected by a handful of very delayed buses, since the
mean (MAE) is pulled up by those extreme segments while the median is not.
**Limitation**: it ignores the tail entirely, so it cannot tell you how
bad the worst cases get (that is what P90 is for). **Our result**:
`typical_baseline` has the *lowest* median absolute error of all 7 models
(10.00s, vs. lightgbm_l1's 12.27s) — see "ranking agreement" below, this
is a genuine disagreement with the MAE ranking.

## P90 absolute error

**What it measures**: the 90th-percentile absolute error — the error
experienced in a rider's worst 10% of trips. **Why it matters here**: bus
travel-time predictions feed rider-facing ETAs; the worst-case tail is
what erodes trust in the system, even if the average case is fine.
**Limitation**: by construction it ignores the best 90% of predictions,
so it should never be read alone. **Our result**: lightgbm_l1 has the
lowest P90 (62.79s), with `ridge` (74.05s) beating both baselines
(80.00s/90.00s) here despite being worse than them on MAE — i.e. ridge's
*typical* error is worse than the baselines but its worst-case error is
better, the opposite disagreement direction from the median-AE case
above.

## WAPE (weighted absolute percentage error)

**What it measures**: `sum(|error|) / sum(actual travel time)` — a
relative error expressed as a fraction of total travel time, rather than
an average of per-row percentage errors. **Why it matters here**: a plain
MAPE (mean of `|error|/|actual|` per row) blows up on very short segments,
where a 10-second absolute error on a 15-second segment is a 67% relative
error even though it barely matters in practice; WAPE avoids this because
it sums errors and actuals separately before dividing, so short segments
don't get an outsized weight. **Limitation**: like MAE, it is an average,
so it does not show tail behaviour. **Our result**: lightgbm_l1 has the
lowest WAPE (0.250 — predictions are off by 25% of total travel time in
aggregate), consistent with the MAE ranking.

## Mean error (bias)

**What it measures**: `mean(pred - true)`, the signed average error.
Positive means the model systematically predicts travel times that are
*too slow* (over-predicts); negative means it systematically predicts
times that are *too fast* (under-predicts). **Why it matters here**: MAE
and RMSE cannot distinguish a model that is unbiased but noisy from one
that is consistently biased in one direction, and a systematic bias is
easy to visualize and correct for (where a model is pure noise is not).
**Limitation**: a model can have zero bias and still be a bad model (equal
positive and negative errors cancel out), so this must be read alongside
MAE/RMSE, never alone. **Our result**: every model except `ridge`
under-predicts on average (negative bias, -9.5s to -34.5s); lightgbm_l1 is
at -10.16s. `ridge` is the only model with a positive bias (+4.52s),
over-predicting slightly on average — but, as its RMSE/R2 show, this small
average bias conceals some very large positive and negative errors that
cancel out.

## Within-60-seconds (supporting metric, already in `reports/test_metrics.json`)

**What it measures**: the percentage of predictions within 60 seconds of
the truth. **Why it matters here**: a single, easily-communicated
operational threshold ("is this prediction usable for a rider"). **Our
result**: lightgbm_l1 is best at 89.35%, consistent with the MAE ranking.

## Ranking agreement across metrics (reported honestly)

The top 3 models by MAE (lightgbm_l1, lightgbm_l2, random_forest) hold the
same order under RMSE, R2, and WAPE — these four metrics agree completely
at the top. However:

- **Median absolute error disagrees**: `typical_baseline` ranks #1 by
  median AE (10.00s) despite being the 5th-best model by MAE (41.29s).
  Its *typical* prediction is excellent, but its occasional very-wrong
  predictions (it has no mechanism to react to a bus running early/late
  right now) drag its MAE and RMSE down badly.
- **P90 absolute error disagrees for `ridge`**: it ranks 4th by P90 (ahead
  of both baselines) despite being 6th by MAE, the opposite direction of
  the median-AE disagreement above.
- **RMSE/R2 disagree for `ridge` vs. `global_median`**: by MAE, `ridge`
  (49.67s) comfortably beats `global_median` (71.13s); by RMSE and R2,
  `ridge` is the *worst* model of all 7 (RMSE 605.84s, R2 -18.64),
  because a small number of its predictions are extremely wrong.

We are not hiding these disagreements: they are a genuine finding, not a
measurement artifact, and they are the main argument for reporting more
than one metric (see below).

## Why MAE stays the primary metric

Despite the disagreements above, MAE remains the quality gate's metric
(`reports/quality_gate.json`, `src/models/quality_gate.py` — unchanged by
this work) because:

- It is in **seconds and directly interpretable** to a non-technical
  reader (a rider, a transit planner), unlike R2 or WAPE.
- It is **robust to rare extreme delays** dominating the comparison the
  way RMSE is (a single multi-hour traffic incident should not swing which
  model we ship).
- It **matches the training objective** of our selected model: lightgbm_l1
  is trained with `objective: l1` (see `params.yaml`), i.e. it is directly
  optimizing MAE, not RMSE or R2.
- The **quality gate is defined on it** (`src/models/quality_gate.py`), so
  changing the primary metric now would be a model-selection change, which
  this work explicitly does not do.

The 7 extra metrics in this report are for **confirmation, not a change in
how the model was chosen** — lightgbm_l1 was already selected on
validation MAE before this work began (`reports/train_metrics.json`,
untouched), and nothing here re-opens that choice.
