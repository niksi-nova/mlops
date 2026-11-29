# Training code map

For each of the 7 models: where it is built, where its hyperparameters
come from, how it is evaluated, its W&B artifact name, and the one
command/file to open for the professor. All file paths and line numbers
below were verified against the repository (branch `phase3-extra-metrics`).

To train all 7 models from scratch: `uv run python -m src.models.train`
(reads `params.yaml`'s `train:` section, writes `models/*.joblib` and
`reports/train_metrics.json`). To re-run final test evaluation on the
already-trained models: `uv run python -m src.models.evaluate`.

| # | Model | Family | Built/trained in | Hyperparameters from (`params.yaml`) | W&B artifact |
|---|-------|--------|-------------------|----------------------------------------|--------------|
| 1 | `global_median` | Baseline (constant) | `src/models/baselines.py:16` `GlobalMedianRegressor`; trained via `src/models/train.py:144` `train_global_median()`, called at `train.py:340-343` | none (predicts the train-split median unconditionally) | `delhi-global_median` |
| 2 | `typical_baseline` | Baseline (historical column lookup) | `src/models/baselines.py:28` `ColumnLookupRegressor`; trained via `src/models/train.py:154` `train_column_lookup()`, called at `train.py:345-348` with `column="typical_segment_hour_s"` | none (looks up a pre-computed per-segment/hour typical time) | `delhi-typical_baseline` |
| 3 | `recent_buses_baseline` | Baseline (recent-buses column lookup) | same `ColumnLookupRegressor`; called at `train.py:350-353` with `column="prev3_median_tt_s"` | none | `delhi-recent_buses_baseline` |
| 4 | `ridge` | Linear (L2-regularised, log1p target) | `src/models/train.py:164` `train_ridge()`, called at `train.py:355-359` | `params.yaml` → `train.ridge.alpha` | `delhi-ridge` |
| 5 | `random_forest` | Tree ensemble (bagging, log1p target) | `src/models/train.py:187` `train_random_forest()`, called at `train.py:361-367` | `params.yaml` → `train.random_forest.{n_estimators,max_depth,min_samples_leaf}` | `delhi-random_forest` |
| 6 | `lightgbm_l2` | Gradient boosting (L2 objective, log1p target) | `src/models/train.py:236` `train_lightgbm()`, called at `train.py:369-375` with `log_target=True` | `params.yaml` → `train.lightgbm_l2.*` (default L2 objective) | `delhi-lightgbm_l2` |
| 7 | `lightgbm_l1` | Gradient boosting (L1 objective, raw-space target) | same `train_lightgbm()`, called at `train.py:377-383` with `log_target=False` and `objective: l1` | `params.yaml` → `train.lightgbm_l1.*` (hyperparameters chosen from W&B sweep `7rcgds9b`, best run `sgvxdy1i` — see the comment above that block in `params.yaml`) | `delhi-lightgbm_l1` |

All 7 are trained and compared in `src/models/train.py::main()` (lines
323-420): each call goes through `run_and_log()` (not shown above, wraps
training with a per-model W&B run and `joblib.dump`), is evaluated on the
validation split with `regression_metrics()` (`train.py:80-91`), and
written to `reports/train_metrics.json`. The winner (`best_model`, lowest
`val_mae`) and a hand-picked floor (`best_baseline`, via
`select_best_baseline()`) are recorded there for `evaluate.py` to reuse.

Final test-set evaluation of all 7 (never used to re-pick the winner) is
in `src/models/evaluate.py::main()` (lines 262-423), which loads every
`models/<name>.joblib` via `models/model_index.json`
(`evaluate.py:79-80`) and predicts with `evaluate.py:86-98` `predict()`.

The extra metrics in this PR (RMSE, R2, median/P90 absolute error, WAPE,
mean error) are computed for all 7 models, on both validation and test, by
`src/models/compute_extra_metrics.py`, which reuses this exact same
model-loading and `predict()` code path — see
[`docs/evaluation_metrics.md`](evaluation_metrics.md) for what each metric
means and [`docs/design_decisions.md`](design_decisions.md) for why.

## "Show me the code of this model"

| Model | One file/command to open |
|---|---|
| `global_median` | `src/models/baselines.py` (`GlobalMedianRegressor`, line 16) |
| `typical_baseline` / `recent_buses_baseline` | `src/models/baselines.py` (`ColumnLookupRegressor`, line 28) |
| `ridge` | `src/models/train.py:164` (`train_ridge`) |
| `random_forest` | `src/models/train.py:187` (`train_random_forest`) |
| `lightgbm_l2` / `lightgbm_l1` | `src/models/train.py:236` (`train_lightgbm`) |
| All 7, end to end | `uv run python -m src.models.train` |
