# Design decisions (Phase 2 feedback, answered)

This document answers the Phase 2 feedback directly, with the real
numbers from this repository. Nothing here changes any model, the
registry, or the quality gate — see `docs/evaluation_metrics.md` and
`docs/training_code_map.md` for the supporting detail and code
references.

## 1. Why MAE, and why not more metrics

MAE is the quality gate's metric because it is interpretable in seconds,
matches our selected model's L1 training objective, and is robust to rare
extreme delays dominating model selection. We now also compute 7
additional metrics (RMSE, R2, median absolute error, P90 absolute error,
WAPE, mean error/bias, within-60s) for all 7 models on both validation and
test — see [`docs/evaluation_metrics.md`](evaluation_metrics.md) for what
each one measures, why it matters for bus travel-time prediction, and
where the models' rankings agree or disagree across metrics.

## 2. Why this split

**It is not exactly 70/15/15.** The actual split, computed from
`data/processed/{train,val,test}.parquet`:

| Split | day_index range | Rows | % of rows | % of 92 days |
|---|---|---|---|---|
| train | 1-61 | 606,967 | 67.3% | 66.3% |
| validation | 62-76 | 140,815 | 15.6% | 16.3% |
| test | 77-92 | 153,705 | 17.1% | 17.4% |

It is defined in `src/features/build_features.py::split_by_day()`
(lines 140-149), using the day ranges configured under `featurize:` in
`params.yaml` (`train_days: [1, 61]`, `val_days: [62, 76]`,
`test_days: [77, 92]`). Day boundaries, not row counts, are what we
actually control — row percentages differ slightly from day percentages
because different days have slightly different numbers of segment
observations.

**It is chronological, by whole days, not random:**

- Train only ever sees earlier days than validation, and validation only
  ever sees earlier days than test — the model is never trained on data
  from after the point it is evaluated on.
- No single day is split across two sets. All segment observations from
  one day_index land entirely in train, entirely in validation, or
  entirely in test.
- Validation is used for model selection and tuning (`best_model` and
  `best_baseline` in `reports/train_metrics.json` are chosen on validation
  MAE). Test is touched exactly once, at the end, in `evaluate.py`, whose
  own module docstring states "no feature or model choice should be
  changed based on what this script finds."

**Why not a random row split**: buses running on the same day share the
same traffic conditions, weather, and events (a festival, a protest, heavy
rain). A random row split would put some of a given day's segments in
train and others in test, so the model could effectively "see" that day's
traffic conditions during training and be evaluated on more of the same
day — information leakage that would make test performance look better
than it will be on a genuinely new day. Splitting on whole, chronologically
ordered days prevents this.

## 3. Why joblib

**How it's used**: every one of the 7 trained models (scikit-learn
`Ridge`/`RandomForestRegressor` pipelines, or LightGBM `LGBMRegressor`
objects, or our own baseline classes) is serialized with
`joblib.dump(model, model_path)` in `src/models/train.py:308`, producing
`models/<name>.joblib` (sizes from 87 bytes for `global_median` to 640MB
for `random_forest`). They are loaded back with `joblib.load()` in
`src/models/evaluate.py:80` (all 7, for the test report),
`src/models/quality_gate.py:340` (the candidate model, for the gate check),
and `src/models/registry.py:243` (the serving API's model load path, via
`src/api/model_service.py:96`).

**Why it suits this use case**: joblib is built for exactly this —
scikit-learn and compatible model objects (including LightGBM's sklearn
wrapper) that hold large numpy arrays internally (tree splits, learned
coefficients, encoder lookup tables). It serializes those arrays
efficiently and is the format scikit-learn's own documentation recommends
for persisting fitted estimators.

**Its risks** (reported honestly): joblib's format is Python pickle under
the hood, which means (a) **it can execute arbitrary code on load** — a
malicious `.joblib` file is not just inert data, deserializing it runs
attacker-controlled code, and (b) **it is sensitive to library versions**
— a model pickled with one version of scikit-learn/lightgbm is not
guaranteed to load correctly with a different one.

**Our mitigations**: (a) `scikit-learn==1.9.1`, `lightgbm==4.7.0`, and
`joblib==1.6.0` are pinned in `constraints.txt`, so the training and
serving environments use matching versions; (b) the only files ever loaded
are ones this repository itself produced and controls (`models/*.joblib`,
from our own training run or an operator-set `MODEL_PATH`/W&B registry
artifact) — no API endpoint accepts a file upload or a path from an
external caller (verified in `src/api/main.py`: `/predict`,
`/predict/batch`, `/health`, `/model-info` take no model/path input; the
model is loaded once at process startup).

**A gap we are flagging, not claiming to have fixed**: `registry.py`'s
`load_model()` does **not** currently verify a hash/digest of the file
before calling `joblib.load()` (lines 240-244) — it trusts that
`alias_or_path` only ever comes from our own deployment configuration. That
is true today, but it is not an enforced technical control, only an
operational one. If this were ever wired up to accept a caller-controlled
path, it would deserialize arbitrary pickled content with no check.

**Honest alternatives for the future**: LightGBM's own native text/booster
format (`model.booster_.save_model(...)`, loaded with
`lgb.Booster(model_file=...)`) is plain text, not pickle, and cannot
execute code on load — but it only covers LightGBM, not our scikit-learn
models. ONNX would give us a single, framework-independent, non-pickle
format across all 7 models, at the cost of an export/validation step and
occasional operator-coverage gaps for less common scikit-learn transforms.
Neither is implemented here; we are naming them as options, not changes.

## 4. Why this set of models

**There are 7 models**, trained and compared together in
`src/models/train.py::main()`:

1. `global_median` — a constant-prediction baseline (train-split median).
   This is the floor: any model that cannot beat "always guess the median"
   is not worth deploying.
2. `typical_baseline` — looks up a pre-computed typical time for that
   segment/hour. Tests whether historical averages alone are enough.
3. `recent_buses_baseline` — looks up the median of the last 3 buses on
   that segment. Tests whether recent, real-time signal beats historical
   averages.
4. `ridge` — linear regression (log1p target). The simplest model that
   can combine multiple features; establishes what a purely linear
   relationship can capture.
5. `random_forest` — bagged decision trees (log1p target). Tests whether
   non-linear feature interactions, captured without boosting, help.
6. `lightgbm_l2` — gradient boosting with a squared-error (L2) objective
   (log1p target). Tests whether boosting beats bagging.
7. `lightgbm_l1` — gradient boosting with an absolute-error (L1) objective,
   trained directly in raw seconds (no log1p). **Selected model**: this one
   both matches our MAE evaluation metric in its own training objective
   and has the lowest validation MAE (29.33s vs. 29.84s for `lightgbm_l2`
   and 30.30s for `random_forest`).

**What each comparison taught us**: both baselines (val MAE 37.7-38.0s)
beat `global_median` (68.6s) by a wide margin, showing segment-level and
recency information both matter. `ridge` (37.5s) barely improves on the
baselines despite using the full feature set — the relationship is not
well captured by a linear model. `random_forest` and `lightgbm_l2`
(30.3s/29.8s) show tree-based models capture real non-linear structure.
`lightgbm_l1` (29.3s) edges out `lightgbm_l2`, consistent with training
directly on the metric we evaluate with.

**What the "8" might refer to**: there is no 8th trained/saved model in
this repository (`models/` holds exactly these 7 plus `best_model.joblib`,
which is a byte-identical copy of `lightgbm_l1.joblib`, not a distinct
model). The most likely source of "8" is `src/models/sweep_train.py`, a
W&B hyperparameter-sweep script that runs single `lightgbm_l1` *trials*
(one per sweep agent run) to search for the hyperparameters now baked into
`params.yaml`'s `train.lightgbm_l1` block (chosen from sweep `7rcgds9b`,
best run `sgvxdy1i`). It is explicitly documented as "NOT run directly or
as a DVC stage" and does not save a `.joblib` file — it is a tuning tool
that fed into model #7, not an 8th model.

## 5. Where to find the evaluation metrics and the training code

- **Metrics**: `reports/extra_metrics.json` (all 7 models, val+test, 8
  metrics each); human-readable table via
  `uv run python scripts/show_evaluation.py`; narrative explanation in
  [`docs/evaluation_metrics.md`](evaluation_metrics.md).
- **Training code**: [`docs/training_code_map.md`](training_code_map.md)
  gives the exact file/function/line for every one of the 7 models; to
  retrain all of them, `uv run python -m src.models.train`; to re-evaluate
  on test, `uv run python -m src.models.evaluate`.
