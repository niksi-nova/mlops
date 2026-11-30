# Live explainability

`POST /explain` answers "why did the model predict that?" for one
segment, in real time - a per-feature breakdown of the prediction, not
just the number itself. This is governance control **C-12 / G11**
(`docs/governance.md`, `scripts/check_governance.py`).

## What it returns

Same request body as `POST /predict` (the 25 pre-computed features); the
response adds a signed, per-feature contribution in seconds:

```bash
curl -s -X POST http://127.0.0.1:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"route": "425", "direction": "down", "segment_id": "425_down_26", "relative_weekday": 6, "from_node": 26, "nodes_spanned": 1, "route_position": 0.6341463414634146, "stops_into_trip": 1, "elapsed_trip_s": 0.0, "hour": 8, "minute_of_day": 484, "hour_sin": 0.8660254037844387, "hour_cos": -0.49999999999999983, "is_peak_am": 1, "is_peak_pm": 0, "prev_bus_tt_s": 30.0, "prev3_median_tt_s": 30.0, "headway_s": 52.0, "n_buses_recent": 3, "has_prev_bus": 1, "own_prev_segment_tt_s": 40.0, "own_prev_segment_ratio": 1.0, "typical_segment_hour_s": 40.0, "typical_segment_s": 40.0, "te_vehicle": 144.26669174404856}'
```

```json
{
  "predicted_travel_time_s": 30.765926119189444,
  "base_value_s": 109.24908127921789,
  "contributions": [
    {"feature": "typical_segment_hour_s", "value": 40.0, "shap_s": -32.96461},
    {"feature": "prev3_median_tt_s", "value": 30.0, "shap_s": -20.60792},
    {"feature": "prev_bus_tt_s", "value": 30.0, "shap_s": -8.48586},
    {"feature": "segment_id", "value": "425_down_26", "shap_s": -5.76669}
  ],
  "model_alias": "production", "model_version": "v1", "request_id": "..."
}
```

(contributions truncated above; the real response has all 25, sorted by
`|shap_s|` descending). Reading it: `base_value_s` is the model's average
prediction over its background data; each feature's `shap_s` is how much
that feature's actual value pushed the prediction up (positive) or down
(negative) from that average; `base_value_s + sum(shap_s)` always equals
`predicted_travel_time_s` exactly - this is SHAP's additivity guarantee,
and `tests/test_explain.py` asserts it holds. In the example above, this
segment's typical travel time (40s) and the last 3 buses' median (30s)
both being well below the 109s average pulled the prediction down to
~31s - a concrete, row-specific reason, not just a number.

## How it works

[SHAP](https://shap.readthedocs.io/)'s `TreeExplainer` computes *exact*
Shapley values for tree ensembles (not an approximation, unlike SHAP's
model-agnostic explainers) by walking the trees' own structure. It is
built once, lazily, on the first `/explain` call (`src/api/explain_service.py`),
then cached in memory for the life of the process - building it takes
roughly 10 seconds, computing one row's explanation afterwards takes
milliseconds. It is built against `model_service.raw_model()`, the actual
LightGBM `LGBMRegressor` object, not the `ProductionModel` wrapper around
it, since SHAP inspects the object's own type to pick its computation
strategy.

`lightgbm_l1` (the production model) predicts directly in seconds, with
no log1p back-transform (`src/models/train.py`'s `LOG_TARGET_MODELS` does
not include it), so these SHAP values need no extra unit conversion - they
are already in the same seconds the API reports.

## What it does NOT cover

- **Only tree ensembles with a `booster_` attribute are supported** -
  today, that means `lightgbm_l1` (what's actually served) and
  `lightgbm_l2`. The baselines (`global_median`, `typical_baseline`,
  `recent_buses_baseline`) have nothing to explain (they are lookups, not
  learned functions), `ridge` would need SHAP's `LinearExplainer`, and
  `random_forest`'s sklearn `Pipeline` wrapping (`ColumnTransformer` +
  `RandomForestRegressor`) would need unwrapping first. None of that is
  implemented - calling `/explain` while a non-tree model is loaded
  returns **501**, not a wrong answer.
- **Feature-level, not root-cause.** A SHAP contribution says *this
  feature's value* pushed the prediction a certain way, given everything
  else - it does not say *why* that feature had that value (e.g. it
  explains that `typical_segment_hour_s` of 40s pulled the prediction
  down, not why that segment's typical time is 40s).
- **Depends on the background data SHAP was built against.** `base_value_s`
  reflects the data the explainer's background distribution came from
  (here, effectively the training distribution baked into the trees
  themselves via LightGBM's own split statistics) - it is a fixed
  reference point, not something that changes per request.

## Cost of adding this

`shap` is a runtime dependency (ships in the serving image, unlike
Evidently) because the endpoint computes explanations live. It pulls in
`numba`/`llvmlite` as hard transitive dependencies (used by SHAP's other,
non-tree explainers - `TreeExplainer` itself doesn't need them, but
`pip`/`uv` has no way to install shap without them), adding roughly
**145MB** to the image (`llvmlite` alone is ~125MB). This is a real,
measured size increase, not a hypothetical one - worth knowing before
reaching for SHAP again for a different model family.

## Governance control

**C-12 / G11** in `docs/governance.md` / `scripts/check_governance.py`:
status **PASS** - the live endpoint exists, is tested
(`tests/test_explain.py`), and its scope limitation (tree ensembles only)
is documented here, not hidden.
