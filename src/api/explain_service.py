"""Live, per-request explainability for the Delhi bus delay API.

Explainability is supported for tree ensemble models that (a) expose a
`booster_` attribute (LightGBM's sklearn wrapper) and (b) are NOT trained
on a log1p-transformed target. (b) matters because SHAP's additive
decomposition is computed in the model's own output space; for a
log1p-target model that space is log-seconds, not seconds, and undoing
expm1() afterwards would break SHAP's additivity guarantee (base_value +
sum(shap) == prediction) rather than just rescaling it. `lightgbm_l1`
(the production model) is trained directly on seconds, so this isn't an
issue for it - `lightgbm_l2` IS log1p-trained and is therefore excluded
even though it also has a `booster_`. See docs/explainability.md.

SHAP's TreeExplainer needs the real LightGBM model object, not the
ProductionModel wrapper around it (shap inspects the object's own type),
so callers pass model_service.raw_model() here, never the wrapper.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

# shap imports numpy/numba at import time - this module is only imported
# from src.api.main (and tests), never from the training/evaluation code
# path, so it stays out of anything that doesn't need live explanations.
import shap

from src.models.evaluate import LOG_TARGET_MODELS
from src.models.train import prep_lightgbm_features

# Cache keyed by id(raw_model): avoids rebuilding the (slow, ~10s)
# TreeExplainer on every request, while still rebuilding if model_service
# ever loads a different model object (e.g. in tests, or a future hot
# reload).
_explainer_cache: dict[int, Any] = {}


def is_supported(raw_model: Any, model_name: str) -> bool:
    """True if `raw_model` is a tree ensemble SHAP's TreeExplainer can
    explain exactly, in the same seconds units /predict reports (checked
    via duck typing for the booster, the same way
    src.models.features.model_feature_columns does for column order)."""
    return hasattr(raw_model, "booster_") and model_name not in LOG_TARGET_MODELS


def get_explainer(raw_model: Any, model_name: str):
    """Build (once) or reuse a cached shap.TreeExplainer for `raw_model`.
    Raises ValueError if `raw_model`/`model_name` isn't supported -
    callers should check is_supported() first to return a clean 501
    instead of a 500."""
    if not is_supported(raw_model, model_name):
        raise ValueError(
            f"{model_name} ({type(raw_model).__name__}) is not a supported model for live explanations"
        )
    key = id(raw_model)
    if key not in _explainer_cache:
        _explainer_cache.clear()  # only one model is ever loaded at a time
        _explainer_cache[key] = shap.TreeExplainer(raw_model)
    return _explainer_cache[key]


def _to_native(value: Any) -> float | int | str:
    """numpy/pandas scalar -> a plain python type the response schema can
    serialize (int/float/str), without guessing at precision loss."""
    if isinstance(value, (int, float, str)):
        return value
    if hasattr(value, "item"):  # numpy/pandas scalar
        return value.item()
    return str(value)


def explain_row(
    raw_model: Any, model_name: str, df: pd.DataFrame, feature_columns: list[str], categorical_features: list[str]
) -> dict:
    """SHAP values for exactly one row of `df`, in the same seconds units
    as the model's own prediction (is_supported() rules out log1p-target
    models precisely so this holds - see docs/explainability.md). Returns
    {"predicted_travel_time_s", "base_value_s", "contributions"}, with
    contributions sorted by absolute SHAP value, largest first."""
    explainer = get_explainer(raw_model, model_name)
    X = prep_lightgbm_features(df, feature_columns, categorical_features)
    explanation = explainer(X)

    shap_values = explanation.values[0]
    base_value = float(explanation.base_values[0])
    predicted = float(base_value + shap_values.sum())

    contributions = sorted(
        (
            {"feature": col, "value": _to_native(df.iloc[0][col]), "shap_s": float(val)}
            for col, val in zip(feature_columns, shap_values)
        ),
        key=lambda row: abs(row["shap_s"]),
        reverse=True,
    )
    return {
        "predicted_travel_time_s": predicted,
        "base_value_s": base_value,
        "contributions": contributions,
    }
