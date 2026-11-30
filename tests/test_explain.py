"""Tests for the live SHAP explainability feature: src/api/explain_service.py
and the POST /explain endpoint in src/api/main.py.

A tiny real LightGBM model (5 trees, trained on synthetic rows shaped like
the 25 production features) is injected via model_service.load(model=...),
so these tests exercise the real shap.TreeExplainer path without loading
the full production model or touching W&B/the network. FakeModel from
tests/test_api.py (used by the rest of the suite) deliberately has no
`booster_` attribute, so it is reused here to assert the 501 path.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import explain_service
from src.api.main import app
from src.api.model_service import model_service
from src.api.schemas import EXAMPLE_ROW
from src.models.train import prep_lightgbm_features
from tests.test_api import CATEGORICAL_FEATURES, NUMERIC_FEATURES, FakeModel, _block_real_model_load  # noqa: F401

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


@pytest.fixture
def client(_block_real_model_load):
    with TestClient(app) as c:
        yield c


class TinyLightGBMModel:
    """Duck-types src.models.registry.ProductionModel, like FakeModel, but
    wraps a real (tiny) LGBMRegressor so shap.TreeExplainer can run."""

    def __init__(self, model, alias: str = "fake-lgbm", version: str = "v0-fake-lgbm"):
        self.model = model
        self.alias = alias
        self.version = version
        self.model_name = "lightgbm_l1"
        self.source = "local"
        self.categorical_features = CATEGORICAL_FEATURES
        self.numeric_features = NUMERIC_FEATURES
        self.expected_feature_columns = FEATURE_COLUMNS

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = prep_lightgbm_features(df, FEATURE_COLUMNS, CATEGORICAL_FEATURES)
        return self.model.predict(X)


def _train_tiny_lightgbm(n_samples: int = 60, seed: int = 0) -> lgb.LGBMRegressor:
    rng = np.random.default_rng(seed)
    data = {col: rng.uniform(0, 100, n_samples) for col in NUMERIC_FEATURES}
    for col in CATEGORICAL_FEATURES:
        data[col] = rng.integers(0, 7, n_samples) if col == "relative_weekday" else rng.choice(["a", "b", "c"], n_samples)
    df = pd.DataFrame(data)
    target = rng.uniform(20.0, 200.0, n_samples)

    X = prep_lightgbm_features(df, FEATURE_COLUMNS, CATEGORICAL_FEATURES)
    model = lgb.LGBMRegressor(n_estimators=5, num_leaves=7, min_child_samples=1, verbosity=-1)
    model.fit(X, target)
    return model


def _inject_tiny_lightgbm() -> TinyLightGBMModel:
    fake = TinyLightGBMModel(_train_tiny_lightgbm())
    model_service.load(model=fake)
    return fake


# --------------------------------------------------------------------------
# explain_service unit tests
# --------------------------------------------------------------------------
def test_is_supported_true_for_lightgbm_l1_false_for_fake_model_and_log_target():
    tiny = _train_tiny_lightgbm()
    assert explain_service.is_supported(tiny, "lightgbm_l1") is True
    assert explain_service.is_supported(FakeModel(), "lightgbm_l1") is False
    # lightgbm_l2 has a booster_ too, but is log1p-trained - excluded on purpose.
    assert explain_service.is_supported(tiny, "lightgbm_l2") is False


def test_explain_row_shap_values_sum_to_prediction_minus_base_value():
    model = _train_tiny_lightgbm()
    df = pd.DataFrame([EXAMPLE_ROW])

    result = explain_service.explain_row(model, "lightgbm_l1", df, FEATURE_COLUMNS, CATEGORICAL_FEATURES)

    assert set(result.keys()) == {"predicted_travel_time_s", "base_value_s", "contributions"}
    assert len(result["contributions"]) == len(FEATURE_COLUMNS)
    shap_sum = sum(c["shap_s"] for c in result["contributions"])
    assert result["predicted_travel_time_s"] == pytest.approx(result["base_value_s"] + shap_sum, abs=1e-4)

    # Reconstructing the model's own prediction independently confirms the
    # explanation actually matches what the model predicted for this row.
    X = prep_lightgbm_features(df, FEATURE_COLUMNS, CATEGORICAL_FEATURES)
    assert result["predicted_travel_time_s"] == pytest.approx(float(model.predict(X)[0]), abs=1e-4)


def test_explain_row_contributions_sorted_by_absolute_value_descending():
    model = _train_tiny_lightgbm()
    df = pd.DataFrame([EXAMPLE_ROW])
    result = explain_service.explain_row(model, "lightgbm_l1", df, FEATURE_COLUMNS, CATEGORICAL_FEATURES)

    magnitudes = [abs(c["shap_s"]) for c in result["contributions"]]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_explain_row_raises_for_unsupported_model():
    with pytest.raises(ValueError):
        explain_service.explain_row(
            FakeModel(), "lightgbm_l1", pd.DataFrame([EXAMPLE_ROW]), FEATURE_COLUMNS, CATEGORICAL_FEATURES
        )


def test_explain_row_raises_for_log_target_model_name():
    model = _train_tiny_lightgbm()
    with pytest.raises(ValueError):
        explain_service.explain_row(
            model, "lightgbm_l2", pd.DataFrame([EXAMPLE_ROW]), FEATURE_COLUMNS, CATEGORICAL_FEATURES
        )


def test_explainer_cache_reused_for_same_model_object():
    model = _train_tiny_lightgbm()
    first = explain_service.get_explainer(model, "lightgbm_l1")
    second = explain_service.get_explainer(model, "lightgbm_l1")
    assert first is second


# --------------------------------------------------------------------------
# /explain endpoint tests
# --------------------------------------------------------------------------
def test_explain_success_with_lightgbm_model(client):
    fake = _inject_tiny_lightgbm()
    response = client.post("/explain", json=EXAMPLE_ROW)
    assert response.status_code == 200
    body = response.json()

    assert body["model_alias"] == fake.alias
    assert body["model_version"] == fake.version
    assert body["request_id"]
    assert len(body["contributions"]) == len(FEATURE_COLUMNS)
    for c in body["contributions"]:
        assert set(c.keys()) == {"feature", "value", "shap_s"}

    shap_sum = sum(c["shap_s"] for c in body["contributions"])
    assert body["predicted_travel_time_s"] == pytest.approx(body["base_value_s"] + shap_sum, abs=1e-3)


def test_explain_returns_501_for_unsupported_model(client):
    model_service.load(model=FakeModel())
    response = client.post("/explain", json=EXAMPLE_ROW)
    assert response.status_code == 501
    assert "explainability.md" in response.json()["detail"]


def test_explain_returns_503_when_not_loaded(client):
    response = client.post("/explain", json=EXAMPLE_ROW)
    assert response.status_code == 503


def test_explain_invalid_input_returns_422(client):
    _inject_tiny_lightgbm()
    bad_row = {**EXAMPLE_ROW, "hour": 99}
    response = client.post("/explain", json=bad_row)
    assert response.status_code == 422


def test_explain_does_not_change_predict_response(client):
    """/predict's response schema/behaviour must be untouched by this feature."""
    fake = _inject_tiny_lightgbm()
    response = client.post("/predict", json=EXAMPLE_ROW)
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"predicted_travel_time_s", "model_alias", "model_version", "request_id"}
    assert body["model_alias"] == fake.alias
