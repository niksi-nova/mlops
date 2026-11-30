"""Tests for the Prometheus /metrics endpoint in src/api/main.py.

Reuses tests/test_api.py's fake-model injection so no real model, W&B, or
network is touched. Counters are module-level (process-wide) singletons,
so tests compare before/after deltas rather than asserting absolute
values - the suite may run other tests that also hit /predict first.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import (
    PREDICTED_TRAVEL_TIME_SECONDS,
    PREDICTIONS_TOTAL,
    app,
)
from src.api.model_service import model_service
from src.api.schemas import EXAMPLE_ROW
from tests.test_api import FakeModel, _block_real_model_load  # noqa: F401 (fixture)


@pytest.fixture
def client(_block_real_model_load):
    with TestClient(app) as c:
        yield c


def _inject_fake_model(**kwargs) -> FakeModel:
    fake = FakeModel(**kwargs)
    model_service.load(model=fake)
    return fake


def _counter_value(counter, **labels) -> float:
    return counter.labels(**labels)._value.get()


def test_metrics_returns_200_and_is_prometheus_text(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]


def test_metrics_contains_predictions_counter_after_one_prediction(client):
    _inject_fake_model()
    before = _counter_value(PREDICTIONS_TOTAL, endpoint="single")

    response = client.post("/predict", json=EXAMPLE_ROW)
    assert response.status_code == 200

    after = _counter_value(PREDICTIONS_TOTAL, endpoint="single")
    assert after == before + 1

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    assert "predictions_total" in metrics_response.text
    assert 'predictions_total{endpoint="single"}' in metrics_response.text


def test_metrics_counter_labels_batch_separately_from_single(client):
    _inject_fake_model()
    before_single = _counter_value(PREDICTIONS_TOTAL, endpoint="single")
    before_batch = _counter_value(PREDICTIONS_TOTAL, endpoint="batch")

    client.post("/predict", json=EXAMPLE_ROW)
    client.post("/predict/batch", json={"requests": [EXAMPLE_ROW, EXAMPLE_ROW]})

    assert _counter_value(PREDICTIONS_TOTAL, endpoint="single") == before_single + 1
    assert _counter_value(PREDICTIONS_TOTAL, endpoint="batch") == before_batch + 2


def test_metrics_contains_latency_and_predicted_travel_time_histograms(client):
    _inject_fake_model()
    client.post("/predict", json=EXAMPLE_ROW)

    body = client.get("/metrics").text
    assert "request_latency_seconds_bucket" in body
    assert "predicted_travel_time_seconds_bucket" in body


def test_predicted_travel_time_histogram_observes_the_prediction(client):
    _inject_fake_model()
    before_sum = PREDICTED_TRAVEL_TIME_SECONDS.labels(endpoint="single")._sum.get()

    response = client.post("/predict", json=EXAMPLE_ROW)
    predicted = response.json()["predicted_travel_time_s"]

    after_sum = PREDICTED_TRAVEL_TIME_SECONDS.labels(endpoint="single")._sum.get()
    assert after_sum == pytest.approx(before_sum + predicted)


def test_predict_response_body_unchanged_by_instrumentation(client):
    fake = _inject_fake_model()
    response = client.post("/predict", json=EXAMPLE_ROW)
    body = response.json()
    assert set(body.keys()) == {"predicted_travel_time_s", "model_alias", "model_version", "request_id"}
    assert body["model_alias"] == fake.alias
