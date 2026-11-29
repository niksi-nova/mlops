"""Unit tests for src/models/extra_metrics.py.

Hand-computed small cases plus edge cases (zeros, constant targets,
empty input). No real data files are read.
"""

import numpy as np
import pytest

from src.models.extra_metrics import (
    mae,
    mean_error,
    median_abs_error,
    p90_abs_error,
    r2,
    rmse,
    wape,
    within_pct,
)
from src.models.train import regression_metrics


# --------------------------------------------------------------------------
# hand-computed cases
# --------------------------------------------------------------------------
def test_mae_hand_computed():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 33.0])
    # errors: 2, 2, 3 -> mean 7/3
    assert mae(y_true, y_pred) == pytest.approx(7 / 3)


def test_rmse_hand_computed():
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([3.0, 4.0, 0.0])
    # squared errors: 9, 16, 0 -> mean 25/3 -> sqrt
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(25 / 3))


def test_r2_perfect_fit():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2(y_true, y_pred) == pytest.approx(1.0)


def test_r2_hand_computed():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 2.0])  # predicting the mean
    # SSE = (1-2)^2+(2-2)^2+(3-2)^2 = 2, SST = same = 2 -> r2 = 1 - 2/2 = 0
    assert r2(y_true, y_pred) == pytest.approx(0.0)


def test_median_abs_error_hand_computed():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([11.0, 25.0, 30.0, 35.0])
    # abs errors: 1, 5, 0, 5 -> sorted [0, 1, 5, 5] -> median = (1+5)/2 = 3
    assert median_abs_error(y_true, y_pred) == pytest.approx(3.0)


def test_p90_abs_error_hand_computed():
    y_true = np.zeros(10)
    y_pred = np.arange(1, 11, dtype=float)  # abs errors 1..10
    # 90th percentile (numpy linear interpolation) of [1..10] -> 9.1
    assert p90_abs_error(y_true, y_pred) == pytest.approx(np.percentile(np.arange(1, 11), 90))


def test_wape_hand_computed():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 180.0, 300.0])
    # abs errors sum = 10+20+0 = 30; sum(true) = 600 -> wape = 30/600 = 0.05
    assert wape(y_true, y_pred) == pytest.approx(0.05)


def test_mean_error_sign_convention_over_prediction_is_positive():
    y_true = np.array([10.0, 10.0])
    y_pred = np.array([15.0, 15.0])
    assert mean_error(y_true, y_pred) == pytest.approx(5.0)


def test_mean_error_sign_convention_under_prediction_is_negative():
    y_true = np.array([10.0, 10.0])
    y_pred = np.array([5.0, 5.0])
    assert mean_error(y_true, y_pred) == pytest.approx(-5.0)


def test_within_pct_hand_computed():
    y_true = np.array([0.0, 0.0, 0.0, 0.0])
    y_pred = np.array([10.0, 20.0, 70.0, 5.0])
    # abs errors: 10, 20, 70, 5 -> within 60s: 3 of 4 = 75%
    assert within_pct(y_true, y_pred, 60.0) == pytest.approx(75.0)


# --------------------------------------------------------------------------
# edge cases
# --------------------------------------------------------------------------
def test_r2_constant_target_returns_zero_not_nan():
    y_true = np.array([5.0, 5.0, 5.0])
    y_pred = np.array([5.0, 6.0, 4.0])
    assert r2(y_true, y_pred) == 0.0


def test_all_zero_errors():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    assert mae(y_true, y_pred) == 0.0
    assert rmse(y_true, y_pred) == 0.0
    assert median_abs_error(y_true, y_pred) == 0.0
    assert p90_abs_error(y_true, y_pred) == 0.0
    assert mean_error(y_true, y_pred) == 0.0
    assert wape(y_true, y_pred) == 0.0


def test_wape_raises_on_all_zero_true():
    y_true = np.array([0.0, 0.0])
    y_pred = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        wape(y_true, y_pred)


@pytest.mark.parametrize("fn", [mae, rmse, r2, median_abs_error, p90_abs_error, wape, mean_error])
def test_empty_input_raises(fn):
    with pytest.raises(ValueError):
        fn(np.array([]), np.array([]))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mae(np.array([1.0, 2.0]), np.array([1.0]))


# --------------------------------------------------------------------------
# cross-check against the existing canonical MAE function
# --------------------------------------------------------------------------
def test_mae_matches_existing_regression_metrics():
    rng = np.random.default_rng(42)
    y_true = rng.uniform(10, 500, size=200)
    y_pred = y_true + rng.normal(0, 20, size=200)

    existing = regression_metrics(y_true, y_pred, "test")["test_mae"]
    assert mae(y_true, y_pred) == pytest.approx(existing)
