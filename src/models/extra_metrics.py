"""Pure regression-metric functions for the Phase 3 "extra metrics" report.

Each function takes y_true, y_pred as numpy arrays of travel times in
seconds and returns a float. These are used in addition to (never instead
of) MAE, which stays the quality gate's primary metric - see
docs/evaluation_metrics.md for the justification of each metric and why
MAE remains primary.
"""
from __future__ import annotations

import numpy as np


def _check_non_empty(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("y_true and y_pred must be non-empty")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error, in seconds. Reused here only to cross-check
    against src.models.train.regression_metrics' own mae - the canonical
    MAE used by the quality gate is computed there, not here."""
    _check_non_empty(y_true, y_pred)
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error, in seconds. Penalises large errors more
    than MAE does (squares the error before averaging), so it surfaces
    models that are usually fine but occasionally very wrong."""
    _check_non_empty(y_true, y_pred)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination: 1 - SSE/SST, the fraction of variance
    in travel time explained by the model, relative to always predicting
    the mean. Undefined (returns 0.0) when SST is 0 (constant y_true),
    since there is no variance to explain."""
    _check_non_empty(y_true, y_pred)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    if sst == 0:
        return 0.0
    return float(1 - sse / sst)


def median_abs_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Median of |pred - true|, in seconds. Robust to outliers (unlike
    MAE/RMSE): shows the "typical" error unaffected by a handful of very
    delayed buses."""
    _check_non_empty(y_true, y_pred)
    return float(np.median(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def p90_abs_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """90th percentile of |pred - true|, in seconds: the error a rider
    experiences in their worst 10% of trips. Answers "how bad can it get
    in practice", which an average-based metric (MAE/RMSE) cannot."""
    _check_non_empty(y_true, y_pred)
    return float(np.percentile(np.abs(np.asarray(y_true) - np.asarray(y_pred)), 90))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted absolute percentage error: sum(|pred - true|) / sum(true).
    A relative-error metric that (unlike MAPE) does not blow up on very
    short segments where |true| is close to zero, since it divides by the
    SUM of true values rather than each one individually."""
    _check_non_empty(y_true, y_pred)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        raise ValueError("wape is undefined when sum(|y_true|) == 0")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def mean_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error = mean(pred - true), in seconds: the model's bias.
    Positive means the model systematically over-predicts travel time
    (predicts buses slower than they are); negative means it systematically
    under-predicts (predicts buses faster than they are)."""
    _check_non_empty(y_true, y_pred)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(y_pred - y_true))


def within_pct(y_true: np.ndarray, y_pred: np.ndarray, threshold_s: float) -> float:
    """Percentage of predictions within `threshold_s` seconds of the truth."""
    _check_non_empty(y_true, y_pred)
    abs_err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    return float(np.mean(abs_err <= threshold_s) * 100)
