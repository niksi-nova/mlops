"""Tests for scripts/run_evidently_report.py's summary builder.

Uses a tiny synthetic frame and a real (small, fast) Evidently report run
- no real data files or model are read. Requires the `dev` dependency
group (evidently), same as the rest of the test suite.
"""
import numpy as np
import pandas as pd
import pytest

evidently = pytest.importorskip("evidently")
from evidently import Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402

from scripts.run_evidently_report import build_summary  # noqa: E402


def _tiny_frames(drift: bool):
    rng = np.random.default_rng(0)
    reference = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(5, 1, 100)})
    if drift:
        current = pd.DataFrame({"a": rng.normal(5, 1, 100), "b": rng.normal(5, 1, 100)})
    else:
        current = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(5, 1, 100)})
    return current, reference


def test_build_summary_on_tiny_frame_with_drift():
    current, reference = _tiny_frames(drift=True)
    snapshot = Report([DataDriftPreset()]).run(current, reference)

    summary = build_summary("tiny_drifted", snapshot.dict())

    assert summary["scenario"] == "tiny_drifted"
    assert summary["n_drifted_features"] >= 1
    assert 0.0 < summary["share_drifted_features"] <= 1.0


def test_build_summary_on_tiny_frame_without_drift():
    current, reference = _tiny_frames(drift=False)
    snapshot = Report([DataDriftPreset()]).run(current, reference)

    summary = build_summary("tiny_clean", snapshot.dict())

    assert summary["scenario"] == "tiny_clean"
    assert summary["n_drifted_features"] == 0
    assert summary["share_drifted_features"] == 0.0


def test_build_summary_raises_without_drifted_columns_count_metric():
    fake_snapshot = {"metrics": [{"metric_name": "ValueDrift(column=a)", "value": 0.5}]}
    with pytest.raises(ValueError):
        build_summary("broken", fake_snapshot)
