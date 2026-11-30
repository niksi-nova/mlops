"""Cross-check our own PSI/KS/chi-square drift detector against Evidently's
data drift preset, for the same two scenarios our drift demo already
examines: the REAL, unmodified clean_test scenario, and the SIMULATED
peak_traffic_surge scenario's window 4 (test days 83-84, the first window
our own detector alerts on).

This reuses the existing scenario-building code in scripts/simulate_drift.py
and src/monitoring/run_drift_demo.py rather than duplicating the reference
sample or the perturbation logic - only the comparison method (Evidently's
preset vs. our own PSI/KS) is new.

Requires the `monitoring` dependency group (`uv sync --group monitoring`);
NOT installed in the serving Docker image.

Reads:
  - data/processed/test.parquet, data/processed/train.parquet (via the
    same load_split()/load_stream() used by the drift demo)
  - data/processed/feature_spec.json
  - params.yaml (drift section: seed, window_days)

Writes:
  - reports/evidently_clean.html
  - reports/evidently_peak_traffic_surge.html
  - reports/evidently_summary.json

Usage:
    uv run python -m scripts.run_evidently_report
"""
from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evidently import Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402

from src.models.evaluate import load_feature_spec  # noqa: E402
from src.monitoring.run_drift_demo import build_context, load_params  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
PEAK_WINDOW_INDEX = 3  # window_id 3 == "w4" == test days 83-84 (window_days=2, test starts day 77)

SCENARIOS = {
    "clean": {"name": "clean_test", "window": None},
    "peak_traffic_surge": {"name": "peak_traffic_surge", "window": PEAK_WINDOW_INDEX},
}


def build_summary(scenario_key: str, snapshot_dict: dict) -> dict:
    """Pull the drifted-feature count and share out of an Evidently snapshot
    dict (the DriftedColumnsCount metric). Pure function so it can be
    exercised on a tiny synthetic snapshot in a test."""
    for metric in snapshot_dict["metrics"]:
        if metric["metric_name"].startswith("DriftedColumnsCount"):
            return {
                "scenario": scenario_key,
                "n_drifted_features": int(metric["value"]["count"]),
                "share_drifted_features": float(metric["value"]["share"]),
            }
    raise ValueError("DriftedColumnsCount metric not found in snapshot - was DataDriftPreset used?")


def _load_simulate_drift():
    """scripts/simulate_drift.py isn't a package module, so load it the same
    way src/monitoring/run_drift_demo.py does."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "simulate_drift", str(PROJECT_ROOT / "scripts" / "simulate_drift.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_scenario_frame(sim, scenario_name: str, base, n_windows, params, window_index: int | None):
    df, _ = sim.build_scenario(scenario_name, base, n_windows, params)
    if window_index is not None:
        df = df[df["window_id"] == window_index]
    return df


def main() -> int:
    sim = _load_simulate_drift()
    params = load_params()
    ctx = build_context(params)
    feature_spec = load_feature_spec()
    feature_cols = feature_spec["categorical_features"] + feature_spec["numeric_features"]

    reference = ctx["ref_sample"][feature_cols]
    base, n_windows = sim.load_stream(params["window_days"])

    summaries = []
    for key, cfg in SCENARIOS.items():
        current_df = build_scenario_frame(sim, cfg["name"], base, n_windows, params, cfg["window"])
        current = current_df[feature_cols]

        report = Report([DataDriftPreset()])
        snapshot = report.run(current, reference)
        snapshot.save_html(str(REPORTS_DIR / f"evidently_{key}.html"))

        summaries.append(build_summary(key, snapshot.dict()))
        print(f"{key}: {summaries[-1]}")

    out = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference": {"split": "train", "days": "1-61", "n_rows": int(len(reference))},
        "n_features": len(feature_cols),
        "scenarios": summaries,
    }
    (REPORTS_DIR / "evidently_summary.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {REPORTS_DIR / 'evidently_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
