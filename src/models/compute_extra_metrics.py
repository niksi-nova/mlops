"""Compute extra evaluation metrics (RMSE, R2, median AE, P90 AE, WAPE,
mean error) for all 7 trained models, on both validation and test.

This is a reporting-only stage: it does not retrain, re-register, or
promote any model, and never writes to the quality gate or registry. It
reuses the exact same model-loading and prediction code path as
src/models/evaluate.py (same model_index.json, same feature_columns order,
same src.models.evaluate.predict function) so its MAE numbers must match
reports/test_metrics.json and reports/train_metrics.json exactly.

Reads:
  - data/processed/val.parquet
  - data/processed/test.parquet
  - data/processed/feature_spec.json
  - models/model_index.json + models/<name>.joblib for every model
  - params.yaml (featurize section, for the split day ranges)

Writes:
  - reports/extra_metrics.json

Usage:
    uv run python -m src.models.compute_extra_metrics
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

from src.models.evaluate import (
    load_all_models,
    load_feature_spec,
    load_model_index,
    load_split,
    predict,
)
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
from src.models.tracking import load_params

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "extra_metrics.json"

MODEL_FAMILIES = {
    "global_median": "baseline (constant)",
    "typical_baseline": "baseline (historical lookup)",
    "recent_buses_baseline": "baseline (recent lookup)",
    "ridge": "linear (L2-regularised)",
    "random_forest": "tree ensemble (bagging)",
    "lightgbm_l2": "gradient boosting (L2)",
    "lightgbm_l1": "gradient boosting (L1)",
}

WITHIN_THRESHOLD_S = 60.0


def compute_split_metrics(y_true, y_pred) -> dict:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "median_abs_error": median_abs_error(y_true, y_pred),
        "p90_abs_error": p90_abs_error(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "mean_error": mean_error(y_true, y_pred),
        "within_60s_pct": within_pct(y_true, y_pred, WITHIN_THRESHOLD_S),
    }


def build_ranking(models: list[dict], split: str, metric: str, ascending: bool) -> list[str]:
    ordered = sorted(models, key=lambda m: m[split][metric], reverse=not ascending)
    return [m["model"] for m in ordered]


def main() -> int:
    params = load_params()
    target = params["train"]["target"]
    featurize_params = params["featurize"]

    feature_spec = load_feature_spec()
    numeric_features = feature_spec["numeric_features"]
    categorical_features = feature_spec["categorical_features"]
    feature_columns = categorical_features + numeric_features

    model_index = load_model_index()
    models = load_all_models(model_index)

    val_df = load_split("val")
    test_df = load_split("test")

    model_results = []
    for name, model in models.items():
        val_pred = predict(name, model, val_df, feature_columns, categorical_features)
        test_pred = predict(name, model, test_df, feature_columns, categorical_features)
        model_results.append(
            {
                "model": name,
                "family": MODEL_FAMILIES[name],
                "validation": compute_split_metrics(val_df[target], val_pred),
                "test": compute_split_metrics(test_df[target], test_pred),
            }
        )

    report = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "split": {
            "validation_days": f"{featurize_params['val_days'][0]}-{featurize_params['val_days'][1]}",
            "test_days": f"{featurize_params['test_days'][0]}-{featurize_params['test_days'][1]}",
            "validation_rows": len(val_df),
            "test_rows": len(test_df),
        },
        "primary_metric": "mae",
        "models": model_results,
        "ranking": {
            "by_mae": build_ranking(model_results, "test", "mae", ascending=True),
            "by_rmse": build_ranking(model_results, "test", "rmse", ascending=True),
            "by_r2": build_ranking(model_results, "test", "r2", ascending=False),
            "by_median_abs_error": build_ranking(model_results, "test", "median_abs_error", ascending=True),
            "by_p90_abs_error": build_ranking(model_results, "test", "p90_abs_error", ascending=True),
            "by_wape": build_ranking(model_results, "test", "wape", ascending=True),
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"Wrote {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    for m in model_results:
        print(f"{m['model']}: val_mae={m['validation']['mae']:.4f} test_mae={m['test']['mae']:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
