"""Log the Phase 3 extra-metrics report as ONE new W&B run, so it can be
inspected and charted in the dashboard. This does NOT modify any existing
run, artifact, alias (especially `production`), or the model registry -
it only creates a new, additional run in the delhi-bus-delay project.

Reads:
  - reports/extra_metrics.json

Writes (to W&B only, no local files):
  - one run, project delhi-bus-delay, job_type "evaluation-extra",
    name "extra-metrics-all-models": a wandb.Table of all 7 models'
    metrics, plus per-model summary keys `<model>/test_<metric>` and
    `<model>/val_<metric>`.

Usage:
    uv run python scripts/log_extra_metrics_run.py
"""
from __future__ import annotations

import json
from pathlib import Path

import wandb

from src.models.tracking import ensure_wandb_login, lineage_config, load_params

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "extra_metrics.json"
WORKSPACE = "anikaub20-rv-college"

METRIC_KEYS = ["mae", "rmse", "r2", "median_abs_error", "p90_abs_error", "wape", "mean_error", "within_60s_pct"]


def main() -> int:
    report = json.loads(REPORT_PATH.read_text())
    params = load_params()

    ensure_wandb_login()
    run = wandb.init(
        project=params["train"]["wandb_project"],
        job_type="evaluation-extra",
        name="extra-metrics-all-models",
        config={**lineage_config(), "split": report["split"], "primary_metric": report["primary_metric"]},
    )

    columns = ["model", "family"] + [f"val_{k}" for k in METRIC_KEYS] + [f"test_{k}" for k in METRIC_KEYS]
    table = wandb.Table(columns=columns)
    summary_updates = {}
    for m in report["models"]:
        row = [m["model"], m["family"]]
        row += [m["validation"][k] for k in METRIC_KEYS]
        row += [m["test"][k] for k in METRIC_KEYS]
        table.add_data(*row)
        for k in METRIC_KEYS:
            summary_updates[f"{m['model']}/val_{k}"] = m["validation"][k]
            summary_updates[f"{m['model']}/test_{k}"] = m["test"][k]

    run.log({"extra_metrics_table": table})
    run.summary.update(summary_updates)
    run.summary.update({"ranking": report["ranking"], "generated_at": report["generated_at"]})

    run_url = run.url
    run_id = run.id
    run.finish()

    print(f"W&B run URL: {run_url}")
    print(f"W&B run id: {run_id}")

    # Read the run back through the API to confirm the exact names stored.
    api = wandb.Api()
    logged_run = api.run(f"{WORKSPACE}/{params['train']['wandb_project']}/{run_id}")
    print("Summary keys (sample):", sorted(logged_run.summary.keys())[:10], "...")
    print("Table artifact present:", any("extra_metrics_table" in k for k in logged_run.summary.keys()))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
