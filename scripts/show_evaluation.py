"""Print a clean terminal table of validation + test metrics for all 7
models, sorted by test MAE, for use in the Phase 3 demo.

Reads only reports/extra_metrics.json - no network, no model loading, no
retraining. Runs in well under a second.

Usage:
    uv run python scripts/show_evaluation.py
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "extra_metrics.json"

COLUMNS = [
    ("mae", "MAE", "{:.2f}"),
    ("rmse", "RMSE", "{:.2f}"),
    ("r2", "R2", "{:.3f}"),
    ("median_abs_error", "MedAE", "{:.2f}"),
    ("p90_abs_error", "P90AE", "{:.2f}"),
    ("wape", "WAPE", "{:.3f}"),
    ("mean_error", "Bias", "{:+.2f}"),
]


def format_row(name: str, split: dict, marker: str) -> list[str]:
    cells = [f"{marker}{name}"]
    for key, _, fmt in COLUMNS:
        cells.append(fmt.format(split[key]))
    return cells


def print_table(title: str, header: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    print(f"\n{title}")
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))


def main() -> int:
    report = json.loads(REPORT_PATH.read_text())
    models = sorted(report["models"], key=lambda m: m["test"]["mae"])
    best_name = models[0]["model"]

    header = ["model"] + [label for _, label, _ in COLUMNS]

    print(f"Split: validation days {report['split']['validation_days']} "
          f"({report['split']['validation_rows']:,} rows), "
          f"test days {report['split']['test_days']} "
          f"({report['split']['test_rows']:,} rows)")
    print(f"Primary metric: {report['primary_metric'].upper()} (lower is better); "
          f"best test MAE model marked with *")

    val_rows = [
        format_row(m["model"], m["validation"], "* " if m["model"] == best_name else "  ")
        for m in models
    ]
    test_rows = [
        format_row(m["model"], m["test"], "* " if m["model"] == best_name else "  ")
        for m in models
    ]

    print_table("VALIDATION (sorted by test MAE)", header, val_rows)
    print_table("TEST (sorted by test MAE)", header, test_rows)

    print(f"\nBest model (lowest test MAE): {best_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
