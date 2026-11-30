# Live metrics: Prometheus and Grafana

This is the "live service" half of monitoring. [`docs/drift_monitoring.md`](drift_monitoring.md)
covers input/data drift from replayed scenarios; this document covers the
API's own request-level metrics, exposed in real time while it serves
traffic.

## What exists today

`GET /metrics` on the FastAPI service (`src/api/main.py`) exposes, in the
standard Prometheus text format:

| Metric | Type | Labels | What it measures |
| --- | --- | --- | --- |
| `predictions_total` | Counter | `endpoint` (`single`/`batch`) | Individual predictions served - a batch request of 5 rows increments this by 5. |
| `request_latency_seconds` | Histogram | `endpoint` (`single`/`batch`) | Wall-clock latency of `/predict` and `/predict/batch` requests. |
| `predicted_travel_time_seconds` | Histogram | `endpoint` (`single`/`batch`) | Distribution of the model's own predicted values, in seconds - a live, cheap check that outputs stay in a sane range without waiting for ground truth. |
| `model_info` | Gauge | `model_alias`, `model_version` | Always `1`; its labels identify which model is currently loaded (the standard Prometheus "info metric" pattern). Set once at startup. |

Try it locally:

```sh
uv run uvicorn src.api.main:app
# EXAMPLE_ROW from src/api/schemas.py - a valid 25-feature request body:
curl http://127.0.0.1:8000/predict -X POST -H "Content-Type: application/json" -d \
  '{"route": "425", "direction": "down", "segment_id": "425_down_26", "relative_weekday": 6, "from_node": 26, "nodes_spanned": 1, "route_position": 0.6341463414634146, "stops_into_trip": 1, "elapsed_trip_s": 0.0, "hour": 8, "minute_of_day": 484, "hour_sin": 0.8660254037844387, "hour_cos": -0.49999999999999983, "is_peak_am": 1, "is_peak_pm": 0, "prev_bus_tt_s": 30.0, "prev3_median_tt_s": 30.0, "headway_s": 52.0, "n_buses_recent": 3, "has_prev_bus": 1, "own_prev_segment_tt_s": 40.0, "own_prev_segment_ratio": 1.0, "typical_segment_hour_s": 40.0, "typical_segment_s": 40.0, "te_vehicle": 144.26669174404856}'
curl http://127.0.0.1:8000/metrics
```

## How Prometheus would scrape it

[`prometheus.yml`](../prometheus.yml) at the repo root is an example scrape
config: one job, `delhi-bus-delay-api`, polling `/metrics` every 30
seconds. Run Prometheus against it locally with:

```sh
prometheus --config.file=prometheus.yml
```

To scrape the deployed instance
([https://delhi-bus-delay-api.onrender.com](https://delhi-bus-delay-api.onrender.com))
instead of a local process, point a target at it over HTTPS (see the
commented-out block in `prometheus.yml`) - this requires a Prometheus
server with outbound network access (e.g. a small always-on VM or managed
Prometheus), which is not part of this repository's free-tier Render
deployment.

## How Grafana would sit on top (PLANNED, not deployed)

Grafana would add Prometheus as a data source pointed at that same
scrape target, then a dashboard with, at minimum:

- `rate(predictions_total[5m])` by `endpoint` - request volume over time.
- `histogram_quantile(0.95, rate(request_latency_seconds_bucket[5m]))` -
  p95 latency, to catch slow requests before users notice.
- `histogram_quantile(0.5, rate(predicted_travel_time_seconds_bucket[5m]))`
  and its p95/p99 - whether predicted travel times stay in a sane range
  live, as a cheap sanity check that doesn't need ground truth.
- `model_info` - a single-stat panel showing the currently-served
  `model_alias`/`model_version`, so a dashboard viewer can see at a
  glance which model is live.

**This is a plan, not a deployment.** No Grafana instance is running
against this service today, and no alerting rules exist yet. Governance
control **G10 / C-11** (`docs/governance.md`, `scripts/check_governance.py`)
stays **PLANNED**: the `/metrics` endpoint existing is real and verified
by this repository's tests, but scheduled scraping, alerting thresholds,
and a deployed Grafana dashboard are still future work, same as before
this change - adding the endpoint is necessary but not sufficient to
mark that control implemented.
