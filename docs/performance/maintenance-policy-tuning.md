# Maintenance Policy Tuning

This page summarizes how deferred maintenance policies were tuned and
what the current guidance actually means.

## What Was Benchmarked

The project benchmarked:

- small mixed churn
- heavy mixed churn
- heavy insert skew
- heavy update skew
- heavy delete skew
- longer-run mixed churn
- production-shaped trace profiles
- staged same-index writer concurrency and semantic fairness coverage

## Current Guidance

The current recommendation helper exposes:

- `query_first`
- `balanced`
- `small_mixed_churn`
- `heavy_mixed_churn`
- `heavy_insert_skew`
- `longrun_mixed_churn`
- `write_tolerant_query_first`

Current benchmark-backed presets:

| Profile | Suggested setting |
| --- | --- |
| `query_first` | eager exact maintenance |
| `balanced` | threshold `1000`, bytes `50000`, churn ratio `0.05` |
| `heavy_insert_skew` | threshold `1000`, bytes `40000` |
| `longrun_mixed_churn` | threshold `1000`, bytes `50000`, churn ratio `0.09` |

## Important Caveat

These are benchmark-backed local recommendations, not universal best
settings.

The policy studies showed:

- `query_first` is the clearest stable recommendation
- deferred winners are workload-sensitive
- heavier and more production-like churn traces do not justify a single
  universal deferred preset

So the recommendation helper is intentionally advisory, not automatic.

Supporting archived material is stored in:

- [`reports/maintenance-policy-sweep.md`](reports/maintenance-policy-sweep.md)
- [`reports/maintenance-policy-matrix.md`](reports/maintenance-policy-matrix.md)
- [`reports/maintenance-policy-repeatability.md`](reports/maintenance-policy-repeatability.md)
- [`reports/maintenance-longrun-benchmark.md`](reports/maintenance-longrun-benchmark.md)
- [`reports/maintenance-trace-profiles.md`](reports/maintenance-trace-profiles.md)
- [`data/diagnostics/`](data/diagnostics/)
