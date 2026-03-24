# Performance and Benchmarks

This directory is the benchmark root for `psql_bm25s`.

It gives the high-level map. Detailed benchmark reading is split across
the repository under this directory.

## Benchmark Layers

The project has benchmarked several different things:

1. public upstream `bm25s` numbers as a public reference
2. same-machine local upstream `bm25s` versus local `psql_bm25s`
3. mutable-maintenance write/read tradeoffs
4. maintenance-policy tuning under synthetic churn
5. production-shaped churn traces

## How To Read Results

The most meaningful comparisons are:

- same-machine local upstream `bm25s` versus local `psql_bm25s`
- mainline eager maintenance versus deferred maintenance presets

Cross-machine public comparisons are useful for “did we clear the public
bar?”, but not for precise engine-efficiency claims.

## Canonical Read Path

Performance conclusions should be anchored on:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

Those are the canonical exact BM25 retrieval APIs and the main benchmark
path.

## Focused Benchmark Pages

- [Read Performance](read-performance.md)
- [Mutable Maintenance Benchmarks](mutable-maintenance-benchmarks.md)
- [Maintenance Policy Tuning](maintenance-policy-tuning.md)

Primary source report:

- [`reports/read-performance-status.md`](reports/read-performance-status.md)

## Current Read

High-level conclusions:

- public upstream BEIR targets have been covered and exceeded in the
  benchmark suite
- same-machine results show the core is competitive, but SQL surface and
  workload shape matter
- `<=>` is useful for SQL-native ranked retrieval, but not the main
  fastest benchmark path

## Mutable Maintenance Read

Mainline mutable maintenance now provides:

- exact automatic reflection of `INSERT` and `UPDATE`
- exact delete convergence through `DELETE + VACUUM`
- much lower write-maintenance cost than eager full rebuilds
- exact reads through bounded overlays

The key tradeoff is:

- query performance stays first
- recommendation presets are still workload-sensitive

## Current Policy Guidance

Current benchmark-backed guidance:

- `query_first`
  - eager exact maintenance
- `balanced`
  - threshold `1000`
  - delta bytes `50000`
  - churn ratio `0.05`
- `heavy_insert_skew`
  - threshold `1000`
  - delta bytes `40000`
- `longrun_mixed_churn`
  - threshold `1000`
  - delta bytes `50000`
  - churn ratio `0.09`

These should be treated as strong local guidance, not universal best
settings.

Archived source reports and raw data live under:

- [`reports/`](reports/)
- [`data/`](data/)

## Short Reading Guide

If you only need the most important current signals:

- use [Read Performance](read-performance.md) for exact retrieval
  performance
- use [Mutable Maintenance Benchmarks](mutable-maintenance-benchmarks.md)
  for write/read maintenance tradeoffs
- use [Maintenance Policy Tuning](maintenance-policy-tuning.md) for
  deferred policy selection and tuning caveats
