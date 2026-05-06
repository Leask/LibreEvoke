# BM25v V1 Regression, 2026-05-06

Branch: `bm25v`

Artifact:
[`bm25v-v1-regression-20260506-current.json`](../data/diagnostics/bm25v-v1-regression-20260506-current.json)

## Purpose

This run freezes the current BM25v V1 source-aware baseline before the next
tail-aware physical-source phase.

The goal was not to test a new optimization. It was to verify that the current
`source_aware_verify` scheduler still has exact/full-oracle exact behavior and
repeat-stable performance counters on the local Mac development environment.

## Configuration

- Scheduler: `source_aware_verify`
- Stream row cap: `0`
- Full-vector rerank guard: enabled by the source-aware pressure wrapper
- Repeats: `3`
- Load gate: `--max-load1 24`
- Memory gate: `--min-memory-free-percent 20`

## Results

| Case | Queries | Exact | Full oracle | Mean ms | Median ms | Min ms | Max ms | Mean exact evals | Median exact evals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciDocs10k truncated | `5,11,14` | yes | yes | 3.717 | 3.460 | 3.105 | 4.585 | 36.000 | 36.000 |
| Quora5k | `15,21,24` | yes | yes | 3.760 | 3.813 | 2.941 | 4.527 | 36.000 | 36.000 |

## Interpretation

The current V1 baseline remains safe:

- exact/full-oracle exactness passed on both pressure and non-interference
  guards;
- exact score evaluations were stable across repeats;
- wall-clock latency remained noisy but bounded, so future optimization claims
  should continue to use repeat medians and exact-score counters rather than a
  single run.

This supports moving the next research step away from coarse scheduler tuning
and toward a new tail-aware physical source.

## Commands

SciDocs pressure guard:

```bash
python3 scripts/benchmark_bm25v_source_aware_pressure.py \
  --cases scidocs10k-trunc1536 \
  --query-indices 5,11,14 \
  --query-limit 25 \
  --scheduler source_aware_verify \
  --stream-row-cap 0 \
  --repeat 3 \
  --max-load1 24 \
  --min-memory-free-percent 20 \
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200 \
  --work-dir /tmp/bm25v-v1-regression-20260506/scidocs10k-q5_11_14 \
  --output /tmp/bm25v-v1-regression-20260506/scidocs10k-q5_11_14/summary.json \
  --report /tmp/bm25v-v1-regression-20260506/scidocs10k-q5_11_14/summary.md
```

Quora non-interference guard:

```bash
python3 scripts/benchmark_bm25v_source_aware_pressure.py \
  --cases quora5k \
  --query-indices 15,21,24 \
  --query-limit 25 \
  --scheduler source_aware_verify \
  --stream-row-cap 0 \
  --repeat 3 \
  --max-load1 24 \
  --min-memory-free-percent 20 \
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200 \
  --work-dir /tmp/bm25v-v1-regression-20260506/quora5k-q15_21_24 \
  --output /tmp/bm25v-v1-regression-20260506/quora5k-q15_21_24/summary.json \
  --report /tmp/bm25v-v1-regression-20260506/quora5k-q15_21_24/summary.md
```
