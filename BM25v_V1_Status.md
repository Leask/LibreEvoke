# BM25v V1 Status

Status: V1 research baseline frozen for the next physical-source phase

Branch: `bm25v`

## Summary

BM25v V1 is currently a PostgreSQL-facing source-union research engine, not a
production index access method.

The V1 result is useful because it has a stable exactness contract:

- generation-owned BM25 lexical candidate and score source;
- generation-owned vector candidate source;
- optional full-vector payload for full-oracle scoring truth;
- source-aware scheduler with exact/full-oracle guard coverage;
- repeated pressure benchmarks that separate noisy wall-clock timing from
  stable exact-score and source-pressure counters.

The next useful work should not tune broad scheduler constants again. The
remaining bottleneck is structural: exact source-aware queries still spend
work proving that threatened BM25 tail rows cannot beat the current fused
top-k threshold.

The full pre-SQL exploration closeout is recorded in
[BM25v_Engine_Exploration_Closeout.md](BM25v_Engine_Exploration_Closeout.md).
That document is the current decision point for whether BM25v should continue
engine work or move into SQL/API productization.

## Stable V1 Components

| Area | Current status |
| --- | --- |
| Vector source | `BM25VP1` product-quantized vector candidate source is generation-owned. |
| Lexical source | `BM25VR2` lexical row postings are generation-owned and C-readable. |
| Full-vector truth | Optional `BM25VV1` stores row-major `float4` vectors for full-oracle guard runs. |
| Source-union executor | `psql_bm25s_bm25v_index_query_source_union(...)` runs generation-owned vector/BM25 sources and exact-reranks the final union. |
| Scheduler | `source_aware_verify` is the current primary scheduler. |
| Guard harness | `scripts/benchmark_bm25v_source_aware_pressure.py` is the preferred repeat-stable pressure wrapper. |

## Exactness Contract

BM25v separates freshness from ranking correctness.

For the searched generation, V1 must preserve exact fused ranking under the
configured scoring truth:

- generation-owned exactness uses the indexed compressed/vector payload
  available in the generation;
- full-oracle exactness uses optional `BM25VV1` when the benchmark needs to
  compare against original float vectors;
- approximate sources such as PQ ADC may propose source order, but final
  returned scores must be exact under the selected scoring truth;
- any scheduler shortcut must either prove safety or fall back to the existing
  source-aware path.

## Diagnostic-Only Components

The following components are valuable evidence but should not be promoted into
the hot scheduler path as currently designed:

| Component | Decision |
| --- | --- |
| More hIVF bound tuning | Not the next high-leverage path; vector bounds alone do not solve the remaining fused tail pressure. |
| Broad `BM25VC1` query-label stream prefetch | Rejected as a scheduler source because active-label streams are too broad on pressure queries. |
| Current `BM25VT1` tail-compact label/block layout | Rejected for scheduler integration because filtered tail rows still touch too many label/block refs. |
| Tail-PQ ordering | Keep as offline diagnostic; PQ order is useful but not a correctness certificate and does not yet justify a C hot path. |
| Scheduler knob sweeps | Current defaults survived the repeat guards; further coarse tuning moves work between stop reasons rather than reducing it. |

## Current Baseline Guard

Use repeat medians and exact-score counters on the local Mac. Single wall-clock
runs are too noisy.

Latest recorded regression:
[docs/performance/reports/bm25v-v1-regression-20260506.md](docs/performance/reports/bm25v-v1-regression-20260506.md).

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
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200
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
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200
```

Acceptance remains:

- `all_exact=true`;
- `all_full_oracle_exact=true`;
- mean and median exact score evaluations do not increase;
- median latency or stable internal phase counters improve before accepting a
  performance claim.

## Next Boundary

The next phase should design a selective tail-aware physical source.

That source must begin from the threatened BM25 tail window that the scheduler
already knows about. It should not materialize every query-active label stream.
The goal is to reduce scattered vector-upper and exact-tail proof work without
changing ranking semantics.

The first diagnostic estimator for this boundary is recorded in
[docs/performance/reports/bm25v-tail-aware-source-20260506.md](docs/performance/reports/bm25v-tail-aware-source-20260506.md).
It shows enough stable read-work signal to proceed to a real `BM25VU1`
segment-format prototype while keeping the scheduler unchanged.

That segment-format prototype is now recorded in
[docs/performance/reports/bm25v-tail-aware-proof-segment-20260506.md](docs/performance/reports/bm25v-tail-aware-proof-segment-20260506.md).
The medium read-work validation is now recorded in
[docs/performance/reports/bm25v-tail-aware-proof-read-work-20260506.md](docs/performance/reports/bm25v-tail-aware-proof-read-work-20260506.md).
It preserved exact/full-oracle exactness and showed enough direct-row proof
read-work signal to justify a guarded scheduler probe.

The projection-guard simulation is now recorded in
[docs/performance/reports/bm25v-tail-aware-guarded-probe-20260506.md](docs/performance/reports/bm25v-tail-aware-guarded-probe-20260506.md).
It proves that the current `BM25VU1` section can cover the reconstructed tail
rows with a compact direct-row projection. It does not yet replace the C
proof path, because that path needs query-dependent vector-upper code/error
inputs and the current `BM25VU1` payload stores lexical upper values. The
scheduler remains unchanged until a scheduler-ready vector-upper payload is
designed and validated against the same medium guard.

That vector-upper input checkpoint is now recorded in
[docs/performance/reports/bm25v-tail-vector-upper-probe-20260506.md](docs/performance/reports/bm25v-tail-vector-upper-probe-20260506.md).
`BM25VU2` can compute the true query-dependent vector upper from direct
code/error rows and preserved exactness on the same six-query medium run. The
guard accepted 5/6 queries and fell back once, so the next boundary is a
guarded scheduler experiment with strict fallback, not unconditional source
replacement.
