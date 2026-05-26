# BM25v V1 Status

Status: V1 research baseline frozen for SQL/storage engineering planning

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
remaining work is now engineering: carry the accepted compact-proof engine path
into PostgreSQL-owned storage and a small SQL/API surface.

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
| Scheduler | `source_aware_verify_tail_vector_upper` with `BM25VU5` compact proof is the accepted pre-SQL target; `source_aware_verify` remains the baseline guard. |
| Guard harness | `scripts/benchmark_bm25v_source_aware_pressure.py` is the preferred repeat-stable pressure wrapper. |
| Compact proof | `BM25VU5` stores query-local vector-upper proof rows in BM25 source order and safely falls back when its prefix is insufficient. |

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

## Accepted Compact-Proof Target

`BM25VU5` is now the accepted pre-SQL physical-source target. It replaces the
old "next boundary" language around `BM25VU1`/`BM25VU2`/`BM25VU3`/`BM25VU4`:
those sections remain useful evidence and fallback machinery, but the next
engineering phase should start from `BM25VU5`.

Latest validation:

- Quora500 q0-q2 repeat `2`: VU5 reduced split-overlay payload from `3.75KB`
  to `0.75KB` and stayed exact/full-oracle exact.
- Quora5k q0-q24 repeat `3`: VU5 reduced split-overlay payload from
  `44.55KB` to `0.81KB` and stayed exact/full-oracle exact.
- SciDocs5k q0-q24 repeat `3`: VU5 stayed exact/full-oracle exact with the
  same `0.81KB` overlay shape.
- On the 5k fixtures, the compact-proof section was `732B` with `40` proof
  rows and a compact row ratio of `0.008`.
- Quora500 q0 prefix multiplier `1`: short compact-proof coverage still stayed
  exact by falling back to the older vector-upper readers for uncovered slots.

## Current Baseline Guard

Use repeat medians and exact-score counters on the local Mac. Single wall-clock
runs are too noisy.

Latest recorded regression:
[docs/performance/reports/bm25v-v1-regression-20260506.md](../../performance/reports/bm25v-v1-regression-20260506.md).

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

The next phase should not search for more pre-SQL engine layouts by default.
It should define the PostgreSQL-owned storage boundary for `BM25VU5`, then
design the smallest SQL/API surface that can expose the exact source-union
semantics without leaking research-only scheduler knobs.
