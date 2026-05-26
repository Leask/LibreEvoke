# BM25v Tail PQ Automation Plan

Status: completed no-go diagnostic pass

Branch: `bm25v`

## Goal

Evaluate whether the existing `BM25VP1` product-quantized vector payload can
help the source-aware scheduler order exact vector checks inside the already
threatened BM25 tail.

This phase is intentionally diagnostic-only:

- PQ ADC may propose an order;
- PQ ADC must not skip a row;
- PQ ADC must not become a correctness certificate;
- exact/full-oracle guard semantics remain owned by the existing scheduler.

The target is narrow. If PQ ADC has stable ordering signal inside the tail, the
next scheduler experiment can check promising tail rows first and possibly
raise the top-k threshold earlier. If the signal is weak, the direction should
stay diagnostic-only.

## Implementation

Implemented:

- `scripts/bm25v_vector_pq_diag.c` now accepts an optional `rows_csv`
  argument and emits `row_distances` for those rows.
- `scripts/test_bm25v_vector_pq_diag.py` covers the row-distance probe.
- `scripts/analyze_bm25v_tail_pq_probe.py` reconstructs the same fixture
  segment order, rebuilds the threatened BM25 prefix window, probes `BM25VP1`
  ADC distances for those rows, and compares PQ ordering with exact L2 vector
  ordering.
- The analyzer now also runs an offline prioritizer simulation. For the same
  threatened BM25 tail rows, it compares the original BM25 tail order, pure PQ
  ADC order, and a rank-sum hybrid order against the exact-vector order. This
  measures whether a future scheduler could inspect important exact-vector
  rows earlier without changing the candidate set.
- The analyzer can use `--fallback-query-payload` when an older q0-q24 source
  sweep retained aggregate source telemetry but not the per-query JSON files.
  A single kept query payload supplies the segment artifact and stable index
  parameters, while the q0-q24 aggregate supplies the source summaries.

## Medium Probe

Command:

```bash
python3 scripts/analyze_bm25v_tail_pq_probe.py \
  --source-output /tmp/bm25v-tail-compact-q11-keep.json \
  --source-output /tmp/bm25v-tail-compact-q14_20-keep.json \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_10k_trunc1536/beir-scidocs-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_10k_trunc1536/beir-scidocs-bge-m3/queries.jsonl \
  --output /tmp/bm25v-tail-pq-probe-q11_14_20.json \
  --report /tmp/bm25v-tail-pq-probe-q11_14_20.md
```

Result:

| Query | Tail rows | Spearman exact vector vs PQ ADC | Top 25% recall | Best exact vector row rank in PQ | PQ tail bytes | Scalar prefetch bytes | Byte reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 40 | 0.600 | 0.500 | 8 | 640 | 61440 | 96.0x |
| 14 | 20 | 0.203 | 0.600 | 1 | 320 | 20480 | 64.0x |
| 20 | 30 | 0.560 | 0.250 | 3 | 480 | 51200 | 106.7x |

Aggregate:

- exact/full-oracle exact stayed true for all inputs;
- mean Spearman was about `0.454`;
- mean top-quarter recall was about `0.45`;
- mean byte reduction versus scalar prefetch bytes was about `88.9x`;
- decision: `mixed_tail_pq_signal`.

## Decision

Do not implement a C scheduler prototype for this phase.

Do not use `BM25VP1` ADC as a skip condition or certificate.

The byte signal is strong, but the ranking signal is mixed. q11 and q20 are
encouraging enough for an ordering-only experiment, while q14 is too weak to
justify replacing the existing tail proof path.

The only acceptable next scheduler experiment is an opt-in prioritizer:

1. keep the exact threatened BM25 tail set unchanged;
2. order exact vector checks by PQ ADC inside that set;
3. never drop unvisited tail rows because of PQ;
4. fall back to the existing proof logic for correctness;
5. accept the experiment only if exact score evaluations or tail proof time
   improve without changing exact/full-oracle results.

Reject any design that turns PQ ADC into an approximate fused-score bound.

## Expanded q0-q24 Validation

Quora5k and SciDocs10k-trunc1536 were used as the medium validation set:

```bash
python3 scripts/analyze_bm25v_tail_pq_probe.py \
  --source-output /tmp/bm25v-tail-pq-quora5k-q0_24-keep.json \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-quora-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-quora-bge-m3/queries.jsonl \
  --output /tmp/bm25v-tail-pq-quora5k-q0_24-analysis.json \
  --report /tmp/bm25v-tail-pq-quora5k-q0_24-analysis.md

python3 scripts/analyze_bm25v_tail_pq_probe.py \
  --source-output /tmp/bm25v-source-aware-foldin-q0-24/scidocs10k-trunc1536/scidocs10k-trunc1536-source-aware-q0-24.json \
  --fallback-query-payload /tmp/bm25v-tail-pq-scidocs10k-q0_24-keep-queries/source-union-query-0.json \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_10k_trunc1536/beir-scidocs-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_10k_trunc1536/beir-scidocs-bge-m3/queries.jsonl \
  --output /tmp/bm25v-tail-pq-scidocs10k-q0_24-analysis.json \
  --report /tmp/bm25v-tail-pq-scidocs10k-q0_24-analysis.md
```

Results:

| Dataset | Queries | Decision | Mean Spearman | Mean top-25% recall | Mean best exact-vector rank, BM25/PQ/Hybrid | Mean top-25% rank, BM25/PQ/Hybrid | Mean byte reduction |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: |
| Quora5k | 25 | `mixed_tail_pq_signal` | 0.702 | 0.632 | 10.84 / 4.40 / 6.40 | 10.24 / 5.91 / 7.02 | 69.25x |
| SciDocs10k-trunc1536 | 25 | `mixed_tail_pq_signal` | 0.631 | 0.545 | 15.00 / 5.60 / 9.48 | 11.95 / 7.31 / 8.54 | 62.46x |

Interpretation:

- Pure PQ ADC order consistently inspects exact-vector-important rows earlier
  than the current BM25 tail order.
- The rank-sum hybrid order is worse than pure PQ on both medium datasets,
  which means a naive fused prioritizer does not yet justify C hot-path work.
- The current source-aware scheduler already keeps threatened BM25 tails small
  enough that reordering alone has no proven exact-evaluation reduction.
- Promoting this into C before a large-tail workload appears would add hot-path
  complexity for an unproven latency win.

Go/No-Go:

- Go for retaining the analyzer and offline evidence.
- No-Go for implementing `source_aware_verify_pq_tail_order` in C during this
  phase.
- Revisit only if a future workload produces large threatened tails where exact
  check order, not only exact check count, is a measured bottleneck.
