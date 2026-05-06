# BM25v Tail PQ Automation Plan

Status: completed diagnostic pass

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
