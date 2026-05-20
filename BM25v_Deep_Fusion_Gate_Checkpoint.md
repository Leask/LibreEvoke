# BM25v Deep Fusion Gate Checkpoint

Generated at: `2026-05-20`

Base milestone: `bm25v-milestone-2-source-union-v0`

## Scope

This checkpoint starts the Deep Fusion Gate after Source-Union V0 was saved as
the stable baseline. The goal is to test whether the all-in-one hybrid graph
can replace source-union as the BM25v product engine before public API work
begins.

## Existing Foundation

The compact graph segment path already exists:

- `scripts/bm25v_hybrid_graph_segment.py`
- `scripts/test_bm25v_hybrid_graph_segment.py`
- `scripts/benchmark_bm25v_graph_segment.py`
- `scripts/benchmark_bm25v_graph_entry_selection.py`
- `scripts/benchmark_bm25v_mutable_tail_overlay.py`

Validation run in this checkpoint:

```bash
python3 scripts/test_bm25v_hybrid_graph_segment.py
python3 scripts/test_bm25v_segment_format.py
```

Both tests passed.

## 5k / q20 Compact Segment Smoke

Command shape:

```bash
python3 scripts/benchmark_bm25v_graph_segment.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_snowflake_pg_phase4_15x20k_q300 \
  --datasets scifact,scidocs,fiqa,nfcorpus,quora \
  --docs-limit 5000 \
  --query-limit 20 \
  --top-k 100 \
  --visit-budget 500 \
  --output docs/performance/data/diagnostics/bm25v-deep-fusion-graph-segment-5k-q20-smoke.json
```

Result:

| Metric | Value |
| --- | ---: |
| Segment overlap vs Python graph | 1.0000 |
| Segment overlap vs exact fused | 0.9890 |
| Candidate count | 500.0 |
| Segment traversal ms | 1.7560 |
| Exact oracle ms | 149.0492 |
| Segment bytes/doc | 406.5 |
| Edges/doc | 31.9 |
| qrels recall@100 | 0.7226 |
| qrels nDCG@10 | 0.5845 |

Interpretation: the compact segment preserves the Python all-in-one graph
result at the 5k/q20 smoke scale. The graph itself is viable; the main blocker
is how to select entries without using exact-guided control.

## 5k / q20 Entry Selection Smoke

Three entry/probe configurations were tested on the same dataset subset.

| Config | Source-aware entries | Visit budget | Source-aware overlap | Source-aware recall@100 | Candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| entry64/probe512 | 64.0 | 500 | 0.7621 | 0.7266 | 500.0 |
| entry256/probe2048 | 256.0 | 500 | 0.9346 | 0.7187 | 500.0 |
| entry256/probe2048/v750 | 256.0 | 750 | 0.9496 | 0.7222 | 750.0 |
| entry512/probe4096 | 512.0 | 500 | 0.9340 | 0.7049 | 500.0 |

Controls:

| Config | Exact-guided overlap | Exact-guided candidates |
| --- | ---: | ---: |
| 5k/q20 compact segment | 0.9890 | 500.0 |
| entry-selection controls | 0.9889 to 0.9944 | 500.0 to 750.0 |

Interpretation:

- exact-guided traversal proves the graph can cover near-exact top-k with 500
  candidates;
- current `source_aware` entry selection is not enough at 5k;
- widening entry count from 64 to 256 helps a lot, but 512 does not improve
  the combined source-aware strategy;
- increasing visit budget to 750 improves overlap, but spends more candidates
  than Source-Union V0 and still does not reach exact-guided quality;
- the next blocker is entry scoring / entry ownership, not compact segment
  correctness.

## Decision

Proceed with Deep Fusion Gate, but do not move to 15-dataset q100 yet.

The next engineering target should be source-aware entry selection, not segment
format. Good next candidates:

1. learn or derive a fused entry priority from query lexical density and vector
   confidence instead of simply unioning lexical and vector probes;
2. add graph-level entry blocks or hubs that are selected by field/term labels
   plus vector centroid proximity;
3. store per-entry lexical coverage summaries so lexical and vector probes are
   not both broad and redundant;
4. test whether exact-guided successful entries can be approximated by
   query-independent entry metadata.

Promotion remains blocked until a non-exact-guided entry path gets close to
the exact-guided graph overlap while keeping candidate count competitive with
Source-Union V0.

## Evidence Artifacts

- `docs/performance/data/diagnostics/bm25v-deep-fusion-graph-segment-5k-q20-smoke.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-smoke.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-wide.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-wide-v750.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-entry512.json`
