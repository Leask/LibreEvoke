# BM25v Milestone 2 Phase 3 Report

Generated at: `2026-05-14T01:23:01+00:00`

## Scope

Phase 3 tests the mutable-tail shape for the integrated graph engine:

```text
immutable base graph generation
+ append-only tail nodes
+ local tail-to-base repaired edges
+ local base-to-tail reverse repair edges
+ exact fused rerank over admitted candidates
```

The prototype is still a research harness, not product storage. It deliberately
keeps the old base graph readable while a repaired tail graph is built. If
tail repair or compaction is interrupted, the repair product can be discarded
and rebuilt from base generation plus committed tail debt.

## Benchmark

Fixture root: `/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k`

Datasets: `scifact, fiqa, scidocs, quora`

Model: `snowflake-256`

Docs per dataset: `2000`

Queries per dataset: `25`

Entry limit: `384`

Source probe limit: `256`

Visit budget: `500`

Tail ratios: `0.0, 0.01, 0.05, 0.1, 0.2`

## Results

### hybrid

| Tail ratio | Overlap | recall@100 | nDCG@10 | Candidates | Traversal ms | Rerank ms | Tail docs | Tail edges | Reverse edges | Repair ms | Bytes/doc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 0.998 | 0.883 | 0.706 | 500.0 | 0.474 | 0.186 | 0.0 | 0.0 | 0.0 | 0.000 | 396.2 |
| 0.01 | 0.998 | 0.883 | 0.706 | 500.0 | 0.479 | 0.184 | 20.0 | 667.5 | 667.5 | 12.506 | 397.3 |
| 0.05 | 0.998 | 0.883 | 0.706 | 500.0 | 0.547 | 0.217 | 100.0 | 3322.2 | 3322.2 | 43.055 | 401.5 |
| 0.10 | 0.998 | 0.883 | 0.706 | 500.0 | 0.673 | 0.265 | 200.0 | 6485.5 | 6485.5 | 109.343 | 406.9 |
| 0.20 | 0.998 | 0.883 | 0.706 | 500.0 | 0.508 | 0.187 | 400.0 | 12157.5 | 12157.5 | 195.782 | 415.5 |

### lexical

| Tail ratio | Overlap | recall@100 | nDCG@10 | Candidates | Traversal ms | Rerank ms | Tail docs | Tail edges | Reverse edges | Repair ms | Bytes/doc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 0.999 | 0.818 | 0.621 | 500.0 | 0.547 | 0.193 | 0.0 | 0.0 | 0.0 | 0.000 | 396.2 |
| 0.01 | 0.999 | 0.818 | 0.621 | 500.0 | 0.552 | 0.192 | 20.0 | 667.5 | 667.5 | 12.506 | 397.3 |
| 0.05 | 0.999 | 0.818 | 0.621 | 500.0 | 0.614 | 0.221 | 100.0 | 3322.2 | 3322.2 | 43.055 | 401.5 |
| 0.10 | 0.999 | 0.818 | 0.621 | 500.0 | 0.711 | 0.267 | 200.0 | 6485.5 | 6485.5 | 109.343 | 406.9 |
| 0.20 | 0.999 | 0.818 | 0.621 | 500.0 | 0.578 | 0.199 | 400.0 | 12157.5 | 12157.5 | 195.782 | 415.5 |

### vector

| Tail ratio | Overlap | recall@100 | nDCG@10 | Candidates | Traversal ms | Rerank ms | Tail docs | Tail edges | Reverse edges | Repair ms | Bytes/doc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 1.000 | 0.909 | 0.745 | 500.0 | 0.607 | 0.160 | 0.0 | 0.0 | 0.0 | 0.000 | 396.2 |
| 0.01 | 1.000 | 0.909 | 0.745 | 500.0 | 0.607 | 0.157 | 20.0 | 667.5 | 667.5 | 12.506 | 397.3 |
| 0.05 | 1.000 | 0.909 | 0.745 | 500.0 | 0.657 | 0.180 | 100.0 | 3322.2 | 3322.2 | 43.055 | 401.5 |
| 0.10 | 1.000 | 0.909 | 0.745 | 500.0 | 0.798 | 0.227 | 200.0 | 6485.5 | 6485.5 | 109.343 | 406.9 |
| 0.20 | 1.000 | 0.909 | 0.745 | 500.0 | 0.626 | 0.164 | 400.0 | 12157.5 | 12157.5 | 195.782 | 415.5 |

## Findings

The 0.00 row is the full compact graph baseline. Non-zero rows simulate writes
that have landed in an append-only tail while the old base generation remains
stable.

The repair strategy is intentionally local:

- tail nodes connect to base nodes through rabitq8 dense probes;
- tail nodes also connect through lexical and title evidence;
- repaired reverse edges let base traversal discover tail nodes;
- final scores still come from the exact fused oracle over admitted candidates.

This proves the engine can model mutable writes without rebuilding the whole
generation on every write. The remaining product question is whether the same
repair quality holds at 5k and 10k, and whether the tail overlay can be stored
as a compact append-only section instead of rewriting a full segment in the
Python harness.

## Phase 3 Decision

Proceed to Phase 4 validation if the 10% tail row stays near the 0% baseline.
If 20% tail materially regresses, treat that as a compaction threshold rather
than a design failure: the expected operational model is eventual background
compaction before tail debt grows without bound.

## Evidence Artifacts

- `scripts/benchmark_bm25v_mutable_tail_overlay.py`
- `docs/performance/data/diagnostics/bm25v-mutable-tail-phase3-2000d-25q.json`
