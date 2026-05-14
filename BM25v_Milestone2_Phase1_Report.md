# BM25v Milestone 2 Phase 1 Report

Generated at: `2026-05-14T00:47:51+00:00`

## Scope

Phase 1 implements the first compact segment version of the all-in-one hybrid
graph selected by the deep-engine exploration report.

The implemented path covers the six planned steps:

1. compact segment writer/reader;
2. binary storage for doc nodes, graph edges, edge class, doc slot, and source
   hints;
3. deterministic segment traversal;
4. round-trip tests and smoke benchmark;
5. 2k fixture rerun against exact hybrid oracle and Python graph prototype;
6. segment size/build/query report.

## Segment Format

The prototype segment stores:

- one node record per document;
- sorted adjacency records by target slot;
- edge class metadata: dense, lexical, title, mutable-tail, or hybrid;
- lexical and vector source hints per node;
- deterministic traversal over the compact adjacency section.

The current Python reader caches decoded adjacency lists after opening the
segment. This keeps traversal comparable to the Python graph prototype while
still validating the binary writer/reader contract. A future C/PostgreSQL
reader should traverse the same layout without Python object overhead.

## 2k Benchmark Summary

Fixture root: `/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k`

Datasets: `scifact, fiqa, scidocs, quora`

Model: `snowflake-256`

Queries per dataset: `25`

Visit budget: `500`

Cross-dataset mean:

| Metric | Value |
| --- | --- |
| Top100 overlap vs exact | 0.998 |
| Top100 overlap vs Python graph | 1.000 |
| qrels recall@100 | 0.883 |
| qrels nDCG@10 | 0.706 |
| Segment candidates | 500.0 |
| Segment traversal ms | 1.180 |
| Exact oracle ms | 62.849 |
| Segment bytes/doc | 396.1 |
| Edges/doc | 31.0 |
| Build ms/dataset | 60.3 |
| Open ms/dataset | 43.1 |

Dataset details:

| Dataset | Overlap vs exact | Overlap vs Python | qrels recall@100 | qrels nDCG@10 | Candidates | Segment ms | Bytes/doc | Build ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | 0.998 | 1.000 | 0.944 | 0.683 | 500.0 | 1.181 | 379.3 | 57.2 |
| quora | 0.995 | 1.000 | 1.000 | 0.959 | 500.0 | 1.101 | 363.6 | 56.6 |
| scidocs | 1.000 | 1.000 | 0.628 | 0.375 | 500.0 | 1.213 | 425.2 | 63.9 |
| scifact | 1.000 | 1.000 | 0.960 | 0.807 | 500.0 | 1.223 | 416.4 | 63.7 |

## Interpretation

The compact segment path reproduces the Python all-in-one graph result:

- mean top100 overlap versus exact hybrid oracle is `0.998`;
- mean top100 overlap versus the Python graph prototype is `1.000`;
- each dataset matched the Python graph ranking for all tested queries;
- qrels recall/nDCG matches the deep-engine all-in-one graph result.

The segment prototype therefore satisfies the Phase 1 correctness goal. It is
not yet the final physical layout. The main unresolved issue is not recall; it
is the next engineering layer:

- source-aware entry selection must avoid scoring all documents before graph
  traversal;
- mutable-tail overlay must be encoded as a first-class graph section;
- 5k and 10k validation must confirm that the near-exact result survives
  beyond the 2k fixture.

## Phase 1 Decision

Proceed to Milestone 2 Phase 2: source-aware entry selection.

The all-in-one graph path remains the leading productization candidate. The
fallback path remains the Milestone 1 VU5 + VectorChord/rabitq8 candidate
source if Phase 2 or Phase 3 fails at larger scale.

## Evidence Artifacts

- `scripts/bm25v_hybrid_graph_segment.py`
- `scripts/test_bm25v_hybrid_graph_segment.py`
- `scripts/benchmark_bm25v_graph_segment.py`
- `docs/performance/data/diagnostics/bm25v-graph-segment-phase1-2000d-25q.json`
