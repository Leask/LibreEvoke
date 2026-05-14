# BM25v Milestone 2 Phase 2 Report

Generated at: `2026-05-14T01:02:11+00:00`

## Scope

Phase 2 replaces the Phase 1 research shortcut where graph traversal was
prioritized by exact fused scores for every document. The new production-like
path admits entry candidates from source-aware probes, traverses the compact
graph using cheap node/edge hints, and exact-reranks only admitted candidates.

Implemented entry sources:

- static anchors as a low-quality baseline;
- lexical postings as a cheap lexical seed;
- lexical BM25 probe over the posting union;
- vector LSH as a cheap but weak vector seed;
- vector ANN-proxy probe as a stand-in for VectorChord/rabitq8 or a future
  graph-native vector entry source;
- source-aware combined mode.

Important caveat: the Python `vector_probe_only` path currently uses a
normalized vector scan to emulate a high-recall ANN entry source. Product code
must replace this with VectorChord/rabitq8 or a graph-native vector source.
It is not final product behavior.

## Benchmark

Fixture root: `/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k`

Datasets: `scifact, fiqa, scidocs, quora`

Model: `snowflake-256`

Docs per dataset: `2000`

Queries per dataset: `25`

Entry limit: `384`

Source probe limit: `256`

Visit budget: `500`

## Query-Class Summary

| Query class | Exact-guided overlap | Source-aware overlap | Source-aware recall@100 | Source-aware nDCG@10 | Entries | Candidates | Traversal ms | Rerank ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid | 0.998 | 0.998 | 0.883 | 0.706 | 383.1 | 500.0 | 0.468 | 0.176 |
| lexical | 0.996 | 0.999 | 0.818 | 0.621 | 258.4 | 500.0 | 0.529 | 0.188 |
| vector | 0.998 | 1.000 | 0.909 | 0.745 | 259.3 | 500.0 | 0.508 | 0.133 |

## Hybrid Selector Ablation

| Selector | Overlap | recall@100 | nDCG@10 | Entries | Candidates | Traversal ms | Rerank ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Exact-guided control | 0.998 | 0.883 | 0.706 | 36.7 | 500.0 | 1.176 | 0.000 |
| Static anchors | 0.318 | 0.235 | 0.203 | 4.0 | 500.0 | 0.770 | 0.160 |
| Lexical postings | 0.902 | 0.880 | 0.706 | 377.2 | 500.0 | 0.419 | 0.144 |
| Lexical BM25 probe | 0.926 | 0.882 | 0.706 | 254.8 | 500.0 | 0.546 | 0.188 |
| Vector LSH | 0.309 | 0.250 | 0.221 | 3.9 | 500.0 | 0.709 | 0.172 |
| Vector ANN-proxy probe | 0.854 | 0.885 | 0.707 | 256.0 | 500.0 | 0.538 | 0.153 |
| Source-aware combined | 0.998 | 0.883 | 0.706 | 383.1 | 500.0 | 0.468 | 0.176 |

## Findings

The first source-aware attempt failed because entry seeds were only queued, not
guaranteed to be admitted. Graph expansion could crowd out lower-priority
seeds before the candidate budget filled. Phase 2 fixes that by admitting
entry seeds first, then expanding outward.

After that correction, source-aware combined mode reaches:

- hybrid top100 overlap: `0.998`;
- lexical-only top100 overlap: `0.999`;
- vector-only top100 overlap: `1.000`.

The ablation is clear:

- static anchors are not enough;
- raw vector LSH is not enough;
- lexical postings alone recover qrels quality but lose exact top100 overlap;
- lexical BM25 probe and vector ANN-proxy probe are both necessary;
- combining lexical and vector probes restores exact-guided quality while
  keeping exact rerank bounded to 500 candidates.

## Phase 2 Decision

Proceed to Phase 3: mutable-tail graph overlay.

The source-aware entry path is now strong enough at 2k to continue. The next
risks are:

1. replace the Python vector scan proxy with a real ANN or graph-native vector
   entry source;
2. validate the same entry path at 5k and 10k;
3. add mutable-tail entries and repaired edges without regressing this source
   admission behavior.

## Evidence Artifacts

- `scripts/benchmark_bm25v_graph_entry_selection.py`
- `docs/performance/data/diagnostics/bm25v-graph-entry-selection-phase2-2000d-25q.json`
