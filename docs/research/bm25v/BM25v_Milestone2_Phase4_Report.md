# BM25v Milestone 2 Phase 4 Report

Generated at: `2026-05-14T01:34:35+00:00`

## Scope

Phase 4 adds a main-equivalent relevance matrix for BM25v. The metric formulas
match the existing PG18 quality matrix:

- `nDCG@10`;
- `MAP@100`;
- `recall@100`;
- `precision@10`.

The baseline is a main-style BM25 lexical oracle over the same fixture. The
candidate paths are:

- BM25v exact fused oracle;
- integrated graph + rabitq8 entry source + mutable-tail repair at 0%, 10%,
  and 20% tail.

This report evaluates correctness and recall first. Query-path timings in this
Python harness are diagnostic only; they are not PostgreSQL AM performance
numbers.

## Primary Matrix: 2k Snowflake

Fixture root: `/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k`

Datasets: `scifact, fiqa, scidocs, quora`

Model: `snowflake-256`

Docs per dataset: `2000`

Queries per dataset: `50`

Tail ratios: `0.0, 0.1, 0.2`

| Variant | present recall@100 | present nDCG@10 | present MAP@100 | present P@10 | full recall@100 | overlap vs exact | candidates | traversal ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25v exact fused oracle | 0.897063 | 0.695535 | 0.643185 | 0.173000 | 0.897063 | 1.000000 | n/a | n/a |
| BM25v integrated graph tail 0.00 | 0.897063 | 0.695535 | 0.643185 | 0.173000 | 0.897063 | 0.998800 | 500.000 | 0.496 |
| BM25v integrated graph tail 0.10 | 0.897063 | 0.695535 | 0.643185 | 0.173000 | 0.897063 | 0.998800 | 500.000 | 0.481 |
| BM25v integrated graph tail 0.20 | 0.897063 | 0.695535 | 0.643185 | 0.173000 | 0.897063 | 0.998800 | 500.000 | 0.482 |
| main-style BM25 lexical | 0.816266 | 0.606814 | 0.554721 | 0.146500 | 0.816266 | 0.642200 | n/a | n/a |

Primary delta versus main-style lexical: `recall@100 +0.080798`, `nDCG@10 +0.088721`, `MAP@100 +0.088463`, `P@10 +0.026500`.

### Dataset Breakdown

| Dataset | Variant | present recall@100 | present nDCG@10 | overlap vs exact |
| --- | --- | --- | --- | --- |
| scifact | main-style BM25 lexical | 0.960000 | 0.753111 | 0.618400 |
| scifact | BM25v exact fused oracle | 0.980000 | 0.821107 | 1.000000 |
| scifact | BM25v integrated graph tail 0.00 | 0.980000 | 0.821107 | 0.999200 |
| scifact | BM25v integrated graph tail 0.10 | 0.980000 | 0.821107 | 0.999200 |
| scifact | BM25v integrated graph tail 0.20 | 0.980000 | 0.821107 | 0.999200 |
| fiqa | main-style BM25 lexical | 0.798825 | 0.483813 | 0.667200 |
| fiqa | BM25v exact fused oracle | 0.950254 | 0.659266 | 1.000000 |
| fiqa | BM25v integrated graph tail 0.00 | 0.950254 | 0.659266 | 1.000000 |
| fiqa | BM25v integrated graph tail 0.10 | 0.950254 | 0.659266 | 1.000000 |
| fiqa | BM25v integrated graph tail 0.20 | 0.950254 | 0.659266 | 1.000000 |
| scidocs | main-style BM25 lexical | 0.521000 | 0.282650 | 0.679200 |
| scidocs | BM25v exact fused oracle | 0.658000 | 0.353461 | 1.000000 |
| scidocs | BM25v integrated graph tail 0.00 | 0.658000 | 0.353461 | 0.999200 |
| scidocs | BM25v integrated graph tail 0.10 | 0.658000 | 0.353461 | 0.999200 |
| scidocs | BM25v integrated graph tail 0.20 | 0.658000 | 0.353461 | 0.999200 |
| quora | main-style BM25 lexical | 0.985238 | 0.907681 | 0.604000 |
| quora | BM25v exact fused oracle | 1.000000 | 0.948307 | 1.000000 |
| quora | BM25v integrated graph tail 0.00 | 1.000000 | 0.948307 | 0.996800 |
| quora | BM25v integrated graph tail 0.10 | 1.000000 | 0.948307 | 0.996800 |
| quora | BM25v integrated graph tail 0.20 | 1.000000 | 0.948307 | 0.996800 |

## Scale Probe: 5k SciDocs BGE-M3

Fixture root: `/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k`

Datasets: `scidocs`

Model: `bge-m3`

Docs per dataset: `5000`

Queries per dataset: `100`

| Variant | present recall@100 | present nDCG@10 | present MAP@100 | present P@10 | full recall@100 | overlap vs exact | candidates | traversal ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25v exact fused oracle | 0.544000 | 0.272679 | 0.193909 | 0.145000 | 0.544000 | 1.000000 | n/a | n/a |
| BM25v integrated graph tail 0.00 | 0.544000 | 0.272679 | 0.193909 | 0.145000 | 0.544000 | 0.998900 | 500.000 | 0.535 |
| BM25v integrated graph tail 0.10 | 0.544000 | 0.272679 | 0.193909 | 0.145000 | 0.544000 | 0.998900 | 500.000 | 0.529 |
| BM25v integrated graph tail 0.20 | 0.544000 | 0.272679 | 0.193909 | 0.145000 | 0.544000 | 0.998900 | 500.000 | 0.523 |
| main-style BM25 lexical | 0.465500 | 0.228797 | 0.159069 | 0.119000 | 0.465500 | 0.692200 | n/a | n/a |

Scale delta versus main-style lexical: `recall@100 +0.078500`, `nDCG@10 +0.043882`, `MAP@100 +0.034840`, `P@10 +0.026000`.

## Findings

The primary 2k Snowflake matrix is the cleanest standard baseline because all
four datasets use qrels-aware fixtures. BM25v exact fused improves mean
`recall@100` from
`0.816266`
to
`0.897063`.

The integrated graph path matches the exact fused qrels metrics at 0%, 10%,
and 20% tail. Its mean top-100 overlap versus exact fused is
`0.998800`
at 10% tail. That supports the Phase 3 conclusion that mutable-tail repair is
not hurting recall on the current qrels-aware fixtures.

The 5k SciDocs+BGE-M3 probe repeats the same pattern at larger scale:
BM25v exact fused improves `recall@100` from
`0.465500`
to
`0.544000`,
and integrated graph tail 0/10/20% keeps the same qrels metrics with overlap
`0.998900`.

## Caveats

- The main baseline here is a lexical oracle using the same fixture and qrels
  formulas, not a live PostgreSQL SQL benchmark run.
- The primary matrix uses Snowflake 256-dimensional qrels-aware fixtures; the
  5k probe uses the existing SciDocs BGE-M3 fixture because 5k Snowflake
  fixtures are not currently present.
- The vector entry source is rabitq8-style int8 code scan in the Python
  harness. Product scale should replace the local scan with VectorChord
  `vchordrq` or a graph-native ANN source.
- Tail repair currently rewrites a full compact segment in the harness. The
  product design still needs an append-only mutable-tail section.

## Phase 4 Decision

Proceed with broader 5k/10k validation once qrels-aware Snowflake fixtures are
available. The current data is strong enough to keep the integrated graph as
the main M2 productization candidate.

## Evidence Artifacts

- `scripts/benchmark_bm25v_phase4_recall_matrix.py`
- `docs/performance/data/diagnostics/bm25v-phase4-recall-matrix-2k-snowflake.json`
- `docs/performance/data/diagnostics/bm25v-phase4-recall-matrix-5k-scidocs-bge.json`
