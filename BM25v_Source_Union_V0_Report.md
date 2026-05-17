# BM25v Source-Union V0 Engineering Report

Generated at: `2026-05-17`

## Scope

This report starts the BM25v V0 productization line after the field/term
frontier-next checkpoint. The field/term stored-bound family remains correct,
but it is not promotable because q100 materialization is still far above the
source-union baseline.

The current V0 target is PostgreSQL-owned source-union:

- vector candidates come from generation-owned `BM25VP1`;
- lexical row scoring comes from generation-owned `BM25VR2`;
- `BM25VS1` remains diagnostic-only and must not be used to hide missing
  production metadata;
- final ranking remains exact fixed-score rerank over the source union.

## Current Checkpoint

The frontier-next checkpoint is frozen in commit
`294c7b6 Add BM25v frontier-next hold checkpoint`.

Frontier-next q100 result:

| Variant | Recall@100 | Overlap | Candidate rows | Decision |
| --- | ---: | ---: | ---: | --- |
| Source-union exact gate | 0.834483 | 1.000000 | 360.465 | V0 baseline |
| Query-active frontier | 0.834483 | 1.000000 | 4877.724 | hold |
| Multiball frontier | 0.834483 | 1.000000 | 4530.149 | hold |
| Sparse-lexical frontier | 0.834483 | 1.000000 | 4905.968 | hold |
| Density allocator | 0.840815 | 1.000000 | 4882.898 | hold; held-out diagnostic |

The q300 frontier-next matrix is not run because q100 produced no field/term
promotion candidate. The next q300 gate should measure source-union C/Python
parity and storage safety.

## New Parity Harness

`scripts/benchmark_bm25v_source_union_v0_parity.py` is the first local
Source-Union V0 C/Python gate.

It performs this sequence:

1. Export qrels-aware windows from the local `bm25v_snowflake_full`
   PostgreSQL full store.
2. Compute Python source-union over the same fixture using fixed L2 fused
   scoring.
3. Run the existing PostgreSQL diagnostic function
   `psql_bm25s_bm25v_index_query_source_union(_explain)` through
   `scripts/benchmark_bm25v_postgres_segment.py`.
4. Compare top-k doc ids, overlap, source multipliers, union candidate count,
   exact rerank count, and stop reason.

The harness deliberately uses fixed L2 normalization for Python parity because
that is the current C diagnostic scoring contract. Earlier readiness matrix
reports use their own Python full-store oracle layer; this script is for C/SQL
implementation parity, not user-facing recall claims.

## Smoke Result

Command:

```bash
python3 scripts/benchmark_bm25v_source_union_v0_parity.py \
  --datasets scifact \
  --docs-limit 500 \
  --query-limit 3 \
  --top-k 10 \
  --query-indices all \
  --output /tmp/bm25v-source-union-v0-parity-smoke-q3.json
```

Result:

| Metric | Value |
| --- | ---: |
| Queries | 3 |
| Success count | 3 |
| C/Python exact count | 3 |
| C/exact fused count | 3 |
| Mean C vs Python overlap | 1.000000 |
| Mean C vs exact overlap | 1.000000 |
| Mean Python candidate count | 23.666667 |
| Mean C union candidate count | 20.000000 |
| Mean C exact rerank count | 20.000000 |

Evidence artifact:

- `docs/performance/data/diagnostics/bm25v-source-union-v0-parity-smoke.json`

## Interpretation

The smoke proves the current C SQL diagnostic path can align with a Python
fixed-L2 source-union oracle on a small qrels-aware PostgreSQL-derived window.
It also exposes the right telemetry for the next gate: C may use fewer
candidates than the Python exact-source model when the source-aware verifier
certifies the result, but top-k output must still match exact fused output.

This is not enough for public API design. The next engineering gates are:

1. Run q100 C/Python source-union parity over the 15 Snowflake datasets.
2. If q100 overlap is `1.0`, run q300.
3. Harden generation-owned storage safety: publish ordering, active metapage
   pointer, scan-start generation pinning, rollback visibility, and compact
   cleanup guard.
4. Only after C/Python parity and storage safety pass should BM25v start
   user-facing `CREATE INDEX USING bm25v` and weighted query API design.
