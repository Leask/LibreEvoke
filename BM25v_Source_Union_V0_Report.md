# BM25v Source-Union V0 Engineering Report

Generated at: `2026-05-20`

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
promotion candidate. Source-union V0 has now completed the full q100 and q300
C/Python parity gates and passed the PostgreSQL-owned storage safety smokes.

## Source-Union V0 Gate Status

| Gate | Result | Evidence |
| --- | --- | --- |
| q100 C/Python parity | pass: `1342 / 1342` gate rows, `0` failures | `docs/performance/data/diagnostics/bm25v-source-union-v0-parity-q100-current.json` |
| q300 C/Python parity | pass: `3742 / 3742` gate rows, `0` failures | `docs/performance/data/diagnostics/bm25v-source-union-v0-parity-q300-current.json` |
| Generation MVCC publish | pass | `/tmp/bm25v-storage-generation-mvcc.log` |
| Generation crash recovery | pass | `/tmp/bm25v-storage-generation-crash.log` |
| Index-relation generation storage | pass | `/tmp/bm25v-storage-index-relation.log` |
| Index-relation crash recovery | pass | `/tmp/bm25v-storage-index-relation-crash.log` |
| BM25 main-path regression | pass: same-machine 10-run `origin/main` vs `bm25v` | `docs/performance/data/diagnostics/bm25v-main-vs-branch-bm25-regression-nfcorpus-10run-20260520.json` |

The q300 gate keeps top-k doc-set parity strict. Four rows differ only by
strict list order under equal-score/tie conditions; their doc-id sets, overlap,
and recall match exactly. This remains diagnostic telemetry, not a gate
failure.

## Parity Harness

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

The runner now supports the full q100/q300 gate workflow:

- default 15-dataset Snowflake profile with `docs_limit=5000`,
  `query_limit=100`, and `top_k=100`;
- resumable per-dataset JSON artifacts under `--artifact-dir`;
- query-level resume that skips completed exact-pass rows;
- `--continue-on-failure` for broad failure collection;
- `--max-load1` and `--min-memory-free-percent` resource gates before each
  query;
- fail-fast default behavior for mismatches unless `--allow-mismatch` is used
  for diagnostic collection.

`scripts/report_bm25v_source_union_v0_parity.py` renders the runner JSON into
`BM25v_Source_Union_V0_Parity_Report.md`. That report is intentionally separate
from the Python full-store readiness reports so C/Python implementation parity
does not get mixed with public recall or quality claims.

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
  --artifact-dir /tmp/bm25v-su-v0-repo-smoke-artifacts \
  --output docs/performance/data/diagnostics/bm25v-source-union-v0-parity-smoke.json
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

Generated Markdown:

- `BM25v_Source_Union_V0_Parity_Report.md`

## q100 / q300 Gate Commands

q100:

```bash
python3 scripts/benchmark_bm25v_source_union_v0_parity.py \
  --artifact-dir /tmp/bm25v-source-union-v0-q100-artifacts \
  --output docs/performance/data/diagnostics/bm25v-source-union-v0-parity-q100-current.json \
  --continue-on-failure

python3 scripts/report_bm25v_source_union_v0_parity.py \
  --input docs/performance/data/diagnostics/bm25v-source-union-v0-parity-q100-current.json \
  --output BM25v_Source_Union_V0_Parity_Report.md
```

q300 should only run after q100 passes:

```bash
python3 scripts/benchmark_bm25v_source_union_v0_parity.py \
  --query-limit 300 \
  --artifact-dir /tmp/bm25v-source-union-v0-q300-artifacts \
  --output docs/performance/data/diagnostics/bm25v-source-union-v0-parity-q300-current.json \
  --continue-on-failure

python3 scripts/report_bm25v_source_union_v0_parity.py \
  --input docs/performance/data/diagnostics/bm25v-source-union-v0-parity-q300-current.json \
  --output BM25v_Source_Union_V0_Parity_Report.md
```

## Interpretation

The smoke and q100/q300 gates prove the current C SQL diagnostic path can align
with a Python fixed-L2 source-union oracle on the 15-dataset Snowflake baseline.
They also expose stable telemetry for productization planning: C may use a
different source-union candidate count than the Python exact-source model when
the source-aware verifier certifies the result, but top-k output must still
match exact fused output.

The BM25 main-path regression gate compares the current `bm25v` branch against
`origin/main` in the same local PostgreSQL 18 instance. Both sides are installed
and benchmarked in the same time window on `nfcorpus` over
`psql_bm25s_ids` and `psql_bm25s_text`.

| Path | Metric | main mean | bm25v mean | Delta |
| --- | --- | ---: | ---: | ---: |
| `psql_bm25s_ids` | build ms | 87.490133 | 80.019929 | -8.54% |
| `psql_bm25s_ids` | query avg ms | 0.294745 | 0.282647 | -4.10% |
| `psql_bm25s_ids` | query p95 ms | 0.470998 | 0.450969 | -4.25% |
| `psql_bm25s_ids` | query qps | 3401.862926 | 3542.939301 | +4.15% |
| `psql_bm25s_text` | build ms | 108.682500 | 111.048446 | +2.18% |
| `psql_bm25s_text` | query avg ms | 0.310034 | 0.306544 | -1.13% |
| `psql_bm25s_text` | query p95 ms | 0.485013 | 0.472814 | -2.52% |
| `psql_bm25s_text` | query qps | 3230.734396 | 3263.417464 | +1.01% |

The `text` build delta is small enough to treat as same-window noise for this
gate; query metrics are flat or better on both paths. BM25v can now move into
the first user-facing API design pass: `CREATE INDEX USING bm25v`, vector/text
field declaration, weighted query API, and explicit experimental labeling.

The first-pass product API boundary is tracked in
`BM25v_Product_API_Planning.md`.

The Source-Union V0 gate is saved as tag
`bm25v-milestone-2-source-union-v0`. Product API work is paused until the Deep
Fusion Gate in `BM25v_Deep_Fusion_Gate_Plan.md` decides whether the final
engine should remain Source-Union V0 or move to the all-in-one hybrid graph.
