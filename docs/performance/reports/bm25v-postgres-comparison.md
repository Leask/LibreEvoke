# BM25v PostgreSQL Comparison Harness

Status: Phase 0 PostgreSQL smoke complete

Branch: `bm25v`

## Scope

This report records the first PostgreSQL-backed BM25v benchmark comparison.
It complements the pure Python exact oracle in
[BM25v Oracle Harness](bm25v-oracle-harness.md).

Implemented entry point:

- `scripts/benchmark_bm25v_postgres.py`

The runner currently:

- creates an isolated benchmark database;
- installs the currently available `psql_bm25s` extension there;
- loads deterministic, BEIR-backed, or SQL-slice fixtures through the same
  oracle harness;
- builds two existing `psql_bm25s` indexes over `title_tokens` and
  `body_tokens`;
- runs exact Python fused oracle output;
- runs current PostgreSQL BM25 multi-index fusion;
- runs current PostgreSQL hybrid BM25/vector candidate fusion;
- supports two vector-source control paths:
  - `sql-array`: pure SQL `real[]` cosine distance;
  - `pgvector-exact`: exact pgvector `<=>` distance without ANN indexing;
  - `vectorchord-rq`: VectorChord `vchordrq` cosine index when the `vchord`
    extension is installed;
- compares returned PostgreSQL ids against the exact fused oracle;
- drops the isolated benchmark database unless `--keep-database` is used.

This is still a Phase 0 comparison harness. It is not BM25v indexing.

## Commands

Small smoke run:

```bash
python3 scripts/benchmark_bm25v_postgres.py \
  --docs 200 \
  --candidate-ks 3,10 \
  --repeats 1 \
  --output /tmp/bm25v_postgres_smoke.json
```

Medium local run:

```bash
python3 scripts/benchmark_bm25v_postgres.py \
  --docs 1000 \
  --candidate-ks 10,50 \
  --repeats 3 \
  --output /tmp/bm25v_postgres_1000.json
```

Exact pgvector control run:

```bash
python3 scripts/benchmark_bm25v_postgres.py \
  --docs 100 \
  --candidate-ks 10 \
  --repeats 1 \
  --vector-source pgvector-exact \
  --database psql_bm25s_bm25v_bench_pgvector \
  --output /tmp/bm25v_postgres_pgvector_smoke.json
```

VectorChord RQ run, when `vchord` is installed:

```bash
python3 scripts/benchmark_bm25v_postgres.py \
  --docs 1000 \
  --candidate-ks 10,50 \
  --repeats 3 \
  --vector-source vectorchord-rq \
  --database psql_bm25s_bm25v_bench_vchord \
  --output /tmp/bm25v_postgres_vchord.json
```

SQL-slice source run:

```bash
python3 scripts/benchmark_bm25v_postgres.py \
  --dataset-mode sql-slice \
  --sql-query "$SOURCE_SQL" \
  --docs 50000 \
  --query-limit 50 \
  --candidate-ks 50,100,300 \
  --repeats 3 \
  --vector-source vectorchord-rq \
  --database psql_bm25s_bm25v_sql_slice \
  --output /tmp/bm25v_sql_slice.json
```

The source SQL is wrapped as a subquery and should return these columns:

- `doc_id` or `id`
- `title`
- `body` or `abstract`
- `vector`

Optional columns:

- `year`
- `category`

## Medium Smoke Results

### SQL Array Vector Source

Environment:

- host: `Flora`
- PostgreSQL extension version in isolated benchmark DB: `0.4.1`
- documents requested: `1000`
- indexed active documents: `999`
- title index size: `65,536 bytes`
- body index size: `49,152 bytes`
- load time: `29.899 ms`
- index build time: `22.925 ms`

Observed query comparison:

| candidate_k | path | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `10` | BM25 fusion | `0.5090 ms` | `1.1664 ms` | `0.0600` | `0.4994` | `5/5` |
| `10` | hybrid score-minmax | `1.7966 ms` | `2.7118 ms` | `0.2000` | `0.6681` | `5/5` |
| `50` | BM25 fusion | `0.3744 ms` | `0.5478 ms` | `0.1200` | `0.6117` | `5/5` |
| `50` | hybrid score-minmax | `2.2613 ms` | `2.9252 ms` | `0.3000` | `0.7905` | `5/5` |

### VectorChord RQ Vector Source

Local setup:

- installed VectorChord: `vchord 1.1.1`
- installed pgvector: `vector 0.8.2`
- PostgreSQL preload: `shared_preload_libraries = 'vchord'`
- documents requested: `1000`
- indexed active documents: `999`
- VectorChord index size: `475,136 bytes`
- VectorChord index build time: `9.160 ms`

Observed query comparison:

| candidate_k | path | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `10` | BM25 fusion | `0.4300 ms` | `0.8654 ms` | `0.0600` | `0.4994` | `5/5` |
| `10` | hybrid score-minmax | `0.9668 ms` | `1.4016 ms` | `0.2000` | `0.6681` | `5/5` |
| `50` | BM25 fusion | `0.3908 ms` | `0.5162 ms` | `0.1200` | `0.6040` | `5/5` |
| `50` | hybrid score-minmax | `1.3580 ms` | `1.6539 ms` | `0.3000` | `0.7905` | `5/5` |

### SQL Slice + VectorChord RQ Smoke

This is a functional smoke for the new SQL-source adapter, not a production
quality benchmark. The source query used generated rows from PostgreSQL so the
loader, VectorChord path, and branch-comparison path could be validated without
depending on a production table.

Environment:

- dataset mode: `sql-slice`
- documents requested: `120`
- query count: `6`
- vector dimensions: `3`
- vector source: `vectorchord-rq`
- VectorChord index size: `344,064 bytes`

Observed query comparison:

| candidate_k | path | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `10` | BM25 fusion | `0.6229 ms` | `1.9185 ms` | `0.1667` | `0.6852` | `6/6` |
| `10` | hybrid score-minmax | `0.6924 ms` | `1.2817 ms` | `0.9000` | `0.9729` | `6/6` |
| `30` | BM25 fusion | `0.4928 ms` | `1.0562 ms` | `0.1500` | `0.6944` | `6/6` |
| `30` | hybrid score-minmax | `0.9296 ms` | `1.1461 ms` | `1.0000` | `1.0000` | `0/6` |

The same SQL-slice source also passed branch-versus-`main` orchestration with
`candidate_k=10`, `vectorchord-rq`, and no recall delta.

## Interpretation

The result is intentionally not a quality claim for BM25v. It validates the
measurement loop:

- exact fused oracle is available for the same fixture;
- existing PostgreSQL BM25 and hybrid paths can be measured against it;
- fixed candidate windows miss the exact fused oracle on constructed queries;
- the harness can expose both latency and recall/NDCG in one JSON artifact.

The low recall in this smoke test is expected. The deterministic fixture was
designed to make fixed candidate-window failure visible, not to approximate a
production semantic embedding distribution.

## Current Limitations

- Vector scoring can use PostgreSQL `real[]` cosine distance, exact pgvector
  `<=>` distance, or a VectorChord `vchordrq` source when `vchord` is installed.
- The local development machine used for this report has `vchord 1.1.1`
  installed and verified through the `vectorchord-rq` source.
- The SQL-slice loader is wired, but production arXiv/PubMed/policy slices have
  not been measured yet in this report.

## Next Step

Branch-versus-`main` regression automation and a local VectorChord-backed
measurement now exist. The remaining Phase 0 work is to point the SQL-slice
loader at realistic embedding baselines:

- keep `sql-array` and `pgvector-exact` as deterministic controls;
- compare VectorChord ANN recall against exact pgvector on realistic vectors;
- run production-like arXiv/PubMed/policy query slices;
- only then use the harness as the gate for Phase 1 internal fusion.
