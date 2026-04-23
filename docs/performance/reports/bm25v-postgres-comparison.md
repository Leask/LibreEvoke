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
- loads deterministic, prepared fixture-jsonl, direct vector-source,
  BEIR-backed, or SQL-slice fixtures through the same oracle harness;
- builds two existing `psql_bm25s` indexes over `title_tokens` and
  `body_tokens`;
- runs exact Python fused oracle output;
- runs current PostgreSQL BM25 multi-index fusion;
- runs current PostgreSQL hybrid BM25/vector candidate fusion;
- supports two vector-source control paths:
  - `sql-array`: pure SQL `real[]` arithmetic for `cosine`, `l2`, or `ip`;
  - `pgvector-exact`: exact pgvector operators for `cosine`, `l2`, or `ip`
    without ANN indexing;
  - `vectorchord-rq`: VectorChord `vchordrq` with the corresponding pgvector
    operator class when the `vchord` extension is installed;
- supports explicit vector metrics through `--vector-metric`, with
  `fixture-jsonl` able to auto-detect the metric from `metadata.json` and
  direct vector-source mode requiring an explicit metric;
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

L2 metric smoke run:

```bash
python3 scripts/benchmark_bm25v_postgres.py \
  --dataset-mode fixture-jsonl \
  --fixture-docs /tmp/l2_fixture/docs.jsonl \
  --fixture-queries /tmp/l2_fixture/queries.jsonl \
  --vector-metric l2 \
  --candidate-ks 2 \
  --repeats 1 \
  --vector-source pgvector-exact \
  --database psql_bm25s_bm25v_l2_smoke \
  --output /tmp/bm25v_l2_smoke.json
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

Prepared standard fixture run:

```bash
python3 scripts/prepare_bm25v_standard_datasets.py \
  --profile beir-scifact-bge-m3 \
  --docs-limit 500 \
  --query-limit 25 \
  --overwrite

python3 scripts/benchmark_bm25v_postgres.py \
  --dataset-mode fixture-jsonl \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/queries.jsonl \
  --candidate-ks 20,50 \
  --repeats 3 \
  --vector-source pgvector-exact \
  --database psql_bm25s_bm25v_scifact_pgvector \
  --output /tmp/bm25v_scifact_pgvector.json

python3 scripts/benchmark_bm25v_postgres.py \
  --dataset-mode fixture-jsonl \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/queries.jsonl \
  --candidate-ks 20,50 \
  --repeats 3 \
  --vector-source vectorchord-rq \
  --database psql_bm25s_bm25v_scifact_vchord \
  --output /tmp/bm25v_scifact_vchord.json
```

Vector-only BigANN-style fixture run:

```bash
python3 scripts/prepare_bm25v_standard_datasets.py \
  --profile gist1m \
  --base-file /path/to/gist/base.fbin \
  --query-file /path/to/gist/query.fbin \
  --docs-limit 5000 \
  --query-limit 100 \
  --overwrite

python3 scripts/benchmark_bm25v_postgres.py \
  --dataset-mode fixture-jsonl \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/gist1m/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/gist1m/queries.jsonl \
  --vector-metric auto \
  --candidate-ks 20,50 \
  --repeats 3 \
  --vector-source vectorchord-rq \
  --output-detail summary \
  --skip-oracle-candidates \
  --load-method copy \
  --database psql_bm25s_bm25v_gist1m_vchord \
  --output /tmp/bm25v_gist1m_vchord.json
```

Direct vector-source HDF5 smoke run:

```bash
python3 scripts/benchmark_bm25v_postgres.py \
  --dataset-mode vector-source \
  --source-name gist1m_direct_hdf5_smoke \
  --base-file /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/ann_benchmarks/gist-960-euclidean.hdf5 \
  --base-format hdf5 \
  --hdf5-base-key train \
  --hdf5-query-key test \
  --docs 100 \
  --query-limit 5 \
  --vector-metric l2 \
  --candidate-ks 10 \
  --repeats 1 \
  --vector-source pgvector-exact \
  --output-detail summary \
  --skip-oracle-candidates \
  --load-method copy \
  --database psql_bm25s_bm25v_gist_direct_pgvector_smoke \
  --output /tmp/bm25v_gist_direct_pgvector_smoke.json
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

### Real Policy CA Chunk Slice

This run used a 5,000-row ordered slice from
`elm:ii_dev.commons.data_policy_ca_chunks`. The slice contains real policy
chunk text and real 256-dimensional `halfvec` embeddings. It was copied into a
local source database and then loaded through `--dataset-mode sql-slice`.
No benchmark database, index build, or hybrid/vector comparison was run on
`elm`; the remote host was used only for the bounded read-only export.

Environment:

- documents requested: `5000`
- query count: `25`
- vector dimensions: `256`
- categories: `16`
- remote source copy time: `1.622 s`
- local benchmark load time: `2469.07 ms` for VectorChord run,
  `2477.96 ms` for pgvector-exact run
- BM25 index build time: `217.61 ms` for VectorChord run,
  `230.03 ms` for pgvector-exact run
- VectorChord index build time: `120.66 ms`
- VectorChord index size: `6,946,816 bytes`

VectorChord RQ hybrid results:

| candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `20` | `40.2206 ms` | `42.0075 ms` | `0.6880` | `0.9783` | `23/25` |
| `50` | `18.9699 ms` | `87.5874 ms` | `0.7440` | `0.9863` | `24/25` |
| `100` | `8.8871 ms` | `11.2228 ms` | `0.7880` | `0.9934` | `23/25` |

Exact pgvector hybrid results on the same slice:

| candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `20` | `6.5961 ms` | `7.6765 ms` | `0.6880` | `0.9783` | `23/25` |
| `50` | `6.9755 ms` | `7.7627 ms` | `0.7440` | `0.9863` | `24/25` |
| `100` | `7.8803 ms` | `8.8762 ms` | `0.7880` | `0.9934` | `23/25` |

Interpretation:

- VectorChord and exact pgvector produced the same recall/NDCG on this 5k
  slice, so the remaining misses are from the fused candidate-window strategy,
  not from ANN recall loss.
- This slice is too small to show VectorChord's scale advantage. Exact
  pgvector is faster here because a 5k full vector scan is cheap and
  VectorChord has fixed query overhead.
- Larger real slices are required before drawing any dense-engine performance
  conclusion.

### Standard Fixture: BEIR SciFact + BGE-M3

This is the first runnable standard hybrid baseline on the local Mac. The
fixture was prepared with `scripts/prepare_bm25v_standard_datasets.py` using
the official BEIR `scifact` corpus plus `BAAI/bge-m3` dense embeddings.

Fixture:

- profile: `beir-scifact-bge-m3`
- documents: `500`
- queries: `25`
- vector dimensions: `1024`
- vector metric: cosine

Prepared fixture results with `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `20` | `2.8963 ms` | `3.4751 ms` | `0.7000` | `0.9697` | `24/25` |
| `pgvector-exact` | `50` | `3.2052 ms` | `3.7663 ms` | `0.7880` | `0.9845` | `24/25` |
| `vectorchord-rq` | `20` | `2.8228 ms` | `3.3145 ms` | `0.7000` | `0.9697` | `24/25` |
| `vectorchord-rq` | `50` | `3.4444 ms` | `4.0796 ms` | `0.7880` | `0.9845` | `24/25` |

Setup notes:

- pgvector-exact BM25 index build time: `57.29 ms`
- VectorChord BM25 index build time: `55.25 ms`
- VectorChord vector index build time: `42.39 ms`

Interpretation:

- The current fixture path is working end-to-end for a real standard dataset,
  not only synthetic rows or SQL slices.
- On this 500-document scale, `pgvector-exact` and `vectorchord-rq` return the
  same quality metrics, so the miss pattern is still dominated by the fixed
  fused candidate window, not ANN recall loss.
- At this size, both dense-vector controls are similarly fast. The scale
  advantage of VectorChord is not expected to show up yet.
- This standard fixture now replaces pseudo-vector BEIR as the primary BM25v
  development baseline.

### Standard Fixture: BEIR FiQA + BGE-M3

The second standard hybrid baseline uses the official BEIR `fiqa` corpus with
the same `BAAI/bge-m3` embedding path and the same local slice size.

Fixture:

- profile: `beir-fiqa-bge-m3`
- documents: `500`
- queries: `25`
- vector dimensions: `1024`
- vector metric: cosine

Prepared fixture results with `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `20` | `4.5779 ms` | `5.0233 ms` | `0.1200` | `0.5673` | `25/25` |
| `pgvector-exact` | `50` | `4.7013 ms` | `4.9924 ms` | `0.2040` | `0.7345` | `25/25` |
| `vectorchord-rq` | `20` | `4.5270 ms` | `5.1325 ms` | `0.1200` | `0.5673` | `25/25` |
| `vectorchord-rq` | `50` | `4.7327 ms` | `5.1964 ms` | `0.2040` | `0.7345` | `25/25` |

Setup notes:

- pgvector-exact BM25 index build time: `8433.46 ms`
- VectorChord BM25 index build time: `8378.19 ms`
- VectorChord vector index build time: `38.02 ms`

Interpretation:

- `FiQA` is materially harder for the current fixed candidate-window fusion
  than `SciFact`, even at the same 500-document / 25-query local slice.
- The quality again matches exactly between `pgvector-exact` and
  `vectorchord-rq`, so the dominant error is still the fused candidate window,
  not ANN recall loss.
- The latency gap between dense-vector controls is still negligible at this
  scale; this remains a fusion-quality baseline, not a dense-engine scale
  benchmark.

### Standard Fixture: BEIR Quora + BGE-M3

The third standard hybrid baseline uses the official BEIR `quora` corpus at
the same local engineering slice size.

Fixture:

- profile: `beir-quora-bge-m3`
- documents: `500`
- queries: `25`
- vector dimensions: `1024`
- vector metric: cosine

Prepared fixture results with `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `20` | `4.2903 ms` | `4.8311 ms` | `0.1240` | `0.5817` | `25/25` |
| `pgvector-exact` | `50` | `4.6020 ms` | `5.0716 ms` | `0.2240` | `0.7350` | `25/25` |
| `vectorchord-rq` | `20` | `4.2651 ms` | `4.8192 ms` | `0.1240` | `0.5817` | `25/25` |
| `vectorchord-rq` | `50` | `4.6526 ms` | `5.3421 ms` | `0.2240` | `0.7350` | `25/25` |

Setup notes:

- pgvector-exact BM25 index build time: `60.80 ms`
- VectorChord BM25 index build time: `56.30 ms`
- VectorChord vector index build time: `54.28 ms`

Interpretation:

- `Quora` behaves much closer to `FiQA` than `SciFact` at this slice size:
  the fixed candidate window remains the dominant quality bottleneck.
- `pgvector-exact` and `vectorchord-rq` still land on the same quality
  metrics, so there is still no sign that ANN recall is the limiting factor
  on the current local standard baseline.
- Across `FiQA` and `Quora`, the current harness is already telling us that
  improving fusion/exploration is more urgent than changing dense backends.

### Standard Fixture: BEIR SCIDOCS + BGE-M3

The fourth standard hybrid baseline uses the official BEIR `scidocs` corpus at
the same local engineering slice size. The fixture was prepared with a smaller
embedding batch size (`--batch-size 8`) because the default batch size stalled
on the first local encode batch for this corpus.

Fixture:

- profile: `beir-scidocs-bge-m3`
- documents: `500`
- queries: `25`
- vector dimensions: `1024`
- vector metric: cosine

Prepared fixture results with `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `20` | `4.7595 ms` | `5.8736 ms` | `0.7880` | `0.9789` | `24/25` |
| `pgvector-exact` | `50` | `4.7791 ms` | `5.2239 ms` | `0.8360` | `0.9883` | `22/25` |
| `vectorchord-rq` | `20` | `4.6465 ms` | `6.2062 ms` | `0.7880` | `0.9789` | `24/25` |
| `vectorchord-rq` | `50` | `4.8229 ms` | `5.2634 ms` | `0.8360` | `0.9883` | `22/25` |

Setup notes:

- pgvector-exact BM25 index build time: `477.90 ms`
- VectorChord BM25 index build time: `428.57 ms`
- VectorChord vector index build time: `56.98 ms`

Interpretation:

- `SCIDOCS` behaves closer to `SciFact` than to `FiQA` or `Quora` under the
  current fixed candidate-window method.
- Dense-engine parity still holds: `pgvector-exact` and `vectorchord-rq`
  return identical quality metrics on this slice.
- Across the four BEIR+BGE-M3 baselines, the quality problem is clearly
  corpus-dependent, which makes adaptive candidate exploration more important
  than a single static candidate default.

### Local L2 Metric Smoke

The explicit vector-metric path has also been validated on a tiny vector-only
fixture with `vector_metric = 'l2'`.

Observed result:

- query vector: `[1.2, 1.2]`
- document order from both `pgvector-exact` and `vectorchord-rq`: `[2, 1]`
- dataset payload now records `vector_metric = 'l2'`
- branch-versus-`main` smoke also passed with the same fixture and no quality
  delta

Interpretation:

- the benchmark harness is no longer implicitly cosine-only;
- vector-only public datasets such as GIST1M and DEEP-1B are no longer blocked
  by metric semantics.

### BigANN Fixture Smoke

The standard fixture-preparation path now also supports vector-only public
datasets backed by BigANN-style binary files. A local synthetic `gist1m`
smoke was used to validate the end-to-end path:

- source format: `.fbin`
- resolved vector metric from fixture metadata: `l2`
- prepared fixture rows: `3` docs / `2` queries / `2` dimensions
- oracle `candidate_k=2`: `recall@k = 1.0`, `NDCG@k = 1.0`
- PostgreSQL `pgvector-exact`: `recall@k = 1.0`, `NDCG@k = 1.0`
- PostgreSQL `vectorchord-rq`: `recall@k = 1.0`, `NDCG@k = 1.0`

Interpretation:

- the benchmark chain can now start from public-style vector source files
  instead of hand-authored JSON fixtures;
- GIST1M / LAION / DEEP no longer need new harness work before measurement;
- the remaining work is data acquisition, local storage budget, and honest
  scale selection.

### Standard Vector Fixture: GIST1M 5k Slice

The first real-source vector-only baseline uses the ANN-Benchmarks
`gist-960-euclidean.hdf5` file. The local fixture uses the HDF5 `train` split
for documents and the `test` split for queries.

Fixture:

- profile: `gist1m`
- source file:
  `/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/ann_benchmarks/gist-960-euclidean.hdf5`
- documents: `5000`
- queries: `100`
- vector dimensions: `960`
- vector metric: `l2`
- top-k: `10`

Prepared fixture results with vector-only `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `10` | `36.1768 ms` | `38.8681 ms` | `1.0000` | `1.0000` | `0/100` |
| `pgvector-exact` | `100` | `36.2591 ms` | `38.1625 ms` | `1.0000` | `1.0000` | `0/100` |
| `vectorchord-rq` | `10` | `35.9965 ms` | `38.1888 ms` | `1.0000` | `1.0000` | `0/100` |
| `vectorchord-rq` | `100` | `36.1058 ms` | `37.5911 ms` | `1.0000` | `1.0000` | `0/100` |

Setup notes:

- pgvector-exact load time: `12399.15 ms`
- VectorChord load time: `12149.62 ms`
- VectorChord vector index build time: `773.96 ms`
- VectorChord vector index size: `22,478,848 bytes`

Interpretation:

- This is a slice-level pipeline baseline, not the official 1M-row GIST recall
  benchmark. The oracle is exact within the 5k-row slice.
- The L2 path is now validated from a public HDF5 source through fixture prep,
  exact oracle, pgvector exact control, and VectorChord.
- At only 5k rows, VectorChord does not yet show a scale advantage over exact
  pgvector scanning; this run mainly validates correctness and measurement
  plumbing before moving to larger slices.

### Standard Vector Fixture: GIST1M 20k Slice

The next scale step uses the same GIST1M HDF5 source but expands the local
fixture to 20k document vectors while keeping the same 100 test queries.

Fixture:

- profile: `gist1m`
- documents: `20000`
- queries: `100`
- vector dimensions: `960`
- vector metric: `l2`
- top-k: `10`

Prepared fixture results with vector-only `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `10` | `137.2446 ms` | `148.5512 ms` | `1.0000` | `1.0000` | `0/100` |
| `pgvector-exact` | `100` | `137.0560 ms` | `149.5946 ms` | `1.0000` | `1.0000` | `0/100` |
| `vectorchord-rq` | `10` | `136.8382 ms` | `148.9431 ms` | `1.0000` | `1.0000` | `0/100` |
| `vectorchord-rq` | `100` | `137.4564 ms` | `153.9117 ms` | `1.0000` | `1.0000` | `0/100` |

Setup notes:

- pgvector-exact load time: `45047.86 ms`
- VectorChord load time: `45164.24 ms`
- VectorChord vector index build time: `2137.68 ms`
- VectorChord vector index size: `88,932,352 bytes`

Interpretation:

- The 20k slice still shows dense-engine parity in both quality and measured
  query latency.
- VectorChord index size and build time scale predictably, but this scale is
  still too small to demonstrate the external-memory/vector-index advantage.
- Larger GIST runs should use `--output-detail summary` and
  `--skip-oracle-candidates` to preserve exact PostgreSQL quality checks while
  avoiding Python candidate-window timing and per-query hit artifacts.

### Standard Vector Fixture: GIST1M 50k Slice

The next exploratory scale step uses the same GIST1M HDF5 source and expands
the local fixture to 50k document vectors. This run uses 50 queries and
`repeats=1`, so it should be read as a scale-direction check rather than a
strict apples-to-apples comparison with the 5k and 20k repeated runs.

Fixture:

- profile: `gist1m`
- documents: `50000`
- queries: `50`
- vector dimensions: `960`
- vector metric: `l2`
- top-k: `10`
- output detail: `summary`

Prepared fixture results with vector-only `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `10` | `377.7962 ms` | `423.2614 ms` | `1.0000` | `1.0000` | `0/50` |
| `pgvector-exact` | `100` | `367.5955 ms` | `413.6877 ms` | `1.0000` | `1.0000` | `0/50` |
| `vectorchord-rq` | `10` | `376.3129 ms` | `411.5616 ms` | `1.0000` | `1.0000` | `0/50` |
| `vectorchord-rq` | `100` | `366.2358 ms` | `405.1101 ms` | `1.0000` | `1.0000` | `0/50` |

Setup notes:

- pgvector-exact load time: `121426.72 ms`
- VectorChord load time: `119575.77 ms`
- VectorChord vector index build time: `5021.12 ms`
- VectorChord vector index size: `221,831,168 bytes`

Interpretation:

- The L2 benchmark path now scales from 5k to 50k rows without changing the
  fixture or query semantics.
- At 50k rows, the measured query latency still does not separate VectorChord
  from exact pgvector scanning in this harness.
- `--output-detail summary` works as intended and keeps large-run artifacts
  compact by removing per-query hits/ids.
- The next 100k+ run should also use `--skip-oracle-candidates` so measurement
  time is less dominated by Python candidate-window benchmarking.

### Standard Vector Fixture: GIST1M 100k Slice

This run expands the same GIST1M HDF5 source to 100k document vectors. It uses
25 queries, `repeats=1`, `--output-detail summary`, and
`--skip-oracle-candidates` so that the PostgreSQL quality check still compares
against exact vector results without also running Python candidate-window
timing.

Fixture:

- profile: `gist1m`
- documents: `100000`
- queries: `25`
- vector dimensions: `960`
- vector metric: `l2`
- top-k: `10`
- output detail: `summary`
- oracle candidate timing: skipped

Prepared fixture results with vector-only `hybrid_score_minmax`:

| vector source | candidate_k | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `10` | `779.6054 ms` | `833.7568 ms` | `1.0000` | `1.0000` | `0/25` |
| `pgvector-exact` | `100` | `768.2232 ms` | `823.1851 ms` | `1.0000` | `1.0000` | `0/25` |
| `vectorchord-rq` | `10` | `809.8384 ms` | `862.0086 ms` | `1.0000` | `1.0000` | `0/25` |
| `vectorchord-rq` | `100` | `803.8581 ms` | `859.8133 ms` | `1.0000` | `1.0000` | `0/25` |

Setup notes:

- pgvector-exact load time: `241931.19 ms`
- VectorChord load time: `247837.22 ms`
- VectorChord vector index build time: `6921.49 ms`
- VectorChord vector index size: `443,351,040 bytes`

Interpretation:

- The HDF5-to-JSONL-to-PostgreSQL loading path is now a visible benchmark cost:
  both sources spend about four minutes loading the 100k fixture before query
  measurement starts.
- At 100k rows, this harness still does not show a VectorChord query-latency
  advantage over exact pgvector scanning. Query quality remains exact for both
  sources.
- The next scale step should reduce fixture-loading overhead first, likely by
  adding direct HDF5 or binary staging into PostgreSQL, before treating larger
  runs as search-engine measurements.

### Fixture Loader Follow-Up: COPY Streaming

After the 100k run exposed fixture loading as a harness bottleneck, the
PostgreSQL runner was changed to default to `--load-method copy` while keeping
`--load-method executemany` as a debugging fallback.

The first A/B check used the existing GIST1M 5k fixture, 20 queries,
`pgvector-exact`, `candidate_k=10`, `repeats=1`, summary output, and skipped
Python candidate-window timing.

| load method | load time | mean query latency | p95 query latency | mean recall@k | mean NDCG@k |
| --- | ---: | ---: | ---: | ---: | ---: |
| `copy` | `7465.17 ms` | `36.0866 ms` | `54.0303 ms` | `1.0000` | `1.0000` |
| `executemany` | `11993.12 ms` | `32.9130 ms` | `33.9643 ms` | `1.0000` | `1.0000` |

Interpretation:

- COPY reduced fixture load time by about 38% on this 5k-row, 960-dimensional
  vector slice.
- Query quality is unchanged.
- Query latency should not be interpreted from this single A/B run because the
  load method does not change the SQL query path and the small query sample is
  noisy.

### Direct Vector-Source Follow-Up

The runner now also supports direct HDF5/BigANN vector-source input for
vector-only baselines. This avoids the mandatory intermediate JSONL fixture for
GIST/LAION/DEEP-style runs while preserving the same exact-oracle and
PostgreSQL quality checks.

The first smoke used the GIST1M HDF5 source directly with 100 documents,
5 queries, L2 distance, `candidate_k=10`, `pgvector-exact`, summary output,
skipped Python candidate-window timing, and COPY loading.

| vector source | load time | mean query latency | p95 query latency | mean recall@k | mean NDCG@k |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `218.22 ms` | `1.8126 ms` | `2.4727 ms` | `1.0000` | `1.0000` |
| `vectorchord-rq` | `153.65 ms` | `2.7213 ms` | `3.4481 ms` | `1.0000` | `1.0000` |

Interpretation:

- Direct vector-source mode is now wired through the oracle runner, PostgreSQL
  runner, and branch comparison runner.
- The smoke is intentionally small; it validates the source path, not
  VectorChord scale behavior.
- Larger direct-source runs can now use the original HDF5/BigANN files instead
  of first materializing JSONL.

The first larger direct-source check used the same GIST1M HDF5 source with
50k documents, 25 queries, `candidate_k=10,100`, `repeats=1`, summary output,
skipped Python candidate-window timing, and COPY loading.

| vector source | candidate_k | load time | vector index build | mean latency | p95 latency | mean recall@k | mean NDCG@k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `10` | `75328.66 ms` | n/a | `368.0119 ms` | `388.4889 ms` | `1.0000` | `1.0000` |
| `pgvector-exact` | `100` | `75328.66 ms` | n/a | `365.7392 ms` | `396.5390 ms` | `1.0000` | `1.0000` |
| `vectorchord-rq` | `10` | `75528.82 ms` | `3436.70 ms` | `372.4340 ms` | `414.5653 ms` | `1.0000` | `1.0000` |
| `vectorchord-rq` | `100` | `75528.82 ms` | `3436.70 ms` | `383.2227 ms` | `426.8310 ms` | `1.0000` | `1.0000` |

Interpretation:

- Direct-source plus COPY cuts the 50k load phase from the earlier JSONL +
  `executemany` baseline of roughly two minutes to about 75 seconds.
- Query latency remains in the same range as earlier 50k runs, so the change
  is correctly isolated to benchmark ingestion rather than search semantics.
- VectorChord still does not separate from exact pgvector at this scale in this
  harness; larger direct-source runs remain the next empirical gate.

The matching 100k direct-source run keeps the same 25-query shape and gives the
following result:

| vector source | candidate_k | load time | vector index build | mean latency | p95 latency | mean recall@k | mean NDCG@k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pgvector-exact` | `10` | `150908.17 ms` | n/a | `765.6560 ms` | `818.1604 ms` | `1.0000` | `1.0000` |
| `pgvector-exact` | `100` | `150908.17 ms` | n/a | `754.4457 ms` | `819.4658 ms` | `1.0000` | `1.0000` |
| `vectorchord-rq` | `10` | `149843.35 ms` | `7145.60 ms` | `763.6318 ms` | `822.4496 ms` | `1.0000` | `1.0000` |
| `vectorchord-rq` | `100` | `149843.35 ms` | `7145.60 ms` | `779.0937 ms` | `852.8239 ms` | `1.0000` | `1.0000` |

Interpretation:

- Direct-source plus COPY cuts the 100k load phase from the earlier JSONL
  baseline of about 242-248 seconds to about 150 seconds.
- Query latency remains comparable to the 100k JSONL fixture run because the
  indexed table and query SQL are equivalent after loading.
- Future vector-only scale runs should use direct-source mode by default.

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
  arithmetic, exact pgvector operators, or a VectorChord `vchordrq` source
  when `vchord` is installed.
- The local development machine used for this report has `vchord 1.1.1`
  installed and verified through the `vectorchord-rq` source.
- Standard BEIR+BGE-M3 fixture preparation is now implemented.
- Explicit `cosine`, `l2`, and `ip` vector metrics are now implemented in the
  harness and fixture metadata flow.
- The SQL-slice loader has been measured on a real Policy CA chunk slice.
- BigANN-style source-format fixture ingestion is now implemented, and
  real-source GIST1M HDF5 slices have been measured locally at 5k, 20k, 50k,
  and 100k documents.
- Direct HDF5/BigANN vector-source runner mode is now implemented for
  vector-only baselines.
- arXiv and PubMed slices were not measured in this pass because a long-running
  `ALTER TABLE` on `commons.data_arxiv` and `commons.data_pubmed` blocked
  read sampling on `elm`.

## Next Step

Branch-versus-`main` regression automation, standard BEIR+BGE-M3 fixtures, and
local VectorChord-backed measurement now exist. The remaining Phase 0 work is:

- run larger GIST1M direct-source slices, then add LAION / DEEP slices when
  source files are available;
- keep `sql-array` and `pgvector-exact` as deterministic controls;
- return to arXiv and PubMed SQL slices only after the standard baselines are
  stable and the remote DDL window is clear;
- then use the harness as the gate for Phase 1 internal fusion.
