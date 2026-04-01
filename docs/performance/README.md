# Performance and Benchmarks

This page is the default performance entry point for `psql_bm25s`.

Date: 2026-03-31

The current project reference is the latest PG18 `15 x 5` BEIR matrix:

- upstream Python `bm25s`
- `psql_bm25s ids`
- `psql_bm25s text[]`
- ParadeDB `pg_search`
- TensorChord `vchord_bm25`

The exact BM25 PostgreSQL APIs remain the main anchor for
`psql_bm25s` performance claims:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

Raw data used by this page:

- `official-beir-ids-current-2026-03-31.json`
- `official-beir-text-current-2026-03-31.json`
- `official-beir-upstream-current-2026-03-31.json`
- `official-beir-pg18-comparison-current-2026-03-31.json`
- `pg18-beir-extension-matrix-current-2026-03-31.json`

Full raw per-task archive:

- `data/raw/pg18-beir-extension-matrix-2026-03-31/`

Validation status:

- `75/75` dataset-engine cells in the rolled-up current matrix were
  checked against the raw per-task archive
- the current matrix and the raw archive match exactly on:
  - `stats`
  - `build_ms`
  - `query.count`
  - `query.qps`

## How To Read This Section

This page is intentionally based on the latest like-for-like PG18 matrix,
not the older localhost desktop run.

That distinction matters:

- the older 2026-03-21 "current" files were a localhost M2 Ultra study
- the new 2026-03-31 files are a GCP PG18 matrix with one
  dataset-engine task per VM
- the new matrix is the right source for current cross-engine
  comparisons

The published BM25S paper QPS table is still useful as historical
background, but it is not the headline comparison here. The current
official cache uses larger query sets on several datasets, so the
current ship criterion is the new same-shape matrix itself.

## Scope

The strongest current read-performance report is based on:

- all 15 official BEIR subsets used in the BM25S benchmark set
- the latest local-uploaded dataset cache
- PG18 binary-plugin installs for the PostgreSQL engines
- `top_k = 1000`
- one GCP VM per dataset-engine task

Benchmark scope:

- cloud: Google Cloud
- zone: `us-east4-a`
- machine type: `n2-standard-16`
- PostgreSQL: `18`
- dataset delivery: local uploaded cache, not runtime download
- upstream path: Python `bm25s`
- PostgreSQL paths:
  - `psql_bm25s_search_ids_result(...)`
  - `psql_bm25s_search_tokens_result(...)`
  - ParadeDB `pg_search`
  - TensorChord `vchord_bm25`

For `psql_bm25s`, the benchmark configuration matched the latest tuned
exact path:

- `method = 'lucene'`
- `idf_method = 'lucene'`
- `k1 = 1.5`
- `b = 0.75`
- `delta = 0.5`
- `auto_maintain = false`

## SIMD Microbenchmark

For direct AVX2-vs-fallback measurement of the core scoring path, use
the local microbenchmark target:

```bash
cmake -S . -B build_tmp -DCMAKE_BUILD_TYPE=Release
cmake --build build_tmp -j
PSQL_BM25S_SIMD_MODE=scalar ./build_tmp/psql_bm25s_simd_bench
PSQL_BM25S_SIMD_MODE=avx2 ./build_tmp/psql_bm25s_simd_bench
```

Notes:

- `PSQL_BM25S_SIMD_MODE=auto` is the default.
- The benchmark prints both `simd_env` and `simd_active`.
- If `simd_env=avx2` but hardware support is unavailable, the active
  path remains `scalar`.
- Optional positional args are:
  `./build_tmp/psql_bm25s_simd_bench [num_docs] [timed_iters] [warmup_iters]`

## Query Summary

`min`, `median`, and `max` below mean the per-dataset ratio of engine
QPS against upstream Python `bm25s` across the full 15-dataset suite.

| Path | At or above upstream | Min vs upstream | Median vs upstream | Max vs upstream |
| --- | ---: | ---: | ---: | ---: |
| `psql_bm25s ids` | `11/15` | `0.32x` | `2.88x` | `37.13x` |
| `psql_bm25s text[]` | `11/15` | `0.29x` | `2.10x` | `28.93x` |
| `pg_search` | `3/15` | `0.01x` | `0.17x` | `2.76x` |
| `vchord_bm25` | `7/15` | `0.07x` | `0.54x` | `11.31x` |

## Index Build Summary

`build` here means index construction time only.

| Path | Total build ms | Relative to upstream |
| --- | ---: | ---: |
| upstream Python `bm25s` | `848046.35` | `1.00x` |
| `psql_bm25s ids` | `272449.89` | `0.32x` |
| `psql_bm25s text[]` | `453282.04` | `0.53x` |
| `pg_search` | `356944.25` | `0.42x` |
| `vchord_bm25` | `739014.63` | `0.87x` |

## Dataset Table

| Dataset | Docs | Queries | upstream `bm25s` QPS | `psql_bm25s ids` QPS | `psql_bm25s text[]` QPS | `pg_search` QPS | `vchord_bm25` QPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 8,674 | 1,406 | 1158.34 | 1141.17 | 1094.53 | 115.94 | 78.77 |
| `climate-fever` | 5,416,593 | 1,535 | 3.04 | 39.66 | 38.27 | 2.84 | 5.25 |
| `cqadupstack` | 457,199 | 13,145 | 111.56 | 321.27 | 233.90 | 13.99 | 60.51 |
| `dbpedia-entity` | 4,635,922 | 467 | 3.47 | 88.66 | 66.33 | 5.21 | 23.66 |
| `fever` | 5,416,568 | 123,142 | 3.15 | 67.94 | 72.05 | 5.62 | 12.13 |
| `fiqa` | 57,638 | 6,648 | 810.51 | 984.26 | 900.86 | 17.76 | 190.57 |
| `hotpotqa` | 5,233,329 | 97,852 | 4.16 | 56.61 | 47.53 | 3.42 | 9.31 |
| `msmarco` | 8,841,823 | 509,962 | 1.61 | 59.73 | 46.53 | 4.44 | 18.20 |
| `nfcorpus` | 3,633 | 3,237 | 3155.35 | 3382.96 | 3234.63 | 1132.17 | 1252.75 |
| `nq` | 2,681,468 | 3,452 | 10.55 | 115.96 | 116.98 | 6.28 | 21.96 |
| `quora` | 522,931 | 15,000 | 90.56 | 448.25 | 445.23 | 13.26 | 154.36 |
| `scidocs` | 25,657 | 1,000 | 1203.09 | 1373.32 | 1432.67 | 17.89 | 367.04 |
| `scifact` | 5,183 | 1,109 | 2964.86 | 2203.32 | 2181.21 | 500.04 | 629.42 |
| `trec-covid` | 171,332 | 50 | 210.50 | 160.74 | 133.04 | 8.75 | 75.66 |
| `webis-touche2020` | 382,545 | 49 | 240.36 | 75.82 | 69.74 | 8.14 | 86.04 |

## Scale Trend

![QPS vs dataset scale](reports/pg18-qps-vs-dataset-scale-2026-03-31.svg)

## Index Build Matrix

Query throughput is still the headline metric, but build time matters
for every bulk load, refresh, and reproducible end-to-end deployment.
The matrix below reports index construction time only. It excludes query
execution and VM orchestration overhead so the comparison stays focused
on the actual indexing cost of each engine.

The same dataset order is used as the query matrix above. That makes it
easy to compare the two dimensions directly: one table answers "how fast
is query execution after the index exists?" and the second answers "how
expensive is it to get to that state?".

| Dataset | Docs | Queries | upstream `bm25s` build | `psql_bm25s ids` build | `psql_bm25s text[]` build | `pg_search` build | `vchord_bm25` build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nfcorpus` | 3,633 | 3,237 | 167ms | 85ms | 122ms | 254ms | 326ms |
| `scifact` | 5,183 | 1,109 | 224ms | 106ms | 156ms | 326ms | 449ms |
| `arguana` | 8,674 | 1,406 | 318ms | 109ms | 175ms | 376ms | 448ms |
| `scidocs` | 25,657 | 1,000 | 974ms | 409ms | 758ms | 490ms | 1.10s |
| `fiqa` | 57,638 | 6,648 | 1.88s | 692ms | 1.05s | 705ms | 1.32s |
| `trec-covid` | 171,332 | 50 | 6.67s | 2.78s | 4.38s | 2.86s | 3.80s |
| `webis-touche2020` | 382,545 | 49 | 21.18s | 10.03s | 16.12s | 10.65s | 13.39s |
| `cqadupstack` | 457,199 | 13,145 | 15.68s | 5.87s | 10.13s | 7.21s | 19.56s |
| `quora` | 522,931 | 15,000 | 5.80s | 802ms | 1.07s | 936ms | 1.69s |
| `nq` | 2,681,468 | 3,452 | 1.2m | 25.10s | 40.36s | 31.46s | 55.57s |
| `dbpedia-entity` | 4,635,922 | 467 | 1.7m | 28.45s | 46.47s | 40.73s | 1.9m |
| `hotpotqa` | 5,233,329 | 97,852 | 1.8m | 31.40s | 49.49s | 41.97s | 1.9m |
| `fever` | 5,416,568 | 123,142 | 2.6m | 54.56s | 1.6m | 1.2m | 2.7m |
| `climate-fever` | 5,416,593 | 1,535 | 2.7m | 54.94s | 1.6m | 1.2m | 2.5m |
| `msmarco` | 8,841,823 | 509,962 | 3.2m | 57.12s | 1.6m | 1.2m | 1.7m |

## Build Trend

![Index build time vs dataset scale](reports/pg18-build-vs-dataset-scale-2026-03-31.svg)

Build-time trend highlights:

- `psql_bm25s ids` is the clear build-time winner. It is faster than
  upstream on `15/15` datasets and has the lowest median build ratio at
  `0.35x` of upstream.
- `psql_bm25s text[]` is also consistently cheaper than upstream. It is
  faster on `15/15` datasets with a median build ratio of `0.58x`.
- `pg_search` is generally competitive on build time and still beats
  upstream on `12/15` datasets, but it does not carry that advantage
  over to query throughput.
- `vchord_bm25` has a more mixed build story. It beats upstream on
  `7/15` datasets, but its median build ratio is just above parity and
  it climbs sharply on several larger datasets.
- The two `psql_bm25s` paths remain the cleanest overall trade-off:
  both query faster than the competing PostgreSQL plugins, and both
  build cheaper than upstream across the full suite.

## Readout

- `psql_bm25s ids` is the strongest current PostgreSQL path. It beats
  upstream on `11/15` datasets and has the highest median ratio.
- `psql_bm25s text[]` is also strong. It matches the `11/15` win count,
  but with a lower median ratio and higher total build cost than `ids`.
- `pg_search` remains much slower on the full suite. It clears upstream
  on only `3/15` datasets and has the weakest median ratio.
- `vchord_bm25` is materially stronger than `pg_search`, but still lags
  behind both `psql_bm25s` paths on the suite median.
- The largest workloads remain the clearest signal. On `msmarco`,
  `psql_bm25s ids` reached `59.73` QPS, `psql_bm25s text[]` reached
  `46.53` QPS, `vchord_bm25` reached `18.20` QPS, `pg_search` reached
  `4.44` QPS, and upstream Python `bm25s` reached `1.61` QPS.
- Build performance is also in good shape. Both `psql_bm25s` paths are
  substantially cheaper than upstream on total build time, with `ids`
  remaining the clear winner.

## Practical Conclusion

- The current ship reference is the PG18 `15 x 5` matrix, not the older
  localhost study.
- If throughput is the priority today, the recommended path is still
  `int4[]` plus `psql_bm25s_search_ids_result(...)`.
- `text[]` remains a strong, exact, and practical alternative when the
  token-array path is not desirable.
- The current matrix supports a simple ranking:
  - `psql_bm25s ids` first
  - `psql_bm25s text[]` second
  - `vchord_bm25` third
  - `pg_search` fourth
- The PG18 matrix is the project-wide authority for current
  cross-engine comparisons.
- A small retained historical localhost comparison set for the
  `pg_bm25s` study still exists because that comparison was not
  superseded by a newer like-for-like rerun. Those files are historical
  supporting evidence, not the default benchmark reference.
