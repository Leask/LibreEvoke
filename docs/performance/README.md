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
