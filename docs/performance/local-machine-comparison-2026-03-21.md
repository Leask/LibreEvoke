# Local-Machine BEIR Comparison

Date: 2026-03-21

Raw data:

- `benchmarks/diagnostics/official-beir-local-upstream-current-2026-03-21.json`
- `benchmarks/diagnostics/official-beir-local-machine-comparison-current-2026-03-21.json`

This report answers the stricter question that the public-official
baseline report does not answer:

"On the same machine, on the same official BEIR datasets, how does
`psql_bm25s` compare to upstream `bm25s`?"

That makes this the right reference for judging real implementation
efficiency and remaining PostgreSQL integration overhead.

## Scope

- host: `localhost`
- benchmark set: all 15 official BEIR subsets from upstream
  `bm25-benchmarks`
- top-k: `1000`
- upstream path: local rerun of upstream `bm25s`
- PostgreSQL paths:
  `psql_bm25s_search_ids_result(...)` and
  `psql_bm25s_search_tokens_result(...)`

Important methodological note:

- this is same-machine and same-dataset, but it is not a microbenchmark
  of the exact same call stack
- upstream `bm25s` is measured through its local library/runtime path
- `psql_bm25s` is measured through PostgreSQL function calls with normal
  PostgreSQL visibility semantics

That still makes it a much more meaningful engineering comparison than
cross-machine ratios against the public benchmark table.

## Executive Summary

### Query Throughput Vs Local Upstream

| Path | Datasets >= local upstream | Min ratio | Median ratio | Max ratio |
| --- | ---: | ---: | ---: | ---: |
| `ids` | 8/15 | `0.29x` | `1.88x` | `4.46x` |
| `text[]` | 8/15 | `0.37x` | `1.33x` | `3.66x` |

### Public Baseline Vs Local Upstream

| Path | Datasets above public official baseline | Public median ratio | Total build time vs local upstream |
| --- | ---: | ---: | ---: |
| `ids` | 15/15 | `3.03x` | `0.27x` |
| `text[]` | 15/15 | `2.60x` | `0.57x` |

What this means:

- `psql_bm25s` clearly clears the public upstream benchmark target
- same-machine efficiency is mixed rather than universally dominant
- `ids` is the stronger path and usually stays ahead of `text[]`
- `text[]` is viable, but its PostgreSQL-side token handling cost is
  still visible
- build performance is already strong: `ids` total build time is about
  `26.6%` of local upstream, and `text[]` is about `57.1%`

## Why The Public Ratios Are Not Enough

The public-official report is still useful, but it should be read as a
compliance target, not as the main efficiency claim.

Examples:

| Dataset | `ids` vs official | `ids` vs local upstream | `text[]` vs official | `text[]` vs local upstream |
| --- | ---: | ---: | ---: | ---: |
| `dbpedia-entity` | `17.69x` | `4.46x` | `8.72x` | `2.20x` |
| `scifact` | `1.33x` | `0.48x` | `2.12x` | `0.76x` |
| `arguana` | `1.94x` | `0.74x` | `1.05x` | `0.40x` |

So the big public ratios are real, but they mostly show that the public
reference environment is much slower than this local machine. They do
not automatically mean the PostgreSQL port is that many times more
efficient than upstream `bm25s`.

## Workload Split

The split is not random. The same seven datasets are below local
upstream on both PostgreSQL query paths:

- `arguana`
- `fiqa`
- `nfcorpus`
- `scidocs`
- `scifact`
- `trec-covid`
- `webis-touche2020`

The same eight datasets are above local upstream on both PostgreSQL
query paths:

- `climate-fever`
- `cqadupstack`
- `dbpedia-entity`
- `fever`
- `hotpotqa`
- `msmarco`
- `nq`
- `quora`

That suggests the remaining performance story is dominated by workload
shape, not by correctness or a random benchmark artifact.

## What The Split Probably Means

The current evidence points to a straightforward explanation.

1. Small, light, or very high-QPS workloads still favor pure local
   upstream execution.
   These are the cases where BM25 compute itself is cheap, so fixed
   PostgreSQL overhead matters more.

2. Large or heavier workloads amortize PostgreSQL overhead much better.
   On these datasets, the backend-local cache, serialized index storage,
   and C hot path are strong enough that `psql_bm25s` often overtakes
   local upstream.

3. `text[]` still pays an extra tax that `ids` does not.
   The remaining losses line up with PostgreSQL array marshalling, text
   Datum decoding, token lookup, and function-call overhead.

4. Build is already in a good place.
   Same-machine build time is faster than local upstream on 14/15
   datasets for `ids`, and on 15/15 for `text[]`. The one `ids` outlier
   is `scifact`, where PostgreSQL fixed setup cost dominates a tiny
   corpus.

## Full Query Table

| Dataset | Official QPS | Local upstream QPS | `ids` QPS | `ids` vs upstream | `text[]` QPS | `text[]` vs upstream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 573.91 | 1513.39 | 1115.73 | `0.74x` | 602.43 | `0.40x` |
| `climate-fever` | 13.09 | 40.07 | 85.18 | `2.13x` | 53.43 | `1.33x` |
| `cqadupstack` | 170.91 | 276.21 | 518.05 | `1.88x` | 388.60 | `1.41x` |
| `dbpedia-entity` | 13.44 | 53.32 | 237.78 | `4.46x` | 117.22 | `2.20x` |
| `fever` | 20.19 | 37.60 | 148.83 | `3.96x` | 137.58 | `3.66x` |
| `fiqa` | 717.78 | 1280.28 | 1102.06 | `0.86x` | 794.43 | `0.62x` |
| `hotpotqa` | 20.88 | 32.54 | 116.48 | `3.58x` | 102.91 | `3.16x` |
| `msmarco` | 12.20 | 26.18 | 100.79 | `3.85x` | 51.38 | `1.96x` |
| `nfcorpus` | 1196.16 | 4953.49 | 4878.90 | `0.98x` | 1834.45 | `0.37x` |
| `nq` | 41.85 | 60.49 | 219.31 | `3.63x` | 198.47 | `3.28x` |
| `quora` | 272.04 | 266.61 | 532.31 | `2.00x` | 498.26 | `1.87x` |
| `scidocs` | 767.05 | 2180.66 | 1054.34 | `0.48x` | 1728.96 | `0.79x` |
| `scifact` | 1317.12 | 3661.23 | 1746.35 | `0.48x` | 2795.01 | `0.76x` |
| `trec-covid` | 85.64 | 491.49 | 188.37 | `0.38x` | 287.02 | `0.58x` |
| `webis-touche2020` | 60.59 | 352.43 | 103.15 | `0.29x` | 157.71 | `0.45x` |

## Build Comparison

### Build Summary

| Path | Datasets with faster build than local upstream | Total build ms | Relative to local upstream |
| --- | ---: | ---: | ---: |
| upstream `bm25s` | n/a | `667373.55` | `1.00x` |
| `psql_bm25s ids` | 14/15 | `177557.39` | `0.27x` |
| `psql_bm25s text[]` | 15/15 | `381227.91` | `0.57x` |

### Notable Build Observations

- `ids` is dramatically faster to build than local upstream on the
  largest corpora, including `msmarco`, `climate-fever`, `fever`, and
  `hotpotqa`
- `text[]` is slower than `ids`, but it still beats local upstream on
  every dataset in this same-machine run
- `scifact` is the only `ids` build outlier:
  `1368.97 ms` in PostgreSQL vs `172.89 ms` in local upstream

## Remaining Performance Losses

The same-machine results make the remaining bottlenecks clearer than the
public-baseline report did.

1. PostgreSQL function-call overhead is still real.
   It is most visible on light workloads where upstream can stay
   entirely in a cheaper local execution path.

2. Visibility checks still cost query time.
   This is correctness work that upstream does not need to perform in
   the same way.

3. Array and Datum marshalling still matter.
   These fixed costs hurt most when the actual BM25 retrieval work is
   cheap.

4. `text[]` still carries a token-processing tax.
   That is why `text[]` usually trails `ids`, even when both are above
   local upstream.

5. Public-baseline success should not be confused with local-upstream
   dominance.
   The project already satisfies the former. The latter is only partly
   true today.

## Practical Read

If the question is:

"Is this PostgreSQL port fast enough relative to the public upstream
benchmark story?"

The answer is yes.

If the question is:

"Has the PostgreSQL port completely eliminated local upstream
performance gaps?"

The answer is no.

Current recommendation:

- use `int4[]` plus `psql_bm25s_search_ids_result(...)` when throughput
  matters most
- treat `text[]` as production-viable, but still not the fastest query
  path
- use the public-official report to answer target compliance
- use this local-machine report to answer real efficiency questions
