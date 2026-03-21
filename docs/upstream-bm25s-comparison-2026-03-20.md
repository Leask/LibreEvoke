# Upstream BM25S Official Comparison

Date: 2026-03-20

## Scope

This report compares the current `psql_bm25s` build against the official
public throughput figure published by upstream `bm25s` for the BEIR
`scifact` dataset.

Official source:

- <https://github.com/xhluca/bm25s>

In the upstream README throughput table, `bm25s` currently reports:

- dataset: `scifact`
- throughput: `952.92 QPS`
- environment: single-threaded Intel Xeon CPU @ 2.70 GHz on Kaggle

The upstream README states that the throughput table is measured in
queries per second on a single-threaded Intel Xeon CPU @ 2.70 GHz, and
the `scifact` row lists BM25S at `952.92`.

## Local Benchmark Setup

Local measurements were produced by:

- [benchmark_beir_scifact.py](/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_beir_scifact.py)

Local workload:

- dataset: BEIR `scifact`
- documents: 5,183
- queries: 1,109 total
- warm-up queries: 50
- measured queries: 1,059
- vocabulary size: 35,867
- top-k: 10
- scoring method: `lucene`

Measured local paths:

1. upstream `bm25s`
2. `psql_bm25s` on `text[]`
3. `psql_bm25s` on `int4[]`

The PostgreSQL side used a fresh benchmark database on the local
instance. The benchmarked `psql_bm25s` worktree includes the current
backend-local cache for the deserialized BM25 index, the `doc_id ->
ctid` array, and the sorted vocabulary lookup used by the `text[]`
query path.

## Official Comparison Table

The table below compares the current official upstream README number to
the latest local measurements from the same day.

| Path | Source | QPS | Gap vs official | Ratio vs official |
| --- | --- | ---: | ---: | ---: |
| upstream `bm25s` on `scifact` | official README | 952.92 | baseline | 1.00x |
| upstream `bm25s` on `scifact` | local rerun | 15,388.89 | +14,435.97 | 16.15x |
| `psql_bm25s text[]` | local rerun | 18,519.93 | +17,567.01 | 19.43x |
| `psql_bm25s int4[]` | local rerun | 20,555.83 | +19,602.91 | 21.57x |

## Same-Machine Comparison

Because the official README number was measured on different hardware
and in a different benchmark harness, the most meaningful comparison is
the same-machine local rerun.

| Local path | QPS | Relative to local upstream |
| --- | ---: | ---: |
| upstream `bm25s` | 15,388.89 | 1.00x |
| `psql_bm25s text[]` | 18,519.93 | 1.20x |
| `psql_bm25s int4[]` | 20,555.83 | 1.34x |

## Local Detail

### Build time

| Path | Build time | Index size |
| --- | ---: | ---: |
| upstream `bm25s` | 225.318 ms | n/a |
| `psql_bm25s text[]` | 102.883 ms | 5,046,272 bytes |
| `psql_bm25s int4[]` | 47.053 ms | 4,620,288 bytes |

### Query latency

| Path | Avg latency | P50 | P95 | QPS |
| --- | ---: | ---: | ---: | ---: |
| upstream `bm25s` | 0.065 ms | 0.064 ms | 0.094 ms | 15,388.89 |
| `psql_bm25s text[]` | 0.054 ms | 0.050 ms | 0.082 ms | 18,519.93 |
| `psql_bm25s int4[]` | 0.049 ms | 0.048 ms | 0.058 ms | 20,555.83 |

## Interpretation

The raw gap against the official upstream README number is very large,
but the local rerun explains why: on this machine, upstream `bm25s`
itself already measures at about `16.15x` the README's published
`scifact` QPS.

So the large "gap vs official" is not evidence that the PostgreSQL
plugin universally outperforms upstream by twenty times. Most of that
difference comes from changed benchmark conditions:

1. different CPU and memory hierarchy
2. different software stack and versions
3. different driver and harness overhead
4. local warm-cache execution

The meaningful result is the same-machine comparison:

1. `psql_bm25s text[]` is about `1.20x` the locally rerun upstream
   `bm25s`
2. `psql_bm25s int4[]` is about `1.34x` the locally rerun upstream
   `bm25s`
3. the PostgreSQL wrapper is no longer bottlenecked by repeated payload
   reload and full index deserialization

## Conclusion

Against the current official upstream README figure for `scifact`
(`952.92 QPS`), the latest local `psql_bm25s` build is far above that
published number. But the fairer reading is the same-machine rerun:

- local upstream `bm25s`: `15,388.89 QPS`
- local `psql_bm25s text[]`: `18,519.93 QPS`
- local `psql_bm25s int4[]`: `20,555.83 QPS`

That means the current optimized PostgreSQL query path is in the same
performance class as upstream on this workload, and on this benchmark it
measures slightly faster.

The next useful comparison step is to repeat the same report on one or
two more BEIR subsets, so the result is not only anchored on
`scifact`.
