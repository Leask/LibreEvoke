# BEIR SciFact Performance

Date: 2026-03-20

## Scope

This report measures the current `psql_bm25s` build on the BEIR
`scifact` subset and compares it against upstream `bm25s` on the same
machine, using the same tokenized corpus and query set.

Benchmark script:

- `scripts/benchmark_beir_scifact.py`

## Test Setup

- dataset: BEIR `scifact`
- documents: 5,183
- queries: 1,109 total
- warm-up queries: 50
- measured queries: 1,059
- vocabulary size after tokenization: 35,867
- top-k: 10
- scoring method: `lucene`

Compared paths:

1. upstream `bm25s`
2. `psql_bm25s` on `text[]`
3. `psql_bm25s` on `int4[]`

The PostgreSQL side used a fresh benchmark database on the local
instance.

## Before And After Optimization

The query path was optimized by removing repeated per-query work in the
PostgreSQL extension:

- caching the deserialized BM25 index in a backend-local cache
- caching the `doc_id -> ctid` mapping alongside it
- caching a searchable vocabulary structure for the `text[]` path

This removed the previous hot path where every query reloaded and
deserialized the entire index payload, and where every `text[]` query
rebuilt the token lookup mapping from scratch.

## Results

### Build time

| Path | Before | After | Delta |
| --- | ---: | ---: | ---: |
| upstream `bm25s` | 224.691 ms | 225.318 ms | 1.00x |
| `psql_bm25s text[]` | 107.324 ms | 102.883 ms | 1.04x faster |
| `psql_bm25s int4[]` | 45.034 ms | 47.053 ms | 0.96x |

### Query performance

| Path | Before avg | After avg | Before QPS | After QPS | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| upstream `bm25s` | 0.063 ms | 0.065 ms | 15,894.32 | 15,388.89 | 0.97x |
| `psql_bm25s int4[]` | 0.727 ms | 0.049 ms | 1,375.17 | 20,555.83 | 14.95x |
| `psql_bm25s text[]` | 5.280 ms | 0.054 ms | 189.39 | 18,519.93 | 97.78x |

### Current post-optimization latency

| Path | Avg latency | P50 | P95 | QPS |
| --- | ---: | ---: | ---: | ---: |
| upstream `bm25s` | 0.065 ms | 0.064 ms | 0.094 ms | 15,388.89 |
| `psql_bm25s int4[]` | 0.049 ms | 0.048 ms | 0.058 ms | 20,555.83 |
| `psql_bm25s text[]` | 0.054 ms | 0.050 ms | 0.082 ms | 18,519.93 |

## What Changed

The important observation is that `text[]` and `int4[]` are now nearly
identical in query performance.

That means the previous large penalty on `text[]` was not inherent to
the BM25 scoring logic. It was mostly query-path overhead from repeated:

- index payload loading
- full index deserialization
- vocabulary structure rebuilding

Once those were cached, the remaining cost of mapping query tokens to
token IDs became small enough that the `text[]` and `int4[]` paths
converged.

## Interpretation

The original BEIR run showed that the main bottleneck was PostgreSQL
query-path overhead rather than BM25 computation. The optimized run
confirms that diagnosis:

1. Build time changed very little.
2. Query time improved dramatically.
3. The optimized PostgreSQL path is now in the same range as upstream
   `bm25s` on this harness.

In this local benchmark, both PostgreSQL query paths now slightly exceed
the measured upstream `bm25s` throughput. That should be treated as a
benchmark-harness result, not a universal conclusion. The important
result is that the PostgreSQL integration overhead is no longer the
dominant limiter on this workload.

## Remaining Caveats

1. This is still a single-machine, warm-cache benchmark.
2. The corpus is `scifact`, not the full BEIR suite.
3. The PostgreSQL benchmark uses the current function-based query API,
   not planner-driven operator scans.
4. Results can vary with connection mode, CPU, memory hierarchy, and
   the Python/driver overhead in the comparison harness.

## Conclusion

The optimization worked.

On BEIR `scifact`:

- `psql_bm25s int4[]` improved by about 15x
- `psql_bm25s text[]` improved by about 98x
- the PostgreSQL query path is no longer obviously bottlenecked by
  repeated index reload and deserialization

The next meaningful performance step is no longer “make single-query
search much faster”. It should be one of:

1. validate the same improvement on additional BEIR subsets
2. test concurrent query throughput
3. measure memory overhead of the backend-local index cache
4. start reducing end-to-end latency in planner-integrated execution
