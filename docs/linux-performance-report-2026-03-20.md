# Linux Performance Report

Date: 2026-03-20

## Scope

This report measures the current `psql_bm25s` implementation on a Linux
host, with emphasis on:

- Linux build viability
- BM25 index build time
- query latency and throughput
- rebuild time through `psql_bm25s_refresh_index`

The benchmark was executed in an isolated temporary PostgreSQL cluster
and a fresh benchmark database. No existing PostgreSQL cluster data on
the machine was modified.

## Test Environment

- Host: `enlightenment.local`
- OS: Linux 6.17.9-1-pve, x86_64
- CPU: Intel Xeon E5-2630 v2 @ 2.60GHz
- Logical CPUs: 24
- Memory: 377 GiB
- PostgreSQL: 17.9 (Debian 17.9-1.pgdg12+1)

Notes:

- The machine did not have `postgresql-server-dev-17` installed
  system-wide, so the extension was built using headers extracted into a
  user-local cache.
- The benchmark runtime itself used a temporary PostgreSQL cluster in
  `/tmp`, which avoids interference with the system cluster and also
  avoids filesystem noise from the persistent home directory.

## Benchmark Method

### Data set

The benchmark used a deterministic synthetic corpus:

- 20,000 documents for the initial build
- 1,000 additional documents for refresh measurement
- 32 tokens per document
- vocabulary size: 5,000
- two indexed representations of the same corpus:
  - `int4[]`
  - `text[]`

### Query workload

- 350 deterministic queries generated from the same vocabulary
- 3 terms per query
- first 50 queries treated as warm-up
- 300 measured queries per index
- top-k: 10
- query path measured through:
  - `psql_bm25s_search_ids(...)`
  - `psql_bm25s_search_tokens(...)`
- each measured query joined the returned hits back to the heap table
  through `ctid`

### Index options

`int4[]` benchmark:

- method: `bm25+`
- idf_method: `bm25+`
- `k1 = 1.5`
- `b = 0.75`
- `delta = 0.5`
- `create_empty_token = true`

`text[]` benchmark:

- method: `lucene`
- idf_method: `lucene`
- `k1 = 1.5`
- `b = 0.75`
- `delta = 0.5`

## Results

### Build and refresh

| Metric | `int4[]` | `text[]` |
| --- | ---: | ---: |
| Index build time | 102.632 ms | 149.676 ms |
| Index size | 5,341,184 bytes | 5,365,760 bytes |
| Refresh time after 1,000 inserted docs | 84.761 ms | 144.032 ms |

### Query latency and throughput

| Metric | `int4[]` | `text[]` |
| --- | ---: | ---: |
| Measured queries | 300 | 300 |
| Average latency | 12.031 ms | 18.215 ms |
| P50 latency | 11.697 ms | 17.824 ms |
| P95 latency | 14.391 ms | 20.797 ms |
| Single-session throughput | 83.12 qps | 54.90 qps |

## Observations

1. The current implementation is operational on Linux.
   The extension built successfully, standalone unit tests passed, and
   the BM25 access method ran correctly inside an isolated PostgreSQL
   cluster.

2. `int4[]` is materially faster than `text[]`.
   On this workload, the `int4[]` path was about 1.5x faster for query
   throughput and noticeably faster for build and refresh.

3. Build and refresh are both fast on this corpus size.
   On a 20k-document corpus, build time remained well below 200 ms for
   both indexed representations, and refresh time after 1,000 inserted
   documents remained in the same range.

4. Index size is dominated by corpus scale, not token representation.
   The `int4[]` and `text[]` index sizes were very close in this test,
   with only about 24 KB difference at 20k documents.

## Caveats

1. This is a single-node, single-session, warm-cache benchmark.
   These numbers are useful as a baseline, not as a production
   concurrency claim.

2. The benchmark used a temporary PostgreSQL cluster in `/tmp`.
   That removes interference from the system cluster, but it also means
   the results may differ from a persistent production filesystem.

3. The extension was loaded into the temporary cluster directly from the
   built shared object rather than through a system-wide `CREATE
   EXTENSION` installation path.
   This does not affect runtime behavior of the tested functions, but it
   does mean the benchmark was focused on functionality and performance,
   not package deployment.

4. The query path measured the current function-based API.
   The access method is not yet planner-integrated through ordinary SQL
   operators, so these numbers do not represent planner-driven index
   scans.

## Conclusion

The Linux baseline is good enough to continue development on Linux.

For the tested workload:

- the extension is buildable and runnable on Linux
- the `int4[]` path is the stronger performance baseline
- refresh cost is low enough to support explicit rebuild workflows on
  moderate corpus sizes

The next useful benchmark step should be one of:

1. larger-corpus scaling runs at 100k, 500k, and 1M documents
2. repeated-run variance analysis
3. concurrent query testing
4. measurement on a system with `postgresql-server-dev-17` and `cmake`
   installed normally, so the benchmark also covers standard Linux
   developer setup
