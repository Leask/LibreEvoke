# Official BEIR Performance Comparison

Source results JSON:

- `benchmarks/scifact-official-smoke-2.json`

Official reference source:

- https://github.com/xhluca/bm25-benchmarks (BM25S single-threaded table)

Top-k:

- `1000`

## Query Summary

| Dataset | Official BM25S QPS | Local upstream QPS | Local psql_bm25s ids QPS | ids vs official | ids vs local upstream | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| scifact | 1317.12 | 3635.45 | 2380.80 | 1.81x | 0.65x | pass |

## Build Summary

| Dataset | Local upstream build ms | psql_bm25s ids build ms | psql_bm25s ids bytes | Wall time s |
| --- | ---: | ---: | ---: | ---: |
| scifact | 184.225 | 83.225 | 4,259,840 | 1.575 |
