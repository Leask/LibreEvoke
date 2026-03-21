# Official BEIR Performance Comparison

Source results JSON:

- `benchmarks/beir-official-sweep.json`

Official reference source:

- https://github.com/xhluca/bm25-benchmarks (BM25S single-threaded table)

Top-k:

- `1000`

Coverage summary:

- datasets covered: `15`
- official target passed: `15`
- below official target: `0`
- benchmark errors: `0`
- minimum ids/official ratio: `1.52x`
- median ids/official ratio: `3.42x`
- maximum ids/official ratio: `10.39x`

This document reflects the last full 15-dataset official sweep. It has
not been fully rerun after the most recent sparse-path optimization
follow-up.

## Current HEAD Spot-Check

The latest `HEAD` was rerun on `scifact` only, using the same
official-style harness and settings as the sweep. The original sweep
recorded:

- `scifact` ids QPS: `2299.18`
- `scifact` ids build ms: `49.846`

Three current-`HEAD` reruns produced:

| Run | Build ms | Avg ms | P95 ms | QPS |
| --- | ---: | ---: | ---: | ---: |
| 1 | 45.662 | 0.4247 | 0.5644 | 2354.77 |
| 2 | 46.955 | 0.3628 | 0.4485 | 2756.71 |
| 3 | 49.508 | 0.3639 | 0.4594 | 2747.97 |

Median current-`HEAD` result:

- build: `46.955 ms`
- query: `2747.97 QPS`
- delta vs sweep `scifact`: `+19.5%`
- ratio vs official upstream `scifact`: `2.09x`

## Query Summary

| Dataset | Official BM25S QPS | Local upstream QPS | Local psql_bm25s ids QPS | ids vs official | gap vs official | ids vs local upstream | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| arguana | 573.91 | 1737.76 | 1285.49 | 2.24x | +711.58 | 0.74x | pass |
| climate-fever | 13.09 | 44.33 | 105.33 | 8.05x | +92.24 | 2.38x | pass |
| cqadupstack | 170.91 | n/a | 542.29 | 3.17x | +371.38 | n/a | pass |
| dbpedia-entity | 13.44 | n/a | 139.62 | 10.39x | +126.18 | n/a | pass |
| fever | 20.19 | n/a | 121.60 | 6.02x | +101.41 | n/a | pass |
| fiqa | 717.78 | n/a | 1087.70 | 1.52x | +369.92 | n/a | pass |
| hotpotqa | 20.88 | n/a | 113.21 | 5.42x | +92.33 | n/a | pass |
| msmarco | 12.20 | n/a | 84.70 | 6.94x | +72.50 | n/a | pass |
| nfcorpus | 1196.16 | n/a | 2893.34 | 2.42x | +1697.18 | n/a | pass |
| nq | 41.85 | n/a | 211.28 | 5.05x | +169.43 | n/a | pass |
| quora | 272.04 | n/a | 562.27 | 2.07x | +290.23 | n/a | pass |
| scidocs | 767.05 | n/a | 1459.92 | 1.90x | +692.87 | n/a | pass |
| scifact | 1317.12 | n/a | 2299.18 | 1.75x | +982.06 | n/a | pass |
| trec-covid | 85.64 | n/a | 518.52 | 6.05x | +432.88 | n/a | pass |
| webis-touche2020 | 60.59 | n/a | 207.36 | 3.42x | +146.77 | n/a | pass |

## Build Summary

| Dataset | Local upstream build ms | psql_bm25s ids build ms | psql_bm25s ids bytes | Wall time s |
| --- | ---: | ---: | ---: | ---: |
| arguana | 258.280 | 96.353 | 5,947,392 | 4.949 |
| climate-fever | 109583.168 | 17727.862 | 1,899,151,360 | 544.663 |
| cqadupstack | n/a | 2571.962 | 226,123,776 | 707.324 |
| dbpedia-entity | n/a | 7931.502 | 1,072,111,616 | 224.476 |
| fever | n/a | 21674.197 | 1,899,126,784 | 661.451 |
| fiqa | n/a | 303.372 | 29,999,104 | 17.625 |
| hotpotqa | n/a | 10575.028 | 1,111,736,320 | 406.717 |
| msmarco | n/a | 26105.992 | 2,130,583,552 | 678.945 |
| nfcorpus | n/a | 59.309 | 3,219,456 | 3.621 |
| nq | n/a | 8265.791 | 957,800,448 | 279.174 |
| quora | n/a | 342.503 | 36,208,640 | 33.901 |
| scidocs | n/a | 181.857 | 17,334,272 | 30.868 |
| scifact | n/a | 49.846 | 4,259,840 | 0.632 |
| trec-covid | n/a | 1193.161 | 106,110,976 | 37.047 |
| webis-touche2020 | n/a | 4545.556 | 338,108,416 | 156.274 |
