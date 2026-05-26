# BM25v Source-Union Contract Report

Generated at: `2026-05-01T17:54:54.442527+00:00`

Branch: `bm25v`

Commit: `dd03af4b4298587e1c57ff5abffd72cec29e904e`

## Contract

The benchmark fixes the current winning BM25v source-union shape:

- PQ ADC vector candidate source;
- postings-backed BM25 candidate source;
- cached axis-adaptive source expansion;
- exact fixed-score rerank of the final candidate union.

## Results

| Case | Recall | Miss | Mean ms | Rerank | Score evals | Probe overhead | Final v/b | Best fixed exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| beir-fiqa-bge-m3-500 | 1.000 | 0.00 | 1.770 | 24.3 | 47.1 | 22.8 | 1.15 / 1.50 | v1.0 / b2.0, 27.4 rerank |
| beir-scidocs-bge-m3-500 | 1.000 | 0.00 | 1.643 | 20.2 | 41.6 | 21.4 | 1.10 / 1.30 | v1.0 / b2.0, 25.7 rerank |
| beir-quora-bge-m3-500 | 1.000 | 0.00 | 1.431 | 23.0 | 45.0 | 22.0 | 1.00 / 1.55 | v1.0 / b2.0, 26.8 rerank |
| beir-scifact-bge-m3-500 | 1.000 | 0.00 | 2.458 | 22.9 | 44.6 | 21.8 | 1.00 / 1.50 | v1.0 / b2.0, 27.6 rerank |
| beir-scifact-bge-m3-5k | 1.000 | 0.00 | 15.965 | 24.0 | 47.4 | 23.5 | 1.02 / 1.68 | v1.0 / b2.0, 26.6 rerank |

## Interpretation

This contract is the regression target for moving the source-union path from Python harness code into PostgreSQL/C diagnostics. A case passes only when adaptive recall is exact and oracle misses are zero.
