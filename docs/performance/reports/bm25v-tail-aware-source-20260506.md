# BM25v Tail-Aware Physical Source Estimate

- Block sizes: `[8, 16, 32, 64]`
- Proof payload bytes per row: `16`
- Current row payload bytes: `1028`
- Decision: `prototype_estimator_next`
- Reason: all cases show enough estimated proof-block read gain; the next step can build a real BM25VU1 segment estimator

## Case Summary

| Case | Queries | Exact | Full oracle | Mean ms | Mean evals | Mean tail | Current reads | Best read gain | Payload byte gain | Best block rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| quora5k | 9 | yes | yes | 3.760 | 36.000 | 28.667 | 29.667 | 29.667 | 45.176 | `{"32": 3, "64": 6}` |
| scidocs10k-trunc1536 | 9 | yes | yes | 3.717 | 36.000 | 28.333 | 28.333 | 28.333 | 67.931 | `{"32": 6, "64": 3}` |

## Query Summary

| Case | Query | Repeats | Tail | Reads | Unique rows | Read gain | Byte gain | Best block rows | Stop reasons |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| quora5k | 15 | 3 | 35.000 | 37.000 | 50.000 | 37.000 | 42.164 | `{"64": 3}` | `{"source_aware_promoted_vector_bm25_bound_verified": 3}` |
| quora5k | 21 | 3 | 20.000 | 17.000 | 19.000 | 17.000 | 44.172 | `{"32": 3}` | `{"source_aware_vector_bm25_bound_verified": 3}` |
| quora5k | 24 | 3 | 31.000 | 35.000 | 50.000 | 35.000 | 49.191 | `{"64": 3}` | `{"source_aware_promoted_vector_bm25_bound_verified": 3}` |
| scidocs10k-trunc1536 | 5 | 3 | 20.000 | 19.000 | 20.000 | 19.000 | 50.195 | `{"32": 3}` | `{"source_aware_vector_bm25_bound_verified": 3}` |
| scidocs10k-trunc1536 | 11 | 3 | 45.000 | 47.000 | 60.000 | 47.000 | 101.395 | `{"64": 3}` | `{"source_aware_exact_eval_fallback_bm25_bound_verified": 3}` |
| scidocs10k-trunc1536 | 14 | 3 | 20.000 | 19.000 | 20.000 | 19.000 | 52.203 | `{"32": 3}` | `{"source_aware_vector_bm25_bound_verified": 3}` |

## Boundary

This is an estimator. It assumes a future row-window proof-block layout can pack the threatened proof rows in proof order. It does not change scheduler behavior and does not prove a production storage format.
