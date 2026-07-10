# M1545 Additive Semantic/Lexical Rescue

Decision: **close_semantic_route_rescue**.

Capacity rows: `0/3`.
Capacity authorized: `False`.
Retrieval authorized: `False`.

| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Union |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | dense_equal_budget | 0.458739 | 0.232774 | 0.386586 | 0.697777 | 0.567643 | 1.000000 | 0.200194 |
| nfcorpus | bm25_equal_budget | 0.373678 | 0.180240 | 0.264577 | 0.606943 | 0.350565 | 0.437444 | 0.099278 |
| nfcorpus | route10_tail256 | 0.431910 | 0.205200 | 0.331716 | 0.638481 | 0.469785 | 0.640400 | 0.150267 |
| nfcorpus | union_tail256 | 0.463168 | 0.232463 | 0.363272 | 0.701838 | 0.544651 | 0.698500 | 0.177887 |
| nfcorpus | union_p1_rrf_a0125 | 0.458635 | 0.235665 | 0.371759 | 0.690045 | 0.544651 | 0.694300 | 0.177887 |
| nfcorpus | union_dense_upper | 0.460563 | 0.232423 | 0.366189 | 0.700906 | 0.544651 | 0.700700 | 0.177887 |
| scifact | dense_equal_budget | 0.848783 | 0.812670 | 0.980000 | 0.822607 | 0.990000 | 1.000000 | 0.200000 |
| scifact | bm25_equal_budget | 0.809339 | 0.774114 | 0.951667 | 0.790262 | 0.980000 | 0.301700 | 0.198055 |
| scifact | route10_tail256 | 0.828577 | 0.798103 | 0.920000 | 0.813958 | 0.930000 | 0.740300 | 0.150000 |
| scifact | union_tail256 | 0.850012 | 0.818728 | 0.980000 | 0.829129 | 0.990000 | 0.809900 | 0.200000 |
| scifact | union_p1_rrf_a0125 | 0.855623 | 0.824041 | 0.980000 | 0.833683 | 0.990000 | 0.800700 | 0.200000 |
| scifact | union_dense_upper | 0.849419 | 0.813421 | 0.980000 | 0.823310 | 0.990000 | 0.818000 | 0.200000 |
| fiqa | dense_equal_budget | 0.694897 | 0.641505 | 0.934806 | 0.752176 | 0.980556 | 1.000000 | 0.200000 |
| fiqa | bm25_equal_budget | 0.464721 | 0.408719 | 0.742675 | 0.533338 | 0.869187 | 0.293900 | 0.197800 |
| fiqa | route10_tail256 | 0.684305 | 0.630115 | 0.911889 | 0.738382 | 0.950000 | 0.754600 | 0.150000 |
| fiqa | union_tail256 | 0.694009 | 0.637447 | 0.936056 | 0.744915 | 0.976667 | 0.822500 | 0.199860 |
| fiqa | union_p1_rrf_a0125 | 0.683022 | 0.618145 | 0.932544 | 0.746785 | 0.976667 | 0.811500 | 0.199860 |
| fiqa | union_dense_upper | 0.698010 | 0.642702 | 0.936056 | 0.752981 | 0.976667 | 0.829500 | 0.199860 |

## Interpretation

The additive lexical rescue does not create reliable candidate capacity over equal-budget dense/BM25. Do not train a scorer.
