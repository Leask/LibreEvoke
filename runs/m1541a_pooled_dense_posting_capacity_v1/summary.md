# M1541 Pooled-Dense Posting Capacity Audit

Decision: **stop_pooled_coordinate_source_at_capacity_audit**.

## Gate

- Dataset passes: `0/3`
- Scale authorized: `False`

## Primary 15% Surface

| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Reads | Union | Rerank |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | exact_bge_dense | 0.458739 | 0.232774 | 0.386586 | 0.697777 | 0.812651 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| nfcorpus | reference_bm25 | 0.373678 | 0.180240 | 0.264577 | 0.606943 | 0.424319 | 0.437444 | 0.000000 | 0.206248 | 0.206248 |
| nfcorpus | b15_dense_upper | 0.132693 | 0.032403 | 0.089819 | 0.317506 | 0.176932 | 0.283600 | 0.150267 | 0.150267 | 0.150267 |
| nfcorpus | b15_tail256_int8 | 0.132080 | 0.032298 | 0.088298 | 0.320450 | 0.176932 | 0.283600 | 0.150267 | 0.150267 | 0.150267 |
| nfcorpus | historical_tail256_int8 | 0.461830 | 0.232687 | 0.385605 | 0.698456 | 0.424821 | 0.906100 | 13.403088 | 1.000000 | 0.080465 |
| scifact | exact_bge_dense | 0.848783 | 0.812670 | 0.980000 | 0.822607 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| scifact | reference_bm25 | 0.809339 | 0.774114 | 0.951667 | 0.790262 | 0.990000 | 0.301700 | 0.000000 | 0.483175 | 0.483175 |
| scifact | b15_dense_upper | 0.210035 | 0.207500 | 0.207500 | 0.220000 | 0.217500 | 0.258900 | 0.150000 | 0.150000 | 0.150000 |
| scifact | b15_tail256_int8 | 0.210035 | 0.207500 | 0.207500 | 0.220000 | 0.217500 | 0.258900 | 0.150000 | 0.150000 | 0.150000 |
| scifact | historical_tail256_int8 | 0.849605 | 0.818115 | 0.980000 | 0.828567 | 0.980000 | 0.923300 | 14.020430 | 1.000000 | 0.080000 |
| fiqa | exact_bge_dense | 0.694897 | 0.641505 | 0.934806 | 0.752176 | 0.996667 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| fiqa | reference_bm25 | 0.464721 | 0.408719 | 0.742675 | 0.533338 | 0.922448 | 0.293900 | 0.000000 | 0.482480 | 0.482480 |
| fiqa | b15_dense_upper | 0.158925 | 0.128872 | 0.183996 | 0.251667 | 0.183996 | 0.302900 | 0.150000 | 0.150000 | 0.150000 |
| fiqa | b15_tail256_int8 | 0.158579 | 0.129038 | 0.183996 | 0.253667 | 0.183996 | 0.302900 | 0.150000 | 0.150000 | 0.150000 |
| fiqa | historical_tail256_int8 | 0.690943 | 0.635868 | 0.933615 | 0.743676 | 0.971056 | 0.934600 | 14.120775 | 1.000000 | 0.080000 |

## Interpretation

The deterministic source did not preserve enough exact BGE retrieval quality under an honest 15% traversal budget. Do not train a projection on this source; use the admission, tail, and historical rows to identify the failed structural component.

The historical row is a representation ceiling only. Its raw
posting union is not hidden behind the 8% post-selection cap.
