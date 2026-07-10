# M1544 Clustered Coordinate-Block Audit

Decision: **close_pooled_dense_inverted_equivalence_route**.

Gate rows: `0/3`.

| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Reads | Union | Summary scans |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | exact_bge_dense | 0.458739 | 0.232774 | 0.386586 | 0.697777 | 0.812651 | 1.000000 | 1.000000 | 1.000000 | 0.0 |
| nfcorpus | reference_bm25 | 0.373678 | 0.180240 | 0.264577 | 0.606943 | 0.424319 | 0.437444 | 0.000000 | 0.206248 | 0.0 |
| nfcorpus | block_dense_upper | 0.407238 | 0.189986 | 0.303630 | 0.633716 | 0.418248 | 0.649600 | 0.150267 | 0.150267 | 12170.0 |
| nfcorpus | block_tail256_int8 | 0.409187 | 0.190051 | 0.303293 | 0.635164 | 0.418248 | 0.649200 | 0.150267 | 0.150267 | 12170.0 |
| scifact | exact_bge_dense | 0.848783 | 0.812670 | 0.980000 | 0.822607 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.0 |
| scifact | reference_bm25 | 0.809339 | 0.774114 | 0.951667 | 0.790262 | 0.990000 | 0.301700 | 0.000000 | 0.483175 | 0.0 |
| scifact | block_dense_upper | 0.804665 | 0.772350 | 0.900000 | 0.787833 | 0.920000 | 0.723300 | 0.150000 | 0.150000 | 12608.0 |
| scifact | block_tail256_int8 | 0.816022 | 0.783978 | 0.900000 | 0.799500 | 0.920000 | 0.722600 | 0.150000 | 0.150000 | 12608.0 |
| fiqa | exact_bge_dense | 0.694897 | 0.641505 | 0.934806 | 0.752176 | 0.996667 | 1.000000 | 1.000000 | 1.000000 | 0.0 |
| fiqa | reference_bm25 | 0.464721 | 0.408719 | 0.742675 | 0.533338 | 0.922448 | 0.293900 | 0.000000 | 0.482480 | 0.0 |
| fiqa | block_dense_upper | 0.665022 | 0.609037 | 0.873504 | 0.732674 | 0.881615 | 0.743000 | 0.150000 | 0.150000 | 12100.4 |
| fiqa | block_tail256_int8 | 0.662758 | 0.603423 | 0.863504 | 0.723281 | 0.881615 | 0.741800 | 0.150000 | 0.150000 | 12100.4 |

## Interpretation

Clustered block pruning did not preserve dense-equivalent recall under the fixed access caps. Do not train another posting head; retain a proper ANN access path for dense geometry.
