# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `webis-touche2020`
- Source: `P1-a0125+M670-k99`
- Baseline: `P1-a0125`
- preserve_top_k: `99`
- guard status: `rejected`
- failed checks: `['map_non_negative']`
- query_count: `49`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.997996 | 0.979139 | 0.883568 | 0.876134 | 1.000000 |
| `P1-a0125+M670-k99` | 0.997996 | 0.980051 | 0.883536 | 0.876134 | 1.000000 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | -0.000031 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.000912 |

## Conclusion

The frozen M670 rule does not pass the native same-query gate on this dataset.  Do not promote the replay signal until this failure is explained or fixed.
