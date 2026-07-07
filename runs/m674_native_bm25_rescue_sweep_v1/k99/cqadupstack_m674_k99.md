# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `cqadupstack`
- Source: `P1-a0125+M670-k99`
- Baseline: `P1-a0125`
- preserve_top_k: `99`
- guard status: `rejected`
- failed checks: `['map_non_negative']`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.994928 | 0.943755 | 0.683583 | 0.748746 | 0.825324 |
| `P1-a0125+M670-k99` | 0.994928 | 0.944677 | 0.683574 | 0.748746 | 0.825324 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | -0.000009 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.000922 |

## Conclusion

The frozen M670 rule does not pass the native same-query gate on this dataset.  Do not promote the replay signal until this failure is explained or fixed.
