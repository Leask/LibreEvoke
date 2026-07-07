# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `fiqa`
- Source: `P1-a0125+M670`
- Baseline: `P1-a0125`
- preserve_top_k: `98`
- guard status: `rejected`
- failed checks: `['recall_positive']`
- query_count: `10`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 1.000000 | 1.000000 | 0.770610 | 0.840920 | 0.933333 |
| `P1-a0125+M670` | 1.000000 | 1.000000 | 0.770610 | 0.840920 | 0.933333 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000000 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.000000 |

## Conclusion

The frozen M670 rule does not pass the native same-query gate on this dataset.  Do not promote the replay signal until this failure is explained or fixed.
