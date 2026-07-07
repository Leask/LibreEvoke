# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `arguana`
- Source: `P1-a0125+M670-k95`
- Baseline: `P1-a0125`
- preserve_top_k: `95`
- guard status: `rejected`
- failed checks: `['recall_positive']`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 1.000000 | 1.000000 | 0.496414 | 0.600937 | 0.495997 |
| `P1-a0125+M670-k95` | 1.000000 | 1.000000 | 0.496414 | 0.600937 | 0.495997 |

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
