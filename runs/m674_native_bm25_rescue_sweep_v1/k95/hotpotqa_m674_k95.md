# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `hotpotqa`
- Source: `P1-a0125+M670-k95`
- Baseline: `P1-a0125`
- preserve_top_k: `95`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 1.000000 | 0.995000 | 0.938153 | 0.959933 | 1.000000 |
| `P1-a0125+M670-k95` | 1.000000 | 1.000000 | 0.938253 | 0.959933 | 1.000000 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000100 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.005000 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
