# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `scifact`
- Source: `P1-a0125+M670-k97`
- Baseline: `P1-a0125`
- preserve_top_k: `97`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.990000 | 0.960000 | 0.731353 | 0.768881 | 0.740394 |
| `P1-a0125+M670-k97` | 0.990000 | 0.980000 | 0.731555 | 0.768881 | 0.740394 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000202 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.020000 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
