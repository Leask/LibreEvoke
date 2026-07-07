# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `cqadupstack`
- Source: `P1-a0125+M670-k96`
- Baseline: `P1-a0125`
- preserve_top_k: `96`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.994928 | 0.943755 | 0.683583 | 0.748746 | 0.825324 |
| `P1-a0125+M670-k96` | 0.994928 | 0.944476 | 0.683746 | 0.748746 | 0.825324 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000163 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.000721 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
