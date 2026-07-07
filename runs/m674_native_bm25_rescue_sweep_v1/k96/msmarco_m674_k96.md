# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `msmarco`
- Source: `P1-a0125+M670-k96`
- Baseline: `P1-a0125`
- preserve_top_k: `96`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `43`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.969515 | 0.804489 | 0.790387 | 0.721075 | 1.000000 |
| `P1-a0125+M670-k96` | 0.969515 | 0.814566 | 0.791626 | 0.721075 | 1.000000 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.001239 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.010077 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
