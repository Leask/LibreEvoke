# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `webis-touche2020`
- Source: `P1-a0125+M670-k98`
- Baseline: `P1-a0125`
- preserve_top_k: `98`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `49`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.997996 | 0.979139 | 0.883568 | 0.876134 | 1.000000 |
| `P1-a0125+M670-k98` | 0.997996 | 0.982962 | 0.884129 | 0.876134 | 1.000000 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000561 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.003823 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
