# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `scidocs`
- Source: `P1-a0125+M670-k95`
- Baseline: `P1-a0125`
- preserve_top_k: `95`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.915000 | 0.699500 | 0.323682 | 0.417204 | 0.631760 |
| `P1-a0125+M670-k95` | 0.915000 | 0.703500 | 0.323865 | 0.417204 | 0.631760 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000184 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.004000 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
