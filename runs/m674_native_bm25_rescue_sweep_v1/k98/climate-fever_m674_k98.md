# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `climate-fever`
- Source: `P1-a0125+M670-k98`
- Baseline: `P1-a0125`
- preserve_top_k: `98`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.994167 | 0.942667 | 0.401715 | 0.482091 | 0.558858 |
| `P1-a0125+M670-k98` | 0.994167 | 0.946000 | 0.401815 | 0.482091 | 0.558858 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000100 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.003333 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
