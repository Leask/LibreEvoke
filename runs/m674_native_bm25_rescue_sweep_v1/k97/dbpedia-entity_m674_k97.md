# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `dbpedia-entity`
- Source: `P1-a0125+M670-k97`
- Baseline: `P1-a0125`
- preserve_top_k: `97`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.965088 | 0.864576 | 0.712323 | 0.668406 | 0.975000 |
| `P1-a0125+M670-k97` | 0.965088 | 0.867265 | 0.713171 | 0.668406 | 0.975000 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000848 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.002689 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
