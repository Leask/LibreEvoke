# M673 Native BM25 Rescue Same-Query Evaluation

- Dataset: `nfcorpus`
- Source: `P1-a0125+M670-k99`
- Baseline: `P1-a0125`
- preserve_top_k: `99`
- guard status: `accepted`
- failed checks: `[]`
- query_count: `100`

| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1-a0125` | 0.663852 | 0.339804 | 0.192287 | 0.399758 | 0.639607 |
| `P1-a0125+M670-k99` | 0.663852 | 0.343461 | 0.192566 | 0.399758 | 0.639607 |

## Delta

| Metric | Delta |
| --- | ---: |
| `candidate_upper_bound` | +0.000000 |
| `map_at_100` | +0.000279 |
| `mrr_at_20` | +0.000000 |
| `ndcg_at_10` | +0.000000 |
| `recall_at_100` | +0.003658 |

## Conclusion

The frozen M670 rule survives native same-query execution on this dataset.  Expand to more datasets before training a richer second-stage scorer.
