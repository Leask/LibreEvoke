# M674 Native BM25 Rescue Sweep

- Datasets: `arguana, climate-fever, cqadupstack, dbpedia-entity, fever, fiqa, hotpotqa, msmarco, nfcorpus, nq, quora, scidocs, scifact, trec-covid, webis-touche2020`
- preserve_top_k grid: `[95, 96, 97, 98, 99]`
- best accepted: `95`
- failures: `0`

## Sweep Macro Delta vs P1-a0125

| preserve_top_k | Accepted | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 | Row harms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 95 | `True` | +0.000000 | +0.005480 | +0.000412 | +0.000000 | +0.000000 | 0 |
| 96 | `True` | +0.000000 | +0.004630 | +0.000378 | +0.000000 | +0.000000 | 0 |
| 97 | `True` | +0.000000 | +0.003832 | +0.000288 | +0.000000 | +0.000000 | 0 |
| 98 | `True` | +0.000000 | +0.003606 | +0.000292 | +0.000000 | +0.000000 | 0 |
| 99 | `True` | +0.000000 | +0.001087 | +0.000160 | +0.000000 | +0.000000 | 0 |

## Conclusion

M674 keeps the deterministic tail rescue route alive at `preserve_top_k=95`.  It improves macro Recall@100 by `+0.005480` and MAP@100 by `+0.000412` without CUB, NDCG@10, or MRR@20 regression on the evaluated native rows.  The next step is to use this as a bounded scorer component, not to mutate the P1 encoder.
