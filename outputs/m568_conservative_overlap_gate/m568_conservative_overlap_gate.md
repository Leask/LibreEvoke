# M568 Conservative Dense-Overlap Gate

M568 is a post-hoc qrels-free selection probe over M566 results.  For
each task/seed, it accepts the learned M551-family source only when its
`dense_overlap_at_100` is not lower than `dense_topk128_sparse`.
Otherwise it falls back to `dense_topk128_sparse` for that task.

This does not change the training loss.  Its purpose is to test whether
teacher-surface risk detection can remove M566 early-rank regressions.

## Seed Macro Deltas

| Seed | Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 551 | model | +0.005789 | +0.004244 | +0.005603 | +0.003343 | +0.002400 |
| 551 | gated | +0.005301 | +0.003893 | +0.005093 | +0.002971 | +0.002451 |
| 552 | model | +0.003306 | +0.001746 | -0.000194 | -0.001953 | +0.001871 |
| 552 | gated | +0.003091 | +0.001601 | +0.000334 | -0.001330 | +0.002109 |
| 553 | model | -0.002474 | +0.003001 | +0.005969 | -0.005989 | -0.000824 |
| 553 | gated | +0.002190 | +0.003727 | +0.003386 | +0.001054 | +0.001384 |

## Mean Delta

| Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| model | +0.002207 | +0.002997 | +0.003792 | -0.001533 | +0.001149 |
| gated | +0.003528 | +0.003074 | +0.002938 | +0.000899 | +0.001981 |

## Gate Decisions

| Seed | Accepted Tasks | Fallback Tasks |
| ---: | --- | --- |
| 551 | nfcorpus, fiqa, scidocs, scifact, trec-covid, webis-touche2020 | arguana |
| 552 | nfcorpus, fiqa, scidocs, scifact, trec-covid | arguana, webis-touche2020 |
| 553 | fiqa, scidocs, scifact | arguana, nfcorpus, trec-covid, webis-touche2020 |

## Interpretation

The conservative overlap gate improves the M566 mean MRR delta from
negative to positive while preserving positive NDCG, MAP, Recall, and
overlap.  This suggests the next production-shaped successor should
not be another pairwise micro-sweep.  It should make dense-overlap or
an equivalent teacher-surface risk gate part of source selection.
