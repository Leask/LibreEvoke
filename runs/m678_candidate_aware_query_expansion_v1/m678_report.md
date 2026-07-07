# M678 Candidate-Aware Query Expansion Audit

M678 expands query atoms from query-local BM25 tail candidates. M675 only defines the event-query evaluation surface; qrels and target-positive IDs are not used by the expansion policy.

## Surface Summary

| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | Top95 overlap | Selected target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 136 | 0.000000 | 0.408907 | 0.333115 | 0.657345 | 0.891506 | 1.000000 | 0.000000 |
| `m674` | 136 | 1.000000 | 0.470810 | 0.337941 | 0.657345 | 0.891506 | 1.000000 | 0.000000 |
| `cand3_head8_s0.05_shared1.15` | 136 | 0.154412 | 0.425173 | 0.335598 | 0.659124 | 0.891798 | 0.966409 | 0.664951 |

## Variant Grid

| Variant | Target hit@100 | dRecall | dMAP | dNDCG | dMRR | Top95 overlap | Selected target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cand1_head4_s0.05_shared1` | 0.036029 | 0.003681 | 0.000298 | 0.001334 | 0.000072 | 0.992337 | 0.299265 |
| `cand1_head4_s0.05_shared1.15` | 0.050368 | 0.004360 | 0.000440 | 0.002196 | 0.000459 | 0.986146 | 0.299265 |
| `cand1_head8_s0.05_shared1` | 0.044853 | 0.004458 | 0.001589 | 0.002005 | 0.000072 | 0.988700 | 0.299265 |
| `cand1_head8_s0.05_shared1.15` | 0.069853 | 0.005710 | 0.001352 | 0.002647 | 0.000408 | 0.981579 | 0.299265 |
| `cand3_head4_s0.05_shared1` | 0.051348 | 0.003031 | 0.000644 | 0.000415 | -0.000058 | 0.986842 | 0.664951 |
| `cand3_head4_s0.05_shared1.15` | 0.094118 | 0.011008 | 0.001064 | -0.000198 | -0.000359 | 0.975542 | 0.664951 |
| `cand3_head8_s0.05_shared1` | 0.104779 | 0.012923 | 0.002452 | 0.002590 | 0.001144 | 0.981347 | 0.664951 |
| `cand3_head8_s0.05_shared1.15` | 0.154412 | 0.016266 | 0.002483 | 0.001779 | 0.000292 | 0.966409 | 0.664951 |

## Decision

Candidate-aware expansion improves over baseline but remains below M674 deterministic rescue. Use it as a query-local teacher feature, not as a promoted scorer.
