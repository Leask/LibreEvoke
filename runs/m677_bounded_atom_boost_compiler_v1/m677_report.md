# M677 Bounded Atom Boost Compiler

M677 trains global atom boost and atom-expansion rules from M675 events, then evaluates held-out event queries through the native DB scorer. The model sees only query atoms at inference time.

## Held-Out Summary

| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 27 | 0.000000 | 0.320970 | 0.284515 | 0.686215 | 0.854701 | 1.000000 |
| `m674` | 27 | 1.000000 | 0.385546 | 0.288034 | 0.686215 | 0.854701 | 1.000000 |
| `m677_model` | 27 | 0.000000 | 0.321962 | 0.284542 | 0.687308 | 0.854701 | 0.990253 |

## Strength Sweep

| Strength | Target hit@100 | dRecall | dMAP | dNDCG | dMRR | Top95 overlap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.050 | 0.000000 | 0.000992 | 0.000026 | 0.001093 | 0.000000 | 0.990253 |
| 0.100 | 0.000000 | -0.000652 | -0.000500 | 0.005020 | 0.000000 | 0.984405 |
| 0.150 | 0.000000 | -0.001271 | -0.000660 | 0.005159 | 0.000000 | 0.978168 |

## Decision

The learned model improves over baseline but remains below M674 deterministic rescue on Recall.  Keep it as a weak positive signal for compiler training, not as the next promoted scorer.
