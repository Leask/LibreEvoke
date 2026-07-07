# M682 Balanced Generated-Posting Compiler

M682 trains a conservative global query-side atom boost/expansion compiler from the M681 broader teacher, then evaluates through native full shared15 and holdout-query gates.

## Best Strength

- Strength: `0.02`

## Full Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | Candidate UB | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 |
| `m674` | 1342 | 0.870086 | 0.668196 | 0.737286 | 0.820878 | 0.947106 | 1.000000 |
| `m682_model` | 1342 | 0.864916 | 0.668036 | 0.737327 | 0.821283 | 0.946917 | 0.991144 |

## Holdout Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | Candidate UB | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 61 | 0.444886 | 0.262160 | 0.464682 | 0.706666 | 0.800021 | 1.000000 |
| `m674` | 61 | 0.460304 | 0.263087 | 0.464682 | 0.706666 | 0.800021 | 1.000000 |
| `m682_model` | 61 | 0.446004 | 0.262496 | 0.464640 | 0.706666 | 0.798312 | 0.987748 |

## Strength Sweep

| Strength | Surface | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0100 | `full` | 0.000125 | 0.000219 | 0.000109 | 0.000542 | -0.000205 | 0.992062 |
| 0.0100 | `holdout` | 0.001119 | 0.000364 | -0.000533 | 0.000000 | -0.001738 | 0.989129 |
| 0.0200 | `full` | 0.000153 | 0.000180 | 0.000040 | 0.000405 | -0.000188 | 0.991144 |
| 0.0200 | `holdout` | 0.001119 | 0.000336 | -0.000042 | 0.000000 | -0.001709 | 0.987748 |
| 0.0400 | `full` | -0.000032 | 0.000592 | 0.000300 | 0.000830 | -0.000187 | 0.988807 |
| 0.0400 | `holdout` | -0.002616 | 0.000141 | 0.000713 | 0.000228 | -0.001444 | 0.986885 |

## Decision

Do not promote M682: candidate upper bound drops. Add an explicit CUB/head floor before scaling this route.
