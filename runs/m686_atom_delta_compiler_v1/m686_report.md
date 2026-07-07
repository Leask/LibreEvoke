# M686 Atom Delta Compiler

M686 changes the generated-posting target from selected-document atom copying to atom-level delta prediction. The teacher is reconstructed from M683 accepted oracle rows; inference uses only native proposal-pool atom votes.

## Atom Teacher Stats

- Training rows: `71449`
- Positive rows: `1177`
- Positive share: `0.016473`
- Train AUC: `0.734722`
- Visible target atoms: `1177` / `2714`

Top atom weights:

- `score_weight_sum`: `2.181770`
- `mean_abs_impact`: `-1.482392`
- `boundary_abs_impact`: `-0.820419`
- `boundary_atom`: `0.695244`
- `abs_vote_sum`: `-0.553323`
- `signed_vote_sum`: `-0.553323`
- `vote_count_log`: `-0.481110`
- `same_sign_vote_sum`: `-0.340827`
- `max_abs_impact`: `-0.190961`
- `max_source_count`: `-0.184522`

## Gate Stats

- Train rows: `1098`
- Train AUC: `0.788262`
- Holdout rows: `244`
- Holdout AUC: `0.805118`
- Holdout precision: `0.441176`
- Holdout recall: `0.365854`

## Full Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.000000 |
| `m674` | 1342 | 0.870086 | 0.668196 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 1342 | 0.864915 | 0.668311 | 0.737747 | 0.821066 | 0.947143 | 0.981716 | 1.000000 |
| `atom_delta_all` | 1342 | 0.864789 | 0.667941 | 0.737419 | 0.821395 | 0.947017 | 0.982210 | 1.000000 |
| `atom_delta_gate` | 1342 | 0.864885 | 0.667898 | 0.737124 | 0.820834 | 0.946747 | 0.997059 | 0.141580 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.000152 | 0.000455 | 0.000460 | 0.000188 | 0.000038 | 0.981716 | 1.000000 |
| `atom_delta_all` | 0.000026 | 0.000085 | 0.000133 | 0.000516 | -0.000089 | 0.982210 | 1.000000 |
| `atom_delta_gate` | 0.000122 | 0.000042 | -0.000162 | -0.000045 | -0.000359 | 0.997059 | 0.141580 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 244 | 0.849627 | 0.660866 | 0.728951 | 0.806920 | 0.935272 | 0.981622 | 1.000000 |
| `atom_delta_all` | 244 | 0.848565 | 0.659946 | 0.728615 | 0.808584 | 0.938391 | 0.981967 | 1.000000 |
| `atom_delta_gate` | 244 | 0.847609 | 0.660274 | 0.728597 | 0.808663 | 0.936211 | 0.997196 | 0.139344 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.002018 | 0.000832 | 0.000407 | -0.001743 | -0.001121 | 0.981622 | 1.000000 |
| `atom_delta_all` | 0.000956 | -0.000088 | 0.000071 | -0.000079 | 0.001998 | 0.981967 | 1.000000 |
| `atom_delta_gate` | 0.000000 | 0.000240 | 0.000053 | 0.000000 | -0.000182 | 0.997196 | 0.139344 |

## Decision

Reject M686: holdout candidate upper bound drops.
