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
| `bm25_atom_reference_all` | 1342 | 0.865146 | 0.667971 | 0.737195 | 0.821011 | 0.947136 | 0.992211 | 1.000000 |
| `atom_delta_all` | 1342 | 0.864928 | 0.667832 | 0.737544 | 0.821100 | 0.946888 | 0.991082 | 1.000000 |
| `atom_delta_gate` | 1342 | 0.865000 | 0.667896 | 0.737266 | 0.820831 | 0.947097 | 0.998478 | 0.141580 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.000383 | 0.000115 | -0.000091 | 0.000132 | 0.000030 | 0.992211 | 1.000000 |
| `atom_delta_all` | 0.000165 | -0.000024 | 0.000258 | 0.000221 | -0.000218 | 0.991082 | 1.000000 |
| `atom_delta_gate` | 0.000237 | 0.000040 | -0.000021 | -0.000047 | -0.000009 | 0.998478 | 0.141580 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 244 | 0.848429 | 0.659881 | 0.728318 | 0.808515 | 0.936182 | 0.992192 | 1.000000 |
| `atom_delta_all` | 244 | 0.847859 | 0.659902 | 0.728613 | 0.808731 | 0.936290 | 0.990940 | 1.000000 |
| `atom_delta_gate` | 244 | 0.848543 | 0.660276 | 0.728568 | 0.808663 | 0.936350 | 0.998533 | 0.139344 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.000820 | -0.000153 | -0.000226 | -0.000147 | -0.000211 | 0.992192 | 1.000000 |
| `atom_delta_all` | 0.000250 | -0.000132 | 0.000069 | 0.000068 | -0.000103 | 0.990940 | 1.000000 |
| `atom_delta_gate` | 0.000934 | 0.000242 | 0.000024 | 0.000000 | -0.000043 | 0.998533 | 0.139344 |

## Decision

Reject M686: holdout candidate upper bound drops.
