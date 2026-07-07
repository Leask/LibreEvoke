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
| `bm25_atom_reference_all` | 1342 | 0.864935 | 0.667859 | 0.737103 | 0.820901 | 0.947100 | 0.994643 | 1.000000 |
| `atom_delta_all` | 1342 | 0.865058 | 0.667821 | 0.737552 | 0.821070 | 0.946863 | 0.993396 | 1.000000 |
| `atom_delta_gate` | 1342 | 0.864963 | 0.667850 | 0.737293 | 0.820901 | 0.947054 | 0.998863 | 0.141580 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.000172 | 0.000003 | -0.000183 | 0.000023 | -0.000006 | 0.994643 | 1.000000 |
| `atom_delta_all` | 0.000295 | -0.000035 | 0.000266 | 0.000191 | -0.000243 | 0.993396 | 1.000000 |
| `atom_delta_gate` | 0.000200 | -0.000006 | 0.000007 | 0.000022 | -0.000051 | 0.998863 | 0.141580 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 244 | 0.847609 | 0.659829 | 0.728266 | 0.808652 | 0.936488 | 0.994694 | 1.000000 |
| `atom_delta_all` | 244 | 0.848543 | 0.659810 | 0.728224 | 0.808515 | 0.935997 | 0.993141 | 1.000000 |
| `atom_delta_gate` | 244 | 0.848543 | 0.660081 | 0.728434 | 0.808663 | 0.936242 | 0.998921 | 0.139344 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.000000 | -0.000205 | -0.000278 | -0.000011 | 0.000095 | 0.994694 | 1.000000 |
| `atom_delta_all` | 0.000934 | -0.000224 | -0.000320 | -0.000147 | -0.000396 | 0.993141 | 1.000000 |
| `atom_delta_gate` | 0.000934 | 0.000047 | -0.000111 | 0.000000 | -0.000150 | 0.998921 | 0.139344 |

## Decision

Reject M686: holdout candidate upper bound drops.
