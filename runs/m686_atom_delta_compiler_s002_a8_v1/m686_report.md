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
| `bm25_atom_reference_all` | 1342 | 0.864919 | 0.667827 | 0.737043 | 0.820821 | 0.946987 | 0.994588 | 1.000000 |
| `atom_delta_all` | 1342 | 0.865065 | 0.667778 | 0.737148 | 0.820902 | 0.946941 | 0.993678 | 1.000000 |
| `atom_delta_gate` | 1342 | 0.864946 | 0.667872 | 0.737209 | 0.820860 | 0.947132 | 0.998918 | 0.141580 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.000156 | -0.000029 | -0.000243 | -0.000057 | -0.000119 | 0.994588 | 1.000000 |
| `atom_delta_all` | 0.000302 | -0.000078 | -0.000138 | 0.000024 | -0.000164 | 0.993678 | 1.000000 |
| `atom_delta_gate` | 0.000183 | 0.000016 | -0.000078 | -0.000018 | 0.000026 | 0.998918 | 0.141580 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 244 | 0.847609 | 0.659811 | 0.728283 | 0.808515 | 0.936177 | 0.994564 | 1.000000 |
| `atom_delta_all` | 244 | 0.848565 | 0.659674 | 0.728208 | 0.808526 | 0.936314 | 0.993356 | 1.000000 |
| `atom_delta_gate` | 244 | 0.848429 | 0.660159 | 0.728498 | 0.808663 | 0.936428 | 0.998921 | 0.139344 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_atom_reference_all` | 0.000000 | -0.000223 | -0.000261 | -0.000147 | -0.000216 | 0.994564 | 1.000000 |
| `atom_delta_all` | 0.000956 | -0.000360 | -0.000336 | -0.000137 | -0.000079 | 0.993356 | 1.000000 |
| `atom_delta_gate` | 0.000820 | 0.000125 | -0.000046 | 0.000000 | 0.000035 | 0.998921 | 0.139344 |

## Decision

M686 produces a non-oracle positive atom-level delta compiler. Promote to broader validation and compare against M674.
