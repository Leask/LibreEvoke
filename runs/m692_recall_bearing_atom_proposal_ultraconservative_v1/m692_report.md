# M692 Recall-Bearing Atom Proposal

M692 turns M691 retrieval-teacher oracle rows into atom-level training targets, then evaluates the resulting proposals through the native shared15 path.

## M691 Target Density

### `rank_safe_recall`

- Rows: `1342`
- Target rows: `29`
- Train target rows: `24`
- Holdout target rows: `5`
- Atom train rows: `70420`
- Positive atom rows: `148`
- Atom train AUC: `0.807309`
- Visible target atoms: `148` / `381`

## Full Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_recall:baseline` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.000000 |
| `rank_safe_recall:m674` | 1342 | 0.870086 | 0.668196 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 1342 | 0.864612 | 0.667746 | 0.737200 | 0.820511 | 0.947011 | 0.994792 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 1342 | 0.864576 | 0.667834 | 0.737404 | 0.820818 | 0.946924 | 0.998133 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 1342 | 0.864763 | 0.667855 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.002235 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_recall:m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | -0.000151 | -0.000110 | -0.000087 | -0.000367 | -0.000094 | 0.994792 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | -0.000187 | -0.000022 | 0.000118 | -0.000060 | -0.000181 | 0.998133 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 0.000000 | -0.000001 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.002235 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_recall:baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `rank_safe_recall:m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 244 | 0.847696 | 0.659707 | 0.728022 | 0.806614 | 0.936431 | 0.994694 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 244 | 0.846789 | 0.660085 | 0.728553 | 0.808526 | 0.936393 | 0.998059 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_recall:m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 0.000087 | -0.000327 | -0.000522 | -0.002049 | 0.000038 | 0.994694 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | -0.000820 | 0.000051 | 0.000009 | -0.000137 | 0.000000 | 0.998059 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 |

## Decisions

- `rank_safe_recall`: Reject rank_safe_recall: M691 oracle rows are not yet learnable by the current native atom proposal model.

## Conclusion

M692 does not transfer M691 oracle gains into the current atom proposal model. The bottleneck is proposal-source/teacher coverage, so the next useful move is larger corpus-derived retrieval teacher generation, not more admission-gate tuning.
