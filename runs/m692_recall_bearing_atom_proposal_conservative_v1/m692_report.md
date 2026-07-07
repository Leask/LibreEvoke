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
| `rank_safe_recall:bm25_atom_reference_all` | 1342 | 0.864283 | 0.667658 | 0.737055 | 0.820349 | 0.947225 | 0.990501 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 1342 | 0.864798 | 0.667851 | 0.737135 | 0.820827 | 0.946958 | 0.995184 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.002235 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_recall:m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | -0.000480 | -0.000198 | -0.000231 | -0.000529 | 0.000119 | 0.990501 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 0.000035 | -0.000005 | -0.000151 | -0.000052 | -0.000148 | 0.995184 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 0.000000 | 0.000001 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.002235 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_recall:baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `rank_safe_recall:m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 244 | 0.846847 | 0.659648 | 0.727873 | 0.806603 | 0.936538 | 0.990768 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 244 | 0.847746 | 0.660277 | 0.728642 | 0.808526 | 0.936112 | 0.994780 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_recall:m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | -0.000762 | -0.000386 | -0.000671 | -0.002060 | 0.000145 | 0.990768 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 0.000137 | 0.000243 | 0.000098 | -0.000137 | -0.000281 | 0.994780 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 |

## Decisions

- `rank_safe_recall`: Reject rank_safe_recall: atom_delta_all violates top95 floor.

## Conclusion

M692 does not transfer M691 oracle gains into the current atom proposal model. The bottleneck is proposal-source/teacher coverage, so the next useful move is larger corpus-derived retrieval teacher generation, not more admission-gate tuning.
