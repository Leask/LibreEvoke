# M692 Recall-Bearing Atom Proposal

M692 turns M691 retrieval-teacher oracle rows into atom-level training targets, then evaluates the resulting proposals through the native shared15 path.

## M691 Target Density

### `rank_safe_accepted`

- Rows: `1342`
- Target rows: `108`
- Train target rows: `84`
- Holdout target rows: `24`
- Atom train rows: `70669`
- Positive atom rows: `397`
- Atom train AUC: `0.776302`
- Visible target atoms: `397` / `1010`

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
| `rank_safe_accepted:baseline` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.000000 |
| `rank_safe_accepted:m674` | 1342 | 0.870086 | 0.668196 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 1.000000 |
| `rank_safe_accepted:bm25_atom_reference_all` | 1342 | 0.864915 | 0.668311 | 0.737747 | 0.821066 | 0.947143 | 0.981716 | 1.000000 |
| `rank_safe_accepted:atom_delta_all` | 1342 | 0.864724 | 0.667932 | 0.737254 | 0.821529 | 0.946823 | 0.985928 | 1.000000 |
| `rank_safe_accepted:atom_delta_gate` | 1342 | 0.864795 | 0.667861 | 0.737245 | 0.820914 | 0.947079 | 0.999278 | 0.053651 |

| `rank_safe_recall:baseline` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.000000 |
| `rank_safe_recall:m674` | 1342 | 0.870086 | 0.668196 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 1342 | 0.864915 | 0.668311 | 0.737747 | 0.821066 | 0.947143 | 0.981716 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 1342 | 0.864921 | 0.667878 | 0.737438 | 0.821551 | 0.947039 | 0.985920 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 1342 | 0.864763 | 0.667855 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.002235 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_accepted:m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_accepted:bm25_atom_reference_all` | 0.000152 | 0.000455 | 0.000460 | 0.000188 | 0.000038 | 0.981716 | 1.000000 |
| `rank_safe_accepted:atom_delta_all` | -0.000039 | 0.000076 | -0.000032 | 0.000650 | -0.000283 | 0.985928 | 1.000000 |
| `rank_safe_accepted:atom_delta_gate` | 0.000032 | 0.000006 | -0.000042 | 0.000036 | -0.000027 | 0.999278 | 0.053651 |

| `rank_safe_recall:m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 0.000152 | 0.000455 | 0.000460 | 0.000188 | 0.000038 | 0.981716 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 0.000158 | 0.000022 | 0.000152 | 0.000673 | -0.000067 | 0.985920 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 0.000000 | -0.000001 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.002235 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_accepted:baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `rank_safe_accepted:m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `rank_safe_accepted:bm25_atom_reference_all` | 244 | 0.849627 | 0.660866 | 0.728951 | 0.806920 | 0.935272 | 0.981622 | 1.000000 |
| `rank_safe_accepted:atom_delta_all` | 244 | 0.848622 | 0.660003 | 0.728767 | 0.809169 | 0.936262 | 0.986626 | 1.000000 |
| `rank_safe_accepted:atom_delta_gate` | 244 | 0.847609 | 0.660058 | 0.728432 | 0.808663 | 0.936400 | 0.999094 | 0.053279 |

| `rank_safe_recall:baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `rank_safe_recall:m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 244 | 0.849627 | 0.660866 | 0.728951 | 0.806920 | 0.935272 | 0.981622 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 244 | 0.848673 | 0.660112 | 0.728805 | 0.808923 | 0.936294 | 0.986152 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank_safe_accepted:m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_accepted:bm25_atom_reference_all` | 0.002018 | 0.000832 | 0.000407 | -0.001743 | -0.001121 | 0.981622 | 1.000000 |
| `rank_safe_accepted:atom_delta_all` | 0.001013 | -0.000031 | 0.000223 | 0.000506 | -0.000131 | 0.986626 | 1.000000 |
| `rank_safe_accepted:atom_delta_gate` | 0.000000 | 0.000024 | -0.000112 | 0.000000 | 0.000007 | 0.999094 | 0.053279 |

| `rank_safe_recall:m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `rank_safe_recall:bm25_atom_reference_all` | 0.002018 | 0.000832 | 0.000407 | -0.001743 | -0.001121 | 0.981622 | 1.000000 |
| `rank_safe_recall:atom_delta_all` | 0.001064 | 0.000078 | 0.000261 | 0.000260 | -0.000098 | 0.986152 | 1.000000 |
| `rank_safe_recall:atom_delta_gate` | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 |

## Decisions

- `rank_safe_accepted`: Reject rank_safe_accepted: atom_delta_all violates top95 floor.
- `rank_safe_recall`: Reject rank_safe_recall: atom_delta_all violates top95 floor.

## Conclusion

M692 does not transfer M691 oracle gains into the current atom proposal model. The bottleneck is proposal-source/teacher coverage, so the next useful move is larger corpus-derived retrieval teacher generation, not more admission-gate tuning.
