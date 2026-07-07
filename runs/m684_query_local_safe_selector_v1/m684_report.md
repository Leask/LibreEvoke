# M684 Query-Local Safe Selector

M684 trains a non-oracle approximation to M683. It uses M681 train events for candidate selection and M683 rank-safe oracle rows only as train labels for a query gate.

## Gate Stats

- Train rows: `1098`
- Train AUC: `0.812999`
- Holdout rows: `244`
- Holdout AUC: `0.787937`
- Holdout precision: `0.500000`
- Holdout recall: `0.414634`

## Full Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.000000 |
| `m674` | 1342 | 0.870086 | 0.668196 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 1.000000 |
| `bm25_expansion_all` | 1342 | 0.866056 | 0.666991 | 0.736871 | 0.820334 | 0.946935 | 0.966703 | 1.000000 |
| `selector_expansion_all` | 1342 | 0.864243 | 0.668356 | 0.737270 | 0.821886 | 0.945995 | 0.955322 | 1.000000 |
| `selector_expansion_gate` | 1342 | 0.864916 | 0.667954 | 0.737210 | 0.820697 | 0.946916 | 0.993937 | 0.134873 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_expansion_all` | 0.001293 | -0.000865 | -0.000415 | -0.000545 | -0.000171 | 0.966703 | 1.000000 |
| `selector_expansion_all` | -0.000520 | 0.000500 | -0.000017 | 0.001007 | -0.001111 | 0.955322 | 1.000000 |
| `selector_expansion_gate` | 0.000153 | 0.000098 | -0.000077 | -0.000181 | -0.000190 | 0.993937 | 0.134873 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `bm25_expansion_all` | 244 | 0.849399 | 0.657752 | 0.726643 | 0.803864 | 0.935536 | 0.966048 | 1.000000 |
| `selector_expansion_all` | 244 | 0.848154 | 0.659570 | 0.727900 | 0.805746 | 0.937436 | 0.954530 | 1.000000 |
| `selector_expansion_gate` | 244 | 0.847303 | 0.660120 | 0.729045 | 0.808743 | 0.936607 | 0.992278 | 0.139344 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_expansion_all` | 0.001790 | -0.002282 | -0.001901 | -0.004799 | -0.000857 | 0.966048 | 1.000000 |
| `selector_expansion_all` | 0.000545 | -0.000464 | -0.000644 | -0.002917 | 0.001043 | 0.954530 | 1.000000 |
| `selector_expansion_gate` | -0.000306 | 0.000086 | 0.000501 | 0.000080 | 0.000215 | 0.992278 | 0.139344 |

## Decision

Do not promote M684. The query-local gate does not turn the M683 oracle into a positive holdout Recall/MAP result.
