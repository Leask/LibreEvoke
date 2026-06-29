# M506 PPLX Posting Adapter Gate

M506 tests whether the official PPLX dense surface can be converted
into an indexable posting surface without BM25 or qrels in training.

## Config

- Tasks: `FiQA2018`
- Teacher surface: `row_int8`
- Variants: `linear, mlp`
- Active dims: `128`
- Sketch dims: `128`
- Prefix: `128`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.51240 | 0.83324 | 0.60237 | 0.45608 | 0.99594 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.51134 | 0.83324 | 0.60225 | 0.45595 | 1.00000 | 1.00000 | 1.00000 |
| `m506_linear_candidates_structural_score` | 0.45710 | 0.73065 | 0.53870 | 0.39430 | 0.69008 | 0.71695 | 0.22157 |
| `m506_structural_compiler` | 0.33318 | 0.43508 | 0.43179 | 0.28358 | 0.31586 | 0.31719 | 0.22373 |
| `m506_linear_adapter` | 0.20127 | 0.58268 | 0.24133 | 0.16341 | 0.38250 | 0.71695 | 0.22157 |
| `m506_structural_candidates_linear_score` | 0.18576 | 0.41060 | 0.22045 | 0.14288 | 0.23445 | 0.31719 | 0.22373 |
| `m506_mlp_candidates_structural_score` | 0.09850 | 0.12240 | 0.13866 | 0.08561 | 0.09820 | 0.09844 | 0.13867 |
| `m506_mlp_adapter` | 0.00000 | 0.00391 | 0.00000 | 0.00004 | 0.00680 | 0.09844 | 0.13867 |
| `m506_structural_candidates_mlp_score` | 0.00000 | 0.01172 | 0.00000 | 0.00021 | 0.01172 | 0.31719 | 0.22373 |

## Dense-Function Geometry

| Task | Source | Score Pearson | Top100 Overlap | Pairwise |
| --- | --- | ---: | ---: | ---: |
| `FiQA2018` | `m506_linear_adapter` | 0.85901 | 0.43133 | 0.82228 |
| `FiQA2018` | `m506_mlp_adapter` | 0.31258 | 0.00508 | 0.61566 |
| `FiQA2018` | `m506_structural_compiler` | 0.98983 | 0.88023 | 0.95208 |

## Training

### `FiQA2018`
- `linear` groups `128`, docs/group `256`, device `cuda`
  - loss: `[1.561502, 0.487042, 0.242685, 0.215579]`
  - score: `[0.085522, 0.073068, 0.064268, 0.044269]`
  - listwise: `[1.998451, 0.576685, 0.258533, 0.239754]`
  - target: `[0.035373, 0.035169, 0.035056, 0.034944]`
  - balance: `[0.0, 0.0, 0.0, 0.0]`
- `mlp` groups `128`, docs/group `256`, device `cuda`
  - loss: `[130.34406, 48.513661, 20.887916, 12.795321]`
  - score: `[0.771407, 1.082138, 0.949154, 0.823636]`
  - listwise: `[173.114116, 63.737573, 27.018559, 16.337169]`
  - target: `[0.035292, 0.035452, 0.035236, 0.035401]`
  - balance: `[0.0, 1e-06, 1e-06, 1e-06]`
