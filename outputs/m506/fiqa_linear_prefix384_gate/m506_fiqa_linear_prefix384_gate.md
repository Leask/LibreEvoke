# M506 PPLX Posting Adapter Gate

M506 tests whether the official PPLX dense surface can be converted
into an indexable posting surface without BM25 or qrels in training.

## Config

- Tasks: `FiQA2018`
- Teacher surface: `row_int8`
- Variants: `linear`
- Active dims: `128`
- Sketch dims: `128`
- Prefix: `384`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.51240 | 0.83324 | 0.60237 | 0.45608 | 0.99594 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.51134 | 0.83324 | 0.60225 | 0.45595 | 1.00000 | 1.00000 | 1.00000 |
| `m506_linear_candidates_structural_score` | 0.48943 | 0.81722 | 0.57583 | 0.42742 | 0.86180 | 0.96234 | 0.48823 |
| `m506_structural_compiler` | 0.43457 | 0.67842 | 0.52711 | 0.37314 | 0.66359 | 0.68836 | 0.51255 |
| `m506_linear_adapter` | 0.20958 | 0.63524 | 0.23951 | 0.17646 | 0.42773 | 0.96234 | 0.48823 |
| `m506_structural_candidates_linear_score` | 0.20644 | 0.54073 | 0.24033 | 0.16115 | 0.37359 | 0.68836 | 0.51255 |

## Dense-Function Geometry

| Task | Source | Score Pearson | Top100 Overlap | Pairwise |
| --- | --- | ---: | ---: | ---: |
| `FiQA2018` | `m506_linear_adapter` | 0.85901 | 0.43133 | 0.82228 |
| `FiQA2018` | `m506_structural_compiler` | 0.98983 | 0.88023 | 0.95208 |

## Training

### `FiQA2018`
- `linear` groups `128`, docs/group `256`, device `cuda`
  - loss: `[1.561502, 0.487042, 0.242685, 0.215579]`
  - score: `[0.085522, 0.073068, 0.064268, 0.044269]`
  - listwise: `[1.998451, 0.576685, 0.258533, 0.239754]`
  - target: `[0.035373, 0.035169, 0.035056, 0.034944]`
  - balance: `[0.0, 0.0, 0.0, 0.0]`
