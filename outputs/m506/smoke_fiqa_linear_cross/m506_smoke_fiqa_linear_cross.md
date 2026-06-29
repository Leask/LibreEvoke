# M506 PPLX Posting Adapter Gate

M506 tests whether the official PPLX dense surface can be converted
into an indexable posting surface without BM25 or qrels in training.

## Config

- Tasks: `FiQA2018`
- Teacher surface: `row_int8`
- Variants: `linear`
- Active dims: `128`
- Sketch dims: `128`
- Prefix: `128`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher_row_int8_dense` | 0.47040 | 0.80960 | 0.58452 | 0.42028 | 1.00000 | 1.00000 | 1.00000 |
| `exact_materialized_dense` | 0.47032 | 0.80960 | 0.58457 | 0.42021 | 0.99609 | 1.00000 | 1.00000 |
| `m506_linear_candidates_structural_score` | 0.39842 | 0.68557 | 0.52686 | 0.33869 | 0.66984 | 0.69484 | 0.22812 |
| `m506_structural_compiler` | 0.28474 | 0.39658 | 0.37658 | 0.23218 | 0.30469 | 0.30547 | 0.22357 |
| `m506_structural_candidates_linear_score` | 0.12570 | 0.33899 | 0.16957 | 0.09965 | 0.21484 | 0.30547 | 0.22357 |
| `m506_linear_adapter` | 0.11728 | 0.54356 | 0.14733 | 0.08726 | 0.31422 | 0.69484 | 0.22812 |

## Dense-Function Geometry

| Task | Source | Score Pearson | Top100 Overlap | Pairwise |
| --- | --- | ---: | ---: | ---: |
| `FiQA2018` | `m506_linear_adapter` | 0.83977 | 0.34641 | 0.81033 |
| `FiQA2018` | `m506_structural_compiler` | 0.99005 | 0.88781 | 0.95132 |

## Training

### `FiQA2018`
- `linear` groups `64`, docs/group `128`, device `cuda`
  - loss: `[1.345436, 0.44154]`
  - score: `[0.042105, 0.052154]`
  - listwise: `[1.747967, 0.534115]`
  - target: `[0.035464, 0.035269]`
  - balance: `[0.0, 0.0]`
