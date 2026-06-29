# M506b Candidate-Support Head

M506b trains only candidate/support coordinates.  The scorer is the
fixed structural dense-tail scorer.

## Config

- Tasks: `FiQA2018`
- Teacher surface: `row_int8`
- Variants: `query_rotation_linear, query_rotation_residual`
- Active dims: `128`
- Prefix: `256`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.54560 | 0.86791 | 0.61188 | 0.48669 | 0.99656 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.54526 | 0.86791 | 0.61149 | 0.48628 | 1.00000 | 1.00000 | 1.00000 |
| `m506b_structural_compiler` | 0.40225 | 0.56852 | 0.49337 | 0.34260 | 0.53414 | 0.54453 | 0.38542 |
| `m506b_query_rotation_linear_support_structural_score` | 0.37265 | 0.48780 | 0.46035 | 0.31547 | 0.42398 | 0.42820 | 0.35089 |
| `m506b_query_rotation_residual_support_structural_score` | 0.37265 | 0.48780 | 0.46035 | 0.31547 | 0.42398 | 0.42820 | 0.35089 |

## Training

### `FiQA2018`
- `query_rotation_linear` groups `128`, docs/group `612`, device `cuda`
  - loss: `[3.214194, 2.799879, 2.442637, 2.188317, 2.031754, 1.949845, 1.902068, 1.875388]`
  - bce: `[2.13892, 1.713823, 1.338185, 1.063498, 0.887623, 0.792878, 0.736375, 0.704309]`
  - listwise: `[5.376367, 5.43027, 5.522229, 5.624044, 5.720594, 5.784769, 5.82839, 5.855318]`
  - anchor: `[1.8e-05, 0.000129, 0.000309, 0.000479, 0.000604, 0.000682, 0.000733, 0.000765]`
  - balance: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
- `query_rotation_residual` groups `128`, docs/group `612`, device `cuda`
  - loss: `[3.214194, 2.799879, 2.442637, 2.188317, 2.031754, 1.949845, 1.902068, 1.875388]`
  - bce: `[2.13892, 1.713823, 1.338185, 1.063498, 0.887623, 0.792878, 0.736375, 0.704309]`
  - listwise: `[5.376367, 5.43027, 5.522229, 5.624044, 5.720594, 5.784769, 5.82839, 5.855318]`
  - anchor: `[1.8e-05, 0.000129, 0.000309, 0.000479, 0.000604, 0.000682, 0.000733, 0.000765]`
  - balance: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
