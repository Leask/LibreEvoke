# M506b Candidate-Support Head

M506b trains only candidate/support coordinates.  The scorer is the
fixed structural dense-tail scorer.

## Config

- Tasks: `FiQA2018`
- Teacher surface: `row_int8`
- Variants: `rotation_linear, rotation_residual`
- Active dims: `128`
- Prefix: `256`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.54560 | 0.86791 | 0.61188 | 0.48669 | 0.99656 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.54526 | 0.86791 | 0.61149 | 0.48628 | 1.00000 | 1.00000 | 1.00000 |
| `m506b_rotation_linear_support_structural_score` | 0.48926 | 0.73323 | 0.56450 | 0.42954 | 0.72672 | 0.76219 | 0.39114 |
| `m506b_rotation_residual_support_structural_score` | 0.48748 | 0.73596 | 0.56060 | 0.42842 | 0.72758 | 0.76398 | 0.39091 |
| `m506b_structural_compiler` | 0.40225 | 0.56852 | 0.49337 | 0.34260 | 0.53414 | 0.54453 | 0.38542 |

## Training

### `FiQA2018`
- `rotation_linear` groups `128`, docs/group `612`, device `cuda`
  - loss: `[3.228281, 2.982729, 2.809952, 2.630152, 2.467606, 2.331525]`
  - bce: `[2.153724, 1.898866, 1.709293, 1.512645, 1.334874, 1.187513]`
  - listwise: `[5.372775, 5.419262, 5.503167, 5.587349, 5.663429, 5.719791]`
  - anchor: `[2.7e-05, 0.000211, 0.000514, 0.000752, 0.000933, 0.001065]`
  - balance: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
- `rotation_residual` groups `128`, docs/group `612`, device `cuda`
  - loss: `[3.228281, 2.982721, 2.810158, 2.630151, 2.46758, 2.331342]`
  - bce: `[2.153725, 1.898861, 1.709492, 1.512686, 1.334829, 1.187305]`
  - listwise: `[5.372773, 5.419251, 5.503204, 5.587137, 5.663521, 5.71992]`
  - anchor: `[2.7e-05, 0.000211, 0.000514, 0.000752, 0.000933, 0.001065]`
  - balance: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
