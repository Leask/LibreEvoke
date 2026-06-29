# M506b Candidate-Support Head

M506b trains only candidate/support coordinates.  The scorer is the
fixed structural dense-tail scorer.

## Config

- Tasks: `FiQA2018`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Active dims: `128`
- Prefix: `384`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.54560 | 0.86791 | 0.61188 | 0.48669 | 0.99656 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.54526 | 0.86791 | 0.61149 | 0.48628 | 1.00000 | 1.00000 | 1.00000 |
| `m506b_rotation_residual_support_structural_score` | 0.52483 | 0.83765 | 0.58680 | 0.46154 | 0.82984 | 0.91023 | 0.49673 |
| `m506b_structural_compiler` | 0.44734 | 0.67629 | 0.52313 | 0.38356 | 0.67508 | 0.70148 | 0.51112 |

## Training

### `FiQA2018`
- `rotation_residual` groups `128`, docs/group `612`, device `cuda`
  - loss: `[3.239998, 2.861291, 2.609418, 2.426135, 2.28524, 2.175304, 2.098665, 2.037835]`
  - bce: `[2.131312, 1.699704, 1.389579, 1.17322, 1.024285, 0.917087, 0.849823, 0.78699]`
  - score: `[0.028392, 0.062349, 0.115658, 0.152961, 0.164983, 0.165767, 0.158514, 0.163383]`
  - listwise: `[5.436946, 5.574056, 5.665369, 5.690849, 5.685965, 5.66933, 5.649649, 5.641407]`
  - anchor: `[0.000137, 0.0007, 0.001081, 0.001229, 0.00128, 0.001298, 0.001316, 0.001332]`
  - balance: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
