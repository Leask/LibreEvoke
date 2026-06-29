# M506b Candidate-Support Head

M506b trains only candidate/support coordinates.  The scorer is the
fixed structural dense-tail scorer.

## Config

- Tasks: `TRECCOVID`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Active dims: `128`
- Prefix: `512`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher_row_int8_dense` | 0.78947 | 0.14829 | 0.91333 | 0.11243 | 1.00000 | 1.00000 | 1.00000 |
| `exact_materialized_dense` | 0.78767 | 0.14818 | 0.91333 | 0.11233 | 0.99680 | 1.00000 | 1.00000 |
| `m506b_rotation_residual_support_structural_score` | 0.77018 | 0.11706 | 0.86333 | 0.08573 | 0.54800 | 0.56240 | 0.27949 |
| `m506b_structural_compiler` | 0.70348 | 0.08935 | 0.88667 | 0.06089 | 0.34240 | 0.34760 | 0.29093 |

## Training

### `TRECCOVID`
- `rotation_residual` groups `25`, docs/group `612`, device `cuda`
  - loss: `[4.159733, 3.654246, 3.378538, 3.325999, 3.000822, 2.88673]`
  - bce: `[3.072958, 2.563122, 2.266774, 2.178731, 1.773503, 1.63008]`
  - score: `[0.021154, 0.019891, 0.038984, 0.062926, 0.151957, 0.170392]`
  - listwise: `[5.354543, 5.381003, 5.412563, 5.500252, 5.566619, 5.644116]`
  - anchor: `[3.2e-05, 0.000262, 0.000676, 0.001147, 0.001421, 0.001661]`
  - balance: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
