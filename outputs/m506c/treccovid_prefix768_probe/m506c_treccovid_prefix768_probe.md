# M506b Candidate-Support Head

M506b trains only candidate/support coordinates.  The scorer is the
fixed structural dense-tail scorer.

## Config

- Tasks: `TRECCOVID`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Active dims: `128`
- Prefix: `768`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher_row_int8_dense` | 0.78947 | 0.14829 | 0.91333 | 0.11243 | 1.00000 | 1.00000 | 1.00000 |
| `exact_materialized_dense` | 0.78767 | 0.14818 | 0.91333 | 0.11233 | 0.99680 | 1.00000 | 1.00000 |
| `m506b_rotation_residual_support_structural_score` | 0.78104 | 0.12597 | 0.89000 | 0.09583 | 0.66200 | 0.69480 | 0.37707 |
| `m506b_structural_compiler` | 0.71489 | 0.10616 | 0.85000 | 0.07368 | 0.47320 | 0.48360 | 0.39711 |

## Training

### `TRECCOVID`
- `rotation_residual` groups `25`, docs/group `612`, device `cuda`
  - loss: `[4.223294, 3.708295, 3.418366, 3.346513, 3.025637, 2.903464]`
  - bce: `[3.12605, 2.607875, 2.292533, 2.187875, 1.787278, 1.642155]`
  - score: `[0.020403, 0.019587, 0.042537, 0.065465, 0.154477, 0.166369]`
  - listwise: `[5.409708, 5.428624, 5.46958, 5.54758, 5.612362, 5.682494]`
  - anchor: `[3.2e-05, 0.000267, 0.00068, 0.001153, 0.001429, 0.001668]`
  - balance: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
