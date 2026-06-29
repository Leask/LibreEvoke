# M506 PPLX Posting Adapter Gate

M506 tests whether the official PPLX dense surface can be converted
into an indexable posting surface without BM25 or qrels in training.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Teacher surface: `row_int8`
- Variants: `linear`
- Active dims: `128`
- Sketch dims: `128`
- Prefix: `256`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.49913 | 0.62561 | 0.58859 | 0.28129 | 0.99693 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.49871 | 0.62557 | 0.58647 | 0.28062 | 1.00000 | 1.00000 | 1.00000 |
| `m506_linear_candidates_structural_score` | 0.45643 | 0.59873 | 0.54919 | 0.24708 | 0.71888 | 0.78130 | 0.52382 |
| `m506_structural_compiler` | 0.42366 | 0.53810 | 0.50231 | 0.22544 | 0.62315 | 0.66192 | 0.55517 |
| `m506_structural_candidates_linear_score` | 0.14025 | 0.42388 | 0.20051 | 0.06399 | 0.30118 | 0.66192 | 0.55517 |
| `m506_linear_adapter` | 0.12841 | 0.45090 | 0.15840 | 0.06256 | 0.31444 | 0.78130 | 0.52382 |

## Dense-Function Geometry

| Task | Source | Score Pearson | Top100 Overlap | Pairwise |
| --- | --- | ---: | ---: | ---: |
| `ArguAna` | `m506_linear_adapter` | 0.76061 | 0.40844 | 0.77135 |
| `ArguAna` | `m506_structural_compiler` | 0.99002 | 0.92672 | 0.95129 |
| `FiQA2018` | `m506_linear_adapter` | 0.84565 | 0.36891 | 0.81405 |
| `FiQA2018` | `m506_structural_compiler` | 0.99005 | 0.88781 | 0.95132 |
| `SCIDOCS` | `m506_linear_adapter` | 0.79197 | 0.37672 | 0.78606 |
| `SCIDOCS` | `m506_structural_compiler` | 0.97989 | 0.87281 | 0.93068 |
| `TRECCOVID` | `m506_linear_adapter` | 0.90969 | 0.17240 | 0.87217 |
| `TRECCOVID` | `m506_structural_compiler` | 0.99348 | 0.84640 | 0.96486 |

## Training

### `ArguAna`
- `linear` groups `96`, docs/group `256`, device `cuda`
  - loss: `[2.77188, 0.713606, 0.133919]`
  - score: `[0.153588, 0.131506, 0.103383]`
  - listwise: `[3.553395, 0.8282, 0.079667]`
  - target: `[0.035007, 0.034884, 0.034849]`
  - balance: `[0.0, 0.0, 0.0]`

### `FiQA2018`
- `linear` groups `96`, docs/group `256`, device `cuda`
  - loss: `[1.660348, 0.549083, 0.236564]`
  - score: `[0.068806, 0.073352, 0.068562]`
  - listwise: `[2.144748, 0.659195, 0.246668]`
  - target: `[0.03531, 0.035039, 0.03499]`
  - balance: `[0.0, 0.0, 0.0]`

### `SCIDOCS`
- `linear` groups `96`, docs/group `256`, device `cuda`
  - loss: `[1.709713, 0.610394, 0.237441]`
  - score: `[0.097032, 0.102724, 0.093462]`
  - listwise: `[2.18607, 0.715464, 0.226248]`
  - target: `[0.03545, 0.035127, 0.035021]`
  - balance: `[0.0, 0.0, 0.0]`

### `TRECCOVID`
- `linear` groups `25`, docs/group `256`, device `cuda`
  - loss: `[0.925431, 0.292882, 0.147248]`
  - score: `[0.086794, 0.029768, 0.029994]`
  - listwise: `[1.149367, 0.355381, 0.161002]`
  - target: `[0.034949, 0.034984, 0.035002]`
  - balance: `[0.0, 0.0, 0.0]`
