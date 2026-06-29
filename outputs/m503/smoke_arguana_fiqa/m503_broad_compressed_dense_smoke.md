# M503 Broad Compressed Dense Validation

M503 validates compressed dense surfaces on materialized retrieval
tasks. BM25 is intentionally excluded; this is a dense-preservation
gate.

## Config

- Tasks: `ArguAna, FiQA2018`
- Sources: `exact_dense, dense_fp16_output, row_int8, row_int4`
- Device: `cuda`
- TopK: `1000`

## Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `exact_dense` | 0.48702 | 0.39119 | 0.91674 | 0.46323 | 1.00000 |
| `dense_fp16_output` | 0.48702 | 0.39119 | 0.91674 | 0.46323 | 1.00000 |
| `row_int4` | 0.48689 | 0.39106 | 0.91868 | 0.46210 | 0.95511 |
| `row_int8` | 0.48683 | 0.39125 | 0.91674 | 0.46326 | 0.99689 |

## Per Task

| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `row_int8` | 0.45613 | 0.32368 | 1.00000 | 0.32284 | 0.99711 |
| `ArguAna` | `exact_dense` | 0.45597 | 0.32349 | 1.00000 | 0.32265 | 1.00000 |
| `ArguAna` | `dense_fp16_output` | 0.45597 | 0.32349 | 1.00000 | 0.32265 | 1.00000 |
| `ArguAna` | `row_int4` | 0.45563 | 0.32364 | 0.99929 | 0.32264 | 0.95949 |
| `FiQA2018` | `row_int4` | 0.51816 | 0.45848 | 0.83806 | 0.60156 | 0.95073 |
| `FiQA2018` | `exact_dense` | 0.51808 | 0.45890 | 0.83347 | 0.60381 | 1.00000 |
| `FiQA2018` | `dense_fp16_output` | 0.51808 | 0.45890 | 0.83347 | 0.60381 | 1.00000 |
| `FiQA2018` | `row_int8` | 0.51753 | 0.45881 | 0.83347 | 0.60369 | 0.99667 |
