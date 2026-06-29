# M503 Broad Compressed Dense Validation

M503 validates compressed dense surfaces on materialized retrieval
tasks. BM25 is intentionally excluded; this is a dense-preservation
gate.

## Config

- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`
- Sources: `exact_dense, dense_fp16_output, row_int8, row_int4`
- Device: `cuda`
- TopK: `1000`

## Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `row_int4` | 0.57364 | 0.43548 | 0.74780 | 0.65187 | 0.94834 |
| `row_int8` | 0.57270 | 0.43543 | 0.74799 | 0.65188 | 0.99664 |
| `exact_dense` | 0.57268 | 0.43538 | 0.74805 | 0.65183 | 1.00000 |
| `dense_fp16_output` | 0.57268 | 0.43538 | 0.74805 | 0.65183 | 1.00000 |

## Per Task

| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `row_int8` | 0.45613 | 0.32368 | 1.00000 | 0.32284 | 0.99711 |
| `ArguAna` | `exact_dense` | 0.45597 | 0.32349 | 1.00000 | 0.32265 | 1.00000 |
| `ArguAna` | `dense_fp16_output` | 0.45597 | 0.32349 | 1.00000 | 0.32265 | 1.00000 |
| `ArguAna` | `row_int4` | 0.45563 | 0.32364 | 0.99929 | 0.32264 | 0.95949 |
| `CQADupstackGamingRetrieval` | `row_int8` | 0.62550 | 0.57828 | 0.89795 | 0.60821 | 0.99570 |
| `CQADupstackGamingRetrieval` | `exact_dense` | 0.62515 | 0.57792 | 0.89733 | 0.60778 | 1.00000 |
| `CQADupstackGamingRetrieval` | `dense_fp16_output` | 0.62515 | 0.57792 | 0.89733 | 0.60778 | 1.00000 |
| `CQADupstackGamingRetrieval` | `row_int4` | 0.62514 | 0.57906 | 0.89778 | 0.60971 | 0.93505 |
| `CQADupstackUnixRetrieval` | `row_int8` | 0.47809 | 0.43584 | 0.82780 | 0.46617 | 0.99639 |
| `CQADupstackUnixRetrieval` | `exact_dense` | 0.47787 | 0.43520 | 0.82772 | 0.46553 | 1.00000 |
| `CQADupstackUnixRetrieval` | `dense_fp16_output` | 0.47787 | 0.43520 | 0.82772 | 0.46553 | 1.00000 |
| `CQADupstackUnixRetrieval` | `row_int4` | 0.47714 | 0.43418 | 0.82445 | 0.46427 | 0.94676 |
| `ClimateFEVERHardNegatives` | `row_int4` | 0.38717 | 0.30889 | 0.70967 | 0.51335 | 0.94571 |
| `ClimateFEVERHardNegatives` | `exact_dense` | 0.38527 | 0.30617 | 0.71310 | 0.50954 | 1.00000 |
| `ClimateFEVERHardNegatives` | `dense_fp16_output` | 0.38527 | 0.30617 | 0.71310 | 0.50954 | 1.00000 |
| `ClimateFEVERHardNegatives` | `row_int8` | 0.38505 | 0.30621 | 0.71235 | 0.50971 | 0.99668 |
| `FEVERHardNegatives` | `row_int8` | 0.91030 | 0.88163 | 0.98497 | 0.91903 | 0.99670 |
| `FEVERHardNegatives` | `exact_dense` | 0.91027 | 0.88159 | 0.98497 | 0.91900 | 1.00000 |
| `FEVERHardNegatives` | `dense_fp16_output` | 0.91027 | 0.88159 | 0.98497 | 0.91900 | 1.00000 |
| `FEVERHardNegatives` | `row_int4` | 0.90956 | 0.88083 | 0.98464 | 0.91844 | 0.95250 |
| `FiQA2018` | `row_int4` | 0.51816 | 0.45848 | 0.83806 | 0.60156 | 0.95073 |
| `FiQA2018` | `exact_dense` | 0.51808 | 0.45890 | 0.83347 | 0.60381 | 1.00000 |
| `FiQA2018` | `dense_fp16_output` | 0.51808 | 0.45890 | 0.83347 | 0.60381 | 1.00000 |
| `FiQA2018` | `row_int8` | 0.51753 | 0.45881 | 0.83347 | 0.60369 | 0.99667 |
| `HotpotQAHardNegatives` | `exact_dense` | 0.74653 | 0.67449 | 0.90400 | 0.88134 | 1.00000 |
| `HotpotQAHardNegatives` | `dense_fp16_output` | 0.74653 | 0.67449 | 0.90400 | 0.88134 | 1.00000 |
| `HotpotQAHardNegatives` | `row_int8` | 0.74624 | 0.67440 | 0.90400 | 0.88098 | 0.99652 |
| `HotpotQAHardNegatives` | `row_int4` | 0.74622 | 0.67495 | 0.90200 | 0.88336 | 0.94595 |
| `SCIDOCS` | `exact_dense` | 0.22582 | 0.16016 | 0.49588 | 0.37978 | 1.00000 |
| `SCIDOCS` | `dense_fp16_output` | 0.22582 | 0.16016 | 0.49588 | 0.37978 | 1.00000 |
| `SCIDOCS` | `row_int8` | 0.22549 | 0.16003 | 0.49568 | 0.37931 | 0.99644 |
| `SCIDOCS` | `row_int4` | 0.22452 | 0.15975 | 0.49587 | 0.37938 | 0.94531 |
| `TRECCOVID` | `row_int4` | 0.75295 | 0.12196 | 0.15895 | 0.89400 | 0.94700 |
| `TRECCOVID` | `row_int8` | 0.75166 | 0.12263 | 0.15935 | 0.88667 | 0.99660 |
| `TRECCOVID` | `exact_dense` | 0.75084 | 0.12259 | 0.15929 | 0.88667 | 1.00000 |
| `TRECCOVID` | `dense_fp16_output` | 0.75084 | 0.12259 | 0.15929 | 0.88667 | 1.00000 |
| `Touche2020Retrieval.v3` | `row_int4` | 0.63992 | 0.41309 | 0.66732 | 0.93197 | 0.95490 |
| `Touche2020Retrieval.v3` | `row_int8` | 0.63102 | 0.41278 | 0.66436 | 0.94218 | 0.99755 |
| `Touche2020Retrieval.v3` | `exact_dense` | 0.63097 | 0.41327 | 0.66478 | 0.94218 | 1.00000 |
| `Touche2020Retrieval.v3` | `dense_fp16_output` | 0.63097 | 0.41327 | 0.66478 | 0.94218 | 1.00000 |
