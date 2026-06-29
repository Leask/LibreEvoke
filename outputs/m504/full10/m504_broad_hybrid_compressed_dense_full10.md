# M504 Broad Hybrid Compressed Dense Validation

M504 validates whether row-wise int8 remains equivalent after BM25
z-blending on the 10-task materialized root.

## Config

- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`
- Device: `cuda`
- TopK: `1000`
- BM25 alpha: `0.1`

## Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 | Hybrid O@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `row_int4_bm25_zblend` | 0.59073 | 0.44760 | 0.75491 | 0.66433 | 0.86781 | 0.95471 |
| `exact_dense_bm25_zblend` | 0.59061 | 0.44781 | 0.75511 | 0.66395 | 0.87680 | 1.00000 |
| `row_int8_bm25_zblend` | 0.59052 | 0.44793 | 0.75495 | 0.66408 | 0.87682 | 0.99687 |
| `row_int4` | 0.57364 | 0.43548 | 0.74780 | 0.65187 | 0.94834 | 0.00000 |
| `row_int8` | 0.57270 | 0.43543 | 0.74799 | 0.65188 | 0.99664 | 0.00000 |
| `exact_dense` | 0.57268 | 0.43538 | 0.74805 | 0.65183 | 1.00000 | 0.00000 |
| `bm25` | 0.40515 | 0.28117 | 0.58537 | 0.47993 | 0.28113 | 0.00000 |

## Per Task

| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 | Hybrid O@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `row_int8` | 0.45613 | 0.32368 | 1.00000 | 0.32284 | 0.99711 | 0.00000 |
| `ArguAna` | `exact_dense` | 0.45597 | 0.32349 | 1.00000 | 0.32265 | 1.00000 | 0.00000 |
| `ArguAna` | `row_int4` | 0.45563 | 0.32364 | 0.99929 | 0.32264 | 0.95949 | 0.00000 |
| `ArguAna` | `exact_dense_bm25_zblend` | 0.45150 | 0.31947 | 1.00000 | 0.31860 | 0.94299 | 1.00000 |
| `ArguAna` | `row_int8_bm25_zblend` | 0.45149 | 0.31973 | 1.00000 | 0.31885 | 0.94308 | 0.99740 |
| `ArguAna` | `row_int4_bm25_zblend` | 0.45109 | 0.31858 | 0.99929 | 0.31756 | 0.93165 | 0.96192 |
| `ArguAna` | `bm25` | 0.28939 | 0.19859 | 0.90935 | 0.19442 | 0.37251 | 0.00000 |
| `CQADupstackGamingRetrieval` | `exact_dense_bm25_zblend` | 0.63277 | 0.58759 | 0.90035 | 0.61868 | 0.86161 | 1.00000 |
| `CQADupstackGamingRetrieval` | `row_int8_bm25_zblend` | 0.63252 | 0.58749 | 0.90035 | 0.61869 | 0.86166 | 0.99640 |
| `CQADupstackGamingRetrieval` | `row_int4_bm25_zblend` | 0.63045 | 0.58556 | 0.89917 | 0.61634 | 0.85027 | 0.94429 |
| `CQADupstackGamingRetrieval` | `row_int8` | 0.62550 | 0.57828 | 0.89795 | 0.60821 | 0.99570 | 0.00000 |
| `CQADupstackGamingRetrieval` | `exact_dense` | 0.62515 | 0.57792 | 0.89733 | 0.60778 | 1.00000 | 0.00000 |
| `CQADupstackGamingRetrieval` | `row_int4` | 0.62514 | 0.57906 | 0.89778 | 0.60971 | 0.93505 | 0.00000 |
| `CQADupstackGamingRetrieval` | `bm25` | 0.47033 | 0.43620 | 0.74005 | 0.46273 | 0.28182 | 0.00000 |
| `CQADupstackUnixRetrieval` | `row_int8_bm25_zblend` | 0.48064 | 0.43949 | 0.83031 | 0.47216 | 0.88090 | 0.99665 |
| `CQADupstackUnixRetrieval` | `exact_dense_bm25_zblend` | 0.48009 | 0.43893 | 0.83031 | 0.47176 | 0.88107 | 1.00000 |
| `CQADupstackUnixRetrieval` | `row_int4_bm25_zblend` | 0.47970 | 0.43840 | 0.82945 | 0.47259 | 0.87098 | 0.95189 |
| `CQADupstackUnixRetrieval` | `row_int8` | 0.47809 | 0.43584 | 0.82780 | 0.46617 | 0.99639 | 0.00000 |
| `CQADupstackUnixRetrieval` | `exact_dense` | 0.47787 | 0.43520 | 0.82772 | 0.46553 | 1.00000 | 0.00000 |
| `CQADupstackUnixRetrieval` | `row_int4` | 0.47714 | 0.43418 | 0.82445 | 0.46427 | 0.94676 | 0.00000 |
| `CQADupstackUnixRetrieval` | `bm25` | 0.26715 | 0.24679 | 0.50899 | 0.26844 | 0.22168 | 0.00000 |
| `ClimateFEVERHardNegatives` | `row_int4_bm25_zblend` | 0.39113 | 0.31034 | 0.71292 | 0.51568 | 0.88860 | 0.95027 |
| `ClimateFEVERHardNegatives` | `row_int8_bm25_zblend` | 0.38930 | 0.30842 | 0.71515 | 0.51171 | 0.90030 | 0.99671 |
| `ClimateFEVERHardNegatives` | `exact_dense_bm25_zblend` | 0.38883 | 0.30831 | 0.71440 | 0.51148 | 0.90023 | 1.00000 |
| `ClimateFEVERHardNegatives` | `row_int4` | 0.38717 | 0.30889 | 0.70967 | 0.51335 | 0.94571 | 0.00000 |
| `ClimateFEVERHardNegatives` | `exact_dense` | 0.38527 | 0.30617 | 0.71310 | 0.50954 | 1.00000 | 0.00000 |
| `ClimateFEVERHardNegatives` | `row_int8` | 0.38505 | 0.30621 | 0.71235 | 0.50971 | 0.99668 | 0.00000 |
| `ClimateFEVERHardNegatives` | `bm25` | 0.14417 | 0.10474 | 0.42067 | 0.20122 | 0.21305 | 0.00000 |
| `FEVERHardNegatives` | `row_int4_bm25_zblend` | 0.91606 | 0.88924 | 0.98665 | 0.92581 | 0.84397 | 0.96109 |
| `FEVERHardNegatives` | `row_int8_bm25_zblend` | 0.91594 | 0.88925 | 0.98679 | 0.92568 | 0.84954 | 0.99735 |
| `FEVERHardNegatives` | `exact_dense_bm25_zblend` | 0.91557 | 0.88875 | 0.98679 | 0.92518 | 0.84955 | 1.00000 |
| `FEVERHardNegatives` | `row_int8` | 0.91030 | 0.88163 | 0.98497 | 0.91903 | 0.99670 | 0.00000 |
| `FEVERHardNegatives` | `exact_dense` | 0.91027 | 0.88159 | 0.98497 | 0.91900 | 1.00000 | 0.00000 |
| `FEVERHardNegatives` | `row_int4` | 0.90956 | 0.88083 | 0.98464 | 0.91844 | 0.95250 | 0.00000 |
| `FEVERHardNegatives` | `bm25` | 0.63894 | 0.58752 | 0.93414 | 0.61100 | 0.32214 | 0.00000 |
| `FiQA2018` | `row_int8_bm25_zblend` | 0.52941 | 0.46842 | 0.82986 | 0.61342 | 0.86878 | 0.99685 |
| `FiQA2018` | `exact_dense_bm25_zblend` | 0.52937 | 0.46852 | 0.83166 | 0.61353 | 0.86849 | 1.00000 |
| `FiQA2018` | `row_int4_bm25_zblend` | 0.52886 | 0.46803 | 0.83330 | 0.61073 | 0.86139 | 0.95603 |
| `FiQA2018` | `row_int4` | 0.51816 | 0.45848 | 0.83806 | 0.60156 | 0.95073 | 0.00000 |
| `FiQA2018` | `exact_dense` | 0.51808 | 0.45890 | 0.83347 | 0.60381 | 1.00000 | 0.00000 |
| `FiQA2018` | `row_int8` | 0.51753 | 0.45881 | 0.83347 | 0.60369 | 0.99667 | 0.00000 |
| `FiQA2018` | `bm25` | 0.23308 | 0.18641 | 0.49255 | 0.29260 | 0.18886 | 0.00000 |
| `HotpotQAHardNegatives` | `row_int8_bm25_zblend` | 0.77018 | 0.69893 | 0.90950 | 0.90541 | 0.86929 | 0.99661 |
| `HotpotQAHardNegatives` | `exact_dense_bm25_zblend` | 0.77011 | 0.69902 | 0.91000 | 0.90557 | 0.86918 | 1.00000 |
| `HotpotQAHardNegatives` | `row_int4_bm25_zblend` | 0.76902 | 0.69791 | 0.91100 | 0.90530 | 0.86040 | 0.95322 |
| `HotpotQAHardNegatives` | `exact_dense` | 0.74653 | 0.67449 | 0.90400 | 0.88134 | 1.00000 | 0.00000 |
| `HotpotQAHardNegatives` | `row_int8` | 0.74624 | 0.67440 | 0.90400 | 0.88098 | 0.99652 | 0.00000 |
| `HotpotQAHardNegatives` | `row_int4` | 0.74622 | 0.67495 | 0.90200 | 0.88336 | 0.94595 | 0.00000 |
| `HotpotQAHardNegatives` | `bm25` | 0.58793 | 0.50469 | 0.81700 | 0.76422 | 0.29533 | 0.00000 |
| `SCIDOCS` | `exact_dense` | 0.22582 | 0.16016 | 0.49588 | 0.37978 | 1.00000 | 0.00000 |
| `SCIDOCS` | `row_int8` | 0.22549 | 0.16003 | 0.49568 | 0.37931 | 0.99644 | 0.00000 |
| `SCIDOCS` | `exact_dense_bm25_zblend` | 0.22495 | 0.16040 | 0.49595 | 0.37863 | 0.89526 | 1.00000 |
| `SCIDOCS` | `row_int8_bm25_zblend` | 0.22495 | 0.16034 | 0.49595 | 0.37880 | 0.89523 | 0.99675 |
| `SCIDOCS` | `row_int4` | 0.22452 | 0.15975 | 0.49587 | 0.37938 | 0.94531 | 0.00000 |
| `SCIDOCS` | `row_int4_bm25_zblend` | 0.22435 | 0.16011 | 0.49665 | 0.37829 | 0.88385 | 0.95190 |
| `SCIDOCS` | `bm25` | 0.14486 | 0.09828 | 0.33808 | 0.26343 | 0.35299 | 0.00000 |
| `TRECCOVID` | `row_int4_bm25_zblend` | 0.81051 | 0.13736 | 0.16872 | 0.93500 | 0.82940 | 0.95300 |
| `TRECCOVID` | `exact_dense_bm25_zblend` | 0.80842 | 0.13723 | 0.16799 | 0.92667 | 0.83800 | 1.00000 |
| `TRECCOVID` | `row_int8_bm25_zblend` | 0.80709 | 0.13714 | 0.16789 | 0.92667 | 0.83820 | 0.99620 |
| `TRECCOVID` | `row_int4` | 0.75295 | 0.12196 | 0.15895 | 0.89400 | 0.94700 | 0.00000 |
| `TRECCOVID` | `row_int8` | 0.75166 | 0.12263 | 0.15935 | 0.88667 | 0.99660 | 0.00000 |
| `TRECCOVID` | `exact_dense` | 0.75084 | 0.12259 | 0.15929 | 0.88667 | 1.00000 | 0.00000 |
| `TRECCOVID` | `bm25` | 0.58322 | 0.06346 | 0.09679 | 0.79648 | 0.21840 | 0.00000 |
| `Touche2020Retrieval.v3` | `row_int4_bm25_zblend` | 0.70613 | 0.47042 | 0.71191 | 0.96599 | 0.85755 | 0.96347 |
| `Touche2020Retrieval.v3` | `exact_dense_bm25_zblend` | 0.70453 | 0.46992 | 0.71370 | 0.96939 | 0.86163 | 1.00000 |
| `Touche2020Retrieval.v3` | `row_int8_bm25_zblend` | 0.70373 | 0.47008 | 0.71370 | 0.96939 | 0.86122 | 0.99776 |
| `Touche2020Retrieval.v3` | `bm25` | 0.69239 | 0.38499 | 0.59603 | 0.94473 | 0.34449 | 0.00000 |
| `Touche2020Retrieval.v3` | `row_int4` | 0.63992 | 0.41309 | 0.66732 | 0.93197 | 0.95490 | 0.00000 |
| `Touche2020Retrieval.v3` | `row_int8` | 0.63102 | 0.41278 | 0.66436 | 0.94218 | 0.99755 | 0.00000 |
| `Touche2020Retrieval.v3` | `exact_dense` | 0.63097 | 0.41327 | 0.66478 | 0.94218 | 1.00000 | 0.00000 |
