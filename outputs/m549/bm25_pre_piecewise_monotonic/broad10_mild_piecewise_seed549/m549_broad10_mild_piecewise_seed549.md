# M549 BM25-Pre Piecewise Monotonic Frontier

M549 stays before BM25 and search-aware training.  It tests whether
rank-piecewise monotonic power can improve the dense-derived teacher
fit without leaving the dense-equivalent retrieval regime.

## Config

- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`
- Transforms: `gamma_1p025625=global:1.02562527,tail512_1p02=tail:512:1.02,tail512_1p025625=tail:512:1.02562527,tail768_1p02=tail:768:1.02,tail768_1p025625=tail:768:1.02562527,tail896_1p025625=tail:896:1.02562527`
- Teacher sample rows: `2048`
- Active dims: `128`
- Support prefix: `512`

## Selection

- Selected transform: `tail768_1p025625`
- Teacher KL relative improvement: `3.32%`
- Support drop vs exact: `-0.00008797`
- Dense overlap@100: `0.99525`
- Retrieval delta NDCG@10 vs exact: `0.00015`

## Macro

| Source | Kind | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | dNDCG | dR@100 | Teacher Cos | KL | KL Rel | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `exact_dense` | `` | 0.57263 | 0.43535 | 0.74803 | 0.65179 | 1.00000 | 0.00000 | 0.00000 | 0.99977564 | 0.00967186 | 0.00% | baseline |
| `dense_fp16` | `` | 0.57261 | 0.43536 | 0.74803 | 0.65179 | 0.99992 | -0.00002 | 0.00000 | 0.99992210 | 0.00954472 | 1.31% | baseline |
| `row_int8` | `` | 0.57269 | 0.43543 | 0.74799 | 0.65187 | 0.99660 | 0.00006 | -0.00004 | 1.00000000 | 0.00934362 | 3.39% | baseline |
| `gamma_1p025625` | `global` | 0.57282 | 0.43531 | 0.74779 | 0.65188 | 0.99414 | 0.00019 | -0.00024 | 0.99984965 | 0.01130187 | -16.85% | fail |
| `tail512_1p02` | `tail` | 0.57278 | 0.43534 | 0.74792 | 0.65203 | 0.99108 | 0.00015 | -0.00011 | 0.99965255 | 0.00842160 | 12.93% | fail |
| `tail512_1p025625` | `tail` | 0.57267 | 0.43531 | 0.74774 | 0.65203 | 0.98903 | 0.00004 | -0.00029 | 0.99961535 | 0.00805264 | 16.74% | fail |
| `tail768_1p02` | `tail` | 0.57268 | 0.43538 | 0.74806 | 0.65187 | 0.99618 | 0.00005 | 0.00003 | 0.99988575 | 0.00941407 | 2.67% | pass |
| `tail768_1p025625` | `tail` | 0.57278 | 0.43545 | 0.74802 | 0.65195 | 0.99525 | 0.00015 | -0.00001 | 0.99986361 | 0.00935064 | 3.32% | pass |
| `tail896_1p025625` | `tail` | 0.57276 | 0.43535 | 0.74795 | 0.65174 | 0.99801 | 0.00013 | -0.00008 | 0.99981508 | 0.00957349 | 1.02% | pass |

Gate:

- Recall@100 drop no worse than `0.0003`
- Dense overlap@100 at least `0.994`
- Teacher active drop no worse than `0.0`
- Teacher support cosine drop no worse than `0.0005`
- Teacher KL must improve versus exact dense.

## Per Task

| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `exact_dense` | 0.45573 | 0.32345 | 1.00000 | 0.32261 | 1.00000 |
| `ArguAna` | `dense_fp16` | 0.45576 | 0.32347 | 1.00000 | 0.32263 | 0.99994 |
| `ArguAna` | `row_int8` | 0.45613 | 0.32368 | 1.00000 | 0.32284 | 0.99713 |
| `ArguAna` | `gamma_1p025625` | 0.45582 | 0.32379 | 1.00000 | 0.32295 | 0.99547 |
| `ArguAna` | `tail512_1p02` | 0.45615 | 0.32371 | 1.00000 | 0.32287 | 0.99326 |
| `ArguAna` | `tail512_1p025625` | 0.45620 | 0.32378 | 1.00000 | 0.32294 | 0.99139 |
| `ArguAna` | `tail768_1p02` | 0.45538 | 0.32303 | 1.00000 | 0.32219 | 0.99709 |
| `ArguAna` | `tail768_1p025625` | 0.45537 | 0.32301 | 1.00000 | 0.32217 | 0.99637 |
| `ArguAna` | `tail896_1p025625` | 0.45569 | 0.32341 | 1.00000 | 0.32257 | 0.99852 |
| `CQADupstackGamingRetrieval` | `exact_dense` | 0.62516 | 0.57793 | 0.89733 | 0.60779 | 1.00000 |
| `CQADupstackGamingRetrieval` | `dense_fp16` | 0.62516 | 0.57792 | 0.89733 | 0.60779 | 0.99986 |
| `CQADupstackGamingRetrieval` | `row_int8` | 0.62550 | 0.57828 | 0.89795 | 0.60821 | 0.99572 |
| `CQADupstackGamingRetrieval` | `gamma_1p025625` | 0.62422 | 0.57736 | 0.89733 | 0.60727 | 0.99270 |
| `CQADupstackGamingRetrieval` | `tail512_1p02` | 0.62483 | 0.57762 | 0.89731 | 0.60776 | 0.98894 |
| `CQADupstackGamingRetrieval` | `tail512_1p025625` | 0.62474 | 0.57750 | 0.89699 | 0.60758 | 0.98648 |
| `CQADupstackGamingRetrieval` | `tail768_1p02` | 0.62544 | 0.57822 | 0.89733 | 0.60847 | 0.99520 |
| `CQADupstackGamingRetrieval` | `tail768_1p025625` | 0.62547 | 0.57817 | 0.89670 | 0.60848 | 0.99408 |
| `CQADupstackGamingRetrieval` | `tail896_1p025625` | 0.62543 | 0.57822 | 0.89733 | 0.60844 | 0.99737 |
| `CQADupstackUnixRetrieval` | `exact_dense` | 0.47787 | 0.43520 | 0.82772 | 0.46553 | 1.00000 |
| `CQADupstackUnixRetrieval` | `dense_fp16` | 0.47787 | 0.43520 | 0.82772 | 0.46553 | 0.99989 |
| `CQADupstackUnixRetrieval` | `row_int8` | 0.47811 | 0.43586 | 0.82780 | 0.46619 | 0.99646 |
| `CQADupstackUnixRetrieval` | `gamma_1p025625` | 0.47845 | 0.43573 | 0.82640 | 0.46618 | 0.99417 |
| `CQADupstackUnixRetrieval` | `tail512_1p02` | 0.47760 | 0.43490 | 0.82640 | 0.46501 | 0.99069 |
| `CQADupstackUnixRetrieval` | `tail512_1p025625` | 0.47759 | 0.43495 | 0.82640 | 0.46501 | 0.98826 |
| `CQADupstackUnixRetrieval` | `tail768_1p02` | 0.47837 | 0.43565 | 0.82772 | 0.46588 | 0.99577 |
| `CQADupstackUnixRetrieval` | `tail768_1p025625` | 0.47878 | 0.43620 | 0.82772 | 0.46641 | 0.99486 |
| `CQADupstackUnixRetrieval` | `tail896_1p025625` | 0.47784 | 0.43514 | 0.82772 | 0.46552 | 0.99781 |
| `ClimateFEVERHardNegatives` | `exact_dense` | 0.38527 | 0.30617 | 0.71310 | 0.50954 | 1.00000 |
| `ClimateFEVERHardNegatives` | `dense_fp16` | 0.38527 | 0.30617 | 0.71310 | 0.50954 | 0.99993 |
| `ClimateFEVERHardNegatives` | `row_int8` | 0.38509 | 0.30624 | 0.71235 | 0.50980 | 0.99667 |
| `ClimateFEVERHardNegatives` | `gamma_1p025625` | 0.38524 | 0.30601 | 0.71285 | 0.50964 | 0.99390 |
| `ClimateFEVERHardNegatives` | `tail512_1p02` | 0.38496 | 0.30612 | 0.71330 | 0.50977 | 0.99062 |
| `ClimateFEVERHardNegatives` | `tail512_1p025625` | 0.38491 | 0.30615 | 0.71330 | 0.51026 | 0.98854 |
| `ClimateFEVERHardNegatives` | `tail768_1p02` | 0.38525 | 0.30618 | 0.71340 | 0.50966 | 0.99624 |
| `ClimateFEVERHardNegatives` | `tail768_1p025625` | 0.38541 | 0.30625 | 0.71360 | 0.50974 | 0.99534 |
| `ClimateFEVERHardNegatives` | `tail896_1p025625` | 0.38520 | 0.30608 | 0.71310 | 0.50948 | 0.99805 |
| `FEVERHardNegatives` | `exact_dense` | 0.91027 | 0.88159 | 0.98497 | 0.91900 | 1.00000 |
| `FEVERHardNegatives` | `dense_fp16` | 0.91027 | 0.88159 | 0.98497 | 0.91900 | 0.99994 |
| `FEVERHardNegatives` | `row_int8` | 0.91030 | 0.88163 | 0.98497 | 0.91903 | 0.99681 |
| `FEVERHardNegatives` | `gamma_1p025625` | 0.90988 | 0.88105 | 0.98497 | 0.91850 | 0.99460 |
| `FEVERHardNegatives` | `tail512_1p02` | 0.90996 | 0.88120 | 0.98497 | 0.91864 | 0.99168 |
| `FEVERHardNegatives` | `tail512_1p025625` | 0.90972 | 0.88085 | 0.98477 | 0.91831 | 0.98960 |
| `FEVERHardNegatives` | `tail768_1p02` | 0.91033 | 0.88160 | 0.98497 | 0.91900 | 0.99620 |
| `FEVERHardNegatives` | `tail768_1p025625` | 0.91031 | 0.88158 | 0.98497 | 0.91898 | 0.99537 |
| `FEVERHardNegatives` | `tail896_1p025625` | 0.91027 | 0.88159 | 0.98497 | 0.91900 | 0.99816 |
| `FiQA2018` | `exact_dense` | 0.51808 | 0.45889 | 0.83347 | 0.60380 | 1.00000 |
| `FiQA2018` | `dense_fp16` | 0.51782 | 0.45889 | 0.83347 | 0.60381 | 0.99986 |
| `FiQA2018` | `row_int8` | 0.51753 | 0.45881 | 0.83347 | 0.60370 | 0.99673 |
| `FiQA2018` | `gamma_1p025625` | 0.51758 | 0.45872 | 0.83265 | 0.60367 | 0.99483 |
| `FiQA2018` | `tail512_1p02` | 0.51854 | 0.45854 | 0.83325 | 0.60407 | 0.99179 |
| `FiQA2018` | `tail512_1p025625` | 0.51852 | 0.45870 | 0.83165 | 0.60434 | 0.98941 |
| `FiQA2018` | `tail768_1p02` | 0.51828 | 0.45866 | 0.83317 | 0.60370 | 0.99644 |
| `FiQA2018` | `tail768_1p025625` | 0.51834 | 0.45874 | 0.83317 | 0.60383 | 0.99565 |
| `FiQA2018` | `tail896_1p025625` | 0.51807 | 0.45889 | 0.83347 | 0.60379 | 0.99796 |
| `HotpotQAHardNegatives` | `exact_dense` | 0.74637 | 0.67429 | 0.90400 | 0.88101 | 1.00000 |
| `HotpotQAHardNegatives` | `dense_fp16` | 0.74637 | 0.67429 | 0.90400 | 0.88101 | 0.99990 |
| `HotpotQAHardNegatives` | `row_int8` | 0.74603 | 0.67434 | 0.90400 | 0.88098 | 0.99654 |
| `HotpotQAHardNegatives` | `gamma_1p025625` | 0.74588 | 0.67443 | 0.90350 | 0.88094 | 0.99397 |
| `HotpotQAHardNegatives` | `tail512_1p02` | 0.74609 | 0.67501 | 0.90300 | 0.88210 | 0.99038 |
| `HotpotQAHardNegatives` | `tail512_1p025625` | 0.74607 | 0.67495 | 0.90300 | 0.88207 | 0.98810 |
| `HotpotQAHardNegatives` | `tail768_1p02` | 0.74617 | 0.67446 | 0.90400 | 0.88048 | 0.99585 |
| `HotpotQAHardNegatives` | `tail768_1p025625` | 0.74627 | 0.67461 | 0.90400 | 0.88056 | 0.99483 |
| `HotpotQAHardNegatives` | `tail896_1p025625` | 0.74582 | 0.67401 | 0.90350 | 0.87984 | 0.99797 |
| `SCIDOCS` | `exact_dense` | 0.22582 | 0.16016 | 0.49568 | 0.37978 | 1.00000 |
| `SCIDOCS` | `dense_fp16` | 0.22582 | 0.16016 | 0.49568 | 0.37978 | 0.99991 |
| `SCIDOCS` | `row_int8` | 0.22545 | 0.16000 | 0.49568 | 0.37914 | 0.99644 |
| `SCIDOCS` | `gamma_1p025625` | 0.22585 | 0.16035 | 0.49648 | 0.38082 | 0.99447 |
| `SCIDOCS` | `tail512_1p02` | 0.22600 | 0.16048 | 0.49608 | 0.38122 | 0.99117 |
| `SCIDOCS` | `tail512_1p025625` | 0.22604 | 0.16048 | 0.49633 | 0.38098 | 0.98909 |
| `SCIDOCS` | `tail768_1p02` | 0.22587 | 0.16023 | 0.49588 | 0.38044 | 0.99614 |
| `SCIDOCS` | `tail768_1p025625` | 0.22572 | 0.16019 | 0.49588 | 0.38046 | 0.99525 |
| `SCIDOCS` | `tail896_1p025625` | 0.22568 | 0.16021 | 0.49528 | 0.37993 | 0.99787 |
| `TRECCOVID` | `exact_dense` | 0.75076 | 0.12258 | 0.15929 | 0.88667 | 1.00000 |
| `TRECCOVID` | `dense_fp16` | 0.75076 | 0.12259 | 0.15929 | 0.88667 | 1.00000 |
| `TRECCOVID` | `row_int8` | 0.75166 | 0.12263 | 0.15935 | 0.88667 | 0.99640 |
| `TRECCOVID` | `gamma_1p025625` | 0.75194 | 0.12238 | 0.15894 | 0.88667 | 0.99340 |
| `TRECCOVID` | `tail512_1p02` | 0.74903 | 0.12230 | 0.15875 | 0.88667 | 0.99140 |
| `TRECCOVID` | `tail512_1p025625` | 0.74839 | 0.12235 | 0.15879 | 0.88667 | 0.98920 |
| `TRECCOVID` | `tail768_1p02` | 0.75015 | 0.12244 | 0.15897 | 0.88667 | 0.99680 |
| `TRECCOVID` | `tail768_1p025625` | 0.75015 | 0.12250 | 0.15906 | 0.88667 | 0.99520 |
| `TRECCOVID` | `tail896_1p025625` | 0.75204 | 0.12267 | 0.15936 | 0.88667 | 0.99820 |
| `Touche2020Retrieval.v3` | `exact_dense` | 0.63097 | 0.41328 | 0.66478 | 0.94218 | 1.00000 |
| `Touche2020Retrieval.v3` | `dense_fp16` | 0.63097 | 0.41329 | 0.66478 | 0.94218 | 1.00000 |
| `Touche2020Retrieval.v3` | `row_int8` | 0.63106 | 0.41286 | 0.66436 | 0.94218 | 0.99714 |
| `Touche2020Retrieval.v3` | `gamma_1p025625` | 0.63336 | 0.41326 | 0.66473 | 0.94218 | 0.99388 |
| `Touche2020Retrieval.v3` | `tail512_1p02` | 0.63459 | 0.41350 | 0.66617 | 0.94218 | 0.99082 |
| `Touche2020Retrieval.v3` | `tail512_1p025625` | 0.63453 | 0.41341 | 0.66617 | 0.94218 | 0.99020 |
| `Touche2020Retrieval.v3` | `tail768_1p02` | 0.63156 | 0.41335 | 0.66515 | 0.94218 | 0.99612 |
| `Touche2020Retrieval.v3` | `tail768_1p025625` | 0.63197 | 0.41324 | 0.66515 | 0.94218 | 0.99551 |
| `Touche2020Retrieval.v3` | `tail896_1p025625` | 0.63158 | 0.41332 | 0.66478 | 0.94218 | 0.99816 |
