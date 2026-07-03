# M601 Stage-2 Auditable BM25 Ranking Rebuild

This report rebuilds the second-stage BM25/ranking surface on top of
the fixed M549U first-stage encoder/compiler.  It does not train or
modify the first-stage encoder.

## Config

- Shared root: `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks`
- Compiler checkpoint: `/home/huoju/leask/runs/ii42-m549u-unified-output-compiler-v1/m549u_active_locked_numpy_broad10_seed5532/m549u_active_locked_numpy_broad10_seed5532.compiler.pt`
- BM25: `k1=0.9`, `b=0.4`
- Alpha grid: `0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2`
- Baseline alpha: `0.1`
- Heldout fraction: `0.5`
- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`

## All-Query Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | dNDCG | dR@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_dense` | 0.57263 | 0.43535 | 0.74803 | 0.65179 | 1.00000 | 0.00000 | 0.00000 |
| `m549_tail768` | 0.57279 | 0.43545 | 0.74802 | 0.65195 | 0.99525 | 0.00016 | -0.00001 |
| `m549u_active_locked` | 0.57279 | 0.43545 | 0.74802 | 0.65195 | 0.99525 | 0.00016 | -0.00001 |
| `bm25` | 0.40515 | 0.28117 | 0.58537 | 0.47993 | 0.28114 | -0.16748 | -0.16266 |
| `m549_bm25_zblend_a010` | 0.59045 | 0.44785 | 0.75494 | 0.66396 | 0.87669 | 0.01782 | 0.00691 |
| `m549u_active_locked_bm25_zblend_a010` | 0.59045 | 0.44785 | 0.75494 | 0.66396 | 0.87669 | 0.01782 | 0.00691 |
| `m601_conservative_alpha_gate` | 0.59086 | 0.44780 | 0.75479 | 0.66437 | 0.88959 | 0.01823 | 0.00676 |

## Heldout Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | dNDCG | dR@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_dense` | 0.57751 | 0.43879 | 0.75288 | 0.65047 | 1.00000 | 0.00000 | 0.00000 |
| `m549_tail768` | 0.57731 | 0.43861 | 0.75303 | 0.65034 | 0.99525 | -0.00020 | 0.00015 |
| `m549u_active_locked` | 0.57731 | 0.43861 | 0.75303 | 0.65034 | 0.99525 | -0.00020 | 0.00015 |
| `bm25` | 0.40282 | 0.28464 | 0.58591 | 0.47762 | 0.28114 | -0.17469 | -0.16697 |
| `m549_bm25_zblend_a010` | 0.59176 | 0.44956 | 0.75897 | 0.65787 | 0.87669 | 0.01425 | 0.00609 |
| `m549u_active_locked_bm25_zblend_a010` | 0.59176 | 0.44956 | 0.75897 | 0.65787 | 0.87669 | 0.01425 | 0.00609 |
| `m601_conservative_alpha_gate` | 0.59199 | 0.44916 | 0.75882 | 0.65819 | 0.88959 | 0.01448 | 0.00594 |

## Alpha Sweep Heldout

| Alpha | Source | Heldout NDCG@10 | Heldout R@100 | Heldout MRR@20 | All NDCG@10 | All R@100 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.0000 | `m549u_active_locked_bm25_zblend_a000` | 0.57729 | 0.75303 | 0.65034 | 0.57278 | 0.74802 |
| 0.0250 | `m549u_active_locked_bm25_zblend_a0025` | 0.58394 | 0.75499 | 0.65249 | 0.58008 | 0.75050 |
| 0.0500 | `m549u_active_locked_bm25_zblend_a005` | 0.58784 | 0.75714 | 0.65758 | 0.58490 | 0.75267 |
| 0.0750 | `m549u_active_locked_bm25_zblend_a0075` | 0.59129 | 0.75816 | 0.66097 | 0.58891 | 0.75402 |
| 0.1000 | `m549u_active_locked_bm25_zblend_a010` | 0.59176 | 0.75897 | 0.65787 | 0.59045 | 0.75494 |
| 0.1250 | `m549u_active_locked_bm25_zblend_a0125` | 0.59277 | 0.75910 | 0.65832 | 0.59196 | 0.75479 |
| 0.1500 | `m549u_active_locked_bm25_zblend_a015` | 0.59175 | 0.75981 | 0.65655 | 0.59179 | 0.75487 |
| 0.1750 | `m549u_active_locked_bm25_zblend_a0175` | 0.59163 | 0.75909 | 0.65795 | 0.59126 | 0.75445 |
| 0.2000 | `m549u_active_locked_bm25_zblend_a020` | 0.59029 | 0.75825 | 0.65536 | 0.59010 | 0.75361 |

Heldout alpha winner: `m549u_active_locked_bm25_zblend_a0125` with NDCG@10 `0.59277`.

## Conservative Gate

- Policy family: `single global feature threshold with a010 fallback`
- Candidate policies passing train floors: `31`
- Selected policy: `{"candidate_alpha": 0.075, "direction": "lt", "fallback_alpha": 0.1, "feature": "m549u_entropy_top100", "kind": "feature_threshold", "threshold": 0.999774}`
- Promotion: `{"all_mrr_not_lower": true, "heldout_ndcg_higher": true, "heldout_recall_not_lower": true, "passed_vs_fixed_a010": true, "reason": "heldout/a010 gate check"}`

| Split | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | Alpha usage |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | 0.55571 | 0.48432 | 0.83975 | 0.58744 | 0.89880 | `{"a0075": 2641, "a010": 1767}` |
| `heldout` | 0.55137 | 0.47990 | 0.84363 | 0.58224 | 0.89822 | `{"a0075": 2557, "a010": 1850}` |
| `all` | 0.55354 | 0.48211 | 0.84169 | 0.58484 | 0.89851 | `{"a0075": 5198, "a010": 3617}` |

## Per-Task All Metrics

| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `exact_dense` | 0.45573 | 0.32345 | 1.00000 | 0.32261 | 1.00000 |
| `ArguAna` | `m549_tail768` | 0.45537 | 0.32301 | 1.00000 | 0.32217 | 0.99637 |
| `ArguAna` | `m549u_active_locked` | 0.45537 | 0.32301 | 1.00000 | 0.32217 | 0.99637 |
| `ArguAna` | `bm25` | 0.28939 | 0.19859 | 0.90935 | 0.19442 | 0.37251 |
| `ArguAna` | `m549_bm25_zblend_a010` | 0.45167 | 0.31992 | 1.00000 | 0.31901 | 0.94298 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a010` | 0.45167 | 0.31992 | 1.00000 | 0.31901 | 0.94298 |
| `ArguAna` | `m601_conservative_alpha_gate` | 0.45322 | 0.32015 | 1.00000 | 0.31926 | 0.95626 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a000` | 0.45537 | 0.32301 | 1.00000 | 0.32217 | 0.99637 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a0025` | 0.45582 | 0.32285 | 1.00000 | 0.32205 | 0.98361 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a005` | 0.45441 | 0.32110 | 1.00000 | 0.32031 | 0.96982 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a0075` | 0.45322 | 0.32015 | 1.00000 | 0.31926 | 0.95626 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a0125` | 0.45094 | 0.31857 | 1.00000 | 0.31754 | 0.92966 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a015` | 0.44819 | 0.31630 | 0.99929 | 0.31533 | 0.91727 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a0175` | 0.44534 | 0.31374 | 0.99929 | 0.31281 | 0.90562 |
| `ArguAna` | `m549u_active_locked_bm25_zblend_a020` | 0.44345 | 0.31181 | 0.99929 | 0.31083 | 0.89366 |
| `CQADupstackGamingRetrieval` | `exact_dense` | 0.62516 | 0.57793 | 0.89733 | 0.60779 | 1.00000 |
| `CQADupstackGamingRetrieval` | `m549_tail768` | 0.62547 | 0.57817 | 0.89670 | 0.60848 | 0.99408 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked` | 0.62547 | 0.57817 | 0.89670 | 0.60848 | 0.99408 |
| `CQADupstackGamingRetrieval` | `bm25` | 0.47033 | 0.43620 | 0.74005 | 0.46273 | 0.28184 |
| `CQADupstackGamingRetrieval` | `m549_bm25_zblend_a010` | 0.63292 | 0.58790 | 0.90035 | 0.61905 | 0.86162 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a010` | 0.63292 | 0.58790 | 0.90035 | 0.61905 | 0.86162 |
| `CQADupstackGamingRetrieval` | `m601_conservative_alpha_gate` | 0.63320 | 0.58795 | 0.90094 | 0.61844 | 0.87384 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a000` | 0.62547 | 0.57817 | 0.89670 | 0.60848 | 0.99408 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a0025` | 0.62793 | 0.58100 | 0.89888 | 0.61116 | 0.96090 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a005` | 0.63005 | 0.58482 | 0.90173 | 0.61469 | 0.92558 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a0075` | 0.63208 | 0.58708 | 0.90129 | 0.61772 | 0.89256 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a0125` | 0.63217 | 0.58660 | 0.89796 | 0.61732 | 0.83335 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a015` | 0.62997 | 0.58468 | 0.89512 | 0.61499 | 0.80636 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a0175` | 0.62727 | 0.58268 | 0.89440 | 0.61240 | 0.78194 |
| `CQADupstackGamingRetrieval` | `m549u_active_locked_bm25_zblend_a020` | 0.62563 | 0.58086 | 0.89365 | 0.61055 | 0.75929 |
| `CQADupstackUnixRetrieval` | `exact_dense` | 0.47787 | 0.43520 | 0.82772 | 0.46553 | 1.00000 |
| `CQADupstackUnixRetrieval` | `m549_tail768` | 0.47878 | 0.43620 | 0.82772 | 0.46641 | 0.99486 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked` | 0.47878 | 0.43620 | 0.82772 | 0.46641 | 0.99486 |
| `CQADupstackUnixRetrieval` | `bm25` | 0.26715 | 0.24679 | 0.50899 | 0.26844 | 0.22166 |
| `CQADupstackUnixRetrieval` | `m549_bm25_zblend_a010` | 0.48008 | 0.43877 | 0.83000 | 0.47157 | 0.88076 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a010` | 0.48008 | 0.43877 | 0.83000 | 0.47157 | 0.88076 |
| `CQADupstackUnixRetrieval` | `m601_conservative_alpha_gate` | 0.48077 | 0.43998 | 0.83124 | 0.47241 | 0.89062 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a000` | 0.47878 | 0.43620 | 0.82772 | 0.46641 | 0.99486 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a0025` | 0.47850 | 0.43579 | 0.82930 | 0.46667 | 0.96705 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a005` | 0.48242 | 0.44002 | 0.83194 | 0.47204 | 0.93708 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a0075` | 0.48167 | 0.43977 | 0.83264 | 0.47253 | 0.90844 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a0125` | 0.47854 | 0.43710 | 0.82867 | 0.47027 | 0.85432 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a015` | 0.47848 | 0.43742 | 0.82439 | 0.47080 | 0.82924 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a0175` | 0.47447 | 0.43316 | 0.81983 | 0.46618 | 0.80607 |
| `CQADupstackUnixRetrieval` | `m549u_active_locked_bm25_zblend_a020` | 0.47038 | 0.42955 | 0.81957 | 0.46236 | 0.78400 |
| `ClimateFEVERHardNegatives` | `exact_dense` | 0.38527 | 0.30617 | 0.71310 | 0.50954 | 1.00000 |
| `ClimateFEVERHardNegatives` | `m549_tail768` | 0.38541 | 0.30625 | 0.71360 | 0.50974 | 0.99534 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked` | 0.38541 | 0.30625 | 0.71360 | 0.50974 | 0.99534 |
| `ClimateFEVERHardNegatives` | `bm25` | 0.14417 | 0.10474 | 0.42067 | 0.20122 | 0.21303 |
| `ClimateFEVERHardNegatives` | `m549_bm25_zblend_a010` | 0.38924 | 0.30864 | 0.71370 | 0.51189 | 0.90012 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a010` | 0.38924 | 0.30864 | 0.71370 | 0.51189 | 0.90012 |
| `ClimateFEVERHardNegatives` | `m601_conservative_alpha_gate` | 0.38918 | 0.30874 | 0.71370 | 0.51200 | 0.91043 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a000` | 0.38541 | 0.30625 | 0.71360 | 0.50974 | 0.99534 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0025` | 0.38615 | 0.30760 | 0.71218 | 0.51078 | 0.97195 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a005` | 0.38581 | 0.30693 | 0.71323 | 0.50908 | 0.94726 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0075` | 0.38734 | 0.30749 | 0.71453 | 0.50967 | 0.92303 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0125` | 0.39042 | 0.30942 | 0.71373 | 0.51574 | 0.87813 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a015` | 0.38905 | 0.30848 | 0.71430 | 0.51363 | 0.85713 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0175` | 0.38686 | 0.30648 | 0.71205 | 0.50912 | 0.83699 |
| `ClimateFEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a020` | 0.38446 | 0.30440 | 0.71102 | 0.50487 | 0.81766 |
| `FEVERHardNegatives` | `exact_dense` | 0.91027 | 0.88159 | 0.98497 | 0.91900 | 1.00000 |
| `FEVERHardNegatives` | `m549_tail768` | 0.91031 | 0.88158 | 0.98497 | 0.91898 | 0.99537 |
| `FEVERHardNegatives` | `m549u_active_locked` | 0.91031 | 0.88158 | 0.98497 | 0.91898 | 0.99537 |
| `FEVERHardNegatives` | `bm25` | 0.63894 | 0.58752 | 0.93414 | 0.61100 | 0.32215 |
| `FEVERHardNegatives` | `m549_bm25_zblend_a010` | 0.91548 | 0.88865 | 0.98679 | 0.92508 | 0.84949 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a010` | 0.91548 | 0.88865 | 0.98679 | 0.92508 | 0.84949 |
| `FEVERHardNegatives` | `m601_conservative_alpha_gate` | 0.91661 | 0.88974 | 0.98665 | 0.92645 | 0.87531 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a000` | 0.91031 | 0.88158 | 0.98497 | 0.91898 | 0.99537 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0025` | 0.91574 | 0.88849 | 0.98534 | 0.92617 | 0.95654 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a005` | 0.91520 | 0.88784 | 0.98665 | 0.92535 | 0.91742 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0075` | 0.91650 | 0.88975 | 0.98665 | 0.92654 | 0.88162 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0125` | 0.91649 | 0.88988 | 0.98622 | 0.92627 | 0.82022 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a015` | 0.91505 | 0.88837 | 0.98642 | 0.92432 | 0.79413 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a0175` | 0.91289 | 0.88647 | 0.98667 | 0.92250 | 0.76946 |
| `FEVERHardNegatives` | `m549u_active_locked_bm25_zblend_a020` | 0.91211 | 0.88519 | 0.98667 | 0.92143 | 0.74822 |
| `FiQA2018` | `exact_dense` | 0.51808 | 0.45889 | 0.83347 | 0.60380 | 1.00000 |
| `FiQA2018` | `m549_tail768` | 0.51834 | 0.45874 | 0.83317 | 0.60383 | 0.99565 |
| `FiQA2018` | `m549u_active_locked` | 0.51834 | 0.45874 | 0.83317 | 0.60383 | 0.99565 |
| `FiQA2018` | `bm25` | 0.23308 | 0.18641 | 0.49255 | 0.29260 | 0.18886 |
| `FiQA2018` | `m549_bm25_zblend_a010` | 0.52887 | 0.46824 | 0.83047 | 0.61258 | 0.86872 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a010` | 0.52887 | 0.46824 | 0.83047 | 0.61258 | 0.86872 |
| `FiQA2018` | `m601_conservative_alpha_gate` | 0.52976 | 0.46949 | 0.83098 | 0.61415 | 0.88171 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a000` | 0.51834 | 0.45874 | 0.83317 | 0.60383 | 0.99565 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a0025` | 0.52670 | 0.46699 | 0.83550 | 0.61182 | 0.96455 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a005` | 0.52716 | 0.46684 | 0.83280 | 0.61127 | 0.93083 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a0075` | 0.52780 | 0.46723 | 0.83112 | 0.60995 | 0.89940 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a0125` | 0.52681 | 0.46665 | 0.82783 | 0.61087 | 0.83961 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a015` | 0.52436 | 0.46337 | 0.82680 | 0.60911 | 0.81211 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a0175` | 0.52303 | 0.46188 | 0.82520 | 0.60937 | 0.78608 |
| `FiQA2018` | `m549u_active_locked_bm25_zblend_a020` | 0.52155 | 0.46000 | 0.82175 | 0.60861 | 0.76100 |
| `HotpotQAHardNegatives` | `exact_dense` | 0.74637 | 0.67429 | 0.90400 | 0.88101 | 1.00000 |
| `HotpotQAHardNegatives` | `m549_tail768` | 0.74627 | 0.67461 | 0.90400 | 0.88056 | 0.99483 |
| `HotpotQAHardNegatives` | `m549u_active_locked` | 0.74627 | 0.67461 | 0.90400 | 0.88056 | 0.99483 |
| `HotpotQAHardNegatives` | `bm25` | 0.58793 | 0.50469 | 0.81700 | 0.76422 | 0.29529 |
| `HotpotQAHardNegatives` | `m549_bm25_zblend_a010` | 0.77028 | 0.69908 | 0.91000 | 0.90554 | 0.86944 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a010` | 0.77028 | 0.69908 | 0.91000 | 0.90554 | 0.86944 |
| `HotpotQAHardNegatives` | `m601_conservative_alpha_gate` | 0.76966 | 0.69841 | 0.91150 | 0.90444 | 0.88454 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a000` | 0.74627 | 0.67461 | 0.90400 | 0.88056 | 0.99483 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a0025` | 0.75513 | 0.68349 | 0.90700 | 0.89039 | 0.96262 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a005` | 0.75985 | 0.68877 | 0.90750 | 0.89513 | 0.92966 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a0075` | 0.76669 | 0.69528 | 0.91000 | 0.90226 | 0.89870 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a0125` | 0.77424 | 0.70137 | 0.91250 | 0.90870 | 0.84218 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a015` | 0.77557 | 0.70272 | 0.91550 | 0.91197 | 0.81697 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a0175` | 0.77570 | 0.70300 | 0.91650 | 0.91360 | 0.79383 |
| `HotpotQAHardNegatives` | `m549u_active_locked_bm25_zblend_a020` | 0.77650 | 0.70410 | 0.91550 | 0.91491 | 0.77244 |
| `SCIDOCS` | `exact_dense` | 0.22582 | 0.16016 | 0.49568 | 0.37978 | 1.00000 |
| `SCIDOCS` | `m549_tail768` | 0.22582 | 0.16020 | 0.49588 | 0.38046 | 0.99525 |
| `SCIDOCS` | `m549u_active_locked` | 0.22582 | 0.16020 | 0.49588 | 0.38046 | 0.99525 |
| `SCIDOCS` | `bm25` | 0.14486 | 0.09828 | 0.33808 | 0.26343 | 0.35298 |
| `SCIDOCS` | `m549_bm25_zblend_a010` | 0.22498 | 0.16043 | 0.49640 | 0.37882 | 0.89515 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a010` | 0.22498 | 0.16043 | 0.49640 | 0.37882 | 0.89515 |
| `SCIDOCS` | `m601_conservative_alpha_gate` | 0.22556 | 0.16108 | 0.49700 | 0.38054 | 0.90545 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a000` | 0.22572 | 0.16019 | 0.49588 | 0.38046 | 0.99525 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a0025` | 0.22665 | 0.16095 | 0.49648 | 0.37976 | 0.96970 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a005` | 0.22601 | 0.16093 | 0.49633 | 0.37983 | 0.94354 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a0075` | 0.22522 | 0.16066 | 0.49620 | 0.37895 | 0.91851 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a0125` | 0.22393 | 0.15993 | 0.49440 | 0.37867 | 0.87197 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a015` | 0.22300 | 0.15887 | 0.49440 | 0.37634 | 0.85022 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a0175` | 0.22116 | 0.15752 | 0.49273 | 0.37409 | 0.83038 |
| `SCIDOCS` | `m549u_active_locked_bm25_zblend_a020` | 0.21993 | 0.15620 | 0.48813 | 0.37184 | 0.81197 |
| `TRECCOVID` | `exact_dense` | 0.75076 | 0.12258 | 0.15929 | 0.88667 | 1.00000 |
| `TRECCOVID` | `m549_tail768` | 0.75015 | 0.12250 | 0.15906 | 0.88667 | 0.99520 |
| `TRECCOVID` | `m549u_active_locked` | 0.75015 | 0.12250 | 0.15906 | 0.88667 | 0.99520 |
| `TRECCOVID` | `bm25` | 0.58322 | 0.06346 | 0.09679 | 0.79648 | 0.21840 |
| `TRECCOVID` | `m549_bm25_zblend_a010` | 0.80770 | 0.13724 | 0.16803 | 0.92667 | 0.83740 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a010` | 0.80770 | 0.13724 | 0.16803 | 0.92667 | 0.83740 |
| `TRECCOVID` | `m601_conservative_alpha_gate` | 0.80945 | 0.13700 | 0.16783 | 0.92667 | 0.84240 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a000` | 0.75015 | 0.12250 | 0.15906 | 0.88667 | 0.99520 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a0025` | 0.76917 | 0.12721 | 0.16141 | 0.88833 | 0.95380 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a005` | 0.78693 | 0.13098 | 0.16364 | 0.90167 | 0.91160 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a0075` | 0.80288 | 0.13440 | 0.16587 | 0.92500 | 0.87460 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a0125` | 0.81222 | 0.13897 | 0.16904 | 0.94000 | 0.80380 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a015` | 0.81843 | 0.14017 | 0.16998 | 0.94000 | 0.77820 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a0175` | 0.82043 | 0.14056 | 0.16994 | 0.94000 | 0.75220 |
| `TRECCOVID` | `m549u_active_locked_bm25_zblend_a020` | 0.81547 | 0.14061 | 0.16982 | 0.93667 | 0.72820 |
| `Touche2020Retrieval.v3` | `exact_dense` | 0.63097 | 0.41328 | 0.66478 | 0.94218 | 1.00000 |
| `Touche2020Retrieval.v3` | `m549_tail768` | 0.63197 | 0.41324 | 0.66515 | 0.94218 | 0.99551 |
| `Touche2020Retrieval.v3` | `m549u_active_locked` | 0.63197 | 0.41324 | 0.66515 | 0.94218 | 0.99551 |
| `Touche2020Retrieval.v3` | `bm25` | 0.69239 | 0.38499 | 0.59603 | 0.94473 | 0.34469 |
| `Touche2020Retrieval.v3` | `m549_bm25_zblend_a010` | 0.70324 | 0.46963 | 0.71370 | 0.96939 | 0.86122 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a010` | 0.70324 | 0.46963 | 0.71370 | 0.96939 | 0.86122 |
| `Touche2020Retrieval.v3` | `m601_conservative_alpha_gate` | 0.70117 | 0.46544 | 0.70801 | 0.96939 | 0.87531 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a000` | 0.63197 | 0.41324 | 0.66515 | 0.94218 | 0.99551 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a0025` | 0.65905 | 0.43195 | 0.67887 | 0.94218 | 0.95837 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a005` | 0.68114 | 0.44930 | 0.69285 | 0.95238 | 0.92082 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a0075` | 0.69570 | 0.46087 | 0.70193 | 0.95918 | 0.89020 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a0125` | 0.71380 | 0.47736 | 0.71757 | 0.96939 | 0.83878 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a015` | 0.71584 | 0.48183 | 0.72252 | 0.96599 | 0.81327 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a0175` | 0.72548 | 0.48767 | 0.72791 | 0.97959 | 0.79184 |
| `Touche2020Retrieval.v3` | `m549u_active_locked_bm25_zblend_a020` | 0.73148 | 0.49280 | 0.73070 | 0.98980 | 0.77143 |

## Audit Manifest

- Schema: `m601_stage2_audit_v1`
- Score normalization: per-query z-score over full sampled document set.
- Split strategy: deterministic per-task query-id shuffle.
- Per-dataset alpha tuning: disabled.
