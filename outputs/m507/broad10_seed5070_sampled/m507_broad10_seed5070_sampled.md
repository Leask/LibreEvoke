# M507 Learned Admission Gate

M507 trains qrels-free linear gates from posting-available features to
fit dense-teacher score shape.  Qrels are used only for heldout
reporting.

## Config

- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Prefixes: base `256`, mid `512`, high `768`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch | Gen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher_row_int8_dense` | 0.57712 | 0.75570 | 0.65394 | 0.44392 | 1.00000 | 1.00000 | 1.00000 | 0.00000 |
| `exact_materialized_dense` | 0.57617 | 0.75568 | 0.65174 | 0.44203 | 0.99648 | 1.00000 | 1.00000 | 0.00000 |
| `m507_rotation_residual_full_admit_hand_budget` | 0.55028 | 0.70475 | 0.62560 | 0.41207 | 0.79480 | 0.90616 | 0.47537 | 0.64702 |
| `m507_rotation_residual_full_rerank_p768` | 0.55028 | 0.70475 | 0.62560 | 0.41207 | 0.79480 | 0.90616 | 0.64702 | 0.64702 |
| `m507_rotation_residual_fixed_p768` | 0.54942 | 0.70722 | 0.62524 | 0.40923 | 0.80072 | 0.90616 | 0.64702 | 0.00000 |
| `m507_rotation_residual_hand_count` | 0.54819 | 0.69542 | 0.62448 | 0.40668 | 0.76832 | 0.84620 | 0.47537 | 0.00000 |
| `m507_rotation_residual_fixed_p512` | 0.53281 | 0.67594 | 0.61596 | 0.38927 | 0.76292 | 0.84796 | 0.55225 | 0.00000 |
| `m507_rotation_residual_support_admit_hand_budget` | 0.51230 | 0.59720 | 0.58488 | 0.37747 | 0.52388 | 0.56684 | 0.47537 | 0.64702 |
| `m507_rotation_residual_fixed_p256` | 0.49832 | 0.62259 | 0.58970 | 0.35151 | 0.66436 | 0.71580 | 0.39452 | 0.00000 |
| `m507_structural_fixed_p256` | 0.44622 | 0.57015 | 0.52799 | 0.31812 | 0.56520 | 0.59536 | 0.41076 | 0.00000 |

## Learned Gate Rows

| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `m507_rotation_residual_support_admit_hand_budget` | 0.41187 | 0.93360 | 0.99960 | 0.96931 | 0.99993 |
| `ArguAna` | `m507_rotation_residual_full_admit_hand_budget` | 0.41517 | 0.92720 | 1.00000 | 0.96931 | 0.99993 |
| `ArguAna` | `m507_rotation_residual_full_rerank_p768` | 0.41517 | 0.92720 | 1.00000 | 0.99993 | 0.99993 |
| `CQADupstackGamingRetrieval` | `m507_rotation_residual_support_admit_hand_budget` | 0.63140 | 0.18200 | 0.18200 | 0.48075 | 0.83737 |
| `CQADupstackGamingRetrieval` | `m507_rotation_residual_full_admit_hand_budget` | 0.69005 | 0.80000 | 0.98120 | 0.48075 | 0.83737 |
| `CQADupstackGamingRetrieval` | `m507_rotation_residual_full_rerank_p768` | 0.69005 | 0.80000 | 0.98120 | 0.83737 | 0.83737 |
| `CQADupstackUnixRetrieval` | `m507_rotation_residual_support_admit_hand_budget` | 0.35146 | 0.20440 | 0.20440 | 0.47386 | 0.83721 |
| `CQADupstackUnixRetrieval` | `m507_rotation_residual_full_admit_hand_budget` | 0.36921 | 0.86240 | 0.99600 | 0.47386 | 0.83721 |
| `CQADupstackUnixRetrieval` | `m507_rotation_residual_full_rerank_p768` | 0.36921 | 0.86240 | 0.99600 | 0.83721 | 0.83721 |
| `ClimateFEVERHardNegatives` | `m507_rotation_residual_support_admit_hand_budget` | 0.39819 | 0.35920 | 0.35960 | 0.40776 | 0.73828 |
| `ClimateFEVERHardNegatives` | `m507_rotation_residual_full_admit_hand_budget` | 0.41726 | 0.88800 | 0.99800 | 0.40776 | 0.73828 |
| `ClimateFEVERHardNegatives` | `m507_rotation_residual_full_rerank_p768` | 0.41726 | 0.88800 | 0.99800 | 0.73828 | 0.73828 |
| `FEVERHardNegatives` | `m507_rotation_residual_support_admit_hand_budget` | 0.91219 | 0.79480 | 0.90160 | 0.38983 | 0.38983 |
| `FEVERHardNegatives` | `m507_rotation_residual_full_admit_hand_budget` | 0.94303 | 0.76240 | 0.90160 | 0.38983 | 0.38983 |
| `FEVERHardNegatives` | `m507_rotation_residual_full_rerank_p768` | 0.94303 | 0.76240 | 0.90160 | 0.38983 | 0.38983 |
| `FiQA2018` | `m507_rotation_residual_support_admit_hand_budget` | 0.24617 | 0.01680 | 0.01680 | 0.39171 | 0.74721 |
| `FiQA2018` | `m507_rotation_residual_full_admit_hand_budget` | 0.52025 | 0.86360 | 0.98400 | 0.39171 | 0.74721 |
| `FiQA2018` | `m507_rotation_residual_full_rerank_p768` | 0.52025 | 0.86360 | 0.98400 | 0.74721 | 0.74721 |
| `HotpotQAHardNegatives` | `m507_rotation_residual_support_admit_hand_budget` | 0.67839 | 0.66320 | 0.77160 | 0.34646 | 0.34646 |
| `HotpotQAHardNegatives` | `m507_rotation_residual_full_admit_hand_budget` | 0.67443 | 0.66360 | 0.77160 | 0.34646 | 0.34646 |
| `HotpotQAHardNegatives` | `m507_rotation_residual_full_rerank_p768` | 0.67443 | 0.66360 | 0.77160 | 0.34646 | 0.34646 |
| `SCIDOCS` | `m507_rotation_residual_support_admit_hand_budget` | 0.18823 | 0.75880 | 0.80360 | 0.67022 | 0.95020 |
| `SCIDOCS` | `m507_rotation_residual_full_admit_hand_budget` | 0.18500 | 0.85920 | 1.00000 | 0.67022 | 0.95020 |
| `SCIDOCS` | `m507_rotation_residual_full_rerank_p768` | 0.18500 | 0.85920 | 1.00000 | 0.95020 | 0.95020 |
| `TRECCOVID` | `m507_rotation_residual_support_admit_hand_budget` | 0.71828 | 0.68440 | 0.73680 | 0.37995 | 0.37995 |
| `TRECCOVID` | `m507_rotation_residual_full_admit_hand_budget` | 0.71438 | 0.68440 | 0.73680 | 0.37995 | 0.37995 |
| `TRECCOVID` | `m507_rotation_residual_full_rerank_p768` | 0.71438 | 0.68440 | 0.73680 | 0.37995 | 0.37995 |
| `Touche2020Retrieval.v3` | `m507_rotation_residual_support_admit_hand_budget` | 0.58682 | 0.64160 | 0.69240 | 0.24380 | 0.24380 |
| `Touche2020Retrieval.v3` | `m507_rotation_residual_full_admit_hand_budget` | 0.57405 | 0.63720 | 0.69240 | 0.24380 | 0.24380 |
| `Touche2020Retrieval.v3` | `m507_rotation_residual_full_rerank_p768` | 0.57405 | 0.63720 | 0.69240 | 0.24380 | 0.24380 |
