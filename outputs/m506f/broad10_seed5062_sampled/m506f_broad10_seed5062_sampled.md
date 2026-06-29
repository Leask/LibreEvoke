# M506f Rank Agreement Fanout

M506f calibrates count thresholds from train-query agreement between
the route ranking and dense-teacher TopK. Qrels are used only for
heldout reporting.

## Config

- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Prefixes: base `256`, mid `512`, high `768`
- Agreement K: `100`
- Agreement gap: `0.03`
- Max calibrated touch: `0.65`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.55000 | 0.71905 | 0.63344 | 0.41006 | 0.99608 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.54998 | 0.71907 | 0.63308 | 0.40987 | 1.00000 | 1.00000 | 1.00000 |
| `m506f_rotation_residual_fixed_p768` | 0.50778 | 0.68397 | 0.59269 | 0.36061 | 0.79648 | 0.89860 | 0.64421 |
| `m506f_rotation_residual_hand_count` | 0.49956 | 0.66154 | 0.58598 | 0.35247 | 0.76016 | 0.83376 | 0.47409 |
| `m506f_rotation_residual_fixed_p512` | 0.49713 | 0.67137 | 0.58844 | 0.34827 | 0.75432 | 0.83836 | 0.55034 |
| `m506f_rotation_residual_rank_agreement_count` | 0.49711 | 0.66355 | 0.58358 | 0.34813 | 0.75948 | 0.84552 | 0.53849 |
| `m506f_rotation_residual_fixed_p256` | 0.46188 | 0.60927 | 0.56445 | 0.32480 | 0.65240 | 0.70224 | 0.39368 |
| `m506f_structural_fixed_p256` | 0.39706 | 0.53972 | 0.49705 | 0.26185 | 0.55556 | 0.58468 | 0.41155 |

## Per Task Rank Gate Rows

| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Prefix Hist | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `ArguAna` | `m506f_rotation_residual_rank_agreement_count` | 0.38418 | 0.92800 | 1.00000 | 0.96922 | `{'256': 25}` | `high<0.01 mid<0.01` |
| `CQADupstackGamingRetrieval` | `m506f_rotation_residual_rank_agreement_count` | 0.46877 | 0.76280 | 0.87360 | 0.60216 | `{'256': 12, '512': 13}` | `high<0.424693 mid<0.486225` |
| `CQADupstackUnixRetrieval` | `m506f_rotation_residual_rank_agreement_count` | 0.34104 | 0.80800 | 0.91960 | 0.63604 | `{'256': 7, '512': 17, '768': 1}` | `high<0.43 mid<0.479882` |
| `ClimateFEVERHardNegatives` | `m506f_rotation_residual_rank_agreement_count` | 0.27976 | 0.87080 | 0.98480 | 0.61170 | `{'512': 25}` | `high<0.357896 mid<0.479544` |
| `FEVERHardNegatives` | `m506f_rotation_residual_rank_agreement_count` | 0.80595 | 0.75120 | 0.85880 | 0.38763 | `{'768': 25}` | `high<0.176765 mid<0.176765` |
| `FiQA2018` | `m506f_rotation_residual_rank_agreement_count` | 0.44114 | 0.84760 | 0.96000 | 0.65112 | `{'512': 16, '768': 9}` | `high<0.380271 mid<0.427912` |
| `HotpotQAHardNegatives` | `m506f_rotation_residual_rank_agreement_count` | 0.67724 | 0.66240 | 0.77000 | 0.34666 | `{'768': 25}` | `high<0.135794 mid<0.135794` |
| `SCIDOCS` | `m506f_rotation_residual_rank_agreement_count` | 0.20482 | 0.83840 | 0.91440 | 0.67655 | `{'256': 25}` | `high<0.01 mid<0.01` |
| `TRECCOVID` | `m506f_rotation_residual_rank_agreement_count` | 0.78616 | 0.63560 | 0.67120 | 0.35644 | `{'256': 2, '768': 23}` | `high<0.160945 mid<0.160945` |
| `Touche2020Retrieval.v3` | `m506f_rotation_residual_rank_agreement_count` | 0.58200 | 0.49000 | 0.50280 | 0.14743 | `{'256': 16, '768': 9}` | `high<0.09461 mid<0.09461` |
