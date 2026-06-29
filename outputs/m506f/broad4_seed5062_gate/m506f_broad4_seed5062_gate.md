# M506f Rank Agreement Fanout

M506f calibrates count thresholds from train-query agreement between
the route ranking and dense-teacher TopK. Qrels are used only for
heldout reporting.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Prefixes: base `256`, mid `512`, high `768`
- Agreement K: `100`
- Agreement gap: `0.03`
- Max calibrated touch: `0.65`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher_row_int8_dense` | 0.46462 | 0.58257 | 0.53588 | 0.22951 | 1.00000 | 1.00000 | 1.00000 |
| `exact_materialized_dense` | 0.46461 | 0.58254 | 0.53629 | 0.22992 | 0.99610 | 1.00000 | 1.00000 |
| `m506f_rotation_residual_fixed_p768` | 0.45285 | 0.57231 | 0.52387 | 0.21822 | 0.83470 | 0.92280 | 0.75818 |
| `m506f_rotation_residual_hand_count` | 0.45246 | 0.57631 | 0.52231 | 0.21885 | 0.81150 | 0.87850 | 0.59705 |
| `m506f_rotation_residual_rank_agreement_count` | 0.45222 | 0.57595 | 0.52909 | 0.21820 | 0.81880 | 0.89820 | 0.65941 |
| `m506f_rotation_residual_fixed_p512` | 0.45156 | 0.56869 | 0.53485 | 0.21485 | 0.79840 | 0.87610 | 0.68362 |
| `m506f_rotation_residual_fixed_p256` | 0.42581 | 0.56685 | 0.53148 | 0.20918 | 0.73040 | 0.78740 | 0.54270 |
| `m506f_structural_fixed_p256` | 0.37460 | 0.52670 | 0.48006 | 0.17253 | 0.60170 | 0.63840 | 0.55523 |

## Per Task Rank Gate Rows

| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Prefix Hist | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `ArguAna` | `m506f_rotation_residual_rank_agreement_count` | 0.38418 | 0.92800 | 0.99960 | 0.96578 | `{'256': 25}` | `high<0.01 mid<0.01` |
| `FiQA2018` | `m506f_rotation_residual_rank_agreement_count` | 0.43541 | 0.85280 | 0.97120 | 0.64686 | `{'512': 12, '768': 13}` | `high<0.378805 mid<0.419324` |
| `SCIDOCS` | `m506f_rotation_residual_rank_agreement_count` | 0.20314 | 0.85880 | 0.95080 | 0.66856 | `{'256': 25}` | `high<0.01 mid<0.01` |
| `TRECCOVID` | `m506f_rotation_residual_rank_agreement_count` | 0.78616 | 0.63560 | 0.67120 | 0.35644 | `{'256': 2, '768': 23}` | `high<0.160945 mid<0.160945` |
