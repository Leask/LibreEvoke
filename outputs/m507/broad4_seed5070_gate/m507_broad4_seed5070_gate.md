# M507 Learned Admission Gate

M507 trains qrels-free linear gates from posting-available features to
fit dense-teacher score shape.  Qrels are used only for heldout
reporting.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Prefixes: base `256`, mid `512`, high `768`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch | Gen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.47285 | 0.61889 | 0.52645 | 0.25796 | 0.99720 | 1.00000 | 1.00000 | 0.00000 |
| `teacher_row_int8_dense` | 0.47167 | 0.61893 | 0.52651 | 0.25789 | 1.00000 | 1.00000 | 1.00000 | 0.00000 |
| `m507_rotation_residual_hand_count` | 0.46447 | 0.59043 | 0.52077 | 0.24399 | 0.81110 | 0.88300 | 0.59981 | 0.00000 |
| `m507_rotation_residual_full_admit_hand_budget` | 0.46170 | 0.60015 | 0.51035 | 0.24368 | 0.83660 | 0.93010 | 0.59981 | 0.76267 |
| `m507_rotation_residual_full_rerank_p768` | 0.46170 | 0.60015 | 0.51035 | 0.24368 | 0.83660 | 0.93010 | 0.76267 | 0.76267 |
| `m507_rotation_residual_fixed_p768` | 0.45924 | 0.59743 | 0.51596 | 0.24192 | 0.83760 | 0.93010 | 0.76267 | 0.00000 |
| `m507_rotation_residual_support_admit_hand_budget` | 0.45198 | 0.53793 | 0.50189 | 0.23391 | 0.65060 | 0.69300 | 0.59981 | 0.76267 |
| `m507_rotation_residual_fixed_p512` | 0.45195 | 0.59129 | 0.51512 | 0.23588 | 0.80470 | 0.88580 | 0.68724 | 0.00000 |
| `m507_rotation_residual_fixed_p256` | 0.45187 | 0.57983 | 0.52994 | 0.23468 | 0.72710 | 0.78690 | 0.54457 | 0.00000 |
| `m507_structural_fixed_p256` | 0.39992 | 0.52809 | 0.45904 | 0.21367 | 0.61450 | 0.65390 | 0.55429 | 0.00000 |

## Learned Gate Rows

| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `m507_rotation_residual_support_admit_hand_budget` | 0.41187 | 0.93440 | 0.99920 | 0.96590 | 0.99993 |
| `ArguAna` | `m507_rotation_residual_full_admit_hand_budget` | 0.41255 | 0.93120 | 1.00000 | 0.96590 | 0.99993 |
| `ArguAna` | `m507_rotation_residual_full_rerank_p768` | 0.41255 | 0.93120 | 1.00000 | 0.99993 | 0.99993 |
| `FiQA2018` | `m507_rotation_residual_support_admit_hand_budget` | 0.48088 | 0.19760 | 0.19760 | 0.38287 | 0.72064 |
| `FiQA2018` | `m507_rotation_residual_full_admit_hand_budget` | 0.52207 | 0.86920 | 0.98480 | 0.38287 | 0.72064 |
| `FiQA2018` | `m507_rotation_residual_full_rerank_p768` | 0.52207 | 0.86920 | 0.98480 | 0.72064 | 0.72064 |
| `SCIDOCS` | `m507_rotation_residual_support_admit_hand_budget` | 0.19689 | 0.78600 | 0.83840 | 0.67050 | 0.95017 |
| `SCIDOCS` | `m507_rotation_residual_full_admit_hand_budget` | 0.19782 | 0.86160 | 0.99880 | 0.67050 | 0.95017 |
| `SCIDOCS` | `m507_rotation_residual_full_rerank_p768` | 0.19782 | 0.86160 | 0.99880 | 0.95017 | 0.95017 |
| `TRECCOVID` | `m507_rotation_residual_support_admit_hand_budget` | 0.71828 | 0.68440 | 0.73680 | 0.37995 | 0.37995 |
| `TRECCOVID` | `m507_rotation_residual_full_admit_hand_budget` | 0.71438 | 0.68440 | 0.73680 | 0.37995 | 0.37995 |
| `TRECCOVID` | `m507_rotation_residual_full_rerank_p768` | 0.71438 | 0.68440 | 0.73680 | 0.37995 | 0.37995 |
