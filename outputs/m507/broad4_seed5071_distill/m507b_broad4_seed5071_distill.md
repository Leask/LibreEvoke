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
| `exact_materialized_dense` | 0.49704 | 0.60933 | 0.55156 | 0.27273 | 0.99610 | 1.00000 | 1.00000 | 0.00000 |
| `teacher_row_int8_dense` | 0.49689 | 0.60934 | 0.55153 | 0.27270 | 1.00000 | 1.00000 | 1.00000 | 0.00000 |
| `m507_rotation_residual_fixed_p768` | 0.48387 | 0.60225 | 0.53061 | 0.25737 | 0.83730 | 0.93640 | 0.75733 | 0.00000 |
| `m507_rotation_residual_fixed_p512` | 0.48176 | 0.59705 | 0.53894 | 0.25398 | 0.80170 | 0.89090 | 0.68080 | 0.00000 |
| `m507_rotation_residual_hand_count` | 0.47949 | 0.59530 | 0.53068 | 0.25248 | 0.81820 | 0.89610 | 0.59339 | 0.00000 |
| `m507_rotation_residual_full_admit_hand_budget` | 0.47708 | 0.60117 | 0.52778 | 0.25692 | 0.82260 | 0.93640 | 0.59339 | 0.75733 |
| `m507_rotation_residual_full_rerank_p768` | 0.47708 | 0.60117 | 0.52778 | 0.25692 | 0.82260 | 0.93640 | 0.75733 | 0.75733 |
| `m507_rotation_residual_fixed_p256` | 0.47471 | 0.58481 | 0.55068 | 0.24262 | 0.73070 | 0.79850 | 0.53785 | 0.00000 |
| `m507_rotation_residual_support_admit_hand_budget` | 0.46558 | 0.53173 | 0.51625 | 0.23910 | 0.63030 | 0.67080 | 0.59339 | 0.75733 |
| `m507_rotation_residual_support_distill_admit_hand_budget` | 0.46558 | 0.53173 | 0.51625 | 0.23910 | 0.63030 | 0.67080 | 0.59339 | 0.75733 |
| `m507_structural_fixed_p256` | 0.43522 | 0.54712 | 0.50922 | 0.23091 | 0.60970 | 0.65630 | 0.55347 | 0.00000 |

## Learned Gate Rows

| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Gen |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | `m507_rotation_residual_support_admit_hand_budget` | 0.45193 | 0.91880 | 0.99800 | 0.95974 | 0.99981 |
| `ArguAna` | `m507_rotation_residual_full_admit_hand_budget` | 0.45193 | 0.91720 | 1.00000 | 0.95974 | 0.99981 |
| `ArguAna` | `m507_rotation_residual_full_rerank_p768` | 0.45193 | 0.91720 | 1.00000 | 0.99981 | 0.99981 |
| `ArguAna` | `m507_rotation_residual_support_distill_admit_hand_budget` | 0.45193 | 0.91880 | 0.99800 | 0.95974 | 0.99981 |
| `FiQA2018` | `m507_rotation_residual_support_admit_hand_budget` | 0.43652 | 0.16680 | 0.16680 | 0.37343 | 0.70547 |
| `FiQA2018` | `m507_rotation_residual_full_admit_hand_budget` | 0.50682 | 0.86040 | 0.99040 | 0.37343 | 0.70547 |
| `FiQA2018` | `m507_rotation_residual_full_rerank_p768` | 0.50682 | 0.86040 | 0.99040 | 0.70547 | 0.70547 |
| `FiQA2018` | `m507_rotation_residual_support_distill_admit_hand_budget` | 0.43652 | 0.16680 | 0.16680 | 0.37343 | 0.70547 |
| `SCIDOCS` | `m507_rotation_residual_support_admit_hand_budget` | 0.21190 | 0.72120 | 0.76160 | 0.65889 | 0.94253 |
| `SCIDOCS` | `m507_rotation_residual_full_admit_hand_budget` | 0.22089 | 0.84560 | 0.99840 | 0.65889 | 0.94253 |
| `SCIDOCS` | `m507_rotation_residual_full_rerank_p768` | 0.22089 | 0.84560 | 0.99840 | 0.94253 | 0.94253 |
| `SCIDOCS` | `m507_rotation_residual_support_distill_admit_hand_budget` | 0.21190 | 0.72120 | 0.76160 | 0.65889 | 0.94253 |
| `TRECCOVID` | `m507_rotation_residual_support_admit_hand_budget` | 0.76196 | 0.71440 | 0.75680 | 0.38150 | 0.38150 |
| `TRECCOVID` | `m507_rotation_residual_full_admit_hand_budget` | 0.72869 | 0.66720 | 0.75680 | 0.38150 | 0.38150 |
| `TRECCOVID` | `m507_rotation_residual_full_rerank_p768` | 0.72869 | 0.66720 | 0.75680 | 0.38150 | 0.38150 |
| `TRECCOVID` | `m507_rotation_residual_support_distill_admit_hand_budget` | 0.76196 | 0.71440 | 0.75680 | 0.38150 | 0.38150 |
