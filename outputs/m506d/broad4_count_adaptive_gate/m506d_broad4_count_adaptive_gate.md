# M506d Adaptive Fanout

M506d evaluates a qrels-free count-adaptive prefix policy on top of
the M506b support head and fixed structural dense-tail scorer.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Teacher surface: `row_int8`
- Variants: `rotation_residual`
- Prefixes: base `256`, mid `512`, high `768`
- Thresholds: mid `0.3`, high `0.2`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_materialized_dense` | 0.48830 | 0.63787 | 0.54019 | 0.26538 | 0.99810 | 1.00000 | 1.00000 |
| `teacher_row_int8_dense` | 0.48652 | 0.63791 | 0.54017 | 0.26537 | 1.00000 | 1.00000 | 1.00000 |
| `m506d_rotation_residual_fixed_p768` | 0.45429 | 0.62612 | 0.50923 | 0.23673 | 0.83720 | 0.92310 | 0.75928 |
| `m506d_rotation_residual_fixed_p512` | 0.44975 | 0.61200 | 0.50298 | 0.23281 | 0.80240 | 0.87810 | 0.68337 |
| `m506d_rotation_residual_adaptive_count` | 0.44842 | 0.60903 | 0.50776 | 0.22978 | 0.80930 | 0.87460 | 0.59675 |
| `m506d_rotation_residual_fixed_p256` | 0.43014 | 0.60010 | 0.50109 | 0.22061 | 0.72630 | 0.78160 | 0.54143 |
| `m506d_structural_fixed_p256` | 0.41189 | 0.55588 | 0.47362 | 0.20326 | 0.62420 | 0.66320 | 0.55438 |

## Per Task Adaptive Rows

| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Prefix Hist |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `ArguAna` | `m506d_rotation_residual_adaptive_count` | 0.39444 | 0.93640 | 0.99960 | 0.96708 | `{'256': 25}` |
| `FiQA2018` | `m506d_rotation_residual_adaptive_count` | 0.44464 | 0.79440 | 0.85120 | 0.37858 | `{'256': 25}` |
| `SCIDOCS` | `m506d_rotation_residual_adaptive_count` | 0.20681 | 0.84400 | 0.94200 | 0.66067 | `{'256': 25}` |
| `TRECCOVID` | `m506d_rotation_residual_adaptive_count` | 0.74778 | 0.66240 | 0.70560 | 0.38065 | `{'768': 25}` |
