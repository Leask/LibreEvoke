# M711 Missed Target Feature Profile

M711 compares atoms captured by b384, target atoms missed by b384, and non-target atoms selected by b384. It is a no-training feature attribution audit.

## Eval Group Counts

| Group | Count | Rank mean | Rank p50 | Rank p90 | In query mean | Boundary mean | Abs vote mean | Score weight mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `captured_target` | 3657 | 119.9 | 88.0 | 290.0 | 0.251846 | 0.146021 | 0.383921 | 4.903971 |
| `missed_target` | 1560 | 758.8 | 691.5 | 1210.0 | 0.071154 | 0.014744 | 0.055731 | 0.770416 |
| `selected_non_target` | 52407 | 197.6 | 199.0 | 348.0 | 0.168756 | 0.086382 | 0.206796 | 2.782970 |
| `visible_target` | 5217 | 310.9 | 174.0 | 859.4 | 0.197815 | 0.106766 | 0.285785 | 3.667945 |

## Eval Largest Missed-vs-NonTarget Feature Gaps

| Feature | Missed target mean | Selected non-target mean | Delta |
| --- | ---: | ---: | ---: |
| `candidate_rank` | 758.816026 | 197.568836 | 561.247189 |
| `score_weight_sum` | 0.770416 | 2.782970 | -2.012554 |
| `vote_count_log` | 2.174321 | 3.188711 | -1.014390 |
| `candidate_rank_frac` | 0.494021 | 0.128626 | 0.365395 |
| `abs_vote_sum` | 0.055731 | 0.206796 | -0.151065 |
| `signed_vote_sum` | 0.055731 | 0.206796 | -0.151065 |
| `in_query` | 0.071154 | 0.168756 | -0.097602 |
| `boundary_atom` | 0.014744 | 0.086382 | -0.071638 |
| `same_sign_vote_sum` | 0.004603 | 0.047947 | -0.043343 |
| `max_abs_impact` | 0.087106 | 0.096868 | -0.009762 |
| `query_abs_impact` | 0.004267 | 0.010455 | -0.006188 |
| `boundary_abs_impact` | 0.001051 | 0.006371 | -0.005320 |

## Train Group Counts

| Group | Count | Rank mean | Rank p50 | Rank p90 | In query mean | Boundary mean | Abs vote mean | Score weight mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `captured_target` | 6704 | 121.3 | 87.0 | 298.0 | 0.247464 | 0.149016 | 0.375702 | 4.816174 |
| `missed_target` | 2849 | 759.2 | 682.0 | 1235.2 | 0.062127 | 0.012285 | 0.055721 | 0.772169 |
| `selected_non_target` | 90448 | 197.8 | 199.0 | 348.0 | 0.168119 | 0.086746 | 0.206767 | 2.785136 |
| `visible_target` | 9553 | 311.5 | 175.0 | 842.0 | 0.192191 | 0.108238 | 0.280274 | 3.610126 |

## Train Largest Missed-vs-NonTarget Feature Gaps

| Feature | Missed target mean | Selected non-target mean | Delta |
| --- | ---: | ---: | ---: |
| `candidate_rank` | 759.171288 | 197.775672 | 561.395616 |
| `score_weight_sum` | 0.772169 | 2.785136 | -2.012967 |
| `vote_count_log` | 2.166013 | 3.189808 | -1.023795 |
| `candidate_rank_frac` | 0.494252 | 0.128760 | 0.365492 |
| `abs_vote_sum` | 0.055721 | 0.206767 | -0.151046 |
| `signed_vote_sum` | 0.055721 | 0.206767 | -0.151046 |
| `in_query` | 0.062127 | 0.168119 | -0.105992 |
| `boundary_atom` | 0.012285 | 0.086746 | -0.074461 |
| `same_sign_vote_sum` | 0.003869 | 0.047960 | -0.044091 |
| `max_abs_impact` | 0.086656 | 0.096705 | -0.010048 |
| `query_abs_impact` | 0.003763 | 0.010416 | -0.006653 |
| `boundary_abs_impact` | 0.000862 | 0.006419 | -0.005557 |

## All Group Counts

| Group | Count | Rank mean | Rank p50 | Rank p90 | In query mean | Boundary mean | Abs vote mean | Score weight mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `captured_target` | 10361 | 120.8 | 88.0 | 295.0 | 0.249011 | 0.147959 | 0.378603 | 4.847162 |
| `missed_target` | 4409 | 759.0 | 685.0 | 1225.2 | 0.065321 | 0.013155 | 0.055725 | 0.771549 |
| `selected_non_target` | 142855 | 197.7 | 199.0 | 348.0 | 0.168353 | 0.086612 | 0.206777 | 2.784341 |
| `visible_target` | 14770 | 311.3 | 174.0 | 850.0 | 0.194177 | 0.107718 | 0.282220 | 3.630549 |

## All Largest Missed-vs-NonTarget Feature Gaps

| Feature | Missed target mean | Selected non-target mean | Delta |
| --- | ---: | ---: | ---: |
| `candidate_rank` | 759.045589 | 197.699793 | 561.345795 |
| `score_weight_sum` | 0.771549 | 2.784341 | -2.012793 |
| `vote_count_log` | 2.168952 | 3.189406 | -1.020453 |
| `candidate_rank_frac` | 0.494170 | 0.128711 | 0.365460 |
| `abs_vote_sum` | 0.055725 | 0.206777 | -0.151053 |
| `signed_vote_sum` | 0.055725 | 0.206777 | -0.151053 |
| `in_query` | 0.065321 | 0.168353 | -0.103032 |
| `boundary_atom` | 0.013155 | 0.086612 | -0.073457 |
| `same_sign_vote_sum` | 0.004129 | 0.047955 | -0.043826 |
| `max_abs_impact` | 0.086815 | 0.096765 | -0.009949 |
| `query_abs_impact` | 0.003941 | 0.010430 | -0.006489 |
| `boundary_abs_impact` | 0.000929 | 0.006401 | -0.005473 |

## Dataset Counts

| Dataset | Captured target | Missed target | Selected non-target | Missed rank p50 |
| --- | ---: | ---: | ---: | ---: |
| `arguana` | 2518 | 1409 | 35882 | 724.0 |
| `cqadupstack` | 2663 | 960 | 35353 | 647.5 |
| `fiqa` | 2691 | 1001 | 35709 | 664.0 |
| `scidocs` | 2489 | 1039 | 35911 | 689.0 |

## Interpretation

M711 profiles b384 compression failure: eval captured targets 3657, missed visible targets 1560, selected non-targets 52407. Missed targets have median candidate rank 691.5 vs selected non-target rank 199.0; the next compiler needs features that distinguish deep visible target atoms from high-ranked non-target atoms.
