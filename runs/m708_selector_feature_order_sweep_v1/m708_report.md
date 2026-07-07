# M708 Selector Feature Order Sweep

M708 tests whether existing candidate features contain a simple ordering that recovers M704 target atoms. It uses no training and does not run native reranking.

## Eval Surface

| Variant | Budget | Target visibility | Target recall | Oracle target recall | Negative-only | Oracle overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abs_vote_sum_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `candidate_abs_impact_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `candidate_positive_impact_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `impact_same_support_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `p1_rank_recip_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `positive_minus_negative_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `risk_penalized_support_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `same_minus_opposite_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `same_sign_vote_sum_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `score_weight_sum_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `signed_vote_sum_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `source_count_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `weighted_same_support_b384` | 384 | 0.982671 | 0.537679 | 0.982671 | 0.048033 | 0.594066 |
| `abs_vote_sum_b192` | 192 | 0.982671 | 0.372256 | 0.982671 | 0.064566 | 0.513841 |
| `candidate_abs_impact_b192` | 192 | 0.982671 | 0.372256 | 0.982671 | 0.064566 | 0.513841 |
| `candidate_positive_impact_b192` | 192 | 0.982671 | 0.372256 | 0.982671 | 0.064566 | 0.513841 |

## Train Surface

| Variant | Budget | Target visibility | Target recall | Oracle target recall | Negative-only | Oracle overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abs_vote_sum_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `candidate_abs_impact_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `candidate_positive_impact_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `impact_same_support_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `p1_rank_recip_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `positive_minus_negative_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `risk_penalized_support_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `same_minus_opposite_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `same_sign_vote_sum_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `score_weight_sum_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `signed_vote_sum_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `source_count_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `weighted_same_support_b384` | 384 | 0.985252 | 0.539096 | 0.985252 | 0.047119 | 0.594435 |
| `abs_vote_sum_b192` | 192 | 0.985252 | 0.372485 | 0.985252 | 0.062744 | 0.512759 |
| `candidate_abs_impact_b192` | 192 | 0.985252 | 0.372485 | 0.985252 | 0.062744 | 0.512759 |
| `candidate_positive_impact_b192` | 192 | 0.985252 | 0.372485 | 0.985252 | 0.062744 | 0.512759 |

## All Surface

| Variant | Budget | Target visibility | Target recall | Oracle target recall | Negative-only | Oracle overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abs_vote_sum_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `candidate_abs_impact_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `candidate_positive_impact_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `impact_same_support_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `p1_rank_recip_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `positive_minus_negative_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `risk_penalized_support_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `same_minus_opposite_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `same_sign_vote_sum_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `score_weight_sum_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `signed_vote_sum_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `source_count_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `weighted_same_support_b384` | 384 | 0.984339 | 0.538595 | 0.984339 | 0.047453 | 0.594300 |
| `abs_vote_sum_b192` | 192 | 0.984339 | 0.372404 | 0.984339 | 0.063411 | 0.513155 |
| `candidate_abs_impact_b192` | 192 | 0.984339 | 0.372404 | 0.984339 | 0.063411 | 0.513155 |
| `candidate_positive_impact_b192` | 192 | 0.984339 | 0.372404 | 0.984339 | 0.063411 | 0.513155 |

## Interpretation

M708 finds no simple feature ordering that recovers the M704 target set. Best abs_vote_sum_b384 has target recall 0.537679 vs oracle 0.982671, gap 0.444992, negative-only 0.048033.
