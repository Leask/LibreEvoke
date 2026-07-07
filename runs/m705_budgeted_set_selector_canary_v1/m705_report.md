# M705 Budgeted Set Selector

M705 trains a qrels-free selector and impact model to approximate the M704 budgeted set-selection oracle. The eval surface is dev plus test split only.

## Model Stats

| Rows | Positives | Positive share | AUC | Impact MAE |
| ---: | ---: | ---: | ---: | ---: |
| 388608 | 9553 | 0.024583 | 0.829882 | 0.110391 |

## Eval Surface

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `learned_predicted_b192_s0.01` | 0.563734 | 0.561041 | 12 | 9 | 0.959625 | 0.518742 | 0.091039 |
| `learned_candidate_b48_s0.05` | 0.563734 | 0.561041 | 17 | 14 | 0.958688 | 0.241853 | 0.163670 |
| `learned_predicted_b24_s0.01` | 0.562837 | 0.561041 | 8 | 6 | 0.980101 | 0.153701 | 0.194635 |
| `learned_predicted_b192_s0.005` | 0.562837 | 0.561041 | 8 | 6 | 0.977722 | 0.518742 | 0.091039 |
| `learned_candidate_b192_s0.02` | 0.562837 | 0.561041 | 9 | 7 | 0.967844 | 0.518742 | 0.091039 |
| `learned_candidate_b48_s0.005` | 0.561939 | 0.561041 | 3 | 2 | 0.992790 | 0.241853 | 0.163670 |
| `learned_candidate_b96_s0.005` | 0.561939 | 0.561041 | 3 | 2 | 0.990916 | 0.365982 | 0.124715 |
| `learned_candidate_b24_s0.02` | 0.561939 | 0.561041 | 5 | 4 | 0.985076 | 0.153701 | 0.194635 |
| `learned_predicted_b48_s0.005` | 0.561939 | 0.561041 | 7 | 6 | 0.985220 | 0.241853 | 0.163670 |
| `learned_predicted_b96_s0.01` | 0.561939 | 0.561041 | 10 | 9 | 0.967195 | 0.365982 | 0.124715 |
| `learned_predicted_b48_s0.02` | 0.561939 | 0.561041 | 17 | 16 | 0.954146 | 0.241853 | 0.163670 |
| `learned_candidate_b24_s0.01` | 0.561041 | 0.561041 | 3 | 3 | 0.992069 | 0.153701 | 0.194635 |

## Train Surface

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `learned_predicted_b48_s0.02` | 0.535457 | 0.529805 | 30 | 19 | 0.954982 | 0.246700 | 0.155962 |
| `learned_predicted_b96_s0.005` | 0.533916 | 0.529805 | 13 | 5 | 0.982276 | 0.370875 | 0.121665 |
| `learned_candidate_b48_s0.05` | 0.532888 | 0.529805 | 24 | 18 | 0.958311 | 0.246700 | 0.155962 |
| `learned_candidate_b96_s0.01` | 0.532374 | 0.529805 | 10 | 5 | 0.985355 | 0.370875 | 0.121665 |
| `learned_candidate_b96_s0.02` | 0.532374 | 0.529805 | 15 | 10 | 0.975328 | 0.370875 | 0.121665 |
| `learned_predicted_b48_s0.01` | 0.532374 | 0.529805 | 17 | 12 | 0.975411 | 0.246700 | 0.155962 |
| `learned_candidate_b24_s0.01` | 0.531860 | 0.529805 | 6 | 2 | 0.992178 | 0.154909 | 0.183136 |
| `learned_candidate_b24_s0.005` | 0.531346 | 0.529805 | 3 | 0 | 0.995465 | 0.154909 | 0.183136 |
| `learned_predicted_b24_s0.005` | 0.531346 | 0.529805 | 6 | 3 | 0.989390 | 0.154909 | 0.183136 |
| `learned_candidate_b48_s0.01` | 0.531346 | 0.529805 | 8 | 5 | 0.989390 | 0.246700 | 0.155962 |
| `learned_predicted_b192_s0.005` | 0.531346 | 0.529805 | 12 | 9 | 0.979072 | 0.524340 | 0.090127 |
| `learned_predicted_b48_s0.005` | 0.530832 | 0.529805 | 9 | 7 | 0.986145 | 0.246700 | 0.155962 |

## All Surface

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `learned_predicted_b48_s0.02` | 0.545098 | 0.541176 | 47 | 35 | 0.954676 | 0.244985 | 0.158782 |
| `learned_candidate_b48_s0.05` | 0.544118 | 0.541176 | 41 | 32 | 0.958449 | 0.244985 | 0.158782 |
| `learned_predicted_b96_s0.005` | 0.543464 | 0.541176 | 19 | 12 | 0.982034 | 0.369144 | 0.122781 |
| `learned_predicted_b192_s0.005` | 0.542810 | 0.541176 | 20 | 15 | 0.978578 | 0.522359 | 0.090461 |
| `learned_predicted_b48_s0.01` | 0.542810 | 0.541176 | 25 | 20 | 0.974990 | 0.244985 | 0.158782 |
| `learned_predicted_b192_s0.01` | 0.542810 | 0.541176 | 35 | 30 | 0.961192 | 0.522359 | 0.090461 |
| `learned_candidate_b24_s0.01` | 0.542484 | 0.541176 | 9 | 5 | 0.992138 | 0.154482 | 0.187343 |
| `learned_candidate_b96_s0.02` | 0.542484 | 0.541176 | 21 | 17 | 0.974674 | 0.369144 | 0.122781 |
| `learned_candidate_b192_s0.02` | 0.542484 | 0.541176 | 26 | 22 | 0.968500 | 0.522359 | 0.090461 |
| `learned_predicted_b24_s0.005` | 0.542157 | 0.541176 | 9 | 6 | 0.988972 | 0.154482 | 0.187343 |
| `learned_candidate_b48_s0.01` | 0.542157 | 0.541176 | 12 | 9 | 0.989052 | 0.244985 | 0.158782 |
| `learned_candidate_b96_s0.01` | 0.542157 | 0.541176 | 13 | 10 | 0.985068 | 0.369144 | 0.122781 |

## Interpretation

M705 does not pass the eval gate. Best learned_predicted_b192_s0.01 has pair success 0.563734 vs baseline 0.561041, fixed/regressed 12/9, top95 0.959625.
