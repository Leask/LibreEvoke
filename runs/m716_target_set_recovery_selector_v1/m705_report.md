# M705 Budgeted Set Selector

M705 trains a qrels-free selector and impact model to approximate the M704 budgeted set-selection oracle. The eval surface is dev plus test split only.

## Model Stats

| Rows | Positives | Positive share | AUC | Impact MAE |
| ---: | ---: | ---: | ---: | ---: |
| 92160 | 2259 | 0.024512 | 0.845182 | 0.111230 |

## Eval Surface

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `learned_candidate_b64_s0.05` | 0.510000 | 0.520000 | 3 | 6 | 0.960000 | 0.303107 | 0.140234 |
| `learned_candidate_b16_s0.05` | 0.506667 | 0.520000 | 1 | 5 | 0.976842 | 0.117311 | 0.193750 |
| `learned_candidate_b16_s0.1` | 0.506667 | 0.520000 | 2 | 6 | 0.960526 | 0.117311 | 0.193750 |
| `learned_candidate_b32_s0.05` | 0.500000 | 0.520000 | 0 | 6 | 0.968947 | 0.192137 | 0.173437 |
| `learned_candidate_b32_s0.1` | 0.483333 | 0.520000 | 1 | 12 | 0.943684 | 0.192137 | 0.173437 |
| `learned_candidate_b64_s0.1` | 0.476667 | 0.520000 | 3 | 16 | 0.923684 | 0.303107 | 0.140234 |

## Train Surface

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `learned_candidate_b16_s0.1` | 0.574786 | 0.544872 | 16 | 2 | 0.954912 | 0.106475 | 0.192708 |
| `learned_candidate_b32_s0.1` | 0.572650 | 0.544872 | 19 | 6 | 0.934211 | 0.180356 | 0.170833 |
| `learned_candidate_b64_s0.05` | 0.570513 | 0.544872 | 14 | 2 | 0.952632 | 0.287266 | 0.138281 |
| `learned_candidate_b32_s0.05` | 0.568376 | 0.544872 | 12 | 1 | 0.963509 | 0.180356 | 0.170833 |
| `learned_candidate_b16_s0.05` | 0.564103 | 0.544872 | 10 | 1 | 0.975439 | 0.106475 | 0.192708 |
| `learned_candidate_b64_s0.1` | 0.564103 | 0.544872 | 18 | 9 | 0.908070 | 0.287266 | 0.138281 |

## All Surface

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `learned_candidate_b16_s0.1` | 0.548177 | 0.535156 | 18 | 8 | 0.957158 | 0.110882 | 0.193125 |
| `learned_candidate_b64_s0.05` | 0.546875 | 0.535156 | 17 | 8 | 0.955579 | 0.293708 | 0.139063 |
| `learned_candidate_b16_s0.05` | 0.541667 | 0.535156 | 11 | 6 | 0.976000 | 0.110882 | 0.193125 |
| `learned_candidate_b32_s0.05` | 0.541667 | 0.535156 | 12 | 7 | 0.965684 | 0.185147 | 0.171875 |
| `learned_candidate_b32_s0.1` | 0.537760 | 0.535156 | 20 | 18 | 0.938000 | 0.185147 | 0.171875 |
| `learned_candidate_b64_s0.1` | 0.529948 | 0.535156 | 21 | 25 | 0.914316 | 0.293708 | 0.139063 |

## Interpretation

M705 does not pass the eval gate. Best learned_candidate_b64_s0.05 has pair success 0.510000 vs baseline 0.520000, fixed/regressed 3/6, top95 0.960000.
