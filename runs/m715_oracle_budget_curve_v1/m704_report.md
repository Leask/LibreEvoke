# M704 Budgeted Set-Selection Feasibility

M704 tests a label-aware dense-boundary set-selection upper bound over the expanded interface. It still uses no qrels, BM25 objective, reranker, or learned gate.

## Aggregate Best Variants

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.841146 | 0.535156 | 235 | 0 | 0.863368 | 0.982455 | 0.000000 |
| `target_delta_target_b64_s0.1` | 0.839844 | 0.535156 | 234 | 0 | 0.863684 | 0.976129 | 0.000000 |
| `target_delta_target_b32_s0.1` | 0.803385 | 0.535156 | 206 | 0 | 0.867474 | 0.764184 | 0.000000 |
| `target_delta_target_b16_s0.1` | 0.727865 | 0.535156 | 149 | 1 | 0.888105 | 0.413518 | 0.000000 |
| `target_delta_target_b128_s0.05` | 0.723958 | 0.535156 | 145 | 0 | 0.928632 | 0.982455 | 0.000000 |
| `target_delta_target_b64_s0.05` | 0.723958 | 0.535156 | 145 | 0 | 0.928526 | 0.976129 | 0.000000 |
| `target_delta_target_b32_s0.05` | 0.699219 | 0.535156 | 126 | 0 | 0.930316 | 0.764184 | 0.000000 |
| `target_delta_candidate_b128_s0.1` | 0.658854 | 0.535156 | 95 | 0 | 0.951474 | 0.982455 | 0.000000 |
| `target_delta_candidate_b64_s0.1` | 0.656250 | 0.535156 | 93 | 0 | 0.951684 | 0.976129 | 0.000000 |
| `target_delta_target_b8_s0.1` | 0.654948 | 0.535156 | 96 | 4 | 0.908947 | 0.207285 | 0.000000 |
| `target_delta_target_b16_s0.05` | 0.634115 | 0.535156 | 76 | 0 | 0.939895 | 0.413518 | 0.000000 |
| `target_delta_candidate_b32_s0.1` | 0.630208 | 0.535156 | 73 | 0 | 0.954211 | 0.764184 | 0.000000 |
| `target_delta_target_b4_s0.1` | 0.608073 | 0.535156 | 61 | 5 | 0.928526 | 0.103643 | 0.000000 |
| `target_delta_candidate_b128_s0.05` | 0.600260 | 0.535156 | 50 | 0 | 0.974947 | 0.982455 | 0.000000 |

## Gate-Passing Variants

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Min dataset Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `target_delta_candidate_b32_s0.1` | 0.630208 | 0.535156 | 73 | 0 | 0.954211 | 0.951579 | 0.764184 | 0.000000 |
| `target_delta_candidate_b128_s0.05` | 0.600260 | 0.535156 | 50 | 0 | 0.974947 | 0.970947 | 0.982455 | 0.000000 |
| `target_delta_candidate_b64_s0.05` | 0.600260 | 0.535156 | 50 | 0 | 0.974842 | 0.970526 | 0.976129 | 0.000000 |
| `target_delta_candidate_b16_s0.1` | 0.596354 | 0.535156 | 47 | 0 | 0.960737 | 0.957053 | 0.413518 | 0.000000 |
| `target_delta_candidate_b32_s0.05` | 0.593750 | 0.535156 | 45 | 0 | 0.974947 | 0.970947 | 0.764184 | 0.000000 |
| `target_delta_candidate_b16_s0.05` | 0.570312 | 0.535156 | 27 | 0 | 0.978421 | 0.975579 | 0.413518 | 0.000000 |
| `target_delta_candidate_b8_s0.1` | 0.566406 | 0.535156 | 24 | 0 | 0.969895 | 0.965474 | 0.207285 | 0.000000 |
| `target_delta_candidate_b4_s0.1` | 0.561198 | 0.535156 | 21 | 1 | 0.975579 | 0.971368 | 0.103643 | 0.000000 |
| `target_delta_candidate_b8_s0.05` | 0.554688 | 0.535156 | 15 | 0 | 0.983474 | 0.981474 | 0.207285 | 0.000000 |
| `target_delta_target_b2_s0.05` | 0.554688 | 0.535156 | 18 | 3 | 0.969368 | 0.957053 | 0.051821 | 0.000000 |
| `target_delta_candidate_b4_s0.05` | 0.548177 | 0.535156 | 10 | 0 | 0.986526 | 0.982737 | 0.103643 | 0.000000 |
| `target_delta_candidate_b2_s0.1` | 0.548177 | 0.535156 | 11 | 1 | 0.982211 | 0.977263 | 0.051821 | 0.000000 |
| `target_delta_target_b1_s0.05` | 0.546875 | 0.535156 | 11 | 2 | 0.977895 | 0.969684 | 0.025911 | 0.000000 |

## Interpretation

M704 validates budgeted set selection: target_delta_candidate_b32_s0.1 raises pair success 0.535156->0.630208, fixed/regressed 73/0, top95 0.954211, min-dataset top95 0.951579. Train a selector to approximate this oracle next.

## Dataset Best Variants

### arguana

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.856383 | 0.468085 | 73 | 0 | 0.884632 |
| `target_delta_target_b64_s0.1` | 0.851064 | 0.468085 | 72 | 0 | 0.885053 |
| `target_delta_target_b32_s0.1` | 0.792553 | 0.468085 | 61 | 0 | 0.889684 |
| `target_delta_target_b128_s0.05` | 0.702128 | 0.468085 | 44 | 0 | 0.938526 |
| `target_delta_target_b64_s0.05` | 0.702128 | 0.468085 | 44 | 0 | 0.938526 |

### cqadupstack

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b64_s0.1` | 0.872340 | 0.617021 | 48 | 0 | 0.866947 |
| `target_delta_target_b128_s0.1` | 0.872340 | 0.617021 | 48 | 0 | 0.866105 |
| `target_delta_target_b32_s0.1` | 0.829787 | 0.617021 | 40 | 0 | 0.873263 |
| `target_delta_target_b16_s0.1` | 0.776596 | 0.617021 | 31 | 1 | 0.892211 |
| `target_delta_target_b128_s0.05` | 0.755319 | 0.617021 | 26 | 0 | 0.926737 |

### fiqa

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.806122 | 0.607143 | 39 | 0 | 0.868211 |
| `target_delta_target_b64_s0.1` | 0.806122 | 0.607143 | 39 | 0 | 0.868211 |
| `target_delta_target_b32_s0.1` | 0.770408 | 0.607143 | 32 | 0 | 0.872842 |
| `target_delta_target_b16_s0.1` | 0.719388 | 0.607143 | 22 | 0 | 0.895158 |
| `target_delta_target_b128_s0.05` | 0.704082 | 0.607143 | 19 | 0 | 0.932632 |

### scidocs

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.831633 | 0.448980 | 75 | 0 | 0.834526 |
| `target_delta_target_b64_s0.1` | 0.831633 | 0.448980 | 75 | 0 | 0.834526 |
| `target_delta_target_b32_s0.1` | 0.821429 | 0.448980 | 73 | 0 | 0.834105 |
| `target_delta_target_b128_s0.05` | 0.734694 | 0.448980 | 56 | 0 | 0.916632 |
| `target_delta_target_b64_s0.05` | 0.734694 | 0.448980 | 56 | 0 | 0.916632 |

