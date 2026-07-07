# M704 Budgeted Set-Selection Feasibility

M704 tests a label-aware dense-boundary set-selection upper bound over the expanded interface. It still uses no qrels, BM25 objective, reranker, or learned gate.

## Aggregate Best Variants

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `safe_fill_delta_target_b96_s0.1` | 0.828758 | 0.541176 | 880 | 0 | 0.851893 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b192_s0.1` | 0.827778 | 0.541176 | 877 | 0 | 0.852078 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b384_s0.1` | 0.827778 | 0.541176 | 877 | 0 | 0.851946 | 0.984462 | 0.000000 |
| `target_delta_target_b192_s0.1` | 0.824837 | 0.541176 | 868 | 0 | 0.855481 | 0.984462 | 0.000000 |
| `target_delta_target_b384_s0.1` | 0.824837 | 0.541176 | 868 | 0 | 0.855481 | 0.984462 | 0.000000 |
| `target_delta_target_b96_s0.1` | 0.824837 | 0.541176 | 868 | 0 | 0.855481 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b48_s0.1` | 0.821242 | 0.541176 | 857 | 0 | 0.853740 | 0.933613 | 0.000000 |
| `target_delta_target_b48_s0.1` | 0.819935 | 0.541176 | 853 | 0 | 0.855982 | 0.933613 | 0.000000 |
| `safe_fill_delta_target_b384_s0.05` | 0.715033 | 0.541176 | 532 | 0 | 0.922016 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b96_s0.05` | 0.714052 | 0.541176 | 529 | 0 | 0.922174 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b192_s0.05` | 0.714052 | 0.541176 | 529 | 0 | 0.922068 | 0.984462 | 0.000000 |
| `target_delta_target_b192_s0.05` | 0.711111 | 0.541176 | 520 | 0 | 0.924337 | 0.984462 | 0.000000 |
| `target_delta_target_b384_s0.05` | 0.711111 | 0.541176 | 520 | 0 | 0.924337 | 0.984462 | 0.000000 |
| `target_delta_target_b96_s0.05` | 0.711111 | 0.541176 | 520 | 0 | 0.924337 | 0.984462 | 0.000000 |

## Gate-Passing Variants

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Min dataset Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `safe_fill_delta_target_b384_s0.02` | 0.617647 | 0.541176 | 234 | 0 | 0.967023 | 0.958000 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b192_s0.02` | 0.617320 | 0.541176 | 233 | 0 | 0.967076 | 0.958211 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b96_s0.02` | 0.616993 | 0.541176 | 232 | 0 | 0.967102 | 0.958211 | 0.984462 | 0.000000 |
| `target_delta_target_b192_s0.02` | 0.614706 | 0.541176 | 225 | 0 | 0.968104 | 0.959895 | 0.984462 | 0.000000 |
| `target_delta_target_b384_s0.02` | 0.614706 | 0.541176 | 225 | 0 | 0.968104 | 0.959895 | 0.984462 | 0.000000 |
| `target_delta_target_b96_s0.02` | 0.614706 | 0.541176 | 225 | 0 | 0.968104 | 0.959895 | 0.984462 | 0.000000 |
| `safe_fill_delta_target_b48_s0.02` | 0.614379 | 0.541176 | 224 | 0 | 0.967524 | 0.958737 | 0.933613 | 0.000000 |
| `target_delta_target_b48_s0.02` | 0.614052 | 0.541176 | 223 | 0 | 0.968184 | 0.960000 | 0.933613 | 0.000000 |
| `target_delta_candidate_b192_s0.05` | 0.594118 | 0.541176 | 162 | 0 | 0.975148 | 0.973263 | 0.984462 | 0.000000 |
| `target_delta_candidate_b384_s0.05` | 0.594118 | 0.541176 | 162 | 0 | 0.975148 | 0.973263 | 0.984462 | 0.000000 |
| `target_delta_candidate_b96_s0.05` | 0.594118 | 0.541176 | 162 | 0 | 0.975148 | 0.973263 | 0.984462 | 0.000000 |
| `target_delta_candidate_b48_s0.05` | 0.592484 | 0.541176 | 157 | 0 | 0.975148 | 0.973263 | 0.933613 | 0.000000 |
| `safe_fill_delta_candidate_b48_s0.05` | 0.589216 | 0.541176 | 147 | 0 | 0.966891 | 0.961579 | 0.933613 | 0.000000 |
| `safe_fill_delta_target_b96_s0.01` | 0.583987 | 0.541176 | 131 | 0 | 0.982113 | 0.978211 | 0.984462 | 0.000000 |

## Interpretation

M704 validates budgeted set selection: safe_fill_delta_target_b384_s0.02 raises pair success 0.541176->0.617647, fixed/regressed 234/0, top95 0.967023, min-dataset top95 0.958000. Train a selector to approximate this oracle next.

## Dataset Best Variants

### arguana

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `safe_fill_delta_target_b192_s0.1` | 0.842784 | 0.519330 | 251 | 0 | 0.872632 |
| `safe_fill_delta_target_b96_s0.1` | 0.842784 | 0.519330 | 251 | 0 | 0.872421 |
| `safe_fill_delta_target_b384_s0.1` | 0.842784 | 0.519330 | 251 | 0 | 0.872421 |
| `target_delta_target_b192_s0.1` | 0.837629 | 0.519330 | 247 | 0 | 0.873368 |
| `target_delta_target_b384_s0.1` | 0.837629 | 0.519330 | 247 | 0 | 0.873368 |

### cqadupstack

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `safe_fill_delta_target_b192_s0.1` | 0.844687 | 0.603542 | 177 | 0 | 0.869006 |
| `safe_fill_delta_target_b96_s0.1` | 0.844687 | 0.603542 | 177 | 0 | 0.869006 |
| `safe_fill_delta_target_b384_s0.1` | 0.844687 | 0.603542 | 177 | 0 | 0.868900 |
| `target_delta_target_b192_s0.1` | 0.840599 | 0.603542 | 174 | 0 | 0.871558 |
| `target_delta_target_b384_s0.1` | 0.840599 | 0.603542 | 174 | 0 | 0.871558 |

### fiqa

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b192_s0.1` | 0.824147 | 0.573491 | 191 | 0 | 0.858632 |
| `target_delta_target_b384_s0.1` | 0.824147 | 0.573491 | 191 | 0 | 0.858632 |
| `target_delta_target_b96_s0.1` | 0.824147 | 0.573491 | 191 | 0 | 0.858632 |
| `safe_fill_delta_target_b96_s0.1` | 0.824147 | 0.573491 | 191 | 0 | 0.855474 |
| `target_delta_target_b48_s0.1` | 0.820210 | 0.573491 | 188 | 0 | 0.858737 |

### scidocs

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `safe_fill_delta_target_b192_s0.1` | 0.804569 | 0.473350 | 261 | 0 | 0.811053 |
| `safe_fill_delta_target_b384_s0.1` | 0.804569 | 0.473350 | 261 | 0 | 0.811053 |
| `safe_fill_delta_target_b96_s0.1` | 0.804569 | 0.473350 | 261 | 0 | 0.810842 |
| `target_delta_target_b192_s0.1` | 0.798223 | 0.473350 | 256 | 0 | 0.818526 |
| `target_delta_target_b384_s0.1` | 0.798223 | 0.473350 | 256 | 0 | 0.818526 |

