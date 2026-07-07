# M703 Expanded-Budget Native Feasibility

M703 evaluates expanded qrels-free atom budgets through the native semantic posting scorer on M653 dense-boundary pairs. It does not use BM25, qrels, rerankers, or learned gates.

## Aggregate Best Variants

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 overlap | Query atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `append384_s0.02` | 0.543464 | 0.541176 | 32 | 25 | 0.960164 | 445.26 |
| `append384_s0.01` | 0.542157 | 0.541176 | 18 | 15 | 0.976441 | 445.26 |
| `append768_s0.02` | 0.542157 | 0.541176 | 27 | 24 | 0.959794 | 802.15 |
| `append1536_s0.005` | 0.541176 | 0.541176 | 2 | 2 | 0.995568 | 1543.23 |
| `append1536_s0.01` | 0.541176 | 0.541176 | 6 | 6 | 0.990634 | 1543.23 |
| `append768_s0.005` | 0.541176 | 0.541176 | 6 | 6 | 0.986440 | 802.15 |
| `append1536_s0.05` | 0.541176 | 0.541176 | 33 | 33 | 0.960032 | 1543.23 |
| `append1536_s0.02` | 0.540850 | 0.541176 | 15 | 16 | 0.982984 | 1543.23 |
| `append384_s0.005` | 0.540523 | 0.541176 | 8 | 10 | 0.985622 | 445.26 |
| `append768_s0.01` | 0.539869 | 0.541176 | 12 | 16 | 0.977101 | 802.15 |
| `append768_s0.05` | 0.539869 | 0.541176 | 52 | 56 | 0.915394 | 802.15 |
| `append384_s0.05` | 0.539869 | 0.541176 | 63 | 67 | 0.916343 | 445.26 |

## Interpretation

M703 finds only a weak native movement signal: append384_s0.02 raises pair success 0.541176->0.543464, but fixed/regressed pairs are 32/25. This is not enough for compiler training; design a safer budgeted set selector first.

## Dataset Best Variants

### arguana

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `append384_s0.05` | 0.533505 | 0.519330 | 20 | 9 | 0.923789 |
| `append384_s0.02` | 0.528351 | 0.519330 | 10 | 3 | 0.961895 |
| `append768_s0.02` | 0.527062 | 0.519330 | 9 | 3 | 0.959474 |
| `append768_s0.05` | 0.527062 | 0.519330 | 15 | 9 | 0.915895 |
| `append768_s0.01` | 0.524485 | 0.519330 | 4 | 0 | 0.976947 |

### cqadupstack

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `append768_s0.005` | 0.606267 | 0.603542 | 3 | 1 | 0.987666 |
| `append384_s0.01` | 0.606267 | 0.603542 | 5 | 3 | 0.977352 |
| `append384_s0.005` | 0.604905 | 0.603542 | 2 | 1 | 0.986497 |
| `append1536_s0.005` | 0.603542 | 0.603542 | 1 | 1 | 0.996279 |
| `append1536_s0.01` | 0.603542 | 0.603542 | 1 | 1 | 0.991388 |

### fiqa

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `append1536_s0.005` | 0.573491 | 0.573491 | 0 | 0 | 0.996526 |
| `append1536_s0.05` | 0.572178 | 0.573491 | 9 | 10 | 0.963684 |
| `append1536_s0.01` | 0.570866 | 0.573491 | 1 | 3 | 0.992211 |
| `append1536_s0.02` | 0.570866 | 0.573491 | 4 | 6 | 0.984105 |
| `append768_s0.02` | 0.570866 | 0.573491 | 6 | 8 | 0.961158 |

### scidocs

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `append384_s0.01` | 0.478426 | 0.473350 | 8 | 4 | 0.974632 |
| `append384_s0.02` | 0.477157 | 0.473350 | 10 | 7 | 0.957368 |
| `append768_s0.02` | 0.475888 | 0.473350 | 7 | 5 | 0.958105 |
| `append1536_s0.05` | 0.475888 | 0.473350 | 11 | 9 | 0.957263 |
| `append1536_s0.01` | 0.474619 | 0.473350 | 3 | 2 | 0.988947 |

