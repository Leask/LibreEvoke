# M713 Single-Atom Pair-Impact Audit

M713 tests whether individual candidate atoms have separable native scorer impact on dense-boundary pairs. It is a bounded first-stage audit: no BM25, no reranker, no qrels loss, and no learned gate.

## Interpretation

M713 finds a separable single-atom signal: missed target atoms are more useful than selected non-targets (0.035461 vs 0.020833), with fixed/regressed 5/4 and top95 0.995371. Proceed to a pair-impact selector, but keep dense-overlap gates.

## Eval Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 141 | 0.035461 | 0.028369 | 5 | 4 | 0.514440 | 0.995371 | 721.36 | 1.000000 |
| `captured_target` | 72 | 0.069444 | 0.041667 | 5 | 3 | 0.536232 | 0.978801 | 13.11 | 1.000000 |
| `selected_non_target` | 96 | 0.020833 | 0.135417 | 2 | 13 | 0.517663 | 0.976974 | 6.75 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 309 | 0.038835 | 0.064725 | 12 | 20 | 0.520451 | 0.985795 | 334.32 | 0.689320 |

## Train Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 312 | 0.086538 | 0.006410 | 28 | 2 | 0.520082 | 0.995243 | 753.09 | 1.000000 |
| `captured_target` | 168 | 0.113095 | 0.005952 | 21 | 1 | 0.543210 | 0.976316 | 18.31 | 1.000000 |
| `selected_non_target` | 224 | 0.035714 | 0.026786 | 8 | 8 | 0.527778 | 0.975188 | 6.17 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 704 | 0.076705 | 0.012784 | 57 | 11 | 0.528001 | 0.984345 | 340.09 | 0.681818 |

## All Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 453 | 0.070640 | 0.013245 | 33 | 6 | 0.518320 | 0.995283 | 743.22 | 1.000000 |
| `captured_target` | 240 | 0.100000 | 0.016667 | 26 | 4 | 0.541126 | 0.977061 | 16.75 | 1.000000 |
| `selected_non_target` | 320 | 0.031250 | 0.059375 | 10 | 21 | 0.524756 | 0.975724 | 6.34 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 1013 | 0.065153 | 0.028628 | 69 | 31 | 0.525700 | 0.984787 | 338.33 | 0.684107 |

## Dataset Eval Surfaces

### arguana

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 152 | 0.111842 | 0.019737 | 18 | 3 | 0.461604 | 0.995014 | 757.04 | 1.000000 |
| `captured_target` | 60 | 0.200000 | 0.016667 | 13 | 1 | 0.460526 | 0.977368 | 18.38 | 1.000000 |
| `selected_non_target` | 80 | 0.075000 | 0.050000 | 6 | 4 | 0.437500 | 0.975132 | 6.25 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 292 | 0.119863 | 0.027397 | 37 | 8 | 0.454830 | 0.985941 | 399.57 | 0.726027 |

### cqadupstack

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 69 | 0.028986 | 0.014493 | 2 | 1 | 0.738889 | 0.995728 | 722.71 | 1.000000 |
| `captured_target` | 60 | 0.066667 | 0.033333 | 4 | 2 | 0.688596 | 0.978947 | 24.73 | 1.000000 |
| `selected_non_target` | 80 | 0.000000 | 0.075000 | 0 | 6 | 0.674342 | 0.980526 | 5.71 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 209 | 0.028708 | 0.043062 | 6 | 9 | 0.700125 | 0.985092 | 247.89 | 0.617225 |

### fiqa

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 137 | 0.043796 | 0.000000 | 6 | 0 | 0.547445 | 0.994929 | 725.66 | 1.000000 |
| `captured_target` | 60 | 0.050000 | 0.000000 | 3 | 0 | 0.593750 | 0.976316 | 13.18 | 1.000000 |
| `selected_non_target` | 80 | 0.012500 | 0.025000 | 1 | 3 | 0.584375 | 0.975658 | 6.31 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 277 | 0.036101 | 0.007220 | 10 | 3 | 0.568141 | 0.985332 | 363.58 | 0.711191 |

### scidocs

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 95 | 0.073684 | 0.021053 | 7 | 2 | 0.404054 | 0.995900 | 761.31 | 1.000000 |
| `captured_target` | 60 | 0.083333 | 0.016667 | 6 | 1 | 0.418860 | 0.975614 | 10.70 | 1.000000 |
| `selected_non_target` | 80 | 0.037500 | 0.087500 | 3 | 8 | 0.399671 | 0.971579 | 7.09 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 235 | 0.063830 | 0.042553 | 16 | 11 | 0.406319 | 0.982441 | 312.91 | 0.659574 |

