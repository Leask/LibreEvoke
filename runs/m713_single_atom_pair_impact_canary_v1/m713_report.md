# M713 Single-Atom Pair-Impact Audit

M713 tests whether individual candidate atoms have separable native scorer impact on dense-boundary pairs. It is a bounded first-stage audit: no BM25, no reranker, no qrels loss, and no learned gate.

## Interpretation

M713 does not find a reliable single-atom pair-impact signal for missed targets: useful share 0.000000, harmful share 0.000000, fixed/regressed 0/0, top95 0.999776. Larger training is not justified from this interface.

## Eval Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 141 | 0.000000 | 0.000000 | 0 | 0 | 0.513538 | 0.999776 | 721.36 | 1.000000 |
| `captured_target` | 72 | 0.000000 | 0.000000 | 0 | 0 | 0.532609 | 0.995906 | 13.11 | 1.000000 |
| `selected_non_target` | 96 | 0.000000 | 0.041667 | 0 | 4 | 0.527174 | 0.995504 | 6.75 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 309 | 0.000000 | 0.012945 | 0 | 4 | 0.522120 | 0.997547 | 334.32 | 0.689320 |

## Train Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 312 | 0.012821 | 0.000000 | 4 | 0 | 0.511066 | 0.998785 | 753.09 | 1.000000 |
| `captured_target` | 168 | 0.017857 | 0.000000 | 3 | 0 | 0.530093 | 0.992293 | 18.31 | 1.000000 |
| `selected_non_target` | 224 | 0.013393 | 0.000000 | 3 | 0 | 0.529514 | 0.992434 | 6.17 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 704 | 0.014205 | 0.000000 | 10 | 0 | 0.521413 | 0.995215 | 340.09 | 0.681818 |

## All Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 453 | 0.008830 | 0.000000 | 4 | 0 | 0.511838 | 0.999094 | 743.22 | 1.000000 |
| `captured_target` | 240 | 0.012500 | 0.000000 | 3 | 0 | 0.530844 | 0.993377 | 16.75 | 1.000000 |
| `selected_non_target` | 320 | 0.009375 | 0.012500 | 3 | 4 | 0.528815 | 0.993355 | 6.34 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 1013 | 0.009872 | 0.003949 | 10 | 4 | 0.521628 | 0.995927 | 338.33 | 0.684107 |

## Dataset Eval Surfaces

### arguana

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 152 | 0.000000 | 0.000000 | 0 | 0 | 0.448805 | 0.999377 | 757.04 | 1.000000 |
| `captured_target` | 60 | 0.000000 | 0.000000 | 0 | 0 | 0.434211 | 0.994211 | 18.38 | 1.000000 |
| `selected_non_target` | 80 | 0.000000 | 0.000000 | 0 | 0 | 0.434211 | 0.993553 | 6.25 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 292 | 0.000000 | 0.000000 | 0 | 0 | 0.441860 | 0.996720 | 399.57 | 0.726027 |

### cqadupstack

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 69 | 0.000000 | 0.000000 | 0 | 0 | 0.737037 | 0.999390 | 722.71 | 1.000000 |
| `captured_target` | 60 | 0.000000 | 0.000000 | 0 | 0 | 0.684211 | 0.994035 | 24.73 | 1.000000 |
| `selected_non_target` | 80 | 0.000000 | 0.000000 | 0 | 0 | 0.684211 | 0.995132 | 5.71 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 209 | 0.000000 | 0.000000 | 0 | 0 | 0.701995 | 0.996223 | 247.89 | 0.617225 |

### fiqa

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 137 | 0.000000 | 0.000000 | 0 | 0 | 0.541971 | 0.999078 | 725.66 | 1.000000 |
| `captured_target` | 60 | 0.000000 | 0.000000 | 0 | 0 | 0.587500 | 0.992281 | 13.18 | 1.000000 |
| `selected_non_target` | 80 | 0.000000 | 0.000000 | 0 | 0 | 0.587500 | 0.993026 | 6.31 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 277 | 0.000000 | 0.000000 | 0 | 0 | 0.564982 | 0.995858 | 363.58 | 0.711191 |

### scidocs

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 95 | 0.042105 | 0.000000 | 4 | 0 | 0.402703 | 0.998449 | 761.31 | 1.000000 |
| `captured_target` | 60 | 0.050000 | 0.000000 | 3 | 0 | 0.414474 | 0.992982 | 10.70 | 1.000000 |
| `selected_non_target` | 80 | 0.037500 | 0.050000 | 3 | 4 | 0.406250 | 0.991711 | 7.09 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 235 | 0.042553 | 0.017021 | 10 | 4 | 0.406874 | 0.994759 | 312.91 | 0.659574 |

