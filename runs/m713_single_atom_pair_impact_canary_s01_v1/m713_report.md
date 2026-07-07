# M713 Single-Atom Pair-Impact Audit

M713 tests whether individual candidate atoms have separable native scorer impact on dense-boundary pairs. It is a bounded first-stage audit: no BM25, no reranker, no qrels loss, and no learned gate.

## Interpretation

M713 finds a separable single-atom signal: missed target atoms are more useful than selected non-targets (0.028369 vs 0.010417), with fixed/regressed 4/3 and top95 0.998358. Proceed to a pair-impact selector, but keep dense-overlap gates.

## Eval Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 141 | 0.028369 | 0.021277 | 4 | 3 | 0.514440 | 0.998358 | 721.36 | 1.000000 |
| `captured_target` | 72 | 0.013889 | 0.013889 | 1 | 1 | 0.532609 | 0.989766 | 13.11 | 1.000000 |
| `selected_non_target` | 96 | 0.010417 | 0.083333 | 1 | 8 | 0.523098 | 0.987500 | 6.75 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 309 | 0.019417 | 0.038835 | 6 | 12 | 0.521285 | 0.992982 | 334.32 | 0.689320 |

## Train Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 312 | 0.048077 | 0.000000 | 15 | 0 | 0.515574 | 0.997436 | 753.09 | 1.000000 |
| `captured_target` | 168 | 0.059524 | 0.000000 | 11 | 0 | 0.536265 | 0.986153 | 18.31 | 1.000000 |
| `selected_non_target` | 224 | 0.017857 | 0.004464 | 4 | 1 | 0.529514 | 0.986560 | 6.17 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 704 | 0.041193 | 0.001420 | 30 | 1 | 0.524890 | 0.991283 | 340.09 | 0.681818 |

## All Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 453 | 0.041943 | 0.006623 | 19 | 3 | 0.515220 | 0.997723 | 743.22 | 1.000000 |
| `captured_target` | 240 | 0.045833 | 0.004167 | 12 | 1 | 0.535173 | 0.987237 | 16.75 | 1.000000 |
| `selected_non_target` | 320 | 0.015625 | 0.028125 | 5 | 9 | 0.527597 | 0.986842 | 6.34 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 1013 | 0.034551 | 0.012833 | 36 | 13 | 0.523791 | 0.991801 | 338.33 | 0.684107 |

## Dataset Eval Surfaces

### arguana

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 152 | 0.065789 | 0.019737 | 10 | 3 | 0.454778 | 0.997784 | 757.04 | 1.000000 |
| `captured_target` | 60 | 0.083333 | 0.016667 | 6 | 1 | 0.445175 | 0.987719 | 18.38 | 1.000000 |
| `selected_non_target` | 80 | 0.025000 | 0.012500 | 2 | 1 | 0.435855 | 0.985263 | 6.25 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 292 | 0.058219 | 0.017123 | 18 | 5 | 0.447674 | 0.992286 | 399.57 | 0.726027 |

### cqadupstack

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 69 | 0.000000 | 0.000000 | 0 | 0 | 0.737037 | 0.997864 | 722.71 | 1.000000 |
| `captured_target` | 60 | 0.000000 | 0.000000 | 0 | 0 | 0.684211 | 0.988421 | 24.73 | 1.000000 |
| `selected_non_target` | 80 | 0.000000 | 0.025000 | 0 | 2 | 0.680921 | 0.989605 | 5.71 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 209 | 0.000000 | 0.009569 | 0 | 2 | 0.700748 | 0.991992 | 247.89 | 0.617225 |

### fiqa

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 137 | 0.036496 | 0.000000 | 5 | 0 | 0.546533 | 0.997849 | 725.66 | 1.000000 |
| `captured_target` | 60 | 0.033333 | 0.000000 | 2 | 0 | 0.591667 | 0.985965 | 13.18 | 1.000000 |
| `selected_non_target` | 80 | 0.000000 | 0.000000 | 0 | 0 | 0.587500 | 0.986974 | 6.31 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 277 | 0.025271 | 0.000000 | 7 | 0 | 0.568141 | 0.992134 | 363.58 | 0.711191 |

### scidocs

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 95 | 0.042105 | 0.000000 | 4 | 0 | 0.402703 | 0.997341 | 761.31 | 1.000000 |
| `captured_target` | 60 | 0.066667 | 0.000000 | 4 | 0 | 0.416667 | 0.986842 | 10.70 | 1.000000 |
| `selected_non_target` | 80 | 0.037500 | 0.075000 | 3 | 6 | 0.402961 | 0.985526 | 7.09 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 235 | 0.046809 | 0.025532 | 11 | 6 | 0.406319 | 0.990638 | 312.91 | 0.659574 |

