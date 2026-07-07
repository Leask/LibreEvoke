# M713 Single-Atom Pair-Impact Audit

M713 tests whether individual candidate atoms have separable native scorer impact on dense-boundary pairs. It is a bounded first-stage audit: no BM25, no reranker, no qrels loss, and no learned gate.

## Interpretation

M713 does not find a reliable single-atom pair-impact signal for missed targets: useful share 0.000000, harmful share 0.000000, fixed/regressed 0/0, top95 1.000000. Larger training is not justified from this interface.

## Eval Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 24 | 0.000000 | 0.000000 | 0 | 0 | 0.562500 | 1.000000 | 652.92 | 1.000000 |
| `captured_target` | 12 | 0.000000 | 0.000000 | 0 | 0 | 0.583333 | 0.998246 | 8.25 | 1.000000 |
| `selected_non_target` | 24 | 0.000000 | 0.000000 | 0 | 0 | 0.583333 | 0.998246 | 6.04 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 60 | 0.000000 | 0.000000 | 0 | 0 | 0.575000 | 0.998947 | 265.23 | 0.600000 |

## Train Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 71 | 0.042254 | 0.000000 | 3 | 0 | 0.427817 | 0.999703 | 704.35 | 1.000000 |
| `captured_target` | 28 | 0.071429 | 0.000000 | 2 | 0 | 0.437500 | 0.993985 | 7.04 | 1.000000 |
| `selected_non_target` | 56 | 0.035714 | 0.000000 | 2 | 0 | 0.433036 | 0.993797 | 6.48 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 155 | 0.045161 | 0.000000 | 7 | 0 | 0.431452 | 0.996537 | 326.25 | 0.638710 |

## All Surface

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 95 | 0.031579 | 0.000000 | 3 | 0 | 0.461842 | 0.999778 | 691.36 | 1.000000 |
| `captured_target` | 40 | 0.050000 | 0.000000 | 2 | 0 | 0.481250 | 0.995263 | 7.40 | 1.000000 |
| `selected_non_target` | 80 | 0.025000 | 0.000000 | 2 | 0 | 0.478125 | 0.995132 | 6.35 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 215 | 0.032558 | 0.000000 | 7 | 0 | 0.471512 | 0.997209 | 309.22 | 0.627907 |

## Dataset Eval Surfaces

### fiqa

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 53 | 0.000000 | 0.000000 | 0 | 0 | 0.537736 | 1.000000 | 703.60 | 1.000000 |
| `captured_target` | 20 | 0.000000 | 0.000000 | 0 | 0 | 0.575000 | 0.996316 | 7.40 | 1.000000 |
| `selected_non_target` | 40 | 0.000000 | 0.000000 | 0 | 0 | 0.575000 | 0.995789 | 6.33 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 113 | 0.000000 | 0.000000 | 0 | 0 | 0.557522 | 0.997857 | 333.56 | 0.646018 |

### scidocs

| Group | Tested | Useful | Harmful | Fixed | Regressed | Pair success | Top95 | Mean rank | Target share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `missed_target` | 42 | 0.071429 | 0.000000 | 3 | 0 | 0.366071 | 0.999499 | 675.90 | 1.000000 |
| `captured_target` | 20 | 0.100000 | 0.000000 | 2 | 0 | 0.387500 | 0.994211 | 7.40 | 1.000000 |
| `selected_non_target` | 40 | 0.050000 | 0.000000 | 2 | 0 | 0.381250 | 0.994474 | 6.38 | 0.000000 |
| `head_other` | 0 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0.000000 | 0.00 | 0.000000 |
| `all` | 102 | 0.068627 | 0.000000 | 7 | 0 | 0.376225 | 0.996491 | 282.26 | 0.607843 |

