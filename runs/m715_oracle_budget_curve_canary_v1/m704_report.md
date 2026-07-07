# M704 Budgeted Set-Selection Feasibility

M704 tests a label-aware dense-boundary set-selection upper bound over the expanded interface. It still uses no qrels, BM25 objective, reranker, or learned gate.

## Aggregate Best Variants

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.847403 | 0.529221 | 98 | 0 | 0.865263 | 0.986106 | 0.000000 |
| `target_delta_target_b64_s0.1` | 0.844156 | 0.529221 | 97 | 0 | 0.865526 | 0.978185 | 0.000000 |
| `target_delta_target_b32_s0.1` | 0.801948 | 0.529221 | 84 | 0 | 0.867632 | 0.780347 | 0.000000 |
| `target_delta_target_b16_s0.1` | 0.733766 | 0.529221 | 64 | 1 | 0.890526 | 0.423842 | 0.000000 |
| `target_delta_target_b128_s0.05` | 0.727273 | 0.529221 | 61 | 0 | 0.929211 | 0.986106 | 0.000000 |
| `target_delta_target_b64_s0.05` | 0.727273 | 0.529221 | 61 | 0 | 0.928947 | 0.978185 | 0.000000 |
| `target_delta_target_b32_s0.05` | 0.714286 | 0.529221 | 57 | 0 | 0.930263 | 0.780347 | 0.000000 |
| `target_delta_candidate_b64_s0.1` | 0.668831 | 0.529221 | 43 | 0 | 0.950526 | 0.978185 | 0.000000 |
| `target_delta_candidate_b128_s0.1` | 0.668831 | 0.529221 | 43 | 0 | 0.950000 | 0.986106 | 0.000000 |
| `target_delta_target_b8_s0.1` | 0.652597 | 0.529221 | 39 | 1 | 0.912368 | 0.213529 | 0.000000 |
| `target_delta_candidate_b32_s0.1` | 0.633117 | 0.529221 | 32 | 0 | 0.953158 | 0.780347 | 0.000000 |
| `target_delta_target_b16_s0.05` | 0.620130 | 0.529221 | 28 | 0 | 0.941316 | 0.423842 | 0.000000 |
| `target_delta_target_b4_s0.1` | 0.600649 | 0.529221 | 24 | 2 | 0.933947 | 0.106764 | 0.000000 |
| `target_delta_target_b8_s0.05` | 0.597403 | 0.529221 | 21 | 0 | 0.952368 | 0.213529 | 0.000000 |

## Gate-Passing Variants

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 | Min dataset Top95 | Target visibility | Negative-only selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `target_delta_candidate_b128_s0.05` | 0.594156 | 0.529221 | 20 | 0 | 0.973684 | 0.965263 | 0.986106 | 0.000000 |
| `target_delta_candidate_b64_s0.05` | 0.594156 | 0.529221 | 20 | 0 | 0.973421 | 0.964211 | 0.978185 | 0.000000 |
| `target_delta_candidate_b32_s0.05` | 0.587662 | 0.529221 | 18 | 0 | 0.973421 | 0.966316 | 0.780347 | 0.000000 |
| `target_delta_candidate_b16_s0.1` | 0.581169 | 0.529221 | 16 | 0 | 0.960263 | 0.955789 | 0.423842 | 0.000000 |
| `target_delta_target_b4_s0.05` | 0.574675 | 0.529221 | 15 | 1 | 0.962368 | 0.952632 | 0.106764 | 0.000000 |
| `target_delta_candidate_b16_s0.05` | 0.568182 | 0.529221 | 12 | 0 | 0.978421 | 0.974737 | 0.423842 | 0.000000 |
| `target_delta_candidate_b8_s0.1` | 0.558442 | 0.529221 | 9 | 0 | 0.969737 | 0.966316 | 0.213529 | 0.000000 |
| `target_delta_candidate_b4_s0.1` | 0.555195 | 0.529221 | 8 | 0 | 0.977632 | 0.975789 | 0.106764 | 0.000000 |
| `target_delta_target_b2_s0.05` | 0.555195 | 0.529221 | 8 | 0 | 0.972895 | 0.962105 | 0.053382 | 0.000000 |
| `target_delta_target_b1_s0.1` | 0.548701 | 0.529221 | 7 | 1 | 0.960789 | 0.951579 | 0.026691 | 0.000000 |
| `target_delta_candidate_b2_s0.1` | 0.545455 | 0.529221 | 5 | 0 | 0.983421 | 0.978947 | 0.053382 | 0.000000 |
| `target_delta_candidate_b8_s0.05` | 0.542208 | 0.529221 | 4 | 0 | 0.984737 | 0.982105 | 0.213529 | 0.000000 |
| `target_delta_target_b1_s0.05` | 0.542208 | 0.529221 | 4 | 0 | 0.979737 | 0.973684 | 0.026691 | 0.000000 |

## Interpretation

M704 validates budgeted set selection: target_delta_candidate_b128_s0.05 raises pair success 0.529221->0.594156, fixed/regressed 20/0, top95 0.973684, min-dataset top95 0.965263. Train a selector to approximate this oracle next.

## Dataset Best Variants

### arguana

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.828947 | 0.434211 | 30 | 0 | 0.885263 |
| `target_delta_target_b64_s0.1` | 0.815789 | 0.434211 | 29 | 0 | 0.886316 |
| `target_delta_target_b32_s0.1` | 0.736842 | 0.434211 | 23 | 0 | 0.890526 |
| `target_delta_target_b128_s0.05` | 0.671053 | 0.434211 | 18 | 0 | 0.941053 |
| `target_delta_target_b64_s0.05` | 0.671053 | 0.434211 | 18 | 0 | 0.941053 |

### cqadupstack

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.960526 | 0.684211 | 21 | 0 | 0.862105 |
| `target_delta_target_b64_s0.1` | 0.960526 | 0.684211 | 21 | 0 | 0.862105 |
| `target_delta_target_b32_s0.1` | 0.947368 | 0.684211 | 20 | 0 | 0.865263 |
| `target_delta_target_b16_s0.1` | 0.881579 | 0.684211 | 16 | 1 | 0.880000 |
| `target_delta_target_b128_s0.05` | 0.842105 | 0.684211 | 12 | 0 | 0.920000 |

### fiqa

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.812500 | 0.587500 | 18 | 0 | 0.865263 |
| `target_delta_target_b64_s0.1` | 0.812500 | 0.587500 | 18 | 0 | 0.865263 |
| `target_delta_target_b32_s0.1` | 0.750000 | 0.587500 | 13 | 0 | 0.868421 |
| `target_delta_target_b16_s0.1` | 0.725000 | 0.587500 | 11 | 0 | 0.891579 |
| `target_delta_candidate_b64_s0.1` | 0.700000 | 0.587500 | 9 | 0 | 0.943158 |

### scidocs

| Variant | Pair success | Baseline success | Fixed | Regressed | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `target_delta_target_b128_s0.1` | 0.789474 | 0.407895 | 29 | 0 | 0.848421 |
| `target_delta_target_b64_s0.1` | 0.789474 | 0.407895 | 29 | 0 | 0.848421 |
| `target_delta_target_b32_s0.1` | 0.776316 | 0.407895 | 28 | 0 | 0.846316 |
| `target_delta_target_b128_s0.05` | 0.697368 | 0.407895 | 22 | 0 | 0.927368 |
| `target_delta_target_b64_s0.05` | 0.697368 | 0.407895 | 22 | 0 | 0.927368 |

