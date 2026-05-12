# BM25v Scheduler Choice Analysis

This report compares the current scheduler with a candidate scheduler using paired per-query benchmark output. The classifier experiments are offline only; they do not change the PostgreSQL hot path.

Candidate: `half_vector`
Queries: `75`

## Global Policies

| Policy | Mean ms | Delta vs baseline | Candidate selected | Candidate wins | Candidate regressions |
| --- | ---: | ---: | ---: | ---: | ---: |
| always baseline | 2.510 | +0.0% | 0 | 0 | 0 |
| always half_vector | 2.435 | -3.0% | 75 | 40 | 35 |
| per-query oracle | 2.189 | -12.8% | 40 | 40 | 0 |

## Dataset Breakdown

| Dataset | Baseline ms | Candidate ms | Candidate delta | Candidate faster queries |
| --- | ---: | ---: | ---: | ---: |
| fiqa5k | 2.413 | 2.586 | +7.2% | 9/25 |
| quora5k | 2.537 | 2.157 | -15.0% | 19/25 |
| scidocs5k | 2.579 | 2.562 | -0.7% | 12/25 |

## Leave-One-Dataset-Out Rules

The `prequery` feature group uses query metadata available before scheduler selection. The `diagnostic` group uses baseline-run telemetry and is useful for analysis, but it is not a clean production selector without an earlier lightweight probe.

### prequery

| Held out | Train rule | Test mean ms | Test delta | Selected | Wins | Regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fiqa5k | `block_query_block_ref_count <= 9433` | 2.626 | +8.8% | 21 | 7 | 14 |
| quora5k | `stream_best_block_ref_count >= 1083` | 2.492 | -1.8% | 4 | 4 | 0 |
| scidocs5k | `stream_best_block_ref_count <= 590` | 2.585 | +0.2% | 1 | 0 | 1 |

### prequery learned selectors

| Model | Held out | Test mean ms | Test delta | Selected | Wins | Regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ridge_delta | fiqa5k | 2.576 | +6.7% | 19 | 7 | 12 |
| ridge_delta | quora5k | 2.303 | -9.2% | 18 | 13 | 5 |
| ridge_delta | scidocs5k | 2.564 | -0.6% | 17 | 9 | 8 |
| knn_delta | fiqa5k | 2.605 | +8.0% | 23 | 8 | 15 |
| knn_delta | quora5k | 2.512 | -1.0% | 3 | 2 | 1 |
| knn_delta | scidocs5k | 2.582 | +0.1% | 9 | 4 | 5 |

### diagnostic

| Held out | Train rule | Test mean ms | Test delta | Selected | Wins | Regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fiqa5k | `baseline_stream_decoded_bytes <= 8069` | 2.626 | +8.8% | 21 | 7 | 14 |
| quora5k | `baseline_exact_score_evaluations <= 11` | 2.485 | -2.1% | 3 | 3 | 0 |
| scidocs5k | `baseline_bound_skipped_rows >= 7` | 2.551 | -1.1% | 24 | 12 | 12 |

### diagnostic learned selectors

| Model | Held out | Test mean ms | Test delta | Selected | Wins | Regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ridge_delta | fiqa5k | 2.566 | +6.3% | 20 | 7 | 13 |
| ridge_delta | quora5k | 2.494 | -1.7% | 4 | 3 | 1 |
| ridge_delta | scidocs5k | 2.562 | -0.7% | 25 | 12 | 13 |
| knn_delta | fiqa5k | 2.566 | +6.3% | 20 | 7 | 13 |
| knn_delta | quora5k | 2.406 | -5.2% | 7 | 6 | 1 |
| knn_delta | scidocs5k | 2.525 | -2.1% | 16 | 8 | 8 |

## Recommendation

Decision: `collect_broader_telemetry_before_hot_path_change`

The per-query oracle has visible headroom, but the current pre-query rules do not generalize safely across datasets.
