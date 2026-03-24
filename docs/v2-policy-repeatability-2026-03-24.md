# V2 Policy Repeatability

Date: 2026-03-24

## Scope

This report checks how stable the policy-matrix winners are across
multiple seeds.

Raw data is stored in
[`benchmarks/diagnostics/v2-policy-matrix-repeat-2026-03-24.json`](/Users/leask/Documents/II/psql_bm25s/benchmarks/diagnostics/v2-policy-matrix-repeat-2026-03-24.json).

Run shape:

- the same five policy presets as the earlier matrix
- the same five churn scenarios
- `repeat_count = 3`
- seed offsets applied across repeats

## Main Finding

The single-run matrix was directionally useful, but not stable enough to
justify a high-confidence one-size-fits-all deferred recommendation.

Repeatability read:

- `query_first`
  - still remains the clearest guidance
  - eager wins most often overall
- `small_mixed_churn`
  - `tuned_current` remains the strongest deferred preset
- `heavy_mixed_churn`
  - no single deferred policy wins consistently across repeats
- `heavy_insert_skew`
  - `bytes_40000` won more often in repeats than the earlier
    single-run `tuned_relaxed` result

## Practical Impact

The recommendation helper should stay conservative.

- `query_first`
  - high confidence
- `small_mixed_churn`
  - medium confidence
- `balanced`
  - medium confidence
- `heavy_mixed_churn`
  - low confidence
- `write_tolerant_query_first`
  - medium confidence

That confidence guidance is now reflected in
`psql_bm25s_recommend_maintenance_policy(...)`.
