# BM25v Automation Phase Plan

Status: completed automation pass

Branch: `bm25v`

## Goal

Finish the remaining automatable BM25v scheduler research without needing
short manual prompts between each experiment. This phase should only keep
changes that preserve exact fused top-k correctness and do not regress the
current medium benchmark guard.

This phase is deliberately limited to scheduler and harness work. It should
not start a new physical-layout project unless the low-risk scheduler space is
exhausted and the evidence clearly points there.

## Baseline Guard

Every accepted C scheduler change must pass the medium guard before it is
documented as accepted:

```bash
python3 scripts/benchmark_bm25v_source_aware_pressure.py \
  --cases scidocs10k-trunc1536 \
  --query-indices 5,11,14 \
  --query-limit 25 \
  --scheduler source_aware_verify \
  --stream-row-cap 0 \
  --repeat 3 \
  --max-load1 24 \
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200 \
  --work-dir /tmp/bm25v-auto-baseline-scidocs-q5_11_14 \
  --output /tmp/bm25v-auto-baseline-scidocs-q5_11_14/summary.json \
  --report /tmp/bm25v-auto-baseline-scidocs-q5_11_14/summary.md
```

The non-interference guard is:

```bash
python3 scripts/benchmark_bm25v_source_aware_pressure.py \
  --cases quora5k \
  --query-indices 15,21,24 \
  --query-limit 25 \
  --scheduler source_aware_verify \
  --stream-row-cap 0 \
  --repeat 3 \
  --max-load1 24 \
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200 \
  --work-dir /tmp/bm25v-auto-baseline-quora-q15_21_24 \
  --output /tmp/bm25v-auto-baseline-quora-q15_21_24/summary.json \
  --report /tmp/bm25v-auto-baseline-quora-q15_21_24/summary.md
```

For each accepted change:

- `all_exact=true`;
- `all_full_oracle_exact=true`;
- mean and median exact score evaluations must not increase;
- target-query median latency should improve, or the change must reduce a
  stable internal cost with no meaningful latency regression;
- Quora non-interference must keep the same exactness and no material latency
  or exact-evaluation regression.

If the local machine is noisy, judge the change by repeat medians and stable
internal counters first, not by a single wall-clock outlier.

## Candidate Directions

### 1. Exact-eval source-order cleanup

Current status: accepted in commit `1e6e0c5`.

The exact-eval classifier already needs the deeper BM25 prefix for tail
verification. Prebuilding that prefix before the first BM25 source probe avoids
one repeated source-order rebuild without changing semantic budgets or bound
logic.

Next automation action:

- keep this change as the current baseline;
- include it in the final phase report.

### 2. Tail-row upper prefetch batch sweep

Hypothesis:

The current row upper prefetch batch is conservative. A larger batch may
reduce repeated per-row vector-upper calls in exact-eval-heavy SciDocs queries.
A smaller batch may reduce over-prefetch on ordinary queries. This is low-risk
because it changes only batching, not score semantics.

Sweep values:

- `32`;
- `64` current baseline;
- `128`.

Acceptance gate:

- SciDocs q5/q11/q14 repeat guard remains exact;
- q11 or q14 exact-eval phase timing improves in median;
- Quora q15/q21/q24 does not regress.

Reject if the gain is only noise or if exact score evaluations increase.

### 3. Exact-eval direct-fallback threshold sweep

Hypothesis:

The current direct fallback threshold separates narrow exact-eval failures
from wider promoted-path failures. A slightly different threshold may reduce
the q11/q20 tradeoff without increasing fallback work on ordinary queries.

Sweep values:

- `16`;
- `20` current baseline;
- `24`;
- `32`.

Acceptance gate:

- exactness and full-oracle exactness remain true;
- SciDocs q11/q20 stop-reason split stays sensible;
- exact score evaluations do not rise on SciDocs q5/q11/q14 or Quora
  q15/q21/q24.

Reject if a larger threshold merely moves work between stop reasons without a
repeat-median or exact-evaluation win.

### 4. Exact-eval classifier threshold review

Hypothesis:

The classifier still uses fixed thresholds for matched labels and decoded
block refs. These may be too broad for the current scheduler after the
preverify work.

Automation boundary:

- only factor existing literals into named constants and test nearby values if
  the current pressure analyzer points to a stable target;
- do not widen classifier scope if the target improvement is unclear.

Acceptance gate:

- exact-eval-heavy SciDocs queries improve without causing Quora to enter the
  exact-eval path unnecessarily;
- no broad q0-q24 exactness regression.

### 5. Selective field/term-aware source design note

Hypothesis:

If scheduler-only changes stop producing stable wins, the next meaningful
improvement is a query-active field/term-aware source that tightens the
threatened BM25 tail before exact scoring.

Automation boundary:

- do not implement this physical source in the current automation phase;
- document the design, inputs, expected benefit, and benchmark acceptance gate
  for the next manual review.

## Rejected Directions

Do not spend more automation time on these unless new evidence appears:

- shrinking the primary source-aware vector verification prefix below `1x`;
- widening default `BM25VC1` row caps;
- broad partial stream materialization;
- non-certified approximate stops for exact/full-oracle guard runs.

## Completion Criteria

The automation phase is complete when:

1. baseline medium guards are recorded;
2. tail-row prefetch batch sweep is accepted or rejected with evidence;
3. direct-fallback threshold sweep is accepted or rejected with evidence;
4. classifier threshold review is completed or explicitly deferred with
   evidence;
5. accepted changes, rejected directions, and remaining manual design work are
   documented in `BM25v_Next_Phase_Report.md` and
   `BM25v_Benchmark_Guide.md`;
6. the final branch is committed and ready for review.

## Automation Results

This pass completed the low-risk scheduler space:

- Baseline SciDocs10k-trunc1536 q5/q11/q14 repeat-3:
  exact/full-oracle exact, `3.525ms` mean latency, `3.644ms` median latency,
  stable `36` mean/median exact evaluations.
- Baseline Quora5k q15/q21/q24 repeat-3:
  exact/full-oracle exact, `2.306ms` mean latency, `2.333ms` median latency,
  stable `36` mean/median exact evaluations.
- Tail-row upper prefetch batch `128`:
  rejected; exactness held, but SciDocs q5/q11/q14 repeat-2 slowed to
  `4.321ms` median with no exact-evaluation reduction.
- Tail-row upper prefetch batch `32`:
  rejected; exactness held, but SciDocs q5/q11/q14 repeat-2 slowed to
  `4.642ms` median with no exact-evaluation reduction.
- Direct-fallback threshold `16`:
  rejected; q11 moved from direct fallback to ladder without reducing exact
  evaluations.
- Direct-fallback thresholds `24` and `32`:
  rejected; q20 moved into heavier direct fallback and q11/q20 exact
  evaluations rose from baseline `44.5` to about `49.5`.
- Classifier threshold changes:
  deferred. The pressure analyzer still points to q11 exact-eval pressure and
  q14 stream pressure. Coarse thresholds move work between stop reasons rather
  than reducing source pressure.

The final installed local build was restored to the source defaults:

- row upper prefetch batch: `64`;
- direct-fallback max matched labels: `20`.

Final short guard:

- SciDocs10k-trunc1536 q11/q20 repeat-1:
  exact/full-oracle exact, q11 stopped at
  `source_aware_exact_eval_fallback_bm25_bound_verified` with `50` exact
  evaluations, and q20 stopped at
  `source_aware_promoted_vector_bm25_bound_verified` with `39` exact
  evaluations.

Conclusion: there is no accepted scheduler-knob patch after commit `1e6e0c5`.
The next useful work is a selective query-active field/term-aware source or
physical layout that tightens the threatened BM25 tail before exact scoring.

## Active-Only VU4 Automation Follow-Up

The current branch moved the next automation phase from scheduler knobs to
BM25VU4 active-gather validation and harness cost reduction.

Completed:

- Quora5k q0-q24 active-only batch remained exact/full-oracle exact, with
  wall time reduced to `117.5s` after per-case SQL context reuse, fused-score
  reuse, static segment body caching, and omitting the full BM25VU3 gather
  section from the emitted segment.
- SciDocs5k q0-q24 and FiQA5k q0-q24 active-only batch both remained
  exact/full-oracle exact, confirming active-only is not a Quora-only result.
- The pressure summary now surfaces batch timing breakdowns directly:
  metadata packing, segment write, fused payload creation, and SQL publish.
- The batch harness now also records the split-publish size model. On Quora5k
  q0-q24, the full segment averaged about `35MB`, while the query-specific
  metadata delta averaged only `67.4KB`; estimated publish-byte savings are
  `0.998`.

Current evidence:

- SciDocs5k active-only batch: `2.534ms` query latency, `498.4s` wall time,
  active ratio `0.838`, and `12916.1ms/query` SQL publish/setup.
- FiQA5k active-only batch: `2.784ms` query latency, `395.5s` wall time,
  active ratio `0.812`, and `10442.6ms/query` SQL publish/setup.

Next accepted direction:

1. Add a split-publish diagnostic path that publishes the query-independent
   base segment once per case.
2. Attach or replace only query-specific BM25VU4 metadata per query.
3. Preserve the same exact/full-oracle guard before considering this path as
   the default broad-validation harness.

The next stage should not spend more time on source scheduler heuristics until
the split-publish bottleneck is removed.
