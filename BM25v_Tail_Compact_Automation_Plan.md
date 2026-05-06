# BM25v Tail-Compact Automation Plan

Status: active plan, Stage 2 current-layout filtered probe rejected

Branch: `bm25v`

## Goal

Close the remaining automatable tail-compact source research without turning
the current exact source-aware scheduler into an approximate path.

The optimization target is narrow: reduce the work needed to prove threatened
BM25 tail rows on pressure queries, especially SciDocs10k q11 and q20, while
preserving exact fused top-k results.

This phase must not promote `BM25VT1` into the scheduler unless the diagnostic
evidence shows a stable selectivity and work-reduction signal.

## Completion Estimate

From the current branch state, this optimization family needs five remaining
stages to reach a clear engineering decision:

1. Finish and record the medium guard for the diagnostic wiring.
2. Add a threatened-tail projection oracle that compares C-decoded `BM25VT1`
   rows against the scheduler's actual BM25 proof tail.
3. If the oracle is selective, add a guarded scheduler prototype that uses the
   projection only as a batching/source proposal, not as a correctness
   certificate.
4. Run repeat-stable medium and broad non-interference guards.
5. Either productize the source with documentation and regression tests, or
   reject it with benchmark evidence and keep `BM25VT1` diagnostic-only.

Stage 2 is the main go/no-go point. Full query-label projection is now proven
too broad, while reconstructed BM25 prefix windows show that the needed rows
are present inside that broad projection. A C filtered probe also shows that
the current label/block layout needs too many label-block refs for those tail
windows, so this layout must stay diagnostic-only unless the physical layout is
redesigned.

## Current Baseline

The current accepted baseline is `source_aware_verify` with:

- exact/full-oracle exactness required;
- stream materialization disabled for the default guard;
- `BM25VT1` emitted only as diagnostic metadata by
  `--index-source-union-diagnostic`;
- no production scheduler dependency on `BM25VT1`.

The active medium guard is:

```bash
python3 scripts/benchmark_bm25v_source_aware_pressure.py \
  --cases scidocs10k-trunc1536 \
  --query-indices 11,14,20 \
  --query-limit 25 \
  --scheduler source_aware_verify \
  --stream-row-cap 0 \
  --repeat 3 \
  --max-load1 24 \
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200 \
  --output /tmp/bm25v-tail-compact-medium-guard.json \
  --report /tmp/bm25v-tail-compact-medium-guard.md
```

The medium guard must remain green before the next code stage is accepted.

## Stage 1: Diagnostic Wiring Guard

Objective:

- Confirm that emitting `BM25VT1` in source-union diagnostic segments does not
  change exactness or materially disturb the source-aware benchmark path.

Acceptance:

- `all_exact=true`;
- `all_full_oracle_exact=true`;
- no repeat-stable exact score evaluation increase;
- no obvious latency regression beyond local machine noise.

Outputs:

- append the result to `BM25v_Next_Phase_Report.md`;
- append the result to `BM25v_Benchmark_Guide.md`.

## Stage 2: Threatened-Tail Projection Oracle

Objective:

- Build a small analyzer that takes normal source-union query output and the
  `BM25VT1` section, then compares selected-label projected rows with the
  actual threatened BM25 tail rows.

Required telemetry:

- query index;
- query labels used for projection;
- threatened tail row count;
- projected row count;
- overlap count;
- missing threatened-tail rows;
- extra projected rows;
- projected rows per tail row;
- estimated compact read gain;
- exact score evaluations and stop reason from the unchanged scheduler.

Implementation boundary:

- use the existing C diagnostic reader for projection;
- do not change C scheduler behavior;
- do not use projection to drop rows.

Go gate:

- q11 and q20 should show smaller projection work than the current tail proof
  path;
- q14 should not show a harmful broad projection;
- no missing threatened-tail row may be hidden by the analyzer.

Stop rule:

- if projection fanout is broad or unstable, keep `BM25VT1` diagnostic-only and
  stop the phase.

Current result:

- full query-label projection is too broad on SciDocs10k q11/q14/q20;
- q11 projects `9942` rows for `45` tail rows;
- q14 projects `9913` rows for `20` tail rows;
- q20 projects `9676` rows for `32` tail rows;
- reconstructed BM25 prefix windows have full recall inside the projection:
  q11 `40/40`, q14 `20/20`, and q20 `30/30`;
- the source remains exact/full-oracle exact, but this projection shape cannot
  be used as a scheduler source because the extra rows still cover nearly the
  full corpus.
- C filtered projection confirms that filtering by the reconstructed tail rows
  does not make the current layout cheap enough: q11 needs `268` label-block
  refs for `40` filtered rows, q14 needs `189` refs for `20` rows, and q20
  needs `199` refs for `30` rows.

Revised next action:

- do not implement the Stage 3 scheduler probe for the current `BM25VT1`
  label/block layout;
- keep the C filtered projection diagnostic for future physical-layout
  experiments;
- if this direction is revisited, redesign the physical layout around
  tail-window row order or per-row compact proofs rather than broad
  field/term label-block refs.

## Stage 3: Guarded Scheduler Prototype

Objective:

- If Stage 2 passes, add an opt-in scheduler mode that uses `BM25VT1` only to
  batch or prioritize already-threatened BM25 tail rows.

Correctness boundary:

- global BM25 source order remains the certificate;
- `BM25VT1` never proves absence by itself;
- exact/full-oracle guard runs must remain exact;
- fallback to the current source-aware path must be cheap and deterministic.

Candidate mode name:

- `source_aware_tail_compact_verify`

Acceptance:

- q11/q20 tail proof read work falls;
- exact score evaluations do not increase;
- q14 does not regress;
- Quora q15/q21/q24 non-interference remains green.

## Stage 4: Medium And Broad Guards

Medium target:

```bash
python3 scripts/benchmark_bm25v_source_aware_pressure.py \
  --cases scidocs10k-trunc1536 \
  --query-indices 11,14,20 \
  --query-limit 25 \
  --scheduler source_aware_tail_compact_verify \
  --stream-row-cap 0 \
  --repeat 3 \
  --max-load1 24 \
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200
```

Non-interference target:

```bash
python3 scripts/benchmark_bm25v_source_aware_pressure.py \
  --cases quora5k \
  --query-indices 15,21,24 \
  --query-limit 25 \
  --scheduler source_aware_tail_compact_verify \
  --stream-row-cap 0 \
  --repeat 3 \
  --max-load1 24 \
  --resource-check-sleep-seconds 30 \
  --resource-check-timeout-seconds 7200
```

Broad guard before productization:

- SciDocs10k q0-q24;
- Quora5k q0-q24;
- exact/full-oracle exact on every query;
- no repeat-stable regression in median exact evaluations.

## Stage 5: Productize Or Reject

Productize only if Stage 4 is green and the source reduces measured tail work.

Productization checklist:

- C scheduler tests cover exactness and fallback;
- Python segment-format tests cover malformed `BM25VT1`;
- source-union diagnostic report includes tail-compact metrics;
- documentation explains that `BM25VT1` is a conservative helper source, not
  an approximate ranking shortcut;
- benchmark guide records before/after medium and broad guard results.

Reject if:

- projection fanout is broad;
- exact score evaluations rise;
- improvements are only wall-clock noise;
- scheduler complexity exceeds the observed tail-work reduction.

## Execution Order

1. Wait for the active medium guard to finish.
2. Record Stage 1 result.
3. Implement Stage 2 analyzer.
4. Run q11/q14/q20 projection comparison.
5. Decide whether Stage 3 is justified.

The next unattended implementation step is Stage 2, but only after Stage 1
finishes cleanly.
