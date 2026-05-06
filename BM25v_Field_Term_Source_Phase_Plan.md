# BM25v Field/Term-Aware Source Phase Plan

Status: completed diagnostic pass

Branch: `bm25v`

## Why This Phase Exists

The previous automation pass closed the low-risk scheduler-knob space:

- row-upper prefetch batch tuning did not help;
- direct-fallback threshold tuning moved work between stop reasons instead of
  reducing work;
- coarse classifier threshold changes are unlikely to solve the remaining
  pressure.

The remaining bottleneck is structural. Exact source-aware queries still have
to prove that the threatened BM25 tail cannot beat the current top-k. The
current tail proof is safe, but it is still too broad because it works from
the global BM25 source order and then asks the vector upper-bound machinery to
disqualify tail rows.

The next useful direction is a query-active field/term-aware source: a source
that can expose a tighter lexical row shortlist for the current query before
the scheduler spends exact scoring work on the broader BM25 tail.

## Completion Estimate

This optimization family is not one more constant tweak. A complete production
version is roughly six stages:

1. Define the source contract and exactness boundary.
2. Add oracle and diagnostic harnesses for selectivity and correctness.
3. Implement a C diagnostic source over existing field/term metadata.
4. Integrate the source into the source-aware scheduler behind exact guards.
5. Run medium repeat benchmarks and reject weak variants quickly.
6. Promote only if broad guards stay exact and the source reduces tail work.

This automation pass should complete stages 1 and 2, and attempt stage 3 if
the existing metadata is sufficient. Stages 4 to 6 should only be completed in
this pass if the diagnostic source shows a clear selectivity signal.

## Source Contract

The field/term-aware source must preserve exact fused top-k correctness.

Required properties:

- It may reorder or shortlist candidate rows only as a source proposal.
- It must not be used as a correctness certificate unless its bound is proven
  conservative.
- It must expose enough telemetry to decide whether it is tighter than the
  current global BM25 tail:
  - matched query labels;
  - candidate row count;
  - overlap with current exact-eval tail rows;
  - lexical upper coverage;
  - exact score evaluations saved or added;
  - stop reason changes.
- It must degrade to the current global BM25 tail path when it cannot prove a
  useful bound or when metadata is missing.

## Diagnostic Questions

The first automated harness should answer:

1. For pressure queries q11/q14/q20 on SciDocs10k, how many rows are in the
   current threatened BM25 tail?
2. How many of those rows are covered by query-active field/term labels?
3. Can label-local row ranges or compact block refs provide a smaller
   candidate set than the current global source order?
4. Does the smaller candidate set retain the rows that actually threaten the
   top-k threshold?
5. Is the metadata already present in `BM25VC1` enough, or do we need a new
   physical section?

## Benchmark Guard

Keep using the repeat-stable medium guard:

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
  --resource-check-timeout-seconds 7200
```

And the Quora non-interference guard:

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
  --resource-check-timeout-seconds 7200
```

Acceptance gates:

- exact/full-oracle exact remains true;
- exact score evaluations do not increase;
- target SciDocs pressure queries show lower tail work, lower source pressure,
  or lower repeat median latency;
- Quora does not enter heavier exact-eval behavior unnecessarily.

## Stop Rules

Stop and document rather than force code if:

- the existing field/term stream cannot identify tail rows without broad
  materialization;
- the candidate set is not smaller than the current tail;
- exactness requires falling back so often that the source adds overhead;
- the only promising route requires a new physical section.

If a new physical section is required, this phase should produce the section
contract and benchmark target instead of starting a large storage rewrite.

## Automation Results

This pass completed the contract and diagnostic-harness stages.

Implemented:

- `scripts/analyze_bm25v_field_term_source_selectivity.py`

Validated:

- `python3 -m py_compile scripts/analyze_bm25v_field_term_source_selectivity.py`
- `python3 scripts/test_bm25v_postgres_segment_field_term.py`
- forced BM25VC1 stream-prefetch diagnostic on SciDocs10k-trunc1536
  q11/q14/q20 with `stream_row_cap=4096`

Baseline source-aware q11/q14/q20:

| Query | Baseline ms | Exact evals | Tail rows | Stop reason |
| ---: | ---: | ---: | ---: | --- |
| 11 | 2.926 | 50 | 45 | `source_aware_exact_eval_fallback_bm25_bound_verified` |
| 14 | 3.181 | 28 | 20 | `source_aware_vector_bm25_bound_verified` |
| 20 | 3.318 | 39 | 32 | `source_aware_promoted_vector_bm25_bound_verified` |

Forced BM25VC1 stream-prefetch q11/q14/q20:

| Query | Forced ms | Exact evals | Stream rows | Rows/tail | Refs/tail | Stop reason |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 11 | 4.633 | 50 | 4096 | 91.0 | 78.0 | `source_aware_ladder_vector_bm25_bound_verified` |
| 14 | 3.235 | 28 | 4096 | 204.8 | 272.2 | `source_aware_vector_bm25_bound_verified` |
| 20 | 3.143 | 39 | 4096 | 128.0 | 117.8 | `source_aware_promoted_vector_bm25_bound_verified` |

Decision:

- Do not integrate the current broad `BM25VC1` stream as a scheduler source.
- It is query-active, but not selective enough: it fans out to the 4096-row
  diagnostic cap while the actual BM25 tail under proof is only 20 to 45 rows.
- It does not reduce exact score evaluations.
- q11 becomes worse because the forced path changes the stop reason back to
  the ladder path.
- Actual tail-row compact telemetry is still useful: q11 reports a compact
  read estimate of `21` with `2.24x` read gain, and q20 reports a compact read
  estimate of `23` with `1.57x` read gain. This points to a tail-compact
  physical section rather than direct broad-stream scheduler integration.

Next development direction:

- design a new selective source contract rather than reusing the broad stream
  directly;
- the source should be tail-aware, not just query-label-aware;
- candidate rows should be ordered or bounded by per-label lexical upper, and
  should target the currently threatened BM25 tail rows;
- if this requires a new physical section, define it before modifying the C
  scheduler. The current candidate design is
  `BM25v_Tail_Compact_Source_Design.md`.
