# BM25v Tail-Aware Physical Source Plan

Status: `BM25VU1` row projection and `BM25VU2` vector-upper input projection
are implemented as diagnostic segment sources. PostgreSQL now has an opt-in
`source_aware_verify_tail_vector_upper` scheduler that consumes `BM25VU2`
behind a conservative per-query guard.

Branch: `bm25v`

Latest estimator:
[docs/performance/reports/bm25v-tail-aware-source-20260506.md](../../performance/reports/bm25v-tail-aware-source-20260506.md).

Latest segment prototype checkpoint:
[docs/performance/reports/bm25v-tail-aware-proof-segment-20260506.md](../../performance/reports/bm25v-tail-aware-proof-segment-20260506.md).

Latest medium read-work checkpoint:
[docs/performance/reports/bm25v-tail-aware-proof-read-work-20260506.md](../../performance/reports/bm25v-tail-aware-proof-read-work-20260506.md).

Latest projection-guard checkpoint:
[docs/performance/reports/bm25v-tail-aware-guarded-probe-20260506.md](../../performance/reports/bm25v-tail-aware-guarded-probe-20260506.md).

Latest vector-upper payload checkpoint:
[docs/performance/reports/bm25v-tail-vector-upper-probe-20260506.md](../../performance/reports/bm25v-tail-vector-upper-probe-20260506.md).

Latest PostgreSQL hot-path checkpoint:
[docs/performance/reports/bm25v-tail-vector-upper-hotpath-20260506.md](../../performance/reports/bm25v-tail-vector-upper-hotpath-20260506.md).

## Problem

The current `source_aware_verify` scheduler is exact and stable, but pressure
queries still spend work proving threatened BM25 tail rows.

The existing alternatives are not good enough:

- broad `BM25VC1` query-label streams are query-active but not selective;
- current `BM25VT1` label/block projection covers the needed rows but still
  touches too many label/block refs;
- Tail-PQ has useful ordering signal but cannot skip or certify rows;
- coarse scheduler constants reduce little and risk shifting work into other
  stop reasons.

The remaining work is a physical-source problem, not another fixed multiplier
problem.

## Design Goal

Build a source that is tail-aware before it is field/term-aware.

The scheduler already knows the threatened BM25 tail window that needs proof.
The next source should use that window as the primary input, then use
field/term metadata only to batch, order, or tighten proof work for those rows.

It must not start from every active query label and then materialize a broad
corpus-sized stream.

## Correctness Boundary

The new source may be incomplete.

It can propose a smaller or better-ordered proof set, but it must not be the
only correctness certificate unless a conservative upper bound proves safety.

Allowed:

- batch vector-upper reads for known threatened rows;
- order known tail rows so exact checks raise the threshold earlier;
- group row-upper payloads into fewer physical reads;
- fall back to the current source-aware proof path when metadata is missing,
  incomplete, or too broad.

Not allowed:

- dropping a threatened BM25 tail row because a compact source did not return
  it;
- using PQ ADC as a fused-score bound;
- accepting approximate early stops in exact/full-oracle guard runs;
- changing final score semantics.

## Candidate Physical Shape

The next section should not be another broad label-to-block directory.

A better V1 candidate is a row-proof source, tentatively named `BM25VU1`:

| Part | Purpose |
| --- | --- |
| Row-to-proof-block directory | Map source row ids to compact proof blocks without scanning all active labels. |
| Proof blocks | Store compact safe vector-upper inputs or row-upper payloads for rows likely to appear in BM25 tail windows. |
| Optional label hints | Attach query-active labels to proof blocks as a filter or priority signal, not as the primary expansion key. |
| Local lexical upper summary | Store a conservative per-block lexical upper to prioritize or reject blocks when safe. |
| Fallback marker | Make missing rows explicit so the executor can fall back to the existing row-upper path. |

The storage may duplicate a compact proof payload for rows that are expensive
to prove, but it should not duplicate full vectors or full posting payloads.

The first benchmark prototype is diagnostic-only. It materializes `BM25VU1`
proof blocks and reads them with a standalone C diagnostic reader, then the
next stage compares read-work against the current row-upper proof path before
any C scheduler integration.

## Segment Prototype Plan

The prototype is intentionally narrow and immutable:

| Stage | Deliverable | Acceptance |
| --- | --- | --- |
| 1. Format contract | Python section constants, header/block/row structs, packer, validator, and summary helpers in `scripts/bm25v_segment_format.py`. | Roundtrip validates canonical offsets, dense row coverage, padding rows, block upper summaries, and malformed row rejection. |
| 2. Section wiring | `BM25VU1` can live under the shard-forest section directory without requiring lexical-row metadata. | `segment_file_summary()` reports `tail_aware_proof_metadata` and section tag `BM25VU1`. |
| 3. Reader | Standalone C reader `scripts/bm25v_tail_aware_proof_diag.c`. | Reader emits section summary and direct row-window proof projection while retaining proof-block refs for batching diagnostics. |
| 4. Parity tests | Python/C smoke tests. | `scripts/test_bm25v_segment_format.py` and `scripts/test_bm25v_tail_aware_proof_diag.py` pass. |
| 5. Boundary docs | Update this plan and benchmark guide. | Docs state this is diagnostic-only and not a scheduler shortcut. |

V1 format:

- section magic: `BM25VU1`;
- row proof payload: fixed 16-byte record `(row_id u64, lexical_upper f32,
  flags u32)`;
- block record: fixed 32-byte record `(block_id u64, row_start u64,
  row_count u64, lexical_upper_max f32, flags u32)`;
- block rows: configurable, default `32`;
- padding rows: explicit invalid rows so full-block reads remain canonical;
- projection semantics: direct fixed-offset row reads for requested row ids,
  with block ids reported as a batching/prioritization diagnostic;
- correctness role: batching/proof material only, never a standalone absence
  certificate.

## Vector-Upper Payload Checkpoint, 2026-05-06

`BM25VU1` proved the row-window projection shape, but it only stores
lexical-upper payloads. The hot source-aware proof path still needs
query-dependent vector-upper inputs: quantized code bytes, scalar
quantization error, segment mins, and segment steps.

This phase adds a diagnostic `BM25VU2` section:

- section magic: `BM25VU2`;
- fixed direct row projection: `(row_id u64, error f32, flags u32, code
  bytes)`;
- one canonical record per source row;
- the C reader computes `l2_code(code, mins, steps, query)`, subtracts the
  row error, clamps at zero, and applies the same fixed L2 normalization as
  the PostgreSQL hot path;
- it is a scheduler-ready input shape, not a query-result cache.

Implementation artifacts:

- packer, validator, summary, and row projection helpers in
  `scripts/bm25v_segment_format.py`;
- C diagnostic reader:
  `scripts/bm25v_tail_vector_upper_diag.c`;
- Python/C smoke:
  `scripts/test_bm25v_tail_vector_upper_diag.py`;
- medium analyzer:
  `scripts/analyze_bm25v_tail_vector_upper_probe.py`;
- JSON artifact:
  `docs/performance/data/diagnostics/bm25v-tail-vector-upper-probe-20260506-current.json`;
- report:
  `docs/performance/reports/bm25v-tail-vector-upper-probe-20260506.md`.

Medium result on SciDocs10k-trunc1536 q5/q11/q14 and Quora5k q5/q11/q14:

| Metric | Result |
| --- | ---: |
| Queries | 6 |
| Exact/full-oracle exact | 6 / 6 |
| Complete tail-row coverage | 6 / 6 |
| Guard use / fallback | 5 / 1 |
| Total row-read gain | 1.593x |
| Total vector payload-byte gain estimate | 1.574x |

The single fallback is important. Quora q14 already has contiguous vector
upper rows, so `BM25VU2` saves no rows and its per-row header makes payload
bytes slightly worse (`0.988x`). The correct scheduler behavior is therefore
guarded selection:

1. require exact/full-oracle exact guard status in the benchmark harness;
2. require a present and validated `BM25VU2` section;
3. require complete reconstructed tail-row coverage;
4. require positive row-read and payload-byte gain;
5. otherwise use the existing `source_aware_verify` proof path.

This checkpoint answers the previous design gap: `BM25VU2` can replace the
query-dependent vector-upper input reads when the guard accepts it. It does
not yet justify unconditional hot-path integration, and the current format
duplicates code/error payload for every row. The next production design should
either make the C scheduler consume this source behind the guard or reduce the
storage overhead with an offset/gather layout before making it a default
section.

## PostgreSQL Hot-Path Checkpoint, 2026-05-06

The first guarded PostgreSQL scheduler is implemented as
`source_aware_verify_tail_vector_upper`.

- Existing schedulers do not initialize or validate `BM25VU2`, so the default
  source-union path does not pay the section lookup cost.
- The scheduler validates `BM25VU2` only when selected.
- The guard accepts direct rows only when the BM25 tail has fewer direct rows
  and fewer estimated payload bytes than the legacy grouped code/error reads.
- Otherwise it falls back to the existing `source_aware_verify` vector-upper
  path.

Medium SciDocs10k q5/q11/q14 A/B:

| Scheduler | Exact | Full-oracle exact | Mean ms | Read rows | Overread rows | Read calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `source_aware_verify` | 3/3 | 3/3 | 1.970 | 29.33 | 10.33 | 14.67 |
| `source_aware_verify_tail_vector_upper` | 3/3 | 3/3 | 1.826 | 19.00 | 0.00 | 19.00 |

Report:
`docs/performance/reports/bm25v-tail-vector-upper-hotpath-20260506.md`.

Follow-up: BM25VU2 direct row reads now use bounded-span batching. The same
SciDocs10k q5/q11/q14 guard stayed exact and full-oracle exact. Contiguous-only
batching moved read calls from `19.00` to `18.67`; bounded spans moved them to
`16.33` with `22.00` rows read and `3.00` overread rows. That is useful, but
still above the legacy `14.67` read calls, so the next step remains an
offset/gather layout or physical row-order changes.

Second follow-up: the reader now gathers BM25VU2 records directly from payload
pages. It preserves exactness, reads only `19.00` requested rows, eliminates
overread, and keeps mean latency at `1.821ms` on the same guard. It still sees
`20.33` sparse page reads, so the remaining problem is physical clustering, not
per-row decode cost.

Third follow-up: `BM25VU3` adds the first scheduler-order physical clustering
prototype. The section contains a dense row-to-slot map plus vector-upper rows
stored in BM25 tail access order. The same scheduler now prefers VU3, then VU2,
then legacy. SciDocs10k q5/q11/q14 remained exact and full-oracle exact while
record page reads dropped to `7.00` for `19.00` requested rows and `0.00`
overread. Split telemetry showed the first VU3 reader still paid `2.00` map
page reads, for `9.00` total vector-upper payload page reads.

Fourth follow-up: `BM25VU3` v2 keeps an adaptive-width row-to-slot map for
fallback row lookups but bypasses it for BM25-tail prefetch. In that hot path,
the scheduler already knows the source-order slot and passes it directly into
the VU3 gather reader. The same SciDocs10k q5/q11/q14 repeat remained exact
and full-oracle exact while total vector-upper page reads moved from `9.00` to
`7.00`: `0.00` map pages and `7.00` record pages. This confirms that sparse
page fanout was the real bottleneck, and the current BM25-tail proof path no
longer pays row-to-slot map cost.

Fifth follow-up: wider validation showed that the direct slot assumption also
requires the writer and C reader to agree on tie-breaks. The writer now uses
`doc_id`, matching the C BM25 source comparator. SciDocs q0-q24 and Quora
q0-q24 both remained exact and full-oracle exact after the fix. A page-local
cache-fill reader decodes extra records from already-read VU3 pages; it is safe
but only marginally reduces page fanout. The remaining storage target is a
field/term-aware or compact proof section that avoids full BM25-order record
fanout.

## Query Flow

1. Run the current `source_aware_verify` seed.
2. If BM25 tail proof is needed, capture the threatened BM25 tail window.
3. Query `BM25VU1` by row window first, not by active label stream first.
4. Use field/term labels only to filter or order proof blocks inside that row
   window.
5. Batch row-upper or vector-upper reads from the returned proof blocks.
6. Verify exactness with the existing BM25 tail bound.
7. Fall back to the current source-aware path for missing or over-broad cases.

## First Diagnostic Questions

The next automated stage should answer these before changing the scheduler:

1. For SciDocs10k q5/q11/q14 and Quora5k q15/q21/q24, how many unique
   threatened tail rows need row-specific vector upper checks?
2. How many physical reads would a row-to-proof-block layout need at block
   sizes `8`, `16`, `32`, and `64`?
3. How much compact proof payload would be duplicated versus the current
   scalar-code/error layout?
4. Can query-active label hints reduce proof-block reads without losing
   threatened rows?
5. Does the diagnostic reduce stable counters, not just noisy latency?

## Acceptance Gate

A `BM25VU1` prototype can move toward C scheduler integration only if it shows:

- exact/full-oracle exact guard results;
- no increase in exact score evaluations;
- fewer row-upper read units or fewer tail proof phase costs on SciDocs10k
  q11/q20-style pressure;
- no Quora non-interference regression;
- storage overhead that is clearly bounded and explainable.

Reject if:

- the source only shifts work from scattered row reads into broad label scans;
- the storage overhead approaches full-vector duplication;
- wins appear only in single-run wall-clock timing;
- exactness depends on approximate PQ or incomplete label coverage.

## Benchmark Plan

Use the current V1 baseline first:

- SciDocs10k-trunc1536 q5/q11/q14, repeat 3;
- Quora5k q15/q21/q24, repeat 3;
- `source_aware_verify`;
- `stream_row_cap=0`;
- full-vector guard enabled through the existing harness.

Then add diagnostic-only `BM25VU1` estimators:

1. row-window proof-block estimator;
2. label-hinted proof-block estimator;
3. compact payload byte estimator;
4. repeat-stable before/after pressure reports.

Do not add a new hot-path scheduler mode until the estimator shows stable
read-work reduction.

## Estimator Checkpoint, 2026-05-06

This phase implemented the diagnostic-only row-window proof-block estimator:

- analyzer:
  `scripts/analyze_bm25v_tail_aware_physical_source.py`;
- regression test:
  `scripts/test_bm25v_tail_aware_physical_source.py`;
- JSON artifact:
  `docs/performance/data/diagnostics/bm25v-tail-aware-source-20260506-current.json`;
- report:
  `docs/performance/reports/bm25v-tail-aware-source-20260506.md`.

The estimator consumed the repeat-3 V1 pressure summaries for:

- SciDocs10k-trunc1536 q5/q11/q14;
- Quora5k q15/q21/q24.

It preserved the inherited exact/full-oracle exact guard status from those
inputs and reported `prototype_estimator_next`.

The stable signal is read-work, not single-run latency:

| Case | Repeated queries | Mean tail rows | Mean current reads | Mean estimated read gain | Mean payload byte gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| SciDocs10k-trunc1536 | 9 | 28.333 | 28.333 | 28.333 | 67.931 |
| Quora5k | 9 | 28.667 | 29.667 | 29.667 | 45.176 |

Interpretation:

- A row-window proof-block source is worth prototyping because it targets the
  exact remaining source-aware pressure point: proving threatened BM25 tail
  rows.
- The current result is still an estimator. It assumes a future storage layout
  can pack threatened rows in proof order.
- This does not justify scheduler integration yet. The next acceptable unit is
  a real `BM25VU1` segment-format prototype plus diagnostic reader that
  measures actual block lookup and decode work.

## Segment Prototype Checkpoint, 2026-05-06

The `BM25VU1` segment-format prototype and reader are now implemented:

- Python format:
  `scripts/bm25v_segment_format.py`;
- Python segment tests:
  `scripts/test_bm25v_segment_format.py`;
- C diagnostic reader:
  `scripts/bm25v_tail_aware_proof_diag.c`;
- Python/C parity smoke:
  `scripts/test_bm25v_tail_aware_proof_diag.py`;
- checkpoint report:
  `docs/performance/reports/bm25v-tail-aware-proof-segment-20260506.md`.

The prototype proves that a generation-owned immutable row-window proof-block
section can be packed, validated, summarized, and read from C without touching
the scheduler.

## Medium Read-Work Checkpoint, 2026-05-06

The medium artifact validation is now recorded in:

- analyzer:
  `scripts/analyze_bm25v_tail_aware_proof_read_work.py`;
- JSON artifact:
  `docs/performance/data/diagnostics/bm25v-tail-aware-proof-read-work-20260506-current.json`;
- report:
  `docs/performance/reports/bm25v-tail-aware-proof-read-work-20260506.md`.

The checkpoint reran source-aware guards with kept query outputs for:

- SciDocs10k-trunc1536 q5/q11/q14;
- Quora5k q5/q11/q14.

The source-union guard stayed exact and full-oracle exact on all six queries.
The analyzer then read the real kept `BM25VU1` sections through the C reader
and returned `candidate_medium_read_work_pass`.

| Dataset | Queries | Mean tail rows | Mean proof bytes | Mean row-read gain | Mean payload byte gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined | 6 | 23.333 | 373.333 | 1.438 | 92.359 |

Important interpretation:

- The original block-overread projection was rejected during this checkpoint
  because `block_rows=32` made proof-row overread larger than the existing
  row-upper telemetry.
- The accepted V1 reader semantics use direct fixed-offset row proof reads.
  Proof-block records remain useful for batching and prioritization, but the
  row payload does not need to be read by whole block.
- This is still diagnostic-only. The next step may be a guarded scheduler
  probe that uses `BM25VU1` only when it can prove all reconstructed tail rows
  and falls back to the current source-aware path otherwise.

## Projection-Guard Checkpoint, 2026-05-06

The diagnostic projection-guard simulation is now recorded in:

- analyzer:
  `scripts/analyze_bm25v_tail_aware_guarded_probe.py`;
- smoke test:
  `scripts/test_bm25v_tail_aware_guarded_probe.py`;
- JSON artifact:
  `docs/performance/data/diagnostics/bm25v-tail-aware-guarded-probe-20260506-current.json`;
- report:
  `docs/performance/reports/bm25v-tail-aware-guarded-probe-20260506.md`.

The guard consumes the medium read-work rows and decides, per query, whether
the current `BM25VU1` row projection covers the reconstructed tail window or
would need to fall back.

Required conditions:

- source-union and full-oracle results are exact;
- `BM25VU1` is present in the kept segment artifact;
- reconstructed BM25 tail rows match projected proof rows exactly;
- no projected tail row is missing;
- row-read and payload-byte gains pass configured thresholds.

Current medium result:

| Queries | Projection pass | Fallback | Total row-read gain | Total payload-byte gain |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 6 | 0 | 1.593 | 102.341 |

This is not yet enough to replace the C scheduler proof path. The current
`BM25VU1` payload stores row lexical-upper values, while the remaining runtime
cost comes from query-dependent vector-upper proof work in
`psql_bm25s_bm25v_score_source_vector_upper_l2()`. The next design step is a
scheduler-ready payload that stores or derives the vector-upper inputs for the
same guarded tail rows. Only after that payload exists should a C scheduler
probe be added.
