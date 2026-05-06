# BM25v Tail-Aware Projection Guard

This report simulates the projection guard that a future scheduler mode would need before it can use a tail-aware physical source. It checks tail-row coverage and read shape only.

- Read-work input: `docs/performance/data/diagnostics/bm25v-tail-aware-proof-read-work-20260506-current.json`
- Decision: `projection_guard_ready_needs_vector_upper_payload`
- Used / fallback: `6` / `0`
- Total projection row-read gain: `1.593x`
- Total compact payload-byte gain estimate: `102.341x`
- Scheduler caveat: current `BM25VU1` stores lexical upper payloads, so it does not yet replace query-dependent vector-upper code/error reads.

| Case | Query | Decision | Tail rows | Current rows | Proof rows | Current bytes | Proof bytes | Row gain | Byte gain |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scidocs10k-trunc1536 | 5 | `tail_aware_projection_guard_pass` | 20 | 25 | 20 | 25700.000 | 320 | 1.250 | 80.312 |
| scidocs10k-trunc1536 | 11 | `tail_aware_projection_guard_pass` | 40 | 101 | 40 | 103828.000 | 640 | 2.525 | 162.231 |
| scidocs10k-trunc1536 | 14 | `tail_aware_projection_guard_pass` | 20 | 26 | 20 | 26728.000 | 320 | 1.300 | 83.525 |
| quora5k | 5 | `tail_aware_projection_guard_pass` | 20 | 27 | 20 | 27756.000 | 320 | 1.350 | 86.737 |
| quora5k | 11 | `tail_aware_projection_guard_pass` | 20 | 24 | 20 | 24672.000 | 320 | 1.200 | 77.100 |
| quora5k | 14 | `tail_aware_projection_guard_pass` | 20 | 20 | 20 | 20560.000 | 320 | 1.000 | 64.250 |

Guard contract:

- The source-union and full-oracle checks must already be exact.
- `BM25VU1` must be present in the kept segment artifact.
- The reconstructed BM25 tail rows must equal the projected proof rows, with no missing row.
- Projection row-read and compact payload-byte gains must pass the configured minimums.
- Any failure falls back to the existing `source_aware_verify` path.

Next requirement: a scheduler-ready section must store or derive the query-dependent vector-upper inputs needed by `psql_bm25s_bm25v_score_source_vector_upper_l2()`, otherwise this remains a projection/layout checkpoint rather than a hot-path replacement.
