# BM25v Phase 9 Report

Generated at: `2026-05-13T17:38:26+00:00`

## Scope

Phase 8 removed per-query segment rewrites with active split overlays, but the
overlay still carried a large VU4 active-gather section. Phase 9 adds a VU5
compact-proof overlay path that stores only the source-scheduler prefix needed
by the query guard.

The implementation keeps the old full-vector API for callers that already have
per-row vector upper values, but the batch harness now uses a prefix-only API.
That avoids rebuilding vector upper values for every base row when the overlay
only needs `k * compact_proof_prefix_multiplier` prefix rows.

## Correctness Guard

The compact-proof smoke guard covered `3` 500-document fixtures:
`all_exact=True`, `all_full_oracle_exact=True`.

The medium guard below uses four 5k fixtures, queries q0-q4, and five timing
repeats per query. It keeps exact and full-oracle exact results.

| Case | Exact | Full oracle exact | Query ms | SQL ms | Metadata ms | Segment write ms | Overlay bytes | VU5 bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa5k | True | True | 2.893 | 14.6 | 24.2 | 0.0 | 1452 B | 1372 B |
| quora5k | True | True | 2.539 | 12.8 | 12.4 | 0.0 | 1452 B | 1372 B |
| scidocs5k | True | True | 3.642 | 18.3 | 26.9 | 0.0 | 1452 B | 1372 B |
| scifact5k | True | True | 3.063 | 15.4 | 28.0 | 0.0 | 1452 B | 1372 B |

## Production-Like Phase 8 to Phase 9 Delta

This comparison uses four 5k fixtures, queries q0-q24, five timing repeats per
query, and disables full-oracle/source-coverage diagnostics. It measures the
intended production path rather than the diagnostic oracle path.

| Case | Phase 8 metadata ms | Phase 9 metadata ms | Metadata delta | Phase 8 overlay | Phase 9 overlay | Overlay delta | Phase 9 query ms | Phase 9 SQL batch ms | Phase 9 fused payload ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa5k | 219.9 | 20.5 | 10.7x | 63.6 KB | 1452 B | 44.8x | 2.433 | 12.3 | 0.0208 |
| quora5k | 151.4 | 13.0 | 11.6x | 43.5 KB | 1452 B | 30.7x | 2.378 | 12.0 | 0.0185 |
| scidocs5k | 237.1 | 23.0 | 10.3x | 65.6 KB | 1452 B | 46.3x | 2.639 | 13.3 | 0.0265 |
| scifact5k | 262.1 | 28.8 | 9.1x | 73.4 KB | 1452 B | 51.8x | 2.941 | 14.8 | 0.0165 |

## Current Interpretation

VU5 compact proof is a clear win for the active-overlay publish path. The
overlay shrinks from tens of KB to roughly 1.4 KB per query, and the metadata
construction path no longer materializes vector bounds for all rows.

The remaining costs are not full fused-score materialization anymore:

- Fused diagnostic payload is about 0.02 ms in the production-like run.
- Segment write is 0.0 ms because the static base segment is reused.
- The visible residual cost is query metadata construction. The `SQL batch ms`
  column covers five repeated SQL calls for each query index, while the
  per-call timing is represented by `query ms`.

## SQL Integration Readiness

The engine path is ready for the next SQL-facing prototype only if the SQL
integration preserves these constraints:

- Reuse the static generation/segment body across queries.
- Emit only compact VU5 query overlay metadata for the active source prefix.
- Keep the exact/full-oracle guard in the harness until the SQL path has its
  own recall matrix.
- Do not reintroduce per-query full fused-score or full-row vector-upper
  materialization.

The next engineering phase should target a persistent generation handle or
prepared query context so query metadata construction can be amortized without
changing the source-aware top-k kernel.
