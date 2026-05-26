# BM25v Phase 8 Report

Generated at: `2026-05-13T03:50:30+00:00`

## Scope

Phase 7 proved that the source-aware source-union path is correct, but it also
showed that the next bottleneck was not threshold scheduling. The dominant
costs were per-query full fused score materialization, per-query
segment/query metadata, and PostgreSQL setup/publish work.

Phase 8 therefore changes the harness direction to active split overlays:

- Build and publish the static base segment once per fixture.
- Keep query-specific section data in a small overlay instead of rewriting the
  full segment metadata.
- Add a production-like mode that skips full-oracle and source-coverage
  diagnostics so fused diagnostic payload cost is measured separately from the
  query path.

## Correctness Guard

The active-overlay smoke guard covered `3` 500-document fixtures:
`all_exact=True`, `all_full_oracle_exact=True`.

The medium guard below uses four 5k fixtures, queries q0-q4, and three timing
repeats per query. It preserves exact and full-oracle exact results while
eliminating per-query segment rewrites.

| Case | Exact | Full oracle exact | Phase 7 query ms | Active overlay query ms | Phase 7 segment write ms | Active overlay segment write ms | Overlay bytes | Publish saving |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa5k | True | True | 4.871 | 2.842 | 1139.2 | 0.0 | 73.0 KB | 99.871% |
| quora5k | True | True | 2.714 | 2.559 | 226.9 | 0.0 | 37.7 KB | 99.895% |
| scidocs5k | True | True | 4.476 | 3.057 | 1696.7 | 0.0 | 72.9 KB | 99.897% |
| scifact5k | True | True | 5.171 | 3.075 | 1968.4 | 0.0 | 66.5 KB | 99.913% |

## Cost Delta Against Phase 7

The comparison uses the Phase 7 q0-q4 source-aware medium guard as the
baseline. The active overlay path keeps correctness checks enabled here, so
full-oracle work is still present; this table isolates the segment/query
metadata and publish-path change.

| Case | SQL/setup improvement | Metadata improvement | Segment-write improvement |
| --- | --- | --- | --- |
| fiqa5k | 1241.8x | 10.5x | eliminated |
| quora5k | 448.0x | 7.2x | eliminated |
| scidocs5k | 1510.1x | 14.1x | eliminated |
| scifact5k | 1952.9x | 18.3x | eliminated |

## Production-Like Query Path

This run uses the same active-overlay path on four 5k fixtures, queries
q0-q24, three timing repeats per query, with full-oracle
and source-coverage diagnostics disabled. That is the closest current harness
view of the intended SQL execution path before API integration.

| Case | Mean query ms | SQL ms | Metadata ms | Fused payload ms | Segment write ms | Overlay bytes | Publish saving |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa5k | 2.749 | 8.4 | 219.9 | 0.0316 | 0.0 | 63.6 KB | 99.888% |
| quora5k | 2.702 | 8.2 | 151.4 | 0.0246 | 0.0 | 43.5 KB | 99.878% |
| scidocs5k | 3.056 | 9.3 | 237.1 | 0.0283 | 0.0 | 65.6 KB | 99.907% |
| scifact5k | 3.313 | 10.1 | 262.1 | 0.0257 | 0.0 | 73.4 KB | 99.904% |

## Conclusion

Active split overlays are the right next engineering direction. They keep the
source-aware top-k result exact in the correctness guard, remove per-query full
segment writes, and reduce the production-like fused diagnostic payload to
effectively zero.

The remaining material cost is now query-specific overlay metadata generation,
not fused-score oracle construction. The next implementation step should move
active-gather construction closer to the C reader/query executor and reuse
query metadata where possible, while keeping the main source-aware kernel and
quality guard unchanged.
