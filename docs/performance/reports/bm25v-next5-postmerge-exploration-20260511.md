# BM25v Post-Merge Next-5 Exploration

This pass re-established the `bm25v` branch after merging current `main` and
then completed the next five bounded exploration checks. The goal was not to
add another scheduler tweak blindly, but to verify whether the current
tail-vector-upper path is still healthy and whether the next useful work is
still physical fanout reduction.

## Checks Completed

1. **Post-merge packaging guard.** The local `0.4.7` full-install SQL did not
   create the experimental `bm25v` access method, even though the upgrade path
   still contained it. The full-install SQL now includes the same bm25v AM and
   diagnostic function surface, and `CREATE EXTENSION psql_bm25s` on a fresh
   database exposes `pg_am.amname = 'bm25v'`.
2. **macOS symbol export guard.** PostgreSQL could not resolve bm25v C symbols
   from a fresh backend while the dylib was built with hidden visibility. The
   bm25v SQL-callable entry points are now explicitly exported with
   `PGDLLEXPORT`, matching the intended extension boundary.
3. **Harness exposure.** The source-aware pressure guard now accepts
   `source_aware_verify_tail_vector_upper`, so VU3/tail-vector-upper checks can
   run through the same correctness harness as the stable scheduler.
4. **Medium Quora5k comparison.** On q0-q2 with repeat `2`, both
   `source_aware_verify` and `source_aware_verify_tail_vector_upper` stayed
   exact and full-oracle exact. Tail-vector-upper averaged `1.948ms` versus
   `2.138ms` for the baseline in this noisy local run, with the same mean exact
   score evaluations (`31.667`).
5. **SciDocs10k tail-vector-upper guard.** On SciDocs10k-trunc1536 q5/q11/q14,
   tail-vector-upper stayed exact and full-oracle exact with mean query latency
   `2.585ms`, mean exact score evaluations `36.0`, and no stream decode path
   activity.

## Benchmark Artifacts

- `docs/performance/data/diagnostics/bm25v-next5-postmerge-quora-source-aware-20260511.json`
- `docs/performance/data/diagnostics/bm25v-next5-postmerge-quora-tail-vector-upper-20260511.json`
- `docs/performance/data/diagnostics/bm25v-next5-postmerge-scidocs10k-tail-vector-upper-20260511.json`
- `docs/performance/data/diagnostics/bm25v-next5-default-sql-smoke-20260511.json`

## Result

The current VU3/tail-vector-upper path is still correct after the main merge
and remains a useful guarded hot path. The result does not change the earlier
direction: row-to-slot map cost has already been removed from the hot path, and
the remaining structural bottleneck is sparse record-page fanout. The next
productive stage should therefore target a compact proof or field/term-aware
physical section that reduces record-page fanout, not another source scheduler
heuristic.

One harness limitation remains visible: source-aware pressure checks rebuild
the fixture segment per query, so wall-clock time is dominated by setup rather
than query execution. Future benchmark automation should add a reusable
per-case segment mode before running broader q0-q24 sweeps.

## VU4 Follow-Up

The next pass promoted the existing active-gather prototype into the explicit
`BM25VU4` direction and added the missing validation surface:

- Python segment-format tests now exercise `BM25VU4` roundtrip and active-row
  projection.
- Source-union benchmark JSON now carries
  `tail_vector_upper_active_gather_metadata`, including active record count and
  active-row ratio.
- The pressure summary now records active-gather bytes, records, and ratio.

Focused results:

| Case | Query set | Exact | Full oracle | Mean ms | Mean VU4 records | Mean active ratio | Mean map reads | Mean record reads |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora5k | q0-q2, repeat 2 | yes | yes | 2.222 | 2247.667 | 0.450 | 0.000 | 1.333 |
| SciDocs10k-trunc1536 | q5/q11/q14 | yes | yes | 3.242 | 9775.000 | 0.978 | 0.000 | 1.667 |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vu4-quora-tail-vector-upper-20260511.json`
- `docs/performance/data/diagnostics/bm25v-vu4-scidocs-tail-vector-upper-20260511.json`

The structural result is stronger than the single-run latency signal: VU4
removes row-to-slot map reads and reduces sparse VU3 record-page fanout to
about one or two record reads for these focused query sets. SciDocs still has a
high active-row ratio, so the next design gate is whether VU4 can remain small
on broader q0-q24 workloads or whether it needs a stricter per-query compact
proof source.

## VU4 q0-q24 Broader Validation

The broader validation used the same `source_aware_verify_tail_vector_upper`
scheduler with database reuse enabled in the harness. Database reuse removes
per-query DROP/CREATE DATABASE overhead, but it does not remove the dominant
query-specific segment construction cost for VU4.

| Case | Queries | Exact | Full oracle | Mean ms | Wall s | Mean VU4 records | Mean active ratio | Mean map reads | Mean record reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora5k | 25 | yes | yes | 1.961 | 458.7 | 2773.720 | 0.555 | 0.000 | 1.160 |
| SciDocs5k | 25 | yes | yes | 2.214 | 1295.0 | 4188.840 | 0.838 | 0.000 | 1.040 |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vu4-quora-q0-q24-20260511.json`
- `docs/performance/data/diagnostics/bm25v-vu4-scidocs5k-q0-q24-20260511.json`

The result validates VU4 correctness across full q0-q24 sweeps on two medium
fixtures. The structural page-read goal holds: map reads stay at zero and
record reads stay around one page on average. The remaining harness issue is
clear: q0-q24 wall time is now dominated by rebuilding query-specific VU4
segments. The next automation step should be an in-process batch harness that
loads fixtures and builds the compacted generation once, then emits per-query
VU4 sections without reloading/repartitioning the dataset for every query.

## In-Process Batch Harness

The batch harness now loads the fixture and builds the compacted generation once
per case, while still emitting query-specific VU4 sections for each query. This
keeps the correctness contract unchanged and removes the avoidable repeated
fixture/generation setup from broader validation loops.

| Case | Queries | Exact | Full oracle | Mean ms | Wall s | Mean VU4 records | Mean active ratio | Mean map reads | Mean record reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora5k batch | 25 | yes | yes | 2.033 | 268.4 | 2773.720 | 0.555 | 0.000 | 1.160 |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vu4-batch-quora-q0-q24-20260511.json`
- `docs/performance/data/diagnostics/bm25v-vu4-batch-quora-pressure-20260511.json`

Compared with the earlier Quora5k q0-q24 database-reuse sweep (`458.7s`),
batch mode reduces wall time to `268.4s` while preserving exact and
full-oracle exact results. This confirms the harness direction is useful, but
also shows the remaining cost is still per-query VU4/query-specific section
construction rather than fixture loading alone.

The follow-up cache splits query-independent vector-hIVF shard-forest metadata
from query-specific sections. The batch runner now builds shard payloads,
record order, BM25 stats, field/term postings, PQ metadata, and full-vector
metadata once per case. Each query still emits its score table, query
projection, VU4 active gather section, and final packed segment.

| Case | Queries | Exact | Full oracle | Mean ms | Wall s | Mean VU4 records | Mean active ratio | Mean map reads | Mean record reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora5k cached batch | 25 | yes | yes | 1.912 | 219.3 | 2773.720 | 0.555 | 0.000 | 1.160 |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vu4-cached-batch-quora-q0-q24-20260511.json`
- `docs/performance/data/diagnostics/bm25v-vu4-cached-batch-quora-pressure-20260511.json`

Compared with the first batch pass, cached static metadata reduces Quora5k
q0-q24 wall time from `268.4s` to `219.3s` without changing exactness or
structural read metrics. The remaining harness cost is now more narrowly
localized to per-query VU4 active-gather packing, per-query segment write, and
PostgreSQL setup for each diagnostic query.

The next pass moves PostgreSQL setup to a per-case source-union SQL context,
reuses fused row scores between metadata emission and the source-union payload,
and caches the static segment body. The batch runner also exposes an explicit
`--active-gather-only` benchmark mode that emits BM25VU4 active-gather metadata
without the full BM25VU3 gather fallback. Correctness still has the static
tail-vector-upper section as a fallback, but VU3-specific gather page-read
metrics are unavailable in this mode.

| Case | Queries | Exact | Full oracle | Mean ms | Wall s | Metadata ms | Segment write ms | Fused payload ms | SQL ms | Mean VU4 records | Mean map reads | Mean record reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora5k active-only batch | 25 | yes | yes | 2.455 | 117.5 | 905.2 | 213.0 | 241.4 | 2913.6 | 2773.720 | 0.000 | 1.160 |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vu4-activeonly-quora-q0-q24-20260511.json`
- `docs/performance/data/diagnostics/bm25v-vu4-activeonly-quora-pressure-20260511.json`

Compared with the first batch pass, wall time improves from `268.4s` to
`117.5s`. Compared with cached static metadata plus the original per-query SQL
setup, wall time improves from `219.3s` to `117.5s`. The active-only mode is
still an explicit benchmark option rather than the default production layout:
it is useful for measuring whether BM25VU4 can replace BM25VU3 on query sets
where active gather covers all threatened rows.

## Active-Only Cross-Dataset Validation

The next exploration expanded `--active-gather-only` from Quora5k to two more
medium fixtures, SciDocs5k and FiQA5k, using the same q0-q24 query range. Both
cases stayed exact and full-oracle exact, so active-only is no longer a
Quora-only signal. The larger active ratios also show why this remains a
prototype/evaluation mode: some datasets require most rows in the active
section, even though page reads stay compact.

| Case | Queries | Exact | Full oracle | Mean ms | Wall s | Metadata ms | Segment write ms | Fused payload ms | SQL ms | Mean VU4 records | Mean active ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciDocs5k active-only batch | 25 | yes | yes | 2.534 | 498.4 | 3761.6 | 1701.1 | 856.6 | 12916.1 | 4188.840 | 0.838 |
| FiQA5k active-only batch | 25 | yes | yes | 2.784 | 395.5 | 2936.4 | 1174.3 | 645.4 | 10442.6 | 4059.160 | 0.812 |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vu4-activeonly-cross-q0-q24-20260511.json`
- `docs/performance/data/diagnostics/bm25v-vu4-activeonly-scidocs5k-q0-q24-20260511.json`
- `docs/performance/data/diagnostics/bm25v-vu4-activeonly-fiqa5k-q0-q24-20260511.json`

The query path itself remains fast. The harness bottleneck is now concrete:
per-query metadata packing is roughly `2.9s` to `3.8s`, segment writing is
roughly `1.2s` to `1.7s`, and SQL publish/setup is roughly `10s` to `13s` per
query on these medium fixtures. This means the next high-leverage automation
work is not another scheduler heuristic. It is a split-publish diagnostic path:
publish the query-independent base segment once, then inject only
query-specific BM25VU4 metadata for each query. That path should preserve the
current exactness contract while removing the dominant benchmark overhead.

## Split-Publish Estimator

The follow-up instrumentation now records the size model for that split-publish
path. It does not change C query semantics yet; it measures how much data would
have to move if the query-independent base segment were published once and each
query only supplied its BM25VU4/query-specific overlay.

| Case | Queries | Exact | Full oracle | Mean ms | Wall s | Full segment MB | Base segment MB | Query delta KB | Estimated publish saving | SQL ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora5k split-estimate active-only batch | 25 | yes | yes | 2.405 | 118.1 | 34.96 | 34.89 | 67.4 | 0.998 | 2921.9 |

Artifact:

- `docs/performance/data/diagnostics/bm25v-vu4-split-estimate-quora-q0-q24-20260511.json`

This confirms the next API/harness change is worth doing. The current path
publishes about `35MB` per query even though the query-specific metadata delta
averages only about `67KB`. A split-publish diagnostic can therefore reduce
per-query publish bytes by roughly three orders of magnitude while preserving
the same base segment and exact rerank path.

## Source-Aware Scheduler Repeat-10 Validation

The next pass broadened the active-only source-aware scheduler validation from
single or focused query sets to q0-q24 with repeat `10` on three medium
fixtures:

```bash
python3 scripts/test_bm25v_source_aware_guard.py \
  --cases quora5k,fiqa5k,scidocs5k \
  --query-limit 25 \
  --query-repeats 10 \
  --batch \
  --active-gather-only \
  --split-publish-overlay \
  --no-require-stream-decode \
  --work-dir /tmp/bm25v-extend-probe-cross-q0-q24-r10 \
  --output /tmp/bm25v-extend-probe-cross-q0-q24-r10/summary.json
```

| Case | Queries x repeats | Exact | Full oracle | Mean ms |
| --- | ---: | ---: | ---: | ---: |
| Quora5k | 25 x 10 | yes | yes | 2.455 |
| FiQA5k | 25 x 10 | yes | yes | 2.604 |
| SciDocs5k | 25 x 10 | yes | yes | 2.769 |

This is now the current medium validation baseline for the guarded source-aware
path. Correctness is stable across the three fixtures; the remaining work is
latency and harness efficiency, not correctness repair.

### Rejected k-seed candidate reduction

We tested a smaller source-aware BM25 seed by reducing
`PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_BM25_MULTIPLIER` from `2.0` to
`1.0`, then reran the same q0-q24 repeat-10 sweep:

| Case | Baseline mean ms | k-seed mean ms | Delta | Exact | Full oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quora5k | 2.455 | 2.417 | -1.5% | yes | yes |
| FiQA5k | 2.604 | 2.648 | +1.7% | yes | yes |
| SciDocs5k | 2.769 | 3.027 | +9.3% | yes | yes |

The k-seed variant preserved exactness, but the latency signal was mixed and
regressed SciDocs substantially. The change was reverted. This is useful
negative evidence: fixed threshold reduction is not the next high-leverage
path. The next scheduler work should reduce score materialization through a
source-aware convergence proof or a physical layout that lowers source-order
record fanout, not by shrinking the initial BM25 source window blindly.

The full short-term phase assessment, including the full-overlay rejection and
C telemetry smoke, is recorded in
[BM25v_Phase6_Report.md](../../research/bm25v/BM25v_Phase6_Report.md).
