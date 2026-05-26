# BM25v Engine Exploration Closeout

Status: engine exploration closeout for the pre-SQL phase

Branch: `bm25v`

Date: 2026-05-12

## Scope

This closeout covers BM25v engine-quality exploration before mainstream
SQL/API productization. The goal is to decide whether the engine direction is
technically grounded, which directions have been accepted or rejected, and what
must be true before BM25v should enter a mainstream implementation phase.

This document deliberately does not define new SQL syntax, user-facing API
names, DDL, or extension packaging. Those belong after the engine gate.

## Closeout Decision

The pre-SQL exploration phase is complete. Broad unattended exploration should
stop here unless a new workload contradicts the current evidence.

The accepted engine direction is:

- exact source-union execution over generation-owned lexical and vector
  sources;
- `BM25VU5` compact-proof metadata for query-active vector-upper proof inputs;
- exact/full-oracle validation as the hard correctness gate;
- guarded source-aware proof paths, not fixed candidate-window semantics;
- split-publish style benchmark/prototype infrastructure so query-specific
  metadata can be evaluated without republishing the whole base generation.

The branch should not proceed by adding more fixed scheduler constants, broad
field/term streams, or approximate PQ/vector shortcuts. The next engineering
phase can start from the `BM25VU5` compact-proof section and focus on storage,
SQL/API, and access-method integration boundaries.

## Current Engine Baseline

The current baseline is the active-gather-only split-overlay path summarized in
[BM25v_Phase6_Report.md](BM25v_Phase6_Report.md).

| Case | Queries x repeats | Exact | Full oracle | Mean ms | Mean overlay payload |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quora5k | 25 x 10 | yes | yes | 2.455 | 44.6 KB |
| FiQA5k | 25 x 10 | yes | yes | 2.604 | 65.1 KB |
| SciDocs5k | 25 x 10 | yes | yes | 2.769 | 67.2 KB |

`BM25VU5` is the accepted successor to the `BM25VU4` active-gather baseline.
It stores only a query-local compact proof prefix in BM25 source order and
falls back to the existing vector-upper sources when the proof prefix does not
cover a requested source-order slot.

Latest same-branch pre-SQL validation:

| Case | Path | Queries x repeats | Exact | Full oracle | Mean ms | Mean SQL ms | Mean overlay payload |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora500 | VU4 split overlay | 3 x 2 | yes | yes | 2.354 | 4.817 | 3.75 KB |
| Quora500 | VU5 compact proof | 3 x 2 | yes | yes | 2.195 | 4.491 | 0.75 KB |
| Quora5k | VU4 split overlay | 25 x 3 | yes | yes | 2.352 | 7.151 | 44.55 KB |
| Quora5k | VU5 compact proof | 25 x 3 | yes | yes | 2.279 | 6.936 | 0.81 KB |
| SciDocs5k | VU5 compact proof | 25 x 3 | yes | yes | 2.465 | 7.472 | 0.81 KB |
| Quora500 | VU5 short-prefix fallback | 1 x 2 | yes | yes | 2.274 | 153.025 | 2.43 KB |

The short-prefix fallback run used a compact-proof prefix multiplier of `1`.
It proves that `BM25VU5` does not have to cover every requested row to stay
correct: uncovered slots use the older safe fallback readers.

For the medium VU5 runs, the compact-proof section itself was `732B` and
contained `40` proof rows, a compact row ratio of `0.008` on the 5k fixtures.

The source-union contract was also re-run on 2026-05-12:

```bash
python3 scripts/benchmark_bm25v_source_union_contract.py \
  --reuse-existing \
  --output /tmp/bm25v-engine-closeout-source-union.json \
  --markdown-output /tmp/bm25v-engine-closeout-source-union.md \
  --work-dir /tmp/bm25v-engine-closeout-source-union
```

Artifact:
`docs/performance/data/diagnostics/bm25v-engine-closeout-source-union-20260512.json`

| Case | Recall | Miss | Mean ms | Rerank | Score evals |
| --- | ---: | ---: | ---: | ---: | ---: |
| beir-fiqa-bge-m3-500 | 1.000 | 0.00 | 1.843 | 24.3 | 47.1 |
| beir-scidocs-bge-m3-500 | 1.000 | 0.00 | 1.664 | 20.2 | 41.6 |
| beir-quora-bge-m3-500 | 1.000 | 0.00 | 1.451 | 23.0 | 45.0 |
| beir-scifact-bge-m3-500 | 1.000 | 0.00 | 2.479 | 22.9 | 44.6 |
| beir-scifact-bge-m3-5k | 1.000 | 0.00 | 16.289 | 24.0 | 47.4 |

The lightweight guarded SQL/C smoke was also re-run:

```bash
python3 scripts/test_bm25v_source_aware_guard.py \
  --cases quora500 \
  --query-indices 0-4 \
  --query-limit 5 \
  --query-repeats 3 \
  --batch \
  --active-gather-only \
  --split-publish-overlay \
  --no-require-stream-decode \
  --max-load1 40 \
  --resource-check-sleep-seconds 10 \
  --resource-check-timeout-seconds 1800 \
  --work-dir /tmp/bm25v-engine-closeout-guard-smoke \
  --output /tmp/bm25v-engine-closeout-guard-smoke/summary.json
```

Artifact:
`docs/performance/data/diagnostics/bm25v-engine-closeout-guard-smoke-20260512.json`

Result: `all_exact=true`, `all_full_oracle_exact=true`, `all_success=true`,
mean query latency `2.276ms`, and mean split-overlay payload `4.0KB` on the
Quora500 q0-q4 smoke.

## Exploration Matrix

| Direction | Status | Evidence | Decision |
| --- | --- | --- | --- |
| Research survey and architecture boundary | Accepted | [BM25v_Research_Report.md](BM25v_Research_Report.md), [BM25v_Research_Plan.md](BM25v_Research_Plan.md) | Keep exact fused ranking as the default contract. Treat semantic codebooks, PQ, and vector bounds as acceleration layers, not final ranking truth. |
| Exact oracle and benchmark harness | Accepted | [BM25v_Benchmark_Guide.md](../../../BM25v_Benchmark_Guide.md), `scripts/benchmark_bm25v_oracle.py`, `scripts/benchmark_bm25v_postgres.py` | Keep the exact/full-oracle gate. Do not promote engine changes without stable JSON artifacts. |
| Generation-owned source-union executor | Accepted as V1 baseline | [BM25v_Source_Union_Contract_Report.md](BM25v_Source_Union_Contract_Report.md), 2026-05-12 source-union re-run | Keep as the central pre-SQL engine shape. |
| Active-gather split-overlay (`BM25VU4`) | Superseded by `BM25VU5`, retained as fallback/evidence | [BM25v_Phase6_Report.md](BM25v_Phase6_Report.md), [docs/performance/reports/bm25v-next5-postmerge-exploration-20260511.md](../../performance/reports/bm25v-next5-postmerge-exploration-20260511.md) | Keep the code path as fallback while the VU5 path remains opt-in in the harness. |
| Compact proof split-overlay (`BM25VU5`) | Accepted as the pre-SQL engine target | 2026-05-12 `quora5k`, `scidocs5k`, and fallback guard runs | Keep. It preserves exact/full-oracle exactness and reduces query-specific overlay payload from tens of KB to sub-KB in the medium guards. |
| Full query overlay | Rejected for hot path | [BM25v_Phase6_Report.md](BM25v_Phase6_Report.md) | Correct but too large: about 5.3 MB/query and about 48-50ms mean on medium fixtures. |
| Fixed k-seed candidate reduction | Rejected | [BM25v_Phase6_Report.md](BM25v_Phase6_Report.md) | Exactness held, but SciDocs regressed about 9.3%. Do not pursue fixed seed reduction. |
| Low-risk scheduler knob sweeps | Closed | [BM25v_Automation_Phase_Plan.md](BM25v_Automation_Phase_Plan.md) | Current defaults are better than the tested variants. Further fixed-threshold tuning is low yield. |
| Half-vector scheduler | Rejected as default, retained as diagnostic | [BM25v_Next_Phase_Report.md](BM25v_Next_Phase_Report.md), `bm25v-scheduler-choice-half-vector-current.json` | Correctness-safe but not stable across FiQA/SciDocs. No hot-path promotion. |
| Learned/simple scheduler-choice classifier | Rejected for current telemetry set | [BM25v_Next_Phase_Report.md](BM25v_Next_Phase_Report.md), `scripts/analyze_bm25v_scheduler_choice.py` | There is oracle headroom, but leave-one-dataset-out rules are not safe enough yet. |
| Broad `BM25VC1` field/term stream | Rejected as scheduler source | [BM25v_Field_Term_Source_Phase_Plan.md](BM25v_Field_Term_Source_Phase_Plan.md) | Too broad: thousands of stream rows for tens of threatened tail rows. |
| Current `BM25VT1` tail-compact label/block layout | Rejected as scheduler source, retained as diagnostic | [BM25v_Tail_Compact_Source_Design.md](BM25v_Tail_Compact_Source_Design.md), [BM25v_Tail_Compact_Automation_Plan.md](BM25v_Tail_Compact_Automation_Plan.md) | Full-label projection covers the needed rows but fans out nearly corpus-wide; filtered projection still touches too many refs. |
| Tail-PQ ordering | Rejected for C hot path, retained offline | [BM25v_Tail_PQ_Automation_Plan.md](BM25v_Tail_PQ_Automation_Plan.md) | PQ ADC has useful byte and ordering signal but cannot skip or certify rows. Revisit only if a large-tail workload makes exact-check ordering a measured bottleneck. |
| `BM25VU1` proof row projection | Accepted diagnostic milestone | [BM25v_Tail_Aware_Physical_Source_Plan.md](BM25v_Tail_Aware_Physical_Source_Plan.md) | Useful format proof. Not scheduler-ready by itself because it lacks query-dependent vector-upper inputs. |
| `BM25VU2` vector-upper direct rows | Accepted as guarded diagnostic input | [BM25v_Tail_Aware_Physical_Source_Plan.md](BM25v_Tail_Aware_Physical_Source_Plan.md) | Solves vector-upper input shape but still has sparse read-call/page shape issues. |
| `BM25VU3` scheduler-order clustering | Accepted as evidence, not final | [BM25v_Tail_Aware_Physical_Source_Plan.md](BM25v_Tail_Aware_Physical_Source_Plan.md) | Removes row-to-slot map overhead and reduces page reads, but full BM25-order record fanout remains. |
| O(1) sparse score cache | Accepted | [BM25v_Next_Phase_Report.md](BM25v_Next_Phase_Report.md) | Keep. It reduced source-union materialization cost without changing exactness. |
| Sparse duplicate row-set replacement | Rejected | [BM25v_Next_Phase_Report.md](BM25v_Next_Phase_Report.md) | Candidate-sized row-set lookup cost exceeded dense bitmap cost at current scale. |
| Lazy `doc_id` reader | Accepted as transitional guard | [BM25v_Next_Phase_Report.md](BM25v_Next_Phase_Report.md) | Keep to bound large-generation workspace. Long-term fix is carrying `doc_id` in source-order/active-gather sections. |
| Guarded source-union probe extension | Accepted | [BM25v_Next_Phase_Report.md](BM25v_Next_Phase_Report.md) | Keep only behind the large-prefix reuse gate. Ungated form regressed. |

## Validation Run

The following fast checks passed on 2026-05-12:

```bash
python3 scripts/test_bm25v_segment_format.py
python3 scripts/test_bm25v_source_union_segment.py
python3 scripts/test_bm25v_tail_vector_upper_diag.py
python3 scripts/test_bm25v_vector_pq_diag.py
python3 scripts/test_bm25v_tail_compact_diag.py
python3 scripts/test_bm25v_tail_aware_proof_diag.py
python3 scripts/test_bm25v_tail_aware_guarded_probe.py
python3 scripts/test_bm25v_oracle.py
```

These checks cover the current engine-only surface: segment format,
source-union segment oracle, vector-PQ C diagnostic, tail-aware proof C
diagnostic, tail-compact C diagnostic, tail-vector-upper C diagnostic, and
exact oracle smoke.

## What Is Now Closed

The following exploration families should not receive more unattended time
unless new evidence changes the workload:

- fixed candidate-window or fixed seed shrinkage;
- further broad scheduler constants;
- broad query-label stream materialization;
- current `BM25VT1` label/block fanout layout;
- PQ as a certificate or skip condition;
- full query overlays for the hot path;
- source-order `doc_id` hot-loop prefiltering;
- dense-to-linear sparse score-cache substitution;
- simple hand-tuned or small-telemetry scheduler classifiers.

## What Remains Before Main Stream

The remaining work is no longer broad engine exploration. It is engineering:

1. Decide the SQL/API and index-storage boundary for `BM25VU5` without
   exposing research-only knobs as a public interface.
2. Preserve the current exact/full-oracle contract when the path moves from
   harness-controlled segments into PostgreSQL-owned storage.
3. Add production-grade publish, crash recovery, generation pinning, and
   VACUUM/maintenance semantics before treating BM25v as a real index access
   method.
4. Add branch-versus-`main` performance regression only once there is a
   productized path to compare against. The current `main` line does not expose
   the BM25v engine path.

Known non-blocker:

- Split-overlay runs currently do not expose the same detailed VU5 explain
  telemetry as direct per-query segment runs. Correctness and payload-size
  evidence are present; richer explain telemetry can be added during SQL/API
  productization if needed.

## Mainstream Readiness Assessment

BM25v is not ready to be released as a complete new index yet. It is ready to
leave broad pre-SQL engine exploration and enter a focused engineering phase.

Reason:

- correctness and benchmark contracts are now strong;
- enough losing directions have been rejected to avoid further broad search;
- `BM25VU5` has the right query-specific metadata scale;
- the remaining gap is storage, SQL/API, and access-method engineering, not
  another scheduler/layout search.

The next phase should therefore be short and implementation-focused:

```text
BM25VU5 compact proof section -> PostgreSQL-owned storage boundary -> SQL/API planning -> access-method integration
```
