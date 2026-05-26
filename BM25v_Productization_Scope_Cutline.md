# BM25v Productization Scope Cutline

Generated at: `2026-05-25`

## Purpose

This document records the current BM25v productization cutline after the
Source-Union V0 gates, Deep Fusion closeout, and final bounded performance
squeeze.

It separates:

- work that remains active;
- work that is explicitly cut from the current productization path;
- work that is preserved only as diagnostic or future research evidence.

Historical reports remain in the repository for traceability, but they should
not be read as active implementation plans unless this cutline links them back
into scope.

## Active Productization Scope

| Area | Status | Reason |
| --- | --- | --- |
| Source-Union V0 executor | Keep as default | q100/q300 exact set parity is validated, candidate/rerank work is compact, and product wrappers already use it. |
| `psql_bm25s_bm25v_query(...)` | Keep as product-shaped entrypoint | It hides scheduler/frontier knobs and returns exact fused rowset results. |
| `psql_bm25s_bm25v_explain(...)` | Keep as product-shaped explain path | It exposes operational telemetry without exposing scheduler control. |
| Helper-driven table build | Keep for experimental V0 | `scripts/bm25v_build_index_from_table.py` is the smallest safe bridge from heap tables to PostgreSQL-owned immutable generations. |
| Index inspect/layout inspect/compact | Keep for ops | These functions are needed to validate visible generations, section layout, and cleanup. |
| `BM25VP1` 256-level scalar-bound vector source | Keep as certified fallback | It is exact-fallback/certified and reduces q300 full-vector reads to about `601` in the standalone gate. |
| `BM25VP2` RQ-affine vector source | Keep as default vector optimizer | It preserves q100/q300 prefix coverage in Python diagnostics, reduces full-vector reads by about `4.7%` versus scalar-global control, and is now wired into the C diagnostic/default wrapper path. |
| `BM25VX1` / vector precision metadata | Keep active | It records source precision, index precision, exact policy, metric, and vector-section ownership for product-shaped generations. |
| `BM25VQ1` q4/q8 affine payload | Keep diagnostic until q100/q300 pass | It supports BM25v-owned lower-precision vector-source experiments while preserving `BM25VV1` exact rerank by default. |
| `BM25VR2` + `BM25RW1` metadata | Keep as internal source detail | It preserves lexical scoring ownership and enables later decode-before-materialization pruning. |
| Storage safety gate | Keep active | Publish ordering, scan pinning, failed-publish invisibility, compaction guards, and restart survival are product-critical. |
| Commons larger-window smoke | Keep active | arXiv/PubMed style workloads are the target deployment shape and should validate cold/hot latency before product claims. |
| BM25 main regression | Keep active after C/SQL/AM changes | BM25v must not slow existing BM25s paths. |

## Cut From Current Productization

| Area | Decision | Reason |
| --- | --- | --- |
| Deep Fusion default executor | Cut | It did not beat Source-Union V0 under exact product constraints. |
| Field/term stored-bound or stored-cell frontier | Cut | Correctness is good, but materialization remains far above Source-Union V0. |
| ACORN/NaviX-style predicate-aware escape traversal | Cut | Real roots either behave like broad source scoring or lose q100 parity. |
| Fixed top256/top512 source shrinking | Cut | Source-union rerank is already tight; fixed shrinking is unsafe without certified fallback. |
| `source_aware_verify_pq` default | Cut | It reduces vector-source time but widens rerank candidates too much. |
| PQ residual bound as exact prefix gate | Cut | It preserves coverage but selects essentially the whole 5k window. |
| Full-vector bulk materialization | Cut | It improves the scoring loop but worsens total query latency through payload read cost. |
| RabitQ/VectorChord as default truth | Cut | Current q100 matrix is close but not exact, and candidate work is worse than Source-Union V0. |
| Public scheduler/frontier/VU knobs | Cut | They make research internals part of the API and would create immediate technical debt. |
| Public file/`bytea` segment scanners | Cut | They are diagnostics and storage bridges, not application API. |
| `BM25VS1` product dependency | Cut | It is query/benchmark-specific diagnostic score metadata. Product path must use `BM25VP1` + `BM25VR2`. |
| Multiple vector fields in V0 | Cut | One vector source is enough for the first product API and keeps gates tractable. |
| Mutable realtime BM25v maintenance in V0 | Cut | Immutable generation build/query must be product-stable before mutable tails are introduced. |

## Deferred, Not Cut

| Area | Deferred condition |
| --- | --- |
| AM-native heap `ambuild` | Start after helper-driven build/query/inspect/rebuild lifecycle is stable and documented. |
| BM25VR2 decode-before-materialization pruning | Start only as a bounded C increment, then run q100 before q300 and BM25 main regression after any C/SQL/AM change. |
| Dedicated BM25v prewarm/cache API | Start after cold/hot query telemetry shows a repeatable production need. |
| External VectorChord/RabitQ optimizer integration | Revisit only with certified exact fallback that preserves q100/q300 set parity and does not widen rerank rows. Internal RQ-affine is the current BM25v-owned `BM25VP2` vector optimizer. |
| Multi-vector fields and vector-column adapters | Start after the single-vector precision policy and BM25VQ1 gates are stable. |
| Mutable-tail/background maintenance | Revisit after immutable generation publish, scan pinning, cleanup, and rebuild lifecycle are stable. |
| More vector metrics or dimensions policy | Add only after a new q100/q300 matrix gates the metric and storage shape. |

## Remaining Active Work

1. Keep the public BM25v surface narrow:
   `psql_bm25s_bm25v_query(...)`,
   `psql_bm25s_bm25v_explain(...)`, and documented inspect/compact helpers.
2. Make declared field/vector metadata visible through build summaries and
   inspect/explain output.
3. Harden and document build, inspect, rebuild, compact, and cold/hot query
   lifecycle.
4. Run local user-table smoke after each lifecycle/API change.
5. Run storage safety smokes after generation-layout or publish changes.
6. Run q100 wrapper parity before q300 when query execution changes.
7. Run BM25 main 10-run regression after any C/SQL/AM change.
8. Run Commons arXiv/PubMed larger-window smoke before claiming production
   readiness.
9. Treat `BM25VQ1` q4/q8 as diagnostic until it passes q100/q300 exact set
   parity with `BM25VV1` exact rerank enabled.

## Decision Rule

If a new idea cannot preserve exact q100/q300 set parity, it remains
diagnostic-only.

If it preserves parity but expands source-union candidate/rerank work or
materializes more rows than Source-Union V0, it remains research-only.

If it requires public knobs for scheduler constants, frontier choice, or
segment internals, it is rejected from V0 productization.
