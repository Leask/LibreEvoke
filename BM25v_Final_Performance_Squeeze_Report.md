# BM25v Final Performance Squeeze Report

Generated at: `2026-05-25`

## Decision

The final bounded performance pass does not change the product direction.

Source-Union V0 with `source_aware_verify_scalar_bound` remains the BM25v
productization path. The best current route is engineering hardening around the
product path, not another broad algorithm search.

The two bounded optimization tracks remain valid, but neither blocks the
experimental product/API gate:

- `BM25VP1` should keep the 256-level scalar-bound exact-fallback vector
  optimizer as the default implementation target.
- `BM25VR2` block-max/WAND-style pruning is worth a later decode-before-
  materialization C increment, but the current lexical source is not the
  dominant latency.

VectorChord/RabitQ and deeper frontier/scheduler variants remain diagnostic
only unless they can prove exact source-union parity through fallback.

## BM25VP1 Exact-Fallback Vector Optimizer

The promoted wrapper already reduced q300 full-vector reads from almost the
whole 5k window to about `595.57` rows, with q300 mean query latency around
`9.35 ms` and vector source latency around `1.70 ms`.

This pass rechecked scalar quantization levels on the same Snowflake 256-d
qrels-aware product artifacts. All variants preserve exact prefix coverage, but
lower levels are looser and therefore read more full-vector payload.

| Gate | Levels | Queries | Coverage failures | Mean target prefix | Mean full-vector candidates | Read reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q100 | 64 | `1342` | `0` | `420.27` | `1590.34` | `67.22%` |
| q100 | 128 | `1342` | `0` | `420.27` | `854.09` | `82.39%` |
| q100 | 256 | `1342` | `0` | `420.27` | `602.92` | `87.58%` |
| q300 | 128 | `3742` | `0` | `422.98` | `843.98` | `82.56%` |
| q300 | 256 | `3742` | `0` | `422.98` | `601.22` | `87.59%` |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q100-scalar-l64-current.json`
- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q100-scalar-l128-current.json`
- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q100-scalar-current.json`
- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q300-scalar-l128-current.json`
- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q300-scalar-current.json`

Conclusion:

- 256-level scalar-bound is the current exact-fallback optimum within the
  implemented compact scalar family.
- Further reductions require a new safe metadata shape, not a parameter tweak.
- Approximate ANN/RabitQ cannot become default unless it is wrapped in a
  certified exact fallback that preserves q100/q300 top-k set parity.

## BM25VR2 Block-Max / Decode Pruning

The q300 product wrapper shows BM25 source time is small: about `0.13 ms`.
However, BM25VR2 still touches about `77%` of the 5k window and decodes about
`17.8k` postings per query. That makes decode-before-materialization pruning a
reasonable medium-return engineering track.

The final C diagnostic sweep tested block sizes on a 2048-row fixture with
`k=100`. Bounds stayed safe with no top-k mismatch and no block-bound
violation.

| Block rows | Mean C process ms | Mean matched postings | Mean block refs | Mean skippable blocks | Mean skippable rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `12.356` | `1656.8` | `1512.2` | `195.2` | `779.2` |
| 8 | `12.027` | `1656.8` | `1001.8` | `20.8` | `165.6` |
| 16 | `11.894` | `1656.8` | `512.0` | `0.0` | `0.0` |
| 32 | `11.820` | `1656.8` | `256.0` | `0.0` | `0.0` |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-lexical-row-c-diag-final-block4-current.json`
- `docs/performance/data/diagnostics/bm25v-lexical-row-c-diag-final-block8-current.json`
- `docs/performance/data/diagnostics/bm25v-lexical-row-c-diag-final-block16-current.json`
- `docs/performance/data/diagnostics/bm25v-lexical-row-c-diag-final-block32-current.json`

The broader block-bound matrix confirms the same shape. Exact-scan block
bounds can skip rows, but they cost too much to be useful as a product path.
Cheap vector/block bound modes did not skip rows in the 5k fixture.

| Best case | Result |
| --- | ---: |
| `block_size=32`, `exact-scan` | `56.56%` block skip, `43.65%` scored-doc ratio, but about `281.84 ms` in the Python diagnostic. |
| Cheap vector bounds | Preserved correctness, but scored `100%` of documents in this fixture. |

Artifact:

- `docs/performance/data/diagnostics/bm25v-block-bound-matrix-final-squeeze-current.json`

Conclusion:

- BM25VR2 pruning should move earlier in C, before dense lexical row
  materialization.
- The first practical target is block-row metadata around `4` or `8`, but only
  if it reduces actual decode/source latency in q100 before q300 is run.
- This is not the current largest latency lever and should not delay
  product/API work.

## Source-Union Candidate / Rerank Boundary

The source-union rerank set is already tight: q300 reranks about `345.71` rows
on average while preserving exact top-k set parity. Fixed top256/top512-style
shrinks are therefore not acceptable as default behavior.

Any future source-limit change must include a certified fallback. If it cannot
maintain q100/q300 exact set parity, it stays diagnostic-only.

## Product-Path Engineering Priority

The remaining high-value work is now product engineering:

1. keep only `psql_bm25s_bm25v_query(...)` and
   `psql_bm25s_bm25v_explain(...)` as the product-shaped entry points;
2. hide scheduler/frontier/VU knobs behind diagnostics;
3. document and harden helper-driven build/inspect/rebuild lifecycle;
4. keep AM-native heap build as the next storage-hardening step, not a
   prerequisite for the experimental product gate;
5. run storage safety: generation metadata, field/vector declaration,
   crash/pinning/cleanup, cold/hot query latency;
6. add Commons arXiv/PubMed larger-window smoke before any production claim.

## Next Step

Move to the experimental product/API gate.

Do not restart broad BM25v algorithm exploration. Keep only these two bounded
performance tracks open:

- `BM25VP1` exact-fallback vector optimizer;
- `BM25VR2` decode-before-materialization block-max pruning.

Any C/SQL/AM change must rerun:

- q100 wrapper parity;
- q300 wrapper parity when q100 passes;
- BM25 main-path 10-run regression.
