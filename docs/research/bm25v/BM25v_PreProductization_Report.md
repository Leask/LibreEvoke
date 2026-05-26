# BM25v Pre-Productization Report

Generated at: `2026-05-13T17:58:07+00:00`

## Executive Decision

BM25v is ready to move from broad engine exploration into a focused
PostgreSQL-facing engineering prototype. It is not ready to be marketed as a
stable user-facing index yet.

The core engine direction is now credible:

- hybrid retrieval quality improves over lexical-only retrieval on the
  balanced BEIR fixtures;
- Snowflake 256 is the stronger default embedding line for the current
  workload;
- rabitq8 full-scan quantization is recall-neutral in the primary Snowflake
  runs;
- VectorChord/rabitq8 ANN candidates can get very close to exact quantized
  hybrid top-k under the conservative probe/window setting;
- VU5 compact-proof overlays preserve exactness on the full-oracle guard while
  making the production-like per-query overlay small enough to productize.

The remaining risk is not a single missing scheduler trick. The remaining risk
is product engineering: SQL API shape, storage lifetime, crash/recovery
behavior, background maintenance, replication/base-backup semantics, and
larger-scale validation.

## A. Engine Quality And Recall

The current productization baseline uses the balanced 2k BEIR fixtures
(`fiqa`, `quora`, `scidocs`, `scifact`), 50 queries per dataset, normalized
float exact hybrid scoring, and 256-dimensional embeddings.

| Model | Lexical recall@100 | Hybrid recall@100 | Hybrid delta | Hybrid nDCG@10 | Hybrid MAP@100 | rabitq8 recall delta |
| --- | --- | --- | --- | --- | --- | --- |
| Snowflake 256 | 0.816 | 0.897 | +0.081 | 0.696 | 0.643 | +0.000 |
| BGE-M3 256 | 0.816 | 0.874 | +0.058 | 0.691 | 0.641 | +0.001 |

Dataset-level recall:

| Dataset | Lexical recall@100 | Snowflake hybrid | BGE-M3 hybrid | Snowflake rabitq8 delta | BGE-M3 rabitq8 delta |
| --- | --- | --- | --- | --- | --- |
| fiqa | 0.799 | 0.950 | 0.911 | +0.000 | +0.000 |
| quora | 0.985 | 1.000 | 1.000 | +0.000 | +0.000 |
| scidocs | 0.521 | 0.658 | 0.626 | +0.000 | +0.004 |
| scifact | 0.960 | 0.980 | 0.960 | +0.000 | +0.000 |

Interpretation:

- Snowflake 256 should remain the default research baseline. Its mean
  recall@100 is `0.897`, versus `0.874` for BGE-M3 256 on the same fixture
  shape.
- BGE-M3 is still useful as a sensitivity guard, but it does not currently
  justify becoming the primary line.
- The Snowflake path correctly uses asymmetric embeddings: document embeddings
  and query embeddings come from their model-specific document/query encoding
  path in the prepared fixtures.
- rabitq8 full-scan does not reduce Snowflake recall@100 in this matrix.

## B. ANN Candidate Boundary

The ANN guard measures VectorChord/rabitq8 candidate quality against exact
quantized hybrid ranking. It is not the final BM25v executor; it is the
candidate-quality boundary we need before committing to an ANN-backed
product path.

Balanced setting:

| Model | Probes | Candidate K | Top-100 overlap | nDCG vs exact | Vector candidate recall | Qrels recall@100 | ANN ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Snowflake 256 | 64 | 100 | 0.906 | 0.9965 | 0.868 | 0.889 | 1.662 |
| BGE-M3 256 | 64 | 100 | 0.892 | 0.9962 | 0.868 | 0.875 | 1.672 |

Conservative setting:

| Model | Probes | Candidate K | Top-100 overlap | nDCG vs exact | Vector candidate recall | Qrels recall@100 | ANN ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Snowflake 256 | 128 | 300 | 0.998 | 0.9999 | 0.930 | 0.897 | 1.993 |
| BGE-M3 256 | 128 | 300 | 0.997 | 0.9999 | 0.938 | 0.875 | 1.957 |

Interpretation:

- The conservative setting is close enough to exact quantized hybrid ranking
  to be a viable SQL-prototype default: mean top-100 overlap is about `0.998`.
- The balanced setting is faster but loses enough candidate overlap that it
  should stay a tuning candidate, not a product default.
- The next prototype should preserve the ability to rerank exact fused scores
  after ANN candidate generation.

## C. VU5 Engine Readiness

Prefix-1 compact proof, q0-q4, full-oracle correctness guard:

| Case | Exact | Full-oracle exact | Query ms | SQL batch ms | Metadata ms | Overlay bytes | VU5 bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa5k | True | True | 2.939 | 8.9 | 21.9 | 332 B | 252 B |
| quora5k | True | True | 2.622 | 8.0 | 9.4 | 332 B | 252 B |
| scidocs5k | True | True | 3.105 | 9.4 | 23.0 | 332 B | 252 B |
| scifact5k | True | True | 3.250 | 9.8 | 22.3 | 332 B | 252 B |

Prefix-1 versus current prefix-8 production-like path, q0-q24, full oracle
disabled:

| Case | Prefix 1 query ms | Prefix 8 query ms | Prefix 1 metadata ms | Prefix 8 metadata ms | Prefix 1 fused payload ms | Prefix 8 fused payload ms | Prefix 1 overlay | Prefix 8 overlay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa5k | 2.618 | 2.433 | 18.7 | 20.5 | 0.0206 | 0.0208 | 332 B | 1452 B |
| quora5k | 2.625 | 2.378 | 10.7 | 13.0 | 0.0216 | 0.0185 | 332 B | 1452 B |
| scidocs5k | 3.056 | 2.639 | 23.5 | 23.0 | 0.0267 | 0.0265 | 332 B | 1452 B |
| scifact5k | 3.175 | 2.941 | 27.2 | 28.8 | 0.0167 | 0.0165 | 332 B | 1452 B |

Interpretation:

- Prefix-1 is exact on the q0-q4 full-oracle guard for all four 5k fixtures.
- Prefix-1 reduces overlay payload from `1452 B` to `332 B` and VU5 metadata
  from `1372 B` to `252 B` in the q0-q24 production-like runs.
- Prefix-8 remains the safer default until prefix-1 receives broader
  q0-q24 full-oracle or equivalent miss-diagnostic validation.
- The remaining production-like latency is no longer dominated by overlay
  payload size. PostgreSQL setup, active-gather packing, and SQL execution
  dominate the measured loop.

## D. Productization Assessment

Productization should proceed in one engineering phase, not in another broad
research phase.

Recommended status:

- `green`: proceed to a focused SQL/storage prototype;
- `yellow`: expose only as experimental or internal-facing until crash,
  recovery, and lifecycle tests are complete;
- `red`: do not promise a stable user-facing BM25v index yet.

Required gates before a product release:

1. Define one narrow SQL API for creating and querying a BM25v index. Avoid
   exposing research knobs such as prefix multipliers, source scheduler
   variants, and diagnostic fixture controls.
2. Store generations through PostgreSQL-managed storage with a clear cleanup
   and recovery story. The index-relation prototype is the current best
   direction, but it still needs free-list/cleanup, replication, and base
   backup validation.
3. Add crash/cancel tests for generation publish, aborted rebuild, interrupted
   background maintenance, and stale generation cleanup.
4. Validate recall and latency on larger standard fixtures and on a local
   copy of the real Commons workload after the SQL API exists.
5. Compare BM25v against the current product baseline: field-aware BM25 plus
   vector candidates plus C-backed hybrid fusion.
6. Keep VectorChord optional at the extension boundary. BM25v can use
   VectorChord/rabitq8 as the high-performance vector source, but core
   packaging should still have a stable fallback path.

Current storage smoke coverage already includes generation MVCC,
generation-crash recovery, index-relation storage, and index-relation crash
recovery. That is sufficient for prototype confidence, but not yet sufficient
for product release because cancel, cleanup, replication, and base-backup
behavior are still unproven.

## Productization Recommendation

The next concrete milestone should be:

```text
BM25v experimental SQL prototype:
single index definition, Snowflake 256 fixtures, rabitq8 candidate source,
VU5 compact-proof overlay, exact fused rerank, crash-safe generation publish.
```

Do not spend the next phase mainly on more threshold scheduler tuning. The
data says the engine is good enough to justify SQL integration work, and the
highest-value risks now live at the product boundary.

## Evidence Artifacts

- `docs/performance/data/diagnostics/bm25v-preproduct-embedding-balanced2k-20260513.json`
- `docs/performance/data/diagnostics/bm25v-preproduct-rabitq8-ann-balanced2k-20260513.json`
- `docs/performance/data/diagnostics/bm25v-preproduct-vu5-prefix1-5k-q0-4.json`
- `docs/performance/data/diagnostics/bm25v-preproduct-vu5-prefix1-5k-q0-24-perf.json`
- `docs/performance/data/diagnostics/bm25v-phase9-vu5-prefix-overlay-5k-q0-24-perf.json`
