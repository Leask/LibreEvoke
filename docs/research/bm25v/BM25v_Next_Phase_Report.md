# BM25v Next-Phase Engineering Report

Status: V1 source-union baseline frozen; next phase is tail-aware physical source

Branch: `bm25v`

## Scope

This report advances the four immediate BM25v goals:

1. fix the benchmark contract for the current winning source-union path;
2. close the PostgreSQL/C scoring-truth gap for the winning path;
3. define the minimal generation metadata needed by that path;
4. compare BM25v against the existing late-fusion hybrid helper.

The current V1 state is now separately summarized in
[BM25v_V1_Status.md](BM25v_V1_Status.md). The next design target is recorded
in
[BM25v_Tail_Aware_Physical_Source_Plan.md](BM25v_Tail_Aware_Physical_Source_Plan.md).

Latest V1 repeat regression:
[docs/performance/reports/bm25v-v1-regression-20260506.md](../../performance/reports/bm25v-v1-regression-20260506.md).
The checkpoint kept exact/full-oracle exactness on SciDocs10k-trunc1536
q5/q11/q14 and Quora5k q15/q21/q24 with repeat `3`. Mean/median exact score
evaluations stayed at `36.0` for both cases.

Latest tail-aware physical-source estimate:
[docs/performance/reports/bm25v-tail-aware-source-20260506.md](../../performance/reports/bm25v-tail-aware-source-20260506.md).
The estimator kept the same exact/full-oracle exact input boundary and returned
`prototype_estimator_next`. This is evidence for a real `BM25VU1`
row-window proof-block segment prototype, not permission to add another
scheduler shortcut.

Latest `BM25VU1` segment prototype:
[docs/performance/reports/bm25v-tail-aware-proof-segment-20260506.md](../../performance/reports/bm25v-tail-aware-proof-segment-20260506.md).
The prototype adds immutable section packing, validation, summary reporting,
and a standalone C reader. It still does not touch the scheduler.

Latest `BM25VU1` medium read-work validation:
[docs/performance/reports/bm25v-tail-aware-proof-read-work-20260506.md](../../performance/reports/bm25v-tail-aware-proof-read-work-20260506.md).
The analyzer uses kept source-union query artifacts and the C reader to
measure real proof rows/bytes. It returned
`candidate_medium_read_work_pass` with exact/full-oracle exactness preserved.
This is the first acceptable evidence for a guarded scheduler probe.

Latest `BM25VU1` projection-guard simulation:
[docs/performance/reports/bm25v-tail-aware-guarded-probe-20260506.md](../../performance/reports/bm25v-tail-aware-guarded-probe-20260506.md).
The guard checks exactness, section presence, complete tail-row projection,
and positive read-work gains. The medium checkpoint passed all six queries
with no fallback. This is still a projection/layout checkpoint: current
`BM25VU1` stores lexical-upper payloads, while the C hot proof path needs
query-dependent vector-upper code/error inputs. The next engineering step is
to design that scheduler-ready payload for the same guarded tail rows.

Latest `BM25VU2` vector-upper input probe:
[docs/performance/reports/bm25v-tail-vector-upper-probe-20260506.md](../../performance/reports/bm25v-tail-vector-upper-probe-20260506.md).
`BM25VU2` stores direct row projection of quantized code bytes plus row error,
so the C reader can compute the same query-dependent vector upper bound as
the hot proof path. The medium probe stayed exact/full-oracle exact and
covered all reconstructed tail rows. It accepted 5 of 6 queries and fell back
on one contiguous-tail query where payload bytes would be slightly worse. This
supports a guarded C scheduler experiment, not unconditional replacement.

Latest guarded PostgreSQL hot-path checkpoint:
[docs/performance/reports/bm25v-tail-vector-upper-hotpath-20260506.md](../../performance/reports/bm25v-tail-vector-upper-hotpath-20260506.md).
The opt-in `source_aware_verify_tail_vector_upper` scheduler validates and
uses `BM25VU2` only when a per-query row/payload guard beats the legacy
code/error range-read path. On SciDocs10k q5/q11/q14 it stayed exact and
full-oracle exact, removed vector-upper overread (`10.33` rows to `0`), and
kept mean latency within noise (`1.970ms` baseline vs `1.826ms` guarded
BM25VU2). The remaining limitation is read-call shape: direct rows reduce
payload work but can increase individual read calls until a batched/gather
layout is implemented.
The cheap batching follow-up is now implemented. Contiguous-only batching
preserved exactness on SciDocs10k q5/q11/q14 and reduced read calls only
slightly (`19.00` to `18.67`) because the tail rows are sparse. Bounded-span
batching keeps the same exactness and moves read calls to `16.33`, with
`22.00` rows read and `3.00` overread rows. This is the best current BM25VU2
span-copy path, but it still does not beat legacy read-call count. A subsequent
page-gather reader keeps the same dense row format while decoding sparse rows
directly from payload pages. It preserves exactness, reads only the requested
`19.00` rows with `0.00` overread, and runs in the same latency band
(`1.821ms` mean on the SciDocs10k q5/q11/q14 guard). Sparse page fanout remains,
leaving scheduler-order clustering or a gather-oriented section as the next real
storage lever.
That lever now has a first prototype: optional `BM25VU3` stores vector-upper
records in BM25 tail access order and uses a row-to-slot map for lookup.
SciDocs10k q5/q11/q14 stayed exact/full-oracle exact and page reads dropped to
`9.00` total payload page touches for the same `19.00` requested rows with no
overread: `2.00` row-to-slot map pages plus `7.00` clustered record pages. This
validates the physical clustering direction. A 3-sweep repeat stayed exact and
full-oracle exact with `1.774ms` mean latency, but local load still means timing
should be treated as secondary to the stable structural read metrics.
The current follow-up closes the map overhead for the BM25-tail hot path:
`BM25VU3` v2 keeps an adaptive-width map for fallback row lookups but passes
BM25 source-order slots directly into the gather reader during tail prefetch.
The 3-sweep SciDocs10k q5/q11/q14 repeat stayed exact/full-oracle exact and
reduced total vector-upper page reads from `9.00` to `7.00` by removing the
`2.00` map page reads. Record page reads remain `7.00`, rows remain `19.00`,
and overread remains `0.00`.
Expanded validation then found and fixed a direct-slot ordering edge: VU3 must
use the same `doc_id` tie-break as the C BM25 source comparator. With that fix,
SciDocs q0-q24 and Quora q0-q24 both stayed `25/25` exact and full-oracle
exact. A page-local VU3 cache-fill follow-up is safe but only marginally helps
record fanout: SciDocs q0-q24 moved record pages from about `8.00` to `7.96`,
while Quora still needed `9.36` record pages. This means the next real storage
step is no longer row-to-slot mapping; it is a compact proof or field/term-aware
physical section that reduces full-record page fanout.
The latest repeat-10 active-only source-aware validation is recorded in
[docs/performance/reports/bm25v-next5-postmerge-exploration-20260511.md](../../performance/reports/bm25v-next5-postmerge-exploration-20260511.md).
It kept exact/full-oracle exactness on Quora5k, FiQA5k, and SciDocs5k q0-q24.
A k-seed candidate-reduction probe was rejected after it regressed SciDocs by
about `9.3%` despite preserving exactness. This reinforces the same design
direction: do not keep adding fixed threshold scheduler tweaks; reduce full
fused score materialization through source-aware convergence proof or a
physical layout that lowers source-order record fanout.
The completed short-term phase review is summarized in
[BM25v_Phase6_Report.md](BM25v_Phase6_Report.md).

The pre-SQL engine exploration closeout is summarized in
[BM25v_Engine_Exploration_Closeout.md](BM25v_Engine_Exploration_Closeout.md).

## 1. Benchmark Contract

The source-union benchmark contract is now executable through:

```bash
python3 scripts/benchmark_bm25v_source_union_contract.py
```

The contract fixes the current winning shape:

- PQ ADC vector candidate source;
- postings-backed BM25 candidate source;
- cached axis-adaptive source expansion;
- exact fixed-score rerank of the final candidate union.

Current artifacts:

- JSON:
  `docs/performance/data/diagnostics/bm25v-source-union-contract-current.json`
- Markdown:
  `BM25v_Source_Union_Contract_Report.md`

Current result summary:

| Case | Recall | Miss | Mean ms | Rerank | Score evals | Final v/b |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FiQA 500 | 1.000 | 0.00 | 1.770 | 24.3 | 47.1 | 1.15 / 1.50 |
| SciDocs 500 | 1.000 | 0.00 | 1.643 | 20.2 | 41.6 | 1.10 / 1.30 |
| Quora 500 | 1.000 | 0.00 | 1.431 | 23.0 | 45.0 | 1.00 / 1.55 |
| SciFact 500 | 1.000 | 0.00 | 2.458 | 22.9 | 44.6 | 1.00 / 1.50 |
| SciFact 5k | 1.000 | 0.00 | 15.965 | 24.0 | 47.4 | 1.02 / 1.68 |

Interpretation:

- The path is exact on all current contract cases.
- Adaptive source growth consistently lowers final rerank count versus the
  best fixed exact `v1/b2` candidate budget.
- Python latency is not always lower because adaptive probes still evaluate
  extra exact scores. This is the C bridge opportunity: preserve the smaller
  final union while making probe scoring and score reuse cheaper.

## 2. PostgreSQL/C Diagnostic Bridge

The repository already has a PostgreSQL/C fused-frontier bridge:

- explicit row-score fused diagnostic;
- lexical upper metadata diagnostic;
- generation-owned score table diagnostic;
- lexical-row owned score source;
- vector-owned score source;
- explain timing and source telemetry.

Current validation run:

```bash
python3 scripts/test_bm25v_postgres_index_relation.py --docs 64
```

Result: passed.

Additional diagnostic smoke:

```bash
python3 scripts/benchmark_bm25v_postgres_segment.py \
  --dataset-mode clustered-synthetic \
  --docs 512 \
  --dimensions 16 \
  --segment-block-size 256 \
  --shard-forest-metadata \
  --index-fused-diagnostic \
  --warmup 1 \
  --repeats 2 \
  --output /tmp/bm25v-postgres-fused-smoke.json
```

Result summary:

- `success=true`;
- explicit fused diagnostic exact top-k match: `true`;
- lexical-row-owned score source exact top-k match: `true`;
- index-relation block skip ratio: `0.5`;
- index-relation mean latency: about `0.261ms`;
- lexical-row-owned fused mean latency: about `0.149ms`.

The winning Python source-union path now has two explicit PostgreSQL/C scoring
contracts:

- generation-owned scoring, which uses `BM25VR2` lexical postings and stored
  quantized vector codes;
- optional full-vector scoring, which adds `BM25VV1` row-major `float4`
  vectors so the C bridge can score against original vectors.

This keeps the production-sized quantized path intact while giving the
benchmark harness a direct scoring-truth mode for scheduler experiments. The
diagnostic C bridge remains deliberately narrow:

```text
psql_bm25s_bm25v_index_query_source_union(...)
```

Target behavior:

1. derive vector candidates from generation-owned compressed vector codes;
2. derive BM25 candidates from generation-owned lexical row postings;
3. grow vector and BM25 source budgets with cached axis-adaptive logic;
4. exact rerank the final union through the same score-source interface used
   by the existing fused diagnostics;
5. expose explain fields matching the Python contract:
   final vector multiplier, final BM25 multiplier, final rerank count, exact
   score evaluations, probe overhead, and stop reason.

Acceptance gate:

- output top-k matches the Python source-union contract for the same fixture;
- recall is exact with zero oracle misses;
- normal BM25 benchmarks remain unaffected;
- explain output is sufficient to compare C probe cost against Python probe
  cost.

## 3. Minimal Generation Metadata

Current generation sections already cover several required pieces:

| Section | Current role |
| --- | --- |
| `BM25VF1` | shard forest and hIVF physical layout |
| `BM25VL1` | term-centric node lexical upper metadata |
| `BM25VR2` | lexical row-score postings |
| `BM25VD1` | section directory for optional metadata |
| `BM25VS1` | diagnostic score table |

The source-union C bridge needs one additional vector-candidate slice before
it can faithfully represent the Python contract. The Python segment format now
implements this first slice:

| Proposed slice | Purpose |
| --- | --- |
| `BM25VP1` | PQ ADC codebooks, row codes, and vector source parameters |

Current `BM25VP1` status:

- Python packer, validator, summary reader, and array decoder are implemented.
- The section lives under the existing `BM25VD1` section directory.
- The validator checks canonical offsets, row count, dimensions,
  subvector count, centroid count, code width, codebook bytes, and code bytes.
- Segment format tests cover roundtrip and bad-row-count rejection.
- `BM25VR2` now has a Python postings decoder, so the harness can read both
  vector and lexical candidate sources from segment-owned metadata.
- `scripts/test_bm25v_source_union_segment.py` writes a segment containing
  `BM25VP1` and `BM25VR2`, decodes both sections, and verifies that the
  reconstructed source-union top-k matches the in-memory oracle.
- `scripts/bm25v_vector_pq_diag.c` is the first C diagnostic reader for
  `BM25VP1`. It reads a segment file, locates the vector-PQ section, computes
  PQ ADC top-k, and emits JSON.
- `scripts/test_bm25v_vector_pq_diag.py` compiles that C reader and checks its
  top-k rows, doc ids, and distances against the Python ADC oracle.
- `scripts/benchmark_bm25v_vector_pq_diag.py` records the current C/Python
  parity contract in
  `docs/performance/data/diagnostics/bm25v-vector-pq-c-diag-current.json`.
  The current 1,024-document smoke covers five synthetic queries with
  `mismatch_count=0` and max distance error about `1.6e-8`. Its C timing is a
  process-level diagnostic timing, not an in-process PostgreSQL latency target.
- `scripts/bm25v_lexical_row_diag.c` is the first C diagnostic reader for
  `BM25VR2`. It reads a segment file, locates lexical row postings, applies
  query-time field weights, and emits BM25 candidate top-k JSON.
- `scripts/benchmark_bm25v_lexical_row_diag.py` records the C/Python parity
  contract in
  `docs/performance/data/diagnostics/bm25v-lexical-row-c-diag-current.json`.
  The current 1,024-document smoke covers five synthetic queries with
  `mismatch_count=0` and max score error about `7.5e-7`.

The minimal V1 source-union generation should therefore contain:

- document id and row ordering metadata;
- scalar or full-vector payload for exact vector scoring;
- `BM25VP1` PQ ADC source metadata for fast vector candidates;
- `BM25VR2` lexical row postings for BM25 candidate generation and scoring;
- query-independent BM25 stats needed by fixed-score rerank;
- fusion/scoring parameter metadata sufficient to reject incompatible queries;
- optional `BM25VL1` upper metadata for later certified fused-frontier work.

Important boundary:

- `BM25VS1` remains diagnostic-only because it is query/fusion-specific.
- Production source-union should compute row scores from generation-owned
  query-independent data, not from precomputed per-query score tables.

## 4. Existing Hybrid Helper Comparison

The current public hybrid helper remains the deployable production API:

```sql
psql_bm25s_hybrid_fuse_candidates(...)
```

It is intentionally late fusion:

- BM25 indexes own BM25 candidate retrieval;
- vector extensions own vector candidate retrieval;
- SQL materializes candidate windows;
- the C helper normalizes, weights, deduplicates, and sorts candidates.

This is a good stable boundary for today's extension because it keeps vector
support optional and does not force a new physical engine.

BM25v is aiming at a different layer:

| Area | Existing hybrid helper | BM25v target |
| --- | --- | --- |
| Candidate generation | external SQL windows | generation-owned sources |
| Candidate budget | user-provided `candidate_k` | adaptive internal growth |
| Data ownership | separate BM25/vector indexes | one immutable generation |
| Score cache | per function call input arrays | executor-owned score source |
| Maintenance | separate indexes | shared generation lifecycle |
| Query shape | late fusion helper | eventual single index scan |

The contract result justifies continuing BM25v: it shows exact top-k can be
kept with small final unions across multiple BEIR fixtures. The remaining
work is not ranking theory; it is moving source ownership, score caching, and
adaptive source scheduling into the PostgreSQL/C generation path.

Current implementation boundary after the `BM25VP1` work:

- Existing hybrid helpers still own production hybrid search. They are stable,
  vector-extension-agnostic, and good for deployments that already have
  separate BM25 and vector indexes.
- BM25v now owns the vector candidate source in the segment format and has a
  C diagnostic reader for PQ ADC candidates.
- BM25v now also has a C diagnostic reader for `BM25VR2` lexical candidates.
- BM25v now has the first PostgreSQL source-union diagnostic entrypoints:
  `psql_bm25s_bm25v_index_query_source_union(...)` and
  `psql_bm25s_bm25v_index_query_source_union_explain(...)`. They read
  generation-owned `BM25VP1` vector PQ candidates and `BM25VR2` lexical row
  candidates, run the cached axis-adaptive source expansion, and exact-rerank
  the final union through the existing generation-owned score source.
- The source-union C path no longer materializes and sorts a full source-order
  array for every source. It keeps only the bounded prefix implied by
  the next adaptive probe, then grows the materialized prefix only if the
  scheduler actually expands that source. When
  shard/hIVF metadata is available, the vector source now builds a bounded
  shortlist from nearest shard/leaf row ranges and computes PQ ADC only inside
  that shortlist. Indexes without that metadata still fall back to the previous
  full PQ scan. The lexical source still scans its row-score source, so this is
  the first source-shortlist bridge rather than the final two-sided streaming
  scheduler.
- This remains a BM25v engineering diagnostic, not a production replacement for
  `psql_bm25s_hybrid_fuse_candidates(...)`.

## Recommended Next Work

Completed:

- Add `BM25VP1` to the Python segment writer/validator.
- Add Python decoders for `BM25VP1` and `BM25VR2`.
- Add a small C reader for `BM25VP1` that emits PQ ADC vector candidates.
- Add a JSON C/Python parity contract for that C reader.
- Add a small C reader for `BM25VR2` that emits BM25 posting candidates.
- Add a JSON C/Python parity contract for that lexical reader.
- Add the first PostgreSQL source-union query/explain diagnostic over
  generation-owned `BM25VP1` and `BM25VR2`.
- Add `--index-source-union-diagnostic` to the PostgreSQL segment benchmark
  harness. This attaches `BM25VP1`, runs the source-union SQL API, and records
  timing/explain telemetry without enabling the older fused-frontier
  diagnostic.
- Replace full source-order materialization with bounded source prefixes in
  the PostgreSQL source-union diagnostic.
- Add a shard/hIVF-backed vector source shortlist for the PostgreSQL
  source-union diagnostic. On the local SciFact+BGE-M3 5k fixture, this keeps
  exact source-union parity and reduces source-union mean time from about
  `8.80ms` to the observed `4.13ms`-`5.15ms` range; the vector-source phase
  drops from about `4.59ms` to about `1.35ms`.
- Track touched rows while building the dense `BM25VR2` row-score cache, then
  build the source-union BM25 order from those touched rows instead of scanning
  every dense row. On the same 5k fixture this keeps exact parity and trims the
  BM25 source phase from roughly `0.048ms` to roughly `0.038ms`; the important
  effect is removing an O(total rows) lexical-source pass for larger tables.
- Make the vector shortlist source-aware by passing `field:term` query labels
  into the shard reader and preserving the shard label-match bit in the vector
  source range ordering. This keeps exact parity on the 500 and 5k fixtures and
  lets vector PQ ADC spend its bounded row budget on shards that are both
  vector-near and lexically relevant. A 5-repeat local SciFact+BGE-M3 5k run
  reports about `3.66ms` mean source-union time, with the vector-source phase
  around `1.24ms`.
- Keep source-union exact rerank sparse by skipping full dense vector score
  precompute for the source-union score source. The older lexical-row fused
  frontier still may precompute vector scores when its scale thresholds say the
  dense cache is worthwhile, but source-union only scores the final candidate
  union. On the local GIST1M 20k vector-only fixture, the source-union setup
  phase stays effectively zero (`score_source_setup_ms` about `0.002ms`) while
  the vector source scans a bounded PQ/hIVF row prefix. This removes a hidden
  O(total rows) setup cost from the large-table source-union diagnostic.
- Add an exact vector source fallback for source-union queries with no usable
  lexical row source. A PQ shortlist is a useful vector candidate source in
  hybrid mode, but it is not a certified exact vector oracle when it is the
  only source. The fallback scans exact vector scores to build the vector
  source prefix only for vector-only or lexical-miss cases. On the local GIST1M
  20k fixture this changes source-union from approximate PQ-only output to
  exact oracle parity. Batched code-span reads reduce the fallback from about
  `25.3ms` mean / `20.0ms` vector-source time to about `21.8ms` mean /
  `17.6ms` vector-source time.
- Move BM25v exact L2 code scoring onto an ARM NEON path when available, with
  scalar fallback elsewhere. On the same GIST1M 20k vector-only source-union
  diagnostic, the exact fallback drops to about `7.6ms` mean and `3.9ms`
  vector-source time while preserving exact oracle parity. The SciFact+BGE-M3
  5k hybrid source-union guard remains exact and keeps the bounded PQ/hIVF
  source path (`vector_scanned_rows=1280`).
- Replace per-row PQ centroid scans in the source-union vector source with a
  query-time ADC lookup table and squared-distance ordering. Final ranking is
  still exact-reranked through the generation score source; the LUT only
  accelerates approximate vector source materialization. A tiled SciFact 5k
  local diagnostic keeps exact oracle parity with
  `vector_scanned_rows=1280`, `vector_scan_ranges=6`, and lowers vector-source
  time to about `0.36ms`.
- Add a PostgreSQL API/planner contract guard for the source-union SQL
  entrypoints. The index-relation smoke now verifies both query and explain
  SRFs stay `STABLE`, `STRICT`, `PARALLEL UNSAFE`, set-returning, and keep the
  expected default-argument shape. This keeps the diagnostic bridge explicit
  while it is still not a planner-native index scan path.
- Expose source materialization depth in the source-union explain output.
  `vector_order_count` and `bm25_order_count` now show how many source-order
  rows were materialized before adaptive probing, separate from final
  `vector_candidate_count` / `bm25_candidate_count`. On the tiled SciFact 5k
  diagnostic the path materializes `160 / 160` source-order rows but only
  consumes `10 / 10` candidates in the stable final union, making lazy or
  streaming source scheduling the next measurable target.
- Lazily materialize source-order prefixes in the PostgreSQL source-union
  diagnostic. The first materialized prefix now covers only the next adaptive
  probe instead of the whole `k * max_multiplier` ceiling; if the scheduler
  later needs a larger vector or BM25 budget, that source order is rebuilt to
  the required prefix. On the same tiled SciFact 5k diagnostic, exact parity is
  preserved while `vector_order_count` and `bm25_order_count` fall from
  `160 / 160` to `20 / 20`; vector scanned rows fall from `1280` to `1024`,
  and phase timing moves from about `0.36ms` vector source / `0.05ms` BM25
  source to about `0.29ms` vector source / `0.006ms` BM25 source. End-to-end
  mean latency is still noisy at this scale, so the phase counters are the
  primary signal.
- Add a PostgreSQL source-union sweep harness for multi-query guardrails:
  `scripts/benchmark_bm25v_postgres_source_union_sweep.py` runs the existing
  segment benchmark across query indices and aggregates exactness, latency,
  phase timings, source-order depth, scan ranges, and score evaluations. This
  makes the next scheduler iterations less dependent on one-query noise. A
  two-query SciFact 5k smoke keeps `all_exact=true` with mean source-union time
  about `2.31ms`.
- Split source-union score-source setup telemetry and remove full BM25VR2
  directory validation from the query hot path. The hot path now trusts
  immutable generation-owned lexical row metadata after header/section bounds
  checks, while the term lookup and postings decoder still validate the ranges
  they actually touch. A 10-query SciFact 5k sweep preserves exact parity and
  reduces `lexical_metadata_ms` from about `0.188` to `0.052`; aggregate
  `score_source_setup_ms` falls from about `0.437` to `0.303`.
- Add finer lexical posting-decode telemetry and replace per-posting cached
  reads with contiguous per-posting-list payload copies. Telemetry showed the
  hot path was not page misses or cross-page fallback: the 10-query SciFact 5k
  sweep averaged about `14.8k` decoded postings and `29.7k` cached-reader hits
  per query. The decoder now copies each selected posting list through the same
  payload-page cache and then decodes varints and `float4` scores from a local
  contiguous buffer. A 10-query / 10-repeat SciFact 5k sweep keeps
  `all_exact=true`; mean source-union latency is about `2.475ms`,
  `score_source_setup_ms` falls to about `0.163ms`, `lexical_decode_ms` falls
  to about `0.073ms`, `payload_cache_misses` remains about `24.9`, and
  cached-reader hits are reduced to near zero.
- Separate source-union scheduler parity from full-vector oracle parity in the
  PostgreSQL sweep harness. The C bridge now reports both
  `full_oracle_exact_match` and `generation_owned_exact_match`. This
  distinction matters because the current generation-owned score source uses
  stored quantized vector codes, while the Python full oracle scores original
  fixture vectors. A four-workload 500-document BEIR+BGE-M3 sweep over query
  indices `0-9` keeps `generation_owned_exact_match=10/10` for SciFact, FiQA,
  SciDocs, and Quora. Full-vector oracle parity is `9/10` on SciFact and FiQA,
  and `10/10` on SciDocs and Quora. This proves the current C scheduler is
  exact for the generation it searches, while preserving a quality signal for
  the future full-vector-payload decision.
- Add source-union multiplier controls to the PostgreSQL segment benchmark:
  `--index-source-union-initial-multiplier`,
  `--index-source-union-max-multiplier`, and
  `--index-source-union-growth`. A full-window diagnostic with
  `initial=max=50` showed that the SciFact/FiQA tail mismatches persist even
  when the source union covers all 500 rows. This rules out source-window
  early stopping as the cause and points to the current generation-owned
  quantized vector scoring contract instead.
- Add optional `BM25VV1` full-vector scoring truth to the source-union
  diagnostic. `--index-source-union-full-vector-rerank` stores original
  row-major `float4` vectors beside `BM25VP1` and `BM25VR2`. When present, the
  score source and vector-only exact source order use those vectors instead of
  quantized row codes. Four 500-document BEIR+BGE-M3 full-window sweeps over
  query indices `0-9` now keep full-oracle parity at `10/10` for SciFact,
  FiQA, SciDocs, and Quora. The local GIST fixture has `5000` documents; a
  query-index `0-4` GIST 5k sweep keeps `5/5` full-oracle parity with mean
  latency about `7.99ms` and vector-source time about `5.81ms`. This is a
  correctness/scoring-truth mode with explicit storage cost, not the default
  production source scheduler.
- Add explicit adaptive probe overhead telemetry to the PostgreSQL source-union
  sweep. The aggregate report now includes `mean_probe_score_overhead`, defined
  as `exact_score_evaluations - exact_rerank_count`. The explain output also
  splits probe scoring by axis through `vector_probe_score_evaluations` and
  `bm25_probe_score_evaluations`. On a local SciFact+BGE-M3 5k query-index
  `0-4` sweep, exactness remains `5/5`, mean exact rerank count is about
  `23.2`, mean exact score evaluations are about `46.0`, mean vector probe
  score evaluations are about `9.2`, mean BM25 probe score evaluations are
  about `19.2`, and mean probe score overhead is about `22.8`. This confirms
  that the next real scheduler win is not another top-k tie-break; it must
  reduce branch-probe scoring or avoid rebuilding candidate unions that are
  not ultimately chosen. The current cost is BM25-probe-heavy, so lexical-side
  source scheduling should be examined first.
- Expand the source-union guard from query-index `0-4` to `0-9` and keep
  per-query artifacts. The broader SciFact+BGE-M3 sweep exposed one tail
  difference in the default quantized scoring path: query index `8` orders
  docs `119` and `73` by scores `0.75124013` and `0.7512295`, while the
  full-vector oracle expects the reverse. Re-running the same `0-9` guard with
  `--index-source-union-full-vector-rerank` restores `10/10` exact and
  `10/10` full-oracle exact. The next scheduler work should use `BM25VV1` when
  testing full-oracle exactness, and should treat the no-full-vector mode as
  the generation-owned quantized production scoring contract.
- Sweep simple source-union multiplier schedules under the `0-9` full-vector
  guard. Larger initial windows and more aggressive growth all preserve
  exactness, but increase mean probe score overhead: default is about `20.6`,
  `initial_multiplier=2.0` is about `34.6`, `growth=4.0` is about `76.2`, and
  both together are about `97.9`. This rejects wider-window tuning as the next
  path; the remaining useful direction is a source-aware bound that can avoid
  some branch probe scoring without expanding the candidate window.
- Run vector-only source scaling on GIST1M slices. With no lexical source, the
  source-union diagnostic deliberately falls back to exact generation-owned
  vector source construction rather than trusting PQ ADC as a certified vector
  oracle. The GIST1M 5k and 20k slices both scan all rows for the vector
  source: `5000` rows at about `2.65ms` mean query time and `1.05ms`
  vector-source time, and `20000` rows at about `7.32ms` mean query time and
  `6.50ms` vector-source time. This is acceptable as a correctness fallback,
  but it confirms that vector-only acceleration should use the regular vector
  path or a future certified full-vector rerank payload, not the hybrid
  source-union bridge as currently shaped.
- Add source-coverage and source-budget oracle telemetry for scheduler design.
  The sweep now records source ranks for exact oracle docs, uncovered oracle
  docs, the minimal vector/BM25 prefix pair that would cover the oracle top-k,
  and the current executor's source-prefix overread. This showed that the
  current stable-window executor is often exact but overreads both sources:
  SciFact+BGE-M3 `0-9` reads an actual prefix sum of `40.0` while the oracle
  cover needs about `10.6`, and Quora+BGE-M3 `0-4` with `growth=1.1` reads
  `40.0` while the oracle cover needs about `15.2`. A C-side pre-stable
  single-axis fill was rejected after local testing because it kept exactness
  but did not reduce total probe overhead and increased source-order cost.
- Add source-policy simulation for asymmetric budget planning. The policy
  matrix compares fixed source prefixes against the exact oracle docs. On the
  current 5k BEIR+BGE-M3 `0-4` guards, `bm25_2k` covers all oracle docs for
  SciFact, FiQA, and SciDocs, but misses one Quora query; `bm25_3k` covers all
  four workloads with a smaller prefix sum than `balanced_2k`. Vector-only
  policies fail consistently. This suggests the next scheduler prototype
  should test lexical-biased candidate generation with a verification phase,
  not raw vector-first or symmetric source growth.
- Add that lexical-biased C scheduler as an opt-in diagnostic. The SQL API and
  PostgreSQL benchmark harness now accept `scheduler => 'lexical_biased_verify'`
  / `--index-source-union-scheduler lexical_biased_verify`; the default remains
  `adaptive_stable`. The new scheduler starts with a BM25-heavy source budget,
  verifies it with a bounded vector prefix, and now also checks the next BM25
  tail through the existing upper-bound guard before accepting the BM25-heavy
  fast stop. If either check is unsafe, it adopts the vector verification prefix
  and falls back to the stable adaptive loop. On local 5k BEIR+BGE-M3 `0-24`
  guards with full-vector rerank, SciFact, FiQA, SciDocs, and Quora all remain
  `25/25` exact against the full-vector oracle. A larger 10k truncated SciDocs
  guard exposed one BM25-tail miss with vector-only verification; the bound
  guard restores `25/25` exact coverage by falling back to adaptive on that
  query. The fallback now uses one incremental BM25 probe before geometric
  growth, which keeps the q11 tail case at source-prefix sum `60` instead of
  overshooting to `80`. On the 10k truncated SciDocs q0-24 guard, exact score
  evaluations average about `77` and probe overhead averages about `29.4`.
  Against `adaptive_stable` on the same q0-24 guard, the lexical-biased
  diagnostic has lower mean latency and probe overhead, but materializes more
  BM25 source-order rows. The next scheduler step should therefore make the
  BM25-heavy seed conditional on source-tail risk rather than unconditional.
- Add `source_aware_verify`, a smaller-seed source-aware variant of the same
  verified scheduler family. It uses a `2x` lexical seed, keeps the BM25 tail
  guard and incremental fallback, and remains opt-in. On the 10k truncated
  SciDocs q0-24 guard it preserves `25/25` exact coverage, matches
  `adaptive_stable` materialization, and reduces exact score evaluations and
  probe overhead versus `adaptive_stable`.
- Prepare the missing FiQA, SciDocs, and Quora 5k BEIR+BGE-M3 fixtures under
  `/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k`. The first
  FiQA attempt used full text with MPS batch size `24`, dropped memory free
  below the safety target, and was stopped before publishing partial files.
  The successful path uses `--embedding-device mps`, `--batch-size 8`,
  `--batch-sleep-seconds 0.1`, and `--max-text-chars 1536`, producing
  `5000` docs and `100` queries for each missing workload.
- Expand `source_aware_verify` across the true local 5k BEIR+BGE-M3 guard plus
  the SciDocs 10k truncated tail guard. SciFact 5k, FiQA 5k, SciDocs 5k,
  Quora 5k, and SciDocs 10k truncated q0-24 all preserve `25/25` exact and
  full-oracle exact coverage. The aggregate stop split is `109/125`
  `source_aware_vector_bm25_bound_verified` and `16/125`
  `adaptive_source_axis_stable`, which confirms that the bounded exact tail
  certificate generalizes to the full 5k cross-BEIR set. Quora 5k is the
  hardest current workload, with `19/25` fast stops and mean source-prefix sum
  `26.4`.
- Tighten that certificate with a bounded exact tail check. The guard still
  skips obvious tail rows with the cheap lexical-plus-max-vector upper bound,
  but exact-scores only tail rows whose upper bound can threaten the current
  threshold. On SciFact+BGE-M3 5k q0-24, `source_aware_verify` now keeps
  `25/25` exact/full-oracle exact, reaches `22/25` fast stops, and lowers mean
  actual source prefix to `23.2`. On FiQA+BGE-M3 5k q0-24, it reaches `22/25`
  fast stops with mean actual source prefix `23.2` and mean exact score
  evaluations `60.6`. On SciDocs 5k q0-24, it reaches `24/25` fast stops with
  mean actual source prefix `21.2` and mean exact score evaluations `56.44`.
  On SciDocs 10k truncated q0-24, it reaches `22/25` fast stops with mean
  actual source prefix `24.0` and mean exact score evaluations `62.36`. This
  makes the `2x` source-aware seed the best current diagnostic again, with the
  next optimization target narrowed to reducing the bounded tail exact-check
  cost.
- Add `scripts/test_bm25v_source_aware_guard.py` as the reusable regression
  wrapper for this path. It runs the PostgreSQL source-union sweep with
  `source_aware_verify`, `BM25VV1` full-vector rerank, vector-hIVF shard
  metadata, and exact/full-oracle exact assertions. It can reuse existing JSON
  artifacts for report collation or rerun selected cases directly.
- Try a cheap early-break optimization inside the BM25-tail guard. This is
  correct because BM25 source order is descending and `fixed_bm25_norm()` is
  monotonic for positive values, but the FiQA 500 q0-24 measurement is
  unchanged (`17.56` tail score evaluations before and after). The cost is
  therefore not loop overhead; it comes from the loose max-vector upper bound.
- Add explicit BM25-tail guard diagnostics to the source-union explain path.
  This does not change scheduler behavior; it only reports how many BM25-tail
  rows were ruled out by the cheap lexical-plus-max-vector upper, how many
  still required exact scoring, and how many exact scores actually threatened
  the current threshold. On Quora+BGE-M3 5k q0-24, the guard remains
  `25/25` exact and full-oracle exact. The new counters show mean tail rows
  `22.04`, cheap-safe rows `0.0`, cheap-threat rows `22.04`, exact-safe rows
  `21.68`, and exact-threat rows `0.36`. This confirms the current bottleneck:
  the max-vector upper is safe but too loose, so almost every checked BM25 tail
  row reaches exact scoring and almost all of those exact checks prove safe.
- Add a safe row-specific vector upper between the cheap max-vector bound and
  the full exact score lookup. The implementation uses existing scalar
  quantized code plus the per-row vector error bound to compute a conservative
  lower bound on the row's true vector distance, then converts that lower
  distance into an upper bound on the normalized vector score. It does not use
  approximate PQ source order as a certificate. On Quora+BGE-M3 5k q0-24, this
  keeps `25/25` exact and full-oracle exact coverage, preserves the same stop
  split (`19/25` fast stops, `6/25` adaptive), and reduces mean exact score
  evaluations from `63.72` to `43.96`. The guard now proves about `20.64`
  tail rows per query safe through row-specific vector uppers, leaving only
  about `1.04` exact-safe rows and `0.36` exact-threat rows. The local mean
  latency is still noisy and not yet a win on this 5k cached workload, so the
  next optimization target is batching or caching row-upper code/error reads.
- Add a sparse row-upper cache inside the source-union query. The cache is
  deliberately per-query and sparse, so it avoids per-row arrays on large
  databases and only reuses row-specific vector uppers when the same tail row
  is revisited by multiple BM25-tail checks. On Quora+BGE-M3 5k q0-24, it
  preserves `25/25` exact and full-oracle exact coverage and keeps mean exact
  score evaluations at `43.96`. The measured reuse is low: mean cache hits
  `0.36` and misses `20.44` per query. Mean latency moved from `2.867ms` to
  `2.774ms` in this local run, but the small hit rate means this should be
  treated as a safe instrumentation/cleanup step, not the main performance
  breakthrough.
- Add row-upper locality diagnostics. A temporary page-cache read experiment
  preserved exactness but regressed the Quora 5k q0-24 mean latency to about
  `3.31ms`, so that path was rejected. The committed diagnostic now reports
  contiguous row ranges among the sparse row-upper cache entries. On
  Quora+BGE-M3 5k q0-24, mean cache misses are `20.44` while mean contiguous
  ranges are `19.44`. The checked rows are therefore almost fully scattered,
  which means ordinary contiguous batch/coalescing is unlikely to pay off.
- Reject a scalar-code prefix upper experiment. The trial used the first `64`
  scalar-quantized dimensions plus the full vector error bound as a safe
  partial-distance upper before reading the full row code. It preserved
  `25/25` exact and full-oracle exact coverage, but on Quora+BGE-M3 5k q0-24
  it produced mean prefix-safe rows `0.0` and prefix-threat rows `20.8`. The
  prefix was therefore too loose to avoid any full row-upper reads, so the
  implementation was reverted.
- Reject compact geometric row-upper certificates for the current BGE-M3 tail
  workload. Offline Quora+BGE-M3 5k q0-24 diagnostics showed that farthest-first
  anchor certificates with `4/8/16/32/64` anchors safely resolved only
  `0/0/1/2/3` of `540` BM25-tail rows, while an exact row-vector upper would
  resolve `539/540`. A single semantic-codebook centroid id plus per-row
  residual was also too loose (`0/540` safe for `16`, `32`, `64`, and `128`
  centroids, `2/540` for `256`). Product/subvector codebooks from `8x16` through
  `32x32` centroids likewise resolved `0/540`; their mean lower bound was only
  about `0.10` to `0.21` against mean exact L2 distance `1.04`. An exact vector
  prefix boundary would be powerful in oracle simulation (`k=10` resolves
  `494/540`, `k=20` resolves `527/540`, `k=40` resolves `539/540`), but the
  current PQ/hIVF source prefix is approximate and cannot be used as a
  correctness certificate. A C trial using hIVF unselected-range frontier bounds
  preserved exactness but left `bm25_bound_vector_upper_cache_misses` unchanged
  at `20.44`, so it was reverted. The next useful direction is not another
  generic geometric certificate; it is either a source scheduler with a real
  safe vector frontier or a field/term-aware physical layout that avoids
  scattered row-upper reads by design.
- Re-check unconditional lexical over-seeding after the row-upper diagnostics.
  On the same local Quora+BGE-M3 5k q0-9 pressure slice,
  `source_aware_verify` and `lexical_biased_verify` both preserved exact and
  full-oracle exact results. The `3x` lexical-biased seed increased mean actual
  source-prefix sum from `23.0` to `30.0`, exact score evaluations from `39.7`
  to `46.2`, BM25 tail rows from `21.2` to `30.0`, and row-upper cache misses
  from `20.0` to `28.4`. This rejects simply raising the BM25 seed as the next
  default path. The useful scheduler direction is conditional source budgeting
  or a physical layout that makes the tail certificate cheaper.
- Add conditional lexical promotion to `source_aware_verify`. The scheduler now
  keeps the `2x` lexical seed as the default fast path, but when the `2x` BM25
  tail bound finds an exact threat it retries a `3x` lexical prefix before
  entering the full adaptive loop. The promoted path verifies the `3x` BM25-only
  result against a `3x BM25 + 2x vector` probe and keeps the BM25-only result
  when signatures match, so successful promotions do not carry an unnecessary
  vector source prefix. After restarting the local PG18 postmaster because
  `psql_bm25s` is loaded through `shared_preload_libraries`, the Quora+BGE-M3
  5k q0-24 pressure guard stayed `25/25` exact and full-oracle exact. Stop
  reasons moved to `19` direct source-aware verifies, `4` promoted verifies,
  and `2` adaptive fallbacks. Mean actual source-prefix sum is now `23.2`, down
  from the previous `26.4` q0-24 row-upper-cache baseline, and mean exact score
  evaluations are now `40.88`, down from `43.96`. The sensitive SciDocs 10k
  truncated q11 tail guard also remains exact/full-oracle exact, but still
  needs adaptive fallback; this confirms promotion is a narrow source-budget
  win, not a replacement for a stronger tail certificate.
- Extend conditional lexical promotion to 2x seed signature mismatches. The
  first promotion only ran after the 2x seed signatures matched and the BM25
  tail bound found an exact threat. The updated path also tries the same
  `3x BM25-only` versus `3x BM25 + 2x vector` verification when the initial
  `2x BM25-only` and `2x BM25 + 2x vector` signatures disagree. On the full
  5-case guard (`scifact5k`, `fiqa5k`, `scidocs5k`, `quora5k`, and
  `scidocs10k-trunc1536`, q0-24), exact and full-oracle exact coverage remains
  `125/125`. Aggregate stop reasons move from `109/11/5`
  direct/promoted/adaptive to `109/14/2`. The remaining adaptive cases are
  Quora q22, whose oracle cover needs a small vector prefix
  (`BM25 13 + vector 4`), and SciDocs10k q11, whose oracle cover needs deeper
  lexical prefix (`BM25 34`). This narrows the next useful work to a
  half-vector verification path for small-vector-cover cases and a deeper
  lexical ladder for rare long BM25 tails.
- Add those two targeted source-aware certificates. For seed mismatches,
  `source_aware_verify` now first checks whether `2x BM25 + 0.5x vector` has
  the same top-k signature as the full `2x BM25 + 2x vector` verifier; when it
  does, the smaller vector prefix can be accepted after the existing bounded
  BM25-tail check. For rare long lexical tails, a failed `3x` promotion now has
  one `4x` lexical ladder attempt before entering the adaptive loop. The full
  5-case guard (`scifact5k`, `fiqa5k`, `scidocs5k`, `quora5k`, and
  `scidocs10k-trunc1536`, q0-24) remains `125/125` exact and full-oracle exact.
  Aggregate stop reasons are now `109/125`
  `source_aware_vector_bm25_bound_verified`, `14/125`
  `source_aware_promoted_vector_bm25_bound_verified`, `1/125`
  `source_aware_half_vector_bm25_bound_verified`, and `1/125`
  `source_aware_ladder_vector_bm25_bound_verified`; `adaptive_source_axis_stable`
  is now `0/125` on this guard. The targeted 5-query pressure guard is also
  `25/25` exact/full-oracle exact and uses direct/promoted/half/ladder stops
  `16/7/1/1`.
- Run a focused 10x stability check for the two newly introduced certificates.
  Quora 5k q22, the small-vector-cover case, used
  `source_aware_half_vector_bm25_bound_verified` in all `10/10` runs with
  `0` adaptive fallbacks; mean latency was `2.467ms` (`2.077ms` to `3.231ms`),
  exact score evaluations were fixed at `40`, and source-prefix sum was fixed
  at `25`. SciDocs10k-trunc1536 q11, the long lexical-tail case, used
  `source_aware_ladder_vector_bm25_bound_verified` in all `10/10` runs with
  `0` adaptive fallbacks; mean latency was `4.053ms` (`3.074ms` to `5.931ms`),
  exact score evaluations were fixed at `59`, and source-prefix sum was fixed
  at `40`. A broader two-fixture q0-24 x10 run was intentionally stopped after
  it became clear that the wrapper rebuilds per-query work and would take hours;
  the focused 10x run is the right regression slice for these two certificates.
- Refactor repeated BM25 source-order materialization into
  `psql_bm25s_bm25v_ensure_bm25_source_order_prefix()`. This keeps the
  `source_aware_verify` behavior unchanged but removes duplicated free/rebuild
  and timing logic from the seed, half-vector, promoted, ladder, and adaptive
  paths. Post-refactor smoke plus Quora q22 and SciDocs10k q11 guards confirmed
  the same exact/full-oracle exact results and the same half-vector/ladder stop
  reasons.
- Run a post-refactor targeted guard across all current local fixtures
  (`scifact5k`, `fiqa5k`, `scidocs5k`, `quora5k`, and
  `scidocs10k-trunc1536`) for q4/q11/q17/q20/q22. The run stayed `25/25`
  exact and full-oracle exact. Stop reasons were `16`
  `source_aware_vector_bm25_bound_verified`, `7`
  `source_aware_promoted_vector_bm25_bound_verified`, `1`
  `source_aware_half_vector_bm25_bound_verified`, and `1`
  `source_aware_ladder_vector_bm25_bound_verified`, so the refactor preserved
  the newly added certificate coverage.
- Add ordered row-upper prefetch for the BM25-tail vector-upper guard. The
  guard now gathers a bounded batch of row-specific vector-upper rows, sorts
  and de-duplicates them, fills the sparse upper cache through capped code/error
  range reads, then evaluates the tail in the original BM25 order. The
  coalescer only merges rows when the range span stays close to the number of
  useful rows; an initial 1MB span-only prototype was exact but overread
  thousands of rows and was tightened before commit. The explain output now
  reports prefetch batches, rows, unique rows, duplicate rows, contiguous
  ranges, span rows, range reads, range-read rows, range-overread rows, and
  prefetch timing. Local smoke passed, and the 5-fixture q4/q11/q17/q20/q22
  source-aware guard stayed `25/25` exact/full-oracle exact with the same stop
  split as before: `16` direct source-aware verifies, `7` promoted verifies,
  `1` half-vector verify, and `1` ladder verify. The final profile confirms a
  safe low-risk locality win without large read amplification: Quora 5k averages
  `20.8` unique prefetch rows, `19.8` range reads, and `3.4` overread rows;
  SciDocs10k-trunc1536 averages `29.8` unique rows, `24.6` range reads, and
  `9.2` overread rows.
- Add field/term locality telemetry to the same row-upper prefetch path. The
  source-union explain output now reports how many unique prefetch rows can be
  associated with active query `field:term` posting lists, how many are unknown
  or unmatched, how many match multiple lists, the total hit count, and the
  number of distinct effective labels touched. This is a diagnostic-only
  change: ordinary ranking behavior is unchanged, and the query-label bitmask
  is only retained for explain/telemetry paths. The full 5-fixture
  q4/q11/q17/q20/q22 guard
  stayed `25/25` exact/full-oracle exact with the same stop split
  `16/7/1/1`. The diagnostic shows a mixed signal for a field/term-aware
  physical layout. On Quora, row-upper prefetch averages `20.8` unique rows,
  `19.8` range reads, but only `7.4` distinct query labels; on SciDocs10k it
  averages `29.8` unique rows, `24.6` range reads, but `15.4` distinct labels.
  However, the rows are heavily multi-label: Quora reports `19.6/20.8`
  multi-label rows with `75.0` label hits, and SciDocs10k reports `29.8/29.8`
  multi-label rows with `189.2` label hits. The next layout prototype
  therefore should not naively duplicate vector-upper payload in every posting
  list. It should test a compact per-label directory or block-local indirection
  that lowers scattered row-upper reads without multiplying storage by the
  label-hit fanout.
- Add benchmark-only compact field/term row-upper layout estimates to the
  PostgreSQL source-union harness. The estimator is deliberately diagnostic:
  it does not change ranking, scheduler behavior, or the C hot path. It models
  two designs from the same explain telemetry. The negative-control design is
  naive per-label payload duplication, which minimizes reads but stores one
  vector-upper payload per label hit. The candidate design is a compact
  block-local directory with shared row-upper payload blocks, small
  label-to-row pointers, and compact label headers. On the targeted Quora 5k
  and SciDocs10k-trunc1536 q11/q22 pressure guard, exact/full-oracle exact
  coverage stayed `4/4`. With the fixed `16`-row-block / `4`-byte-pointer
  reference model, Quora estimates current row-upper prefetch range reads at
  `19.0`, compact reads at `13.0` (`1.50x` read gain) with about `2.66x`
  storage, while naive per-label duplication reads `11.0` but costs `4.37x`
  storage. SciDocs10k estimates current reads at `25.0`, compact reads at
  `15.5` (`1.66x` gain) with about `2.88x` storage, while naive duplication
  reads `13.0` but costs `5.80x` storage. A constrained sweep over block sizes
  and pointer widths, capped at `3x` storage and `1x` block overread, improves
  the planning signal: Quora's best estimate is `12.0` reads, `1.63x` gain,
  and `2.11x` storage; SciDocs10k's best estimate is `14.0` reads, `1.84x`
  gain, and `2.16x` storage. This keeps the direction alive, but the next
  prototype still needs a real metadata layout before it can be treated as a
  runtime speedup claim.
- Promote the compact field/term row-upper idea from estimate-only to an
  explain-only block-directory prototype. The C diagnostic now uses the
  existing per-row query-label mask to simulate compact row-upper payload
  blocks and label-to-block references for `8/16/32/64` rows per block. This
  tests the actual label/block distribution seen by the source-union tail
  guard, instead of deriving storage from only aggregate label-hit counts. On
  the same Quora 5k and SciDocs10k-trunc1536 q11/q22 pressure guard,
  exact/full-oracle exact coverage stayed `4/4`. Quora reports a best mean
  prototype of `32` rows per block, `1` payload block, `11` label-block refs,
  `12` read units, `1.63x` read gain, and `1.85x` storage. SciDocs10k reports
  mean best block size `48` because the two queries select different candidate
  block sizes, with `1` payload block, `13` label-block refs, `14` read units,
  `1.84x` read gain, and `1.70x` storage. This is materially better than the
  row-pointer estimate and suggests that a block-ref plus row-bitmap directory
  is the next concrete physical-layout candidate.
- Turn the block-directory prototype into a real benchmark metadata section.
  The Python segment format now writes `BM25VB1` under the existing `BM25VD1`
  section directory. `BM25VB1` stores global field/term label records and
  label-to-block references with row bitmaps for `8/16/32/64` row blocks. The
  packer, strict validator, and summary reader reject non-canonical offsets,
  out-of-range blocks, invalid row bitmaps, unsorted labels, and incomplete
  payload references. The source-union benchmark output now carries actual
  decoded metadata bytes and ref counts beside the explain-only prototype
  estimates. The same Quora 5k and SciDocs10k-trunc1536 q11/q22 pressure guard
  remains `4/4` exact/full-oracle exact. Quora writes about `2.45MB` of
  `BM25VB1` metadata with `120,760` block refs; SciDocs10k writes about
  `38.06MB` with `2,494,167` block refs. This is intentionally more realistic
  than the query-local simulated storage ratio: it measures a global physical
  directory, not only the labels touched by one query. Runtime scoring still
  uses the existing `BM25VR2` source path; `BM25VB1` is now a benchmark
  artifact for sizing and decode validation before C hot-path integration.
- Compare the global section with a query-label-pruned projection. The
  benchmark harness now builds a second `BM25VB1` summary that contains only
  the field/term labels used by the current query. This does not change the
  stored segment or C query path; it quantifies the upper bound for a selective
  physical layout. The same pressure guard remains `4/4` exact/full-oracle
  exact. On Quora 5k, query-label metadata averages about `77.6KB` and
  `6,284` block refs, or `3.17%` of the global section bytes. On
  SciDocs10k-trunc1536, it averages about `184.3KB` and `15,164` block refs,
  or `0.48%` of global bytes. If the layout stores only one chosen block size
  instead of all `8/16/32/64` options, the projection drops further: about
  `7.8KB` on Quora and `17.3KB` on SciDocs10k, or `0.32%` and `0.045%` of the
  global section bytes. This changes the conclusion: a fully global per-label
  block directory is too heavy, but a query-label-selective single-layout
  directory remains a credible physical direction.
- Add the first compressed field/term block stream section, `BM25VC1`.
  `BM25VC1` keeps one block layout, delta-varint encodes sorted block ids, and
  varint encodes row bitmaps. It lives under the same `BM25VD1` section
  directory as `BM25VB1`, has strict pack/validate/summary coverage, and is
  now reported by the source-union sweep harness. A Quora 5k q22 source-aware
  smoke remained exact and full-oracle exact. In that run the global
  `BM25VC1` section is about `483KB` and `27,703` block refs, compared with
  `2.45MB` and `120,760` refs for the four-layout `BM25VB1`; its stream payload
  is about `34%` of equivalent fixed block-ref bytes. The active-query stream
  projection is about `6.9KB`, or `1.43%` of the compressed global section.
  The SciDocs10k-trunc1536 q11 long-tail smoke also remained exact/full-oracle
  exact: global `BM25VC1` is about `5.41MB` and `561,323` refs, compared with
  `38.06MB` and `2,494,167` refs for `BM25VB1`; its best active-query stream
  projection is about `19.5KB`. This makes the next hot-path target narrower:
  keep a global compressed label stream source, but decode only streams for
  query-active labels.
- Add a C diagnostic decoder for the compressed `BM25VC1` stream. The
  source-union explain path now locates the global section, matches only
  query-active labels, validates the varint block streams, and reports matched
  labels, decoded block refs, decoded bytes, and decode time. This is still a
  telemetry bridge, not a ranking change: source-union scheduling and scoring
  continue to use the existing row-score source while the C decoder proves the
  compressed label-stream layout can be consumed safely inside PostgreSQL.
  The local Quora500 single-query source-aware guard remained exact and
  full-oracle exact after this change, with `6` matched stream labels, `69`
  decoded block refs, and `357` decoded stream bytes.
- Consume `BM25VC1` as the first scheduler-side prewarm source. The
  source-aware scheduler now decodes query-active compressed streams and
  opportunistically uses them as bounded vector-upper prefetch input. If the
  stream source is unavailable, if vector weight is zero, or if the expanded
  query-active row list exceeds the dynamic cap derived from the current BM25
  source prefix, the scheduler falls back to the existing tail-driven row-upper
  prefetch path. This keeps ranking semantics unchanged: final candidates are
  still exact-reranked through the existing score-source interface.
- The explain path now reports stream decode separately from actual stream
  materialized prefetch. This fixed an earlier guard ambiguity where decoded
  streams plus tail fallback could be reported as "stream prefetch active".
  Quora500 q0 remains `all_exact=true` and `all_full_oracle_exact=true`,
  decodes `6` matched labels, `69` block refs, and `357` stream bytes, but
  correctly falls back to tail prefetch (`stream_prefetched=0`). Quora500
  q0-q9 remains exact/full-oracle exact and exercises true stream prefetch on
  a subset of queries
  (`mean_field_term_block_stream_c_prefetched=0.4`), with a `256` row cap,
  `208.8` mean expanded stream rows, and `0.6` mean over-cap fallback rate.
  Quora5k and SciDocs10k-trunc1536 q11/q22 remain exact/full-oracle exact and
  decode compressed streams, but fall back to tail prefetch because the
  query-active streams are broad for these pressure queries (`stream_rows=256`,
  `stream_over_cap=1.0`).
- Add `source_aware_verify_tail_prefetch` as an A/B scheduler hook. It keeps
  the source-aware seed, verification, and fallback behavior but disables
  `BM25VC1` stream prewarm, so the old tail-prefetch behavior can be compared
  in the same build without checking out an older commit.
- Add an explicit diagnostic stream cap override and a reusable cap-sweep
  helper. The source-union SQL functions now accept
  `stream_prefetch_row_cap`; `0` keeps the built-in dynamic cap, while positive
  values force a bounded `BM25VC1` materialized prefetch cap for experiments.
  `scripts/benchmark_bm25v_stream_cap_sweep.py` runs the source-aware guard
  across a cap list and records exactness, full-oracle exactness, stream decode
  activity, true materialized prefetch activity, over-cap fallback rate, row
  counts, and phase timings.
- The local Mac cap sweep rejects a simple global cap increase. Quora500 q0-q9
  remains exact/full-oracle exact at both `128` and `512`; `128` only
  materializes streams for a small subset of queries (`prefetched=0.2`,
  `over_cap=0.8`), while `512` materializes all ten (`prefetched=1.0`,
  `over_cap=0.0`, about `249` mean stream rows). On the pressure guard,
  Quora5k and SciDocs10k-trunc1536 q11/q22 remain exact/full-oracle exact at
  `512`, but both still fall back because the streams are too broad. Raising
  to `4096` makes Quora5k materialize (`prefetched=1.0`, about `3592` mean
  rows, about `3.6ms` prefetch phase), which is too expensive for a default
  path; SciDocs10k still exceeds the cap. The practical conclusion is to keep
  the default dynamic cap conservative and make the next scheduler step
  selectivity-aware, not simply wider.
- Add the first selectivity-aware stream gate for the built-in dynamic cap.
  The gate uses decoded block-ref breadth as an early signal: when the
  query-active stream is already broad relative to the current dynamic row
  cap, it marks the stream path over-cap, skips materializing the row list, and
  falls back to the tail-driven prefetch path. Explicit
  `stream_prefetch_row_cap > 0` remains a force override for diagnostics. Local
  pressure smoke on Quora5k and SciDocs10k-trunc1536 q11 stayed
  exact/full-oracle exact with the default cap, decoded the streams, but kept
  `stream_rows=0` for the broad stream path; Quora500 q0-q9 stayed
  exact/full-oracle exact and still exercises opportunistic stream prefetch
  (`prefetched=0.4`, `over_cap=0.6`, `row_cap=256`). A forced cap `4096`
  Quora5k q11 smoke still materializes the broad stream, proving the override
  remains useful for experiments.
- Refine the selectivity gate into an explicit three-factor budget model. The
  dynamic path now treats a compressed stream as too broad when any of decoded
  block refs, compressed stream bytes, or matched label count exceeds a budget
  derived from the dynamic row cap. This keeps the rule explainable: block refs
  estimate decode/range work, bytes estimate compressed payload traffic, and
  matched labels estimate fanout. Local Mac smoke stayed exact/full-oracle
  exact: Quora500 q0-q9 still materializes opportunistic streams
  (`prefetched=0.4`, `over_cap=0.6`), while Quora5k and
  SciDocs10k-trunc1536 q11 both decode their streams but skip materialization
  (`stream_rows=0`, `over_cap=1.0`).
- Validate the three-factor stream budget on broader pressure coverage. A
  local Mac q0-q24 run over Quora5k and SciDocs10k-trunc1536 kept both
  workloads exact and full-oracle exact under the default dynamic cap. Quora5k
  averaged about `5.48ms`, `38.92` exact score evaluations, `741.84` decoded
  stream refs, `3745.76` decoded stream bytes, and `9.48` matched labels;
  SciDocs10k averaged about `14.53ms`, `39.52` exact score evaluations,
  `2558.32` decoded refs, `12908.76` decoded bytes, and `18.44` matched
  labels. Every query exceeded the decoded-ref budget, so true materialized
  stream prefetch was zero on both pressure workloads.
- Run representative cap A/B pressure checks. Quora5k q0/q2/q10/q18 stayed
  exact and full-oracle exact at caps `0`, `512`, `1024`, `2048`, and `4096`.
  Caps `512`-`2048` did not produce a stable latency win; cap `4096` slowed
  mean latency from about `4.56ms` to `7.95ms` by materializing about `1791.5`
  prefetch rows. SciDocs10k q10/q18 stayed exact at caps `0`, `512`, and
  `1024`, but still did not reach true materialized stream prefetch. This
  rejects further default-cap widening as the next optimization.
- Replace the `BM25VC1` query-time label scan with binary label lookup. The
  decoder now relies on the sorted section label table and performs one binary
  search per distinct query label. This keeps decoded refs/bytes/labels and
  exactness unchanged, but removes the O(section labels) scan from the
  source-aware hot path. Quora5k q0-q24 remains `25/25` exact/full-oracle
  exact and drops mean stream decode from about `1.97ms` to `0.075ms`; mean
  latency drops from about `5.48ms` to `2.62ms`. SciDocs10k q10/q18 keeps
  exactness and drops stream decode from about `8-10ms` to below `0.16ms`.
- Complete the full post-lookup pressure pass on the local Mac. SciDocs10k
  q0-q24 now remains `25/25` exact/full-oracle exact, with mean latency about
  `5.06ms` and mean stream decode about `0.162ms`. The run took about `46.4`
  minutes wall-clock because the resource gate paused under high local load,
  but the hot-path result is clear: compared with the earlier pressure
  baseline, SciDocs10k mean latency improves by about `65%` and stream decode
  by about `98%`.
- Add `scripts/benchmark_bm25v_source_aware_pressure.py` as the repeatable
  pressure-run wrapper. It runs the guard case-by-case, writes JSON/Markdown
  summaries, computes baseline deltas, and can summarize existing per-case
  outputs with `--case-output CASE=PATH` so report generation does not require
  rerunning long SciDocs jobs.
- Test a bounded partial-stream materialization idea and reject it as the next
  default direction. A diagnostic variant that kept partial `BM25VC1` rows
  after over-cap remained exact on small smoke, but Quora5k q0/q2/q10/q18 was
  slower than the clean source-aware path (`2.71ms` versus `2.58ms`), and
  SciDocs10k q2 spent more than a minute in the representative harness before
  the run was stopped. The useful conclusion is to keep broad streams as
  telemetry/fallback signals, not to partially materialize them blindly.
- Add `scripts/analyze_bm25v_pressure_outputs.py` to rank pressure outputs by
  slowest query, stream-pressure score, and exact score evaluations. The
  current q0-q24 artefacts show different worst cases for each axis: SciDocs
  q5 is slowest, SciDocs q14 is stream-pressure-heavy, and SciDocs q11 has the
  most exact score evaluations. This points the next design toward
  query-class/source-aware scheduling rather than a single stream cap.
- Promote that analyzer into a query-class baseline tool. It now writes
  `query_classes`, `representative_targets`, and concrete target guard
  commands into the JSON/Markdown output, so the next C scheduler work can
  measure the same latency-heavy, stream-pressure-heavy, and
  exact-evaluation-heavy queries before and after each change. The current
  full q0-q24 baseline selects SciDocs q5/q11/q14 as the representative target
  set. A local target run over those three queries preserved exact and
  full-oracle exact results, with mean source-aware latency about `5.22ms`,
  mean stream decode about `0.45ms`, and no materialized stream prefetch
  (`stream_prefetched=0`, `stream_over_cap=1`). The runner wall time was about
  `393s`, confirming again that this harness is setup-heavy and should be used
  as a targeted guard rather than a tight inner loop.
- Add the first exact-evaluation-heavy scheduler prototype,
  `source_aware_verify_exact_eval`. It keeps the existing `source_aware_verify`
  path unchanged, but when the decoded stream telemetry shows a broad
  over-cap query with no materialized stream rows, it tries the already-needed
  BM25 ladder budget directly instead of first walking through the promoted
  intermediate probe. This does not reduce the final exact score count for
  q11 (`59` exact evaluations are still required by the certificate), but it
  reduces q11's expansion count from `7` to `2` and changes the stop reason to
  `source_aware_exact_eval_bm25_bound_verified`. A local q5/q11/q14 target
  guard stayed exact and full-oracle exact, with mean latency moving from about
  `5.22ms` to `5.05ms`.
- Expand the prototype to full q0-q24 pressure guards. Quora5k remains exact
  and full-oracle exact with mean latency about `2.45ms`, compared with the
  current `source_aware_verify` baseline around `2.62ms`. SciDocs10k-trunc1536
  remains exact and full-oracle exact with mean latency about `3.53ms`,
  compared with the current baseline around `5.06ms`. The improvement is
  strongest on SciDocs because the prototype short-circuits several broad
  exact-eval-heavy queries into the direct BM25 ladder certificate. This is now
  a positive prototype, not a default replacement yet; the next review should
  confirm the classifier threshold on more datasets before folding it into the
  primary scheduler.
- Repeat the full q0-q24 pressure guard under a load-gated local Mac run. The
  rerun used `source_aware_verify_exact_eval`, `stream_row_cap=0`, and
  `max_load1=24` on a 24-core machine. Quora5k stayed exact/full-oracle exact
  with mean latency about `2.83ms` and mean stream decode about `0.063ms`.
  SciDocs10k-trunc1536 stayed exact/full-oracle exact with mean latency about
  `3.31ms` and mean stream decode about `0.142ms`. Against the current
  `source_aware_verify` baseline JSONs, this repeat is about `7.9%` slower on
  Quora latency but about `15.6%` faster on Quora stream decode; it is about
  `34.4%` faster on SciDocs latency and about `12.7%` faster on SciDocs stream
  decode. The useful conclusion is narrow: correctness is stable and the
  SciDocs exact-eval-heavy win repeats, but Quora latency is noisy enough that
  this scheduler should remain opt-in until another quiet repeat or another
  pressure dataset confirms the threshold.
- Add a third-dataset FiQA5k A/B check. The baseline `source_aware_verify`
  run stayed exact/full-oracle exact with mean latency about `2.42ms` and
  stream decode about `0.077ms`. The `source_aware_verify_exact_eval` run also
  stayed exact/full-oracle exact with the same stop-reason distribution,
  expansion count, and exact score evaluation count, but reported mean latency
  about `2.64ms` and stream decode about `0.075ms`. A targeted q22 rerun showed
  the apparent regression was dominated by one noisy outlier: q22 measured
  about `2.43ms` on baseline and about `2.35ms` on the exact-eval scheduler,
  with identical refs, labels, exact score evaluations, expansions, and stop
  reason. The classifier did not trigger on FiQA because these queries remained
  ordinary pressure, so this dataset supports correctness and non-interference
  rather than proving a new win.
- Fold the exact-eval-heavy classifier into the primary `source_aware_verify`
  scheduler. The old `source_aware_verify_exact_eval` name remains accepted as
  an A/B alias, but the narrow predicate now belongs to the main
  source-aware verifier. The predicate itself is unchanged: it only fires for
  broad over-cap stream telemetry with enough labels and decoded block refs,
  so ordinary FiQA-style queries continue through the original source-aware
  path.
- Validate the folded primary scheduler. A SciDocs10k-trunc1536 q0/q14/q23
  guard using `source_aware_verify` stayed exact/full-oracle exact, averaged
  about `2.91ms`, and produced two
  `source_aware_exact_eval_bm25_bound_verified` stops plus one ordinary
  source-aware stop. A FiQA5k q22 non-interference guard stayed
  exact/full-oracle exact, averaged about `2.60ms`, and kept the ordinary
  `source_aware_vector_bm25_bound_verified` stop reason.
- Run the folded primary scheduler through the full q0-q24 pressure guard.
  With `source_aware_verify` directly, Quora5k stayed exact/full-oracle exact
  with mean latency about `2.37ms`, and all queries remained ordinary
  source-aware stops, so the classifier did not perturb Quora. SciDocs10k-
  trunc1536 also stayed exact/full-oracle exact with the expected five
  `source_aware_exact_eval_bm25_bound_verified` stops. The raw SciDocs mean was
  about `4.41ms`, but that was dominated by one q12 outlier at about `31.17ms`;
  a targeted q12 rerun measured about `3.12ms` with identical exactness. Using
  the q12 rerun value, the adjusted full SciDocs mean is about `3.29ms`
  (`2.98ms` median), which is consistent with the previous exact-eval alias
  runs and remains materially faster than the old `source_aware_verify`
  baseline around `5.06ms`.

Validation note:

- Local development instances that preload `psql_bm25s` through
  `shared_preload_libraries` must be restarted after installing a new dylib.
  Otherwise PostgreSQL may use a new SQL signature with an old preloaded C
  function body, which makes explain-only diagnostics look like corrupt data.

Next:

1. Use `scripts/test_bm25v_source_aware_guard.py` as the regression target for
   every C source-union scheduler iteration. It now fails if exactness or
   full-oracle exactness regresses, and can optionally require stream decode or
   true stream materialized prefetch telemetry for focused experiments.
2. Use Quora 5k and SciDocs10k-trunc1536 as pressure workloads when validating
   the next scheduler change: Quora exercises small-vector-cover mismatches,
   while SciDocs10k catches long lexical tails.
3. Do not continue tuning by widening the default `BM25VC1` row cap. The
   broader q0-q24 pass and representative cap sweep both show that pressure
   workloads are ref/byte broad, and large caps shift work into expensive
   materialization. The next scheduler/layout step should make stream prewarm
   more selective before materialization, for example by decoding only labels
   tied to the current threatened tail rows or by adding a field/term-aware
   source that can provide a tighter row shortlist.
4. Use the new pressure wrapper for the next scheduler/layout iteration. The
   full SciDocs10k q0-q24 pass is now green; the next automation target is to
   keep this pressure report reproducible while testing more selective
   query-active stream sources.
5. Use the pressure analyzer before changing the C scheduler. Optimize against
   the separate query classes it exposes: latency-heavy, stream-pressure-heavy,
   and exact-evaluation-heavy. The default target guard is now the analyzer's
   representative set, currently SciDocs q5/q11/q14. Do not promote broad
   partial stream materialization unless it wins on all three classes and the
   full q0-q24 pressure wrapper remains exact.
6. The primary `source_aware_verify` fold-in is now locally validated on the
   targeted SciDocs exact-eval-heavy guard, FiQA q22 non-interference smoke,
   and full q0-q24 Quora/SciDocs pressure guard. The next broad comparison
   should use another quiet repeat or a larger pressure fixture, not the
   `source_aware_verify_exact_eval` alias.
7. The remaining performance work is no longer broad stream materialization.
   Attack the exact score evaluation count directly for SciDocs exact-eval-heavy
   targets, or add a more selective field/term-aware source that tightens the
   threatened BM25 tail before exact scoring.
8. The first direct attack on exact score evaluation count is a preverify
   certificate. The exact-eval-heavy predicate no longer forces the initial
   BM25 probe to `4x`; it keeps the normal `2x` source-aware seed and verifies
   the `4x` BM25 tail using the existing row-vector upper bound. On
   SciDocs10k-trunc1536 q0/q8/q11/q20/q23, this stayed exact/full-oracle exact
   and cut q0/q8/q23 exact score evaluations from `60/54/60` to `40/35/40`.
   q11 and q20 correctly fell back when the `2x` seed was not enough. The
   targeted 5-query mean improved from the previous fold-in artifact's about
   `3.30ms` to about `2.99ms`. A formal guard rerun under higher load kept the
   same exactness and stop split with `44.6` mean exact score evaluations, but
   latency widened to about `3.88ms`, so this iteration should be judged mainly
   by the reduced score-evaluation count. FiQA5k q22 remained on the ordinary
   source-aware path and stayed exact/full-oracle exact.
9. Split preverify fallback by available stream-label telemetry. The compact
   proto signal was not reliable at classifier time because it is populated by
   later tail-bound prefetch work. The working fallback gate uses the matched
   label count that is already decoded by the stream classifier: narrow
   exact-eval failures jump to the `4x` fallback certificate, while wider
   failures still try the cheaper `3x` promoted path. This fixes the q11/q20
   tradeoff: q11 now avoids the ladder path and stops at
   `source_aware_exact_eval_fallback_bm25_bound_verified`; q20 keeps the
   promoted path and `49` exact evaluations. The broader Quora5k +
   SciDocs10k-trunc1536 q0-q24 guard stayed exact/full-oracle exact. Quora did
   not enter the exact-eval fallback; SciDocs mean exact score evaluations fell
   from the previous fold-in artifact's `42.28` to `39.52`.
10. Trim source-aware vector verification from `2x` to `1x`, while leaving the
    lexical-biased verifier at `2x`. This attacks the fixed verification cost
    that every source-aware seed paid after the exact-eval work. The targeted
    Quora q21 rerun and SciDocs q11/q14/q20 guard stayed exact/full-oracle
    exact. The full Quora5k + SciDocs10k q0-q24 guard also stayed
    exact/full-oracle exact. Mean exact score evaluations dropped to `29.52` on
    Quora5k and `30.40` on SciDocs10k. The broad wall-clock latency remained
    noisy, so this is best described as a scoring-pressure reduction rather
    than a proven latency win.
11. Use repeated medium guards for noisy local scheduler exploration. The
    pressure wrapper now accepts `--repeat N` and aggregates mean, median,
    min, and max metrics. The current medium checks are green:
    Quora5k q15/q21/q24 repeated three times with exact/full-oracle exact
    results, `2.33ms` mean latency, `2.32ms` median latency, and stable
    mean/median exact evaluations of `36`; SciDocs10k-trunc1536 q11/q14/q20
    repeated three times with exact/full-oracle exact results, `3.43ms` mean
    latency, `3.31ms` median latency, and stable mean/median exact evaluations
    of `39`. This should be the engineering harness for medium local changes
    before spending time on full q0-q24 pressure sweeps.
12. Stop two low-yield tuning branches. Lowering the primary source-aware
    vector verification prefix from `1x` to `0.5x` kept targeted exactness but
    did not reduce exact score evaluations on the pressure queries, so it was
    reverted. Forced stream caps `128` and `512` on SciDocs10k q11/q20 both
    stayed exact/full-oracle exact but kept the same `44.5` mean exact
    evaluations, while cap `512` was slower. The next optimization should not
    widen stream materialization or shrink vector verification further; it
    should make the source/layout more selective around threatened lexical
    tails.
13. Remove one repeated source-order rebuild from exact-eval-heavy queries.
    When the exact-eval classifier fires, the query already needs the deeper
    `4x` BM25 prefix for the preverify/fallback certificate. The scheduler now
    materializes that prefix before the initial BM25 probe, while still running
    the initial probe at the existing `2x` semantic budget. The ranked result
    and bound checks are unchanged; only redundant BM25 source-order rebuilds
    are avoided. A 3-repeat SciDocs10k-trunc1536 q11/q14/q20 guard stayed
    exact/full-oracle exact with stable `39` mean/median exact evaluations.
    q11 improved from about `3.82ms` mean / `3.77ms` median to about `3.16ms`
    mean / `3.20ms` median, and its BM25 source phase fell from about
    `0.101ms` to `0.074ms`. The full 3-query mean was noisy because q14 had one
    outlier, but the median improved and Quora5k q15/q21/q24 stayed
    exact/full-oracle exact with the same stop-reason split, so this is a safe
    local cleanup of the current exact-eval-heavy path.
14. Run a bounded automation phase over the remaining low-risk scheduler
    knobs before moving to a larger field/term-aware layout project. The
    baseline guard is now recorded as SciDocs10k-trunc1536 q5/q11/q14 repeated
    three times with exact/full-oracle exact results, `3.525ms` mean latency,
    `3.644ms` median latency, and stable `36` mean/median exact evaluations.
    Quora5k q15/q21/q24 repeated three times also stayed exact/full-oracle
    exact with `2.306ms` mean latency, `2.333ms` median latency, and stable
    `36` mean/median exact evaluations.
15. Reject tail-row upper prefetch batch tuning as low yield. Batch `128`
    stayed exact but slowed the SciDocs q5/q11/q14 repeat-2 guard to
    `4.321ms` median with no exact-evaluation improvement. Batch `32` also
    stayed exact but slowed the same guard to `4.642ms` median. The current
    batch `64` is the right local default for this scheduler shape.
16. Reject direct-fallback label-threshold tuning around the current value.
    Threshold `16` kept q20 on the promoted path but made q11 use the ladder
    path instead of direct fallback, with no exact-evaluation win and slower
    latency. Thresholds `24` and `32` pushed q20 into the heavier direct
    fallback path, raising q11/q20 mean exact evaluations from the baseline
    `44.5` to about `49.5`. The current threshold `20` remains the best
    measured split: q11 gets direct fallback and q20 avoids it.
17. Defer classifier-threshold changes until a more selective source exists.
    The pressure analyzer still identifies q11 as exact-eval-heavy and q14 as
    stream-pressure-heavy. Changing only the coarse classifier thresholds is
    likely to move work between stop reasons rather than reduce source
    pressure. The next meaningful development direction is a query-active
    field/term-aware source or physical layout that can tighten the threatened
    BM25 tail before exact scoring. The working automation plan is recorded in
    `BM25v_Automation_Phase_Plan.md`.
18. Complete the first field/term-aware source diagnostic pass. The plan and
    results are recorded in `BM25v_Field_Term_Source_Phase_Plan.md`, and the
    reusable analyzer is
    `scripts/analyze_bm25v_field_term_source_selectivity.py`. Existing
    `BM25VC1` stream metadata is query-active and readable, but it is too broad
    to become the next scheduler source directly. On SciDocs10k-trunc1536
    q11/q14/q20, forced stream prefetch with cap `4096` stayed exact but hit
    the cap for every query. The stream-row-to-tail ratios were about `91x`,
    `205x`, and `128x`, while exact score evaluations stayed unchanged at
    `50/28/39`. q11 also regressed from direct fallback to the ladder stop
    reason. This rejects direct integration of the current broad stream and
    points to a new tail-aware field/term source contract instead.
19. Refine the field/term source direction into a tail-compact physical
    candidate. The updated selectivity analyzer now reports compact tail-row
    telemetry in addition to broad stream fanout. q11 shows compact read
    estimate `21` with about `2.24x` read gain, and q20 shows compact read
    estimate `23` with about `1.57x` read gain. q14 has no compact read-gain
    signal. The resulting design candidate is documented in
    `BM25v_Tail_Compact_Source_Design.md`: do not replace the global BM25
    order; instead, use a `BM25VT1`-style section to compactly prove or batch
    the already-identified threatened BM25 tail window.
20. Prototype the `BM25VT1` immutable segment section before touching the C
    scheduler. `scripts/bm25v_segment_format.py` now defines the section magic,
    header, label records, compact block refs, packer, validator, and summary
    reader. `scripts/test_bm25v_segment_format.py` covers shard-forest
    roundtrip integration and bad-bitmap rejection. This keeps the next
    scheduler phase bounded: the remaining work is a C diagnostic reader and
    an exact/full-oracle guarded proof-path experiment, not an undefined
    storage rewrite.
21. Add the first C `BM25VT1` diagnostic reader. The format now uses naturally
    aligned Python/C structures: a `120` byte header and `24` byte block refs,
    avoiding compiler-specific packed structs. `scripts/bm25v_tail_compact_diag.c`
    locates `BM25VT1` through the shard-forest section directory, validates
    canonical offsets, label ranges, block-ref ranges, bitmaps, counts, and
    lexical upper values, then emits JSON summary telemetry. The parity smoke
    is `scripts/test_bm25v_tail_compact_diag.py`.
22. Extend the C diagnostic reader with selected-label row projection.
    `bm25v_tail_compact_diag SEGMENT body:foo,title:bar` now emits a
    de-duplicated sorted `projection.rows` list. The smoke test verifies that
    the small fixture projects `body:test,title:test` to rows `[0, 1, 2]`.
    This is the last diagnostic interface needed before comparing compact
    projections with real threatened-tail windows.
23. Wire `BM25VT1` into the source-union diagnostic segment path. The
    PostgreSQL segment benchmark now builds tail-compact metadata whenever
    `--index-source-union-diagnostic` builds the existing field/term block and
    stream metadata. The source-union sweep loader also records aggregate
    `tail_compact_metadata` byte/ref/row metrics. The source-union segment
    oracle test now verifies that the generated fixture has non-empty
    tail-compact labels and row refs.
24. Record the first medium guard after `BM25VT1` diagnostic wiring. A
    SciDocs10k-trunc1536 q11/q14/q20 repeat-3 run stayed exact and
    full-oracle exact on every query. Mean latency was about `3.469ms`, median
    latency about `3.595ms`, and mean/median exact score evaluations stayed
    `39`. This validates Stage 1 of
    `BM25v_Tail_Compact_Automation_Plan.md`: emitting the tail-compact section
    in diagnostic source-union segments does not disturb the current
    `source_aware_verify` path.
25. Start Stage 2 tail-compact projection analysis. The source-union sweep now
    keeps per-query segment artifacts when `--keep-query-outputs` is enabled,
    and `scripts/analyze_bm25v_tail_compact_projection.py` compiles the C
    `BM25VT1` reader, projects query labels from the kept segment, and compares
    projection fanout with existing source-summary tail and prefetch telemetry.
    This remains diagnostic-only and is the go/no-go step before any scheduler
    integration.
26. Reject full query-label `BM25VT1` projection as a scheduler source. The
    analyzer stayed exact/full-oracle exact but projected almost the whole
    SciDocs10k corpus: q11 projected `9942` rows for `45` tail rows, q14
    projected `9913` rows for `20` tail rows, and q20 projected `9676` rows
    for `32` tail rows. This confirms the design constraint: `BM25VT1` is only
    useful if it is filtered by the actual threatened BM25 tail window. The
    next automatable step is tail-row export or reconstruction, not scheduler
    integration.
27. Complete the first reconstructed tail-window oracle. The projection
    analyzer can now rebuild the same fixture segment order and compare the C
    `BM25VT1` projection with a reconstructed BM25 prefix window. On
    SciDocs10k-trunc1536 q11/q14/q20, projection recall for the reconstructed
    window was `1.0`: q11 covered `40/40`, q14 covered `20/20`, and q20
    covered `30/30`. This proves the label/block section contains the needed
    rows, but the full-label projection still has too many extras (`9902`,
    `9893`, and `9646`). The next step is therefore a tail-window-filtered
    diagnostic or scheduler-side tail-row export, not a broad source-union
    integration.
28. Reject the current `BM25VT1` label/block layout after the C
    tail-filtered probe. The C diagnostic now accepts a row-filter CSV and
    reports filtered rows, unique row blocks, and touched label-block refs.
    The filtered rows stay exact, but the ref count is too high for a useful
    scheduler source: q11 needs `268` label-block refs for `40` filtered rows,
    q14 needs `189` refs for `20` rows, and q20 needs `199` refs for `30`
    rows. This closes the current tail-compact layout as diagnostic-only. A
    future version would need a different physical layout, likely organized by
    threatened tail-window row order or per-row compact proof payloads.
29. Complete the `BM25VP1` tail-PQ diagnostic pass. The plan and results are
    recorded in `BM25v_Tail_PQ_Automation_Plan.md`. The vector-PQ C diagnostic
    now supports an optional row-distance probe, and
    `scripts/analyze_bm25v_tail_pq_probe.py` compares PQ ADC ordering with
    exact L2 vector ordering inside reconstructed SciDocs10k q11/q14/q20 BM25
    tails. The result is mixed: byte reduction is strong because PQ reads
    `16B` per row instead of scalar prefetching `1024B` codes, but ordering
    quality is not stable enough for pruning. q11 has Spearman `0.600` and
    top-quarter recall `0.500`; q20 has Spearman `0.560` but top-quarter
    recall only `0.250`; q14 has weak Spearman `0.203`. This keeps PQ ADC alive
    only as a possible opt-in exact-check prioritizer. It must not be used as
    a skip condition or fused-score certificate.
30. Close the tail-PQ scheduler phase as No-Go after q0-q24 medium validation.
    The analyzer now measures offline prioritizer quality across BM25 tail
    order, pure PQ ADC order, and rank-sum hybrid order, and can reuse one kept
    query payload as a segment template for older aggregate sweeps. Quora5k
    q0-q24 and SciDocs10k-trunc1536 q0-q24 both stayed exact/full-oracle exact,
    but both remained `mixed_tail_pq_signal`. Pure PQ order improved the mean
    best exact-vector tail rank from `10.84` to `4.40` on Quora5k and from
    `15.00` to `5.60` on SciDocs10k, while rank-sum hybrid was weaker than
    pure PQ on both sets. Because the current source-aware scheduler already
    keeps threatened tails small and PQ cannot skip or certify rows, the C
    `source_aware_verify_pq_tail_order` prototype is intentionally not
    implemented in this phase. Revisit only when a large-tail workload proves
    exact check order is a real bottleneck.
31. Complete the post-main-merge next-five exploration pass. The report is
    `docs/performance/reports/bm25v-next5-postmerge-exploration-20260511.md`.
    The pass fixed two harness/package blockers: current full-install SQL now
    exposes the experimental `bm25v` AM, and bm25v SQL-callable entry points
    are explicitly exported for hidden-visibility macOS builds. The source-aware
    pressure harness now accepts `source_aware_verify_tail_vector_upper`.
    Quora5k q0-q2 repeat `2` stayed exact/full-oracle exact for both baseline
    and tail-vector-upper, and tail-vector-upper averaged `1.948ms` versus
    baseline `2.138ms` in the local run. SciDocs10k-trunc1536 q5/q11/q14 also
    stayed exact/full-oracle exact at `2.585ms` mean latency. This confirms the
    branch is back on the bm25v mainline after the merge, but it does not alter
    the direction: remaining useful work is compact proof or field/term-aware
    physical storage for record-page fanout reduction.
32. Promote the active-gather prototype into the explicit `BM25VU4` direction.
    The follow-up is appended to
    `docs/performance/reports/bm25v-next5-postmerge-exploration-20260511.md`.
    Python segment-format tests now validate active-gather roundtrip and row
    projection, and source-union benchmark output now exposes
    `tail_vector_upper_active_gather_metadata`. Focused Quora5k q0-q2 repeat
    `2` stayed exact/full-oracle exact with mean record reads `1.333` and no
    map reads. Focused SciDocs10k-trunc1536 q5/q11/q14 stayed exact/full-oracle
    exact with mean record reads `1.667` and no map reads. The latency numbers
    are noisy on the developer host, but the structural page-read result
    confirms VU4 is the right next compact/gather path to evaluate more
    broadly.
33. Complete VU4 q0-q24 broader validation on two medium fixtures. Quora5k
    q0-q24 stayed `25/25` exact and full-oracle exact with mean latency
    `1.961ms`, mean active-gather record reads `1.160`, and zero map reads.
    SciDocs5k q0-q24 stayed `25/25` exact and full-oracle exact with mean
    latency `2.214ms`, mean active-gather record reads `1.040`, and zero map
    reads. The database-reuse harness removed per-query database recreation,
    but the SciDocs5k run still took `1295s`, proving the next harness target
    is in-process fixture/generation reuse for query-specific VU4 segment
    emission.
34. Add the in-process source-union batch harness. The new runner reuses one
    fixture load and one compacted generation build per case, then emits only
    query-specific VU4 sections. Quora5k q0-q24 stayed `25/25` exact and
    full-oracle exact with mean latency `2.033ms`, mean active-gather record
    reads `1.160`, and zero map reads. Wall time improved from the previous
    database-reuse sweep's `458.7s` to `268.4s`, which confirms the harness
    direction while showing the remaining automation bottleneck is per-query
    VU4 metadata/segment construction.
35. Cache vector-hIVF static metadata inside the batch harness. Shard payloads,
    record order, BM25 stats, field/term postings, PQ metadata, and full-vector
    metadata are now built once per case, while score tables, query projections,
    and VU4 active-gather sections remain query-specific. Quora5k q0-q24 stayed
    `25/25` exact and full-oracle exact with mean latency `1.912ms`, mean
    active-gather record reads `1.160`, zero map reads, and wall time `219.3s`.
    The next bottleneck is no longer fixture loading or static metadata; it is
    per-query active-gather packing, segment emission, and PostgreSQL setup.
36. Move source-union SQL setup to a per-case context and add an explicit
    active-only VU4 benchmark mode. The batch runner now creates the
    extension/table/index once, publishes each query-specific segment into that
    context, reuses fused row scores, and caches the static segment body.
    `--active-gather-only` omits the full BM25VU3 gather section while keeping
    BM25VU4 active gather plus static tail-vector-upper fallback. Quora5k
    q0-q24 stayed `25/25` exact and full-oracle exact with mean latency
    `2.455ms`, mean active-gather record reads `1.160`, zero map reads, and
    wall time `117.5s`. This makes the remaining automation bottleneck mostly
    query-specific metadata packing and segment publish cost.
37. Validate active-only BM25VU4 beyond Quora. SciDocs5k q0-q24 and FiQA5k
    q0-q24 both stayed `25/25` exact and full-oracle exact under
    `--active-gather-only`. SciDocs5k averaged `2.534ms` query latency,
    `4188.840` active records, and active ratio `0.838`; FiQA5k averaged
    `2.784ms`, `4059.160` active records, and active ratio `0.812`. The timing
    breakdown shows the next bottleneck clearly: SQL publish/setup is still
    roughly `10s` to `13s` per query, larger than metadata packing or segment
    write. The next useful harness/API direction is a split-publish diagnostic
    path that publishes the query-independent base segment once and injects
    query-specific BM25VU4 metadata per query.
38. Add split-publish estimator instrumentation. The batch harness now records
    full segment bytes, base segment bytes, query metadata delta bytes, and an
    estimated publish savings ratio for each query. Quora5k q0-q24 remained
    `25/25` exact/full-oracle exact. The full segment averaged about `35MB`,
    while the query-specific metadata delta averaged only `67.4KB`; estimated
    publish-byte savings are `0.998`. This turns split-publish from a design
    guess into the next measurable API target.
39. Add the first split-publish overlay diagnostic path. The batch harness can
    now publish a query-independent base segment once and pass per-query shard
    forest metadata through
    `psql_bm25s_bm25v_index_query_source_union_overlay(...)`. The C reader
    overlays range reads and the score-source payload reader over the published
    base generation, with conservative overlay fallbacks for tail-vector-upper
    row reads that otherwise bypass the range reader. Quora5k q0-q2 stayed
    `3/3` exact and full-oracle exact under `--active-gather-only
    --split-publish-overlay`; the same q0-q2 non-overlay control also stayed
    exact. Current overlay query latency is intentionally not the target metric
    yet: it averages about `1.14s` because the overlay fallback reads
    tail-vector-upper rows one at a time. The next useful step is to merge the
    overlay into the score-source payload page cache so split-publish can keep
    the same page-local behavior as the normal published segment.
40. Replace raw split-publish metadata overlays with section overlays. The
    initial compact byte/page patch restored correctness but still sent almost
    the full `31MB` metadata blob because query-specific section insertion
    relocated every following section. A section-level diff showed that only
    `BM25VS1` and `BM25VU4` differ for the Quora5k q0 path; all large static
    sections are byte-identical. The new `BM25VO2` section overlay therefore
    publishes the base segment once and passes only changed query sections.
    Quora5k q0 under `--active-gather-only --split-publish-overlay` stayed
    exact/full-oracle exact, reduced overlay payload from `31.5MB` to
    `66.8KB`, and ran at `2.515ms` mean query latency. Quora5k q0-q2 stayed
    `3/3` exact/full-oracle exact with mean latency `2.378ms`, mean SQL phase
    `12.0ms`, and split delta `59.2KB`. The non-overlay q0-q2 control stayed
    exact/full-oracle exact at `2.156ms` mean query latency but still spent
    about `3.1s` in SQL publish/setup, confirming the section overlay keeps the
    hot query path comparable while removing the per-query segment publish
    bottleneck.
41. Promote section overlays into a broader regression signal. The batch
    harness and pressure report now expose `mean_split_overlay_payload_bytes`
    separately from the logical metadata delta, so the measured SQL payload is
    visible in every run. Quora5k q0-q24 under
    `--active-gather-only --split-publish-overlay` stayed `25/25`
    exact/full-oracle exact with mean latency `2.217ms`, mean SQL phase
    `11.2ms`, logical split delta `67.4KB`, and actual overlay payload
    `63.1KB`; wall time dropped to `47.1s`. SciDocs5k q0-q9 and FiQA5k q0-q9
    also stayed exact/full-oracle exact, with mean query latencies `2.546ms`
    and `2.447ms`, SQL phases `12.8ms` and `12.3ms`, and actual overlay
    payloads around `84KB`. This confirms the section overlay is not a
    Quora-only artifact. The remaining bottleneck is now clearly outside SQL
    publish: per-query metadata packing and segment emission still dominate
    SciDocs/FiQA harness wall time.
42. Convert split-publish into an overlay-only emission path. The batch runner
    no longer rebuilds full query-specific shard forest metadata or writes a
    query-specific segment when `--split-publish-overlay` is active. It now
    computes fused row scores once, directly packs only query sections
    (`BM25VS1` plus `BM25VU4` in active-only mode), and sends those through
    the `BM25VO2` section overlay. Quora5k q0 smoke stayed exact/full-oracle
    exact with `segment_write_ms=0`, mean query latency `2.448ms`, SQL phase
    `12.3ms`, and overlay payload `66.8KB`; metadata packing dropped from the
    previous q0-q24 average around `879ms/query` to `488ms/query` in the q0
    smoke. Quora5k q0-q24 stayed `25/25` exact/full-oracle exact, wall time
    improved from `47.1s` to `32.8s`, metadata packing averaged `498.5ms`, and
    segment write averaged `0.0ms`. SciDocs5k q0-q9 and FiQA5k q0-q9 also
    stayed exact/full-oracle exact, wall time improved from `156.6s` combined
    to `78.4s`, and metadata packing fell from seconds per query to about
    `641ms` / `592ms`. The remaining large per-query cost is now fused row
    scoring and active-row/active-gather construction, not segment publishing
    or full metadata emission.
43. Reduce active-gather construction work in the overlay path. The batch
    runner now reuses cached BM25 statistics when computing fused row scores
    and, in `--active-gather-only` mode, sorts and bounds only the active rows
    required by `BM25VU4` instead of constructing a full BM25-ordered
    tail-vector gather first. Quora5k q0-q24 stayed `25/25` exact/full-oracle
    exact, with wall time improving from `32.8s` to `29.3s` and metadata
    packing falling from `498.5ms` to `390.1ms`; SQL stayed stable at about
    `12.2ms` and overlay payload stayed `63.1KB`. SciDocs5k q0-q9 and FiQA5k
    q0-q9 also stayed exact/full-oracle exact, with wall times `41.7s` and
    `33.5s`. A non-overlay Quora q0 smoke stayed exact/full-oracle exact after
    the same control-flow cleanup, so both the split-publish overlay path and
    the ordinary full publish path remain valid. Fused scoring itself did not
    materially drop yet because the dominant work is still per-row raw component
    scoring; the next useful optimization target is candidate-source scheduling
    or reducing the number of rows that need fused score materialization.
44. Separate source-union overlay data from full score-table diagnostics. The
    C source-union path scores candidate rows from the lexical-row/vector score
    source and does not read the `BM25VS1` full score table, so the batch
    overlay no longer emits `BM25VS1` and the source-union fused payload no
    longer materializes `row_scores`. It still computes an exact top-k oracle
    for regression safety, but that is now clearly a validation/reporting cost
    instead of query overlay payload. Quora5k q0 smoke stayed exact/full-oracle
    exact, with overlay payload falling from `66.8KB` to `46.7KB` and SQL
    staying stable at `11.2ms`. Quora5k q0-q24 stayed `25/25`
    exact/full-oracle exact, with overlay payload `63.1KB -> 43.5KB`, wall
    time `29.3s -> 28.7s`, and mean query latency `2.24ms`. SciDocs5k q0-q9
    and FiQA5k q0-q9 also stayed exact/full-oracle exact, with overlay payloads
    falling from about `84KB` to about `64KB`. The remaining full-row scoring
    cost in the harness is now the oracle guard and source-coverage diagnostics;
    the production-style source-union SQL path remains candidate-scoring based.
45. Make BM25VU4 active-gather usable by the production source-union path. The
    previous C guard required the explain-only `lexical_row_query_mask` before
    using active-gather slots, which meant ordinary source-union queries could
    publish BM25VU4 metadata but still fall back to heavier row-upper readers.
    BM25VU4 records are already stored in the same BM25 source order used by
    `bm25_order`, so the source-order index is the active-gather slot when
    `bm25_weight > 0`. The hot path now uses that ordering contract directly
    and keeps the query-mask table diagnostic-only. Quora5k q0-q24 under
    `--active-gather-only --split-publish-overlay` stayed `25/25`
    exact/full-oracle exact with mean query latency `2.350ms`, SQL phase
    `11.85ms`, and overlay payload `43.5KB`. The ordinary split-overlay
    q0-q24 control also stayed exact/full-oracle exact; it is intentionally
    heavier because it still carries the full VU3 gather overlay, measuring
    about `49.1ms` mean latency, `245.7ms` SQL phase, and `5.0MB` overlay.
    This keeps the ordinary compatibility path valid while making the compact
    active-gather path practical for non-explain queries.
46. Stop active-only overlay construction from materializing full fused row
    scores. The split-publish active-only path now builds BM25VU4 ordering from
    cached field/term postings for just the lexical-active rows, and exact
    oracle computation is isolated in the validation payload instead of being
    part of query-overlay metadata construction. Quora5k q0-q24 under
    `--active-gather-only --split-publish-overlay` stayed `25/25`
    exact/full-oracle exact with mean query latency `2.250ms`, SQL phase
    `11.3ms`, and overlay payload `43.5KB`; metadata construction fell from
    about `388.8ms/query` to `146.5ms/query`. The ordinary split-overlay
    q0-q24 control also stayed exact/full-oracle exact at `49.8ms` mean query
    latency and `5.0MB` overlay, confirming the sparse active-only metadata
    path did not break the heavier compatibility path. SciDocs5k q0-q9 and
    FiQA5k q0-q9 also stayed exact/full-oracle exact with mean latencies
    `3.064ms` and `2.401ms`, SQL phases `15.4ms` and `12.1ms`, and overlays
    around `64KB`. Remaining wall time is now mostly benchmark-only
    full-oracle and source-coverage validation, not production overlay
    construction.
47. Split validated correctness sweeps from production-style performance
    sweeps. The source-union batch harness now supports `--skip-full-oracle`
    and `--skip-source-coverage`, and aggregate exactness fields become
    `null` rather than false when a run intentionally skips full-oracle
    validation. Default runs are unchanged and still fail on inexact output:
    a Quora500 q0-q1 active-overlay smoke stayed `all_exact=true` and
    `all_full_oracle_exact=true`. In production-style mode, Quora5k q0-q24
    under `--active-gather-only --split-publish-overlay --skip-full-oracle
    --skip-source-coverage` completed successfully with `25/25` successful
    queries, `all_exact=null`, `all_full_oracle_exact=null`, mean query latency
    `2.508ms`, SQL phase `12.7ms`, overlay payload `43.5KB`, and fused payload
    construction effectively removed (`0.017ms/query`). This does not change
    the C query semantics; it makes the harness measure the production path
    without charging every candidate-scheduler experiment for full-table oracle
    materialization. Exact validation remains available as the default mode.
48. Add final-probe bound telemetry and validate the current source-union
    direction with repeated local runs. The C source-union explain path now
    reports how many uncached final-union rows reached the bound check, how many
    were skipped, vector-upper cache hit/miss counts, and bound-check time.
    Quora5k q0-q24 `repeat=3` on the current branch averaged `2.283ms`,
    `15.08` exact score evaluations, `18.2` bound-checked rows, `15.4`
    bound-skipped rows, and about `0.0065ms/query` in bound checks. A
    same-machine baseline at `d014959` averaged `2.318ms` and `24.04` exact
    score evaluations, so the change materially reduces concrete score
    materialization without adding visible latency. Broader
    SciDocs10k-trunc1536 q0-q9 `repeat=2` averaged `3.142ms`, `13.6` exact
    score evaluations, `10.8` bound-skipped rows, and about `0.006ms/query`
    bound-check time. The result supports keeping the bound-aware final probe,
    but it also shows the remaining wall-clock work is mostly scheduler/setup
    and candidate convergence, not the bound check itself.
49. Expose query-level repeats in the source-aware pressure harness. The outer
    `--repeat` option remains useful for noisy full-case setup repeats, but it
    rebuilds the fixture and generation every time. The guard and pressure
    wrapper now expose `--query-repeats`, which forwards to the underlying SQL
    benchmark `--repeats` option and repeats only the query timing loop after a
    single fixture/generation build. A Quora500 q0-q1 smoke with
    `--query-repeats 3` stayed exact/full-oracle exact. A production-style
    Quora5k q0-q24 run with `--query-repeats 10` completed in `128.7s` total
    wall time and reported `2.537ms` mean query latency, `15.08` exact score
    evaluations, `15.4` bound-skipped rows, and about `0.0066ms/query` in
    final-probe bound checks. This makes future scheduler A/B runs cheaper and
    separates SQL query timing from repeated segment setup cost.
50. Add `source_aware_verify_half_vector` as a narrow source-scheduler A/B
    variant. It keeps the same verified source-aware proof chain as
    `source_aware_verify`, but starts the vector verification prefix at `0.5x`
    before allowing the existing BM25-tail bound check, promoted BM25 retry,
    and adaptive fallback to take over. The Quora500 q0-q4 smoke stayed
    exact/full-oracle exact, and a wider Quora500 q0-q9 repeat-3 guard also
    stayed exact/full-oracle exact with mean latency `1.936ms`. On the
    production-style Quora5k q0-q24 repeat-10 pressure run, it reported
    `2.157ms` mean query latency, `15.08` exact score evaluations, `15.4`
    bound-skipped rows, and about `0.0063ms/query` in final-probe bound checks.
    The score-evaluation profile matches the current `source_aware_verify`
    baseline, so this is useful as a safe diagnostic knob rather than a proven
    new default. It should only be promoted if broader datasets show that the
    smaller vector seed consistently reduces source/setup work without adding
    promoted fallbacks.
51. Broaden the half-vector scheduler validation to FiQA and SciDocs. A
    production-style q0-q24 repeat-10 run compared `source_aware_verify` with
    `source_aware_verify_half_vector` on the same machine. FiQA5k moved from
    `2.413ms` to `2.586ms` (`+7.2%`) with the same `13.80` exact score
    evaluations; only `9/25` queries were faster. SciDocs5k moved from
    `2.579ms` to `2.562ms` (`-0.7%`) with the same `11.80` exact score
    evaluations; `12/25` queries were faster and `13/25` were slower. A
    q0-q9 repeat-3 exact guard for the half-vector scheduler stayed
    exact/full-oracle exact on both FiQA5k and SciDocs5k. The conclusion is
    that half-vector is correctness-safe but not a stable cross-dataset win.
    It should remain an A/B diagnostic, not the default. The next scheduler
    step should be conditional: choose the smaller vector seed only when query
    telemetry predicts that the vector prefix is mostly redundant, instead of
    applying it unconditionally.
52. Test and reject a first conditional half-vector gate. The prototype chose
    the `0.5x` vector seed only for small stream-footprint queries
    (`decoded_block_ref_count <= 500` and `decoded_stream_bytes <= 2700`) and
    otherwise fell back to the current `source_aware_verify` behavior. It
    passed a Quora500 q0-q4 exact/full-oracle smoke, but the production-style
    q0-q24 repeat-10 run was worse than the current scheduler on all three
    datasets: Quora5k `2.537ms -> 2.704ms` (`+6.6%`), FiQA5k
    `2.413ms -> 2.649ms` (`+9.8%`), and SciDocs5k
    `2.579ms -> 2.649ms` (`+2.7%`). The code path was removed rather than
    exposing another weak scheduler option. The useful next direction is not a
    hand-tuned one-threshold classifier; it should either learn from broader
    per-query telemetry or move scheduler work toward reducing candidate
    materialization directly.
53. Add an offline scheduler-choice classifier harness. The new
    `scripts/analyze_bm25v_scheduler_choice.py` reads paired per-query
    benchmark JSON files and compares always-baseline, always-candidate,
    per-query oracle, global decision stumps, and leave-one-dataset-out
    telemetry rules without touching the PostgreSQL hot path. On the current
    Quora5k/FiQA5k/SciDocs5k q0-q24 repeat-10 outputs, always half-vector is
    faster overall (`2.510ms -> 2.435ms`) only because Quora wins strongly; it
    still regresses FiQA (`2.413ms -> 2.586ms`) and selects regressing queries
    on `35/75` paired queries. The per-query oracle is much better
    (`2.189ms`, `-12.8%`), so there is real selector headroom, but simple
    pre-query rules do not generalize safely: the FiQA holdout rule selected
    half-vector for `21/25` queries and regressed `14` of them, while the
    SciDocs holdout was slightly worse than baseline. The tracked analyzer
    output is
    `docs/performance/data/diagnostics/bm25v-scheduler-choice-half-vector-current.json`
    with the readable report beside it. The analyzer now also checks offline
    ridge and kNN delta predictors under the same leave-one-dataset-out split.
    These learned probes did not clear the bar either: pre-query ridge still
    regressed FiQA by `+6.7%` and selected `12` regressing FiQA queries, while
    pre-query kNN regressed FiQA by `+8.0%` and SciDocs by `+0.1%`. The current
    decision is therefore not to add another scheduler branch from this small
    telemetry set. Either collect broader query telemetry first, or more
    directly reduce candidate materialization so the scheduler has less
    full-row work to choose between.
54. Reduce source-union candidate materialization on the hot path. The
    source-union probe no longer builds a separate `rows[]` array and then
    performs a second scoring pass. It now de-duplicates source rows, scores
    accepted rows immediately, and uses the `doc_id` already carried by the
    source-order entry. The first extracted-helper version was not acceptable:
    two Quora5k q0-q24 repeat-10 no-split runs moved from the saved baseline
    `2.537ms` to `2.587ms` and `2.719ms` while keeping the exact score profile
    unchanged. After making the scoring helper inline, the comparable no-split
    run reported `2.393ms` (`-5.7%` vs the saved baseline), with the same
    `15.08` exact score evaluations, `18.2` bound-checked rows, and `15.4`
    bound-skipped rows. This is a useful constant-cost reduction, but it does
    not change the candidate set size. The next materialization target should
    therefore be source-scheduler early convergence or a tighter source union,
    not another pass over the same union rows.
55. Reject sparse score-cache substitution for the current hot path. The
    experiment replaced the dense per-query `score_seen[]` plus `score_cache[]`
    arrays with the existing sparse row-float cache so score materialization
    would be proportional to candidate rows instead of base table rows. It
    compiled and passed the Quora500 q0-q4 exact/full-oracle smoke, but the
    comparable Quora5k q0-q24 repeat-10 no-split run regressed from the
    accepted `2.393ms` source-union materialization baseline to `2.838ms`
    while keeping the same `15.08` exact score evaluations, `18.2`
    bound-checked rows, and `15.4` bound-skipped rows. This means the current
    linear sparse cache adds more hot-path lookup overhead than it saves at the
    5k scale, so the code change was reverted and the installed local extension
    was restored to the accepted implementation. For larger tables, workspace
    memory still matters, but it needs a cache designed for O(1) sparse lookup
    or a source-order design that avoids producing the rows in the first place.
56. Add the O(1) sparse score cache and keep it. The accepted implementation
    replaces the per-query dense score cache arrays with an open-addressed
    row-keyed cache, but leaves the duplicate-row `seen` bitmap unchanged so the
    experiment isolates score-cache workspace and lookup cost. Quora500 q0-q4
    exact/full-oracle smoke stayed exact. The comparable Quora5k q0-q24
    repeat-10 no-split run improved the accepted `2.393ms` baseline to
    `2.169ms` (`-9.4%`) while preserving the same `15.08` exact score
    evaluations, `18.2` bound-checked rows, and `15.4` bound-skipped rows. This
    validates the earlier no-go conclusion: sparse score caching is useful only
    when lookup is O(1), not when it uses a linear row-float list.
57. Reject sparse duplicate-row `seen` row-set substitution for the current hot
    path. The experiment replaced the remaining dense per-query duplicate bitmap
    with a candidate-sized O(1) row-set while keeping the accepted O(1) score
    cache. Quora500 q0-q4 exact/full-oracle smoke stayed exact, but the
    Quora5k q0-q24 repeat-10 no-split run regressed from the O(1) score-cache
    baseline `2.169ms` to `2.650ms` with the same `15.08` exact score
    evaluations, `18.2` bound-checked rows, and `15.4` bound-skipped rows. For
    this hot path, the dense byte bitmap is cheaper than per-probe row-set
    allocation and hash lookup at the current candidate counts. The change was
    reverted; future duplicate-state work needs either reusable per-query row
    set storage or a physical source-order path that emits fewer candidates.
58. Reject source-order `doc_id` prefiltering on the current hot path. The
    experiment added a heap-admission precheck so vector/BM25 source-order
    builders read `doc_id` only when a row could still enter the source heap or
    needed exact tie-breaking. Quora500 q0-q4 exact/full-oracle smoke stayed
    exact, but the Quora5k q0-q24 repeat-10 no-split run regressed from the
    O(1) score-cache baseline `2.169ms` to `2.533ms` while preserving the same
    `15.08` exact score evaluations, `18.2` bound-checked rows, and `15.4`
    bound-skipped rows. For the current candidate counts and in-memory `doc_id`
    buffer, the extra branch/tie logic costs more than the saved reads. The
    code change was reverted. The remaining `doc_id` cost should be solved by
    physical layout, for example storing `doc_id` directly in source-order or
    active-gather sections, not by adding more per-row hot-loop prefilters.
59. Add a bounded lazy `doc_id` reader for source-union builders. The accepted
    implementation preserves the small-segment fast path by reading the full
    `doc_ids` section when it is at most `256KiB`, and switches larger
    generations to a single `4096`-row cache block. This bounds source-union
    `doc_id` workspace without changing the current source-order comparators or
    public diagnostic schema. A first non-inline accessor regressed the
    Quora5k q0-q24 repeat-10 no-split run to `2.544ms` with the same exact
    profile, so it was rejected. The final inline accessor/no-counter version
    keeps the same `15.08` exact score evaluations, `18.2` bound-checked rows,
    and `15.4` bound-skipped rows, and measured `2.1605ms` against the saved
    O(1) score-cache baseline of `2.1687ms`. A synthetic 50k vector-only
    source-union run, whose `doc_ids` section is above the lazy threshold,
    completed successfully with `5.111ms` source-union mean latency and
    `40` exact score evaluations. This is a transitional workspace guard; the
    cleaner long-term fix is still to carry `doc_id` directly in physical
    source-order or active-gather sections.
60. Add guarded source-union probe extension. The source-aware scheduler often
    expands one source prefix while keeping the other source prefix fixed. A
    full re-probe is wasteful in that case: the expanded exact top-k can be
    obtained by seeding the heap with the previous probe top-k and scoring only
    the newly added source tail, because rows that were outside the old top-k
    cannot become top-k unless they are newly added. The first ungated version
    was rejected: Quora5k q0-q24 repeat-10 no-split moved to `2.227ms` while
    preserving the exact profile, showing that small-prefix bookkeeping costs
    more than it saves. The accepted version gates extension to probes with at
    least `64` reusable union rows and falls back to the existing full probe for
    smaller prefixes. Quora500 q0-q4 smoke stayed exact/full-oracle exact.
    Quora5k q0-q24 repeat-10 no-split measured `2.086ms` with the same
    `15.08` exact score evaluations, `18.2` bound-checked rows, and `15.4`
    bound-skipped rows as the accepted `2.1605ms` lazy-doc-id baseline. Treat
    the timing delta as normal local-run noise, but the gate removes the
    observed small-query regression. A synthetic 20k `k=100` run also stayed
    exact/full-oracle exact with `2.940ms`, `101` exact score evaluations, and
    `5` source expansions. This is now a guarded large-prefix path, not a
    broad scheduler rewrite.
