# BM25v Productization Plan

Generated at: `2026-05-21`

## Decision

BM25v should now move from broad research into product engineering.

The implementation target is **Source-Union V0**:

```text
BM25VR2 lexical source
+ BM25VP1 vector source
+ compact source shaping
+ exact fused rerank
+ PostgreSQL-owned immutable generation
```

Deep Fusion, field/term frontier, and ACORN/NaviX predicate-aware traversal are
research-only until a new real source model changes the evidence.

The active scope is now governed by
[BM25v Productization Scope Cutline](BM25v_Productization_Scope_Cutline.md).
When older reports disagree with that cutline, the cutline wins.

## Design Principles

1. **Exact final ranking remains the default contract.**
   Candidate generation may be approximate or compressed, but final ranking is
   exact fused rerank over the selected internal union.

2. **No research knobs in public API.**
   Users should see fields, weights, metric, dimensions, and consistency. They
   should not see VU generations, scheduler constants, root strategies, or
   frontier variants.

3. **Broad fallback before aggressive shaping.**
   Compact source shaping is allowed only when it can fall back to broad
   Source-Union if telemetry or correctness checks require it.

4. **Vector acceleration is a source implementation detail.**
   RabitQ / VectorChord-style compression, ANN roots, prewarm, and rerank are
   hidden inside `BM25VP1`.

5. **Lexical acceleration is a source implementation detail.**
   Block-max / WAND-style pruning, source-order locality, and bounded streaming
   are hidden inside `BM25VR2`.

## Phase 0: Freeze Research Baseline

Status: complete.

Inputs:

- [BM25v Exploration Final Closeout](BM25v_Exploration_Final_Closeout.md)
- [BM25v Research Document Index](BM25v_Research_Doc_Index.md)
- [BM25v Source-Union V0 Report](BM25v_Source_Union_V0_Report.md)
- [BM25v Physical Ideas Round 2 Final Report](docs/research/bm25v/BM25v_Physical_Ideas_Round2_Final_Report.md)
- [BM25v Productization Scope Cutline](BM25v_Productization_Scope_Cutline.md)

Acceptance:

- Research routes are categorized as product baseline, research-only, or
  rejected.
- Future product work starts from Source-Union V0, not a new broad exploration.

## Phase 1: Product Contract Lock

Status: complete in this checkpoint.

Goal: define the minimal product contract before changing more C/SQL.

Tasks:

1. Define the public BM25v ranking formula:
   `bm25_weight * bm25_norm(raw_bm25) + vector_weight * vector_norm(distance)`.
2. Freeze the first supported vector metric and dimensions policy.
3. Freeze text field declaration semantics:
   - multiple text fields;
   - query-time weights;
   - default equal weights.
4. Freeze the first consistency policy:
   - `eventual` as the default BM25v knowledge-base policy;
   - explicit rebuild/refresh in V0;
   - realtime mutable maintenance deferred.
5. Write the expected public API shape in `BM25v_Product_API_Planning.md`.

Acceptance:

- One short public contract section exists.
- Diagnostic-only functions are explicitly excluded from the public surface.
- No C implementation begins with unresolved API semantics.

Evidence:

- [BM25v Product API Planning](BM25v_Product_API_Planning.md) now defines the
  V0 ranking formula, vector semantics, text semantics, consistency contract,
  public wrapper direction, and diagnostic-only boundaries.
- Current code inspection confirms the existing AM path is still a diagnostic
  `bytea` segment index. The next implementation must build generations from
  heap table fields rather than promoting existing segment scanners.

## Phase 2: PostgreSQL-Owned Generation Build Path

Status: V0 bridge started and smoke-tested.

Goal: build a BM25v generation from a real heap table and publish it into the
index relation.

Current entry condition:

- The Source-Union C executor exists for generation-owned `BM25VP1` +
  `BM25VR2` sections.
- The current index declaration path is still `bm25v_bytea_ops`, which is
  useful for publishing canonical test segments but is not a user-table build
  path.
- Phase 2 must add a build helper or AM build path that reads heap text/vector
  fields and writes the generation sections directly. It must not silently
  depend on `BM25VS1` score-table diagnostics.

Current implementation:

- `scripts/bm25v_build_index_from_table.py` is the V0 bridge. It reads a heap
  table, builds canonical generation-owned `BM25VR2` and `BM25VP1` metadata,
  writes a segment, and publishes it into a PostgreSQL-owned bm25v index
  relation.
- The builder now validates field overlap, duplicate text fields, vector
  dimension/PQ compatibility, non-finite vectors, document id uniqueness, and
  heap TID parseability before publish.
- Repeated script-driven rebuilds now select the next visible generation id by
  inspecting the target storage index, unless an explicit `--generation-id` is
  supplied.
- The build summary now includes `publish_inspect`, so the workflow can verify
  the active/visible generation, record count, dimensions, segment bytes, and
  payload page count immediately after publish.
- This deliberately does not claim to be final AM-native `ambuild`; it is the
  smallest safe productization bridge between q100/q300 research artifacts and
  real table-sourced index generations.
- `scripts/test_bm25v_table_builder.py` builds a real source table, publishes a
  generation through the helper, joins `psql_bm25s_bm25v_query(...)` results
  back to the table by `ctid`, and verifies top-k rows, component scores, heap
  TID mapping, and explain telemetry.
- The same integration test can run a 512-row synthetic fixture and publish a
  second generation after a heap update, validating rebuild visibility and
  refreshed `ctid` mapping.

Tasks:

1. Add a minimal build helper that accepts:
   - relation OID;
   - text field list;
   - vector field;
   - dimensions;
   - metric;
   - consistency.
2. Produce generation-owned sections:
   - `BM25VR2` lexical source;
   - `BM25VP1` vector source;
   - doc-id / row-id mapping;
   - generation directory and metadata.
3. Publish with immutable generation ordering:
   payload pages -> directory -> validation -> active metapage pointer.
4. Reject incompatible build inputs early:
   - vector dimension mismatch;
   - unsupported metric;
   - missing text/vector fields;
   - unsupported NULL policy.
5. Keep `BM25VS1` diagnostic-only and fail loudly if production metadata is
   missing.

Acceptance:

- Small local table can build and publish a BM25v generation.
- Product-shaped query rows can join back to the source heap table by captured
  `ctid`.
- Rebuild publishes a new visible immutable generation and updates the captured
  heap `ctid` map.
- Crash-before-publish and crash-after-publish smokes pass.
- Existing BM25 indexes are unaffected.

## Phase 3: Source-Union Query Wrapper V0

Status: V0 wrapper implemented and q100/q300 validated.

Goal: expose one product-shaped rowset query wrapper backed by Source-Union V0.

Tasks:

1. Add `psql_bm25s_bm25v_query(...)` or equivalent internal-first wrapper.
   Done.
2. Return a rowset:
   - `ctid`;
   - `doc_id`;
   - `score`;
   - `bm25_score`;
   - `vector_score`.
3. Use the existing source-union executor internally:
   - vector prefix from `BM25VP1`;
   - lexical prefix from `BM25VR2`;
   - exact fused rerank over union candidates.
4. Add explain telemetry:
   - source limits;
   - vector candidates;
   - BM25 candidates;
   - union candidates;
   - exact rerank rows;
   - fallback reason;
   - timing.
5. Do not expose source window knobs in the public wrapper.
   Done for the wrapper; source windows remain available only in diagnostic
   functions.

Current implementation:

- `psql_bm25s_bm25v_query(...)` wraps Source-Union V0 with fixed safe defaults:
  `bm25_pivot = 8.0`, `initial_multiplier = 1.0`,
  `max_multiplier = 64.0`, `growth = 2.0`, and
  `scheduler = 'source_aware_verify_rq_affine'`.
- `psql_bm25s_bm25v_explain(...)` returns the same fixed-default telemetry as
  JSONB without exposing scheduler knobs.
- The V0 wrapper returns `doc_id`, nullable `ctid`, `rank`, `score`,
  `bm25_score`, `vector_score`, and `generation_id`. New V0 table-builder
  generations include a `BM25VI1` heap TID map; older diagnostic generations
  without that section return `NULL ctid`.
- `scripts/benchmark_bm25v_source_union_v0_parity.py` can now run with
  `--sql-surface public-wrapper`, so q100/q300 gates can validate
  `psql_bm25s_bm25v_query(...)` instead of only the diagnostic function.
- The latest storage-shaped base-generation batch q100 gate passed
  `1342 / 1342` qrels-aware queries across the 15-dataset Snowflake matrix
  with `C/Python set overlap = 1.0`, failures `0`, and mean C union candidates
  `332.492548`.
- The latest storage-shaped base-generation batch q300 gate passed
  `3742 / 3742` qrels-aware queries across the same matrix with
  `C/Python set overlap = 1.0`, failures `0`, and mean C union candidates
  `336.157670`.
- Strict row order differed on a small number of equal-score/tie cases, but the
  gate contract is top-k doc-set parity plus exact rerank correctness.

Acceptance:

- Public-shaped wrapper matches diagnostic source-union output on small smoke.
- q100 and q300 parity can run through the wrapper, not only the diagnostic
  explain function.

## Phase 4: Compact Source Shaping

Status: complete for V0 default; continue only as telemetry-guided tuning.

Goal: reduce internal candidate materialization while preserving fallback.

Original research labels were `source_union_top256` and `source_union_top512`.
The implemented V0 default now uses the stricter
`source_aware_verify_rq_affine` path behind
`psql_bm25s_bm25v_query(...)`: it starts compact, verifies coverage, uses
generation-owned `BM25VP2` RQ-affine byte codes to avoid most full-vector
payload reads, and keeps scalar-bound fallback internal for older generations.
This keeps exact top-k parity without exposing source-window knobs.

Tasks:

1. Implement internal source limits corresponding to:
   - `source_union_top256`;
   - `source_union_top512`;
   - broad fallback.
   Superseded by the source-aware verified wrapper path.
2. Add adaptive fallback:
   - widen source limits when top-k proof is weak;
   - fallback to broad source-union when needed.
   Done inside the current C source-union executor.
3. Preserve exact final rerank.
   Done.
4. Add telemetry for:
   - selected limit;
   - fallback count;
   - candidate count;
   - exact rerank count;
   - result parity in harness.
   Done through `psql_bm25s_bm25v_explain(...)` and the q100/q300 parity
   reports.

Evidence:

- Base-generation batch q100 gate: `1342 / 1342` queries, set overlap `1.0`,
  mean C union candidates `332.492548`.
- Base-generation batch q300 gate: `3742 / 3742` queries, set overlap `1.0`,
  mean C union candidates `336.157670`.
- The earlier broad source-union research baseline materialized thousands of
  candidates. The product wrapper now keeps candidate materialization near
  `3.3x` top-k while preserving exact fused rerank parity.

Acceptance:

- q100/q300 source-union parity remains exact. Done.
- Candidate materialization is materially below broad source-union on the
  standard matrix. Done for V0.

## Phase 5: BM25VP1 Vector Acceleration

Status: complete for V0 default; ANN remains diagnostic-only.

Goal: bring RabitQ / VectorChord-style advantages into the vector source.

Tasks:

1. Store compressed vector codes in `BM25VP1`.
   Done: the wrapper gate profile uses `pq_subvectors=16` and
   `pq_centroids=64`.
2. Add exact or high-fidelity rerank payload for final vector component.
   Done: the wrapper gate profile keeps `full_vector_rerank=true`.
3. Implement vector-source prewarm/cache telemetry.
   Done at the current V0 telemetry boundary: explain output reports vector
   source time, vector scanned rows, vector order counts, payload pages, and
   score-source payload cache counters. A BM25VP1-specific prewarm API is not
   exposed; generation-cache work remains separate from this phase.
4. Add ANN candidate mode behind the same exact-rerank boundary.
   Held as diagnostic-only. The VectorChord/rabitq8 guard is close to exact at
   conservative settings, but approximate ANN is not the default scoring truth.
5. Measure:
   - vector candidate recall;
   - hybrid top-k overlap;
   - vector-source latency;
   - memory footprint;
   - preload/warm behavior.

Acceptance:

- Vector acceleration does not become scoring truth. Done.
- q100/q300 source-union parity remains stable. Done through the
  base-generation batch q100/q300 gates.
- Vector-source telemetry and the ANN/RabitQ guard are recorded in
  `BM25v_BM25VP1_Vector_Acceleration_Report.md`.

## Phase 5B: VectorChord / RabitQ Optimizer Gate

Status: diagnostic-only; not part of the default executor.

Goal: determine whether a VectorChord-style `rabitq8` ANN source can safely
replace the current BM25VP1 vector-prefix scan as an optional vector optimizer
while preserving exact fused rerank semantics.

Current state:

- The default V0 executor already uses generation-owned `BM25VP1` compressed
  PQ ordering and stores full-vector payload for exact rerank.
- That is correctness-safe, but it still scans almost the full 5k evaluation
  window on the q100/q300 gates. The q300 vector source averages about `3.5ms`
  and dominates the BM25 source cost.
- External VectorChord/rabitq8 measurements are promising but not yet safe
  enough for default promotion. The previous balanced-2k guard showed:
  - `candidate_k=100`, `probes=64`: top-100 overlap `0.905650`, too lossy;
  - `candidate_k=300`, `probes=128`: top-100 overlap `0.997600`, close but
    still not exact enough to be the only source of truth.
- A local smoke on `scifact`, Snowflake 256d, 500 docs, 5 queries confirms the
  current environment can run `vchordrq` over `rabitq8(256)`:
  `candidate_k=300` reached top-k overlap `1.0` in that tiny smoke, but this
  is not a promotion result.
- The 15-dataset Snowflake q100 guard is now complete. The best tested
  conservative setting, `candidate_k=300` with `probes=128`, reaches mean
  top-k overlap `0.996203`, but the minimum dataset overlap is `0.9714`
  (`nfcorpus`) and mean union candidates rise to about `509.8`, above the
  current Source-Union V0 q100 mean of `332.5`.
- A direct product-index BM25VP1/PQ source-order diagnostic,
  `source_aware_verify_pq`, also fails the product default gate. It lowers
  mean vector-source time on q100 from `3.37 ms` to `1.69 ms`, but expands
  rerank candidates from `347.17` to `1590.97` and raises mean query latency to
  `21.83 ms`.
- A certified PQ residual prefix gate is also rejected. It preserves coverage
  but selects essentially the whole 5k window, so it cannot reduce exact
  full-vector reads.
- A certified scalar byte prefix gate is promising. On the 15-dataset
  Snowflake q300 product gate it preserves exact vector prefix coverage with
  `0` failures across `3742` queries, while reducing exact full-vector
  candidates from about `4890` rows to about `601` rows.
- The C diagnostic scheduler `source_aware_verify_scalar_bound` implements
  the scalar gate. On q300 it keeps recall, nDCG, MAP, precision, vector source
  prefix size, and exact rerank rows unchanged, while reducing vector source
  time from `2.61 ms` to `1.85 ms`.
- The C diagnostic scheduler `source_aware_verify_rq_affine` now layers the
  BM25v-owned `BM25VP2` RQ-affine vector source on top of that exact-fallback
  contract. Local C/Python smoke passed with set overlap `1.0`; q100/q300
  wrapper parity remains the next matrix gate.
- A full-vector bulk-read experiment is also rejected. Query-local
  materialization of the whole `BM25VV1` vector payload improves the measured
  vector scoring loop, but worsens total query latency because the payload read
  cost dominates the saved row-local lookup work.

Tasks:

1. Run a larger q100 guard over the 15-dataset Snowflake 256d fixture.
   Done:
   - `docs_limit=5000`;
   - `query_limit=100`;
   - `candidate_k=100,300`;
   - `probes=64,128`;
   - `lists=256`.
2. Measure:
   - vector ANN latency;
   - vector candidate recall;
   - hybrid top-k overlap vs quantized exact;
   - qrels recall;
   - candidate count after union with BM25.
3. Treat VectorChord/RabitQ as an optimizer only if it remains behind exact
   fused rerank. It may reduce vector-source candidate discovery cost, but it
   must not become final scoring truth.
4. If q100 has any non-trivial exact-overlap loss, keep it diagnostic-only and
   do not expose it in the product API.
5. Do not run q300 for the current ANN shape. q100 already shows non-exact
   overlap and higher candidate materialization than Source-Union V0.
6. Keep `source_aware_verify_pq` as an A/B diagnostic only. The next BM25VP1
   optimizer must reduce source-order cost without widening the compact
   `source_aware_verify` rerank set.
7. Promote the certified vector bound path behind the product default. The
   scalar byte bound path preserved q100/q300 quality, passed the Commons 20k
   A/B gate, and has a clean BM25 main 10-run regression artifact. The current
   default scheduler is the BM25VP2 RQ-affine variant, which keeps the same
   exact-fallback contract and has passed local C/Python smoke; full q100/q300
   wrapper validation is still the next matrix gate.

Acceptance:

- Required for default promotion: q100/q300 top-k set overlap `1.0` against
  the current exact Source-Union V0 gate, with lower vector-source cost.
- Required for the scalar prefix implementation: exact vector source prefix
  coverage `1.0`, unchanged Source-Union candidate/rerank counts, and lower
  measured vector-source latency on q100/q300 plus Commons 20k query checks.
- Acceptable for optional experimental optimizer: near-exact overlap plus a
  conservative fallback that recovers exact fused rerank before returning
  results. The current q100 guard does not yet provide that fallback.
- Not acceptable: approximate ANN results returned as final truth, or public
  knobs that expose VectorChord/RabitQ internals before the fallback contract is
  proven.

## Phase 6: BM25VR2 Lexical Acceleration

Status: generation-owned source-order pruning started; decode-time pruning remains future work.

Goal: reduce lexical-source work without changing BM25 semantics.

Tasks:

1. Add block-max / WAND-style upper metadata to `BM25VR2`.
2. Use source-order locality for bounded streaming.
3. Add safe pruning only when upper bound is strictly below the current top-k
   threshold.
4. Add telemetry:
   - postings touched;
   - blocks skipped;
   - upper-bound checks;
   - lexical-source latency.

Acceptance:

- Lexical pruning never changes exact rerank output.
- BM25 main path benchmark does not regress.
- Source-union wrapper parity remains stable.

Current baseline:

- `BM25v_BM25VR2_Lexical_Acceleration_Report.md` records the q100/q300
  wrapper telemetry for the current generation-owned lexical path.
- q100/q300 wrapper parity remains exact at the top-k set boundary.
- On q300, BM25VR2 touches about `0.7711` of the 5k evaluation window and
  decodes about `17789.8` postings per query on average.
- Existing BM25 bound counters are useful for source-union verification, and
  `BM25RW1` now provides the first certified source-order pruning step.
  Deeper pruning before posting decode and dense-score construction remains
  the next lexical optimization target.
- The standalone `scripts/bm25v_lexical_row_diag.c` reader now accepts an
  optional `block_rows` argument and emits query-active block-upper telemetry.
  On the 1024-document fixture with `block_rows = 8`, it preserves top-k
  parity, has `0` block-bound violations, and exposes a mean `83.2`
  skippable rows across five smoke queries.
- The PostgreSQL source-union smoke validates `BM25RW1` source-order pruning
  counters with qrels parity intact: `5 / 5` smoke queries, mean checked rows
  `1516.0`, mean pruned rows `567.2`, mean prune ratio `0.3915`.

Next implementation boundary:

- Move certified pruning earlier into lexical decode/source construction only
  if the product/API gate needs more lexical performance.
- Any further C/SQL/AM pruning change must rerun q100 wrapper parity first and
  q300 only after q100 remains exact.
- BM25 main benchmark regression must be rerun after further C/SQL/AM changes.

## Phase 7: Storage And Maintenance Hardening

Goal: make BM25v behave like a real PostgreSQL index, not a diagnostic blob.

Status: V0 immutable-generation storage safety smoke is validated locally.
The current tests cover publish rollback visibility, scan-start generation
pinning, old-reader cleanup guards, post-reader compaction, crash before a
publish commit, crash after a publish commit, and compaction survival after
restart. The compaction smoke now commits unrelated observer snapshots before
the post-reader cleanup check, so only the intended pinned reader can block
generation reclamation.

Tasks:

1. Harden generation pinning:
   - old reader sees old generation;
   - new reader sees new generation.
2. Harden cleanup:
   - never remove active generation;
   - never remove pinned previous generation.
3. Add explicit refresh/rebuild function for V0.
4. Defer mutable delta-tail maintenance until immutable generation path is
   product-stable.
5. Add failure-mode tests:
   - interrupted build;
   - invalid section directory;
   - missing section;
   - mismatched dimensions.

Acceptance:

- Crash/pinning/cleanup smokes pass in temporary PostgreSQL clusters.
- A failed publish remains invisible.
- A successful publish survives restart.

Validated commands:

```bash
python3 scripts/test_bm25v_postgres_index_relation.py \
  --admin-dsn dbname=postgres
python3 scripts/test_bm25v_postgres_index_relation_crash.py \
  --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config
python3 scripts/test_bm25v_postgres_generation_mvcc.py \
  --admin-dsn dbname=postgres
python3 scripts/test_bm25v_postgres_generation_crash.py \
  --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config
```

## Phase 8: Public Documentation And Experimental Release Gate

Goal: ship BM25v as an experimental feature only after correctness and
regression gates pass.

Product-index benchmark checkpoint:

- [BM25v Product Index Benchmark Report](BM25v_Product_Index_Benchmark_Report.md)
  records the first product-profile PostgreSQL-owned index build/query matrix.
- The product profile removes research/frontier sections from the runtime
  segment and keeps Source-Union V0 sections only.
- The product profile no longer emits `BM25VL1`; Source-Union V0 uses
  `BM25VR2` + `BM25RW1` for lexical scoring and block upper metadata.
- The Commons 20k gate shows a 66-70% segment-size reduction and 3.0-3.3x core
  build speedup versus the old diagnostic segment profile.
- A Commons 20k query check now runs 50 deterministic arXiv and PubMed
  self-query probes against the product indexes. Mean latency is `25.36 ms`
  for arXiv and `26.67 ms` for PubMed; mean rerank rows stay compact
  (`570.92` and `521.12`), but exact vector source ordering scans all 20k rows.
- The first safe vector source-order optimization is implemented: bounded
  1 MiB batch reads over `BM25VV1`. It keeps exact vector ordering and rerank
  candidates unchanged while reducing Commons 20k mean latency to `20.20 ms`
  for arXiv and `21.66 ms` for PubMed. On BEIR15 q300, vector source time drops
  from `3.30 ms` to `2.61 ms` with zero recall or candidate delta.
- The BEIR15 q100 gate builds real product indexes for 15 datasets with 0
  failures. Same-window Python oracle diagnosis shows product C/SQL, fixed-L2
  exact, and fixed-L2 source-union all return the same top-k; the earlier gap
  was a scoring-contract mismatch against the legacy min/max-cosine oracle.
- A fixed scoring sweep identifies `vector_weight=32` as the current balanced
  product setting. It reaches q100 present-qrels recall@100 `0.851888` and
  q300 recall@100 `0.850353`, beating both the main BM25 lexical baseline and
  the legacy in-memory BM25v readiness oracle.
- A scheduler sweep first promoted `source_aware_verify` as the product
  default. On q300 it preserves the calibrated recall (`0.850353`) while
  reducing exact rerank candidates from roughly `1541` to `346`.
- Removing `BM25VL1` from the product profile keeps only `BM25VP1`, `BM25VR2`,
  `BM25RW1`, `BM25VV1`, and `BM25VI1` in the runtime segment. The q300 BEIR15
  gate keeps the same quality metrics while reducing mean product segment size
  to `13.07 MiB` and mean build elapsed time to `5.39 s`.
- A q300 telemetry-only rerun shows mean query latency `12.55 ms`, vector
  source time `3.30 ms`, BM25 source time `0.13 ms`, score-source setup time
  `1.24 ms`, and adaptive/probe time `2.24 ms`. Union/rerank rows are already
  compact at `345.71`, but BM25VP1 still scans about `4909 / 5000` rows to
  form the vector source order. The next optimization target is vector source
  order construction, not final rerank.
- A q100 `source_aware_verify_pq` diagnostic confirms that replacing exact
  vector source order with BM25VP1/PQ reduces vector-source time, but it
  expands rerank candidates by roughly `4.6x`. This is not promotable until the
  optimizer preserves the compact source-aware candidate surface.
- A certified scalar byte bound prefix diagnostic is now the accepted next
  vector-source implementation candidate. On BEIR15 q300 it keeps `0`
  coverage failures across `3742` queries and reduces required exact
  full-vector payload reads from almost the full 5k window to about `601` rows.
- The C scalar-bound scheduler preserves q100/q300 product quality and rerank
  counts while reducing q300 vector source time by about `29%`.
- The same scheduler passes the local Commons 20k A/B gate: full-vector reads
  fall by about `94-95%`, vector-source time falls by about `39-42%`, mean
  query time falls by about `22-26%`, and rerank counts remain unchanged.
  It is now promoted behind the product-shaped wrapper for the next controlled
  q100/q300 and Commons validation round.
- The promoted wrapper validation is complete. BEIR15 q100/q300 stays at the
  calibrated `vector_weight=32` quality (`q300 recall@100 = 0.850353`,
  `nDCG@10 = 0.706428`) while reading about `596` full vectors per query
  instead of almost the full 5k window. The promoted Commons wrapper gate also
  passes with zero failures on arXiv/PubMed 20k.

Status: pre-API readiness gate is validated locally. See
`BM25v_Productization_Readiness.md` for the combined q100/q300
base-generation parity, storage safety, BM25 main regression, and local
user-table smoke evidence.

Active performance planning:

- The vector source is still the largest performance lever. `BM25VP1`
  scalar-bound reduced q300 full-vector reads from almost the full
  `4890 / 5000` window to about `596`, with q300 wrapper query mean around
  `9.35 ms`. `BM25VP2` RQ-affine is the current BM25v-owned refinement of that
  path and stays exact-fallback/certified: approximate ANN, RabitQ, or
  VectorChord-style roots can be optimizer candidates, but must not become
  final scoring truth or silently widen the rerank surface.
- `BM25VR2` lexical pruning remains worth one bounded pass, but it is not the
  current primary bottleneck. q300 BM25 source time is about `0.13 ms`, while
  the source still touches about `77%` of the 5k window and decodes many
  postings. The only useful next increment is certified block-max/WAND-style
  pruning before dense materialization. If it changes exact BM25 semantics, it
  stays diagnostic-only.
- Source-union candidate/rerank work is already compact. q300 rerank is about
  `345` rows. Fixed `top256` / `top512` source shrinking must not become a
  default policy unless a certified fallback preserves q100/q300 exact set
  parity.
- The largest remaining product gains are likely engineering gains rather than
  new ranking algorithms: native build flow, generation metadata, inspect,
  rebuild/compact lifecycle, prewarm/cache behavior, cold/hot query telemetry,
  and repeatable benchmark harnesses.

Tasks:

1. Document:
   - supported field types;
   - vector dimensions/metric;
   - consistency semantics;
   - query API;
   - explain output;
   - limitations.
2. Keep research documents linked from an analysis/research section, not from
   the quick start.
3. Run gates:
   - q100 source-union parity;
   - q300 source-union parity;
   - storage safety;
   - BM25 main 10-run regression;
   - small local user-table smoke.
4. Mark BM25v as experimental until a production workload validates it.

Acceptance:

- No public docs point users to research-only knobs.
- A new user can build one BM25v index and run one weighted query.
- Existing psql_bm25s BM25 paths remain stable.

## Stop Conditions

Stop and reassess if any of these happen:

- Source-Union wrapper cannot maintain q100/q300 parity.
- BM25 main regression shows a repeatable slowdown.
- Certified vector acceleration requires approximate scoring truth.
- External VectorChord/RabitQ optimization cannot recover exact Source-Union
  output through fallback. The BM25v-owned `BM25VP2` path is exempt from this
  stop condition only while it preserves exact fallback and q100/q300 parity.
- `BM25VR2` pruning changes exact BM25 semantics.
- Storage cleanup can remove a generation visible to a running scan.

## Final Bounded Performance Squeeze

Status: complete for the current checkpoint.

The final bounded performance pass is recorded in
[BM25v Final Performance Squeeze Report](BM25v_Final_Performance_Squeeze_Report.md).

Result:

- `BM25VP1` 256-level scalar-bound remains the certified fallback vector
  optimizer. q300 keeps exact coverage with about `601.22` full-vector
  candidates in the standalone prefix gate; 128-level scalar increases this to
  about `843.98`.
- The later RQ-affine pass is recorded in
  [BM25v RQ Vector Source Report](BM25v_RQ_Vector_Source_Report.md). It keeps
  q100/q300 prefix coverage at `0` failures and reduces q300 full-vector
  candidates from `601.18` to `572.71` in Python diagnostics. `BM25VP2`
  RQ-affine is now integrated into the C diagnostic/default wrapper path, with
  full q100/q300 wrapper parity still pending after the local smoke.
- The active vector precision work is recorded in
  [BM25v Vector Precision Storage Plan](BM25v_Vector_Precision_Storage_Plan.md).
  `BM25VX1` records source/index precision and exact policy. `BM25VQ1`
  provides q4/q8 affine payloads for diagnostic vector-source gates. `BM25VP2`
  remains the product-active vector source until the BM25VQ1 q100/q300 matrix
  passes.
- `BM25VR2` block metadata is safe, but current diagnostic pruning is still
  after decode/materialization. It is a later C integration target, not a
  blocker for product/API work.
- Source-union rerank is already compact enough that fixed-window shrinking is
  not acceptable without certified fallback.
- Product-path engineering is now the highest-confidence next source of real
  improvement.

## Active Remaining Scope

The current active scope is now deliberately small:

1. Keep Source-Union V0 as the default executor.
2. Keep `psql_bm25s_bm25v_query(...)` and
   `psql_bm25s_bm25v_explain(...)` as the only product-shaped query
   entrypoints.
3. Keep `BM25VP1`, `BM25VR2`, and `BM25RW1` internal.
4. Use the helper-driven build/publish flow for V0 and document it clearly.
   AM-native heap `ambuild` is deferred, not part of the immediate gate.
5. Add or expose enough field/vector declaration metadata for inspect,
   explain, and build summaries.
6. Harden storage lifecycle: generation metadata, publish ordering,
   scan-pinning, cleanup/compact guards, failed-publish invisibility, and
   restart survival.
7. Run production-shaped smoke on Commons arXiv/PubMed larger windows,
   including cold/hot latency.
8. Keep only four bounded performance tracks open:
   `BM25VP1` exact-fallback vector optimization, `BM25VP2` RQ-affine vector
   source integration, `BM25VQ1` q4/q8 diagnostic precision gates, and
   `BM25VR2` decode-before-materialization pruning.

Everything else is cut, deferred, or diagnostic-only as recorded in
[BM25v Productization Scope Cutline](BM25v_Productization_Scope_Cutline.md).

Validation rule:

- local table-builder smoke after lifecycle/API changes;
- storage safety smokes after generation-layout or publish changes;
- q100 wrapper parity before q300 when query execution changes;
- q300 parity on a development machine must run one dataset at a time through
  `scripts/run_bm25v_q300_safe.sh`; do not restart multi-shard tmux runs on
  an interactive workstation;
- BM25 main 10-run regression after any C/SQL/AM change.

Do not restart broad Deep Fusion, frontier, fixed-window scheduler, or ANN
promotion work in this phase.
