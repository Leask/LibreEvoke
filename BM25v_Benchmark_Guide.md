# BM25v Benchmark And Oracle Guide

Status: working benchmark design

Branch: `bm25v`

Phase 0 smoke report:
[docs/performance/reports/bm25v-oracle-harness.md](docs/performance/reports/bm25v-oracle-harness.md)

Phase 0 PostgreSQL comparison report:
[docs/performance/reports/bm25v-postgres-comparison.md](docs/performance/reports/bm25v-postgres-comparison.md)

Phase 0 branch-versus-main report:
[docs/performance/reports/bm25v-main-comparison.md](docs/performance/reports/bm25v-main-comparison.md)

PostgreSQL-facing prototype plan:
[BM25v_PostgreSQL_Prototype.md](docs/research/bm25v/BM25v_PostgreSQL_Prototype.md)

PostgreSQL storage plan:
[BM25v_PostgreSQL_Storage.md](docs/research/bm25v/BM25v_PostgreSQL_Storage.md)

Index-relation storage design:
[BM25v_Index_Relation_Storage.md](BM25v_Index_Relation_Storage.md)

## Purpose

BM25v should not move into implementation until the benchmark and oracle layer
can answer three questions:

1. Is the result correct for the declared mode?
2. Is it faster than the current PostgreSQL hybrid path?
3. Is it operationally better under realistic database constraints?

The benchmark must therefore measure both vector-database style recall and
database-extension constraints:

- exact top-k correctness;
- ANN recall;
- BM25 ranking quality;
- hybrid fused-ranking quality;
- QPS and latency distribution;
- build time;
- insert/update cost;
- index size;
- memory and cache behavior;
- filter interaction;
- maintenance convergence.

## Lessons From VectorChord And ANN Benchmarks

### Dataset Strategy

BM25v should not rely only on our own arXiv, PubMed, and policy corpora during
development. Those corpora are essential for product fit, but they are not
enough for external comparability or for separating vector-index behavior from
hybrid-ranking behavior.

Use two benchmark families:

1. Standard datasets for reproducible engineering comparison.
2. Product datasets for operational realism.

The standard family should include:

- vector-only ANN datasets for dense-index behavior:
  - GIST1M for local medium-scale 960-dimensional vector testing;
  - LAION 5M / 100M / 400M for CLIP-style, production-scale vector testing;
  - DEEP-1B from BIGANN for billion-scale vector-index validation when the
    algorithm is mature enough;
- hybrid IR datasets for BM25/vector/rerank behavior:
  - BEIR FiQA, Quora, SCIDOCS, and SciFact as the first local hybrid set;
  - Snowflake Arctic Embed v2.0 dense embeddings for the primary Commons-shaped
    path: embed documents without a prefix, embed queries with the Snowflake
    retrieval prompt (`query: ` in the TEI/raw-transformers path), truncate to
    256 dimensions, then renormalize before the VectorChord `rabitq8(256)`
    shape;
  - BGE-M3 dense embeddings as a sensitivity control, using the same
    256-dimensional shape when compared with Snowflake;
  - NDCG@10, recall@k, latency, build time, and index size as the minimum
    reported metrics.

Current implementation status:

- prepared JSONL fixture mode is now implemented for the BM25v benchmark
  scripts;
- `scripts/prepare_bm25v_standard_datasets.py` can materialize qrels-aware
  BEIR+Snowflake 256 fixtures locally. On Apple Silicon, use
  `--embedding-device mps`, or leave
  the default `auto`, to run SentenceTransformers through PyTorch MPS instead
  of CPU. For larger local fixture preparation, `--max-text-chars` can cap
  long BEIR texts before embedding so a few very long rows do not dominate MPS
  batch latency;
- the same preparation script still supports BGE-M3 fixture profiles for
  embedding-model sensitivity checks;
- `scripts/benchmark_bm25v_embedding_sensitivity.py` compares Snowflake 256
  against BGE-M3 256 on the same qrels-aware fixtures, and can add a
  `rabitq8(256)` full-scan quantization guard with `--include-rabitq8`;
- `scripts/benchmark_bm25v_rabitq8_ann.py` measures the actual
  `rabitq8(256)` + `vchordrq` ANN candidate path against the quantized
  full-scan oracle, so we can separate embedding quality, quantization quality,
  and ANN candidate-window loss;
- the same preparation script can now materialize vector-only fixtures from
  BigANN-style binary sources (`.fbin`, `.u8bin`, `.i8bin`) and optional
  HDF5 inputs;
- the first runnable standard hybrid baseline is
  `beir-scifact-snowflake-256`;
- a second standard hybrid baseline, `beir-fiqa-bge-m3`, is now measured on
  the same 500-document / 25-query local slice;
- a third standard hybrid baseline, `beir-quora-bge-m3`, is now measured on
  the same slice and shows the same dense-engine parity with harder
  fixed-window quality than `SciFact`;
- the fourth standard hybrid baseline, `beir-scidocs-bge-m3`, is now measured
  and behaves closer to `SciFact`, showing that candidate-window quality is
  corpus-dependent;
- explicit `vector_metric` support now exists in the oracle, PostgreSQL
  runner, fixture metadata, and branch-vs-main harness;
- the first real-source vector-only baseline, a GIST1M 5k-row HDF5 slice, is
  now measured locally;
- a second GIST1M 20k-row HDF5 slice is also measured locally, still showing
  dense-engine parity at this scale;
- an exploratory GIST1M 50k-row HDF5 slice is measured with summary output,
  still showing dense-engine parity while making fixture-load overhead more
  visible;
- a GIST1M 100k-row HDF5 slice is measured with summary output and skipped
  Python candidate-window timing; query quality stays exact, but JSONL fixture
  loading is now a dominant harness cost;
- the PostgreSQL runner now defaults to COPY-based fixture loading, which
  reduced GIST1M 5k fixture load time by about 38% in the first local A/B
  check;
- direct HDF5/BigANN vector-source input is now implemented for vector-only
  baselines, so larger GIST/LAION/DEEP slices no longer need to materialize
  JSONL first;
- the first GIST1M 50k direct-source check loads in about 75 seconds with
  exact quality, down from roughly two minutes in the earlier JSONL +
  `executemany` path;
- the matching GIST1M 100k direct-source check loads in about 150 seconds,
  down from about 242-248 seconds in the earlier JSONL fixture baseline;
- the Phase 1 exact internal-fusion prototype is now implemented in the oracle
  harness; the first FiQA run is exact but slower than the materializing oracle
  because current minmax fusion requires two passes;
- the buffered exact internal-fusion variant keeps minmax exact quality while
  returning to roughly materializing-oracle latency by storing raw scores before
  heap selection; this is the preferred V1 C-shape candidate;
- the buffered executor now reports a C-shaped workspace estimate
  (`raw_buffer_bytes`, `topk_heap_bytes`, and `estimated_workspace_bytes`) so
  Phase 1 can judge exact minmax memory cost before exposing a SQL or index API;
- the oracle runner can also apply an advisory buffered workspace budget and
  report per-query overflow, which is the intended guardrail before a C
  executor grows private memory under large filtered candidate sets;
- the first Phase 2 oracle-guided adaptive-window prototype is implemented; it
  expands fixed BM25/vector candidate windows until the exact oracle top-k is
  recovered or a configured maximum is reached, giving a measurable target for
  future internal frontier expansion;
- a stable-top-k adaptive-window prototype is also implemented; it stops when
  repeated window expansion leaves the returned top-k unchanged, so the harness
  can measure a production-like non-certified signal against the exact oracle;
- a source-frontier-bound adaptive-window prototype is implemented; it stops
  only when the next unseen BM25/vector source scores produce a fused upper
  bound below the current top-k threshold, giving the first certified stopping
  shape in the harness; the prototype now uses reusable per-query frontier
  state instead of rebuilding source rankings on every expansion;
- adaptive executor payloads now include certification counters, including
  `certification_failure_count`, and the smoke tests verify that certified
  source-frontier-bound results do not miss the exact oracle across multiple
  deterministic seeds;
- a 2k-doc Phase 2 completion check compares buffered exact fusion with the
  certified source-frontier-bound executor; the certified path preserves exact
  quality while scoring materially fewer candidates on the synthetic fixture;
- the first Phase 3 block-bound executor prototype is implemented; it uses
  fixed-size filtered-row blocks with conservative fused upper bounds, stops
  only on strict below-threshold certificates, and reports skipped/scored block
  counts plus certification failures;
- block-bound certification has been validated on the synthetic 2k fixture,
  BEIR SciFact, FiQA, SCIDOCS, and Quora with BGE-M3 embeddings, and a GIST1M
  5k vector-only slice with zero certification failures in the recorded runs;
- a fixed-normalization block metadata executor is implemented; it validates a
  no-global-minmax certificate path and reports both fixed-contract quality and
  minmax-oracle quality so ranking drift is explicit;
- L2 vector metadata bound modes now include centroid/radius, AABB, pivot
  ranges, subvector balls, and per-block cells; all are safe in smoke runs, but
  coarse block metadata is too loose on GIST to replace the exact-scan oracle
  bound;
- `scripts/benchmark_bm25v_block_bound_matrix.py` now compares those block
  certificate modes on the same fixture. The current GIST1M 5k matrix confirms
  that exact per-block vector scanning can skip blocks, while all compact
  metadata summaries still scan every block on high-dimensional GIST vectors,
  even after explicit `l2-clustered` physical grouping probes;
- a scalar-quantized L2 vector-bound executor is implemented; it scans
  compressed vectors with reconstruction-error lower bounds, then exact-reranks
  only the rows needed for a certificate. The recorded GIST1M runs preserve
  exact vector top-k with zero certification failures while reducing
  full-vector reranks to about `13 / 5000` and `15.8 / 20000`;
- a no-sort quantized upper-gate executor is implemented; it exact-reranks
  slightly more rows than the sorted lower-bound prototype but maps better to a
  physical scan over packed quantized codes. The recorded GIST1M runs preserve
  exact vector top-k with zero certification failures while reranking about
  `19 / 5000` and `27.8 / 20000`;
- a packed-code quantized upper-gate executor is implemented; it scans byte
  codes plus scale metadata instead of reconstructed float tuples. It preserves
  the same candidate counts and certificates while reporting compressed-code
  scan bytes and full-vector rerank bytes for the native scan benchmark;
- a native packed-code scan microbenchmark is implemented; on the local Apple
  Silicon development host, the 20k x 960 two-pass scan reports about
  `32.89ms` scalar C and `6.01ms` NEON for `38.4MB` of compressed-code scan
  bytes, with about `27.8` exact-rerank candidates per query across all five
  loaded GIST1M queries from one serialized segment;
- the first Phase 4 generation executor is implemented; it models an immutable
  packed-code base generation plus an exact delta tail. On GIST1M 20k with
  128 delta records, it preserves exact vector top-k with zero certification
  failures while scanning about `38.15MB` of compressed base codes and
  reranking about `155.8` full vectors per query. The same run validates V1
  compaction/publish by rebuilding a clean 20k-row base generation in about
  `6.72s` in the Python oracle;
- the first C-level storage contract is implemented; the harness serializes a
  compacted generation into a fixed-header binary segment and a native scanner
  reads it back. On GIST1M 20k, the segment is about `19.45MB`, Python and C
  candidate counts match exactly across all five loaded queries, and NEON
  scans `38.4MB/query` in about `6.01ms`;
- the segment header/layout writer and validator are now extracted into
  `scripts/bm25v_segment_format.py`, with focused roundtrip and
  non-canonical-layout rejection tests, so the storage contract is no longer
  coupled to the benchmark runner;
- the segment benchmark can now preserve the generated `.bm25vseg` file, and
  `scripts/inspect_bm25v_segment.py` can inspect the same strict header/layout
  contract without rerunning the benchmark;
- a crash-atomic generation store model is implemented in
  `scripts/bm25v_generation_store.py`; focused tests prove that crashes before
  manifest replacement recover to the old active generation and remove
  uncommitted segment files;
- `scripts/benchmark_bm25v_generation_store.py` records the same publish and
  crash-recovery scenarios as a diagnostics artifact; the current run reports
  `success=true` for normal replacement and all three simulated crash points;
- `scripts/test_bm25v_postgres_diagnostic.py` validates the first
  PostgreSQL-facing diagnostic SQL surface over both an external `.bm25vseg`
  file and a `bytea` segment stored in a temporary generation table; it creates
  an isolated local database, installs the extension, and checks
  inspect/query/explain output against a Python reader over the same segment;
- `scripts/test_bm25v_postgres_generation_mvcc.py` validates the
  persistent-table generation publish model in an isolated local database:
  uncommitted replacement stays invisible, repeatable-read readers keep the
  old active generation, committed readers see the new generation, and
  rollback or connection-drop publish attempts preserve the previous active
  generation;
- `scripts/test_bm25v_postgres_generation_crash.py` validates the same
  generation publish model in a temporary PostgreSQL cluster across immediate
  postmaster stop/restart: committed generations survive, and an in-flight
  replacement rolls back to the previous active generation;
- `scripts/test_bm25v_postgres_index_relation.py` validates the first
  PostgreSQL index-relation storage shell: `CREATE INDEX ... USING bm25v`,
  generation publish into index pages, query parity with the `bytea` scanner,
  rollback, commit, connection-drop rollback, explicit compaction rollback,
  committed compaction page reclamation, and VACUUM safety;
- `scripts/test_bm25v_postgres_index_relation_crash.py` validates the same
  index-relation generation storage across immediate postmaster stop/restart:
  committed generation directories survive and in-flight active directories
  fall back to the previous committed generation after recovery; the same test
  also verifies a committed compaction survives immediate restart;
- canonical V1 segments now carry optional block metadata after the packed
  codes. The index-relation scanner uses this metadata for conservative block
  skipping and explain output reports `blocks_total`, `blocks_scanned`,
  `blocks_skipped`, and `block_size`. File and `bytea` scans intentionally
  stay full-segment diagnostic oracles;
- `scripts/test_bm25v_postgres_index_relation.py` now includes a deterministic
  two-block pruning fixture: the index-relation query must match the `bytea`
  full scan, scan one block, and skip one block. The same smoke now publishes
  a deterministic `BM25VF1` shard-forest segment into `USING bm25v` and checks
  that `psql_bm25s_bm25v_index_layout_inspect()` sees the visible generation's
  shard count, base row coverage, raw layout metadata, and optional `BM25VL1`
  lexical-upper section counters. The index-relation query explain path must
  then report
  `page-range-shard-layout-block-metadata-scan`, two scanned shards, and a
  non-empty shard layout metadata payload. A second near/far shard fixture
  proves the selector path: it matches the `bytea` full scan while scanning one
  shard and skipping one shard. The same near/far fixture now covers the first
  PostgreSQL fused-frontier diagnostic API:
  `psql_bm25s_bm25v_index_query_fused(...)` and
  `psql_bm25s_bm25v_index_query_fused_explain(...)`. The test supplies
  explicit `node_bm25_upper` and exact `row_scores`, proves exact top-k order,
  and requires fused-bound certification after opening only the near shard.
  It also publishes a `BM25VD1` metadata directory containing a `BM25VL1`
  lexical-upper section and a `BM25VS1` owned score table. The smoke verifies
  that `psql_bm25s_bm25v_index_query_fused_lexical(...)` derives the same
  certified top-k result from generation metadata and explicit field weights,
  and that `psql_bm25s_bm25v_index_query_fused_lexical_owned(...)` does the
  same without the SQL `row_scores[]` argument. The fixture also exercises
  `psql_bm25s_bm25v_index_query_fused_vector_owned(...)`, which computes row
  scores from the visible generation's stored quantized vector codes and uses
  the same certified frontier stop rule. This vector-owned path is exact
  relative to the stored quantized representation, not a full-vector rerank
  replacement. The same fixture now publishes a `BM25VR2` lexical row metadata
  section and exercises
  `psql_bm25s_bm25v_index_query_fused_lexical_row_owned(...)`, which computes
  row BM25 from generation-owned `(field, term)` postings and vector scores
  from stored quantized codes without SQL `row_scores[]` or query-specific
  `BM25VS1`. `BM25VR2` delta-varint encodes row ids but keeps row BM25
  contributions as `float4`, so the C path preserves exact ranking while
  reducing metadata bytes. Query setup keeps only the `BM25VR2` directory and
  labels in backend memory, merges duplicate query labels by summing field
  weights, then decodes only the selected posting lists into query-local score
  state. Bounded generations fold selected postings into a dense raw-BM25
  row-score cache for O(1) candidate lookup; larger generations keep the exact
  per-posting-list binary-search fallback;
- `scripts/test_bm25v_source_union_segment.py` is the segment-owned Python
  source-union oracle smoke. It writes `BM25VP1` PQ codebooks/codes and
  `BM25VR2` lexical row postings into a segment. It can also attach optional
  `BM25VV1` row-major `float4` vectors. The smoke decodes these sections and
  verifies that decoded PQ ADC order, decoded BM25 posting order, optional
  full-vector payload, and final source-union top-k match the in-memory
  benchmark sources;
- `scripts/test_bm25v_vector_pq_diag.py` is the C reader parity smoke for
  `BM25VP1`. It compiles `scripts/bm25v_vector_pq_diag.c`, runs it against the
  same segment-owned metadata, and asserts that C PQ ADC top-k rows, doc ids,
  and distances match the Python ADC oracle;
- `scripts/benchmark_bm25v_vector_pq_diag.py` is the JSON-producing C/Python
  parity contract. The current artifact is
  `docs/performance/data/diagnostics/bm25v-vector-pq-c-diag-current.json`;
- `scripts/benchmark_bm25v_rq_vector_source.py` is the VectorChord/RabitQ-
  inspired internal vector-source bound gate. It compares the current
  scalar-global prefix bound with per-row RQ-affine byte codes and writes
  q100/q300 artifacts such as
  `docs/performance/data/diagnostics/bm25v-rq-vector-source-q300-current.json`;
- The product-shaped source-union builder now emits the corresponding
  generation-owned `BM25VP2` section, and
  `source_aware_verify_rq_affine` is the C diagnostic/default wrapper
  scheduler. The full q100/q300 parity matrix should be rerun after vector
  source changes; small C/Python smoke is sufficient while iterating locally;
- `scripts/test_bm25v_lexical_row_diag.py` is the C reader parity smoke for
  `BM25VR2`. It compiles `scripts/bm25v_lexical_row_diag.c`, runs it against
  segment-owned lexical metadata, and asserts that C BM25 candidate rows,
  doc ids, and scores match the Python decoded-posting oracle;
- `scripts/benchmark_bm25v_lexical_row_diag.py` is the JSON-producing
  C/Python parity contract for the lexical source. The current artifact is
  `docs/performance/data/diagnostics/bm25v-lexical-row-c-diag-current.json`;
- `scripts/test_bm25v_postgres_index_relation.py` now covers the first
  PostgreSQL source-union diagnostic API. The smoke publishes a generation
  with `BM25VP1` and `BM25VR2`, verifies
  `psql_bm25s_bm25v_index_query_source_union(...)` top-k rows, and checks that
  `_explain` reports stable axis-adaptive source expansion telemetry;
- `scripts/benchmark_bm25v_postgres_segment.py` can run the PostgreSQL
  source-union diagnostic with `--index-source-union-diagnostic`. This is an
  opt-in bridge benchmark: it attaches `BM25VP1` vector PQ metadata and
  `BM25VR2` lexical row metadata, runs
  `psql_bm25s_bm25v_index_query_source_union(...)`, and records source counts,
  final multipliers, exact rerank work, phase timing, and whether the
  diagnostic top-k matched the exact fused oracle. With shard/hIVF metadata,
  the vector source uses a bounded nearest-range shortlist before PQ ADC; the
  no-metadata fallback remains a full PQ scan. For hybrid queries, source-union
  passes `field:term` labels into shard loading so vector shortlist ordering
  can prefer lexically matched shards. The lexical source records touched rows
  while building dense `BM25VR2` scores, so source-order generation does not
  scan untouched dense rows. Source-union final rerank intentionally skips
  full dense vector score precompute and scores only the final candidate union,
  so large generations do not pay an O(total rows) setup cost before adaptive
  source expansion. Exactness is still enforced by
  `scripts/benchmark_bm25v_source_union_contract.py`; this PostgreSQL benchmark
  is used to track SQL/C bridge cost and telemetry. The source-union explain
  output includes shortlist counters such as vector scanned rows, vector scan
  ranges, label-matched vector ranges, and BM25 touched rows so scheduler
  changes can be evaluated without guessing. Add
  `--index-source-union-full-vector-rerank` when the benchmark must store
  `BM25VV1` and compare C scoring against original fixture vectors instead of
  generation-owned quantized vector codes. This option is intentionally not the
  default because it stores `dimensions * 4` extra bytes per row;
- `scripts/benchmark_bm25v_postgres_segment.py` can now run the same
  index-relation fused-frontier diagnostic with `--index-fused-diagnostic`.
  This flag does not change the default L2 benchmark path. It derives exact
  fixed-normalized row scores and per-node BM25 upper bounds from the fixture,
  attaches `BM25VL1` lexical-upper metadata and, for the selected diagnostic
  query, a `BM25VS1` owned score table when shard-forest metadata is generated.
  It also attaches query-independent `BM25VR2` lexical row metadata. The
  benchmark verifies that the PostgreSQL `USING bm25v` generation returns the
  exact top-k row-score oracle for explicit fused, lexical fused, and
  owned-score fused paths, and records the lexical-row-owned diagnostic beside
  them. The default L2 guard remains unchanged and continues to verify that the
  ordinary vector path is not affected by fused diagnostic work;
- the current 500-doc SciFact+BGE-M3 diagnostic bridge keeps the default L2
  guard unchanged while exercising the dense row-score path. A 10-repeat run
  recorded `lexical_row_metadata_bytes=946766`,
  `lexical_upper_metadata_bytes=1043694`, certified exact lexical-row-owned
  top-k, and about `3.23ms` mean lexical-row-owned fused time with the default
  index-relation L2 guard around `2.65ms`. A medium-plus 5k run recorded
  `lexical_row_metadata_bytes=5470525`,
  `lexical_upper_metadata_bytes=7703620`, certified exact lexical-row-owned
  top-k, and about `9.59ms` mean lexical-row-owned fused time. The 5k layout
  scanned all `256` shards, so the next measured bottleneck is selector,
  frontier, vector payload, and label/directory shape rather than row-score
  materialization itself;
- benchmark JSON now records timing arrays plus per-path timing summaries with
  mean, median, trimmed mean, min, max, and repeat count. Mean remains for
  backward compatibility, but median and trimmed mean should be preferred when
  the development machine is under visible load;
- `scripts/benchmark_bm25v_hivf_hybrid.py` now reports the storage footprint of
  exact per-node lexical upper metadata. The current
  `bm25v-hivf-hybrid-scifact-bge-m3-500-lexical-upper-metadata-current.json`
  artifact shows that full exact node term-upper maps are a useful oracle but
  not a final storage choice: `65,189` entries across `104` nodes, roughly
  `522KB` excluding the shared vocabulary dictionary;
- the same hybrid harness records top-N plus residual compression probes in
  `bm25v-hivf-hybrid-scifact-bge-m3-500-lexical-upper-topn-current.json`.
  On the 500-doc fixture, `top4` compresses to about `8KB` and `top64` to about
  `90KB`, but the residual upper is too loose for a strong scheduler: `top64`
  still reports about `12.7x` mean ratio when exact upper is positive and p95
  additive slack around `88.5`;
- `bm25v-hivf-hybrid-scifact-bge-m3-500-family-upper-current.json` records the
  first term-family upper probe over 10 SciFact queries. Pure family buckets
  are compact but too loose (`128` buckets: about `131KB`, `63.7x` mean
  positive-bound ratio). Storing all seen workload query terms exactly and
  hashing the rest into family buckets is tight for those seen terms (`1.0x`),
  but a half-workload holdout still shows large slack (`128` buckets: about
  `143KB`, `31.3x`). This keeps workload-aware exact dictionaries viable, but
  rules out plain family buckets as the primary scheduler signal;
- `bm25v-postgres-segment-scifact-bge-m3-500-workload-upper-current.json`
  moves the lexical-upper compression comparison into the PostgreSQL
  index-relation fused diagnostic. The benchmark accepts
  `--index-fused-upper-mode=row-exact|term-exact|topn-residual|family|workload-exact-family|half-workload-exact-family`.
  All modes preserve exact fused top-10 and report zero bound violations on the
  500-doc SciFact fixture. `workload-exact-family` is the strongest storage
  signal: it keeps the same `444 / 500` row-score lookups as full `term-exact`
  while reducing compact upper metadata from about `522KB` to `149KB`. Plain
  `family`, `topn-residual`, and the half-workload holdout remain safe but too
  loose on this query, scoring almost all rows;
- `bm25v-strategy-matrix-scifact-bge-m3-500-current.json` runs the broader
  research matrix over lexical upper models, source scheduler modes, and
  field/term layouts. On the 500-doc / 10-query SciFact+BGE-M3 fixture,
  `term-centric-exact` matches `node-exact` pruning (`431.8 / 500` mean scored
  docs) while reporting about `4.5KB` average query-time upper-posting access.
  `topn-residual` and plain `family` remain too loose (`499.5` and `498.9`
  scored docs). The source scheduler result keeps `fused_upper` as the default:
  `lexical_first` scores `442.8` docs and `vector_first` scores `464.7`. The
  layout sweep keeps field/term-aware layouts ahead of vector-only layout:
  vector-only scores `498.8` docs, while adaptive field/term-family scores
  `431.8`;
- `scripts/benchmark_bm25v_postgres_segment.py` records the same external
  `bytea`, and index-relation segment paths as repeatable JSON artifacts. The
  current synthetic 4096-row, 64-dim V1 run reports `success=true`: Python,
  native C, SQL file, SQL `bytea`, and SQL index-relation paths all return
  `25` candidates; SQL file averages about `0.70ms`, SQL `bytea` about
  `0.65ms`, SQL index-relation about `0.56ms`, native scalar about `0.26ms`,
  and native NEON about `0.13ms`. The synthetic distribution does not skip
  blocks, which is expected; it is a regression guardrail, not a pruning-win
  claim. The current GIST1M fixture-backed
  5000-row, 960-dim run also reports `success=true`: all paths return `13`
  candidates; SQL file averages about `11.73ms`, SQL `bytea` about `10.77ms`,
  SQL index-relation about `10.64ms`, native scalar about `8.40ms`, and native
  NEON about `1.47ms`. The index-relation scan reports 20/20 blocks scanned
  and zero blocks skipped on the sequential GIST slice, which is the expected
  negative control for the current unclustered physical layout. Passing
  `--shard-forest-metadata` keeps the benchmark's query contract unchanged but
  also attaches deterministic shard-forest metadata and records file, `bytea`,
  and index-relation `layout_inspect` rows in the JSON artifact. The default
  `diagnostic-halves` source is a deterministic smoke layout; the
  `vector-hivf` source builds query-independent top-level vector shards, stores
  records in shard/leaf order, and embeds per-shard hIVF metadata. The benchmark
  now records selector-quality counters so every run can compare file, `bytea`,
  and index-relation compressed bytes plus shard/block skip telemetry. On the
  current 500-row GIST1M fixture smoke, the index-relation path reports
  `shards_total=2`, `shards_scanned=2`, `shard_layout_metadata_bytes=104`,
  and `success=true`. On the current 512-row clustered synthetic
  `vector-hivf` selector smoke, the same benchmark reports `success=true`,
  `shards_scanned=1`, `shards_skipped=1`, `blocks_scanned=1`,
  `blocks_skipped=1`, and compressed bytes scanned drop from `16384` in the
  file/`bytea` full scans to `8192` in the index-relation path;
- real-fixture `vector-hivf` selector quality is now measured rather than
  assumed. On GIST1M 5k with `32x1x1` top-level shards and `4x2x32` per-shard
  hIVF, parity holds and the index-relation path skips `14 / 32` shards; after
  per-shard leaf-range traversal, compressed bytes drop from full-scan
  `9600000` to `9480000` (`1.25%` saved). On SciFact+BGE-M3 5k with the same
  selector shape, parity also holds, but the pure vector selector saves only
  about `1.1%`. The result is a useful engineering constraint: vector-only
  shard selection is exact-safe and measurable, but it is not strong enough for
  RAG-style fused top-k without field/term-aware physical layout or a stronger
  hybrid source scheduler;
- the PostgreSQL segment benchmark now also accepts
  `--shard-forest-source field-term-family-hivf`. This source translates the
  adaptive field/term-family oracle layout into the immutable `BM25VF1`
  index-relation path: documents are assigned to static field/term-family
  shards, each shard owns leaf-contiguous hIVF metadata, and file/`bytea` scans
  remain full-scan diagnostic oracles. The index-relation executor must use a
  quantization-error-aware lower-bound margin when it skips shards or leaves;
  otherwise it can miss legal candidates that pass the packed-code
  `approx - error <= gate` test. The current 500-row SciFact+BGE-M3 smoke
  reports `success=true`, file/`bytea`/index result parity,
  `shards_total=64`, `shards_scanned=38`, `shards_skipped=26`, and about
  `5.9%` compressed-byte savings. The current 5k SciFact+BGE-M3 run also keeps
  exact parity. With workload-aware query-label routing and the index-relation
  label scheduler enabled, it keeps all `10` available query labels explicit,
  routes `317` documents through capped query-label shards, scans `255 / 256`
  shards, and saves about `1.06%` compressed bytes. This is useful diagnostic
  evidence, not a production pruning win: lexical labels currently affect
  shard order and layout only, while the executor still certifies skips with a
  pure L2 bound;
- the qbox leaf-scheduler diagnostic is also now measured for the same 5k
  SciFact+BGE-M3 shape. With `--shard-hivf-qbox`, exact parity still holds,
  but `shards_skipped` remains `1 / 256`, compressed-byte savings remain about
  `1.06%`, and index-relation latency grows to about `20ms` because the qbox
  metadata increases the stored payload and adds per-leaf bound work. This
  marks qbox upper-pass scheduling as a negative result for this layout;
- `scripts/benchmark_bm25v_postgres_segment.py --dataset-mode clustered-synthetic`
  records a pruning-focused artifact in
  `docs/performance/data/diagnostics/bm25v-postgres-block-pruning-current.json`.
  The current 4096-row, 64-dim run reports `success=true`: file and `bytea`
  remain full-segment scans over `524288` compressed bytes, while the
  index-relation path scans one block, skips fifteen blocks, scans `32768`
  compressed bytes, and averages about `0.25ms`. This is a deliberately
  clustered positive-control benchmark; it proves the pruning machinery and
  telemetry, not real-world corpus skip rates;
- the first physical ordering probes for GIST1M are recorded in
  `docs/performance/data/diagnostics/bm25v-postgres-segment-gist1m-clustered-current.json`
  and
  `docs/performance/data/diagnostics/bm25v-postgres-segment-gist1m-clustered-block64-current.json`.
  Both keep exact parity, but both still skip zero blocks. The 64-record block
  run scans 79/79 blocks and grows segment metadata from about `4.91MB` to
  about `5.02MB`. This means simple L2-clustered ordering and smaller AABB
  blocks are not enough for high-dimensional GIST pruning; the next physical
  design needs stronger per-block certificates or a different partitioning
  primitive;
- the first block-bound certificate matrix is recorded in
  `docs/performance/data/diagnostics/bm25v-block-bound-matrix-gist1m-current.json`.
  On the same GIST1M 5000-row, 960-dimensional slice, every tested mode keeps
  recall `1.0000` with zero certification failures. The oracle-only
  `exact-scan` bound can skip about `88.9%`, `79.0%`, and `62.0%` of blocks
  for block sizes `64`, `128`, and `256`, but all compact metadata modes
  (`centroid/radius`, cells, AABB, pivot ranges, and subvector balls) skip
  `0%`. This confirms the useful work is in tighter codebook/partition
  certificates, not more coarse block summaries;
- the explicit `l2-clustered` matrix in
  `docs/performance/data/diagnostics/bm25v-block-bound-matrix-gist1m-clustered-current.json`
  reaches the same conclusion for block sizes `128` and `256`: every compact
  metadata bound remains exact and safe, but still skips `0%` of blocks;
- `scripts/benchmark_bm25v_ivf_gate.py` adds the first exact IVF/codebook cell
  gate prototype. On GIST1M 5k, nearest-cell assignment with 512 cells skips
  about `61.9%` of cells but still exact-scores about `90.9%` of documents;
  balanced assignment keeps cell sizes controlled but makes cell radii too
  loose, so it mostly destroys pruning. This validates the codebook direction
  but also shows that a single centroid/radius layer is not enough;
- `scripts/benchmark_bm25v_hivf_gate.py` adds a hierarchical IVF/codebook
  gate. The best current 32x3x8 GIST1M 5k run remains exact with zero
  certification failures and reduces exact-scored documents to about `77.5%`.
  This is better than a single codebook layer, but still not enough to replace
  compressed quantized scanning without residual/PQ-style bounds;
- `scripts/benchmark_bm25v_hivf_quantized_gate.py` combines hierarchical IVF
  scheduling with the scalar-quantized per-document gate. On the same GIST1M
  5k slice, the 32x3x8 run bounds about `77.5%` of documents with compressed
  codes and exact-reranks about `13 / 5000` full vectors with zero
  certification failures. This is the strongest current V1 physical direction:
  hIVF reduces compressed scan scope, and quantized bounds keep full-vector
  rerank tiny;
- `scripts/bm25v_segment_scan_bench.c` now supports an optional subset row-id
  file, and `scripts/benchmark_bm25v_hivf_native_subset.py` uses it to run the
  scalar-quantized native scanner only over the rows opened by hIVF. On GIST1M
  5k with 32x3x8 hIVF, the native subset scanner reads about `7.44MB/query`,
  returns `19` candidates, matches the Python subset-gate reference exactly,
  and runs the NEON path in about `1.45ms`;
- `scripts/benchmark_bm25v_hivf_native_segment.py` writes hIVF metadata into
  the binary segment and lets the C scanner perform hIVF traversal directly.
  The current path reuses executor workspace, avoids the duplicate upper pass
  after hIVF traversal, and can write leaf-contiguous segment records. On
  GIST1M 5k with 32x3x8 hIVF, the leaf-contiguous native segment path opens
  about `3894.2` rows/query, reads about `7.48MB/query`, returns `19`
  candidates, matches the Python hIVF upper-gate reference exactly, and runs
  the NEON path in about `2.54ms`. A tiled 20k scaling smoke keeps both
  candidate and opened-row deltas at `0`, with NEON at about `5.79ms`;
- `scripts/benchmark_bm25v_pq_gate.py` tests product-quantized exact bounds.
- `scripts/benchmark_bm25v_source_union_contract.py` fixes the current
  winning hybrid source-union contract: PQ ADC vector candidates,
  postings-backed BM25 candidates, cached axis-adaptive source growth, and
  exact fixed-score rerank. It emits both JSON and a Markdown report so the
  Python harness result can become the regression target for the PostgreSQL/C
  diagnostic bridge.
  The first GIST1M 5k run shows a useful negative result: PQ compresses the
  bound scan to `0.76MB`-`3.05MB` per query, but a safe per-subvector residual
  norm is too loose and still exact-reranks `4467`-`4849` full vectors. This
  should not replace scalar quantized bounds for exact V1 retrieval;
- a scalar-level sweep runner is implemented; on GIST1M 20k all tested levels
  kept zero certification failures, but 32/64/128 levels increased exact
  rerank work to about `2544.0`, `363.2`, and `69.4` rows compared with
  `27.8` for 256 levels. Because the V1 segment is byte-coded, lower levels do
  not reduce the current segment size, so 256-level scalar codes remain the
  first storage-prototype baseline;
- the first one-pass fixed-normalization variant recovers one-pass latency but
  drops FiQA recall to `0.824` against the minmax exact oracle, so it is an
  approximate experiment rather than the default exact contract;
- LAION 5M/100M/400M and DEEP-1B are no longer blocked on ingestion semantics;
  the remaining work is acquiring their public source files, reducing large
  fixture-load overhead, and running scale-budgeted local fixtures.

The product family should include:

- arXiv;
- PubMed;
- Policy CA;
- write-heavy maintenance and freshness scenarios.

The practical rule is:

- use standard datasets to decide whether the algorithm is objectively better;
- use product datasets to decide whether it is useful for our actual RAG
  workloads.

### VectorChord Measurement Pattern

VectorChord's public benchmark material focuses on:

- QPS at fixed recall targets;
- Recall@10 and Recall@100;
- index build time;
- insertion time;
- memory and disk behavior;
- cost per hosted vector;
- prewarm and recall-measurement tooling.

The most important operational feature is built-in recall evaluation:

```sql
SELECT vchordrq_evaluate_query_recall(query => $$
  SELECT ctid
  FROM items
  ORDER BY embedding <-> '[3,1,2]'
  LIMIT 10
$$);
```

The function compares approximate query output with a more accurate reference
using `ctid`. It can also use an exact table scan when requested. VectorChord
also has query sampling so production-like queries can be recorded and replayed
for recall measurement.

BM25v should absorb this pattern:

- search APIs must be evaluable through stable row identifiers;
- representative queries should be sampled or stored as fixtures;
- recall measurement should be a first-class tool, not an ad-hoc notebook;
- exact table-scan or brute-force oracle must be available for smaller slices;
- accurate-but-expensive reference mode is acceptable for benchmark runs.

### ANN-Benchmarks Pattern

ANN-Benchmarks uses pre-split datasets with test queries and ground-truth
top-100 neighbors. It reports recall/performance tradeoffs and encourages
sweeping parameters, then comparing the precision-performance frontier.

BM25v should absorb:

- standard vector datasets where possible;
- explicit train/base/query/ground-truth separation;
- recall versus QPS curves, not single-point claims;
- parameter sweeps where only the intended knob changes;
- reproducible dataset preparation.

### Big ANN Pattern

Big ANN Benchmarks separates indexing and evaluation machines, uses held-out
queries, and reports recall versus throughput, power, and cost. It also handles
distance ties in ground truth.

BM25v should absorb:

- separate build/load/query phases;
- query sets that are not generated from the indexed rows at query time;
- tie-aware recall accounting for vector-only tests;
- hardware profile in every result file.

### Filtered ANN Pattern

Filtered vector benchmarks, such as the Qdrant benchmark datasets, include
vectors, payloads, test queries, filtering conditions, closest ids, and closest
scores. This matters for BM25v because real RAG queries usually combine vector
and lexical ranking with SQL filters.

BM25v should absorb:

- metadata filters as first-class benchmark dimensions;
- range filters for dates;
- categorical filters;
- selective and non-selective filters;
- correctness measured after filtering, not before filtering.

## Benchmark Tiers

### Production Data Handling

Production or staging PostgreSQL hosts, such as `elm`, are source-only inputs
for BM25v development benchmarks. Do not run BM25v benchmark databases, index
build experiments, VectorChord/pgvector comparisons, or candidate-window
sweeps directly on those hosts.

The intended workflow is:

1. Export a bounded slice from the remote database with a read-only
   `COPY (SELECT ...)` query.
2. Copy the slice to the local Mac.
3. Load it into a local source database.
4. Run all BM25v oracle, PostgreSQL, VectorChord, and pgvector experiments
   against local isolated benchmark databases.

If the remote source tables are under DDL or large maintenance, wait for that
work to finish before exporting the slice. The benchmark should not compete
with production maintenance.

### Tier 0: Deterministic Regression

Purpose: fast correctness checks in CI.

Shape:

- 100 to 10,000 rows;
- deterministic text tokens;
- deterministic vectors;
- deterministic filters;
- exact expected top-k results checked into regression files.

Required checks:

- exact BM25 top-k;
- exact vector top-k;
- exact fused top-k;
- tie handling;
- deleted rows;
- updated rows;
- stale generation behavior;
- score-component output.

### Tier 1: Local Medium Engineering Harness

Purpose: daily development benchmark.

Shape:

- 50,000 to 500,000 rows;
- enough queries to reduce noise;
- can run on the local Mac without tying up the machine for hours.

Candidate datasets:

- prepared qrels-aware BEIR+Snowflake 256 fixtures, starting with `scifact`,
  then `fiqa`, `scidocs`, and `quora`;
- matching BEIR+BGE-M3 256 fixtures as embedding-model sensitivity controls;
- SQL slices from arXiv/PubMed/policy tables when local embeddings are
  available, but only after the standard baselines are stable.

Required checks:

- p50/p95/p99 latency;
- QPS;
- build time;
- index size;
- exact fused oracle for every query or for a representative query subset;
- repeated-run average, preferably 10 runs for noisy paths;
- comparison against `main`.
- for larger vector-only runs, use `--output-detail summary` so benchmark JSON
  keeps aggregate latency and quality without retaining per-query hit details.
- use `--skip-oracle-candidates` when the exact oracle is still needed for
  PostgreSQL quality checks but Python candidate-window timing is not the
  target measurement.
- PostgreSQL fixture loading defaults to `--load-method copy`; use
  `--load-method executemany` only when debugging loader-specific behavior or
  comparing against old measurements.
- for vector-only public datasets, prefer `--dataset-mode vector-source` when
  the source HDF5/BigANN file is available; use `fixture-jsonl` when a prepared
  portable fixture is more important than avoiding the intermediate file.

### Tier 2: Standard Vector Recall

Purpose: compare vector behavior against external vector-search norms.

Candidate datasets:

- SIFT1M;
- GIST1M;
- GloVe angular datasets;
- LAION 5M if available locally;
- Qdrant filtered ANN datasets for filter-aware tests.

Required checks:

- Recall@10;
- Recall@100;
- QPS at recall targets;
- build time;
- insertion throughput;
- index size;
- memory and cache behavior;
- exact-search or provided-ground-truth comparison.
- explicit metric declaration per dataset, at least `cosine`, `l2`, or `ip`.

### Tier 3: Real RAG Corpora

Purpose: validate the actual product direction.

Candidate datasets:

- local arXiv;
- local PubMed;
- policy/legal corpus;
- any corpus with title/body/abstract/introduction fields and embeddings.

Required checks:

- filtered queries, especially date ranges;
- field-aware BM25;
- vector-only;
- BM25-only;
- hybrid fused ranking;
- sampled production queries;
- query sampling/replay;
- maintenance debt and convergence under writes.

### Tier 4: Large Offline Scale

Purpose: validate claims only after the algorithm is stable.

Candidate datasets:

- LAION 5M;
- LAION 100M;
- Big ANN slices;
- PubMed/arXiv full production tables with embeddings.

Required checks:

- cold and warm query latency;
- prewarm cost;
- shared cache behavior;
- multi-connection memory;
- sustained write pressure;
- maintenance convergence;
- recall/QPS frontier.

## Oracle Design

### Row Identity

All oracle results must use a stable row identity.

For PostgreSQL integration tests:

- prefer primary key when available;
- include `ctid` only for index-scan comparison and VectorChord-style recall;
- never use `ctid` as the long-term benchmark identity across reloads.

For vector-only imported benchmark datasets:

- use dataset integer id;
- preserve source order;
- store ground-truth ids and distances when provided.

### Exact BM25 Oracle

The exact BM25 oracle should compute:

- tokenizer output;
- document frequency;
- document length;
- average document length;
- per-field BM25 score;
- final weighted BM25 score.

For current `psql_bm25s`, the oracle should match:

- `method = 'lucene'`;
- `idf_method = 'lucene'`;
- `k1 = 1.5`;
- `b = 0.75`;
- `delta = 0.5`;
- tokenizer configuration.

The oracle may initially reuse Python `bm25s` for external comparison, but the
BM25v oracle needs its own exact fused-score path so it can validate
PostgreSQL row ids, filters, and score components.

### Exact Vector Oracle

The exact vector oracle should compute a full scan over the benchmark slice:

- L2 distance;
- cosine distance or similarity;
- inner product when supported;
- deterministic tie ordering by distance then row id.

For large datasets, exact scan can be limited to sampled query sets or smaller
slices, but every approximate claim must identify the exact or high-accuracy
reference used.

### Exact Fused Oracle

The fused oracle is the main BM25v correctness target.

For each query, compute:

```text
candidate_rows =
    rows matching SQL filters and selected generation visibility

for each row:
    exact_bm25_component
    exact_vector_component
    normalized_bm25_component
    normalized_vector_component
    final_fused_score

return top-k by final_fused_score, row_id
```

This oracle is intentionally expensive. It is the reference for small and
medium benchmark tiers.

### Approximate And Certified Modes

Benchmark output must separate these contracts:

- exact: result equals the oracle top-k;
- certified: result equals the oracle top-k because safe bounds prove no
  unsearched row can enter top-k;
- approximate: result is compared by recall/NDCG/overlap but is allowed to
  miss oracle rows;
- stale: freshness is behind newest writes, but ranking is exact or certified
  within the selected generation.

Approximation and staleness must never be collapsed into one metric.

## Quality Metrics

### Vector Metrics

- Recall@K:

```text
|returned_ids ∩ exact_top_k_ids| / K
```

- Recall@10 and Recall@100 are mandatory for vector-compatible tests.
- Tie-aware success should be supported when ground truth includes distances.
- QPS should be reported at recall targets, not only at a chosen parameter
  setting.

### BM25 Metrics

- top-k overlap with exact BM25 oracle;
- NDCG@10 when qrels are available;
- query throughput at fixed `top_k`;
- score equality or bounded score error for exact paths.

### Hybrid Metrics

- exact top-k overlap with fused oracle;
- NDCG@10 using exact fused scores as gain when qrels are unavailable;
- NDCG@10 using qrels when available;
- rank displacement;
- boundary miss count:

```text
oracle rows with score >= returned kth score but absent from result
```

- false prune count for certified mode, which must be zero.

### Operational Metrics

- build time;
- index size;
- insertion throughput;
- update throughput;
- maintenance debt;
- maintenance convergence time;
- p50/p95/p99 query latency;
- cold backend latency;
- warm backend latency;
- shared cache memory;
- backend-private memory;
- prewarm time;
- query sampling overhead.

## Baselines

BM25v must compare against these baselines before any implementation claim:

- current `psql_bm25s` BM25 query path;
- current field-aware BM25 path;
- current C-backed hybrid fusion helper;
- SQL-side candidate-window hybrid path;
- VectorChord or `pgvector` vector-only path when available;
- VectorChord-style hybrid SQL when available;
- exact brute-force fused oracle.

The benchmark must keep the existing `psql_bm25s` performance matrix intact.
BM25v work cannot regress the main BM25 path.

## Output Schema

Every benchmark result should be JSON and include at least:

```json
{
  "run_id": "...",
  "git_commit": "...",
  "branch": "bm25v",
  "started_at": "...",
  "host": "...",
  "postgres_version": "...",
  "dataset": {
    "name": "...",
    "documents": 0,
    "queries": 0,
    "vector_dim": 0,
    "has_filters": false,
    "has_qrels": false
  },
  "engine": {
    "name": "...",
    "version": "...",
    "parameters": {}
  },
  "build": {
    "build_ms": 0,
    "index_bytes": 0
  },
  "query": {
    "count": 0,
    "mean_ms": 0,
    "p50_ms": 0,
    "p95_ms": 0,
    "p99_ms": 0,
    "qps": 0
  },
  "quality": {
    "recall_at_10": null,
    "recall_at_100": null,
    "topk_overlap": null,
    "ndcg_at_10": null,
    "false_prune_count": null,
    "certification_rate": null
  },
  "executor": {
    "candidate_count": null,
    "frontier_expansions": null,
    "exact_rerank_count": null,
    "block_size": null,
    "block_vector_bound_mode": null,
    "blocks_total": null,
    "blocks_scored": null,
    "blocks_skipped": null,
    "mean_blocks_total": null,
    "mean_blocks_scored": null,
    "mean_blocks_skipped": null,
    "mean_filtered_documents": null,
    "buffered_records": null,
    "raw_buffer_bytes": null,
    "topk_heap_bytes": null,
    "estimated_workspace_bytes": null,
    "workspace_budget_bytes": null,
    "workspace_budget_exceeded": null,
    "workspace_budget_exceeded_count": null,
    "mean_initial_candidate_k": null,
    "mean_final_candidate_k": null,
    "max_final_candidate_k": null,
    "mean_expansions": null,
    "max_expansions": null,
    "oracle_recovered_count": null,
    "stable_topk_count": null,
    "frontier_bound_certified_count": null,
    "block_bound_certified_count": null,
    "max_candidate_k_count": null,
    "certified_count": null,
    "certification_failure_count": null,
    "certification_rate": null
  },
  "maintenance": {
    "consistency": "...",
    "pending_writes": null,
    "pending_deletes": null,
    "convergence_ms": null
  },
  "memory": {
    "shared_bytes": null,
    "private_bytes": null,
    "prewarm_ms": null
  }
}
```

This extends the existing `docs/performance` result style instead of replacing
it.

## First Implementation Step

The first code step should be a benchmark/oracle harness, not BM25v indexing.

Recommended deliverables:

1. `scripts/benchmark_bm25v_oracle.py` (implemented)
2. `scripts/benchmark_bm25v_postgres.py` (implemented)
3. deterministic Tier 0 fixture (implemented)
4. Tier 1 BEIR-based local benchmark with prepared BGE-M3 fixtures
   (implemented)
5. exact fused oracle implementation (implemented)
6. JSON output compatible with this guide (implemented)
7. PostgreSQL comparison runner for current branch behavior (implemented)
8. comparison runner for current branch versus `main` (implemented)
9. exact pgvector dense-vector control source (implemented)
10. optional VectorChord-backed dense-vector candidate source (implemented,
    locally measured with `vchord 1.1.1`)
11. SQL-slice source loader for database-backed fixtures (implemented)
12. standard fixture preparation script for BEIR+BGE-M3 (implemented)
13. profile registry and source-format preparation path for GIST/LAION/DEEP
    vector baselines (implemented)
14. direct HDF5/BigANN vector-source runner mode for vector-only baselines
    (implemented)
15. Phase 1 exact internal-fusion prototype in the oracle harness
    (implemented)
16. Phase 2 adaptive, stable-adaptive, and source-frontier-bound prototypes
    (implemented)
17. Phase 3 block-bound certified executor prototype (implemented)
18. Phase 3 fixed-normalization block metadata executor prototype
    (implemented)
19. Phase 3 scalar-quantized vector-bound executor prototype (implemented)
20. Phase 3 quantized upper-gate executor prototype (implemented)
21. Phase 3 packed quantized upper-gate executor prototype (implemented)
22. Phase 3 native packed-code scan microbenchmark (implemented)
23. Phase 4 immutable base generation plus exact delta tail prototype
    (implemented)
24. V1 binary generation segment writer and native file-backed scanner
    (implemented)
25. reusable V1 segment header/layout module and validation test
    (implemented)
26. V1 segment file preservation and inspector CLI
    (implemented)
27. crash-atomic generation publish and recovery harness
    (implemented)
28. scalar-level storage tradeoff sweep for the V1 segment contract
    (implemented)
29. PostgreSQL external-file and `bytea` diagnostic SQL parity smoke plus
    synthetic and GIST1M fixture-backed benchmarks (implemented)
30. PostgreSQL persistent-table generation MVCC publish smoke (implemented)
31. PostgreSQL temporary-cluster generation crash/restart smoke (implemented)
32. index-relation storage design and first physical AM slice (implemented)
33. documentation under `docs/performance` once the first real results exist
    (implemented)
34. PostgreSQL index-relation publish/query/compact/crash smoke and benchmark
    path (implemented)
35. V1 segment block metadata plus index-relation certified block-pruning
    smoke (implemented)
36. Clustered synthetic pruning benchmark and block-pruning JSON telemetry
    (implemented)
37. GIST1M sequential and L2-clustered physical-ordering probes
    (implemented)
38. hIVF metadata in the V1 binary segment plus native hIVF traversal scanner
    (implemented)
39. shard-forest layout metadata diagnostics through file, `bytea`, and
    `USING bm25v` index-relation benchmark paths (implemented)
40. shard-aware index-relation L2 streaming telemetry and smoke/benchmark
    checks (implemented)
41. vector-side shard selector for `USING bm25v` index-relation L2 scans using
    shard hIVF root centroid/radius lower bounds (implemented)
42. real-fixture selector-quality telemetry for file, `bytea`, and
    index-relation compressed-byte comparisons (implemented)
43. per-shard hIVF leaf-range traversal for `USING bm25v` index-relation scans,
    preserving file/`bytea` parity while reducing page-range reads when shard
    leaves can be certified stale for the current top-k gate (implemented)
44. query-label-aware field/term-family layout diagnostics and index-relation
    shard scheduling for the L2 prototype, preserving parity but showing that
    lexical labels need fused bounds before they can materially prune real
    RAG-shaped fixtures (implemented)
45. actual term-centric lexical-upper posting execution in the native hybrid
    harness, including duplicate query-token multiplicity and fixed/delta-varint
    storage telemetry (implemented)
46. PostgreSQL fused diagnostic support for term-centric-derived node upper
    arrays and 500-doc / 5k strategy-matrix artifacts for the current
    field/term-aware direction (implemented)
47. `BM25VL1` lexical-upper metadata section attached to `BM25VF1` shard-forest
    generations, with Python validation, inspector summary, and native
    shard-forest parity smoke (implemented)
48. `BM25VD1` section directory plus `BM25VS1` owned score table for the
    PostgreSQL fused diagnostic, proving generation-owned lexical upper lookup
    and exact score lookup without SQL `row_scores[]` (implemented)
49. Fused score-source abstraction, with explicit diagnostics using array
    scores and the `BM25VS1` diagnostic using a page-cached index-backed source
    instead of full score-table materialization (implemented)
50. Generation-owned vector score source for the PostgreSQL fused diagnostic,
    computing fixed-normalized L2 scores from stored quantized vector codes
    without SQL `row_scores[]` or query-specific `BM25VS1` payloads
    (implemented)
51. Generation-owned lexical row score source for the PostgreSQL fused
    diagnostic, using `BM25VR2` field/term row postings plus stored quantized
    vector codes to remove both SQL `row_scores[]` and query-specific
    `BM25VS1` from the newest fused path (implemented)
52. Page-backed `BM25VR2` row-posting reads for the PostgreSQL fused
    diagnostic, keeping query setup bounded to the directory/label slice
    instead of materializing the full lexical row payload (implemented)
53. Compressed `BM25VR2` lexical row metadata: row ids are delta-varint encoded,
    row BM25 contributions stay exact `float4`, and query setup decodes only
    selected posting lists into query-local score state (implemented)
54. Query-local `BM25VR2` scheduling: duplicate query labels are coalesced
    before decode, bounded generations build a dense raw-BM25 row-score cache
    for O(1) candidate lookup, and larger generations retain exact
    per-posting-list binary search to avoid unbounded workspace growth
    (implemented)
55. Query-local vector scheduling for lexical-row fused diagnostics: bounded
    medium generations precompute exact fixed-normalized vector scores from
    stored quantized codes, small and oversized generations keep on-demand
    vector-code lookup, and index-backed score sources use a small
    direct-mapped payload-page cache instead of a single cached page
    (implemented)
56. Fused-frontier source telemetry: explain output reports mean popped BM25
    upper, mean popped vector upper, and BM25/vector-dominant popped-node
    counts. Benchmark JSON mirrors these fields as `source_summary` blocks so
    scheduler experiments can distinguish loose lexical bounds from vector
    traversal cost (implemented)
57. Bounded lazy hIVF shard loading: fused scans validate shard headers first
    and lazily load full hIVF blobs only for small shard forests. Larger shard
    forests retain eager preloading because the 5k fixture showed random lazy
    metadata reads lose to sequential preloading. Explain output and benchmark
    JSON report `hivf_shards_loaded` (implemented)
58. Fused query-label telemetry: lexical fused diagnostics derive `field:term`
    labels from `query_terms`, `field_names`, and active `field_weights`, then
    report matched/unmatched shard counts, popped nodes, and hIVF loads. This
    does not change scheduling or pruning; it measures whether field/term-aware
    layout is placing frontier work near query-relevant shards before we add
    any stronger bound or scheduler policy (implemented)
59. Score-query label retention telemetry: shard-forest layout metadata reports
    how many of the benchmark score query's active `field:term` labels survived
    as explicit shard labels. This separates a layout that cannot possibly get
    query-label hits from one whose hits still fail to dominate the fused
    frontier (implemented)
60. Score-query layout experiment: benchmark-only `--field-term-layout-mode
    score-query` builds the field/term family layout from the measured query
    rather than the whole workload. This intentionally overfits the diagnostic
    query so we can separate label retention from frontier/bound quality before
    designing a production scheduler (implemented)
61. Fused phase timing telemetry: fused explain output now reports query-local
    phase timings for preliminary shard loading, upper-source setup,
    score-source setup, scan shard loading, frontier traversal, hIVF loading,
    and score lookup. The benchmark JSON mirrors these values under
    `phase_timing_ms`. The current 5k adaptive SciFact+BGE-M3 run shows the
    lexical-row owned path is dominated by score-source setup, while the fused
    frontier itself is sub-millisecond. This rules out another pure hIVF-bound
    tweak as the next high-leverage optimization (implemented)
62. Contiguous-leaf vector batch scoring for lazy vector score sources: when
    a popped hIVF leaf maps to contiguous row ids, the executor reads the
    leaf's vector-code span once and scores from that query-local buffer. The
    current 5k workload improves the vector-only owned diagnostic
    (implemented)
63. Dense vector precompute threshold retune after leaf-batch scoring: the
    previous forced-lazy experiment was negative because it predated
    contiguous-leaf batch scoring. With leaf-batch active, forcing the 5k
    SciFact+BGE-M3 fixture onto lazy/batch vector scoring improves workload
    layout lexical-row owned from about `9.99ms` to `8.80ms` and score-query
    layout from about `9.70ms` to `8.87ms`, with exact top-k parity. The
    threshold is raised conservatively so 5k-class generations use lazy/batch
    scoring while larger generations keep dense vector precompute until they
    have separate evidence (implemented)
64. Score-query and row-exact layout controls: score-query layout improves
    query-label matched popped nodes only modestly (`20 / 288` to
    `29 / 287`) and row-exact generic upper still remains vector-upper
    dominated. This rules out simple query-label retention or perfect lexical
    upper derivation as the next breakthrough. A C-side exact-safe
    query-label-first scheduler was also tested by separating pop priority
    from the global max-upper certificate; it preserved exactness but regressed
    workload layout lexical-row owned to about `9.08ms`. The next scheduler
    work should make source-specific vector/BM25 frontiers cooperate instead
    of merely reordering the same scalar fused-upper frontier (measured)
65. Vector upper-bound diagnostics: the 5k SciFact+BGE-M3 workload confirms
    the fused frontier is dominated by loose vector upper bounds. Per-node
    AABB metadata reduces scored docs from `4066.4` to `3495.3`; centroid
    subvector balls barely move the result (`4056.1`). Node cover balls are
    much stronger: `16` balls/node reaches `2381.4` scored docs, `32`
    balls/node reaches `612.9`, and `64` balls/node matches the node-exact
    oracle's `556.3` scored docs and `29.5` opened leaves while preserving
    exact top-k. The next engineering path should prototype compact,
    quantized per-node vector cover balls rather than another scalar scheduler
    tweak (measured)
66. Quantized cover-ball vector upper metadata: the same 5k workload now has
    a production-shaped cover-ball diagnostic. Float32 `32` balls/node reaches
    `612.9` scored docs and `31.1` opened leaves with about `30.6MB` estimated
    vector upper metadata. Scalar-quantized 8-bit centers with inflated f32
    radii reaches `619.2` scored docs and `31.4` opened leaves with about
    `9.7MB` metadata, preserving exact top-k over a 30-query repeated run.
    16-bit centers recover the float32 pruning shape but cost about `17.3MB`,
    so the V1 engineering target should start with 8-bit generation-local
    center quantization plus conservative radius inflation (measured)
    A follow-up codebook-scope probe shows that global generation-local
    min/step quantization is the better default shape for partitioned hybrid
    layouts: tree-scoped 8-bit `32` balls/node uses about `9.7MB` metadata and
    scores `619.2` docs, while a single global codebook uses about `7.7MB` and
    scores `624.9` docs with the same exact top-k contract.
67. Vector-only scale check on GIST20k: 8-bit cover balls remain exact-safe but
    are not sufficient as the only vector-side production primitive on hard
    high-dimensional vector-only data. Centroid/radius scans about `18516.1`
    docs at `774.7ms`; 8-bit `32` balls/node scans about `14120.1` docs at
    `604.6ms` with about `10.0MB` vector-upper metadata; 8-bit `64`
    balls/node scans about `11866.3` docs at `526.2ms` with about `13.7MB`
    metadata. This is a useful source-certificate improvement, but GIST still
    needs the existing compressed-code gate/PQ-style path for a real
    vector-only breakthrough (measured)
68. Native segment cover-ball section: `.bm25vseg` hIVF metadata can now carry
    a fixed-width vector cover-ball section with one global 8/16-bit
    generation codebook, per-node quantized center codes, and inflated f32
    radii. The native C segment scanner consumes the section and matches the
    Python upper-gate reference exactly on GIST 5k (`candidate/opened-row/doc
    id deltas = 0`). The warning is cost: 8-bit `32` balls/node reduces opened
    rows from `3894.2` to `849.6`, but NEON latency is still `18.3ms` after
    early-exit versus `1.94ms` for centroid/radius because each popped node
    evaluates many 960-dimensional center distances. `8` balls/node is
    cheaper (`6.49ms`) but still slower than centroid while opening `2481.2`
    rows. This confirms the metadata format and exactness, but production
    should not enable full-dimensional cover-ball bounds by default without
    SIMD/subspace/PQ-style bound acceleration (implemented, not default)
69. Source-union sparse rerank setup: the PostgreSQL source-union diagnostic
    now separates fused-frontier dense vector precompute from source-union
    final-union scoring. Fused lexical-row paths may still materialize dense
    vector scores when their thresholds make that profitable, but source-union
    skips full precompute and computes exact vector scores only for rows in the
    final candidate union. Hybrid SciFact+BGE-M3 5k remains on the bounded
    PQ/hIVF source path with `vector_scanned_rows=1280` and exact oracle parity.
    Vector-only or lexical-miss queries now fall back to an exact vector source
    scan because PQ shortlist alone is not a certified source. A local GIST1M
    20k source-union diagnostic reports exact oracle parity with
    `vector_scanned_rows=20000`, `vector_source_ms` about `3.9ms`, mean
    latency about `7.6ms`, and `exact_rerank_count=10` after batched code-span
    reads plus ARM NEON exact-L2 scoring. Non-ARM builds keep the same
    correctness contract through the batched scalar fallback; this is slower
    than approximate PQ shortlist but correct for the no-lexical boundary
    (implemented)
70. Source-union PQ ADC lookup table: the PostgreSQL source-union diagnostic
    now precomputes query-to-centroid squared distances once per query and
    orders PQ vector candidates by summed squared ADC distance. Final fused
    ranking still goes through exact rerank, so this is a source
    materialization optimization, not a scoring approximation change. A local
    tiled SciFact 5k diagnostic keeps exact oracle parity with
    `vector_scanned_rows=1280`, `vector_scan_ranges=6`, `union_candidate_count`
    `20`, and `vector_source_ms` about `0.36ms` (implemented)
71. Source-union materialization telemetry: explain output now reports
    `vector_order_count` and `bm25_order_count` in addition to total source
    counts and final candidate counts. On the local tiled SciFact 5k diagnostic
    the bridge materializes `160 / 160` source-order rows, scans `1280` PQ
    rows, touches `1310` BM25 rows, and consumes only `10 / 10` source
    candidates in the stable final union. This is the concrete target for the
    next streaming/lazy source scheduler (implemented)
72. Lazy source-order prefixes: the PostgreSQL source-union diagnostic now
    materializes only the source prefix needed by the next adaptive probe, then
    rebuilds a larger source order only if the scheduler actually expands that
    source. On the same tiled SciFact 5k diagnostic, exact oracle parity is
    preserved while source materialization falls from `160 / 160` to
    `20 / 20`, vector scanned rows fall from `1280` to `1024`, and the phase
    counters improve from about `0.36ms` vector source / `0.05ms` BM25 source
    to about `0.29ms` vector source / `0.006ms` BM25 source. End-to-end mean
    latency remains noisy at this dataset scale, so phase counters and exact
    parity are the acceptance signals for this iteration (implemented)
73. PostgreSQL source-union sweep harness: use
    `scripts/benchmark_bm25v_postgres_source_union_sweep.py` to run the
    single-query PostgreSQL segment benchmark across multiple query indices and
    aggregate source-union exactness, mean latency, phase timings, materialized
    source order counts, scan ranges, score evaluations, and probe score
    overhead. `mean_probe_score_overhead` is
    `exact_score_evaluations - exact_rerank_count`; it measures exact scores
    paid only for adaptive branch probes and not retained in the final union.
    The aggregate summary also includes `stop_reasons`, so scheduler
    experiments can distinguish direct lexical-biased verification, stable
    adaptive stops, and fallback behavior without inspecting every per-query
    JSON file.
    The aggregate output records `inexact_query_indices`,
    `full_oracle_inexact_query_indices`, each query's actual and expected doc
    ids, and the source-union rowset with scores. Use `--keep-query-outputs`
    to retain the per-query benchmark JSON files, and `--fail-on-inexact` when
    the sweep is acting as an automated source-scheduler guard.
    For unattended local sweeps, add `--max-load1` and
    `--min-memory-free-percent` to wait before launching each per-query child
    benchmark when the development machine is busy. The gates are off by
    default and only affect child launch timing; they do not change scoring or
    interrupt a query that is already running.
    A local
    two-query SciFact 5k smoke reports `all_exact=true`,
    `mean_ms=2.31`, `mean_vector_source_ms=0.285`,
    `mean_score_source_setup_ms=0.267`, `mean_vector_scanned_rows=1024`, and
    `mean_exact_score_evaluations=40`. This becomes the preferred guard before
    accepting source-scheduler micro-optimizations because one-query timings
    are too noisy (implemented)
74. Source setup breakdown and trusted lexical-row directory reads:
    source-union explain output now appends vector setup, lexical metadata,
    lexical lookup, lexical posting decode, and lexical dense-build timings.
    The first 10-query SciFact 5k sweep identified lexical metadata load and
    posting decode as the main setup costs. The hot read path now treats BM25VR2
    as immutable generation-owned metadata: it keeps header and section bounds
    checks, and validates only probed labels/posting ranges during lookup
    instead of revalidating all field-term records on every query. On the same
    10-query sweep, exact parity stays true, `lexical_metadata_ms` drops from
    about `0.188` to `0.052`, and `score_source_setup_ms` drops from about
    `0.437` to `0.303` (implemented)
75. Contiguous BM25VR2 posting-list decode: source-union explain output now
    includes selected posting-list count, decoded posting count, decoded
    payload bytes, allocation time, payload-copy time, and payload page-cache
    hit/miss counters. The first telemetry sweep showed
    that decode cost came from per-posting cached-reader calls rather than
    page misses. The decoder now copies each selected posting list once through
    the payload-page cache and decodes from a local contiguous buffer. On the
    local 10-query SciFact 5k sweep with 10 timed repeats per query, exact
    parity stays true, mean source-union latency is about `2.475ms`,
    `score_source_setup_ms` is about `0.163ms`, and `lexical_decode_ms` is
    about `0.073ms` (implemented)
76. Source-union contract split: the PostgreSQL segment benchmark now accepts
    `--index-source-union-initial-multiplier`,
    `--index-source-union-max-multiplier`, and
    `--index-source-union-growth` so source-window questions can be tested
    without recompiling the extension. The source-union sweep now reports both
    `full_oracle_exact_match` and `generation_owned_exact_match`. The latter is
    the scheduler/candidate contract for the current C bridge; the former is a
    quality signal against original fixture vectors. A local 500-document BEIR
    cross-workload sweep over query indices `0-9` keeps generation-owned parity
    at `10/10` on SciFact, FiQA, SciDocs, and Quora, while full-oracle parity
    is `9/10`, `9/10`, `10/10`, and `10/10` respectively. GIST1M vector-only
    5k/20k scaling confirms the no-lexical fallback scans all rows and should
    stay a correctness fallback, not the future vector-only accelerator
    (implemented)
77. Optional source-union full-vector payload: `BM25VV1` stores row-major
    `float4` vectors in segment row order and lets the PostgreSQL/C bridge use
    original vectors for source-union scoring truth. Enable it with
    `--index-source-union-full-vector-rerank` together with
    `--index-source-union-diagnostic`. A 500-document BEIR+BGE-M3 full-window
    sweep over query indices `0-9` reports `10/10` full-oracle exact matches on
    SciFact, FiQA, SciDocs, and Quora. The local GIST fixture currently has
    `5000` documents; a GIST 5k query-index `0-4` sweep reports `5/5`
    full-oracle exact matches with mean latency about `7.99ms`, mean vector
    source time about `5.81ms`, and `5000` scanned vector rows. A clustered
    synthetic 20k zero-vector query now also reports full-oracle parity after
    fixing the PostgreSQL segment diagnostic oracle to treat all-zero vectors
    as valid L2 queries.
    The storage cost is explicit: `512` bytes per row for the 128-dimensional
    synthetic smoke, `3840` bytes per row for GIST 960-dimensional vectors, and
    `4096` bytes per row for BGE-M3 1024-dimensional vectors. This mode is a
    scoring-truth guardrail, not the default production source scheduler
    (implemented)
78. Adaptive probe overhead telemetry: the PostgreSQL source-union sweep now
    reports `mean_probe_score_overhead`, computed as
    `exact_score_evaluations - exact_rerank_count`. This separates final-union
    scoring from branch-probe scoring. The explain output and sweep summary
    also split probe scoring by axis through
    `vector_probe_score_evaluations` and
    `bm25_probe_score_evaluations`. These counters identify where probe
    scoring happened; the exact wasted work metric remains
    `exact_score_evaluations - exact_rerank_count` because a chosen branch
    probe can become part of the final rerank. On a local SciFact+BGE-M3 5k
    query-index `0-4` sweep, exactness stays `5/5`; mean exact rerank count is
    about `23.2`, mean exact score evaluations are about `46.0`, mean vector
    probe score evaluations are about `9.2`, mean BM25 probe score evaluations
    are about `19.2`, and mean probe score overhead is about `22.8`. This is
    the next source scheduler target: reduce branch-probe scoring without
    weakening the stable top-k stop condition (implemented)
79. Expanded exactness guard for source-scheduler work: a broader
    SciFact+BGE-M3 query-index `0-9` sweep exposed that the default
    generation-owned quantized vector scoring path can differ from the
    full-vector oracle in the tail. Query index `8` returns doc `119` before
    `73` with scores `0.75124013` and `0.7512295`, while the full-vector oracle
    expects `73` before `119`. Re-running the same `0-9` guard with
    `--index-source-union-full-vector-rerank` restores `10/10` exact and
    `10/10` full-oracle exact. Scheduler experiments that claim full-oracle
    exactness should therefore run with the optional `BM25VV1` payload enabled;
    the default quantized path should be evaluated as the generation-owned
    production scoring contract (implemented)
80. Source-union multiplier sweep: on the SciFact+BGE-M3 `0-9` full-vector
    guard, the default `initial_multiplier=1.0` and `growth=2.0` remains the
    best tested scheduler setting. Raising `initial_multiplier` to `2.0`,
    `growth` to `4.0`, or both preserves `10/10` full-oracle exactness but
    increases mean probe score overhead from about `20.6` to about `34.6`,
    `76.2`, and `97.9` respectively. Larger source windows reduce little and
    pay substantially more exact scoring, so the next scheduler optimization
    should be a certified source-aware bound rather than a wider multiplier
    schedule (rejected)
81. Source-union bound and discarded-probe telemetry: the C explain path now
    reports `bm25_bound_skippable_probes` and
    `bm25_bound_skippable_score_evaluations` for the simple safe bound
    `bm25_weight * norm(raw_bm25) + vector_weight`. The SciFact+BGE-M3 `0-9`
    full-vector guard still reports `10/10` exact and `10/10` full-oracle exact,
    but the safe bound reports `0.0` skippable BM25 probes, so it is too loose
    to promote into an executor skip. The same run now reports discarded branch
    work: mean vector discarded probe score evaluations are about `9.0`, and
    mean BM25 discarded probe score evaluations are about `11.9`. This confirms
    the next target is a one-branch-at-a-time source scheduler or a stronger
    source certificate, not broader source windows (diagnostic implemented)
82. Source-union small-growth sweep: smaller growth can reduce discarded probe
    work, but it is not a safe global default. On SciFact+BGE-M3 `0-9`,
    `growth=1.1` preserves `10/10` full-oracle exactness and drops mean probe
    overhead from about `20.6` to about `3.2`. On a 5-query guard, SciDocs also
    passes at `1.1`, and FiQA passes at `1.25`. However FiQA fails at `1.1`,
    Quora fails at `1.1`, `1.25`, and `1.5`, and Quora only returns to `5/5`
    full-oracle exactness at `2.0`. Therefore small growth is a workload knob,
    not a universal scheduler fix. The default should stay conservative until a
    stronger source certificate can prove that smaller increments are safe
    (rejected as default)
83. Source-coverage oracle and stable-window stop: the source-union benchmark
    now records the vector-source and BM25-source ranks of every exact oracle
    doc, then reports whether the SQL/C source prefixes covered those docs.
    This exposed the Quora small-growth failure precisely: one expected doc was
    rank `19` in the BM25 source, while the executor had stopped at a local
    stable `10/10` prefix. The C source-union path now requires a stable
    evidence floor of `2*k` per available source before accepting
    `adaptive_source_axis_stable`. On Quora+BGE-M3 `0-4` with full-vector
    rerank, `growth=1.25` now reports `5/5` exact, `0.0` mean uncovered
    expected docs, and about `8.6` mean probe score overhead. The more
    aggressive `growth=1.1` also reports `5/5` exact and about `3.4` mean
    probe score overhead on both Quora+BGE-M3 and FiQA+BGE-M3 `0-4`. The
    default SciFact+BGE-M3 `0-9` full-vector guard remains `10/10` exact with
    zero uncovered expected docs; because it must still probe the next source
    window to prove local stability, its mean probe score overhead is about
    `34.6` in this run. The next optimization target is therefore still source
    scheduling, not lowering the stability floor (implemented)
84. Oracle source-budget coverage: the source-union benchmark now reports a
    minimal source-cover budget for the exact oracle docs. For each query, it
    records the smallest vector/BM25 prefix pair that would cover every exact
    top-k doc by at least one source. It also reports actual prefix sum,
    oracle minimum prefix sum, overread, and overread ratio. On
    SciFact+BGE-M3 `0-9` with default growth, actual source prefix sum is
    `40.0`, but the oracle minimum is about `10.6`; six of ten queries are
    covered by BM25 prefix `10` and vector prefix `0`. On Quora+BGE-M3 `0-4`
    with `growth=1.1`, actual source prefix sum is also `40.0`, while the
    oracle minimum is about `15.2`. A C-side pre-stable single-axis fill was
    tested and reverted because it preserved exactness but did not reduce total
    probe overhead and made latency worse through repeated source-order work.
    The next scheduler should use this oracle signal to design source-aware
    budget selection rather than simply probing one branch at a time
    (diagnostic implemented)
85. Source-policy simulation: the source-union benchmark now evaluates fixed
    source-prefix policies against the source-coverage oracle. This is not
    executor behavior; it asks which asymmetric source budgets would have
    covered the exact top-k docs. On 5k BEIR+BGE-M3 `0-4` guards with
    full-vector rerank, `bm25_2k` covers `5/5` SciFact, `5/5` FiQA, and `5/5`
    SciDocs, but only `4/5` Quora. `bm25_3k` covers `5/5` on all four tested
    workloads with mean prefix sums around `30`, while `balanced_2k` also
    covers all but uses prefix sum `40`. Vector-only policies fail every tested
    workload. This strengthens the evidence that the current benchmark slices
    are lexical-dominant and that the next C-side candidate should be a
    lexical-biased budget followed by explicit verification, not another
    symmetric growth schedule (diagnostic implemented)
86. Lexical-biased source-union scheduler diagnostic: the PostgreSQL
    source-union API and benchmark harness now accept
    `--index-source-union-scheduler lexical_biased_verify`. The default remains
    `adaptive_stable`. The lexical-biased mode starts from a BM25-heavy source
    budget, then verifies the result with a bounded vector prefix and a BM25
    tail upper-bound guard. It only accepts the fast BM25-heavy result when both
    checks are safe; otherwise it adopts the verified vector prefix and
    continues through the stable adaptive scheduler. On local 5k BEIR+BGE-M3
    `0-24` guards with `--index-source-union-full-vector-rerank`, SciFact,
    FiQA, SciDocs, and Quora all report `all_exact=true` and
    `all_full_oracle_exact=true`. The first 10k truncated SciDocs guard found a
    BM25-tail miss at query 11 when only vector verification was used; the guard
    now falls back to adaptive on that case and restores `25/25` exact coverage.
    The fallback uses one incremental BM25 probe before returning to geometric
    growth so unsafe tails do not jump from `3x` directly to `6x`. On the 10k
    truncated SciDocs q0-24 guard this keeps exact coverage with mean actual
    source prefix about `50.4`, mean exact score evaluations about `77`, and
    mean probe overhead about `29.4`. Compared with `adaptive_stable` on the
    same q0-24 guard, this is about `0.76x` mean latency and `0.74x` probe
    overhead, but about `1.36x` BM25 source-order materialization. It is still
    an opt-in scheduler diagnostic, not the production default, because the
    next target is to keep the lower probe overhead while reducing the extra
    BM25 materialization.
87. Source-aware verification scheduler diagnostic: the PostgreSQL source-union
    API and harness now accept `--index-source-union-scheduler
    source_aware_verify`. This mode uses the same verification and fallback
    rules as `lexical_biased_verify`, but starts from a smaller `2x` lexical
    seed. On the same 10k truncated SciDocs q0-24 guard it preserves `25/25`
    exact and full-oracle exact coverage, matches `adaptive_stable` source
    materialization (`42.4` mean actual source prefix and `44.8` mean BM25
    source-order rows), and lowers exact score evaluations to about `0.90x`
    adaptive and probe overhead to about `0.80x` adaptive. Mean latency is about
    `0.92x` adaptive on this noisy local run.
88. Expanded 5k BEIR source-aware guard: rerunning `source_aware_verify` on
    SciFact, FiQA, SciDocs, and Quora q0-24 preserves `25/25` exact and
    full-oracle exact coverage on all four workloads, but every query stops via
    `adaptive_source_axis_stable`. The smaller seed is safe but does not yet
    trigger verified fast stops. A current `lexical_biased_verify` spot check
    after the BM25-tail guard also falls back, with larger materialization
    (`50` prefix rows on SciFact q0-4). The source-budget oracle still says
    small BM25 prefixes cover these queries, so the next scheduler step should
    tighten the BM25-tail/source-set certificate instead of adding another
    fixed multiplier or weight-only classifier.
89. Bounded exact BM25-tail certificate: the guard now keeps the cheap
    lexical-plus-max-vector upper bound as the first filter, but exact-scores
    only tail rows that can still threaten the current threshold. If no checked
    tail row reaches the threshold, the scheduler can safely skip the BM25 tail.
    On SciFact+BGE-M3 5k q0-24, `lexical_biased_verify` restores `25/25`
    exact/full-oracle exact fast stops with mean actual source prefix `30.0`,
    while `source_aware_verify` reaches `25/25` exact/full-oracle exact with
    `22/25` fast stops, mean actual source prefix `23.2`, and mean exact score
    evaluations `60.0`. On FiQA+BGE-M3 5k q0-24, `source_aware_verify`
    reaches `22/25` fast stops with mean actual source prefix `23.2` and mean
    exact score evaluations `60.6`. This makes the smaller `2x`
    `source_aware_verify` path the better current diagnostic. The remaining
    cost is the bounded tail exact check itself, which averaged about `20`
    tail-score evaluations on these two source-aware guards.
90. Source-aware guard regression wrapper: use
    `scripts/test_bm25v_source_aware_guard.py` to run or collate the current
    source-aware PostgreSQL source-union correctness guard. The wrapper uses
    `source_aware_verify`, `BM25VV1` full-vector rerank, vector-hIVF shard
    metadata, and exact/full-oracle exact assertions. The current available
    local fixture set is now SciFact 5k, FiQA 5k, SciDocs 5k, Quora 5k, and
    SciDocs 10k truncated to 1536 chars. The latest q0-24 run is exact on all
    five cases, with `109/125` fast stops and `16/125` adaptive fallbacks.
    Quora 5k is the hardest current workload: it has `19/25` fast stops, mean
    source-prefix sum `26.4`, and mean exact score evaluations `63.72`. A cheap
    monotonic early-break inside the BM25-tail guard is implemented, but FiQA
    500 q0-24 still reports `17.56` tail score evaluations before and after;
    the remaining cost is caused by the loose max-vector upper bound and needs
    a row-specific safe vector upper.
91. Missing 5k BEIR fixture preparation: FiQA, SciDocs, and Quora 5k fixtures
    were prepared under `bm25v_standard_5k` using BGE-M3 on Apple MPS with
    `--batch-size 8`, `--batch-sleep-seconds 0.1`, and
    `--max-text-chars 1536`. A first full-text FiQA attempt with batch size
    `24` pushed memory free below the safety target and was stopped before
    publishing partial files. The throttled/truncated path produced `5000`
    docs and `100` queries for each workload and is the recommended local
    preparation profile for similar BEIR+BGE-M3 medium fixtures.
92. BM25-tail guard diagnostics: the source-union explain path now reports
    `bm25_bound_tail_rows`, `bm25_bound_cheap_safe_rows`,
    `bm25_bound_cheap_threat_rows`, `bm25_bound_vector_safe_rows`,
    `bm25_bound_exact_safe_rows`, and `bm25_bound_exact_threat_rows`. The first
    diagnostic run on Quora+BGE-M3 5k q0-24 showed that the cheap max-vector
    upper was too loose: mean tail rows `22.04`, cheap-safe rows `0.0`,
    cheap-threat rows `22.04`, exact-safe rows `21.68`, and exact-threat rows
    `0.36`.
93. Row-specific vector upper guard: the BM25-tail guard now uses the existing
    scalar quantized code plus each row's stored vector error to compute a safe
    upper bound on that row's vector score before falling back to full exact
    scoring. This does not use approximate PQ source order as a correctness
    certificate. On Quora+BGE-M3 5k q0-24, the result remains `25/25`
    exact/full-oracle exact with the same stop split (`19/25` fast stops and
    `6/25` adaptive fallbacks), while mean exact score evaluations drop from
    `63.72` to `43.96`. The new diagnostic split is mean tail rows `22.04`,
    vector-safe rows `20.64`, exact-safe rows `1.04`, and exact-threat rows
    `0.36`. The local cached 5k mean latency is still noisy and not a clean win
    yet, so the next benchmark target is reducing row-upper read overhead with
    batching, coalescing, or a small cache.
94. Sparse row-upper cache: the source-union query now keeps a per-query sparse
    cache for row-specific vector uppers checked by the BM25-tail guard. This
    avoids large per-row arrays while preventing repeated code/error reads when
    adaptive phases revisit the same tail row. On Quora+BGE-M3 5k q0-24, the
    result remains `25/25` exact/full-oracle exact with mean exact score
    evaluations unchanged at `43.96`. The cache shows low reuse on this
    workload: mean hits `0.36` and misses `20.44` per query. Local mean latency
    moved from `2.867ms` to `2.774ms`, but the hit rate says the next meaningful
    latency work is batch/coalesced row-upper reads or a cheaper physical
    upper-bound layout, not a larger cache.
95. Row-upper locality diagnostic: the source-union explain path now reports
    `bm25_bound_vector_upper_contiguous_ranges`, computed from the unique
    row-specific upper rows touched by the sparse cache. A page-cache read
    experiment was rejected because it preserved exactness but regressed Quora
    5k q0-24 mean latency to about `3.31ms`. The committed locality run remains
    `25/25` exact/full-oracle exact and reports mean misses `20.44` versus mean
    contiguous ranges `19.44`, so the row-upper checks are nearly one scattered
    range per row. Plain contiguous coalescing over the current code/error
    layout is not the right next optimization.
96. Rejected prefix row-upper experiment: reading only the first `64`
    scalar-quantized dimensions plus the full vector error bound before the
    full row-upper read stayed exact on Quora+BGE-M3 5k q0-24, but it reported
    mean prefix-safe rows `0.0` and prefix-threat rows `20.8`. The prefix upper
    was too loose to avoid full row reads, so the code was reverted. This
    points away from ad-hoc dimension prefixes and toward a purpose-built
    compact upper-bound layout.
97. Rejected compact geometric vector certificates: offline Quora+BGE-M3 5k
    q0-24 probes tested three compact safe L2 lower-bound families before any
    C path was kept. Farthest-first anchors with up to `64` anchors resolved
    only `3/540` BM25-tail rows, single semantic-codebook centroid/residual
    certificates resolved at most `2/540`, and product/subvector codebooks from
    `8x16` through `32x32` resolved `0/540`. A simulated exact vector-prefix
    boundary was strong (`k=20` resolved `527/540`), but the current PQ/hIVF
    source prefix is approximate and cannot certify correctness. A C trial
    using hIVF unselected-range frontier bounds kept `25/25` exact/full-oracle
    exact but left mean row-upper cache misses unchanged at `20.44`, so it was
    reverted. Future work should focus on source scheduling with a real safe
    vector frontier or field/term-aware layout, not generic vector-only
    certificates.
98. Ordered row-upper prefetch: the BM25-tail guard now gathers the next
    bounded batch of row-specific vector-upper probes, sorts and de-duplicates
    them by row id, and fills the sparse cache before evaluating the tail in
    BM25 order. Missing rows are read through bounded code/error range reads
    only when the row span stays within a small span/useful-row ratio; this
    avoids the earlier rejected 1MB span read amplification. The source-union
    explain output reports prefetch batches, rows, unique rows, duplicate rows,
    contiguous ranges, span rows, range reads, range-read rows, range-overread
    rows, and timing. The full 5-fixture q4/q11/q17/q20/q22 guard remains
    `25/25` exact/full-oracle exact with the same direct/promoted/half/ladder
    stop split `16/7/1/1`. The profile still shows sparse locality, but read
    amplification is controlled: Quora 5k averages `20.8` unique prefetch rows,
    `19.8` range reads, and `3.4` range-overread rows; SciDocs10k-trunc1536
    averages `29.8` unique rows, `24.6` range reads, and `9.2` overread rows.
    This confirms that capped ordered prefetch is a safe low-risk improvement
    and diagnostic foundation, but a larger win still needs a scheduler or
    physical layout that reduces scattered row-upper probes by design.
99. Field/term prefetch locality telemetry: the source-union explain path now
    measures whether row-upper prefetch rows are covered by active effective
    query `field:term` posting lists. The diagnostic reports covered rows,
    unknown rows, unmatched rows, multi-label rows, total label hits, and
    distinct effective labels touched. On the current 5-fixture
    q4/q11/q17/q20/q22
    targeted guard, exact/full-oracle exact coverage remains `25/25`.
    The useful signal is not "copy vector uppers into every posting": all
    prefetched rows are multi-label, and label-hit fanout is high. The useful
    next experiment is a compact label-local row-upper directory or indirection
    that reduces scattered reads while keeping storage fanout bounded.
100. Compact field/term row-upper layout estimator: the PostgreSQL
    source-union harness now computes benchmark-only estimates for two
    candidate physical layouts without changing the executor. The naive
    per-label layout estimates the lower read bound if vector-upper payloads
    were copied into every posting list; it is a useful negative control
    because storage tracks `label_hits / field_term_rows`. The compact
    block-local directory estimate uses a shared row-upper payload block plus
    small label-to-row pointers. On the Quora 5k and SciDocs10k-trunc1536
    q11/q22 pressure guard, exact/full-oracle exact coverage remains `4/4`.
    Quora estimates `19.0` current range reads versus `13.0` compact reads
    (`1.50x` read gain) and `2.66x` storage, while naive duplication estimates
    `11.0` reads and `4.37x` storage. SciDocs10k estimates `25.0` current
    reads versus `15.5` compact reads (`1.66x` gain) and `2.88x` storage,
    while naive duplication estimates `13.0` reads and `5.80x` storage. This
    is a planning signal, not a runtime speedup claim. The estimator also
    sweeps block sizes and pointer widths under a `3x` storage cap and `1x`
    overread cap. The best constrained estimates improve to `12.0` reads /
    `1.63x` gain / `2.11x` storage on Quora and `14.0` reads / `1.84x` gain /
    `2.16x` storage on SciDocs10k.
101. Compact field/term block-directory prototype: the source-union explain
    path now simulates the actual compact block directory from the per-row
    query-label mask. It tests `8/16/32/64` row-upper rows per payload block
    and stores label-to-block references plus a row bitmap, so storage is based
    on the observed label/block distribution rather than aggregate label-hit
    counts. The same Quora 5k and SciDocs10k-trunc1536 q11/q22 guard remains
    `4/4` exact/full-oracle exact. Quora reports a mean best prototype of
    `32` rows per block, `1` payload block, `11` label-block refs, `12` read
    units, `1.63x` read gain, and `1.85x` storage. SciDocs10k reports mean
    best block size `48` across the two queries, `1` payload block, `13`
    label-block refs, `14` read units, `1.84x` read gain, and `1.70x` storage.
    This is still diagnostic-only, but it is a stronger signal than the
    estimate-only model and identifies block-ref plus bitmap metadata as the
    next concrete encoding to prototype.
102. Field/term block-directory benchmark section: the segment-format harness
    now writes a real `BM25VB1` metadata section under `BM25VD1`. The section
    stores global field/term label records plus label-to-block references with
    row bitmaps for `8/16/32/64` row blocks. The Python validator decodes the
    section and checks canonical offsets, sorted labels, contiguous refs,
    block-id bounds, and row-bit ranges. Source-union benchmark JSON now
    reports actual `BM25VB1` bytes and block-ref counts. On the same Quora 5k
    and SciDocs10k-trunc1536 q11/q22 guard, exact/full-oracle exact remains
    `4/4`. The global physical section is about `2.45MB` / `120,760` block
    refs on Quora and `38.06MB` / `2,494,167` refs on SciDocs10k. This makes
    the sizing boundary explicit: the earlier query-local simulated storage
    ratios were optimistic, while `BM25VB1` measures the cost of a full
    generation-wide block directory. It is a benchmark metadata artifact, not
    yet a C hot-path speedup.
103. Query-label-pruned block-directory projection: the source-union benchmark
    now also reports a `BM25VB1`-compatible projection that keeps only the
    field/term labels used by the active query. This is not stored in the
    segment and does not change query results; it measures how much of the
    global directory is actually relevant to the query tail. The same
    Quora/SciDocs10k q11/q22 guard remains `4/4` exact/full-oracle exact.
    Quora averages `77.6KB` and `6,284` block refs, about `3.17%` of global
    bytes. SciDocs10k averages `184.3KB` and `15,164` block refs, about
    `0.48%` of global bytes. A best single-block-size projection is smaller:
    about `7.8KB` on Quora and `17.3KB` on SciDocs10k, or `0.32%` and
    `0.045%` of global bytes. This suggests the next physical design should
    make label selectivity first-class instead of storing every label/block ref
    in one eager global structure.
104. Compressed field/term block-stream section: the segment-format harness now
    writes a `BM25VC1` metadata section beside `BM25VB1`. `BM25VC1` keeps one
    block layout, delta-varint encodes block ids, varint encodes row bitmaps,
    and validates sorted labels plus canonical streams. A Quora 5k q22
    source-aware guard remains exact/full-oracle exact. In that run the global
    `BM25VC1` section is about `483KB` and `27,703` block refs versus
    `2.45MB` and `120,760` refs for the four-layout `BM25VB1`; the stream
    payload is about `34%` of equivalent fixed block-ref bytes. The active-query
    stream projection is about `6.9KB`, or `1.43%` of the compressed global
    section. The SciDocs10k q11 long-tail guard also remains exact/full-oracle
    exact; its global stream is about `5.41MB` versus `38.06MB` for `BM25VB1`,
    and the best active-query stream projection is about `19.5KB`. This makes
    the next C prototype target concrete: keep a global label lookup, but
    decode only the compressed streams for query-active labels.
105. `BM25VC1` C explain decoder: the source-union explain path now decodes
    query-active compressed label streams inside PostgreSQL and reports
    matched labels, decoded block refs, decoded bytes, and decode time. The
    field/term selector smoke asserts that the C decoder sees the expected
    query-active labels and decodes every matched block ref. This is a
    diagnostic bridge only; the source-union ranking path is unchanged.
106. `BM25VC1` source-aware stream prewarm: the source-aware scheduler now
     decodes the compressed query-active stream and opportunistically uses it
     as a bounded vector-upper prefetch source. The scheduler expands matched
     row bitmaps into a unique row list, applies a dynamic cap derived from the
     current BM25 source prefix, and falls back to the older BM25-tail prefetch
     path when the stream source is unavailable or too broad. The explain path
     now distinguishes stream decode from actual stream materialized prefetch.
     Quora500 q0 remains exact/full-oracle exact, decodes `6` matched labels,
     `69` block refs, and `357` stream bytes, but now correctly falls back to
     tail prefetch (`stream_prefetched=0`) instead of over-prefetching `302`
     vector-upper rows. Quora500 q0-q9 remains exact/full-oracle exact and
     shows opportunistic stream prefetch on a subset of queries
     (`mean_field_term_block_stream_c_prefetched=0.4`), with a `256` row cap,
     `208.8` mean expanded stream rows, and `0.6` mean over-cap fallback rate.
     The Quora5k and SciDocs10k-trunc1536 q11/q22 pressure guard also remains
     exact/full-oracle exact; both pressure cases decode the stream but fall
     back to tail prefetch because the query-active stream is broad for these
     queries (`stream_rows=256`, `stream_over_cap=1.0`).
107. Scheduler A/B hook: `source_aware_verify_tail_prefetch` keeps the same
     source-aware seed, verification, and adaptive fallback logic, but disables
     the `BM25VC1` stream prewarm and forces the older tail-driven
     vector-upper prefetch path. This is a diagnostic scheduler variant for
     apples-to-apples stream-prewarm comparison in the same installed build,
     not a separate product path.
108. `BM25VC1` stream cap sweep: the source-union SQL API and benchmark harness
     now expose `stream_prefetch_row_cap` for diagnostic cap sweeps. Use `0`
     for the built-in dynamic cap, or pass a positive row cap through
     `scripts/benchmark_bm25v_stream_cap_sweep.py`. On the local Mac smoke,
     Quora500 q0-q9 remained exact/full-oracle exact at cap `128` and `512`;
     cap `512` enabled true stream materialized prefetch for all ten queries
     with no over-cap fallback. The pressure guard is the important negative
     result: Quora5k and SciDocs10k-trunc1536 q11/q22 stayed exact at cap
     `512`, but both were still over-cap. Cap `4096` made Quora5k prefetch,
     but with about `3592` mean materialized rows and about `3.6ms` prefetch
     time, while SciDocs10k still stayed over-cap. This rejects a simple wider
     default cap and points the next scheduler step toward selectivity-aware
     stream prewarm.
109. Selectivity-aware dynamic stream gate: the built-in dynamic cap now uses
     decoded block-ref breadth as an early over-cap signal before it
     materializes a large row list. Explicit `stream_prefetch_row_cap > 0`
     still forces materialized prefetch for diagnostics. Local default-cap
     pressure smoke on Quora5k and SciDocs10k-trunc1536 q11 stayed
     exact/full-oracle exact, decoded the streams, but skipped broad stream
     materialization (`stream_rows=0`, `stream_over_cap=1.0`). Quora500 q0-q9
     stayed exact/full-oracle exact and still exercises opportunistic stream
     prefetch (`prefetched=0.4`, `over_cap=0.6`). A forced Quora5k q11 cap
     `4096` run still materialized about `3514` stream rows, confirming the
     diagnostic override is preserved.
110. Three-factor dynamic stream budget: the gate is now expressed as a small
     cost model over decoded block refs, compressed stream bytes, and matched
     query labels. The budgets derive from the active dynamic row cap, so the
     default path can stay conservative while explicit cap overrides remain
     forceful. Local Mac validation kept Quora500 q0-q9 exact/full-oracle exact
     with opportunistic materialized prefetch still active
     (`prefetched=0.4`, `over_cap=0.6`), and kept Quora5k plus
     SciDocs10k-trunc1536 q11 exact/full-oracle exact while skipping broad
     materialization (`stream_rows=0`, `over_cap=1.0`).
111. Wider stream-budget validation: a broader local Mac q0-q24 pass over
     Quora5k and SciDocs10k-trunc1536 kept both workloads exact and
     full-oracle exact under the default dynamic cap. Quora5k averaged about
     `5.48ms`, `38.92` exact score evaluations, `741.84` decoded stream refs,
     `3745.76` decoded stream bytes, and `9.48` matched stream labels; every
     query exceeded the block-ref budget, so materialized stream prefetch was
     zero. SciDocs10k averaged about `14.53ms`, `39.52` exact score
     evaluations, `2558.32` decoded refs, `12908.76` decoded bytes, and
     `18.44` matched labels; again every query exceeded the ref and byte
     budgets. A representative cap sweep reinforces the negative result:
     Quora5k q0/q2/q10/q18 stayed exact at caps `0`, `512`, `1024`, `2048`,
     and `4096`, but cap `4096` slowed mean latency from about `4.56ms` to
     `7.95ms` by materializing about `1791.5` prefetch rows. SciDocs10k
     q10/q18 stayed exact at caps `0`, `512`, and `1024`, but still never
     reached true materialized stream prefetch. This means the next useful
     optimization is a more selective source-aware stream/layout design, not
     relaxing the default cap.
112. `BM25VC1` binary label lookup: the compressed stream decoder no longer
     scans every section label for every query. Since `BM25VC1` labels are
     sorted, the C path performs a binary search for each distinct query label
     and decodes only matching streams. Local validation kept Quora5k q0-q24
     exact/full-oracle exact with identical decoded stream refs, bytes, and
     labels, while mean stream decode time fell from about `1.97ms` to
     `0.075ms` and mean source-aware latency fell from about `5.48ms` to
     `2.62ms`. SciDocs10k q10/q18 stayed exact/full-oracle exact and reduced
     stream decode from about `8-10ms` to `0.07-0.16ms`; a four-query SciDocs
     subset averaged about `0.146ms` stream decode.
113. Full pressure automation pass: the broader local Mac q0-q24 pass now
     completed on both pressure workloads after binary label lookup. Quora5k
     stays `25/25` exact/full-oracle exact with mean latency `2.62ms` and mean
     stream decode `0.075ms`. SciDocs10k-trunc1536 stays `25/25`
     exact/full-oracle exact with mean latency `5.06ms` and mean stream decode
     `0.162ms`; the full SciDocs run took about `46.4` minutes wall-clock
     because the resource gate waited during high local load. Compared with
     the pre-binary-lookup q0-q24 pressure baseline, mean latency improved by
     about `52%` on Quora5k and `65%` on SciDocs10k, while stream decode
     improved by about `96%` and `98%`.
114. Source-aware pressure wrapper: `scripts/benchmark_bm25v_source_aware_pressure.py`
     now runs the source-aware guard case-by-case, applies the same resource
     gates, and emits both JSON and Markdown summaries. It can also summarize
     existing per-case outputs via `--case-output CASE=PATH`, which makes long
     runs and report generation separate steps. This is now the preferred
     wrapper for full q0-q24 pressure checks and baseline-delta reports.
115. Pressure-output analyzer:
     `scripts/analyze_bm25v_pressure_outputs.py` summarizes existing per-query
     pressure outputs and ranks the slowest queries, highest stream-pressure
     queries, and highest exact-score-evaluation queries. On the current
     Quora5k plus SciDocs10k q0-q24 run, SciDocs q5 is the slowest query,
     SciDocs q14 has the highest stream refs/bytes, and SciDocs q11 has the
     highest exact score evaluations. This separation is important: the next
     optimization should be query-class/source aware, not a single wider
     stream materialization cap.
116. Query-class baseline targets: the pressure analyzer now emits
     `query_classes`, `representative_targets`, and copy-pasteable target guard
     commands. The current full q0-q24 pressure output selects
     `scidocs10k-trunc1536` q5/q11/q14 as the representative target set for
     latency-heavy, exact-evaluation-heavy, and stream-pressure-heavy coverage.
     A local targeted guard over q5/q11/q14 remains exact and full-oracle exact
     with mean latency about `5.22ms`, mean stream decode about `0.45ms`,
     `3492.67` decoded stream refs, `17977.00` decoded stream bytes, `22.67`
     matched labels, and no materialized stream prefetch. The run took about
     `393s` wall time, so it is a scheduler-change guard rather than an inner
     development loop.
117. Exact-eval-heavy scheduler prototype: `source_aware_verify_exact_eval`
     uses the same source-aware stream telemetry but, for broad over-cap
     queries that materialize no stream rows, jumps directly to the BM25 ladder
     budget instead of first running the promoted intermediate probe. It was
     first validated as an opt-in A/B scheduler and then folded into the
     primary `source_aware_verify` path behind the same narrow predicate; the
     explicit `source_aware_verify_exact_eval` name remains useful as a
     historical A/B alias. On the SciDocs10k q5/q11/q14 target guard it
     remains exact/full-oracle exact, reduces q11 expansions from `7` to `2`,
     and moves the target mean from about `5.22ms` to `5.05ms`. On full q0-q24
     pressure guards it remains exact/full-oracle exact on both Quora5k and
     SciDocs10k-trunc1536. Quora5k mean latency is about `2.45ms` versus the
     previous `2.62ms` baseline; SciDocs10k mean latency is about `3.53ms`
     versus the previous `5.06ms` baseline. The result is a positive scheduler
     prototype before it was folded into the primary scheduler.
118. Exact-eval-heavy repeat guard: a second full q0-q24 pressure pass used
     `source_aware_verify_exact_eval`, `stream_row_cap=0`, and `max_load1=24`
     on the local 24-core Mac. Quora5k remained exact/full-oracle exact with
     mean latency about `2.83ms` and stream decode about `0.063ms`; this is
     about `7.9%` slower than the current baseline latency but about `15.6%`
     faster on stream decode, so treat Quora latency as noisy in this run.
     SciDocs10k-trunc1536 remained exact/full-oracle exact with mean latency
     about `3.31ms` and stream decode about `0.142ms`; this is about `34.4%`
     faster than the current baseline latency and about `12.7%` faster on
     stream decode. This confirms the SciDocs exact-eval-heavy gain is
     repeatable, but it is still not enough evidence to make the prototype the
     default scheduler without another quiet repeat or another pressure
     dataset.
119. Third-dataset FiQA5k A/B: FiQA5k q0-q24 remained exact/full-oracle exact
     on both `source_aware_verify` and `source_aware_verify_exact_eval`.
     Baseline mean latency was about `2.42ms` with stream decode about
     `0.077ms`; exact-eval mean latency was about `2.64ms` with stream decode
     about `0.075ms`. The two runs had the same stop-reason distribution,
     expansions, and exact score evaluations, showing the exact-eval classifier
     did not trigger on ordinary FiQA pressure. A q22 targeted rerun confirmed
     the full-run latency gap was dominated by one noisy outlier: q22 was about
     `2.43ms` on baseline and about `2.35ms` on exact-eval, with identical
     telemetry. Use FiQA as a non-interference check, not as evidence that the
     exact-eval scheduler is broadly faster.
120. Primary scheduler fold-in: the exact-eval classifier now runs in
     `source_aware_verify` itself. The threshold is unchanged and still only
     fires for broad over-cap stream telemetry with enough matched labels and
     decoded block refs. `source_aware_verify_exact_eval` is retained as an
     alias for old A/B commands and artifact labels, not as a separate behavior
     target. The primary scheduler targeted guard stayed exact/full-oracle
     exact on SciDocs10k q0/q14/q23 with two exact-eval stop reasons and one
     ordinary source-aware stop, averaging about `2.91ms`. FiQA5k q22 stayed
     exact/full-oracle exact with the ordinary source-aware stop reason,
     averaging about `2.60ms`. The next broad validation should run full q0-q24
     on Quora5k and SciDocs10k-trunc1536 using `source_aware_verify` directly,
     not the alias.
121. Primary scheduler full pressure guard: `source_aware_verify` q0-q24 now
     passes exact/full-oracle exact on both Quora5k and SciDocs10k-trunc1536
     after the fold-in. Quora5k averages about `2.37ms` and keeps all queries
     on ordinary source-aware stop reasons, so the classifier does not perturb
     that workload. SciDocs10k-trunc1536 reports the expected five exact-eval
     stop reasons. Its raw mean was about `4.41ms`, but one q12 outlier at
     about `31.17ms` dominated the mean; a targeted q12 rerun measured about
     `3.12ms` with the same exactness and telemetry. Replacing that outlier
     gives an adjusted SciDocs mean of about `3.29ms` with median about
     `2.98ms`, consistent with the earlier exact-eval alias runs and still
     materially better than the old source-aware baseline around `5.06ms`.
122. Exact-eval preverify guard: instead of immediately materializing the
     exact-eval-heavy classifier's `4x` BM25 candidate set, the primary
     `source_aware_verify` path now starts from the existing `2x` BM25 seed and
     uses the BM25 tail bound to verify the deeper `4x` tail. On the local
     SciDocs10k-trunc1536 q0/q8/q11/q20/q23 pressure guard this remained
     exact/full-oracle exact and reduced the first 5-query mean from the
     previous fold-in artifact's about `3.30ms` to about `2.99ms`. q0/q8/q23 now stop at
     `source_aware_exact_eval_preverify_bm25_bound_verified`, with exact score
     evaluations dropping from `60/54/60` to `40/35/40`. q11 could not certify
     the `2x` seed and fell back to the ladder path with the same `59` exact
     evaluations as before. q20 fell back to the promoted path, reducing exact
     evaluations from `59` to `49` but with noisy latency. A formal guard rerun
     under higher machine load stayed exact/full-oracle exact with the same stop
     split and `44.6` mean exact score evaluations, but latency widened to about
     `3.88ms`; treat score-evaluation count as the stable signal for this
     iteration. FiQA5k q22 stayed exact/full-oracle exact on the ordinary
     source-aware path with about `2.08ms` mean latency and `39` exact score
     evaluations.
123. Exact-eval fallback split: preverify failures now distinguish narrow
     broad-stream tails from wider ordinary promoted cases using the matched
     label telemetry available before scoring. Narrow exact-eval failures jump
     directly to the `4x` fallback certificate, while wider failures still try
     the cheaper `3x` promoted path. On SciDocs10k-trunc1536 q11/q20 this keeps
     q20 on the promoted path (`49` exact evaluations) while moving q11 from
     the ladder path to
     `source_aware_exact_eval_fallback_bm25_bound_verified` (`59` exact
     evaluations, fewer expansions). The 5-query q0/q8/q11/q20/q23 guard stayed
     exact/full-oracle exact with mean latency about `3.07ms`; q0/q8/q23 kept
     the preverify stop reason. A broader Quora5k plus SciDocs10k-trunc1536
     q0-q24 guard also stayed exact/full-oracle exact. Quora5k did not trigger
     the exact-eval fallback and stayed on ordinary/promoted/half-vector stop
     reasons. SciDocs10k reported `3` preverify stops, `1` exact-eval fallback,
     `2` promoted stops, and `19` ordinary source-aware stops; mean exact score
     evaluations fell from the previous fold-in artifact's `42.28` to `39.52`.
124. Source-aware vector verification trim: the primary source-aware verifier
     now uses a `1x` vector verification prefix while keeping the older `2x`
     vector verifier for the historical lexical-biased path. This is an exact
     score-pressure optimization, not a broad stream materialization change.
     A targeted Quora5k q21 rerun stayed exact/full-oracle exact and reduced
     exact score evaluations from `38` to `29`. SciDocs10k-trunc1536 q11/q14/q20
     also stayed exact/full-oracle exact, reducing exact evaluations to
     `50/28/39` from the previous `59/38/49` shape. The full Quora5k +
     SciDocs10k-trunc1536 q0-q24 guard stayed exact/full-oracle exact on both
     cases. Mean exact score evaluations dropped from `38.92` to `29.52` on
     Quora5k and from `39.52` to `30.40` on SciDocs10k. End-to-end latency in
     the broad run remained noisy and should not be used as the primary signal
     for this change; internal phase timing stayed broadly similar while the
     exact scoring pressure decreased.
125. Repeat-stable pressure exploration: the source-aware pressure wrapper now
     supports `--repeat N`, running each case in isolated repeat directories
     and reporting mean, median, min, and max metrics. This is the default way
     to judge medium local experiments on a noisy development Mac. A 3-repeat
     Quora5k q15/q21/q24 guard stayed exact/full-oracle exact with mean
     latency about `2.33ms`, median about `2.32ms`, and stable mean/median
     exact score evaluations of `36`. A 3-repeat SciDocs10k-trunc1536
     q11/q14/q20 guard stayed exact/full-oracle exact with mean latency about
     `3.43ms`, median about `3.31ms`, and stable mean/median exact score
     evaluations of `39`. Two negative tuning checks were also resolved. First,
     reducing the primary source-aware vector verifier from `1x` to `0.5x`
     kept targeted exactness but did not reduce exact score evaluations on the
     pressure queries, so it was reverted to avoid unnecessary recall risk.
     Second, forced stream caps `128` and `512` on SciDocs10k q11/q20 both
     stayed exact/full-oracle exact but kept the same `44.5` exact-evaluation
     mean; cap `512` was slower than cap `128`. The next useful optimization is
     therefore not a smaller vector verifier or wider stream materialization,
     but a more selective source/layout that tightens threatened lexical tails.
126. Exact-eval BM25 prefix prebuild: exact-eval-heavy source-aware queries
     already need the deeper `4x` BM25 prefix for the preverify/fallback
     certificate. The scheduler now materializes that prefix before the first
     BM25 probe when the exact-eval classifier fires, so later certificate
     checks do not rebuild BM25 source order from the initial `2x` prefix. This
     does not change the accepted candidate set or any bound; it only removes
     repeated source-order work from the same query. A 3-repeat
     SciDocs10k-trunc1536 q11/q14/q20 guard stayed exact/full-oracle exact with
     stable mean/median exact score evaluations of `39`. q11, the direct
     exact-eval fallback case, improved from about `3.82ms` mean / `3.77ms`
     median to about `3.16ms` mean / `3.20ms` median, while its BM25 source
     phase fell from about `0.101ms` to `0.074ms`. The aggregate 3-query mean
     was noisy (`3.66ms` versus the previous `3.43ms`) because q14 had one
     outlier, but aggregate median improved to about `3.14ms`. A 3-repeat
     Quora5k q15/q21/q24 non-interference guard stayed exact/full-oracle exact
     with the same stop-reason split and stable exact evaluations of `36`.
127. Automation-phase scheduler sweep: the bounded automation pass used
     SciDocs10k-trunc1536 q5/q11/q14 and Quora5k q15/q21/q24 as the medium
     repeat guards. The current baseline stayed exact/full-oracle exact on
     both, with stable `36` mean/median exact score evaluations; SciDocs
     measured `3.525ms` mean / `3.644ms` median, and Quora measured `2.306ms`
     mean / `2.333ms` median. Tail-row upper prefetch batch `128` and `32`
     were both rejected: they preserved exactness but slowed the SciDocs guard
     to `4.321ms` and `4.642ms` medians without reducing exact evaluations.
     Direct-fallback label thresholds `16`, `24`, and `32` were also rejected.
     `16` moved q11 back to the ladder path, while `24` and `32` moved q20 to
     heavier direct fallback and raised q11/q20 exact evaluations from the
     baseline `44.5` to about `49.5`. Keep the current `64` prefetch batch and
     `20` direct-fallback label threshold. The next useful benchmark target is
     no longer coarse scheduler knobs; it is a more selective query-active
     field/term-aware source or physical layout that can reduce the threatened
     BM25 tail before exact scoring.
128. Field/term source selectivity diagnostic: the first analyzer for this
     phase is `scripts/analyze_bm25v_field_term_source_selectivity.py`. It
     compares normal source-union output with a forced BM25VC1 stream-prefetch
     output and reports tail rows, forced stream rows, decoded refs, exact
     score evaluations, and stop-reason changes. On SciDocs10k-trunc1536
     q11/q14/q20, forced stream prefetch with cap `4096` stayed exact but hit
     the cap for all three queries. The stream rows were about `91x`, `205x`,
     and `128x` larger than the baseline BM25 tail rows, while exact
     evaluations stayed `50/28/39`. This rejects using the existing broad
     BM25VC1 stream as a scheduler source. The next source must be tail-aware
     and ordered or bounded by per-label lexical upper rather than merely
     query-label-active.
129. Tail-compact physical-source candidate: the selectivity analyzer now also
     reports actual tail-row compact telemetry. This exposed a useful
     distinction: broad `BM25VC1` stream prefetch is too wide, but compact
     telemetry on the already-known BM25 tail has read-gain signal on q11 and
     q20. The candidate design is recorded in
     `BM25v_Tail_Compact_Source_Design.md`. The important benchmark rule is
     that this source must help prove or batch a known threatened tail window;
     it must not replace global BM25 order or introduce approximate early
     stops in exact/full-oracle guard runs.
130. Tail-compact segment-format prototype: `BM25VT1` now has a Python
     pack/validate/summary contract in `scripts/bm25v_segment_format.py` and
     roundtrip/corruption tests in `scripts/test_bm25v_segment_format.py`.
     This is a format checkpoint only. It should be benchmarked next through a
     C diagnostic reader before any scheduler integration. The performance gate
     stays the same: exact/full-oracle exact results, no exact-evaluation
     increase, q11/q20 tail-proof read-work reduction, and q14/Quora
     non-interference.
131. Tail-compact C diagnostic checkpoint: `scripts/bm25v_tail_compact_diag.c`
     now validates and summarizes `BM25VT1` from a segment file, with
     `scripts/test_bm25v_tail_compact_diag.py` covering Python/C parity on the
     small segment fixture. This remains diagnostic-only. The next benchmark
     should use the C reader to materialize selected label/block projections
     for threatened tails, then compare read work against the current global
     BM25 tail proof.
132. Tail-compact projection diagnostic: the same C reader now accepts an
     optional label CSV and emits sorted unique projected rows. This is still
     not a scheduler path. It is the controlled measurement hook for the next
     benchmark: compare projected rows for query-active labels with the
     scheduler's threatened tail rows, and only integrate if the projection is
     smaller without exactness or exact-evaluation regressions.
133. Source-union segment wiring: `--index-source-union-diagnostic` now emits
     `BM25VT1` alongside `BM25VB1`, `BM25VC1`, `BM25VR2`, `BM25VP1`, and
     optional full-vector metadata. A 256-document local PostgreSQL smoke
     passed with source-union exact match and visible `tail_compact_metadata`
     in the segment summary. This confirms the diagnostic path can build and
     inspect the new section before scheduler integration.
134. Tail-compact medium guard: SciDocs10k-trunc1536 q11/q14/q20 repeated
     three times with `source_aware_verify`, stream row cap `0`, and diagnostic
     `BM25VT1` segment emission. All runs were exact and full-oracle exact.
     Mean latency was about `3.469ms`, median latency about `3.595ms`, and
     mean/median exact score evaluations stayed `39`. This is the Stage 1
     guard for `BM25v_Tail_Compact_Automation_Plan.md`.
135. Tail-compact projection analyzer: kept source-union query outputs now
     retain per-query segment artifacts, and
     `scripts/analyze_bm25v_tail_compact_projection.py` uses the C
     `BM25VT1` reader to measure selected-label projection fanout. Use this
     before scheduler work to decide whether full-label projection is already
     selective enough or whether the next step needs explicit tail-window
     filtering.
136. Full-label `BM25VT1` projection rejection: the analyzer was run on
     SciDocs10k-trunc1536 q11/q14/q20. Exactness and full-oracle exactness
     remained true, but projection fanout was too broad: q11 projected `9942`
     rows for `45` tail rows, q14 projected `9913` rows for `20` tail rows,
     and q20 projected `9676` rows for `32` tail rows. Do not promote this
     shape into the scheduler. The next benchmarkable unit is a
     tail-window-filtered projection that uses exported or reconstructed
     threatened BM25 tail rows.
137. Reconstructed tail-window projection check: the projection analyzer now
     has an optional fixture reconstruction mode. On SciDocs10k-trunc1536
     q11/q14/q20 it rebuilt the query segment order and compared full-label
     `BM25VT1` projection with the reconstructed BM25 prefix window. Projection
     tail recall was `1.0` for all three queries: q11 `40/40`, q14 `20/20`,
     and q20 `30/30`. This keeps `BM25VT1` alive as a filtered helper
     candidate, but still rejects broad projection because extras remained
     near-corpus-sized.
138. C filtered-projection check: the diagnostic reader now accepts a row
     filter and reports filtered row/block/block-ref counts. This closes the
     current `BM25VT1` physical layout as not worth scheduler integration. On
     SciDocs10k-trunc1536 q11/q14/q20, filtered rows stayed covered, but the
     touched label-block refs were `268`, `189`, and `199`, respectively. That
     is about `6.7x`, `9.45x`, and `6.63x` the reconstructed tail-window row
     counts, so this layout would likely replace one proof cost with another
     broad label-block scan.
139. Tail-PQ ordering probe: `scripts/analyze_bm25v_tail_pq_probe.py` uses
     the C `BM25VP1` row-distance probe to compare ADC ordering with exact L2
     vector ordering inside reconstructed SciDocs10k-trunc1536 q11/q14/q20
     BM25 tails. The byte signal is strong (`64x` to `106.7x` less row payload
     than scalar code prefetch), but the ordering signal is mixed: q11
     Spearman `0.600`, q14 `0.203`, q20 `0.560`. Treat this as a possible
     ordering-only scheduler experiment, never as a skip/certification path.
140. Tail-PQ q0-q24 Go/No-Go: the expanded validation used Quora5k and
     SciDocs10k-trunc1536 q0-q24. The analyzer now reports offline
     prioritizer metrics for BM25 tail order, pure PQ ADC order, and rank-sum
     hybrid order. Both datasets remained `mixed_tail_pq_signal`. Quora5k had
     mean Spearman `0.702`, mean top-quarter recall `0.632`, and mean best
     exact-vector rank `10.84 / 4.40 / 6.40` for BM25/PQ/Hybrid. SciDocs10k
     had mean Spearman `0.631`, mean top-quarter recall `0.545`, and mean best
     exact-vector rank `15.00 / 5.60 / 9.48`. This is useful evidence for a
     future large-tail workload, but it is not enough to add a C scheduler hot
     path now because PQ can only reorder exact checks; it cannot skip or
     certify rows.
141. V1 source-aware regression checkpoint: the current V1 baseline is recorded
     in
     `docs/performance/reports/bm25v-v1-regression-20260506.md`.
     The checkpoint ran repeat-3 guards on SciDocs10k-trunc1536 q5/q11/q14
     and Quora5k q15/q21/q24 with `source_aware_verify`, stream row cap `0`,
     full-vector guard semantics, and load gating. Both cases stayed exact and
     full-oracle exact. SciDocs10k reported mean `3.717ms`, median `3.460ms`,
     and stable `36.0` mean/median exact score evaluations. Quora5k reported
     mean `3.760ms`, median `3.813ms`, and the same stable `36.0`
     mean/median exact score evaluations. This freezes the current scheduler
     baseline before the next tail-aware physical-source phase.
142. Tail-aware physical-source estimator checkpoint:
     `scripts/analyze_bm25v_tail_aware_physical_source.py` now estimates a
     `BM25VU1` row-window proof-block source from existing repeat-stable
     source-aware outputs. The current report is recorded in
     `docs/performance/reports/bm25v-tail-aware-source-20260506.md`.
     It consumed the repeat-3 SciDocs10k-trunc1536 q5/q11/q14 and Quora5k
     q15/q21/q24 V1 pressure summaries, preserved exact/full-oracle exact
     input status, and returned `prototype_estimator_next`. Mean estimated
     read gain was `28.333x` for SciDocs10k and `29.667x` for Quora5k, with
     mean compact-payload byte gain `67.931x` and `45.176x`. This is still
     diagnostic-only evidence. The next benchmarkable unit is a real
     `BM25VU1` segment prototype plus reader, not a scheduler hot path.
143. `BM25VU1` segment-format prototype checkpoint: the row-window
     proof-block source now has a Python segment-format contract in
     `scripts/bm25v_segment_format.py`, roundtrip/corruption coverage in
     `scripts/test_bm25v_segment_format.py`, a standalone C diagnostic reader
     in `scripts/bm25v_tail_aware_proof_diag.c`, and Python/C parity coverage
     in `scripts/test_bm25v_tail_aware_proof_diag.py`. The checkpoint report
     is recorded in
     `docs/performance/reports/bm25v-tail-aware-proof-segment-20260506.md`.
     The reader emits summary and row-window proof-block projections. This
     remains diagnostic-only; the next benchmark must materialize a medium
     artifact and compare actual C reader proof reads against current
     row-upper proof telemetry before any scheduler integration.
144. `BM25VU1` medium read-work checkpoint: source-aware guards were rerun
     with kept query outputs for SciDocs10k-trunc1536 q5/q11/q14 and Quora5k
     q5/q11/q14. The guard stayed exact and full-oracle exact on all six
     queries. `scripts/analyze_bm25v_tail_aware_proof_read_work.py` then read
     the real `BM25VU1` sections through `scripts/bm25v_tail_aware_proof_diag.c`.
     The current report is recorded in
     `docs/performance/reports/bm25v-tail-aware-proof-read-work-20260506.md`.
     The first block-overread projection was rejected, then the reader was
     corrected to direct fixed-offset row proof reads. The final decision is
     `candidate_medium_read_work_pass`, with mean row-read gain `1.438x`,
     mean proof payload `373.333` bytes, and estimated payload byte gain
     `92.359x`. This permits a guarded scheduler probe, not unconditional
     hot-path integration.
145. `BM25VU1` projection-guard checkpoint:
     `scripts/analyze_bm25v_tail_aware_guarded_probe.py` now turns the
     read-work evidence into a per-query use/fallback decision. The current
     report is recorded in
     `docs/performance/reports/bm25v-tail-aware-guarded-probe-20260506.md`.
     On the six-query medium checkpoint, all six queries pass the guard, so
     the simulation reports
     `projection_guard_ready_needs_vector_upper_payload`, total projection
     row-read gain `1.593x`, and estimated compact payload-byte gain
     `102.341x`. The guard requires exact source-union/full-oracle status, a
     present `BM25VU1` section, complete tail-row projection, and positive
     read-work gains. Any failed condition remains an immediate fallback to
     `source_aware_verify`. This is not yet a scheduler replacement because
     `BM25VU1` currently stores lexical-upper payloads, while the hot proof
     path needs query-dependent vector-upper code/error inputs. The next
     implementation step is vector-upper payload design for the same tail-row
     guard.
146. `BM25VU2` vector-upper input checkpoint:
     `scripts/bm25v_segment_format.py` now writes a diagnostic `BM25VU2`
     section with direct row projection of `(row_id, error, flags, code)`.
     `scripts/bm25v_tail_vector_upper_diag.c` reads that section and computes
     the same query-dependent vector upper bound shape used by the PostgreSQL
     hot proof path. `scripts/analyze_bm25v_tail_vector_upper_probe.py`
     evaluated the kept SciDocs10k-trunc1536 q5/q11/q14 and Quora5k
     q5/q11/q14 artifacts. The report is recorded in
     `docs/performance/reports/bm25v-tail-vector-upper-probe-20260506.md`.
     The six-query run stayed exact/full-oracle exact and covered every
     reconstructed tail row. The guard accepted 5/6 queries, fell back on one
     contiguous-tail query, and reported total row-read gain `1.593x` plus
     total payload-byte gain `1.574x`. This proves a guarded scheduler probe
     is worth implementing, but also proves the source must stay optional:
     unconditional use would regress at least the contiguous-tail case.
147. Guarded `BM25VU2` PostgreSQL hot path:
     `source_aware_verify_tail_vector_upper` is now an opt-in source-union
     scheduler. Existing schedulers do not initialize BM25VU2, so the stable
     path avoids the section lookup cost. On SciDocs10k q5/q11/q14 with
     repeat `5`, the scheduler stayed `3/3` exact and full-oracle exact,
     reduced vector-upper read rows from `29.33` to `19.00`, and removed
     overread rows from `10.33` to `0.00`. Mean latency was `1.826ms` versus
     `1.970ms` for `source_aware_verify` in the same local run. The caveat is
     that direct row reads increased read calls from `14.67` to `19.00`, so
     the path remains experimental until a batched/gather BM25VU2 layout closes
     that gap.
148. BM25VU2 row batching:
     the direct row reader first grouped adjacent BM25VU2 row records into one
     read. On the same SciDocs10k q5/q11/q14 guard, exactness and full-oracle
     exactness stayed `3/3`; read rows stayed `19.00`, overread stayed `0.00`,
     and read calls moved from `19.00` to `18.67`. A bounded-span follow-up
     allows small guarded overread and improves read calls to `16.33`, with
     `22.00` rows read and `3.00` overread rows. This is better than direct
     rows but still above the legacy `14.67` read calls. The next useful step
     is an offset/gather layout or physical row-order change.
149. BM25VU2 page-gather reader:
     the C hot path now gathers sparse BM25VU2 rows directly from shared
     payload pages instead of copying bounded spans. On the same SciDocs10k
     q5/q11/q14 guard, exactness and full-oracle exactness stayed `3/3`;
     requested vector-upper rows stayed `19.00`, overread moved to `0.00`, and
     page reads were `20.33`. Mean latency was `1.821ms` in this run. The path
     reduces payload waste, but sparse page fanout remains, so the next storage
     lever is still scheduler-order clustering or a gather-oriented section.
150. BM25VU3 scheduler-order gather section:
     the segment writer now emits an optional `BM25VU3` section with a dense
     row-to-slot map and vector-upper records stored in BM25 tail access order.
     The C scheduler prefers `BM25VU3`, falls back to `BM25VU2`, then falls
     back to the legacy code/error reader. On SciDocs10k q5/q11/q14,
     exactness and full-oracle exactness stayed `3/3`, requested rows stayed
     `19.00`, overread stayed `0.00`, and clustered record page reads dropped
     to `7.00`.
151. BM25VU3 split telemetry and repeat summary:
     the source-union explain path now separates row-to-slot map page reads
     from clustered vector-upper record page reads. A 3-sweep SciDocs10k
     q5/q11/q14 repeat, with 5 repeats per query, stayed exact/full-oracle
     exact in all sweeps. Total vector-upper page reads are `9.00`: `2.00`
     map pages plus `7.00` record pages. Mean latency across the three sweeps
     was `1.774ms` with median `1.801ms`; local load still makes latency a
     secondary signal, but the structural read metrics are stable. The next
     useful storage step is compressing or block-localizing the map, not
     another row-record gather variant.
152. BM25VU3 direct-slot map bypass:
     VU3 metadata is now versioned as `bm25v_tail_vector_upper_gather_v2`.
     The row-to-slot map uses adaptive slot width for fallback lookups, but
     the record offset intentionally stays at the old dense-u64 map boundary
     so record page clustering does not move. For BM25-tail prefetch, the C
     scheduler passes BM25 source-order slots directly into the VU3 gather
     reader and skips the map entirely. A 3-sweep SciDocs10k q5/q11/q14 repeat
     stayed exact/full-oracle exact in all sweeps. Total vector-upper page
     reads dropped from `9.00` to `7.00`: `0.00` map pages plus `7.00` record
     pages, with `19.00` requested rows and `0.00` overread rows.
153. BM25VU3 direct-slot tie-break hardening:
     wider validation exposed that direct slots are only safe when the VU3
     writer and the C BM25 source comparator use the same total order. SciDocs
     q0-q24 passed before this was visible, but Quora q0 caught the mismatch:
     equal BM25 upper-bound rows were sorted by row id in Python and by
     `doc_id` in C. The writer now uses `doc_id` as the tie-break. After the
     fix, Quora q0-q24 stayed `25/25` exact and full-oracle exact.
154. VU3 page-local opportunistic fill:
     the VU3 record reader now decodes other complete records from a payload
     page it already had to read and stores them in the vector-upper cache.
     This preserves semantics and reads no extra pages. The measured structural
     win is small: SciDocs q0-q24 record page reads moved from about `8.00` to
     `7.96`, with `4.00` overread rows. Quora q0-q24 stayed exact but still
     needed `9.36` record pages. This confirms page-local fill is an auxiliary
     cache behavior, not the next main physical layout.
155. Current post-VU3 fanout direction:
     row-to-slot map cost is closed on the BM25-tail hot path, and direct-slot
     correctness now holds across SciDocs and Quora. The remaining bottleneck
     is record page fanout. The next useful design should be field/term-aware
     or compact proof physical storage that avoids storing full BM25-order VU3
     records for rows that are unlikely to be requested.
156. Post-main-merge next-five exploration:
     `docs/performance/reports/bm25v-next5-postmerge-exploration-20260511.md`
     records the first guarded pass after merging current `main` into `bm25v`.
     It fixes the bm25v full-install SQL/symbol-export blockers, exposes
     `source_aware_verify_tail_vector_upper` through the pressure harness, and
     records medium Quora5k plus SciDocs10k exactness checks. The benchmark
     artifacts are stored under
     `docs/performance/data/diagnostics/bm25v-next5-*20260511.json`.
157. BM25VU4 active-gather follow-up:
     the same report now includes the VU4 follow-up. The source-union output
     exposes active-gather metadata and the pressure summary records active
     records/ratio. Focused Quora5k q0-q2 repeat `2` and
     SciDocs10k-trunc1536 q5/q11/q14 both stayed exact/full-oracle exact.
     Structural read metrics are the main signal: VU4 used `0` map reads and
     about `1.33` to `1.67` record reads on the focused sets, replacing the
     sparse VU3 fanout path with direct active compact records.
158. BM25VU4 q0-q24 validation:
     Quora5k q0-q24 and SciDocs5k q0-q24 both stayed exact/full-oracle exact.
     VU4 record reads averaged `1.160` on Quora5k and `1.040` on SciDocs5k,
     with zero map reads in both runs. The broad correctness gate passed, but
     the wall-clock cost shows the source-union harness still rebuilds
     query-specific segments too often. The next harness improvement should
     cache fixture loading and compacted generation construction inside one
     Python process.
159. In-process source-union batch harness:
     `scripts/benchmark_bm25v_source_union_batch.py` now loads fixture JSONL and
     builds the compacted generation once per case, then emits query-specific
     VU4 sections for each query. The pressure harness can enable it with
     `--batch`. Quora5k q0-q24 stayed exact/full-oracle exact with mean latency
     `2.033ms`, mean active-gather record reads `1.160`, zero map reads, and
     wall time `268.4s` versus the earlier database-reuse sweep's `458.7s`.
     The remaining broad-validation cost is therefore query-specific VU4
     metadata/segment emission, not repeated fixture loading.
160. Vector-hIVF static metadata cache:
     the batch harness now builds vector-hIVF shard payloads, record order,
     BM25 stats, field/term postings, PQ metadata, and full-vector metadata
     once per case. Per-query work still emits score tables, query projections,
     VU4 active-gather sections, and final segment bytes. Quora5k q0-q24 stayed
     exact/full-oracle exact with mean latency `1.912ms`, mean active-gather
     record reads `1.160`, zero map reads, and wall time `219.3s`. This is a
     second harness-speed improvement without changing the SQL/C query path.
161. Per-case source-union SQL context and active-only BM25VU4 sweep:
     the batch harness now creates extension/table/index state once per case
     and publishes each query-specific segment into that context, avoiding
     per-query table/index setup. It also reuses fused row scores between
     metadata emission and source-union payload construction, and caches the
     static segment body. An explicit `--active-gather-only` benchmark mode
     omits the full BM25VU3 gather section while retaining BM25VU4 active
     gather and static tail-vector-upper fallback. Quora5k q0-q24 stayed
     exact/full-oracle exact with mean latency `2.455ms`, mean active-gather
     record reads `1.160`, zero map reads, and wall time `117.5s`.
162. Active-only BM25VU4 cross-dataset validation:
     SciDocs5k q0-q24 and FiQA5k q0-q24 both stayed exact/full-oracle exact
     under the same active-only batch path. SciDocs5k averaged `2.534ms`
     query latency with active ratio `0.838`; FiQA5k averaged `2.784ms` with
     active ratio `0.812`. The pressure summary now carries batch timing
     breakdown columns so the bottleneck is visible without opening per-case
     JSON: SQL publish/setup remains the dominant cost at about `10s` to
     `13s` per query on these medium fixtures.
163. Split-publish estimator:
     the batch harness now records full/base segment bytes, query metadata
     delta bytes, and estimated publish-byte savings. Quora5k q0-q24 stayed
     exact/full-oracle exact while showing a `35MB` full segment versus only
     about `67KB` of query-specific metadata delta. This makes split-publish
     the next concrete API/harness target.
164. BM25VU5 compact-proof split overlay:
     the segment format, Python harness, and PostgreSQL/C source-union reader
     now support a query-local `BM25VU5` compact proof section. The path stores
     only the BM25 source-order prefix needed for the proof window and falls
     back to the older vector-upper readers when the compact prefix is
     insufficient. Quora5k q0-q24 repeat `3` stayed exact/full-oracle exact
     while reducing mean split-overlay payload from `44.55KB` with VU4 to
     `0.81KB` with VU5. The compact-proof section itself was `732B` with `40`
     proof rows on the 5k fixtures. SciDocs5k q0-q24 repeat `3` also stayed
     exact/full-oracle exact with the same `0.81KB` overlay shape. A
     short-prefix fallback smoke with prefix multiplier `1` stayed exact,
     confirming that partial compact proofs are safe.

The first benchmark should prove:

- exact fused oracle can run on a medium dataset;
- current SQL/C hybrid candidate-window path has measurable overhead;
- fixed candidate windows can miss exact fused top-k under constructed cases;
- repeated runs are stable enough to guide engineering decisions.

## Go / No-Go Gate For BM25v Implementation

Proceed to BM25v internal fusion only if the benchmark/oracle harness can:

- compute exact fused top-k on Tier 0 and Tier 1;
- reproduce current BM25 performance baselines;
- measure vector recall against exact or provided ground truth;
- compare candidate-window hybrid against exact fused oracle;
- detect false pruning;
- verify that any compressed vector-bound executor reports zero certification
  failures before it is promoted into a physical design;
- emit stable JSON artifacts;
- run a repeated local comparison against `main`.

If this gate is not met, implementation work would be premature.

The current engine-exploration closeout is
[BM25v_Engine_Exploration_Closeout.md](docs/research/bm25v/BM25v_Engine_Exploration_Closeout.md).
It records the accepted source-union / active-gather split-overlay baseline,
the rejected scheduler and layout directions, and the next gate for entering a
mainstream implementation phase.
