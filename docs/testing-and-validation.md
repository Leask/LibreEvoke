# Testing And Validation

Validation is layered so a green model or scorer test cannot hide an invalid
PostgreSQL lifecycle.

## Build

```bash
make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config -j4
make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config install
```

The build must complete without compiler warnings introduced by the change.

The SQL regression also runs correctly against both optional BM25 cache modes.
Eventual assertions accept either a bounded backend-local overlay or a resident
shared holder that has deferred publication; exact visibility is required after
explicit convergence. This prevents the installed-server test result from
depending on whether the postmaster configured the optional BM25 shared arena.

## Static Product Contract

```bash
python3 scripts/test_product_convergence_inventory.py
```

This gate requires:

- one public `ii42_search(...)` route;
- one `ii42_index_status(...)`, maintenance, and `ii42_index_drop(...)`
  lifecycle;
- no active sidecar reloptions or scheduler bridge;
- no product documentation that instructs applications to publish a corpus;
- one current shared-runtime contract for semantic encoding.

## Unified Lifecycle Smoke

```bash
python3 scripts/test_p2_mutable_lifecycle_smoke.py \
    --model-path /path/to/model-checkout \
    --mixed-soak-cycles 10 \
    --concurrent-crud-cycles 8 \
    --concurrent-readers 4 \
    --concurrent-writers 2 \
    --soak-queries 100 \
    --output /tmp/ii42-unified-lifecycle.json
```

To bind the result to a staged source build instead of the currently installed
extension, provide both `--extension-libdir` and
`--extension-control-dir`. The script rejects a partial staged binding and
records the resolved library and control roots in the JSON report.

The smoke starts a fresh PostgreSQL 18 instance with `ii42` preloaded and uses
a real model checkout. The concurrent phase runs independent reader, writer,
and maintenance backends against the same unified index, then requires the
runtime queue and shared cache to drain before final generation validation. It
validates:

1. `CREATE INDEX ... WITH (sae = true)` publishes an identity map and one
   merged lexical/model posting section under an atomic generation manifest;
2. the SAE primary section has zero exact-BM25 payload bytes;
3. no side generation or registry, overlay, debt, or identity relation is
   created;
4. an ordinary product role queries through `ii42_search(...)`;
5. exact-BM25 SRFs and operators reject SAE indexes instead of using a hidden
   second payload;
6. realtime `INSERT` and indexed-column `UPDATE` publish complete unified delta
   records and are searchable, while top-level and savepoint rollbacks remain
   hidden by heap MVCC and leave only reclaimable physical debt;
7. a non-indexed HOT update keeps the generation stable and resolves its old
   indexed TID to the current visible tuple;
8. committed `DELETE` is hidden immediately even before retirement statistics
   converge;
9. `VACUUM` pins one generation while it visits the authoritative document
   directory and bounded linked L0, applies PostgreSQL's deadness callback, and
   publishes bounded COW retirements; a recycled CTID cannot revive the retired posting, and
   UPDATE/DELETE scores and rank then match a fresh `REINDEX` oracle exactly;
10. `REINDEX` preserves the rounded ranking digest;
11. a failed model rebuild preserves the complete previous generation;
12. eventual writes append exact lexical-pending records with zero foreground
    model inference, then complete semantic postings in bounded maintenance
    batches before compaction, all in the same relation-owned unified delta;
    with maintenance deliberately blocked, 4,096 pending records remain
    lexical-visible without inference and the next write fails with SQLSTATE
    `54000` at the reported admission limit;
13. preload warms relation-owned unified pages and invalidates its marker on
    generation replacement;
14. BM25-only indexes hide rolled-back top-level and savepoint writes, then
    fold their dead index debt on the next exact query without false hits;
15. cold and immediate-crash PostgreSQL restarts preserve readiness and
    ranking for non-empty logged indexes in both modes;
16. a released savepoint appends its encoded mutations once during top-level
    pre-commit;
17. `ii42_index_drop(...)` removes only the index and its payloads;
18. deterministic full-text windows retrieve tail-only markers, one-window
    inputs retain parity, and oversized inputs fail explicitly;
19. realtime changed SAE rows are encoded exactly once at mutation time;
    eventual changed rows perform zero foreground inference and exactly one
    applicable background completion, while healthy compaction performs zero
    document inference;
20. explicit `REINDEX` re-encodes every live document;
21. delta results match the full-overlay oracle, compaction, and full
    `REINDEX` within the documented float32 score tolerance;
22. realtime 96-row `INSERT ... SELECT` and 64-row COPY use bounded
    multi-document runtime batches while application queries remain
    single-text;
23. automatic reconciliation may race a state sample, but either the exact
    delta or its atomically published replacement must satisfy the same result
    oracle;
24. 68 caught multi-row write failures inside one outer transaction leave no
    pending mutation context, row, delta record, or generation change, and
    backend memory remains within a 2 MiB bounded-growth gate;
25. an oversized second row after one valid row was physically appended leaves
    no visible row or pending mutation context, while preserving exactly one
    reclaimable delta/debt record;
26. after `CHECKPOINT`, the owning metapage and active delta page have the same
    nonzero LSN, proving their bytes and counters were emitted by one Generic
    WAL action;
27. a deterministic online-maintenance pause fixes the build snapshot, then a
    concurrent writer advances the linked-L0 frontier while an older root is
    pinned. The old reader excludes the later record, a new reader includes it,
    both match the full-overlay oracle across fast restart, and maintenance
    converges to zero debt with a bounded page plateau;
28. a deterministic BM25 lightweight-fold pause permits a normal writer to
    commit during the build, rejects the stale publication with `meta_changed`,
    and preserves every physical TID not authorized for reclamation by a VACUUM
    tombstone. An open writer produces `lock_busy`; old snapshots retain their
    old tuple version until snapshot end plus VACUUM; cold restart, crash
    restart, and full `REINDEX` remain exact;
29. a deterministic semantic-reader pause pins the relation, generation barrier,
    manifest root, and exact linked-L0 identity as one read surface. Concurrent
    online publication returns `lock_busy`, leaves the root unchanged,
    and produces the same query digest; a later maintenance attempt converges.

Any failed gate is a product failure, not a known-warning baseline.

The focused transaction and writer gates are:

```bash
python3 scripts/test_transactional_delta_lifecycle.py \
    --model-path /path/to/model-checkout

python3 scripts/test_same_index_writer_concurrency_temp_pg.py \
    --model-path /path/to/model-checkout

python3 scripts/test_eventual_semantic_maintenance_fairness.py \
    --model-path /path/to/model-checkout
```

The first is a 21-gate BM25-and-SAE transaction suite. It covers
commit-prepared, rollback-prepared, deterministic late-pre-commit failure,
old/new statement snapshots, savepoint rollback, non-HOT `indexUnchanged`,
NULL and oversized transitions, append-only callback publication, restart,
VACUUM-only physical reclamation, and zero-debt convergence. Neither
`PRE_COMMIT` nor `PRE_PREPARE` may publish a descendant manifest.

The second runs eight semantic writers, eight readers, maintenance, and VACUUM
together, then alternates four insert/delete-compaction cycles. It requires
exact normal/oracle results, zero final debt, and a physical relation size that
plateaus within two active generation footprints. Before that stress phase, it
also forces the no-prefix online tail-handoff fallback, restarts PostgreSQL
with the carried tail active, and proves exact counters, visibility, and
subsequent reclamation.

The fairness gate also holds maintenance locks across durable writes and a
postmaster restart. With no new query or DML wakeup, catalog reconciliation must
drain four eventual SAE indexes, one realtime SAE index, and one realtime BM25
index. This proves that volatile work-hint loss does not strand any automatic
consistency policy after restart.

The focused concurrency smoke verifies that the canonical `ii42_search(...)`
route remains bounded while another transaction holds unrelated row locks:

```bash
python3 scripts/test_unified_query_concurrency_smoke.py \
    --dbname contrib_regression
```

## Unified Delta Cache Acceptance

The production delta gate compares every result with the explicit test-only
full-overlay oracle, then measures the exact shared-cache path. The oracle is
superuser-only and must never be enabled by an application role:

```bash
python3 scripts/benchmark_unified_delta_cache.py \
    --model-path /path/to/model-checkout \
    --base-docs 4096 \
    --levels 0,1,32,256,1000 \
    --warm-runs 101 \
    --performance-trials 5 \
    --concurrency 32 \
    --expect-delta-cache \
    --enforce-performance-gates \
    --full-overlay-baseline /path/to/full-overlay.json \
    --output /tmp/ii42-unified-delta-acceptance.json
```

This gate requires exact top-k/TID order and `1e-6` score parity, zero base
full scans with a delta, at most `1.03x` base-only p95, at most `1.15x` p95 for
delta 1-32, at most `1.30x` at the threshold, and at least `10x` speedup over
the former full overlay. Live and compacted indexes use independent connections
with alternating paired-trial order. The gate also requires a background
publisher to restore one exact shared cache before all 32 cold backends attach,
plus exact cold/warm reconstruction after restart.

Retained query memory is checked independently:

```bash
python3 scripts/check_unified_delta_memory_scaling.py \
    --model-path /path/to/model-checkout \
    --base-docs 256,1024,4096 \
    --delta-docs 32 \
    --warm-runs 25 \
    --output /tmp/ii42-unified-delta-memory.json
```

The benchmark always runs SAE with the required shared runtime and arena. It
asserts zero foreground unified-cache builds and zero overlay full scans. Its
small-arena pressure case also verifies that an oversized mutable cache records
a dedicated admission miss, schedules compaction, and remains searchable after
convergence without leaving an oversized resident entry.

## Core And Resident Regressions

Run the repository's PostgreSQL regressions against isolated temporary
instances. BM25 core coverage includes its zero-configuration cache tiers;
model-backed coverage uses the required shared runtime tests and exact resident
query parity. This also avoids testing a library already resident in a
long-lived PostgreSQL server:

```bash
python3 scripts/test_extension_regression_temp_pg.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin
```

`make installcheck` remains suitable for a fresh CI cluster. On a developer
machine it may connect to a long-lived server whose preloaded `ii42` library
cannot be replaced without a restart, so it is not the preferred local gate.

Preload lifecycle coverage separates the current convergent root from the
legacy decoded-payload compatibility tier:

```bash
python3 scripts/test_shared_preload_lifecycle_closure.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_shared_preload_auto_preload.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_shared_preload_generation_cache.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_shared_preload_generation_rollout.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

The first two require fresh v3 roots to prewarm relation pages through
PostgreSQL shared buffers and retain only exact-root markers in the II-42
registry. The latter two explicitly build test-only legacy v2 indexes and cover
arena payload admission, pressure eviction, active-reader pinning, and obsolete
generation reclamation. A v3 base root must never produce a DSM admission miss
merely because its physical relation is larger than the II-42 arena.

## Python And Shell Checks

```bash
python3 -m compileall -q scripts tests

find scripts packaging \
    -type f -name '*.sh' -print0 \
    | xargs -0 -n1 bash -n

git diff --check
```

The release gate checks every active Python module and shell runner, not only
files modified in the current patch.

## Extension Schema Placement

Verify fresh and explicitly version-pinned installation in a non-`public`
schema, plus the intentional non-relocatable guard, in an isolated cluster:

```bash
python3 scripts/test_extension_schema_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin
```

## Product Maturity Suite

```bash
python3 scripts/run_product_maturity_suite.py \
    --package-root /path/to/staged/package \
    --source-package-root /path/to/psql_bm25s-package \
    --model-path /path/to/model-checkout \
    --skip-benchmark \
    --output /tmp/ii42-product-maturity.json
```

The suite requires both the current staged package and an internally
consistent historical `psql_bm25s` package. It runs the supported source-table
migration in the same result set as the unified lifecycle, runtime-service,
immediate-crash, and pending write/delete recovery gates. Historical II-42
generation-publication and sidecar tests are research archaeology, not product
acceptance.

Before running any database step, the suite requires `BUILD-INFO.txt` to name
the clean current source commit and pinned ONNX Runtime version. It also checks
the packaged README, project license, ONNX Runtime license, extension binary,
control file, install SQL, and bundled runtime. The same package fingerprint
must remain installed before and after the suite.

The physical-replication smoke runs BM25-only and model-backed indexes through
all CRUD operations on the primary. It requires WAL replay to preserve one
atomic generation, document counts, exact native ranking results, REINDEX
filenode replacement, and final index drop on the standby. Both index modes
must independently exercise `INSERT`, indexed-column `UPDATE`, and `DELETE`;
testing one mutation family through each mode is not sufficient.

`--temp-root` may be any writable directory, including a previously absent or
long path. Cluster data and logs remain below that root; the smoke allocates a
short-lived Unix-socket directory separately so PostgreSQL socket path limits
do not make a valid workspace unusable.

The only historical compatibility gate is source-table migration from an
internally consistent `psql_bm25s` package. It installs II-42 in a separate
schema, keeps both indexes queryable during concurrent build, verifies exact
BM25 identity and score parity, tests rollback before cutover, applies CRUD
through both indexes, and removes the old extension only after validation:

```bash
python3 scripts/test_psql_bm25s_source_migration_smoke.py \
    --source-package-root /path/to/psql_bm25s-package \
    --extension-libdir /path/to/ii42-stage/pkglibdir \
    --extension-control-dir /path/to/ii42-stage/sharedir \
    --output /tmp/ii42-source-migration.json
```

This test does not load an old II-42 catalog or payload. A mismatched
`psql_bm25s` control/SQL/binary installation is rejected before migration.
When the current staged paths are provided, both options are mandatory and the
temporary cluster loads the candidate II-42 binary and catalog directly rather
than accepting a separately installed system copy. The full maturity suite may
omit them only after its package preflight proves the installed and staged
artifacts byte-identical.

The runtime-service smoke also forces `work_mem = '64kB'` for a 4,096-document
model-backed `CREATE INDEX` and `REINDEX`. It requires an atomic generation,
unchanged document count, a rotated generation id after rebuild, successful
native query results, and `rebuild_builder=semantic_stream`. This is the
regression gate for bounded semantic sorting and streamed publication.

## Performance

Performance validation must separate:

- BM25-only query throughput;
- `sae = true` query encoding and native posting traversal;
- `CREATE INDEX` and rebuild encoding cost;
- single-text versus build-batch atom/weight parity;
- runtime runs, encoded texts, average build batch, and inference wall share;
- realtime commit latency;
- eventual convergence latency;
- resident and cold-start memory.

Use the same schema and `ii42_search(...)` call shape for both index types.
Avoid benchmark-only publication paths that applications cannot use.
The product benchmark also verifies that build batches exceed one while the
subsequent `ii42_search(...)` phase retains one encoded text per runtime run.
Benchmark PostgreSQL work directories are removed after shutdown by default;
use `--keep-pg` only when the complete diagnostic cluster must remain running.

Provider validation must cover both capability and model compatibility.
Availability-only fixtures are insufficient: `auto` must fall back to CPU for
a checkout validated only on CPU, and an explicit unvalidated accelerator must
fail without terminating PostgreSQL.

## Native Qrels

Quality evaluation must query relation-owned indexes through `ii42_search` and
join results back to the corpus table by TID. The document identifier column is
explicit because product tables commonly use either `id` or `doc_id`:

```bash
python3 scripts/evaluate_ii42_native_qrels.py \
    --dsn 'host=/path/to/socket port=55432 dbname=postgres' \
    --dataset scifact \
    --schema bench \
    --table docs \
    --id-column id \
    --index bm25=bench.docs_body_ii42_idx \
    --index p2=bench.docs_body_semantic_idx \
    --queries-jsonl /path/to/queries.jsonl \
    --qrels-json /path/to/quality_qrels.json \
    --k 1000 \
    --output-json /tmp/scifact-native-qrels.json
```

The evaluator rejects sidecar-owned, non-atomic, invalid, or non-query-ready
indexes. A sampled/shared candidate surface is a canary, not a substitute for
the official full corpus.

### Batch Encoding Reference Gate

The 2026-07-19 CPU gate used the production P2 compiler checkout on
`spark-1` with 10,000 synthetic documents. The only manifest difference
between runs was `runtime_parameters.max_batch_size`.

| Measurement | Batch 1 | Batch 32 |
| --- | ---: | ---: |
| Unified index build | 110.420 s | 63.130 s |
| Runtime inference | 98.818 s | 61.376 s |
| Runtime requests | 10,000 | 313 |
| Average build batch | 1.000 | 31.949 |
| Runtime failures/recoveries | 0 / 0 | 0 / 0 |
| Index bytes | 5,832,704 | 5,832,704 |
| Query average batch | 1.000 | 1.000 |

This is a `1.75x` end-to-end build improvement. Single-versus-batch atom
comparison had zero mismatches, and sampled native query rows were unchanged.
The query phase remained one text per runtime run in both cases, which is a
hard product invariant rather than an optimization target.

The corresponding 10,000-document eventual-consistency lifecycle gate measured
an 8.9 ms foreground CRUD/VACUUM command sequence, about 21.3 s for
convergence, and
21.5 s for `REINDEX`. Batch encoding improves full-build throughput. P2.2 adds
the separately validated relation-owned unified delta for incremental writes;
bulk DML also uses bounded mutation batches, while query encoding remains
immediate.

These values are CPU-only. The P2 checkout is validated for
`CPUExecutionProvider`, so they make no CUDA throughput claim.

## Convergent Retirement Statistics Gate

`scripts/test_convergent_segment_read_smoke.py` includes a differential
UPDATE/DELETE fixture for convergent v3. Before `VACUUM`, it requires the live
business-ID set to match a fresh `REINDEX` oracle while preserving measurable
score drift from still-unretired tuple versions. After
`VACUUM (INDEX_CLEANUP ON)`, it requires exact business-ID, rank, and score
parity for multiple terms. This prevents an accidental return to a
whole-table query overlay while enforcing the documented
`vacuum_convergent` boundary.

`scripts/test_convergent_vacuum_frontier_smoke.py` extends this gate beyond the
131,072-record linked-L0 hard frontier. It creates 140,000 documents, injects an
error after the first 65,536-record document-COW batch, and requires the partial
publication to remain exact, bounded, independently sealable, resumable, and
restart-safe. The completed VACUUM may expose at most one active or pending
sequence fence before maintenance seals it; it must never emit one retirement
record per document. Both convergent tests are mandatory staged-package steps
in `scripts/run_product_maturity_suite.py`.
