# Experimental BM25v

BM25v is the experimental integrated BM25/vector index line. The current
productization target is Source-Union V0: one PostgreSQL-owned immutable
generation stores the vector source, lexical row source, document mapping, and
metadata required to produce an exact fused top-k result.

This page documents the current engineering surface. It is intentionally small:
build a generation from a PostgreSQL table, publish it into a `USING bm25v`
index relation, query it through the product-shaped wrappers, and inspect the
stored generation. Research-only scheduler and fused-frontier knobs remain out
of the user-facing path.

## Status

BM25v is experimental. The supported development baseline is:

- Source-Union V0 execution.
- One vector field per BM25v index.
- One or two text fields per BM25v index.
- `l2` vector distance.
- Vector source/index precision policy with `f32` as the default maximum index
  precision and exact rerank enabled by default.
- PostgreSQL-owned immutable generations.
- Exact fused rerank as the final ranking truth.

The current readiness gates are recorded in
[BM25v Productization Readiness](../BM25v_Productization_Readiness.md). The
field/term fused-frontier line remains research-only because its correctness is
good but its row materialization is not yet competitive with Source-Union V0.

## Storage Shape

A BM25v index is a normal PostgreSQL index relation using the experimental
`bm25v` access method. A published generation owns:

- `BM25VP2`: RQ-affine vector candidate order metadata used by the current
  default Source-Union V0 scheduler.
- `BM25VP1`: scalar-bound/PQ vector candidate metadata retained as certified
  fallback for older generations and diagnostics.
- `BM25VX1`: vector field declaration metadata, including source precision,
  index precision, exact policy, metric, and owned vector sections.
- `BM25VQ1`: generic q4/q8 affine-quantized vector payload used by diagnostic
  lower-precision vector-source gates.
- `BM25VR2`: query-independent lexical row scoring data.
- `BM25RW1`: lexical row block-upper metadata.
- `BM25VV1`: full-vector exact rerank payload.
- document-id mapping and generation metadata.
- optional diagnostic layout sections used by the engineering harness.

`BM25VS1` score-table paths and external segment-file scanners are diagnostic
bridges. They should not be treated as product API.

## Build From A Table

The current build bridge is a repository script:

```bash
python3 scripts/bm25v_build_index_from_table.py \
  --dsn 'dbname=mydb' \
  --source-table public.documents \
  --index-name documents_bm25v_idx \
  --storage-table public.documents_bm25v_storage \
  --doc-id-column id \
  --text-field title \
  --text-field body \
  --vector-field embedding \
  --vector-source-precision auto \
  --vector-index-precision auto \
  --dimensions 256 \
  --summary-output /tmp/documents-bm25v-build.json
```

The helper creates the storage table and `USING bm25v(segment)` index if they
do not already exist, creates the `psql_bm25s` extension when needed, builds an
immutable Source-Union V0 segment, and publishes that generation into the index
relation.

The default build profile is `product`. It emits only the Source-Union V0
runtime sections and omits frontier/tail research metadata. Use
`--segment-profile diagnostic` only when reproducing engineering-harness
experiments that explicitly need those diagnostic sections.

In V0, `CREATE INDEX ... USING bm25v` is a storage relation for immutable BM25v
generations. It is not yet an AM-native heap-table build path over
`public.documents`. The source table is read by the build script, and
application queries join back to the source heap through the captured `ctid`.

The vector field may be returned by PostgreSQL as a numeric array or as a
comma-separated bracketed value such as `pgvector` text output. The build helper
parses it into `real[]`-like values before constructing the generation.

Vector source precision and index precision are separate. The default is
`--vector-source-precision auto`, `--vector-index-precision auto`, and
`exact=true`. Automatic source inference recognizes common PostgreSQL,
pgvector, and VectorChord-style type names:

| Source type | Inferred source precision | Default index precision |
|---|---|---|
| `double precision[]`, `float8[]` | `f64` | `f32` |
| `real[]`, `float4[]`, `vector` | `f32` | `f32` |
| `halfvec` | `f16` | `f16` |
| `rabitq8` | `q8` | `q8` |
| `rabitq4` | `q4` | `q4` |

The index precision cannot exceed the source precision. `f64` sources default
to `f32` inside the index because more than 32-bit precision is not useful for
the current BM25v search path. Use `--no-vector-exact` only for diagnostics;
the product path keeps `BM25VV1` exact rerank payloads.

The helper performs early validation before publishing:

- vector dimensions must be fixed and divisible by `--pq-subvectors`;
- `--pq-centroids` must not exceed the source row count;
- repeated builds pick the next visible generation id unless
  `--generation-id` is explicitly supplied;
- text fields must be unique and cannot overlap the vector or document-id
  field;
- vectors must be non-empty and finite;
- explicit document ids must be unique and non-negative.

Text-field mapping in V0 is fixed:

- the first `--text-field` maps to the BM25v `title` field;
- the second `--text-field`, when present, maps to the BM25v `body` field.

V0 accepts at most two text fields. Broader field declaration belongs to the
future product DDL design.

## Build / Inspect / Rebuild Lifecycle

The V0 lifecycle is explicit and generation-based:

1. Run `scripts/bm25v_build_index_from_table.py` against the source heap table.
2. The helper validates fields, vectors, document ids, and heap TIDs.
3. It writes a new immutable generation and publishes it into the bm25v storage
   index.
4. New scans use the visible generation after commit.
5. Rerunning the helper publishes a newer generation. Existing old generations
   remain storage history until compacted.

Inspect the active generation after every build:

```sql
SELECT *
FROM psql_bm25s_bm25v_index_inspect(
    'documents_bm25v_idx'::regclass
);

SELECT *
FROM psql_bm25s_bm25v_index_layout_inspect(
    'documents_bm25v_idx'::regclass
);
```

The build helper also writes `publish_inspect` into the JSON summary. Treat a
missing visible generation, wrong dimensions, wrong base record count, or
unexpected payload-page count as a failed build.

Rebuild is intentionally the same operation as build:

```bash
python3 scripts/bm25v_build_index_from_table.py \
  --dsn 'dbname=mydb' \
  --source-table public.documents \
  --index-name documents_bm25v_idx \
  --storage-table public.documents_bm25v_storage \
  --doc-id-column id \
  --text-field title \
  --text-field body \
  --vector-field embedding \
  --dimensions 256 \
  --summary-output /tmp/documents-bm25v-rebuild.json
```

After a rebuild, rerun `psql_bm25s_bm25v_index_inspect(...)` and verify that
`visible_generation_id` increased and `base_records` matches the source table
snapshot used by the helper.

Compact only after readers no longer need old generations:

```sql
SELECT psql_bm25s_bm25v_index_compact(
    'documents_bm25v_idx'::regclass
);
```

The product gate should validate both cold and warm query latency with
`psql_bm25s_bm25v_explain(...)`. A dedicated BM25v prewarm API is not part of
V0 yet; if a workload needs connection-pool warmup, use a representative
read-only explain/query smoke during application startup and measure the
resulting cold/hot difference.

## Query

Use the product-shaped wrapper:

```sql
PREPARE bm25v_query(real[], text[], real[]) AS
SELECT *
FROM psql_bm25s_bm25v_query(
    'documents_bm25v_idx'::regclass,
    $1,
    $2,
    ARRAY['title', 'body']::text[],
    $3,
    1.0,
    32.0,
    100
);

EXECUTE bm25v_query(
    ARRAY[0.01, 0.02, 0.03]::real[],
    ARRAY['neural', 'retrieval']::text[],
    ARRAY[2.0, 1.0]::real[]
);
```

The query vector must have the same dimension as the indexed vector field. The
short vector above is only a compact example.

For application reads, join the result rowset back to the source table through
the captured heap `ctid`:

```sql
SELECT
    d.id,
    d.title,
    q.rank,
    q.score,
    q.bm25_score,
    q.vector_score
FROM psql_bm25s_bm25v_query(
    'documents_bm25v_idx'::regclass,
    ARRAY[0.01, 0.02, 0.03]::real[],
    ARRAY['neural', 'retrieval']::text[],
    ARRAY['title', 'body']::text[],
    ARRAY[2.0, 1.0]::real[],
    1.0,
    32.0,
    100
) AS q
JOIN documents AS d ON d.ctid = q.ctid
ORDER BY q.rank;
```

`ctid` is a heap-location identity, not a stable application id. Rebuild and
republish the BM25v generation after table rewrites such as `VACUUM FULL`,
`CLUSTER`, or application-level table rebuilds that can move heap tuples.

The function returns:

| Column | Meaning |
|---|---|
| `doc_id` | Application document id carried by the generation. |
| `ctid` | Heap TID captured by the V0 builder. This is `NULL` for older or diagnostic generations without `BM25VI1` heap TID map metadata. |
| `rank` | One-based rank after exact fused rerank. |
| `score` | Final fused score. |
| `bm25_score` | Weighted BM25 component used in the fused score. |
| `vector_score` | Weighted vector component used in the fused score. |
| `generation_id` | Immutable generation used by the scan. |

The wrapper fixes the internal scheduler to the current Source-Union V0
`source_aware_verify_rq_affine` default. It keeps the same exact rerank surface
as `source_aware_verify`, but uses generation-owned `BM25VP2` RQ-affine vector
codes to reduce full-vector payload reads before vector-source ordering. If a
generation does not contain `BM25VP2`, the diagnostic path falls back to the
certified scalar-bound vector source. Use BM25 and vector weights to control
the fused ranking; do not rely on diagnostic scheduler constants. The current
BEIR15 product-index calibration uses BM25 weight `1.0`, vector weight `32.0`,
title field weight `1.5`, body field weight `1.0`, and BM25 pivot `8.0`.

## Explain

Use the JSON explain wrapper when validating a workload:

```sql
PREPARE bm25v_explain(real[], text[], real[]) AS
SELECT psql_bm25s_bm25v_explain(
    'documents_bm25v_idx'::regclass,
    $1,
    $2,
    ARRAY['title', 'body']::text[],
    $3,
    1.0,
    32.0,
    100
);

EXECUTE bm25v_explain(
    ARRAY[0.01, 0.02, 0.03]::real[],
    ARRAY['neural', 'retrieval']::text[],
    ARRAY[2.0, 1.0]::real[]
);
```

The JSON payload includes source-union telemetry such as result count, exact
rerank count, vector and BM25 candidate counts, source multipliers, stop reason,
payload pages, and timing counters. It is the preferred way to verify whether a
BM25v query is using the Source-Union V0 path.

## Inspect And Compact

Useful operational helpers:

| Function | Purpose |
|---|---|
| `psql_bm25s_bm25v_index_inspect(index_name)` | Inspect the metapage and visible generation pointer. |
| `psql_bm25s_bm25v_index_layout_inspect(index_name)` | Inspect visible generation layout metadata. |
| `psql_bm25s_bm25v_index_compact(index_name)` | Rewrite the visible generation into a compact relfilenode and reclaim unreachable pages at commit. |

Rebuild by rerunning `scripts/bm25v_build_index_from_table.py`. The helper
publishes a new immutable generation and records `publish_inspect` in the JSON
summary so callers can verify `visible_generation_id`, dimensions, base record
count, and payload pages after the commit.

## Not Public API

The following surfaces are intentionally excluded from the product-shaped BM25v
path:

- external file-path segment scanners;
- `bytea` segment scanners;
- fused-frontier variants;
- source scheduler constants;
- `BM25VS1` score-table paths;
- field/term frontier diagnostics;
- fixed seed counts, prefix multipliers, and other research knobs.

They may remain SQL-visible while the engineering harness is active, but they
are diagnostics rather than application API.

## Current Limits

- No AM-native heap `ambuild` path yet; the build bridge is script-driven.
- No mutable realtime maintenance path yet; rebuild publishes a new immutable
  generation.
- One vector field, one or two text fields, and `l2` distance only.
- q4/q8 `BM25VQ1` vector-source payloads are diagnostic until their q100/q300
  gates pass; `BM25VP2` remains the product-active vector optimizer.
- Snowflake 256-d normalized embeddings are the current benchmark baseline, but
  the extension only sees numeric vectors.
- Public `CREATE INDEX USING bm25v` DDL and final weighted-query syntax remain
  future product API work.
