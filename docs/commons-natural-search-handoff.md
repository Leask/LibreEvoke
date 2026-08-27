# Commons Natural Search Handoff

II42 0.2.5 changes the preferred Commons semantic-query syntax. Applications
should express metadata predicates as ordinary PostgreSQL `WHERE` clauses and
use the two- or four-argument scalar `ii42_search(...)` overload as the
descending search marker. PostgreSQL owns SQL types, permissions, MVCC,
metadata indexes, and predicate evaluation. One II42 `CustomScan` encodes the
query once and computes exact top-k inside the visible predicate subset through
the existing unified root and scorer.

This is a query-surface change only. It does not create another index, worker,
publication artifact, or lifecycle.

## Qualified Shadow State

The 2026-08-26 Shadow qualification used the immutable PostgreSQL 18 package
whose `ii42.so` SHA-256 is
`2962ab00227737dcaeead42dffd7642d07fec51aa221b16c085b93bc9dec6eae`.
Both the primary and physical standby run II42 0.2.5, expose no public
`ii42_rank` function, and retain all 14 existing II42 roots without a rebuild.
The primary and standby root relfilenodes are identical and WAL replay lag was
zero at the final gate.

Natural filtered top-k matched the explicit allowed-TID oracle exactly:

| Corpus | Allowed rows | Natural hits | Oracle hits | TID diff | Violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| arXiv date + category | 28,341 | 20 | 20 | 0 | 0 |
| PubMed date + journal | 39,614 | 20 | 20 | 0 | 0 |

Warm primary measurements showed that planner integration did not add a
separate ranking penalty. Unfiltered natural and explicit-hit p50 were
207.325/211.264 ms on arXiv and 442.112/442.545 ms on PubMed. The equivalent
natural filtered p50 was 221.836 ms for arXiv and 784.495 ms for the broader
PubMed journal predicate. These are qualification observations, not universal
latency guarantees.

The complete package, lifecycle, exactness, and timing evidence is recorded in
[the Shadow planner-native qualification report](performance/reports/csg-beta-natural-search-shadow-2026-08-26.md).

## Required Version

Commons must verify II42 0.2.5 or newer before enabling this syntax:

```sql
SELECT extversion
FROM pg_extension
WHERE extname = 'ii42';
```

An existing 0.2.4 catalog can be upgraded after the same 0.2.5 package is
installed on the primary and all physical standbys:

```sql
ALTER EXTENSION ii42 UPDATE TO '0.2.5';
```

The update is catalog-only. Existing II42 roots remain unchanged.

## Single-Column Query

```sql
SELECT d.id,
       d.title,
       ii42_search(
           'documents_body_ii42_idx'::regclass,
           $1
       ) AS score
FROM documents AS d
WHERE d.publish_date >= $2
  AND d.categories && $3::text[]
ORDER BY score DESC
LIMIT $4;
```

The result is top-k inside the filtered relation snapshot. It is not global
top-k followed by application filtering.

## Field-Aware Query

Field-aware indexes pass scoring columns and weights explicitly:

```sql
SELECT d.id,
       d.title,
       ii42_search(
           'documents_title_abstract_ii42_idx'::regclass,
           $1,
           ARRAY['title', 'abstract']::text[],
           ARRAY[1.0, 0.7]::real[]
       ) AS score
FROM documents AS d
WHERE d.publish_date >= $2
  AND d.categories && $3::text[]
ORDER BY score DESC
LIMIT $4;
```

Field names must identify scoring columns in the same field-aware index. The
weight array must have the same length. Included scope columns are filter-only
and must not be passed as scoring fields.

## Commons Mappings

Use ordinary typed predicates for the existing Commons query families:

| Corpus | Predicate examples |
| --- | --- |
| arXiv | `publish_date` range, `categories && ...`, organization metadata |
| PubMed | `publish_date` range, category arrays, journal predicates |
| Policy | jurisdiction, source, date, and document metadata |
| Chunks | `document_id = $n` before ranking within one document |

Do not serialize SQL predicates into JSON for the planner-native path. Do not
materialize `tid[]` in Commons. The `ii42_search(..., jsonb, k)` overload
remains an explicit-hit API for callers that intentionally construct a
structured filter, not the preferred Commons integration.

## Deterministic Presentation

The ranked scan itself accepts one descending score key and a bounded `LIMIT`.
If Commons needs a stable presentation tie-breaker, apply it outside the
bounded ranked subquery:

```sql
SELECT ranked.*
FROM (
    SELECT d.id,
           ii42_search('documents_body_ii42_idx'::regclass, $1) AS score
    FROM documents AS d
    WHERE d.document_id = $2
    ORDER BY score DESC
    LIMIT $3
) AS ranked
ORDER BY ranked.score DESC, ranked.id;
```

## Fail-Closed Boundaries

Planner-native ranking currently requires:

- one unpartitioned base relation;
- one eligible SAE-enabled II42 index on that relation;
- one descending `ii42_search(...)` sort key;
- a finite `LIMIT`;
- no join inside the ranked scan, row lock, RLS, or secondary sort key.

Unsupported shapes fail closed rather than evaluating `ii42_search(...)` once
per row or silently changing ranking semantics. Compose joins around the
bounded ranked subquery. Query partition children independently when global
ranking across partitions is required.

## Commons Acceptance Gate

Before migration, Commons should verify each production query family with:

1. `EXPLAIN (ANALYZE, BUFFERS)` showing `Custom Scan (II42 Search)`.
2. Exact TID equality against the equivalent explicit-hit
   `ii42_search(..., k)` or filtered overload oracle.
3. Zero predicate violations under the same statement snapshot.
4. Existing unfiltered, selective-filter, and broad-filter latency floors.
5. Cancellation recovery and bounded concurrent-query RSS.

If the custom scan is absent, do not ship a SQL fallback that calls
the scalar `ii42_search(...)` overload row by row. Treat the query shape as
unsupported and keep the existing explicit-hit route until II42 adds a
reviewed planner path.
