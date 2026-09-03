# Commons Natural Search Handoff

II42 0.2.5 changes the preferred Commons semantic-query syntax. Applications
should express metadata predicates as ordinary PostgreSQL `WHERE` clauses and
use the two- or four-argument scalar `ii42_query(...)` overload as the
descending search marker. PostgreSQL owns SQL types, permissions, MVCC,
metadata indexes, and predicate evaluation. One II42 `CustomScan` encodes the
query once and either scores the complete visible predicate subset or uses one
same-root scope-posting request for supported predicates on `INCLUDE` columns.
Both routes evaluate returned rows with the original PostgreSQL predicate and
the same statement snapshot. A published scope baseline remains usable while
newer delta work converges, so post-baseline matches may be temporarily absent
without exposing a row that violates the current predicate.

This is a query-surface change only. It does not create another index, worker,
publication artifact, or lifecycle.

## Release And Rollout Boundary

This handoff defines the Commons SQL contract. It is not a live-cluster status
page and does not authorize a package merely because `extversion` is `0.2.5`.
Before enabling natural search, each primary and physical standby must have:

- the same fingerprinted package and `ii42.so`;
- API 29 with the package-pinned ONNX Runtime 1.29 runtime;
- the same installed 0.2.5 catalog;
- valid, ready, query-ready roots in the physical format accepted by that
  package; and
- passing natural/explicit exactness, representative filter, restart, and
  replication smoke tests.

An SQL catalog update does not rewrite root bytes. A current-only package may
therefore require an index rebuild even when the extension version remains
0.2.5. Retired roots fail closed; do not infer root compatibility from the
catalog version or preserve a compatibility reader to avoid the rebuild.
The one same-format exception is the current COW fold-boundary repair: it is
accepted only when the root's COW tail directory proves the exact historical
covered-versus-tail classification. This proof is package validation, not a
general beta migration or permission to accept another physical format.

The earlier package, lifecycle, exactness, and timing observations remain
available in
[the historical Shadow planner-native qualification report](performance/reports/csg-beta-natural-search-shadow-2026-08-26.md).
They are regression evidence for that package and root generation, not a
qualification of a later release candidate.

## Required Package

Commons must verify the reviewed current II42 package before enabling this
syntax:

```sql
SELECT extversion
FROM pg_extension
WHERE extname = 'ii42';
```

The version is only one gate. Verify package fingerprints, runtime identity,
catalog identity, and current-root readiness together. II42 does not ship a
beta-to-beta catalog upgrade path. Rebuild unsupported roots from their source
tables with the current package before restoring traffic.

## Single-Column Query

```sql
SELECT d.id,
       d.title,
       ii42_query(
           'documents_body_ii42_idx'::regclass,
           $1
       ) AS score
FROM documents AS d
WHERE d.publish_date >= $2
  AND d.categories && $3::text[]
ORDER BY score DESC
LIMIT $4;
```

The result contains only rows in the filtered relation snapshot. A selective
filter uses subset top-k. A broad filter on supported `INCLUDE` columns may use
one overfetched scope-posting request and falls back to complete subset scoring
if planner-native recheck cannot fill the requested limit. The structured JSON
overload instead completes on its bounded, current-rechecked serving-scope
candidates and may return fewer than the limit while newer delta work converges.

## Field-Aware Query

Field-aware indexes pass scoring columns and weights explicitly:

```sql
SELECT d.id,
       d.title,
       ii42_query(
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

Do not serialize SQL predicates into JSON for the planner-native path and do
not materialize `tid[]` in Commons. The `ii42_query(..., jsonb, k)` overload is
the equivalent explicit-hit integration when Commons already owns a structured
filter object. It uses the same published-scope, current-row-recheck, and
bounded-delta contract as planner-native SQL.

## Deterministic Presentation

The ranked scan itself accepts one descending score key and a bounded `LIMIT`.
If Commons needs a stable presentation tie-breaker, apply it outside the
bounded ranked subquery:

```sql
SELECT ranked.*
FROM (
    SELECT d.id,
           ii42_query('documents_body_ii42_idx'::regclass, $1) AS score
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
- one descending `ii42_query(...)` sort key;
- a finite `LIMIT`;
- no join inside the ranked scan, row lock, RLS, or secondary sort key.

Unsupported shapes fail closed rather than evaluating `ii42_query(...)` once
per row or silently changing ranking semantics. Compose joins around the
bounded ranked subquery. Query partition children independently when global
ranking across partitions is required.

## Commons Acceptance Gate

Before migration, Commons should verify each production query family with:

1. `EXPLAIN (ANALYZE, BUFFERS)` showing `Custom Scan (II42 Search)`.
2. Exact TID equality against the equivalent explicit-hit route for a current
   scope baseline. With a newer delta, completed scope routes instead require a
   full `LIMIT`, deterministic repeated output, and zero predicate violations;
   post-baseline matches may wait for background convergence.
3. Zero predicate violations under the same statement snapshot.
4. Existing unfiltered, selective-filter, and broad-filter latency floors.
5. Cancellation recovery and bounded concurrent-query RSS.
6. Current physical-root generation, package fingerprint, runtime identity,
   and zero-lag physical-standby replay.

If the custom scan is absent, do not ship a SQL fallback that calls
the scalar `ii42_query(...)` overload row by row. Treat the query shape as
unsupported and keep the existing explicit-hit route until II42 adds a
reviewed planner path.
