# Track 8: Mutable Index Maintenance

Status: first-pass complete

## Source

- Existing `psql_bm25s` mutable-index policy and generation work.
- VectorChord prewarm/prefilter/recall/fallback docs.
- PostgreSQL index AM constraints.

## Problem Addressed

Large RAG indexes must support writes, backfills, and refreshes without making
query latency unstable or causing foreground rebuild failures.

## Core Idea

Separate two concepts:

- freshness: whether newest writes are fully indexed;
- ranking correctness: whether the searched generation is ranked correctly.

BM25v should default to immutable base generations plus bounded mutable deltas
and background compaction.

## Data Structure

- immutable base segment generation;
- mutable delta segment;
- delete bitmap;
- maintenance debt counters;
- calibration snapshot per generation;
- codebook/vector backend metadata per generation;
- atomic publish marker.

## Query Algorithm

Queries choose a stable generation. Depending on consistency mode, they may:

- search base generation only and report stale debt;
- search base plus bounded delta overlay;
- trigger or schedule background maintenance;
- refuse certified mode if delta cannot be included safely.

## Update / Maintenance Model

Writes should be cheap and append/lightweight where possible. Background
maintenance should:

- build new segments without blocking foreground queries;
- carry forward delta tail when possible;
- publish atomically;
- be interrupt-safe;
- leave old generation readable until new generation is valid.

## Correctness Or Recall Contract

Eventual freshness is acceptable. Silent ranking approximation is not.

If a row is outside the selected generation, it is stale freshness. If a row is
inside the selected generation but skipped due to unsafe pruning, that is a
ranking correctness bug.

## Performance Evidence

Existing `psql_bm25s` work already showed that large mutable writes can create
maintenance and locking pressure. The BM25v design must avoid putting long
maintenance on foreground query paths.

## Engineering Constraints

- PostgreSQL crash safety and WAL behavior matter.
- Background workers require deployment and operational design.
- Realtime exact maintenance for BM25 stats and vector graph/codebooks is
  expensive.
- Calibration and codebook updates must be generationed.

## What BM25v Should Absorb

- Eventual should be the primary large-knowledge-base mode.
- Generationed publish is the right long-term architecture.
- Maintenance debt should be visible.
- Background compaction must be safe to interrupt.

## What BM25v Should Avoid

- Do not trigger large rebuilds in query foreground by default.
- Do not mix codebook updates into existing generation semantics.
- Do not make manual maintenance the only safe production mode.

## Open Questions

- Should BM25v require shared preload/background worker for production mode?
- How much delta can certified mode include before it becomes too expensive?
- Can vector graph updates be fully deferred without recall cliffs?

## Design Changes Required

Add explicit generation-local correctness language everywhere.

## Benchmark Changes Required

Add write-heavy tests:

- bulk insert during queries;
- non-indexed-column updates;
- indexed-text updates;
- vector updates;
- delete/vacuum;
- crash during maintenance.

## Implementation Risks

The risk is not only performance. A bad maintenance design can create
deadlocks, stale-cache bugs, or index corruption.

## Decision

BM25v should not attempt realtime mutable exactness as the primary mode.
Eventual generationed maintenance is the correct default for large RAG.

