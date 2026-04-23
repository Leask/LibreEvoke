# Track 9: PostgreSQL Extension And Access Method Feasibility

Status: first-pass complete

## Source

- PostgreSQL index AM model.
- Existing `psql_bm25s` AM implementation.
- `pgvector` / VectorChord / VBase PostgreSQL integration patterns.

## Problem Addressed

BM25v's ideal executor may require adaptive multi-frontier traversal, exact
reranking, generation-aware maintenance, and diagnostics. It is unclear how
much of this fits cleanly into a normal PostgreSQL index access method.

## Core Idea

Do not begin by committing to a full PostgreSQL AM. First validate:

- scoring semantics;
- candidate/frontier algorithm;
- upper-bound certification;
- storage layout;
- benchmark advantage.

Then decide whether the PostgreSQL integration should be:

- current extension plus C helper;
- new index AM in this repository;
- sibling extension;
- external prototype first, then AM.

## Data Structure

Possible AM needs:

- custom reloptions;
- generation metadata pages;
- segment directory;
- postings data;
- vector/codebook data;
- calibration data;
- diagnostics catalog functions.

## Query Algorithm

PostgreSQL ordered index scan expects an access method to provide ordered
results for `ORDER BY ... LIMIT`. BM25v's adaptive loop can fit conceptually,
but complex interaction with filters, bitmap scans, rechecks, and multiple
frontiers may require careful executor integration.

## Update / Maintenance Model

Background maintenance may need:

- SQL-callable maintenance functions;
- background worker;
- crash-safe temp segment handling;
- generation publish;
- VACUUM integration;
- lock discipline.

## Correctness Or Recall Contract

PostgreSQL users expect index scan results to respect SQL semantics. If BM25v
has approximate modes, they must be explicit and not masquerade as exact
ordered scans.

## Performance Evidence

Existing `psql_bm25s` proves PostgreSQL extension-level BM25 is viable, but
BM25v is more complex because it joins sparse, dense, calibration, and
maintenance concerns.

## Engineering Constraints

- AM code is harder to debug than a standalone executor.
- Extension upgrade compatibility matters eventually.
- SQL-visible API should remain small.
- Planner cost estimates will be difficult.

## What BM25v Should Absorb

- Reuse `psql_bm25s` lessons for reloptions, tests, installcheck, and docs.
- Reuse PostgreSQL-native deployment where possible.
- Keep benchmark harness outside AM initially.

## What BM25v Should Avoid

- Do not prototype algorithm correctness inside the hardest PostgreSQL AM path
  first.
- Do not expose unstable internal functions as public SQL API.
- Do not promise planner behavior before measured.

## Open Questions

- Can BM25v certified top-k be implemented as an ordered index scan alone?
- Should BM25v use SPI/table access for exact rerank or store payloads in the
  index?
- How will MVCC visibility interact with generationed docids?

## Design Changes Required

Add a staged implementation plan:

1. standalone executor prototype over exported segments;
2. extension C helper over existing tables/indexes;
3. physical AM only after proof.

## Benchmark Changes Required

Benchmark standalone prototype and AM prototype separately to isolate
PostgreSQL overhead.

## Implementation Risks

Starting directly with a full AM could bury algorithmic uncertainty under
PostgreSQL integration complexity.

## Decision

BM25v should not start as a full AM. Start with a correctness/benchmark
prototype and graduate to AM after the certified algorithm is proven.

