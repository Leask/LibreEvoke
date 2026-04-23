# Track 4: Adaptive Vector Traversal And Database Integration

Status: first-pass complete

## Source

- VBase OSDI paper:
  https://www.usenix.org/system/files/osdi23-zhang-qianxi_1.pdf

## Problem Addressed

Vector indexes usually expose a top-k interface. When a query also has filters,
joins, or other relational conditions, systems must guess how many vector
candidates to request before applying downstream operators. Guessing K causes
either poor recall or wasted work.

## Core Idea

VBase identifies relaxed monotonicity as a property shared by vector and
relational indexes. It adapts vector indexes to expose a `Next`-style traversal
interface and uses a generalized termination condition instead of forcing a
fixed top-k result first.

This is highly relevant to BM25v:

```text
do not guess candidate K; expand frontiers until the stop condition is safe
```

## Data Structure

VBase is less about one new index format and more about exposing traversal
state from existing indexes:

- vector index traversal state;
- recent traversal window;
- nearest-neighbor queue;
- relaxed monotonicity parameters.

It discusses HNSW, IVF-style partitioned indexes, and scalar indexes under a
unified traversal abstraction.

## Query Algorithm

The engine follows an iterator model:

- open index traversal;
- repeatedly fetch next candidate or frontier result;
- feed downstream operators;
- check termination condition;
- stop when both query result condition and relaxed monotonicity condition are
  satisfied.

The goal is equivalent results to the optimal top-k-only approach without
knowing the optimal K in advance.

## Update / Maintenance Model

The paper focuses on query execution more than mutable index maintenance. It
does not solve BM25 statistics, vector codebook drift, or generationed publish
for write-heavy RAG.

## Correctness Or Recall Contract

VBase preserves semantics relative to a top-k vector solution with optimal K,
but the underlying vector index is still approximate. This means:

- it can avoid K guessing;
- it can preserve the semantics of the chosen approximate vector index;
- it does not magically make ANN exact.

This distinction is crucial for BM25v.

## Performance Evidence

The paper reports up to orders-of-magnitude improvement for complex vector
queries and a PostgreSQL-based implementation with a small amount of added
code. The main lesson is architectural: exposing traversal is more powerful
than only exposing top-k.

## Engineering Constraints

- Requires vector index internals or an adapter that exposes traversal state.
- Needs a formal stop condition.
- Different index families need different relaxed monotonicity parameters.
- PostgreSQL extension APIs may not naturally expose everything needed.

## What BM25v Should Absorb

- Adaptive frontier expansion.
- Avoid user-visible candidate-window guessing.
- Require dense backends to expose traversal/frontier APIs eventually.
- Separate "equivalent to optimal K for this index" from "exact nearest
  neighbor."

## What BM25v Should Avoid

- Do not overclaim exactness if the underlying ANN is approximate.
- Do not build a certified fused top-k story on ANN traversal confidence alone.
- Do not ignore planner/executor integration cost.

## Open Questions

- What is BM25v's equivalent of relaxed monotonicity for a fused BM25 + vector
  score?
- Can a vector backend provide a safe upper bound instead of only a traversal
  confidence?
- Can PostgreSQL index AM APIs express this without custom executor support?

## Design Changes Required

BM25v should define "certified relative to exact vector" and "certified
relative to ANN backend" as separate modes if both are supported.

## Benchmark Changes Required

Measure:

- fixed-K candidate windows versus adaptive frontier;
- number of frontier expansions;
- wasted candidates under selective filters;
- recall/correctness relative to brute force and relative to ANN top-k.

## Implementation Risks

The certification story becomes invalid if the dense backend cannot expose safe
bounds. In that case, BM25v can still be adaptive, but not fully certified.

## Decision

VBase is the most important database-systems prior art for BM25v. BM25v should
absorb the adaptive traversal idea, but be more explicit about exact versus ANN
correctness.

