# Track 0: Baseline And Evaluation Setup

Status: first-pass complete

## Source

Internal BM25v benchmark requirements plus the existing `psql_bm25s` benchmark
and diagnostics culture.

## Problem Addressed

Before building BM25v, we need a benchmark and correctness contract that makes
it impossible to hide ranking loss behind faster approximate retrieval.

## Core Idea

BM25v should be judged against two different standards:

- freshness: how quickly writes become visible in the optimized generation;
- ranking correctness: whether the final top-k for the searched generation is
  exact, certified, or explicitly approximate.

Freshness may be eventual. Ranking correctness must not silently degrade.

## Required Baselines

BM25v V1 must compare against:

- `psql_bm25s` single-field BM25 top-k;
- `psql_bm25s` field-aware BM25 top-k;
- VectorChord vector top-k;
- current C-backed `psql_bm25s` hybrid fusion;
- current production-style SQL hybrid query;
- brute-force exact BM25 + exact vector scoring on small and medium samples.

## Required Workloads

- Pure lexical query.
- Pure vector query.
- Balanced hybrid query.
- Lexical-heavy hybrid query with exact keyword requirement.
- Vector-heavy semantic query.
- Field-aware title/body/abstract query.
- Filtered query with date/category predicates.
- Write-heavy backfill while queries continue.
- Cold backend query.
- Warm backend query.

## Correctness Metrics

- top-k exact match against brute force on small data;
- top-k overlap against exact large-window baseline on medium data;
- score component equality for exact BM25 and exact vector distance;
- false-prune count, which must be zero in certified mode;
- certification rate;
- number of frontier expansions;
- exact rerank count.

## Performance Metrics

- p50/p95/p99 latency;
- cold backend latency;
- warm backend latency;
- memory per backend;
- shared memory footprint;
- index size;
- build time;
- write throughput;
- maintenance convergence time;
- cache warmup cost.

## Engineering Constraints

- The benchmark must separate query execution cost from embedding generation.
- For vector queries, stored query vectors should be used during benchmark
  runs.
- For hybrid ranking, final score components must be captured for debugging.
- For approximate modes, recall and ranking quality must be reported alongside
  latency.

## What BM25v Should Absorb

- Make exact brute-force scoring the correctness oracle for small and medium
  corpora.
- Treat candidate-window baselines as baselines, not truth.
- Measure cold/warm backend behavior from the start because PostgreSQL
  connection-pool deployments are sensitive to warmup cost.

## What BM25v Should Avoid

- Avoid claiming improvement from latency alone.
- Avoid using one corpus as the global default.
- Avoid optimizing for arXiv while degrading PubMed or policy/legal retrieval.

## Open Questions

- Which medium dataset is large enough to expose pruning benefits while still
  cheap enough for local repeated runs?
- Should BEIR/MS MARCO be included in CI or only in manual benchmark reports?
- How should exact vector brute force be implemented for large vectors without
  making the oracle impractically slow?

## Design Changes Required

BM25v should explicitly define certified mode and approximate mode in the
design. Certified mode is the default target.

## Benchmark Changes Required

Add a benchmark harness that can run exact scoring on a bounded sample and
compare every optimized path against it.

## Implementation Risks

Benchmark design can bias architecture. Keep corpus diversity mandatory.

## Decision

Proceed with BM25v only after benchmark harness exists. No implementation
should be called successful without exact-oracle comparison on small/medium
data.

