# Track 3: VectorChord And PostgreSQL Vector Engines

Status: first-pass complete

## Source

- VectorChord repository:
  https://github.com/tensorchord/VectorChord
- VectorChord storage/cost blog:
  https://blog.vectorchord.ai/vectorchord-store-400k-vectors-for-1-in-postgresql
- VectorChord measure recall:
  https://docs.vectorchord.ai/vectorchord/usage/measure-recall.html
- VectorChord prewarm:
  https://docs.vectorchord.ai/vectorchord/usage/prewarm.html
- VectorChord prefilter:
  https://docs.vectorchord.ai/vectorchord/usage/prefilter.html
- VectorChord rerank-in-table:
  https://docs.vectorchord.ai/vectorchord/usage/rerank-in-table.html
- VectorChord multi-vector retrieval:
  https://docs.vectorchord.ai/vectorchord/usage/indexing-with-maxsim-operators.html

## Problem Addressed

Vector search in PostgreSQL must scale to large vector counts without HNSW's
memory/build-time profile becoming the dominant operational cost.

## Core Idea

VectorChord uses disk-friendly IVF plus RaBitQ quantization and adaptive
reranking. Most comparisons use compressed vectors; full-precision distance is
reserved for a smaller reranking/refinement set.

This is aligned with BM25v's principle:

```text
approximate structures accelerate; high-fidelity rerank preserves quality
```

## Data Structure

VectorChord exposes PostgreSQL index AMs such as `vchordrq`.

Relevant ideas:

- IVF-style partitioning;
- RaBitQ low-bit quantization;
- residual quantization;
- external centroid build;
- hot/cold index data separation;
- optional rerank-in-table to reduce duplicate vector storage;
- multi-vector MaxSim operator support.

## Query Algorithm

VectorChord supports normal PostgreSQL ordered vector scans:

```sql
SELECT * FROM items ORDER BY embedding <-> '[3,1,2]' LIMIT 5;
```

It exposes tunables such as probes/epsilon and newer per-index fallback
parameters. It also supports recall measurement against estimated or exact
ground truth, plus query sampling.

For multi-vector retrieval, it can execute separate vector searches per query
vector and merge results. The default can use RaBitQ estimated distances, with
`maxsim_refine` reranking results by actual distances up to a configured depth.

## Update / Maintenance Model

VectorChord focuses on practical PostgreSQL operation:

- external build for heavy centroid construction;
- prewarm only hot index parts when full index exceeds memory;
- prefilter when WHERE predicates are strict and cheap;
- fallback parameters to avoid mandatory per-session GUC configuration.

## Correctness Or Recall Contract

VectorChord is ANN. Recall is explicitly measured and tunable. Its docs expose
`vchordrq_evaluate_query_recall`, query sampling, and exact-search comparison
options.

This is not the same as certified exact top-k. It is a disciplined approximate
contract with observability.

## Performance Evidence

VectorChord's blog reports:

- QPS 131 at 0.95 precision on 100M 768-dimensional vectors in one setup;
- 400k vectors per dollar storage-cost framing;
- IVF+RaBitQ reducing full-precision distance computations;
- build/indexing improvements from external KMeans/centroid build;
- 100M vector experiments on a single machine with recall above 0.95.

The exact numbers should be independently benchmarked for our workload, but
the architectural lesson is strong.

## Engineering Constraints

- Storing vectors in both table and index improves query speed but costs space.
- `rerank_in_table` saves storage but can significantly degrade latency.
- Prewarm should target hot index parts, not blindly load the whole index.
- Prefilter helps when filters are strict and cheap; otherwise it adds
  overhead.
- Recall measurement must be first-class.

## What BM25v Should Absorb

- Use compressed/approximate vector structures only for candidate generation,
  routing, and bounds.
- Keep exact/high-fidelity vector rerank in final scoring.
- Add built-in recall/certification measurement tools.
- Add query sampling to evaluate production traffic.
- Design hot/cold cache and prewarm behavior explicitly.
- Prefer per-index fallback parameters over fragile session-only GUCs.

## What BM25v Should Avoid

- Do not rebuild a vector engine before proving the unified executor value.
- Do not depend on table fetches for final vector rerank unless storage
  pressure justifies the latency hit.
- Do not treat ANN recall as equivalent to certified fused top-k.

## Open Questions

- Can VectorChord expose an iterator/frontier API suitable for BM25v adaptive
  expansion?
- Is RaBitQ's theoretical error bound usable as a safe fused upper bound, or
  only as an ANN confidence signal?
- Should BM25v V1 use VectorChord as an external dense candidate source?

## Design Changes Required

BM25v should explicitly distinguish:

- exact/high-fidelity vector payload for final score;
- compressed ANN representation for candidate generation;
- codebook/semantic postings for scheduling.

## Benchmark Changes Required

Add VectorChord recall and latency sweeps with:

- probes/epsilon variation;
- prefilter on/off;
- rerank-in-table on/off;
- warm/cold prewarm state;
- exact-search recall comparison.

## Implementation Risks

The largest risk is duplicating VectorChord badly. BM25v should focus on
unified scoring/certification first, and only own dense storage when necessary.

## Decision

For V1, prefer adapter/integration with a proven vector backend plus exact
rerank. Long term, require a frontier API if certified adaptive expansion is
the goal.

