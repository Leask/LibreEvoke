# Track 2: Production Hybrid Search Systems

Status: first-pass complete

## Source

- Vespa hybrid search tutorial:
  https://docs.vespa.ai/en/learn/tutorials/hybrid-search
- Vespa hybrid retrieval blog:
  https://blog.vespa.ai/redefining-hybrid-search-possibilities-with-vespa/
- Weaviate hybrid search explanation:
  https://weaviate.io/blog/hybrid-search-explained
- Chroma sparse vector search:
  https://www.trychroma.com/project/sparse-vector-search
- VectorChord hybrid search guide:
  https://docs.vectorchord.ai/vectorchord/use-case/hybrid-search.html
- TopK true hybrid docs:
  https://docs.topk.io/concepts/true-hybrid-search

## Problem Addressed

Production RAG systems need lexical precision and semantic recall. Most
systems therefore expose BM25/sparse retrieval and dense vector retrieval in
one product or query language.

## Core Idea

The common production pattern is still multi-source retrieval:

1. retrieve sparse candidates;
2. retrieve dense candidates;
3. fuse or rerank;
4. expose score/rank components for tuning.

Vespa is the most sophisticated reference for query/ranking composition.
VectorChord's hybrid guide is directly relevant to PostgreSQL deployments.

## Data Structure

Most systems keep separate sparse and dense index structures:

- inverted index for BM25/BM25F/sparse vectors;
- ANN/vector index for dense embeddings;
- ranking framework to combine rank features.

VectorChord hybrid uses VectorChord-BM25 and VectorChord as separate
PostgreSQL extensions.

## Query Algorithm

Vespa supports multiple hybrid modes:

- combine sparse and dense top-k operators with boolean operators;
- use `rank()` where one side retrieves and the other computes rank features;
- use ranking phases and global-phase rerank;
- use RRF or normalized score fusion.

VectorChord's hybrid guide uses semantic search, BM25 search, and then RRF or
cross-encoder rerank. It explicitly shows RRF can decrease performance on some
datasets and recommends verification.

## Update / Maintenance Model

Production systems generally treat sparse and dense indexes as separate
maintenance units. This is deployable but duplicates docid, cache, and
maintenance state.

## Correctness Or Recall Contract

The dominant contract is candidate-window based. Systems expose parameters
such as `targetHits`, probes, rerank-count, or top-k windows. Final ranking is
usually correct within the candidate pool, but the candidate pool itself is not
certified as globally complete.

## Performance Evidence

Vespa documents multiple ranking profiles and notes that global-phase rerank
requires access to retrieved documents and score distributions. VectorChord's
hybrid guide reports BEIR examples where cross-encoder rerank improves NDCG,
but RRF may underperform individual methods on some datasets.

## Engineering Constraints

- Users need score-component diagnostics.
- Hybrid defaults do not transfer cleanly across corpora.
- RRF avoids comparing raw score scales but can still hurt quality.
- Normalized score fusion needs corpus/query calibration.
- Candidate windows are operationally simple but correctness-limited.

## What BM25v Should Absorb

- Vespa-style rank feature transparency.
- Multi-phase ranking vocabulary: first-stage, rerank, global-phase.
- VectorChord's lesson that RRF is cheap but must be benchmarked.
- PostgreSQL-native deployment and hybrid examples as UX inspiration.

## What BM25v Should Avoid

- Do not expose many low-level knobs as the primary API.
- Do not make fixed candidate windows the certified-mode boundary.
- Do not claim hybrid always improves quality.
- Do not hide score normalization.

## Open Questions

- Should BM25v expose RRF as a certified mode? It is rank-based, so global
  certification semantics are harder than score-based upper bounds.
- Should production V1 be "internal fusion but not certified" or wait for
  certified top-k?
- Can BM25v explain why a document was skipped?

## Design Changes Required

BM25v docs should explicitly say production hybrid systems are not the enemy;
they are the baseline. BM25v's novelty must be certified adaptive execution,
not merely "hybrid in PostgreSQL."

## Benchmark Changes Required

Include Vespa/VectorChord-style candidate-window baselines and track quality
loss when candidate budgets shrink.

## Implementation Risks

The UX risk is high. A correct engine with confusing knobs will not be adopted.

## Decision

BM25v should learn ranking/debug UX from Vespa and VectorChord, but should not
copy candidate-window semantics as the default correctness model.

