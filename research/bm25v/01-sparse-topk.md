# Track 1: Classical Sparse Top-K Retrieval

Status: first-pass complete

## Source

- Ding and Suel, "Faster Top-k Document Retrieval Using Block-Max Indexes":
  https://research.engineering.nyu.edu/~suel/papers/bmw.pdf
- Lucene Block-Max WAND issue:
  https://issues.apache.org/jira/browse/LUCENE-8135
- Weaviate BlockMax WAND engineering post:
  https://weaviate.io/blog/blockmax-wand

## Problem Addressed

Classical BM25 top-k retrieval cannot score every matching document at large
scale. It needs dynamic pruning that safely skips postings or blocks that
cannot enter the current top-k heap.

## Core Idea

WAND and MaxScore use upper bounds to skip work. Block-Max WAND makes the bound
local to a postings block, not just global to the whole term list.

The critical insight is that local block upper bounds are much tighter than
global term upper bounds. Tighter bounds allow more skipping.

## Data Structure

The index needs:

- postings lists by term;
- compressed docids;
- term frequencies or impacts;
- field/document length data;
- block metadata;
- maximum possible impact per term per block;
- delete handling.

Weaviate's engineering post reports using blocks of 128 documents with delta
encoding and variable-length compression. It stores block metadata separately
so the query engine can often avoid loading whole postings blocks.

## Query Algorithm

The executor maintains:

- postings iterators;
- upper-bound estimates;
- current top-k heap threshold;
- block-level skip decisions.

A block can be skipped only if its safe maximum possible score is below the
current top-k threshold.

## Update / Maintenance Model

Block-max structures are easiest with immutable or append-friendly segment
layouts. Mutable in-place updates complicate:

- block max updates;
- deletes;
- field-length normalization;
- impact quantization.

This supports BM25v's immutable generation design.

## Correctness Or Recall Contract

Block-Max WAND can be exact when upper bounds are safe. The BMW paper is
especially useful because it highlights a correctness pitfall: naively using
the local max score for the current block can be wrong if later blocks before
the pivot have higher max scores. The algorithm must preserve global safety,
not just local convenience.

## Performance Evidence

Weaviate reports large empirical gains from BlockMax WAND:

- inverted-index disk size reductions from 50% to 90% depending on data;
- query p50 reductions to roughly 10% to 20% of previous WAND times on several
  BEIR datasets;
- internal 100M-document tests increasing from 1 QPS to 50 QPS with p50 around
  100-200 ms and p99 around 1000 ms.

The exact numbers are system-specific, but they confirm that block-level upper
bounds are not academic only.

## Engineering Constraints

- Bound storage must be part of the physical format from the beginning.
- Deletion and length normalization must not invalidate the bound.
- Score quantization must remain conservative if used for pruning.
- Approximate learned bounds can guide scheduling but cannot certify pruning.

## What BM25v Should Absorb

- Lexical layer should use block-max postings from V1 or very early V2.
- Semantic-code postings, if added, should use the same block-max discipline.
- Bound estimator and final scorer must be separate modules.
- Every certified skip needs a correctness argument.

## What BM25v Should Avoid

- Do not apply block-local bounds naively.
- Do not treat learned or observed average scores as safe upper bounds.
- Do not retrofit block metadata after format stabilization if it can be
  avoided.

## Open Questions

- Should BM25v use docid-sorted WAND, impact-ordered indexes, or both?
- What block size is best for PostgreSQL page/segment storage?
- Can per-field BM25F upper bounds remain tight enough for field-aware queries?

## Design Changes Required

BM25v design should strengthen the "safe upper bound" language and explicitly
say learned estimates are scheduling-only unless conservative.

## Benchmark Changes Required

Track:

- postings blocks visited;
- postings blocks skipped;
- candidate docs scored;
- false-prune count;
- index-size overhead from block metadata.

## Implementation Risks

The hardest sparse-side bug class is incorrect pruning from invalid upper
bounds. This is a correctness bug, not a performance bug.

## Decision

BM25v should build on Block-Max/WAND principles. This is mature prior art and
the safest foundation for the lexical and semantic-code layers.

