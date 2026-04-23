# Track 7: Score Fusion, Calibration, And Ranking Semantics

Status: first-pass complete

## Source

- Vespa hybrid search ranking profiles:
  https://docs.vespa.ai/en/learn/tutorials/hybrid-search
- VectorChord hybrid guide:
  https://docs.vectorchord.ai/vectorchord/use-case/hybrid-search.html
- Internal `docs/hybrid-vector-bm25-use-case-design.md`

## Problem Addressed

BM25 scores, vector distances, vector similarities, semantic-code impacts, and
metadata priors live on different scales. Naively adding them produces unstable
ranking.

## Core Idea

Score fusion must be explicit, inspectable, and benchmarked per corpus.

Safe starting points:

- RRF when units are incomparable;
- percentile/rank normalization when score distributions are stable;
- sigmoid/atan normalization for unbounded BM25-like scores;
- exact component logging for debugging.

## Data Structure

The index needs calibration metadata:

- per-field BM25 score distributions;
- vector distance distributions;
- per-corpus or per-index histograms;
- query-family diagnostics;
- optional sampled query statistics.

## Query Algorithm

Final scoring should be a formula over exact components:

```text
final_score =
    w_bm25 * normalize_bm25(exact_bm25)
  + w_vector * normalize_vector(exact_vector_similarity)
  + w_metadata * metadata_prior
```

RRF is useful as a robust baseline, but certified upper-bound pruning is easier
with score-based fusion than rank-based fusion.

## Update / Maintenance Model

Calibration can drift as the corpus changes. Under eventual maintenance,
calibration statistics should belong to a generation and update with
background compaction.

## Correctness Or Recall Contract

Calibration affects ranking semantics. If calibration changes, ranking changes.
BM25v must make calibration versioned and explainable.

## Performance Evidence

Vespa's tutorial shows multiple hybrid ranking profiles and notes that raw
BM25 can dominate vector closeness if not normalized. VectorChord's hybrid
guide shows RRF can perform worse than individual retrievers on some datasets,
while cross-encoder rerank can improve quality.

## Engineering Constraints

- RRF is robust but hard to certify with fused score upper bounds.
- Score fusion can be certifiable if component upper bounds are safe.
- Calibration histograms need maintenance.
- Debug output must be cheap enough for diagnostics but not always on.

## What BM25v Should Absorb

- Make score components visible.
- Keep final formula explicit.
- Support RRF as a diagnostic/baseline mode.
- Prefer score-based certified mode for core BM25v.

## What BM25v Should Avoid

- Do not add raw BM25 and raw vector closeness.
- Do not claim one default works for every corpus.
- Do not hide calibration version changes.

## Open Questions

- What default normalization should certified mode use?
- Can percentile normalization be bounded safely enough for pruning?
- How do we derive upper bounds after nonlinear normalization?

## Design Changes Required

BM25v should define scoring profiles:

- `certified_linear`: score-based, upper-bound friendly;
- `rrf`: robust baseline, not necessarily certifiable;
- `approx_fast`: optional approximate mode.

## Benchmark Changes Required

Evaluate at least:

- raw weighted score fusion;
- RRF;
- sigmoid/atan BM25 normalization;
- percentile normalization;
- confidence-gated fusion.

## Implementation Risks

The most likely user-visible failure is wrong score calibration, not bad vector
search. Diagnostics are mandatory.

## Decision

BM25v should treat score semantics as part of the index contract, not a helper
function afterthought.

