# BM25v Deep Fusion Gate Plan

Generated at: `2026-05-20`

Milestone input: `bm25v-milestone-2-source-union-v0`

Status: next exploration phase before product API

## Summary

BM25v Source-Union V0 is now a saved engineering baseline. It passed q100/q300
C/Python parity, PostgreSQL-owned immutable generation storage safety, and
same-machine BM25 main-path regression. It remains the safe V0 fallback.

The next phase re-opens the deeper fusion direction before public API work.
The goal is to determine whether BM25v should ship on Source-Union V0, or
whether an all-in-one hybrid graph can become the product engine by reducing
candidate materialization while preserving exact fused ranking quality.

This phase is deliberately pre-product. Do not expose new public SQL APIs until
the Deep Fusion Gate is complete.

## Baseline To Beat

Source-Union V0 is the baseline:

- generation-owned vector source: `BM25VP1`;
- generation-owned lexical source: `BM25VR2`;
- adaptive source-union scheduler;
- exact fixed-score rerank over the final union;
- q300 C/Python doc-set parity: `1.0`;
- q300 mean C union candidates: about `336.16`;
- q300 gate rows: `3742 / 3742`;
- BM25 main-path regression: passed.

Field/term stored-bound frontier is not the next default candidate. It remains
research-only because it is correct but materializes almost the entire 5k
window. The best q100 next-frontier line still scored about `4530` rows versus
about `360` source-union candidates.

## Deep Fusion Candidate

The candidate engine is:

```text
all-in-one hybrid graph
+ local mutable-tail repair
+ exact fused rerank
+ compact proof / telemetry sections for certification and diagnostics
```

This direction comes from `BM25v_Deep_Engine_Exploration_Report.md`, where the
all-in-one graph reached near-exact overlap on 1k/2k probes with much lower
candidate materialization than full exact fusion.

The key difference from Source-Union V0:

- Source-Union V0 keeps lexical and vector candidate sources separate inside
  one generation.
- Deep Fusion should let a single physical graph schedule dense and lexical
  evidence together before candidate materialization.
- Final scoring still remains exact fused rerank. Approximate graph traversal
  may only choose candidates; it must not become scoring truth.

## Phase 1: Freeze And Compare Current Baselines

Inputs:

- `BM25v_Source_Union_V0_Report.md`
- `BM25v_Source_Union_V0_Parity_Report.md`
- `BM25v_Deep_Engine_Exploration_Report.md`
- `BM25v_Readiness_Gate_Report.md`
- `BM25v_Index_Relation_Storage.md`

Tasks:

1. Record a short baseline table for Source-Union V0, field/term frontier,
   and the existing all-in-one graph probes.
2. Define one common metric schema for the next gate:
   - overlap vs exact fused top-k;
   - recall@100, nDCG@10, MAP@100, P@10;
   - candidates admitted;
   - exact rerank rows;
   - graph traversal work;
   - segment bytes per doc;
   - mutable-tail repair work.
3. Confirm Snowflake 256-d normalized embeddings remain the main baseline.

Acceptance:

- One report section can compare Source-Union V0 and Deep Fusion without
  mixing q100/q300 windows with smaller prototype probes.

## Phase 2: Compact Hybrid Graph Segment

Convert the Python all-in-one hybrid graph prototype into a compact generation
section.

Required section shape:

- graph node table in generation row order;
- graph adjacency lists;
- per-node lexical signature or field/term summary;
- per-node vector quantization payload or reference to vector codes;
- row/doc-id mapping;
- segment header/version validation;
- parser roundtrip tests.

Do not require PostgreSQL AM integration in this phase. A strict Python writer
plus Python/C reader parity is enough.

Acceptance:

- segment roundtrip test passes;
- 1k and 2k probe results match the existing object-graph prototype;
- no full dense per-query score table is required by the segment.

## Phase 3: Source-Aware Graph Entry Selection

Add entry selection that uses both lexical and vector query evidence without
running separate lexical/vector candidate windows.

Candidate strategies to compare:

- vector-nearest entry seeds;
- lexical-signature entry seeds;
- fused entry seeds;
- adaptive entry mix based on query lexical density and vector confidence.

Acceptance:

- 5k q100 probe keeps overlap at or above Source-Union V0 quality tolerance;
- admitted candidates are lower than or competitive with Source-Union V0;
- telemetry explains entry source mix and traversal stop reason.

## Phase 4: Mutable-Tail Repair

Add a first-class mutable-tail overlay for the graph candidate.

Shape:

- immutable base graph generation;
- append-only tail rows;
- local tail graph/entry repair;
- exact rerank over base candidates plus tail candidates;
- rebuild/merge path that can fold tail into the next generation.

Acceptance:

- tail ratios `0.0`, `0.1`, and `0.2` preserve top-k overlap;
- update-heavy simulation does not require rebuilding the full graph for every
  write batch;
- interrupted repair can be discarded without corrupting the base generation.

## Phase 5: 5k / 10k Gate

Run the Deep Fusion candidate against the same qrels-aware Snowflake path used
by the readiness matrix.

Minimum gate:

- 5k docs, q100 across all 15 datasets;
- 10k docs on a representative subset: `scifact`, `scidocs`, `fiqa`,
  `nfcorpus`, `quora`;
- compare against Source-Union V0 and exact fused oracle.

Promotion requirements:

- overlap vs exact fused is at least as stable as Source-Union V0;
- recall@100 is not below Source-Union V0;
- admitted candidates or exact rerank rows are meaningfully below
  Source-Union V0;
- segment size is acceptable for PostgreSQL-owned storage;
- mutable-tail simulation passes at `0.1` and `0.2`.

If the graph does not meet these requirements, do not keep tuning indefinitely.
Return to Source-Union V0 productization.

## Phase 6: Local Commons Slice

Only after the 5k/10k gate passes, run one local Commons-like slice.

Candidate slices:

- arXiv title/abstract;
- PubMed title/abstract;
- another existing local RAG table with Snowflake embeddings.

Acceptance:

- query examples show plausible ranking;
- candidate work remains bounded;
- no production host or elm deployment is used in this phase.

## Phase 7: Decision

The decision after this gate is binary:

1. **Promote Deep Fusion**
   - all-in-one graph becomes the product engine target;
   - Source-Union V0 stays fallback/debug baseline;
   - API design starts around the graph generation shape.

2. **Return To Source-Union V0**
   - Source-Union V0 becomes the product engine target;
   - deep graph remains a research branch;
   - product API design resumes from `BM25v_Product_API_Planning.md`.

## Hard Constraints

- Final ranking must stay exact fused rerank.
- Approximate graph traversal can only reduce candidate work.
- Do not expose graph knobs in public SQL.
- Do not deploy to elm or touch production data.
- If C/SQL/AM changes are introduced, rerun BM25 main-path 10-run regression.
- Keep Source-Union V0 q100/q300 artifacts as the regression baseline.

## Current Gate Result

Phase 1, the compact-segment part of Phase 2, and the first entry-selection
gate have been revalidated in `BM25v_Deep_Fusion_Gate_Checkpoint.md`.

The compact graph segment matches the Python graph at 5k/q20 and reaches
`0.9890` overlap vs exact fused with 500 candidates.

The new `fused_probe` selector removes the first entry-selection blocker:

- 15-dataset q100 with `500` candidates: fused-probe overlap `0.9866`,
  recall@100 `0.7852`, nDCG@10 `0.6433`;
- 15-dataset q100 with `336` candidates: fused-probe overlap `0.9849`,
  recall@100 `0.7852`, nDCG@10 `0.6433`;
- the old source-aware selector at `336` candidates only reaches overlap
  `0.9132` and recall@100 `0.7770`.

This is strong enough to continue Deep Fusion. It is not yet enough to promote
the graph as the product engine because fused-probe still runs broad lexical
and vector probes before traversal.

## Immediate Next Step

Mutable-tail validation has passed on the 5-dataset q100 smoke at tail ratios
`0.10` and `0.20`. Stored entry metadata has also been tested as a probe-cost
reduction path.

The result is mixed:

- stored lexical summaries can replace part of the lexical probe, but only
  reach source-aware quality and remain below fused-probe quality;
- stored vector hubs are not a viable replacement for vector probe selection:
  quality only recovers when the hub set approaches a near-full vector scan;
- graph-neighborhood hubs are worse than direct hubs.

The ANN-backed vector entry gate narrowed the path but did not yet produce a
promotion candidate:

- coarse IVF is not tight enough for this entry-selection role;
- vector graph search with stored hub seeds is materially better than coarse
  IVF, but strict score accounting shows that it needs about `4000` graph doc
  scores plus hub scoring to approach fused-probe quality;
- pure vector kNN graph search is stronger than the all-in-one graph at the
  same score budget, but it still needs about `4000` vector doc scores plus hub
  scoring to approach fused-probe quality;
- increasing kNN graph degree from `32` to `64` at budget `2048` gives only a
  small improvement, so the blocker is not simple graph connectivity;
- stored lexical hubs are still below fused-probe quality, so lexical
  compression remains auxiliary.

The next step is therefore:

1. stop treating simple IVF or simple stored hubs as promotion candidates;
2. stop spending broad sweeps on fixed ANN vector-entry budgets unless they
   also reduce fused score materialization;
3. keep fused-probe q100 `336` candidates as the quality target;
4. continue only with approaches that either:
   - make the source scheduler decide when broad vector probing is needed;
   - reduce full fused score materialization before graph traversal;
   - or move Source-Union V0 toward productization while keeping deep-fusion
     graph work as a research line.

Do not run q300 for the kNN entry source. The q20 strict-accounting result does
not meet the promotion threshold.

## Scheduler Oracle Result

The source-scheduler upper-bound check is now complete in
`BM25v_Deep_Fusion_Scheduler_Oracle_Report.md`.

Even with a perfect oracle that knows which queries can safely use the cheaper
kNN path:

- zero-loss vector work savings are only about `4%` to `6%`;
- allowing about `0.01` overlap slack can reach about `13%` savings, but this
  already trades away ranking quality;
- the high-quality kNN budget is more expensive than `fused_probe` after hub
  seed scoring is counted.

This means the current deep-fusion graph line has exhausted the practical
fixed-budget ANN and scheduler-policy exploration space. The remaining
potential breakthroughs require a new physical evidence source or a different
layout that avoids broad vector score materialization. Until such a physical
idea exists, Source-Union V0 should remain the productization baseline.
