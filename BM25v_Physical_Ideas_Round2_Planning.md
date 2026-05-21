# BM25v Physical Ideas Round 2 Planning

Generated at: `2026-05-21`

## Objective

Explore the seven physical-index idea families against both BM25v routes before
choosing the next productization direction:

- **Source-Union V0**: generation-owned lexical and vector sources with exact
  rerank.
- **Deep Fusion**: one fused physical frontier where lexical and dense evidence
  constrain each other before candidate materialization.

This planning file defines the unattended exploration loop. Each direction must
either produce a measurable route improvement or hit a clear stop condition.

## Baselines

| Baseline | Meaning |
| --- | --- |
| Source-Union V0 q100/q300 parity | Engineering-safe productization fallback. |
| `source_union_full_probe` | Round-2 broad upper-bound source union over lexical probe + broad vector probe. |
| `fused_probe` / deep-fusion graph gate | Compact graph quality target from the previous Deep Fusion gate. |

## Phase Plan

### Phase 1: Planning and common harness

Status: complete.

Tasks:

- Create this planning document.
- Extend `scripts/benchmark_bm25v_physical_ideas_round2.py` so all exact-safe
  candidate-generation diagnostics share one metric schema.
- Use 5 datasets / 5k docs / q20 first, then q100 for any promising direction.

Acceptance:

- Each strategy reports overlap vs exact fused, qrels recall, candidates,
  lexical work, vector work, and active-doc count.

### Phase 2: ACORN / NaviX / filtered ANN

Status: complete for both the optimistic upper-bound diagnostic and the first
real-root diagnostic.

Hypothesis:

Lexical-active predicates can constrain vector search if the traversal has a
small semantic escape path.

Implemented diagnostics:

- `posting_active_vector_probe`
- `lexical_topN_graph_vector_probe`
- `acorn_escape_topN_vector_probe`
- `acorn_escape_source_topN`

Stop / continue condition:

- Continue only if q100 preserves recall and materially reduces vector work.
- Stop fixed lexical-only predicates if they drop top-k overlap or recall.

Outcome:

- The optimistic/oracle-root version looked promising, but that was not a
  product-shaped result.
- The real-root follow-up replaced oracle escape roots with:
  - a RabitQ/BM25VP1-like full-code source;
  - a kNN/VectorChord-like ANN entry source.
- RabitQ roots preserve quality but still behave like a broad vector source.
- kNN/ANN roots reduce root-source work but miss exact top-k parity at q100.
- Deep Fusion therefore stays research-only until a tighter real ANN root
  source can recover parity without broad materialization.

### Phase 3: OneSparse / inter-index intersection pushdown

Status: complete for exact-safe source shaping.

Hypothesis:

Source-Union can reduce candidate materialization by pushing source limits or
intersections before exact rerank.

Implemented diagnostics:

- `source_union_topN`
- `source_union_intersection_topN`

Stop / continue condition:

- Continue `source_union_topN` if it preserves q100 recall with much fewer
  candidates.
- Stop strict intersection if it loses exact fused top-k.

Outcome:

- `source_union_top256` and `source_union_top512` are useful.
- strict intersection is not safe.

### Phase 4: Block-Max WAND / PISA / lexical block upper bounds

Status: complete for vector-active routing; still useful for lexical source
optimization.

Hypothesis:

BM25 block upper metadata can choose fewer vector-active blocks.

Implemented diagnostics:

- `block_topN_vector_probe`
- `block_topN_graph_vector_probe`

Stop / continue condition:

- Stop using block selection as a vector predicate if exact overlap drops.
- Continue using block-max metadata for `BM25VR2` lexical pruning.

Outcome:

- block-only is efficient but misses top-k;
- graph-expanded block selection restores some overlap but nearly returns to
  broad vector work;
- not a Deep Fusion breakthrough, but still a Source-Union lexical-source
  improvement path.

### Phase 5: RaBitQ / VectorChord vector source

Status: complete as a route-level decision, not rerun here.

Hypothesis:

Better vector quantization/search lowers `BM25VP1` cost without changing the
BM25v architecture.

Existing evidence:

- Previous BM25v work already uses RabitQ-style source diagnostics.
- Vector entry replacement alone did not solve Deep Fusion.

Outcome:

- Continue as Source-Union engineering acceleration.
- Do not treat it as a standalone Deep Fusion solution.

### Phase 6: Seismic / learned sparse graph

Status: intentionally stopped for exact-BM25 product path.

Hypothesis:

Learned sparse clustered indexes could make lexical and vector evidence more
uniform.

Stop condition:

- It changes the scoring contract away from exact BM25 unless we add a learned
  sparse approximate mode.

Outcome:

- Future approximate/semantic mode only.
- Not part of the current exact BM25v route.

### Phase 7: Hybrid-space inner product and PLAID / ColBERT-style summaries

Status: intentionally stopped for current payload.

Hypothesis:

A single sparse+dense score space or centroid bag summaries could create a
deeper physical fusion.

Stop condition:

- Hybrid-space inner product changes score semantics.
- PLAID/ColBERT needs token-level dense payloads that current Snowflake
  document vectors do not provide.

Outcome:

- Keep as future V2/V3 research if BM25v adds approximate mode or multi-vector
  document payloads.

## Completion Criteria

This round is complete when:

- all seven directions have either an artifact-backed result or a clear stop
  condition;
- at least one q100 artifact exists for promising route evolution;
- a final report states how Source-Union and Deep Fusion should evolve next.

## Produced Artifacts

- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q20-lexactive.json`
- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q20-full.json`
- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q20-compact-acorn.json`
- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q100-full.json`
- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q100-compact-acorn.json`
- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q20-real-roots.json`
- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q20-real-roots-r256.json`
- `docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q100-real-roots.json`

## Next Engineering Gate

If this round's final report is accepted, the next route should be:

1. keep Source-Union V0 as the productization baseline;
2. add compact source-union shaping as an internal optimization candidate;
3. treat ACORN/NaviX-style predicate-aware escape traversal as a research-only
   line unless a real `BM25VP1` / VectorChord ANN root source can match exact
   parity;
4. move productization effort toward Source-Union V0 plus compact source
   shaping, BM25VR2 lexical pruning, and BM25VP1/VectorChord acceleration.
