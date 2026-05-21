# BM25v Physical Ideas Round 2

Generated at: `2026-05-21`

## Summary

This round re-opens BM25v physical-index research after the fixed-budget
Deep Fusion gate failed to beat Source-Union V0. The goal is not to choose a
product path immediately. It is to study seven relevant index families and ask
what each means for both active BM25v routes:

- **Source-Union V0 evolution**: keep generation-owned lexical and vector
  sources, but make source scheduling and candidate intersection cheaper.
- **Deep Fusion evolution**: move toward one physical frontier where lexical
  and dense evidence constrain each other before candidate materialization.

Current baseline:

- Source-Union V0 is the engineering-safe fallback with q100/q300 parity.
- Deep Fusion compact graph, mutable tail, fixed fused-probe, stored hubs,
  IVF, all-in-one graph, vector kNN, and perfect scheduler oracle have all been
  tested.
- The remaining blocker is a physical evidence-source problem: the current
  vector source still wants broad score materialization, and current lexical
  summaries cannot safely replace it.

## Seven Ideas And Route Impact

| Direction | Core paper / implementation idea | Source-Union meaning | Deep Fusion meaning | Immediate experiment |
| --- | --- | --- | --- | --- |
| ACORN / NaviX / Compass filtered ANN | Predicate-aware graph traversal over HNSW-style vector indexes. ACORN introduces predicate subgraph traversal; NaviX targets DBMS-native predicate-agnostic vector search. | Treat lexical posting/block membership as a predicate that limits vector source work. Add adaptive fallback when lexical selectivity is too narrow. | Build a lexical-active vector graph frontier where graph expansion is constrained by query-active lexical blocks or their neighborhood. | `lexical-active vector probe` and `graph-expanded lexical-active vector probe`. |
| OneSparse inter-index intersection pushdown | Multi-index vector search pushes intersections across posting-style vector indexes instead of merging independent top-k outputs. | Push lexical/vector candidate intersection into generation-owned source scheduling, before rerank. | Turn field/term shards and vector cells into intersectable posting-like sources. | Measure whether lexical-active candidate sets can retain exact fused top-k. |
| Seismic / SeismicWave learned sparse graph | Clustered inverted indexes plus kNN graph expansion over learned sparse representations. | Optional learned-sparse source beside BM25 and vector; likely not exact BM25 semantics. | A future semantic sparse physical section could replace BM25 postings for approximate mode. | Research-only unless we accept learned sparse semantics. |
| Hybrid-space inner-product approximation | Model sparse + dense features as one hybrid vector inner-product problem. | Could become a separate approximate hybrid source, not exact BM25. | Most radical "single physical score space" route, but it changes the scoring contract. | Defer until product needs approximate mode. |
| PLAID / ColBERT centroid pruning | Passage as bag-of-centroids, centroid interaction, centroid pruning for late interaction. | Could provide a semantic rerank/semantic source but not current BM25 exact path. | Suggests block summaries should be bags of lexical/vector centroids, not single centroids. | Later block-summary prototype if ACORN-like path has promise. |
| Block-Max WAND / PISA / impact indexes | Per-block term-score upper bounds and impact ordering for safe top-k pruning. | Improve `BM25VR2` and source-union lexical source directly. | Provide lexical upper bounds for fused frontier nodes. | Add block-active upper-bound telemetry; existing lexical-active probe is first proxy. |
| RaBitQ / VectorChord | Quantized vector source with bounded error and efficient scan/ANN. | Strong upgrade for `BM25VP1`; reduces vector source cost without changing architecture. | Useful only if combined with lexical-active graph/frontier; not enough alone. | Already partly represented by RabitQ entry source; keep as engineering accelerator. |

## Experiment 1: Lexical-Active Vector Probe

This experiment tests the most direct shared idea between ACORN/NaviX,
OneSparse, and Block-Max WAND:

> Can lexical-active sets safely constrain vector scoring before candidate
> materialization?

Script:

```bash
python3 scripts/benchmark_bm25v_physical_ideas_round2.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_snowflake_pg_phase4_15x20k_q300 \
  --datasets scifact,scidocs,fiqa,nfcorpus,quora \
  --docs-limit 5000 \
  --query-limit 20 \
  --top-k 100 \
  --lexical-probe-limit 2048 \
  --vector-probe-limit 2048 \
  --active-limits 128,256,512,1024,2048 \
  --output docs/performance/data/diagnostics/bm25v-physical-ideas-round2-5k-q20-lexactive.json
```

Scope:

- 5 datasets: `scifact`, `scidocs`, `fiqa`, `nfcorpus`, `quora`.
- 5k docs / q20.
- Snowflake 256-d normalized embeddings.
- This is a candidate-generation upper-bound diagnostic, not a product
  executor. It does not replace the q100/q300 Source-Union V0 gates.

Result:

| Strategy | overlap vs exact | recall@100 | candidates | lexical work | vector work | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| source_union_full_probe | 1.0000 | 0.7206 | 2934.5 | 3543.1 | 4726.6 | Oracle-style broad source union; quality target, too much materialization |
| posting_active_vector_probe | 0.9846 | 0.7147 | 2521.3 | 3543.1 | 3543.1 | Full lexical posting predicate saves about 25% vector work but loses recall |
| lexical_top128_vector_probe | 0.9770 | 0.7084 | 1878.8 | 3543.1 | 128.0 | Strict top lexical active set is too narrow |
| lexical_top128_graph_vector_probe | 0.9946 | 0.7206 | 2832.6 | 3543.1 | 2062.4 | Graph expansion restores quality with lower vector work, but candidates stay high |
| lexical_top256_graph_vector_probe | 0.9980 | 0.7206 | 2884.9 | 3543.1 | 3082.4 | Near exact but vector work climbs |
| lexical_top512_graph_vector_probe | 0.9987 | 0.7206 | 2902.9 | 3543.1 | 3981.1 | Quality recovered, weak work savings |
| lexical_top2048_graph_vector_probe | 0.9998 | 0.7206 | 2929.3 | 3543.1 | 4647.9 | Essentially back to broad vector work |

Interpretation:

- The ACORN/NaviX-style idea is not dead. Lexical-active graph expansion can
  recover exact fused quality.
- The current active set is too large after graph expansion. Without a tighter
  physical active-set representation, it becomes another broad vector source.
- Strict lexical intersection is efficient but loses semantic/vector-only
  evidence. This is dangerous for both Source-Union and Deep Fusion.
- The useful next subproblem is **active-set compression**: find a smaller
  predicate-aware vector subgraph that preserves the vector-only misses.

## Route Evolution

### Source-Union V0

The route can evolve without changing the public product concept:

1. Keep `BM25VR2` and `BM25VP1` as generation-owned source sections.
2. Add block/posting-level telemetry:
   - query lexical active set size;
   - top lexical active set size;
   - graph-expanded active set size;
   - vector work saved;
   - missed exact fused documents.
3. Add optional intersection pushdown:
   - use lexical blocks to bias vector probing;
   - never make it mandatory unless exact fused parity is proven;
   - preserve broad vector fallback.
4. Use Block-Max WAND style upper metadata to reduce lexical work first. This
   is the least risky improvement and maps directly to `BM25VR2`.

Near-term product implication: Source-Union remains the safest path. Round-2
ideas can improve its internals incrementally.

### Deep Fusion

The route still needs a new physical shape:

1. Generic vector graph / IVF / kNN are not enough.
2. Query-active lexical predicates help, but naive graph expansion grows too
   large.
3. The next real Deep Fusion attempt should be:
   - lexical block-max active roots;
   - vector graph traversal constrained by those roots;
   - adaptive escape/fallback when lexical active roots are too narrow;
   - exact fused rerank at the end.

In other words, the next Deep Fusion prototype should look more like
ACORN/NaviX over BM25 block predicates than like a standalone ANN index.

## Research Reading Notes

- ACORN: predicate subgraph traversal over HNSW for filtered vector search. It
  supports general predicate sets and reports large throughput gains at fixed
  recall. BM25v use: lexical-active vector traversal.
- NaviX: DBMS-native vector index with predicate-agnostic filtered search over
  arbitrary subsets. BM25v use: a more database-shaped version of lexical
  predicates over graph traversal.
- OneSparse: inter-index intersection push-down over posting-style vector
  indexes, with reported multi-index latency gains in production search
  systems. BM25v use: internal source-union intersection before rerank.
- SeismicWave: clustered inverted indexes plus kNN graph expansion over learned
  sparse representations. BM25v use: research path for learned sparse mode,
  not exact BM25.
- Hybrid-space inner-product approximation: unified sparse+dense scoring
  theory. BM25v use: future approximate single-score-space mode.
- PLAID: centroid pruning over multi-vector late interaction. BM25v use:
  inspiration for richer block summaries.
- Block-Max WAND / PISA: mature exact lexical pruning via per-block upper
  bounds. BM25v use: immediate lexical-source optimization and fused-frontier
  upper-bound metadata.
- RaBitQ / VectorChord: practical vector source acceleration. BM25v use:
  strengthen `BM25VP1`; not a standalone Deep Fusion breakthrough.

## Next Experiments

1. **Block-active vector probe**:
   build synthetic document blocks by doc id / lexical posting range, then test
   whether block-max lexical upper metadata can select fewer vector-active
   blocks than the current graph-expanded active set.
2. **ACORN-like escape traversal**:
   start from lexical-active roots, expand vector graph only inside active
   predicates, and add escape roots when candidate quality stalls.
3. **Source-Union intersection pushdown**:
   simulate OneSparse-like intersection between lexical posting buckets and
   vector cells, measuring candidate count before exact rerank.
4. **BM25VR2 block-max telemetry**:
   estimate how much lexical work can be pruned independently of vector work.
5. **RabitQ/VectorChord strengthening**:
   keep it as a source-union engineering accelerator, not as a Deep Fusion
   proof by itself.

## Decision State

We should not choose between Source-Union and Deep Fusion yet:

- Source-Union has the product-grade correctness and engineering path.
- Deep Fusion still has a plausible physical direction, but only if it becomes
  predicate-aware at the vector traversal level.

The next decisive evidence should come from block-active / ACORN-like traversal
experiments, not more fixed ANN budget sweeps.

## Round-2 Completion Update

The full unattended round is now captured in:

- `BM25v_Physical_Ideas_Round2_Planning.md`
- `BM25v_Physical_Ideas_Round2_Final_Report.md`

The strongest q100 result from the extended experiments is:

| Strategy | overlap vs exact | recall@100 | candidates | vector work |
| --- | ---: | ---: | ---: | ---: |
| source_union_full_probe | 1.0000 | 0.7326 | 2879.9 | 4726.6 |
| source_union_top256 | 0.9994 | 0.7326 | 420.1 | 4726.6 |
| acorn_escape_source_top256 | 0.9992 | 0.7326 | 418.9 | 3345.6 |

This changes the next step:

- Source-Union should evolve with compact source shaping immediately.
- Deep Fusion should only continue through real ACORN/NaviX-style escape roots
  backed by `BM25VP1` / VectorChord-like vector sources.
- Further generic IVF/kNN/hub threshold tuning is exhausted.

## Real Escape Roots Update

The follow-up real-root gate has now replaced the optimistic/oracle escape
roots with two concrete source shapes:

- `acorn_rabitq8_source_topN`: BM25VP1-like RabitQ full-code roots.
- `acorn_knn_source_topN`: VectorChord/HNSW-like kNN graph roots with
  generation-level vector hubs.

q100 result:

| Strategy | overlap vs exact | recall@100 | candidates | vector work |
| --- | ---: | ---: | ---: | ---: |
| source_union_full_probe | 1.0000 | 0.7326 | 2879.9 | 4726.6 |
| source_union_top256 | 0.9994 | 0.7326 | 420.1 | 4726.6 |
| source_union_top512 | 0.9999 | 0.7326 | 824.3 | 4726.6 |
| acorn_rabitq8_source_top256 | 0.9992 | 0.7326 | 418.9 | 7944.6 |
| acorn_knn_source_top256 | 0.9929 | 0.7317 | 418.6 | 5244.5 |
| acorn_rabitq8_source_top512 | 0.9999 | 0.7326 | 821.5 | 8632.8 |
| acorn_knn_source_top512 | 0.9945 | 0.7317 | 821.2 | 5941.6 |

Conclusion:

- RabitQ roots validate that the escape-root source can be made concrete
  without losing quality, but they do not reduce source work enough.
- kNN/ANN roots reduce root work but fail the exact parity bar.
- Source-Union compact shaping remains the productization baseline.
- ACORN/NaviX predicate-aware escape traversal is research-only until a stronger
  real ANN root source can pass q100/q300 parity.
