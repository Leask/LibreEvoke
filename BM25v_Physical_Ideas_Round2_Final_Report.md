# BM25v Physical Ideas Round 2 Final Report

Generated at: `2026-05-21`

## Summary

Round 2 is complete for the current exact-BM25v constraints. All seven idea
families were either measured with the current harness or closed with an
explicit stop condition.

The main result is not "choose Source-Union and stop." The result is sharper:

- Source-Union V0 remains the productization baseline.
- Source-Union can evolve immediately with compact source shaping:
  `source_union_top256` / `source_union_top512`.
- Deep Fusion still has one plausible next research path:
  ACORN/NaviX-style predicate-aware vector traversal with compact source-union
  output.
- That path must replace the current oracle escape roots with a real
  `BM25VP1` / VectorChord ANN root source before it is allowed into q300 or
  C/SQL work.

## q100 Key Results

Scope:

- datasets: `scifact`, `scidocs`, `fiqa`, `nfcorpus`, `quora`
- docs: `5000`
- queries: `100`
- top-k: `100`
- embeddings: Snowflake 256-d normalized

### Source-Union and compact source shaping

| Strategy | overlap vs exact | recall@100 | candidates | vector work | Meaning |
| --- | ---: | ---: | ---: | ---: | --- |
| source_union_full_probe | 1.0000 | 0.7326 | 2879.9 | 4726.6 | Broad upper-bound source union |
| source_union_top128 | 0.9649 | 0.7325 | 211.7 | 4726.6 | Too much top-k loss |
| source_union_top256 | 0.9994 | 0.7326 | 420.1 | 4726.6 | Strong compact source-union candidate |
| source_union_top512 | 0.9999 | 0.7326 | 824.3 | 4726.6 | Safer, still much fewer candidates |
| source_union_top1024 | 1.0000 | 0.7326 | 1578.2 | 4726.6 | Exact, but candidate savings weaker |

Interpretation:

- `source_union_top256` is the best Source-Union evolution point so far:
  q100 recall is unchanged and candidates fall from `2879.9` to `420.1`.
- It does not reduce vector scoring work. It reduces exact rerank /
  materialized candidate work.
- This maps directly to productizable Source-Union V0 internals.

### Strict intersection is not safe

| Strategy | overlap vs exact | recall@100 | candidates |
| --- | ---: | ---: | ---: |
| source_union_intersection_top256 | 0.5927 | 0.6874 | 69.8 |
| source_union_intersection_top512 | 0.7656 | 0.7078 | 150.5 |
| source_union_intersection_top1024 | 0.8564 | 0.7118 | 353.4 |

Interpretation:

- OneSparse-style intersection is only useful if it is paired with fallback or
  union shaping.
- Strict intersection loses too much top-k coverage.

### Block-active vector routing

| Strategy | overlap vs exact | recall@100 | candidates | vector work |
| --- | ---: | ---: | ---: | ---: |
| block_top128_vector_probe | 0.9092 | 0.7289 | 1826.1 | 125.7 |
| block_top512_vector_probe | 0.9153 | 0.7302 | 2050.5 | 493.6 |
| block_top1024_vector_probe | 0.9213 | 0.7313 | 2343.9 | 976.1 |
| block_top128_graph_vector_probe | 0.9820 | 0.7279 | 2843.1 | 4661.0 |

Interpretation:

- block-only routing is efficient but loses exact top-k coverage;
- graph-expanded block routing recovers overlap only by returning near broad
  vector work;
- Block-Max WAND remains valuable for lexical pruning in `BM25VR2`, but it is
  not enough as a vector predicate.

### ACORN/NaviX-style escape traversal

| Strategy | overlap vs exact | recall@100 | candidates | vector work | active docs |
| --- | ---: | ---: | ---: | ---: | ---: |
| acorn_escape_top128_vector_probe | 1.0000 | 0.7326 | 2837.5 | 2703.7 | 2575.7 |
| acorn_escape_top256_vector_probe | 1.0000 | 0.7326 | 2842.9 | 3345.6 | 3217.6 |
| acorn_escape_top512_vector_probe | 1.0000 | 0.7326 | 2850.2 | 4034.2 | 3906.2 |

Interpretation:

- predicate-aware escape traversal can reduce vector work while preserving
  q100 quality;
- it does not reduce candidate materialization by itself because it still
  carries the broad lexical candidate side.

### Compact ACORN + Source-Union

| Strategy | overlap vs exact | recall@100 | candidates | vector work | active docs |
| --- | ---: | ---: | ---: | ---: | ---: |
| acorn_escape_source_top128 | 0.9649 | 0.7325 | 211.7 | 2703.7 | 2575.7 |
| acorn_escape_source_top256 | 0.9992 | 0.7326 | 418.9 | 3345.6 | 3217.6 |
| acorn_escape_source_top512 | 0.9999 | 0.7326 | 821.5 | 4034.2 | 3906.2 |

Interpretation:

- `acorn_escape_source_top256` is the best new combined result:
  - candidates: `418.9` vs `2879.9` broad baseline;
  - vector work: `3345.6` vs `4726.6` broad baseline;
  - overlap: `0.9992`;
  - recall unchanged at `0.7326`.
- This is an optimistic diagnostic because escape roots are currently selected
  with an oracle-style vector source. It is not yet productizable.
- It is still the first result in this round that improves both route pressure
  points at once: candidate materialization and vector-active work.

## Seven-Direction Final Status

| Direction | Status | Route impact |
| --- | --- | --- |
| ACORN / NaviX / filtered ANN | Continue | Best next Deep Fusion research path. Needs real ANN escape roots. |
| OneSparse / inter-index pushdown | Continue partially | Strict intersection fails; compact source-union top-N succeeds. |
| Seismic / learned sparse graph | Stop for exact BM25v | Requires learned sparse semantics; future approximate mode only. |
| Hybrid-space inner product | Stop for exact BM25v | Requires new score contract, not exact BM25. |
| PLAID / ColBERT centroid pruning | Stop for current payload | Needs token-level dense payloads; keep as future multi-vector mode. |
| Block-Max WAND / PISA | Continue for lexical source | Not enough for vector predicate; useful for `BM25VR2` pruning. |
| RaBitQ / VectorChord | Continue as engineering accelerator | Strengthens `BM25VP1`; not enough alone for Deep Fusion. |

## Source-Union Evolution

Source-Union should evolve first because it is already product-shaped:

1. Keep current broad source-union as the correctness fallback.
2. Add compact source shaping as an internal diagnostic:
   - `source_union_top256`
   - `source_union_top512`
3. Add telemetry for:
   - source limit;
   - candidate count;
   - vector work;
   - overlap/recall vs exact oracle in harness.
4. Add BM25VR2 block-max lexical pruning separately.

Near-term route:

```text
Source-Union V0
+ compact top-N source shaping
+ BM25VR2 block-max lexical pruning
+ BM25VP1 / VectorChord vector-source acceleration
```

## Deep Fusion Evolution

Deep Fusion should not continue with generic kNN/IVF/hub tuning. The next
research path must be predicate-aware:

```text
lexical-active predicates
+ vector ANN escape roots
+ compact source-union output
+ exact fused rerank
```

The current best diagnostic is `acorn_escape_source_top256`, but it has one
major blocker:

- escape roots are currently optimistic/oracle roots;
- a production-shaped version must use `BM25VP1` / VectorChord / HNSW-style
  roots and count their real work.

Do not promote Deep Fusion until that replacement passes q100 and then q300.

## Completed Stop Conditions

- Fixed-budget IVF: already failed the Deep Fusion gate.
- Fixed-budget kNN: already failed the Deep Fusion gate.
- Stored vector hubs: already failed the Deep Fusion gate.
- Perfect scheduler over fixed kNN: already failed the scheduler-oracle gate.
- Strict lexical/vector intersection: failed in this round.
- Block-only active vector predicate: failed in this round.
- Learned sparse / hybrid-space / PLAID-style routes: blocked by score-contract
  or payload mismatch.

## Recommended Next Phase

Next phase should not be another broad theory sweep. It should be a focused
engineering proof:

1. Implement real ANN escape roots for `acorn_escape_source_topN`.
2. Use the existing `BM25VP1` / VectorChord-compatible source where possible.
3. Add per-query vector score caching to the round-2 harness before any 15
   dataset run.
4. Run q100 on 5 datasets.
5. If q100 remains close to `acorn_escape_source_top256`, run q300 and then
   compare with Source-Union V0.

If real escape roots collapse, stop Deep Fusion again and move productization
to Source-Union V0 with compact source shaping.
