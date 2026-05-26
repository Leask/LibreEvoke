# BM25v Exploration Final Closeout

Generated at: `2026-05-21`

## Decision

The current BM25v broad exploration phase is closed.

The productization baseline is **Source-Union V0**:

- generation-owned lexical source: `BM25VR2`;
- generation-owned vector source: `BM25VP1`;
- exact fused rerank over the final internal union;
- broad source-union remains the correctness fallback;
- compact source shaping is the immediate optimization path.

Deep Fusion is not deleted, but it is no longer the productization track. It is
frozen as a research-only line until a stronger real ANN root can pass q100/q300
parity without relying on optimistic/oracle escape roots.

## Final Evidence

### Source-Union V0

Source-Union V0 passed the engineering gate:

| Gate | Result |
| --- | --- |
| q100 C/Python parity | `1342 / 1342`, `0` failures |
| q300 C/Python parity | `3742 / 3742`, `0` failures |
| Mean q300 C vs Python overlap | `1.0` |
| Mean q300 C vs exact overlap | `1.0` |
| Mean q300 C union candidate count | `336.16` |
| Storage safety smokes | pass |
| BM25 main-path regression | pass |

This is the only route that is both correct and engineering-shaped enough for
productization.

### Compact source shaping

The best immediate optimization is compact source shaping:

| Strategy | overlap vs exact | recall@100 | candidates | vector work |
| --- | ---: | ---: | ---: | ---: |
| `source_union_full_probe` | `1.0000` | `0.7326` | `2879.9` | `4726.6` |
| `source_union_top256` | `0.9994` | `0.7326` | `420.1` | `4726.6` |
| `source_union_top512` | `0.9999` | `0.7326` | `824.3` | `4726.6` |

This reduces candidate materialization and exact rerank pressure. It does not
reduce vector-source scoring by itself, so it should be paired with `BM25VP1`
vector acceleration.

### Field/term frontier

Field/term stored-cell frontier is correct but not efficient enough:

| Gate | Source-union | Best stored-cell |
| --- | ---: | ---: |
| q300 recall@100 | `0.833146` | `0.833146` |
| q300 overlap | `1.000000` | `1.000000` |
| q300 candidate/scored rows | `363.45` | `4812.68` |

Decision: hold as research-only. It materializes about `13.24x` more rows than
Source-Union.

### Deep Fusion / ACORN / NaviX

The optimistic ACORN/NaviX-style path looked promising only before root-source
cost was made real.

Real-root q100:

| Strategy | overlap vs exact | recall@100 | candidates | vector work |
| --- | ---: | ---: | ---: | ---: |
| `source_union_top256` | `0.9994` | `0.7326` | `420.1` | `4726.6` |
| `acorn_rabitq8_source_top256` | `0.9992` | `0.7326` | `418.9` | `7944.6` |
| `acorn_knn_source_top256` | `0.9929` | `0.7317` | `418.6` | `5244.5` |
| `source_union_top512` | `0.9999` | `0.7326` | `824.3` | `4726.6` |
| `acorn_rabitq8_source_top512` | `0.9999` | `0.7326` | `821.5` | `8632.8` |
| `acorn_knn_source_top512` | `0.9945` | `0.7317` | `821.2` | `5941.6` |

Decision:

- RabitQ/BM25VP1-like roots preserve quality but still behave like broad source
  scoring.
- kNN/VectorChord-like roots lower root cost but lose exact parity.
- ACORN/NaviX predicate-aware escape traversal is not productizable now.

## Why Two Internal Sources Still Win

Source-Union is not Deep Fusion, so it still has two internal evidence sources:

- lexical BM25 source;
- vector source.

The efficiency advantage is still real because these two sources are no longer
external SQL-level systems glued together by candidate windows. They live in one
generation, share document identity/mapping, feed one scheduler, and exact-rerank
one internal union.

The win is therefore:

1. **Less SQL/materialization overhead**: no planner-level join of independent
   BM25 and vector result sets.
2. **One exact rerank boundary**: final scoring happens once over a bounded
   internal union.
3. **Shared generation metadata**: `BM25VR2`, `BM25VP1`, doc mapping, weights,
   and normalization live together.
4. **Compact source shaping**: candidate rows can be reduced from broad source
   union to the `top256` / `top512` range while keeping recall stable.
5. **Independent acceleration per source**: BM25 can use block-max/source-order
   pruning; vector can use RabitQ/VectorChord-style compression, prewarm, ANN,
   and high-fidelity rerank.

The limitation is also clear:

- compact source shaping mainly reduces candidate/rerank work;
- it does not by itself reduce vector-source scoring work;
- true Deep Fusion would be needed to make lexical predicates prune vector
  traversal safely, but the current real-root attempts do not pass the gate.

## Productization Direction

The next phase should focus on engineering, not broad research:

1. Productize Source-Union V0 storage and diagnostic path.
2. Add compact source shaping as an internal optimization, with broad source
   union as fallback.
3. Integrate RabitQ / VectorChord ideas into `BM25VP1`:
   - compressed vector source;
   - high-recall ANN source;
   - exact or high-fidelity rerank;
   - preload/cache/telemetry.
4. Improve `BM25VR2` with lexical-source pruning:
   - block-max / WAND-style upper bounds;
   - source-order locality;
   - bounded streaming.
5. Keep Deep Fusion and field/term frontier as research-only documents until a
   new bound/source model changes the evidence.

## Archived Reports

- [BM25v Research Document Index](BM25v_Research_Doc_Index.md)
- [BM25v Productization Plan](BM25v_Productization_Plan.md)
- [BM25v Source-Union V0 Report](BM25v_Source_Union_V0_Report.md)
- [BM25v Physical Ideas Round 2 Final Report](docs/research/bm25v/BM25v_Physical_Ideas_Round2_Final_Report.md)
- [BM25v Field/Term Stored-Cell Sweep Q300 Report](docs/research/bm25v/BM25v_Field_Term_Cell_Sweep_Q300_Report.md)
- [BM25v Engine Exploration Closeout](docs/research/bm25v/BM25v_Engine_Exploration_Closeout.md)
