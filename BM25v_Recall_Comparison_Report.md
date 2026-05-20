# BM25v Recall Comparison Report

Generated from:

- `docs/performance/data/diagnostics/bm25v-pg-readiness-q300-current.json`
- `docs/performance/data/diagnostics/bm25v-source-union-v0-parity-q300-current.json`

## Scope

This report answers the current retrieval-quality question:

> Can we compare BM25-only recall with BM25 + vector recall?

Yes. The right artifact is the PostgreSQL readiness q300 matrix. It evaluates
the same qrels-aware PostgreSQL read window with:

- `main_bm25s_lexical`: BM25-only lexical baseline;
- `bm25v_exact_fused`: exact BM25 + vector fused oracle;
- `bm25v_source_union_exact`: Source-Union V0 exact gate;
- `bm25v_integrated_tail_0.10`: integrated graph diagnostic with 10% tail.

The Source-Union V0 parity report is a different gate. It verifies C/Python
implementation parity and should not be used as the primary recall comparison.

## Macro Quality

| Variant | Recall@100 | NDCG@10 | MAP@100 | P@10 | Overlap vs exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25-only lexical | 0.754110 | 0.575710 | 0.526971 | 0.285587 | 0.603772 |
| BM25v exact fused | 0.833146 | 0.659506 | 0.614033 | 0.325012 | 1.000000 |
| BM25v source-union exact | 0.833146 | 0.659506 | 0.614033 | 0.325012 | 1.000000 |
| BM25v integrated tail 0.10 | 0.833388 | 0.659513 | 0.614061 | 0.325012 | 0.994170 |

## Delta vs BM25-only

| Variant | Recall@100 delta | NDCG@10 delta | MAP@100 delta | P@10 delta |
| --- | ---: | ---: | ---: | ---: |
| BM25v exact fused | +0.079035 | +0.083796 | +0.087061 | +0.039425 |
| BM25v source-union exact | +0.079035 | +0.083796 | +0.087061 | +0.039425 |
| BM25v integrated tail 0.10 | +0.079278 | +0.083803 | +0.087090 | +0.039425 |

## Dataset Recall Breakdown

| Dataset | Eval queries | BM25-only recall@100 | BM25v source-union recall@100 | Delta |
| --- | ---: | ---: | ---: | ---: |
| arguana | 300 | 0.953177 | 0.996656 | +0.043478 |
| climate-fever | 300 | 0.660167 | 0.854389 | +0.194222 |
| cqadupstack | 300 | 0.759683 | 0.884389 | +0.124706 |
| dbpedia-entity | 300 | 0.749820 | 0.911970 | +0.162150 |
| fever | 300 | 0.990000 | 0.998889 | +0.008889 |
| fiqa | 300 | 0.707499 | 0.855122 | +0.147623 |
| hotpotqa | 300 | 0.958333 | 0.993333 | +0.035000 |
| msmarco | 43 | 0.736178 | 0.810359 | +0.074181 |
| nfcorpus | 300 | 0.238166 | 0.313514 | +0.075347 |
| nq | 300 | 0.961667 | 1.000000 | +0.038333 |
| quora | 300 | 0.987619 | 0.999942 | +0.012323 |
| scidocs | 300 | 0.466111 | 0.537056 | +0.070944 |
| scifact | 300 | 0.887556 | 0.951667 | +0.064111 |
| trec-covid | 50 | 0.323001 | 0.420869 | +0.097868 |
| webis-touche2020 | 49 | 0.932678 | 0.969030 | +0.036352 |

## Source-Union V0 Implementation Parity

The latest full q300 parity report covers the complete Source-Union V0 C/Python implementation gate:

| Gate | Result |
| --- | --- |
| Expected queries | 3742 |
| Completed queries | 3742 |
| Failures | 0 |
| Gate-passed rows | 3742 |
| C/Python set matches | 3742 |
| C/exact set matches | 3742 |
| Mean C/Python overlap | 1.000000 |
| Mean C/exact overlap | 1.000000 |

Four rows still differ by strict list order, but the doc-id set, overlap, and
recall are identical. This is tracked as tie-order diagnostic telemetry rather
than a recall failure. The full q300 implementation parity gate is now complete;
the next implementation gate is PostgreSQL-owned storage safety.

## Interpretation

BM25v is currently showing a clear quality gain over BM25-only on the same
q300 qrels-aware PostgreSQL read windows:

- mean `recall@100` improves by about `+0.079`;
- mean `NDCG@10` improves by about `+0.084`;
- mean `MAP@100` improves by about `+0.087`;
- all 15 datasets show positive recall delta.

The most reliable productization path remains Source-Union V0. It matches the
exact fused oracle at this quality gate while using a much smaller candidate
set than the field/term stored-bound frontier diagnostics.

## Caveats

- This is a retrieval-quality matrix, not a final PostgreSQL AM performance
  benchmark.
- The comparison is apples-to-apples inside the qrels-aware PostgreSQL read
  window. It is not yet a full-corpus production SQL comparison.
- `msmarco`, `trec-covid`, and `webis-touche2020` have fewer than 300 exported
  qrels-aware queries in the current store; their query counts are shown in
  the table.
- Source-Union V0 q300 C/Python parity is complete. The next implementation
  gate is PostgreSQL-owned storage safety, which is separate from this
  retrieval-quality matrix.
