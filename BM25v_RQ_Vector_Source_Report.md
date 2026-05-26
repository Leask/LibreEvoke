# BM25v RQ Vector Source Report

Generated at: `2026-05-25`

## Decision

The next internal vector-source candidate is a BM25v-owned
`RQ-affine` byte-code section, not an external VectorChord dependency.

This keeps the Source-Union V0 correctness boundary unchanged:

1. a compact vector code proposes or bounds the vector source prefix;
2. unsafe rows fall back to exact full-vector reads;
3. final ranking remains exact fused rerank.

The current diagnostic shows a small but stable q100/q300 win over the
existing scalar-bound vector source. This is enough to keep the line active as
a bounded C/section integration candidate, but not enough to replace the
current default before a C implementation passes wrapper parity.

## VectorChord/RabitQ Ideas Absorbed

The VectorChord source tree was reviewed only for design shape. No code was
copied.

Useful ideas:

- store a compact byte code plus per-vector metadata instead of relying only on
  a global scalar quantizer;
- treat approximate distance as a candidate or bound source, never as final
  scoring truth;
- separate fast candidate traversal from exact rerank;
- expose prewarm/cache/telemetry later at the index layer, not through user
  query knobs.

The BM25v adaptation is deliberately narrower than VectorChord:

- one vector source inside the BM25v generation;
- exact-prefix certification against the current Source-Union vector prefix;
- no public ANN knobs;
- no external index lifecycle.

## Implemented Diagnostic

New script:

```bash
python3 scripts/benchmark_bm25v_rq_vector_source.py
```

The script reads the existing q100/q300 product-wrapper artifacts, loads the
same PostgreSQL qrels-aware 5k windows, and evaluates certified vector-prefix
coverage.

Models tested:

| Model | Storage shape | Status |
| --- | --- | --- |
| `scalar_global` | Current global per-dimension byte scalar baseline | Control |
| `rq_affine` | Per-row uint8 code plus row min, scale, and error norm | Promotion candidate |
| `scalar_global+rq_affine` | Intersection of two safe bounds | Safe but not worth extra work |
| `rq_symmetric+rq_affine` | Intersection with per-row symmetric code | Safe but not worth extra work |
| `scalar_global+rq_symmetric+rq_affine` | Three-bound intersection | Safe but not worth extra work |

Rejected during smoke:

| Model | Reason |
| --- | --- |
| `rq_rotated_symmetric` | Safe after implementation fix, but worse than scalar on q100/q300. |

## q100 Result

Artifact:

- `docs/performance/data/diagnostics/bm25v-rq-vector-source-q100-current.json`

| Model | Queries | Coverage failures | Mean target prefix | Mean full-vector candidates | Read reduction | Candidate ratio vs scalar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scalar_global` | `1342` | `0` | `420.27` | `602.90` | `87.58%` | `1.0000` |
| `rq_affine` | `1342` | `0` | `420.27` | `574.22` | `88.17%` | `0.9524` |
| `scalar_global+rq_affine` | `1342` | `0` | `420.27` | `574.14` | `88.17%` | `0.9523` |
| `rq_symmetric+rq_affine` | `1342` | `0` | `420.27` | `574.21` | `88.17%` | `0.9524` |
| `scalar_global+rq_symmetric+rq_affine` | `1342` | `0` | `420.27` | `574.13` | `88.17%` | `0.9523` |

## q300 Result

Artifact:

- `docs/performance/data/diagnostics/bm25v-rq-vector-source-q300-current.json`

| Model | Queries | Coverage failures | Mean target prefix | Mean full-vector candidates | Read reduction | Candidate ratio vs scalar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scalar_global` | `3742` | `0` | `422.98` | `601.18` | `87.59%` | `1.0000` |
| `rq_affine` | `3742` | `0` | `422.98` | `572.71` | `88.18%` | `0.9526` |
| `scalar_global+rq_affine` | `3742` | `0` | `422.98` | `572.64` | `88.18%` | `0.9525` |
| `rq_symmetric+rq_affine` | `3742` | `0` | `422.98` | `572.70` | `88.18%` | `0.9526` |
| `scalar_global+rq_symmetric+rq_affine` | `3742` | `0` | `422.98` | `572.63` | `88.18%` | `0.9525` |

## Interpretation

`RQ-affine` is the only useful shape from this pass.

The multi-bound intersections are technically safe, but the extra code bytes
and extra bound pass buy almost no additional candidate reduction. They should
not be promoted.

The observed gain is modest:

- about `4.76%` fewer full-vector reads than the scalar-global control;
- zero prefix coverage failures on q100 and q300;
- no change to final exact fused rerank semantics.

This is not a new ANN truth path. It is a better certified exact-fallback
vector-source bound.

## C Diagnostic Integration

The useful RQ-affine shape has been integrated as the generation-owned
`BM25VP2` vector section:

| Field | Purpose |
| --- | --- |
| `uint8[dimensions]` code per row | Per-row affine reconstructed vector. |
| `float4 row_min` | Per-row affine offset. |
| `float4 row_scale` | Per-row affine scale. |
| `float4 error_norm` | Certified L2 reconstruction error. |

The source-union diagnostic scheduler is:

```text
source_aware_verify_rq_affine
```

It is now the default product-shaped wrapper scheduler. It remains an
exact-fallback path: BM25VP2 changes vector-source ordering and reduces
full-vector reads, while final ranking still uses exact fused rerank over the
generation-owned score source.

Current implementation checkpoint:

- Python segment builder emits `BM25VP2` when source-union diagnostics are
  enabled.
- The table builder emits `BM25VP2` for product-shaped BM25v generations.
- C segment parsing validates the `BM25VP2` layout and canonical byte ranges.
- C source-union accepts `source_aware_verify_rq_affine`.
- SQL wrappers use `source_aware_verify_rq_affine` by default.
- Local C/Python smoke passed on `scifact --docs-limit 500 --query-limit 3`
  with set overlap `1.0` against both Python source-union and exact fused
  oracle.

Remaining promotion gate:

1. q100 wrapper parity: set overlap `1.0`, failures `0`;
2. q300 wrapper parity: set overlap `1.0`, failures `0`;
3. vector full-vector reads lower than `source_aware_verify_scalar_bound`;
4. union candidate and exact rerank counts unchanged;
5. BM25 main 10-run regression after C/SQL/AM changes.
