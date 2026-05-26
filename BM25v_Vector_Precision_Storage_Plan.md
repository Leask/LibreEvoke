# BM25v Vector Precision Storage Plan

## Summary

BM25v separates external vector source precision from internal index precision.
This keeps PostgreSQL compatibility broad while letting the index choose a
smaller physical representation for search.

The default is intentionally simple:

- `source_precision = auto`
- `index_precision = auto`
- `exact = true`
- automatic index precision preserves the source precision up to `f32`
- `float8[]` / `double precision[]` therefore default to `f32` inside the
  index, because larger than 32-bit precision has little practical value for
  this search path

## Precision Model

| Precision | Meaning | Default role |
| --- | --- | --- |
| `f64` | 64-bit floating point source | source-only by default |
| `f32` | 32-bit floating point payload | default maximum index precision |
| `f16` | 16-bit floating point source or payload | supported precision tier |
| `q8` | BM25v-owned 8-bit quantized vector source | product vector optimizer tier |
| `q4` | BM25v-owned 4-bit quantized vector source | compact experimental tier |

The ordering rule is strict: the index precision must not exceed the source
precision. A `f16` source can be indexed as `f16`, `q8`, or `q4`; a `q8`
source can be indexed as `q8` or `q4`; a `q4` source can only be indexed as
`q4`.

## Storage Sections

| Section | Purpose | Current status |
| --- | --- | --- |
| `BM25VX1` | Vector field declaration: source type, source precision, index precision, exact policy, metric, and section list | implemented |
| `BM25VP2` | Existing q8 affine vector source used by the current C source-union path | implemented and product-active |
| `BM25VQ1` | Generic BM25v affine-quantized vector payload for `q4` and `q8` readers | implemented in segment/build/C diagnostic path |
| `BM25VV1` | Full `f32` vector payload for exact rerank | implemented and default when `exact=true` |

`BM25VQ1` is now wired through the C diagnostic source path for q4/q8 affine
codes. It is not the default product vector source until the q100/q300 parity
gate passes. The product-safe path remains `BM25VP2` plus `BM25VV1` exact
rerank.

`index_precision=f32` means the exact vector payload is capped at `f32`; it
does not forbid a lower-precision q8 optimizer section. This preserves the
current product performance shape while keeping the final score exact.

## Builder Contract

The table builder now accepts:

```text
--vector-source-precision auto|f64|f32|f16|q8|q4
--vector-index-precision auto|f64|f32|f16|q8|q4
--no-vector-exact
```

`auto` source inference recognizes common PostgreSQL, pgvector, and VectorChord
type names:

- `double precision[]` / `float8[]` -> `f64`
- `real[]` / `float4[]` / `vector` -> `f32`
- `halfvec` -> `f16`
- `rabitq8` -> `q8`
- `rabitq4` -> `q4`

Native integer arrays can be supported later as fixed-point sources, but they
need explicit scale / zero-point metadata before they are safe as embeddings.

## Exact Policy

`exact=true` is the default and stores the `BM25VV1` full-vector rerank payload.
This keeps the final BM25+vector result exact while compact vector sections
only drive candidate ordering or pruning.

`exact=false` is allowed as a storage policy, but it should stay diagnostic
until an approximate public API is explicitly designed. It must not become the
default product path.

## Current Gate

- `BM25VQ1 q4` and `BM25VQ1 q8` have local smoke coverage through the C
  diagnostic path with exact rerank enabled.
- The active q100 parity gate is `q4 + exact=true`. Promotion requires q100 and
  q300 set parity against the current Source-Union V0 wrapper path.
- `BM25VP2` remains the product-active vector optimizer until that matrix
  passes.

## Next Steps

1. Finish q100 parity with `q4 + exact=true`; if it passes, run q300.
2. Compare q4/q8 candidate work, full-vector reads, and query latency against
   the current `BM25VP2` path.
3. Keep `exact=true` as the product default. `exact=false` remains diagnostic.
4. Add multi-vector field declarations only after single-vector precision
   metadata is stable.
