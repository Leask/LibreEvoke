# BM25v Q4 Vector Precision q100 Comparison

This compares the current product-shaped RQ-affine wrapper q100 gate with
the BM25VQ1 q4 public-wrapper q100 gate. Both paths keep BM25VV1 exact
rerank enabled; q4 must match exact top-k before any promotion decision.

| Metric | RQ-affine q100 | Q4 wrapper q100 | Delta |
| --- | ---: | ---: | ---: |
| Completed queries | 1342 | 1342 | +0 |
| Failures | 0 | 0 | +0 |
| Mean C/exact overlap | 1.000000 | 1.000000 | +0.000000 |
| Mean C union candidates | 334.030551 | 334.030551 | +0.000000 |
| Mean C exact rerank rows | 334.030551 | 334.030551 | +0.000000 |
| Mean elapsed ms/query | 30240.464676 | 30973.154806 | +732.690130 |

- Baseline artifact: `docs/performance/data/diagnostics/bm25v-source-union-v0-rq-affine-wrapper-q100-current.json`
- Q4 artifact: `docs/performance/data/diagnostics/bm25v-source-union-v0-affine-q4-wrapper-q100-current.json`
- Gate rule: Q4 is diagnostic unless q100 and q300 both preserve exact set parity.
