# BM25v Tail Vector-Upper Probe

This diagnostic validates `BM25VU2`: a direct row projection of quantized vector codes plus error radii. Unlike `BM25VU1`, this payload can compute the query-dependent vector upper bound.

- Source outputs: `/tmp/bm25v-tail-vector-upper-20260506/summary.json`
- Decision: `tail_vector_upper_probe_mixed_fallback`
- Used / fallback: `5` / `1`
- Total row-read gain: `1.593x`
- Total vector payload-byte gain estimate: `1.574x`

| Case | Query | Exact | Tail rows | Current rows | VU2 rows | Current bytes | VU2 bytes | Row gain | Byte gain | Missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scidocs10k-trunc1536 | 5 | yes | 20 | 25 | 20 | 25700.000 | 20800 | 1.250 | 1.236 | 0 |
| scidocs10k-trunc1536 | 11 | yes | 40 | 101 | 40 | 103828.000 | 41600 | 2.525 | 2.496 | 0 |
| scidocs10k-trunc1536 | 14 | yes | 20 | 26 | 20 | 26728.000 | 20800 | 1.300 | 1.285 | 0 |
| quora5k | 5 | yes | 20 | 27 | 20 | 27756.000 | 20800 | 1.350 | 1.334 | 0 |
| quora5k | 11 | yes | 20 | 24 | 20 | 24672.000 | 20800 | 1.200 | 1.186 | 0 |
| quora5k | 14 | yes | 20 | 20 | 20 | 20560.000 | 20800 | 1.000 | 0.988 | 0 |

Interpretation: a pass means the direct vector-upper source can cover the same reconstructed BM25 tail rows and avoid current range overread. This remains diagnostic until a guarded PostgreSQL scheduler path can select it and fall back to the existing exact path.
