# BM25v Tail-Aware Proof Read-Work Analysis

This diagnostic validates real `BM25VU1` sections written into kept source-union segment artifacts. It does not change production SQL or scheduler behavior.

- Source outputs: `/tmp/bm25v-tail-aware-proof-read-work-20260506/summary.json`
- Decision: `candidate_medium_read_work_pass`

| Case | Query | Exact | Tail rows | Proof blocks | Proof rows | Proof bytes | Row gain | Block gain | Payload byte gain | Missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scidocs10k-trunc1536 | 5 | yes | 20 | 20 | 20 | 320 | 1.250 | 0.950 | 80.312 | 0 |
| scidocs10k-trunc1536 | 11 | yes | 40 | 30 | 40 | 640 | 2.525 | 1.567 | 162.231 | 0 |
| scidocs10k-trunc1536 | 14 | yes | 20 | 18 | 20 | 320 | 1.300 | 1.056 | 83.525 | 0 |
| quora5k | 5 | yes | 20 | 18 | 20 | 320 | 1.350 | 0.944 | 86.737 | 0 |
| quora5k | 11 | yes | 20 | 18 | 20 | 320 | 1.200 | 1.056 | 77.100 | 0 |
| quora5k | 14 | yes | 20 | 18 | 20 | 320 | 1.000 | 0.944 | 64.250 | 0 |

A passing result means the diagnostic physical source can prove the same reconstructed BM25 tail rows with fewer actual read units than the current row-upper prefetch telemetry. It is still only a candidate source; scheduler integration remains a separate step.
