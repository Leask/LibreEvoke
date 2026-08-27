# Accelerator Candidate Alpha-Mass Gate

Date: 2026-08-27

## Decision

Stop the document-side accelerator candidate-alpha implementation at the 20K
gate. It preserves the exact root and exact forward scoring authority, but it
does not reduce the candidate references or clusters that dominate the current
accelerator route.

The broader publication-time optimization remains open. Its pruning unit must
move from document occurrences to term or cluster ranges so it changes the
physical candidate geometry before forward scoring.

## Tested Shape

The experiment retains the shortest descending-impact semantic prefix that
carries the configured mass inside each document field, but applies that
prefix only while deriving accelerator candidate references. It does not
change packed postings, forward rows, block bounds, lexical postings, exact
candidate scores, WAL, or root lifecycle.

This is deliberately more conservative than index-time document alpha-mass:
the exact root remains unchanged and a missing candidate can still be reached
through exact fallback.

## 20K Result

Both variants used the same 20K FIQA fixture, 32 queries, top-k 100, five
repetitions, candidate multiplier 16, and the same candidate binary.

| Metric | Candidate alpha 1.0 | Candidate alpha 0.50 |
| --- | ---: | ---: |
| Candidate references examined | 41,792 | 41,792 |
| Clusters opened | 653 | 653 |
| Documents scored | 359,188 | 359,116 |
| Query bytes | 232,890,880 | 232,893,776 |
| Accelerator p50 | 1,687.08 ms | 1,681.66 ms |
| Accelerator p95 | 2,188.76 ms | 2,187.83 ms |
| Mean overlap against exact | 0.988125 | 0.987813 |
| Minimum overlap against exact | 0.92 | 0.92 |
| Exact h0 p50 | 44.61 ms | 44.72 ms |

The approximately 0.3% latency movement is noise: references and clusters are
identical, scored documents change by only 72 out of about 359K, and query
bytes increase slightly. The candidate route is also much slower than the
exact packed route on this surface.

The reason is structural. The builder ultimately retains at most 64 top-impact
documents for each selected term. Removing low-impact occurrences inside a
document normally removes occurrences that were already below those per-term
top-64 lists. The transform therefore does not change the accelerator's
physical candidate source.

## Benchmark Correction

The fixture was changed to the product's eventual semantic lifecycle, but its
validation still required synchronous CREATE INDEX encoding to report
`encoded_texts == docs`. That produced a false failure after the index, deep
audit, semantic completion, and derived accelerator were ready.

Validation now checks zero pending semantic completion and `converged=true`
for eventual indexes. The synchronous encoded-text and batch checks remain for
non-eventual fixtures.

## Next Boundary

Do not sweep this document-side candidate alpha. The next publication-time
oracle must directly reduce one or more of:

- selected-term retained references;
- query-opened clusters;
- candidate-union documents;
- forward chunks and bytes;
- exact documents scored.

A term- or cluster-level cumulative-mass directory can be tested without a new
lifecycle: publish it with the existing derived accelerator, keep the packed
root authoritative, and use existing forward rows only for the reduced
candidate union. It must pass a local work gate before Elm qualification.

## Artifacts

```text
/Volumes/Betty/Tmp/ii42-accelerator-candidate-alpha1-20k.json
/Volumes/Betty/Tmp/ii42-accelerator-candidate-alpha05-20k.json
```
