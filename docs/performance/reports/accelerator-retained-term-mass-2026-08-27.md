# Accelerator Retained-Term Mass Gate

Date: 2026-08-27

## Decision

Reject retained-term cumulative-mass pruning at the local 20K gate. Do not run
it on Elm, do not sweep the retained mass, and do not combine it with index-time
document alpha.

The experiment changed the intended physical object: each selected semantic
term's existing top-64 retained-document list was sorted by impact and reduced
to the shortest prefix carrying 50% of its retained impact mass. Lexical lists,
the packed root, forward rows, exact candidate scores, fallback, CRUD, and the
worker lifecycle were unchanged.

## Same-Binary Result

Both runs used the same 20K FIQA fixture, 32 queries, top-k 100, five
repetitions, candidate multiplier 16, and the same candidate binary.

| Metric | Retained mass 1.0 | Retained mass 0.50 | Change |
| --- | ---: | ---: | ---: |
| Retained references examined | 41,792 | 25,124 | -39.88% |
| Owned candidate bytes | 1,254,264 | 990,832 | -21.00% |
| Accelerator directory bytes | 2,065,308 | 2,065,308 | 0.00% |
| Residual documents | 344,311 | 344,301 | -0.003% |
| Residual postings | 786,734 | 786,693 | -0.005% |
| Documents scored | 359,205 | 353,540 | -1.58% |
| Query bytes | 232,891,048 | 232,506,688 | -0.17% |
| Accelerator p50 | 1,700.59 ms | 1,686.58 ms | -0.82% |
| Accelerator p95 | 2,222.96 ms | 2,429.59 ms | +9.30% |
| Mean O@100 against exact | 0.988125 | 0.986250 | -0.001875 |
| Minimum O@100 against exact | 0.92 | 0.89 | -0.03 |
| Exact packed p50 | 43.62 ms | 43.65 ms | +0.09% |

Both result files passed benchmark validation. Exact packed-route latency was
stable, which supports the same-binary comparison.

## Diagnosis

The experiment successfully reduced the selected-term retained lists, unlike
the earlier document-side candidate-alpha transform. However, those lists are
not the dominant candidate source on this route. Residual candidate generation
contributes approximately 344K document events and 787K posting events across
the query set, and remains unchanged by the retained-list transform.

Consequently, fewer retained references do not materially reduce the candidate
union, forward chunks, exact documents scored, or query bytes. The p50 movement
is below the 10% admission threshold and the p95 regression makes promotion
unsafe.

This result closes two progressively deeper but insufficient publication-only
pruning units:

1. document occurrence pruning did not change per-term top-64 lists;
2. per-term top-64 pruning changed references but not dominant residual work.

The next structural experiment, if pursued, must organize or reduce the
residual candidate source itself. Another retained-mass threshold cannot solve
this bottleneck.

## Product Implication

Index-time document alpha `0.50` remains valuable because it changes the
authoritative posting root before accelerator derivation. It has already shown
large-root index-byte and native latency reductions, although its NFCorpus
quality regression requires an explicit opt-in fast profile.

The retained-term transform does not add a second lifecycle and is safe as a
research oracle, but it provides no product benefit worth carrying forward.

## Artifacts

```text
/Volumes/Betty/Tmp/ii42-retained-term-mass100-20k.json
/Volumes/Betty/Tmp/ii42-retained-term-mass050-20k.json
```
