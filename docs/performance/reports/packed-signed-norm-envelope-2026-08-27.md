# Packed Signed Norm-Envelope Gate

Date: 2026-08-27

## Decision

Stop the packed norm-envelope route before Elm deployment or index rebuild.
The bound is conservative and exact, but it does not reduce physical posting
work beyond the current packed BMP bounds on the small scale ladder.

This result closes a narrow hypothesis: adding block-level document L1/L2 norm
bounds to the current sign-aware score bound is not the missing product
executor. It does not reject packed BMP, signed block bounds, or future layouts
that publish materially stronger threshold or block-order information.

## Experiment

The existing experimental executor uses this conservative block envelope:

```text
min(current sign-aware bound,
    query_l2 * max_block_document_l2,
    query_linf * max_block_document_l1)
```

The benchmark previously generated only positive impacts and query weights.
This gate added deterministic `signed_uniform` and `signed_clustered`
distributions so the route was evaluated on positive and negative query and
document coordinates. No product code, durable format, or lifecycle changed.

The benchmark's packed-size accounting also omitted the serialized block
membership bytes. The estimate was corrected before collecting results; the
serialized-size equality check now covers the complete packed artifact.

All runs used 64 indexed terms, 16 query terms, posting stride 20, top-k 100,
and five timing repetitions.

## Small Scale Ladder

| Surface | Norm p50 | Packed p50 | Norm postings | Packed postings | Fallback | Bound reductions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20K uniform | 0.583 ms | 0.608 ms | 16,000 | 16,000 | 1 | 0 |
| 20K clustered | 0.030 ms | 0.026 ms | 168 | 168 | 0 | 94 |
| 100K uniform | 0.944 ms | 0.984 ms | 80,000 | 80,000 | 1 | 0 |
| 100K clustered | 0.150 ms | 0.119 ms | 808 | 808 | 0 | 454 |
| 20K signed uniform | 0.532 ms | 0.512 ms | 16,000 | 16,000 | 1 | 0 |
| 20K signed clustered | 0.538 ms | 0.524 ms | 16,000 | 16,000 | 1 | 0 |
| 100K signed uniform | 0.781 ms | 0.773 ms | 80,000 | 80,000 | 1 | 0 |
| 100K signed clustered | 0.146 ms | 0.137 ms | 496 | 496 | 0 | 425 |

Every result was exact. In clustered cases the norm envelope frequently made
the numerical bound tighter, but the current packed BMP path already skipped
the same blocks. Decoded postings therefore did not change, and the added norm
calculation made the selective cases slower. Uniform cases remained
non-selective and fell back.

The admission gate required at least 15% fewer decoded postings, no fallback,
and no exactness loss before moving to Elm. No row reduced decoded postings at
all, so the gate failed at the synthetic stage.

## Relationship To Prior Work

This run does not reopen two already-closed executor families:

- commit `a213d7c5` implemented the exact essential-term product executor. It
  was about 1.9 times slower than packed exact on NFCorpus despite modest
  posting savings, and boundary relaxation moved quality before latency;
- commit `8e03a49f` tested query-mass candidate generation followed by exact
  forward completion. At 250K it increased latency and read about 108 MiB of
  forward data, while small-k candidate coverage collapsed.

The current evidence therefore rejects another query-time wrapper around the
same authority. A future experiment must change a structural input to the
cost equation, such as publication-time block ordering or a genuinely cheap
exact threshold seed. It must first demonstrate lower decoded work on a small
fixture before using Elm, and must not use full forward-row completion.

## Verification

```text
cmake --build /tmp/ii42-packed-bounds-build.PjhBm5 -j8
ctest --test-dir /tmp/ii42-packed-bounds-build.PjhBm5 --output-on-failure
git diff --check
```

The core unit test passed. Product deployment and Elm qualification were
intentionally not run because the scale-ladder admission gate failed.
