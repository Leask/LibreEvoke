# L3.4a: same collection, distinct rankings, one posting traversal

2026-12-29 UTC. Engineering lock before synthetic scores. See
[original experiment](l3-1-first.md), [protected contrast](l3-1-first-fit.md),
[ordered additions](l3-0-lex-score.md), [stream](l3-0-stream.md),
[grades](l3-0-graded.md), [document lock](l3-3-corpus.md).
No access to any real evaluation question, third pair, model parameters
or label. Not permission to score after the encoder exits.

## Question

Can we score the original 42 heads and three sparse controls on all
2,303,643 positions, sharing only input reads and never a candidate list?
The straight reference needs 45 independent calls for each of 3,297
questions (148,365 calls; over 341 billion score positions). We can
afford tiles, not a question by document by arm tensor. Sharing execution
is an offline evaluation optimization, not a deployment or DF-work gain.

- Use the exact FP64 additive convention in l3_stream: canonical atom
  order, then original lexical column order with IDF rounded to FP32
  and per-document TF impact to FP16. Do not add a pre-summed lexical
  subtotal. Do not use slate normalization, candidate clipping, reranking,
  query-specific calibration, or reassignment of ties. All arms are
  positive on the same semantic support. Each must count its own postings.
  Include frozen SAE, raw BM25 and frozen hybrid as independent controls.
  Dense and Dense + BM25 are separate arms, not modeled by a sparse zero.
- Retain every posting. Score whole tiles for all heads using ordinary
  FP64 multiplication then addition, not sparse BLAS with unconstrained
  reduction order. Reduce after scoring only. Keep each head's 1,000
  best positive values, multiplicity spilling across the last tie,
  all judged scores and eligible count. A discarded position below the
  current frontier can never count at a future top-1,000; equal scores
  must count until the threshold rises. No document is omitted from the
  denominator. Check all ties, including entirely unjudged cutoffs.
- Before any real inference, exercise centered weight projection on
  normalized token/atom features with inactive slots and verify the
  frozen identity, relative multiplier, support, mass and drift.
  Compare every score, visit count, tie-aware reader metric, eligible
  count, and judged position with independent calls to the existing
  scorers. Require bit identity of final scores and exact metric parity.
  Include multiple tiles, the short tail, all-zero scores, overflow,
  oversized ties crossing chunks, a moving tie boundary, no-useful
  topics, unjudged rivals and the two-channel rank-101 counterexample.
- Ann only, one local process and one numerical thread. Dry-run the
  actual document count and all 45 sparse systems once on **synthetic**
  repeated tiles with a short tail and skewed frequencies. No persistence
  of arrays; no real topics, training, external downloads or Rio lock.
  Check at least the three controls and first/last changed heads against
  the reference, including all original metrics. Record input work,
  elapsed and peak memory, not an SLA or a Rio estimate. Stop on any
  mismatch or if the synthetic readout exceeds 3 GiB RSS or 120 seconds.
  Any future readout must additionally authenticate original order,
  source artifacts, scales, seeds and weights, pin the independent
  strong baselines and pairing statistics, and pass the live job gates.
