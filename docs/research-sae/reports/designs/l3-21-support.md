# L3.21b: does atom amplitude carry matched evidence beyond identity?

2026-12-29 UTC, after the [TRAIN census](l3-21-reversals.md), before any model
output on this bank. The E vs C supply is 3,921 / 629 / 155 disjoint questions
(any / TF / TF and length), so use exactly the 629 TF-matched questions,
SHA-256 f78ba145a8995b85c623241540c32e7175a4b28b30b30e7403f36cd188be5d8e.
No E vs N scoring (210 TF questions overlap), no training, model selection,
or additional splits. This asks if a sentence supports the requested claim,
not if either document is on topic.

[L1.33](../l1-33-reference.zh.md) adjusts document priors, [L2.6a](../l2-6a-token.zh.md)
examines MaxSim, [L3.20](../l3-20-binding.zh.md) hard-routes synthetic examples.
Do none of these. Hold real postings, support, per-side total weight and all
documents constant. Uniform on one side = expected dot score averaging random
permutations over that side's positive keys (not expected rank). Four cells:
original, flat query, flat document, both flat. Extra key-count and length
controls discriminate matching from activity. Use no crossover fit.

## Locked readout

- Same checked mSlideOn CPU SDPA, Q64 D192 FP16 weights; first 32, then 256,
  then all rows with unchanged exact prefixes. Batch 8, last partial allowed.
  Interleave E and C with lower hash of original text first, restore order for
  analysis. Verify model inputs, both postings and independent scores. Require
  finite, nonempty codes and exact ties between both lexical scores when
  length is removed. Check same-side input aliasing. No fitted coefficients.
- For each pair i and query j let H(j,i) be 1, .5 or 0 for E winning, tied
  or losing against C. Compute all n by 2n exact sparse scores. The primary
  observation is H(i,i) minus the average H(j,i) over all OTHER j. This
  cancels any entirely document-only order; it does not purge every bias
  or turn off-topic pairs into labeled judgments. Each estimator uses the
  identical 628 alternative questions, not fresh random negatives.
- Primary: native minus both-flat in this contrast. Use a delete-one-text-triple
  jackknife, removing both its row and its column from each contrast.
  Report mean +/- 1.96 SE as conditional diagnostic only: shared caption subjects,
  the greedy design and unknown image IDs prevent certification. A positive
  lower endpoint AND positive own-query gain AND a positive native interaction
  lower endpoint are required to attribute discriminative evidence to amplitude.
  A negative upper endpoint with own-query loss rejects that hypothesis here;
  otherwise inconclusive. Split any change between query and document by
  averaging both insertion orders; also report the interaction. Compute the
  same paired differences on raw own-query wins and on the unrelated-query
  control. Neither attribution chooses an encoder.
- Also report ties and gross changes, binary intersection, short-document
  preference, score of both labeled documents vs all others (tie-expected
  top-10 and top-100 inclusion, **not** relevance), count visits and NNZ.
  Include BM25 (positive log1p IDF, k1=1.2, b=.75 or 0, query words counted
  once) and native + 0.004739119311605699 * BM25 (.75) for context only.
  This coefficient from [T2 FIT](../l3-1-first.zh.md) is not calibrated for
  English or claims. Do not count the unjudged as negatives. Report the
  native vs both-flat change in the subset with equal word length within
  these 629, not in the separately selected length bank. Preserve all examples.
- Stop on verification failure. Single local CPU thread per run, offline
  receipt, <= 6 GiB peak and 420 seconds per stage. Inputs in RAM only.
  Do not change existing arms, production, or grant training permission.
