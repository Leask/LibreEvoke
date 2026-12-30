# L1.264: do privileged directions survive adding BM25?

Use the same TRAIN title lists, query strings, grades, assignments
and all twelve L1.251 actions. No reranking, no model fit, no US
or sealed records. Neither a dense comparison nor a deployment
estimate. Test each site with the same two fixed lexical channels:

* L1.1 corpus BM25 (casefolded Unicode word runs).
* The same BM25 over within-run overlapping character pairs. Keep
  singleton runs. No dictionary, translation or tokenizer training.

Rebuild the unsupervised title index once per site and channel on
all original 2,048 lists (same title cap). Scalar BM25 reference
must agree. For the source parity of the original slates, take the
square root of the ratio of across-query mean within-half variances
of the base sparse score and BM25. This sets lexical and semantic
units using only unmodified scores, never grades, and weights each
list equally. Use that one coefficient across all opposite halves.
IDF and length statistics are for the whole site index. No sweep.
The pilot scores 32 lists with the same index and constants. Require
prefix replay, grade/order match, score-only baseline replay and
identical lexical scores for every movement arm.

Report held differences to unchanged hybrid, unknown metric
differences zero and two directions averaged before query means.
Primary: H (full human direction) vs unchanged, raw, its own mirror
and B (far signs from semantic base) must pass L1.251 paired screen
in both sites with both lexical channels. Use exact unscaled BM25
gap signs in float64 products of the stored float32 lexical weights
to partition human-strict pairs by lexical tie, correct and wrong.
Report counts of pair repairs/damage and contributions to the
overall strict gain with the original denominators. A distinct
diagnostic: require net positive non-tie contribution in all four
cells before attributing gains beyond lexical ties. No claims for
unseen data. Do not select a tokenizer from this test.
