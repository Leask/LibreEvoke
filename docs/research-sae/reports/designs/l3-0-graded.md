# L3.0g: score audit before interpreting full retrieval

[Score protocol](l2-88-score.md) · [Restart lineage](../l2-88-recovery.zh.md)
· [Joint replay](l3-0-replay.md) · [Seven-arm check](../../../../scripts/l3_reference_crosscheck.py)
· [Graded reader](../../../../scripts/l3_graded.py)

Decided before any completed d8804 result. This is an extra verification
step, not an additional student, model-choice panel or training launch.
No scoring until the reviewer has checked d8803 and d8804 terminal receipts,
elapsed and peak budgets, locks, lineage and immutable file checksums. Keep
the stricter time check: prior 9,900 s plus the entire resumed process time
must be below 64,800 s, even if time inside the experiment itself passes.
The original d8804 exhaustive check on 32 queries is still mandatory.

## Binary verification only

- Only the already exposed Bengali FIT inputs permitted by the parent
  protocol. Keep the two sealed panels closed. Use the existing mapping,
  query rows and frozen archived updates. No new access to a mixed query
  file, no reading additional rows for convenience, no re-encoding.
- Authenticate the CPU-only audit package independently. Import the
  original j3002 (17 files) and d8804 (95 files) from their respective
  pinned paths. Reuse j3002.prepare to authenticate the produced tables,
  all 21 paired estimates and the bootstrap draws. Do not run the joint
  diagnostic itself until the extra checks pass.
- Score each of the five sparse systems by term accumulation in canonical
  key order including lexical additions. Reuse stored FP64 cosines expanded
  by slot for each of the 297,265 individual IDs. Recheck both global
  energies independently by population variances and recompute the ratio.
  Same two dense systems with no positive threshold. No recalibration.
- Map the L2 1/3 grades to 0/3 only for the independent reader. Check the
  original **binary** nDCG@10, R@100, judged fraction at ten and strict
  preference with half credit on ties. Include all query rows, all four
  fields for each arm: 531 x 7 x 4 = 14,868 values. Per-value absolute
  tolerance 1e-12, relative tolerance 1e-12 for energies and the positive
  scale. Reject any mismatch. Do not use the additional graded or MRR
  diagnostics on Bengali for selection. This checks measurement, not
  correctness of shared inputs, teacher vectors or label completeness.
- Isolated CPU on Rio, one thread, offline, no CUDA; nonblocking L2/gpu0.lock
  covering the complete real check, no live parent, >=16 GiB available
  memory and disk at start. Stop at 1,800 CPU or 2,400 elapsed seconds,
  12 GiB RSS, manual stop, changed inputs or failed assertions. Keep
  checksums, timing, peak and maximum field errors only. Preserve failed
  evidence; never relaunch the capture to repair a verifier. Synthetic
  dependency tests do not use real artifacts, labels or the GPU lock.

## Distinct future graded contract

This does not authorize a real T²Ranking experiment or any threshold
change. Before that, separately lock its TRAIN split, supervision,
exposure checks, scorer, seeds and matched compute. Keep all eligible
competitors regardless of judgment. Count unjudged positions for rank,
but never treat missing relevance as an explicit negative label. Report
judged coverage, zero-gain and no-useful counts; all-zero denominators
contribute zero, not a deletion.

[Original T²Ranking, sections 4.1, 6.1 and 6.2](https://arxiv.org/pdf/2304.03679#page=8)
uses grades 2 and 3 for retrieval MRR@10 and Recall@50 and @1000.
Linear gain is used for its graded reranking measure. Our full-corpus
graded nDCG@10 and binary recall at 100 are development readouts,
not that paper's reranking result or a replacement for a locked panel.
The separate binary nDCG@10 readout isolates useful versus non-useful.
Tie expectation follows the [position-wise principle for DCG](https://marc.najork.org/papers/ecir2008.pdf#page=7).
The following conditional decomposition is a project diagnostic.

Fix a tie realization and keep every useful slot (2/3) in the top ten
at exactly its original rank. Weak grade-1 discount is W; U is the sum
of occupied useful discounts. H is the sum on actual grade-3 slots.
Let F(j) sum the largest j useful discounts present, capped at the
number of slots. Counts of grade-3 IDs inside the top ten, among all
eligible hits, and anywhere judged are i, a, t respectively.

$$
\mathrm{DCG} = W + 2U + F(t)
 - [F(i)-H] - [F(a)-F(i)] - [F(t)-F(a)].
$$

These three gaps are nested, respectively allowing a reorder only of
selected useful hits, a swap with another eligible useful hit, and a swap
with a useful hit absent from the score support. They are nonnegative in
one system, not independent effects between systems. A model that loses
all useful hits has zero fine gaps. Compare levels and paired changes
including W and the entire useful-slot ceiling. No query-time swaps.

For a complete tie of size n with u useful members, the zero-based
j-th useful slot is at offset p with probability

$$
\frac{\binom{p}{j}\binom{n-p-1}{u-j-1}}{\binom{n}{u}}.
$$

At a partially admitted tie first condition on counts of grade 2, grade
3 and all others in the drawn positions (multivariate hypergeometric).
Then apply the same formula to that selected group. Take the expectation
of each gap before dividing by fixed ideal DCG. Do not maximize over
fractional average membership. One available slot shared by tied 2 and
3 has no *within* ordering gain. A sparse zero is absent; a dense zero
or negative is rankable. A missing grade-3 score cannot by itself prove
a missing atom, a teacher error, or a particular training intervention.
