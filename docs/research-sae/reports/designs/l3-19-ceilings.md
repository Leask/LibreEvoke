# L3.19: can the same keys ever recover the missing gain?

2026-12-29 UTC, before implementation. Ann CPU, generated data only.
[Original TRAIN screen](l3-4-paired.md) · [trace](l3-4-trace.md) ·
[disjoint blockers](../l3-0-rank.zh.md) · [local experiment](l3-18-competing.md).

Do not rerun the 250 documents or the 531 topics, score a real panel,
change a runner or its hashes, or open hidden families. No extra retrieval
arm, candidate set, label collection, optimizer, identifier log or GPU.
This is a method for a later separately authorized TRAIN observation.
If not usable without changing the approved experiment, defer it.

## Claim

The ledger of ranks and support alone cannot tell if even unlimited
redistribution of the original query mass can put an item in the top ten.
Construct two problems with identical complete frozen, lexical and SAE
rank traces but different attainable outcomes. Show a candidate for the
open case and a strict certificate for the closed case. Also exhibit a
closed case where the optimistic test is inconclusive. Do not assume that
a larger ceiling implies a feasible movement.

Use the immutable positive FP16 query vector w on Q, total M, nonnegative
D192 impacts x on Q, frozen S = w.x and L = alpha times raw BM25.
No ID merging. Eligibility is S+L>0. Analyze four nested relaxations:

1. Band: same mass, each weight in [0.5,1.5] times its own w. Lower
   L+0.5 S. For a judged upper start with half each weight, fill 0.5 M
   at largest x first, each extra at most w. This relaxes the spectral head.
2. Mass: lower L, upper L + M max(x). Includes the closure with zero
   weights (zero-score items still not returned). Not an adaptive DF test.
3. Scale: lower L, upper unbounded where S>0, else L. Allows arbitrary
   finite nonnegative semantic weights on Q. Also covers varying any
   strictly positive lexical multiplier by rescaling the score in exact
   arithmetic. Do not infer anything about signed or non-additive models.
4. Eligibility alone: no positive floors; any supported item can lead.

These are independent document intervals, not independently chosen queries
at serving. Use one untouched sparse score stream. During grading, omit all
judged positions from the external competitor set, keep the largest 100
external floors for each of just two lower bounds and the original two
component scores at judgments. Read only the judged Q coordinates by
lookup from the same immutable semantic tiles. No second corpus scan.
Verify reconstructed S exactly and all original columns against their own
components. Widen finite bounds outwards by a relative 1e-9 for arithmetic
(raw lexical and scaled additions need not round together). Restrict to
<=65536 matched terms and original FP16 weights. Check zeros, never
perturb ranks or break score ties in the evaluation itself.

## From intervals to graded utility

Split linear gain into three indicators grade >= h for h=1,2,3. For
each indicator independently, raise all active qualifying positions to
their upper scores, lower every other position to its floor and resolve
ties in favor of the indicator. If the ith largest qualifying upper is u
(one-based), rank i plus the number of nonqualifying floors strictly
above u is optimistic. Use the first 100 external floors, since saturation
cannot affect a cutoff <=100. Include lower-grade judged competitors
once, and all aliases and unjudged positions, without inferring grades.
Sum the three optimistic DCGs and divide by the original ideal. Recall
uses only h=2 divided by all useful judgments. Preserve empty denominators.
The three optimistic permutations need not agree. This is a veto, not a
model, an estimate of attainable gain or a way to select a head.

## Falsification and boundaries

- Independently enumerate tiny score boxes and ties. Compare against
  exhaustive two-key redistributions, including values outside the band.
  Exercise identical responses, no lexical or semantic match, saturation,
  alias multiplicity, FP16 extremes, row permutations, conflicting strong
  competitors, corrupted component and order, and no-gain topics.
- Require nested metric ceilings, all 43 original hybrid outcomes below
  the band ceilings, full metrics, traces and work byte-equivalent to
  ordinary evaluation. Use 2,303,643 synthetic positions, Q64/D192, same
  repeated-tile geometry and seed 34011 as L3.4a; one original readout
  and one instrumented readout, independent direct full-position checks
  of floors, maximum 120s and 3 GiB per process. One numerical thread.
  Reproduce the deterministic receipt. Stop on any mismatch.
- A small gap between the band ceiling and an existing head can veto
  further band work for that objective. A large one cannot promote
  reweighting. For a future independently locked use require aggregate
  results on all original topics, account separately for support, and
  compare against the original Dense and frozen readouts. No estimates
  on T2 from this method check. No changes to the primary or final gate.
