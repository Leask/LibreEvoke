# L3.0 supplement: was the same target already in the first 100?

2026-12-29 UTC, before d8803 ends. [Original plan](l3-0-replay.md) ·
[Judgment sensitivity](l3-0-judgment.md) · [Overlap](../l3-0-paired.zh.md).

The two original cutoffs measure different quantities. Nonzero sparse
support does not imply admission. If a teacher improves nDCG@10 with
unchanged R@100, its added top-ten credit might come from a document
present at ranks 11-100, or from another positive outside the first
100. Neither aggregate identifies which. Check that distinction on
the **same** positive, not two independently averaged reports.

## Fixed data and calculation

No new query, retrieval arm, ranking, refit, choice of threshold,
intervention or held-out data. No reranker. Only the existing
WeMM minus Token and WeMM_BM25 minus Hybrid development comparisons.
Do not touch locked producer code, results or any existing reader.
Read real scores only after the original d8803, d8804, independent
slot check, g3001, j3002 and target-credit checks pass. The caller
holds the existing CPU-only exclusive lock. Use the same verified
j3002.prepare, ledger, stats and resamples as the other readouts.
No separate job. Fit inside the existing supplemental limits or
report unavailable. Do not open the sealed queries or use results
to select models on the 531.

1. Verify IDs, topic and group alignment, work, support, full-corpus
   signed teacher scores and positive-only student scores as in the
   original supplement. Use original IDs, even with shared teacher
   slots. Check per-positive changes at both cutoffs and per-arm
   table values to absolute 1e-12. Check the resulting three nDCG
   totals against the original stats including paired intervals.
2. For each known positive, use the student's raw tie-averaged
   probability r of inclusion at 100 before normalization by the
   number of positives. Partition exactly once as:
   admitted (r=1), boundary (0<r<1), below (r=0, score>0), absent
   (score=0). An ineligible zero never counts as a boundary tie.
   A tie across both cutoffs may have nonzero student nDCG credit.
3. Within each category sum positive, negative and signed changes in
   normalized per-positive nDCG@10. Use the archived changes themselves
   after verification, without a rounding threshold or multiplying
   them by r. The two outsider bins must have zero negative mass.
   Group by topic, then aggregate with the fixed 243-group, 4,096-draw
   paired scheme, never normalizing by net gain. Report shares of
   **all** positive credit and the number of undefined draws.
4. Contrast admitted versus below + absent as shares of all positive
   changes. Also bound ambiguity from the separate boundary bin by
   assigning its entire mass to one side or the other. Recompute within
   every draw. If any denominator vanishes or the span from the lower
   endpoint's 2.5% quantile to the upper endpoint's 97.5% quantile
   contains zero, do not even describe predominance. This is a
   conservative description, not a causal effect, a simultaneous
   confidence interval or the benefit of any reranking procedure.
   Keep the central decomposition and training gates unchanged.

## Verification before use

Synthetic only. Require indistinguishable cutoff aggregates with
opposite same-ID explanations, both boundary extremes, complete
cross-cutoff ties, a negative teacher score winning, sparse zeros,
duplicate teacher slots, exact group draws with zero denominators,
and detection of permuted targets or changes that cancel in totals.
Test on a streaming full-width constructed fixture, without materializing
a second real score table. Only aggregate results may leave the job.
