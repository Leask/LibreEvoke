# L2.87: does the competition signal reach the positive?

[Series](l2-series.md) · [Band](l2-85-band.md) · [Decomposition](l2-86-separate.md) · [Earlier mean bridge](../l2-25b-transfer.zh.md)

This is one diagnosis, not another model screen. The L2.85 aggregate
outcome and L2.86 training-side decomposition are known. No new teacher,
gradients, mining, labels, target reuse or change to the Band decision.
End this source-only diagnostic series here. The next yardstick is full
retrieval against strong dense, not another proxy gain.

## Question

If within-list learning generalizes to excluded questions but positive
vs unjudged agreement does not, the absent comparison deserves attention.
If neither generalizes, increasing loss complexity on the same 531 topics
is unjustified. If both improve, do not assume a missing edge is the main
bottleneck. Recheck the human labels and actual cost instead.

Use the existing 531 Bengali FIT topics, 243 components and the four
original 16+16 slates per topic. Score each with the topic's *excluded*
fold, never the model trained on that topic. Use the same teacher inputs
and cached Hybrid, Token, Band, WrongBand and Human. The slates originate
from the other four training splits: question exclusion for the evaluated
model does not imply that the documents, teacher or source are new. Do
not use this diagnostic to fit a model or to claim independent transfer.

Measure, separately for the first 16 and the near-100 group:

- Within-16 concordance against WeMM, as in L2.86.
- Known-positive versus each unjudged item's concordance with the teacher,
  not the fraction where the positive wins. Report that latter fraction
  for WeMM separately. Do not turn a teacher preference into a label.
- Also check strict human pair accuracy against the full retrieval tables.
  Recompute all L2.85 paired intervals from the saved full-corpus outcomes.

Use raw sign, give half credit to student ties, omit exact teacher ties.
Report tie counts and fail on wholly undefined cells. Average comparisons
per slate and four slates per question, then weight questions equally.
Compare Band to Hybrid, WrongBand, Token and Human with the L2.85 4,096
component draws, seed 28201. Use lower bounds above zero against both
Hybrid and WrongBand for evidence of alignment in each band. Require
a positive lower bound vs Token before attributing an incremental gain
to the new slate. An interval crossing zero leaves the contrast unresolved.
These are descriptive comparisons conditional on the fitted weights,
not a promotion gate. Publish only aggregate results and hashes.
