# L4.21 diagnostics after j75

Locked policy vs locked local: 56 extra edits, three more repairs but
zero additional nDCG/recall. a41302 exceeded the total and p95 budget.
Do not change lock, thresholds or model. Check:

1. For actions that truly improve the held panel without breaking
   protections, separate held spend from fit spend. How many are still
   present at the slate, argmax, abstention, conflict and purchase steps?
   Where do the incremental decisions land (fit, held or elsewhere)?
   Compare fit price with actual price, not merely net work totals.
2. On identical frozen action pools, replace the fit work forecast ONLY
   with observed frame A work and test on B, then reverse. Compare to
   also knowing A ranking benefit. Measure marginal global vs local with
   no B feedback. These are same-claim, source-observed diagnostics only.
   Compare a larger, pre-conflict candidate set to see whether packing
   has already removed the opportunity. Do not train on these results.
