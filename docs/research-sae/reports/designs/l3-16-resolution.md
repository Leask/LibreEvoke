# L3.16: what can the existing TRAIN comparison resolve?

2026-12-29 UTC, before scoring. [Sampling decision](l3-1-first.md) ·
[Locked comparison](l3-4-paired.md) · [Precision rules](l2-series.md) ·
[Prior diagnostic](l3-4-order.md). Only published ta3103 geometry and
constructed score differences. No real queries, documents, judgments,
weights, reranking, additional panels, model selection or reader changes.

## Hypotheses and quantities

1. A positive paired lower bound can occur for too little movement to
   matter. With maximum possible impact of exactly one swap of a 3 and
   a 2 at specified ranks on a depth question, how many net swaps could
   even deliver +.005? This is a scale comparison, *not* a change to the
   TRAIN gate. All depth questions have at least three 3s and three 2s.
   Compare 1/2, 9/10, 10/11, 1/11, and a 3 vs 0 at 1/11. Keep other
   positions fixed. Compute the finite-draw sign gate on the first 1..8
   synthetic roots with all other deltas zero. Do not search for a draw.
2. With the same population mean and same fraction of changed queries,
   detectability depends on the magnitude of a change. Test whether +.005
   has >=80% probability of a positive lower bound for 1/2 fine swaps but
   <80% for 1/11 coarse swaps under the following *specified* alternatives.
   No power inference for actual students, independent sets, or joint gates.
3. Bound the largest root's actual resampling weight for every possible
   position of that root and both doubletons without seeing any identities.
   Compare average retention to the lower bound when only the large group
   regresses by .01, and the converse with the rest down .003 and the
   large group up .03. No conclusions from the sensitivity alone.

## Fixed scenarios

Use the existing 4096 sorted-root draws for depth and general, seeds 34021
and 34023, cross-check hashes against the original routine. Use the exact
linear percentile in equal units of movement for the strict depth sign test.
Compare to FP64 differences and keep any discrepancy. Do not add a tolerance
to the decision. Hold the three seed changes equal, never triple topic count.

Use 2048 synthetic 1249-topic panels, RNG default_rng(31601), independent
uniforms per topic and panel shared across scenarios. In a minimal 3x3, 3x2,
1x0 slate let a be the per-query normalized gain of one specified strict swap.
P(change)=.25. For population effects 0, .001 and .005, award +a for
u < (.25 + effect/a)/2, -a elsewhere below .25, zero otherwise. Explicitly
mark impossible cases; no clipping. Report pass counts and pointwise 95%
Hoeffding simulation-error radii conditional on this design, not uncertainty
on real data. Endpoints: 1/2, 10/11 and 1/11 fine; 1/11 coarse. Check a
null and the L3.4g cancellation issue. The ideal DCG lower bound limits
impact, not the number of swaps per real query. No transfer assumption.

Use the existing graded reader to verify the swap calculations. Include
negative controls for direction, ties at the gate, order-independent root
bounds and physically impossible amplitudes. Recompute analytically or
by independent enumeration on small cases. Report post-hoc checks separately.
One local CPU thread, under 3 GiB peak RSS and 180 seconds per run, two
identical numerical replays. Failure or a near-threshold numerical disagreement
calls for diagnosis, not rerunning with a different seed or opening a panel.

## Numerical addendum, after the simulator, before any live use

The integer-unit control and floating product disagreed. In the original
47-arm screen, the first coarse-entry null witness (panel index 937 starting
at zero, all three seeds identical) has an exactly zero percentile in units
of swaps, but the reader returned +6.944449463478011e-19 and all four
checks passed in a constructed setting. The protected both and blind arms
here use the actual minimal-slate graded readout; other checks are deliberately
nonbinding. This is not a real training result. Keep the original reader
and this reproducer. Wider simulated matrix products need not reproduce the
same FP errors as the 50-column original.

Before lead data access use the exact sum of the signed, recorded FP64
scores for the protected both-minus-blind nDCG on depth and both-minus-frozen
metrics on depth, general and sensitivity. Use exactly the same topic
weighting, complete root draws, mean over seeds and linearly interpolated
percentiles. Sum in common binary integer units, compare fractions when
ordering resamples, round the output to binary64 once before applying the
unchanged decision function. No epsilon. Require the same draw hash. Always
apply this calculation, including when it changes no sign. Keep original
gates as audit information only. Do not change the locked training, raw
scores, arms, receipt layout of inputs, rankings or timing of data access.
Synthetic checks: explicit Fraction expansion, highly unequal roots, mixed
seed order and cancellation, adjacent nonzero values, the null reproducer,
and the existing 47-arm synthetic round trip.
