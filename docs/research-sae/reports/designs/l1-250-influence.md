# L1.250: continuous influence under attainable sparse movement

TRAIN only. Reuse the exact L1.248 lists, halves and teacher steps.
No site or query search, no L1.22, US, student update or online logic.
Pilot 32 each, then 2,048 each. No target grades in any source action.

For each strictly graded pair z = preferred minus other, m = w dot z.
Compute r = max step dot z on the L1.216 symmetric capacity grid.
Count |m| < r separately from |m| = r; ties do not imply strict reversal.
A symmetric triangular smoothing kernel on [-r,r] gives derivative
max(0,1-|m|/r)/r for the pair win probability with fixed r near w.
Average this coefficient times centered z across pairs. A zero radius
gets zero. This is a surrogate, not a distribution of real movements.
Allocate one common feasible step, and score actual unsmoothed rankings.

Include a native control on the same strict pairs using sign(m) instead
of human orientation (drop native ties), all contrasts with unit centered
norm, refit on permuted grades (125001, row, side), L1.248 sampled fit,
raw, reflected, exact reverse of analytic, and no movement. Return raw
if no direction. Quantize relative priorities to 2^-32 after max-absolute
normalization to make tie resolution stable. Record activity and zero
evidence. Compare to sampled teacher on every query and separately on
source halves where its 63 interventions had zero measured utility.

Require both sites: more active source halves than L1.248, positive
mean other-half composite gain vs raw on previously inactive halves,
strictly better pair and head vs every control and positive 5th
percentile on 2,000 paired query resamples vs each (seed 124802).
Same query weighting and undefined-score policy as L1.248. A positive
result would justify further offline research only. Distinguish exact
feasibility, teacher signal and evidence available to an encoder.
