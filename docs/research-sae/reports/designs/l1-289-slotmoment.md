# L1.289: transfer the slot second moment without sampling motions

L1.288 did not reproduce the identity screen on a second menu.
Do not sample another one. Use the already archived unrestricted
L1.251 legal grid actions, half lists and axes. TRAIN only. First
32 then 2048 lists/site and 314 ES / 404 JP opposing episodes.
No US FIT, L1.22, new split, online reranker or product changes.

## Teacher audit

Repeat the two-factor test with the actual L1.251 allocations.
HH and BB are the unchanged human and native choices. For HB
and BH keep the first allocation up to reflection and orient by
the second signed vote. With no signal use the raw priority,
consistent with L1.251; zero inner product keeps the chosen sign.
Ties, controls and same-half and other-half scores must be
recorded. Identity ((HH-BH)+(HB-BB))/2 and HH against BH, BB,
both reflected allocations, raw, reflected raw, unchanged and
a fair sign on the H allocation must each pass L1.251 screen
on disjoint halves in both markets. No uniformly sampled control
exists over a fixed menu here. Check HH and BB against L1.251.
Stop before full training if either market fails. The pilot
checks the student implementation regardless of these screens.

## Distillation

Let X be the Q64 by 7 matrix of six angular bands and raw
weight, centered and slot RMS normalized within query. Let y
be the zero-mean, unit slot RMS human or native teacher vote
of one source half. Omit a zero-vote half, not a zero label.
Equal active half weights. Regress X b on y and X A X^T on
y y^T separately. Minimize mean squared entry residual plus
0.01 squared coefficient norm. Solve both normal equations
using G = X^T X / 64 and u = X^T y / 64. The matrix equation
is mean(G A G) + .01 A = mean(u u^T). Check the unprojected
residual then project the symmetric fit onto the PSD cone by
zeroing negative eigenvalues. Not a constrained optimum claim.

Start with the legal motion maximizing linear score X b.
Take four fixed grid updates by maximizing the linear score
X A X^T delta using the current delta. Retain only strict
improvements in predicted quadratic utility, then orient by
X b. Convexity gives a monotone tangent step for A PSD; this
does not certify optimality on the grid or improved ranks.
Keep Q64, FP16, cap, mass and no document input at inference.
Check singleton replay. No iteration count search.

Compare H power/H sign with H sign alone, B power/H sign,
within-query slot-permuted H power/H sign (seed 128901 + site,
same permutation of the two vote vectors), B power/B sign.
The first-moment control can equivalently run four updates
with A = b b^T, leaving its optimal utility unchanged. Include
raw, reflection, unchanged, mirror, and fair. Compare all arms
on unchanged L1.276 gates including both lexical channels,
resampling, ordinary retention, W and P and extra products.
Lock both models before any opposite evaluation. Measure
allocation changes and squared and signed H projection divided
by movement mass as diagnostics, not success criteria.
If it fails, separate a power predictor that simply reproduces
mean rankings from improvement in magnitude without better sign.
