# L1.125: the unused radius of a blended impact

FIT only, no optimizer. Reuse L1.124 nine bounded multipliers and the
L1.68 response, held catalog only. Cross hard and soft memberships
with hard and soft trained coefficients; recalculate centering for each.
Use the symmetric two-order decomposition of the hard to soft difference.
Do not select a cross-arm.

The primary change uses the radius of the final multiplier instead of
independent radii. Let a_ik be soft shares, u_i the weighted multiplier,
r_i=min(u_i-0.5,1.5-u_i) for mapped peaks only. Center response in each
fractional cell with d_i*a_ik*r_i, then move by half the radius times
the centered response. Fractional contributions conserve total impact
before FP16. Only the combined posting must obey bounds. Compare actual
extra room, displacement and support. Add two controls:

* Cap the new per-document continuous L1 movement by the old one via
  uniform contraction within that document. This is a matched ceiling,
  not necessarily equal use. Report realized movement before rounding.
* Replay the same trained response with the fixed L1.68 within-document
  permutation, under the same combined radius (not fixed displacement).

Smoke outer block 1 then all. Compare actual FP16 W and P and retention
as L1.124, now demanding strict gains over lexical, hard grid, hard slack,
soft slack and permuted response. Both scopes, three weightings. Report
capped results separately. Recheck the old endpoints. Stop radius changes
if the new arm fails. A single permutation does not establish significance.
This does not change support or use joint information at inference.
No acceptance on these reused outcomes and no fresh labels.
