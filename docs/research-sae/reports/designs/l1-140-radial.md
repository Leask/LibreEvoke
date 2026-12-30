# L1.140: does a wider gap carry new order information?

Do not fit, choose arms, sample new pairs, change difficulty cutoffs or
open validation. Use only L1.139 score arrays, the L1.134 development
grades and verified L1.135 selection hashes. First compute fit 1 then
all five fits. Replay every original score summary independently before
attribution. The unit is a query, not a pair or a fitted model.

Per fit per query center all eight item scores without looking at labels.
Let r be their RMS and u the centered vector divided by r. Require r > 0.
For each strict directed comparison let z be its gap in u. Its raw
margin is r z. Decompose the exact difference to the soft anchor into
(r1-r0)(z1+z0)/2 and (r1+r0)(z1-z0)/2. The former is scale, the latter
is the residual in score units. Also measure the normalized change z1-z0
itself. The two terms symmetrize the order of changes; neither term is a
causal attribution. A positive scale alone cannot affect rank.

Independently partition strict pairs into both won, neither won, rescued
and broken, counting ties as non-wins. Report the mass and contribution
to raw and normalized margin change in each, with original query weights.
Check all sums and that normalization preserves every strict prediction.
Retain both deployment-shaped and grid-only arrays, all original panels
and controls. The primary readout is guarded TRUE vs soft on selected
questions, all strict pairs. Assess the other eligible questions separately.
Only consider another query-normalized supervision proposal if raw gain
is mostly scale (more than half) with nonpositive normalized change for
both selected directions. If normalized gains remain positive despite
win losses, test competition specificity instead. Neither is a validation
success. Do not infer a population effect from these reused examples.
