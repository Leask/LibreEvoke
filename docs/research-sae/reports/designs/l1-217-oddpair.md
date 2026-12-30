# L1.217: reflecting the intercept, not the preference

Keep the L1.216 development questions, private comparisons, ES to JP
and JP to ES roles, companions, scale, seeds, Q64 support and exact
per-query movement. Never use the destination's documents, other
queries or ratings to encode a query. Train on 32 episodes on each
side, require deterministic replay, then use the original full sizes.

Let m be both frozen, oriented margins divided by the source temperature
and H the two sensitivity rows for a query encoder parameter b. Use the
L1.205 bilateral loss L. Train on the mean of L(m+Hb) and L(-m+Hb).
Only the intercept changes sign. At zero the gradient is the original
minus the neutral gradient. Beyond zero this remains a convex smooth
problem with curvature; it is not subtraction of two losses. Reverse
a pair by reversing BOTH sensitivities, not by changing this intercept.

Use the original 64 updates, ridge, and unit ball on every fit. The two
views share labels and cannot count as extra observations. Compare
with the conventional fit, its neutral, balanced-flip and strength-only
versions, reflected-intercept fits without co-activation or just the
strength polynomial, and a balanced-flip fit with reflected intercepts.
Include the exact reverse of the proposed movement and no change.
Check all conventional arms against the L1.216 archives.

Report realized W, P, repairs and losses, and private accuracy. Require
strict W and P improvements over every control and no private decline
vs identity separately per market. For the conventional, neutral and
proposed fits also evaluate unrounded continuous responses at natural
amplitude. Record paired signed margin change, relative L1 movement
and agreement of nonzero changes with the grid, not as acceptance
metrics. Shape diagnostics concern development queries only. If the
gradient is redirected but ranking fails, separate conversion to the
grid from the quality of the objective; do not tune the radius or
select a control after the fact. Preserve all sealed checks.
