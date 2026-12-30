# L1.286: what can the two signs possibly add?

L1.285 post hoc disagreement counts motivate a capacity audit,
not an independent validation. Use only its frozen TRAIN arrays
and L1.281 sphere outcomes. Same movement for both orientations,
no abstention from movement. Each question draws independently
from one bank as in L1.285. First 32 episodes and 16 axes, then
314 ES / 404 JP and both 512-axis banks.

For each site and bank, even allow a rule chosen with the answers.
It sees only the two ternary recommendations (H, B): human and
native. It must be equivariant under swapping the two movements:
the expected sign changes sign. With canonical positive B, or
positive H when B is zero, there are four free expectations in
`[-1, 1]`: agree, disagree, native only and human only. Double ties
must use a fair coin. Include explicit negative-native and
agree-reverse/disagree-human (fall back to negative native on
a single tie; fair on double tie). Compare with human, native,
negative human, fair and unchanged. This is not a bound on
policies that see margins, queries, axis identity or documents.

Check that choosing signs never changes tie status on the shared
comparison. For each question let t = Pr(non-tie), m = Pr(win)
minus Pr(loss). For the two independently sampled sides, net
P = (t1 m2 + t2 m1)/2. Since t is fixed, P is affine in the
four expectations. So is private accuracy V. Compute exact P
upper envelopes by maximizing over box corners. As an extra
diagnostic require V >= max(unchanged V, fair V) and include
intersections of that hyperplane with box edges using rational
arithmetic. V used the same grades; this is not a retention
claim on unseen families. Record infeasibility explicitly.
Check controls against L1.285. Do not export any oracle rule.

Only consider further sign-table training if the unconstrained
upper exceeds EVERY fixed baseline including unchanged and
negative native for both banks and markets. This is necessary
for strict net dominance, never sufficient for ranking. If it
fails, stop optimizing sign combinations and seek richer input
or a change in the actions. No ordinary slate selection, US FIT,
L1.22, online reranking, serving or release.
