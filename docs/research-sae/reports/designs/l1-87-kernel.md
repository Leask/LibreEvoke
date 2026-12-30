# L1.87: does context agreement contain new ranking information?

Only a representation diagnostic. Historical FIT, block 1 before all
five. L1.50 lexical score plus the exact stored semantic score is the
reference. No label or peer enters a token representation. A token shared
by many slots receives the sum of their masses. Normalize each peak state,
subtract its mass-weighted mean within that text and renormalize. Zero
residuals and unmapped slots receive zero correction.

For each intersection of an existing query atom and document atom, let
u and v be the normalized residuals of their respective peak states. A
random isotropic origin hyperplane puts the two states on the same side
with probability 1-angle(u,v)/pi: restricting the plane normal to their
span leaves a uniform angle and the two disagreement wedges have total
angle twice the angle between the vectors. Test the *expectation* of two
times this collision indicator, not an actual implementation of splitting
a posting list. Weight by the current contribution of each intersection.
Normalize the modified semantic channel to preserve training aggregate
mass on scored rows, then learn a mixture fraction in [0,1] and a positive
logistic gain on the training fold's ordinary preferences. Fit jointly in
gain and gain times fraction with convex constraints. Apply the fraction,
not the gain. No new judgment and no online path.

Controls: omit centering; permute document states within each document
after centering; rotate document coordinates by a common permutation;
and profile a pure semantic scale without altering lexical weights.
All controls have the same two scalar parameters. Report the extremes
of the learned fractions and pooled, component and linked human scores.
To justify compiling a compact approximation, require strict gains in
pooled and component ordinary wins, reversal wins and direction net vs
L1.50 and the two permutations, plus non-worse same-winner counts and
component means vs L1.50. Check the pure scale arm separately. If the
test fails, do not pay an expansion cost to approximate this kernel.
This expectation needs pair information to evaluate; it is not a retrieval
model and cannot establish independent generalization or serving cost.
