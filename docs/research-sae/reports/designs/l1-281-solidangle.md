# L1.281: how much of the feature space admits an improvement?

L1.280 ruled out the binned endpoint segment on each source.
Test whether the surrounding six-dimensional feature class
has practical room to move. Diagnostic on L1.211 TRAIN only.
No new training, deployment, target scoring, online reranker,
US FIT or L1.22. No policy or coefficient selected by this scan.

Use the L1.276 source's ordinary and reversal single-task
coefficients as a 2D span. Draw two banks of 512 independent
standard Gaussian vectors in R6 per source (seeds 128101 and
128102, independent site offsets). For each draw test its
unit normalization on the sphere, its normalized orthogonal
projection into that span, and its normalized projection onto
the perpendicular 4D space. Check rank, deterministic source
basis and nonzero norms. These are uniform directions in the
respective spaces by rotational symmetry, measured in the
existing six-band coordinates, not a prior over all rankings.
The plane includes negative combinations and is not the binned
segment. It depends on two supervised heads; the sphere does not.

Generate the exact L1.276 binned grid action (unit coefficient
length, atom-ID ties) and its arithmetic reflection. Keep Q64,
all FP16, capacity and exact equal movement. Pilot 32 episodes
and 16 axes per bank before 314 ES and 404 JP, 512 per bank.
Count qualifying AXES with either sign, not 2 independent rows.

Loose: W and P both strictly above unchanged. Protected: also
V at least the larger of unchanged and raw. Strong: protected
and W and P strictly above raw, reflected raw, both A and B,
and the opposite sign of this sample. Measure strong fractions
per bank and the best W and P separately subject to V (not a
simultaneous policy). Report signs passing protected jointly.
If zero strong axes across both banks, invert (1-p)^1024 = .05
as a per-cell sampling upper limit, conditional on these same
labels. No claim of exact infeasibility or held generalization.
The banks check Monte Carlo stability only.

A strong sphere count >= 8 of 512 in EACH bank of EACH site
is the prespecified minimum supply to study training on such
angular regions next. Otherwise do not spend the ordinary
slates selecting these directions. If either site has no
protected point, check the per-episode envelope and whether
fixed global allocations are the restriction. Count even
failed controls, no scores selected on joint markets.
