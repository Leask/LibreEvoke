# L1.270: learn the bounded allocation instead of all atom magnitudes

Use only L1.268 TRAIN inputs, projections, pairings and ranking tests.
Following [Elmachtoub and Grigas, Def. 3](https://arxiv.org/pdf/1710.08005),
take costs equal to negative priorities. Write h for teacher H, s for
linear prediction, d* for the legal maximizer of h.d. Train with

    max_d (2s - h).(d - d*) + lambda ||beta||^2 / 2.

Average the first term over queries. This upper bounds unrounded
linear regret: evaluate at the s-optimal action, whose s advantage
over d* cannot be negative. The hull of the feasible actions has the
same linear maximum. Use the symmetric movement set, normalized by
each query's full L1 budget. For zero teacher choose d*=0 in that hull.
No rounding of training priorities. This is NOT a bound on actual
ranking or on quantized decisions.

Scale X to RMS row norm one, h to RMS scalar one across the source
site. lambda = 1/768, the corresponding L1.268 ridge penalty for
mean scalar loss. Keep one encoder call and the original 768
coefficients, Q64, FP16, 2.5% one-sided limit, 25% cap and ties.
Unscale for inference with the original 2^-32 priorities.

Re-solve the loss-augmented movement with the existing grid each
iteration. Its batch affine support a.beta+b yields a dual lower
bound b-||a||^2/(2 lambda) also for any convex mixture of previous
supports. Improve the mixture by pairwise exchanges. Save both
bounds. Stop by 96 support evaluations or once all three gaps are
<=1% of the respective loss at zero. No market-based stopping.
Do not attribute failure to the loss if its fit is unresolved.

Roles: H decision loss, H ridge, B decision loss, B ridge, H decision
loss ignoring caps in training only (one half-unit each to the
maximum and minimum), raw, reflect, base, reverse of primary.
Compare independent fair orientation as L1.268. Require exact ridge
replay on foreign slates. Report training and foreign H linear value
relative to direct H as in L1.269. First 32, replay before 2,048
per site. Screen as in L1.268: hybrid word and character pair and
head, W/P, pure and private retention, paired resampling. Also
require certified fits and higher training H value than both raw
and H ridge. No probes used in fitting or tuning. No US FIT,
L1.22, online reranker, product or deployment changes.
