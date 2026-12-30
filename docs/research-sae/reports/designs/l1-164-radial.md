# L1.164: learn radial corrections without changing support

Historical FIT only. L1.163 measured discrimination after unit
normalization. Test whether length correction can realize it with
the same Q64 and D384 keys, lexical scores and independent encoding.
Only the two-parameter fitted arm can advance. No label-based choice
of radial family, pooling rule, coefficients or step after evaluation.

For each endpoint x compute log geometric mean of nonzero training
L2 norms on unique rows minus log norm of x, clipped to +/- log 2,
zero for empty rows. Multiply x by exp(beta times this feature).
Fit beta_query and beta_document in [-1,1] starting at zero by
bounded L-BFGS-B. Use unrounded transformed scores during fitting.
Divide margins by RMS original ordinary TRAIN margin. Per row use
log(1 + sum over sides exp(-margin)); rises if either side fails.
Use the L1.147 six-way equal mean (ordinary/opposing/agreeing times
count/link weights). No free shift, intercept, or coefficient on BM25.
Check analytic gradients by finite differences. Use same solver with
length features permuted among unique TRAIN entities separately by
role; evaluate those coefficients on genuine features.

Final rankings detour through stored FP16 endpoint values, clipping
positive values only to the finite positive FP16 range. Check that
zero pattern and support are unchanged. Include zero (must exactly
replay), signed reverse of both betas, permuted-feature fit, and
fixed (+1,0), (0,+1), (+1,+1) length removal within the clipping
bounds. Record actual post-rounding train risk too. Report posting
visits, not a claim about encoder latency.

Evaluate each held key exactly once on the historical split. Require
strict opposing wins W and W-minus-losses P above all controls and
previous L1.157 arms (including L1.156 full), by count, component
and link, pooled and again outside fold 0. Ordinary and agreeing W
must retain live, soft and lexical by all weights and both scopes.
No additional posting visits. Smoke fold 1 before full replay.
Failure rejects this route as a student, not the local evidence.
No inverse editing of past reports, new teacher call, independent
panel use or runtime reranker.
