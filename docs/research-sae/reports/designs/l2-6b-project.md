# L2.6b: can a teacher's correction be expressed on a different set of products?

[L2.6a](../l2-6a-token.zh.md) did not unlock a useful new teacher. Use [the stronger cached WeMM](../l2-2d-dense.zh.md). Unlike [L1.36](../l1-36-imprint.zh.md) and [L1.37](../l1-37-transpose.zh.md), solve **per query** with frozen document codes. Unlike [L2.4a](../l2-4a-results.zh.md), isolate supervision before encoder training, use the frozen student's most competitive products without teacher selection, and evaluate both transfer and the in-list diagnostic. Unlike [L1.15](../l1-15-exchange.zh.md), no slot pairing, classifier, or support changes.

All 1,536 exposed JP FIT queries, 25,865 FIT titles. No DEV, no new model calls. For each query exclude every title in its 32-list source block, then take the top 256 by b01 frozen hybrid only, descending with original position breaking ties. Exclusion is by source block and distinct IDs, not a guarantee against paraphrases. The reference hybrid's historical calibration is held fixed, not independent. No judgments used to fit any new weights. Unjudged titles are not negative labels.

Let X be documents restricted to the query's 64 original active dimensions times their original query weights, divided by the frozen scale. Let s be the original hybrid including the lexical offset and t the WeMM cosine vector. H centers over these titles. Match teacher location and dispersion per list to remove pure shifts and scale. Define residual r = Ht ||Hs|| / ||Ht|| − Hs (do nothing on degenerate groups). Solve

    minimize ||HX u − r||² + λ ||u||²,   λ = ||HX||²_F / 64.
    u = (X' H X + λ I)^{-1} X' H r.

Use one fixed unconstrained ridge solution, then clip relative changes to [−.5, .5] and FP16 round the new query weights. This is not the solution of a constrained quadratic program. No renormalization. Check identical support and posting counts. Schooling effect only, **not serving**: it consumes the teacher for each known query.

Compare (a) background, (b) within every 16 consecutive hybrid-ranked background titles permute r with default_rng(26002) in FIT row order before solving, (c) same solver on the actual judged list with teacher scores but no human labels (privileged fit diagnostic, not an upper bound). Report original hybrid, pure WeMM, calibration and score drift checks, score fit on supervision titles, held-list cosine error after dispersion matching, nDCG@10, strict human accuracy and query-level paired intervals, touched coordinates. Evaluate every original list, including unchanged ones. No combination of maps.

Primary: background must gain >= .002 nDCG vs frozen and >= .001 vs permuted with lower 95% bound vs frozen > 0 and nonnegative strict delta. Only then consider training a query encoder to predict these targets. If only privileged fitting shows >= .005 advantage, the fixed posting space admits a useful solution but background supervision does not transfer adequately; do not blame student capacity or increase distillation volume. Otherwise diagnose what teacher geometry is lost before pursuing a different representation. Not a use of known queries at runtime or any production change.
