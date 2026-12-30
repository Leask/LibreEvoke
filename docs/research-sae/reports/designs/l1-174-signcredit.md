# L1.174: exact direction and abstention controls on frozen scores

Historical FIT attribution, not a new model. Smoke held 1 and
replay all folds. No fit on the results. Use only L1.173 scores
and original keys and judgments; never use per-comparison answers
to choose the direction or select a model.

1. Fix the actual accepted items, posting slots and nominal
   relative budget. Give each item an independent fair sign.
   Average exactly over its four relevant sign combinations per
   pair using effect and effect_reverse. Reuse each sign for
   every appearance of that item, even across both sides.
   Shared items correlate outcomes but not the expectation.
2. Fix the ungated policy including its sign. Restrict to the
   items where at least one judged key actually changes score.
   Recover the accepted subset by requiring exactly the same
   change on the gated score, including consistency across keys.
   In each held fold randomly accept the same number of these
   visible items without replacement. Use exact hypergeometric
   probabilities for 0, either single, or both items accepted.
   Items invisible on these keys have no effect on the diagnostic;
   they are not claimed to have the same encoding workload.
3. Repeat both expectations after restricting to one endpoint at
   a time, averaging the two choices. Contrast with actual minus
   no change. The four objectives are ordinary W, opposing W, P,
   agreeing W. No per-pair adaptive policy, random seed or sweep.

Require a positive gain over live and the corresponding exact
null for a claim of useful direction or gate, for both opposing
W and P, raw count and linked weights, overall and outside fold 0.
Report signed contrasts regardless of result, including ordinary
and agreeing. Absence of positive gain is not absence of directional
information if a direction helps relative to random. Do not use
this analysis to tune an activation threshold.
