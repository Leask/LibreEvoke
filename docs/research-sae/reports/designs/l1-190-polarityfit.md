# L1.190: train the sign of a repair, separately from slot choice

The smallest L1.189 TRAIN complement has 90 accessible targets but
the external sign rate fails against a constant. Do not tune voting.
Ask if the item mean removed by within-product centering carries
the sign better than the contrast at the target posting.

Historical FIT TRAIN only. Pilot excluding fold zero then all five
overlapping complements. Rebuild A and the identical list of idle
protected peak repairs. No new labels, no validation access.
De-duplicate product, slot and sign. Weight inversely by actions per
product and products per linked group. Record products and slots
with evidence for both signs. The roster, upstream and incumbent
remain fitted on the complement: this is not a held ranking test.

Fit a nearest-centroid binary head on all but one link at a time.
Use the same fixed estimator for:
* primary: the unit-normalized posting-mass weighted mean of the
  product's normalized peak-token states (one prediction per item);
* contrast: unit direction of the normalized peak state minus that
  mean before final normalization;
* scale control: log L2 norm of the incumbent's posting vector.

Equal class priors: predict by the nearest weighted class mean,
half credit on ties or a missing training class. Compute against
constant +/- and compare to L1.189 external accuracy. As a symmetry
check refit on 63 fixed independent whole-group sign inversions,
evaluating against identically transformed signs. Preserve all
within-group relationships. This is a reference, not a p-value.
Use upper empirical 95% quantile. Source removal and rebalancing
are exact for this conditional task. No penalty search.

Advance the item head only if in every complement it beats all
three alternative predictions (contrast, scale, L1.189 external),
its group-flip reference and both constant signs; the advantage
over both constants must survive any one evaluation-link deletion.
Otherwise do not deploy or adjust its threshold. If targets are
mostly consistent within items but direction does not transfer,
move to a genuinely different supervision source, not another
selector trained on the same list. No runtime reranker.
