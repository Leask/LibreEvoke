# L1.90: do the two independent exclusivity predictions compose?

Only replay L1.89, no new fit, posting change or new pool. Block 1 then
historical FIT. Verify both sides, joint metrics and all exposure counts.
Decompose joint prevalence minus predicted product exactly. Given a
collapsed hit, a,b are observed side rates, c the observed joint rate;
p,q are the two learned probabilities. Average four terms:

    c - p*q = (a-p)*q + (b-q)*p + (a-p)*(b-q) + c - a*b

The first two terms are marginal errors weighted by the other prediction,
the third is residual product across hits and the fourth is within-hit
covariance across observed competitors. They can cancel; none by itself
measures the benefit of a real ranking policy. Report both weighting
schemes, all data, per block and outside block 0.

Evaluate crossing true-column and shuffled-column heads between sides
as well as true-column and base heads. Split differences in binary log
loss and Brier by averaging both orders of replacement. Also report
log loss and Brier conditional on the *realized* event that the other
side is exclusive, as an audit of selection into the joint event.
Never feed these outcomes to a model, nor select a winning hybrid.
If most failure is in the marginal predictors, test a better-matched
training population rather than fitting a joint module.
