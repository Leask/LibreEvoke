# L2.45: where did full-background training spend its improvement?

[Trial](../l2-44b-background.zh.md) · [Objective](l2-44-background.md)

Diagnostic only, fixed out-of-fold Global minus Local on the same 3,096 FIT
questions. No gradients, masks to select new models, tuning, or readout.
Recover each arm's held weights from the frozen predictions. Use the exact
training temperature rule reconstructed in CPU double precision from
the FP32 initialization. Confirm complete component and query alignment,
support, and every frozen nDCG and R@100 before trusting the decomposition.

Let F be the fixed training alternatives (frontier plus all known positives)
and D the entire collection. For either set C, L(C) = log Z(C) minus average
known-positive logit. Two identities hold for either prediction:

1. L(D) = L(F) + log[Z(D)/Z(F)]. The extra term is the penalty on the
   mass *outside* the whole group, not a label-specific preference.
2. nDCG(D) = nDCG(F) + [nDCG(D) - nDCG(F)]. The last term, nonpositive
   with the same known-positive denominator, is rank loss to outsiders.
   F contains answers by construction. Its metric is diagnostic only.

Precommit the following interpretation for the mean Global minus Local
paired differences. Evidence of the confidence vs order conflict requires
upper 95% bounds below zero on L(D) and the extra penalty, and a lower
bound above zero on L(F). If L(D) does not improve, do not infer that
full supervision improves confidence outside training. Separately,
attribute a majority of observed rank harm to within-group competition
only if the upper bound on delta nDCG(F) minus half delta nDCG(D) is
negative and delta nDCG(D) is negative. Otherwise leave open the
influence of intruders. Report all terms, not just the dominant one.
Same 4,096 component bootstrap draws as L2.44. Differences describe fixed
predictions; identities are accounting, not causal mediation or independent
evidence. Do not pay for another pass at full CE.
