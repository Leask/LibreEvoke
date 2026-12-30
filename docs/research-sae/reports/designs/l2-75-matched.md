# L2.75d: is the gain just a longer step?

[Selected source result](../l2-75-projection.zh.md) ·
[Earlier discrete mass control](l1-16-matched.md)

Post-selection diagnostic on Bengali FIT only. This is not independent
validation, training, a change to the L2.76 protocol or a new candidate.
No Hindi reads or writes. Read the completed p7503 artifact in memory,
not the active writer's output. Consume one CPU thread. No tuning.

For query q, original positive semantic weights w and each of the five
held-fold multiplicative residuals d, let

    m(d) = sum_i w_i |d_i| / (2 sum_i w_i)
    b(q) = min over five arms of m(d)
    d'   = d * b(q) / m(d)   if m(d)>0, else zero

This is half the L1 distance of the normalized code, or the fraction
of semantic mass moved. Use no extrapolation, keep every question.
Also reverse the matched Token direction exactly. Keep the same lexical
query, documents and support. Check mass, nonnegativity, norm bounds
on relative changes, DF visits, 32 full sorts per arm and original
source fingerprints. No new serving policy: the minimum needs multiple
models and is for falsification only.

Report all matched full-corpus nDCG@10 and R@100 means, strict pair
accuracy, coverage, movement and paired differences against Token
using L2.75 component bootstrap draws. Decompose each original
contrast exactly as (original Token minus matched Token) +
(matched Token minus matched control) + (matched control minus
original control). These finite segments are not a causal mediation
analysis. A common mass is not common variance, score perturbation
or identical training. Directional evidence requires positive paired
95% lower bounds vs Hybrid, Human, Wrong, Mean, Scramble and Reverse;
report separately whether the original .005/.002 point thresholds
and -.002 recall lower bounds still hold. Otherwise qualify or
withdraw the claim, not the already locked transfer trial.
