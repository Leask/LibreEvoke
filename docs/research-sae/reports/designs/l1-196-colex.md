# L1.196: learning the polarity of lexical co-activation

One sign per TRAIN complement and feature source, learned from real
end-to-end orderings. Not another search over blend weights. Historical
FIT development only. Start with block 1 and include it in five-fold
replay. No old action labels or DEV examples enter the fit.

Let H[d,a] denote the presence of semantic posting a. Let B[d,t]
denote presence of BM25 term t, and L[q,t] its query weight in the
existing frozen vocabulary, normalized to sum to one (empty -> zero).
For TRAIN documents only, form

    M[a,t] = (sum_d H[d,a] B[d,t] + mean_d B[d,t]) / (1 + DF[a]).

This is a conditional frequency with one background pseudo-document.
For query slot a take x = sum_t L[q,t] M[a,t]. No candidate access;
compute the needed columns in batches. A learnable sign chooses
redundancy discount vs corroboration bonus. Center x within this query
with the original semantic weights u, scale u by 1 +/- .25 (x - mean),
round once to FP16. Keep Q64 support, calibrated lexical score,
L1.152 query zero and L1.124 document zero. Total semantic mass is
conserved before storage. No test-time lookup of individual documents.
This is an offline prototype; the co-occurrence dictionary has overhead.

Counterfactuals: shuffle TRAIN document correspondences of H vs B
without changing either DF; second control order by DF only. For each,
transfer the real query's exact 64-value multiset into that order,
breaking ties via seed 119601 + fold. Both controls learn the same
one sign from two fully encoded alternatives. Report actual stored
motion. Score the opposite of the selected main sign as well.

Use the TRAIN maximum mean over double win W, net P, ordinary win,
and same-winner joint win, each half pooled rate and half linked
mean with components equal within each link. Tie favors discount.
No choice on held results. Demand positive TRAIN W gains per fold.
Apply strict L1.182 screens on historical out-of-fold results:
W and P beat every arm across count, component and linked views, full
and excluding block 0. Include hard, soft, L1.50, L1.182, and prior
shuffled incumbent. Retain ordinary and same-winner views against
live, soft and L1.50. Verify traffic and support. Stop this head on
failure; neither a train gain nor a subgroup qualifies.
