# L1.69: which side should learn the contextual displacement?

Compare a single contextual gate at the query peak instead of the
document peak. Use exactly the same input width, full-batch steps,
learning rate, nuisance gain, input normalization, posting constraints,
preservation of mass and FP16 rounding as L1.68. No teacher or peer
query input. All historical FIT judgments and same original folds.

Primary: query-only on ordinary preferences. Train within-query
permutation, 48-dimensional random basis, whole-query gain only,
uncentered and mixed-task controls exactly as before. Rebuild the
document-only L1.68 primary from the saved coefficient vector to
ensure no mismatched judgments. Replay both learned gates together
only as a diagnostic. They do not share weights, so this is double
the head capacity. Neither sees the other side at encoding. No
hyperparameter selection. Compare overlap of newly won and newly
lost judgments before proposing a joint loss.

Require higher component and pooled dual wins and net than L1.50
and frozen, nonnegative linked win change and ordinary and matched
agreement retention versus L1.50 (component and pooled). Check the
same criteria against the within-query permutation to attribute
a gain to contextual identity. Block 1 smoke before all five blocks.
Do not access any new labeled panel. No checkpoint selection.
