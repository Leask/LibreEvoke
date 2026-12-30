# L1.111: is gain in the inner product carried by a few long vectors?

Historical FIT only. Preserve L1.110 exactly except the length of
training responses. Smoke block 1, then five folds including block 1.
No extra features, new validation, extra budget or deployment.

For nonzero query response y replace its length by the common RMS length
of nonzero training responses. This preserves total squared signal.
Keep zeros zero. Compare with reassigning the existing lengths among
nonzero training rows (seed 111101 plus fold), raw L1.110 and raw mean.
Match raw fold energy for a unit-length score-only control. Also use
the normalized mean, the same query shuffle as L1.110, removal only and
same removal / nearest training DF. Require exact raw and raw-mean rank
replay. Record norm concentration on training rows.

After freezing actions, let c be cosine of within-exit centered entry
predictions and held gradients, r the product of their RMS lengths.
Mean inner product is mean r times mean c plus population covariance
of r and c. Report the effective query count from r and the top ceil(10%)
contribution per fold by r, not by benefit. Compare bottom remainder
with the SAME queries for the raw prior. Stratification is diagnostic
only; it cannot inform the serving decision.

Require higher positive entry cosine and mean product vs all predictive
controls on pooled, component and outside-block-zero queries, and all
previous W/P, ordinary, agreement, DF gates. Inner product is sensitive
to amplitude even after training RMS matching; interpret it jointly with
cosine and strict outcomes. If normalizing the training response fails,
do not tune a power or threshold. Compare direction sharing across
dictionary columns only if there is evidence of missing entry information.
