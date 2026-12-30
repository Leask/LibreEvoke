# L1.49: ordinary supervision for lexical role weights

Historical US small FIT. Train on the existing four other linked
blocks only. No query peer, document peer or teacher at evaluation.
First hold out block 1 for a smoke, then score all five with no
hyperparameter changes. Keep all semantic postings and scores
unchanged, including query strength. Keep the same lexical IDs and
compute each positive title posting weight at index time.

Represent every term by three votes, equal weight, for its first
position (first 3, before a compatibility cue, after a cue),
shape (numeric/mixed, repeated, other) and field role (brand,
color, other field evidence, neither). Position after a cue takes
priority. Cues are for, fits, compatible, replacement, with.
Limit each auxiliary field to 2,000 characters. Do not add terms.
The 10 coefficients multiply the existing BM25 coefficient and
are bounded in [0.25,4]. Start at ones. Fit convex pairwise logistic
loss at fixed 0.03 margin scale, with squared distance from ones
penalty 0.001 times the mean. Component-balanced votes. Primary:
ordinary comparisons only. Secondary: equal weighting of ordinary
and the two sides of dual comparisons, not a joint success loss.
Compare an ordinary-trained scalar, permuting title roles within
document for both training and test, and an inverted ordinary
target. Compute final lexical scores from float32 document weights.

Evaluate actual strict human rankings, not training loss or recall.
Primary must beat frozen and scalar on ordinary macro and pooled
preferences and beat shuffled roles before investigating the mechanism.
Advancing to external qualification also requires positive dual
joint and signed results across aggregations, paired uncertainty
and prelocked independent replication. Not a product change.
