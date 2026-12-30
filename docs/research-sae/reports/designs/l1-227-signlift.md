# L1.227: does orientation matter at fixed cost?

Use the locked L1.226b TRAIN transfer, without refitting. Its aggregate
results motivated this diagnostic, so it is not a new test of efficacy.
For each destination and each of its two-query episodes, independently
apply either the saved step or its negative to each query. Keep each
query's sign fixed for all its comparisons. Evaluate ++, +-, -+, --,
and separately no movement. Reconstruct actual FP16-compatible margin
outcomes and exactly replay ++, -- and no movement from L1.226b.

For strict joint wins W, net W minus joint losses P and private correct
count separately, use the four equally likely scores in each episode.
Convolve integer histograms across episodes for the exact conditional
distribution under independent fair sign assignment. This randomizes
actions, not labels; independence is imposed by the control, not assumed
of observations. Report the mean minus no movement (perturbation),
learned minus mean (orientation), discrete 95th percentile, inclusive
upper tail at the learned score, range and number of changeable groups.
The maximum for each metric separately is an oracle, not a model.
Also count side-level signed-margin sign changes, original ties and
how often learned signs correct or damage private comparisons.

Use the first 32 groups of each destination as a prefix rehearsal,
then verify exact prefix replay on the full TRAIN transfer. Require
strictly above both W and P 95th percentiles and no private loss vs
zero on both destinations before further work on sign selection for
this movement. Even a pass cannot promote the current fit. Do not
open confirmation, replication, or any new labels.
