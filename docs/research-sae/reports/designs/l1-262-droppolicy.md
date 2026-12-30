# L1.262: fit actions from deletion sensitivity, not a proxy direction

Only TRAIN lists and probes already pinned in L1.261. Require its
replay and coverage gates. No use of L1.260 classifications, held
grades for policy selection, US FIT or L1.22. Offline feature test:
the deployed encoder cannot yet afford multiple forwards. Even a win
here would need one-pass distillation before qualifying for US FIT.

At each original active slot take relative changes (w-v)/max(w,v)
with w the original pre-cut activation, v after each token removal,
without requiring survival in the new Q64. Use its mean, max minus
mean and mean minus min. Zero features when removal was skipped.
No product, partner, question ID, market or rank labels are inputs.
Train a tiny discrete linear policy directly on realized rankings:
13 canonical ternary axes (first nonzero component +1), both signs
by exact reflection. Use nearest-even 2^20 integer priorities and
original strength then atom ID to resolve ties on the positive axis.
Use the L1.216 exact movement. Maximize the signed difference between
an action and its mirror on the source complete TRAIN list utility,
the mean of strict accuracy and nDCG@10. Average equally per query;
an undefined component contributes zero difference. First maximum
wins ties, positive axes first. No fitted threshold or extra sweep.

Refit identical policies after zeroing activations outside the new
Q64, using only lost membership, and after rolling the three features
together by four slots within each group of eight ordered by native
strength and atom ID. Also test the primary on rolled features with
no refit, raw strength, its mirror, unchanged, primary mirror and
the exact independent fair-sign expectation. Record which actions
change and paired lower tails for ordinary ranking vs controls.
Fit prefixes 32, 256, 2,048. In the full run freeze each source fit
before scoring the other site. Report final whole-list strict and
nDCG@10 (valid means), separate L1.211 W, P and private hits.
Require both transfer directions to beat every control on the first
four means and not trail strength or unchanged on private. If not,
do not expand the learner. Never score these as fresh samples.
