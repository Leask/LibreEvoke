# L2.69a: can a real judged inversion move at fixed list length?

[Series](l2-series.md) · [Judgments](../l2-64a-judgments.zh.md) ·
[Admission](l2-68b-admit.md) · [Earlier one-posting bound](../l1-169-slotbounds.zh.md)

## Decision before runs

No change to L2.66 or L2.68. Reuse **only** the 1,455 previously exposed
ANTIQUE FIT questions, their 16,263 retained judgments and all 403,666
answers. No tuning, other split, reranker or model fit. L2.68 distributes
credit to postings on documents already competitive under D192; positive
credit is not a signal that a wrongly ordered pair can be corrected.
Here we start at D96 and require the replacement itself to fix a known
ordering. Unlike L1.169 we transfer occupancy, not impact, and measure
all changes jointly on one shared full-corpus index.

For key j hit by question q consider two judged answers. Donor d holds
j at document rank 33..96. Receiver r holds j at rank 97..192 in the
uncompressed document. Swap d for r in this list only. Values stay
native. Neither the query nor lexical postings change. The signed margin
of r over d changes by q_j (x_rj + x_dj), not by a share of a full-answer
ablation. Only admit actions with strictly better receiver grade, initially
tied or losing against the donor, strictly winning afterwards. Retain
the first 32 semantic keys of every answer. Every action preserves all
list lengths, even for queries never seen during training.

Compute the exact tie-expected change of **whole-corpus** nDCG@10
(gain = grade minus one, absent documents zero, no zero-score returns)
for every such action. Recompute both endpoint scores from retained
terms in key order, not by subtracting nearly equal numbers. The old
positive top 11 with all boundary ties plus both endpoints suffices:
only the donor can fall. Recheck the first 32 questions' original
metrics and the first 64 eligible actions in traversal order using
independent full sorting. Per question keep the largest positive
change above 1e-12, breaking ties by ascending key, donor and receiver
ID. Record the counts before selection including nonpositive changes.
Repeat with grades permuted within each question (seed 26901 plus
zero-based question ordinal), with the same restrictions and ranking
calculation on permuted labels. Score both final indexes on true grades.
Permutation is a negative control, not a matched treatment or a p-value.

For each arm apply the selected moves together. If two proposed moves
touch the same posting keep the larger isolated improvement, breaking
ties by fit ordinal. Reject either invalid endpoint. Rebuild a single
index per arm, verify original D96 column counts, retained FP16 values,
protected positions, all lexical postings, unchanged per-query visits,
then score all FIT questions over the entire corpus. Compare actual
joint change with predicted isolated changes, including spillover to
questions with no accepted swap. Also report R@100 for grades 3 and 4,
questions without positives score zero. Use paired resampling of the
1,455 distinct normalized questions with replacement, 4,096 draws,
seed 26901. This describes selected FIT data only, not unbiased test
uncertainty, a global optimum, or a learned ranking gain.

## Stop rule

Allow training from these exact single-swap labels only with >=384
accepted true questions, >=128 distinct keys, effective count of
positive isolated gains >=128, mean joint gain over Cut >=.010 and
>=80% of mean isolated gain, joint margin over shuffled >=.005,
paired nDCG lower bounds >0 vs both, and lower bound for R@100 vs
Cut >=−.002. The .010 is twice the final quality target to leave room
for learning error; counts prevent projecting from a few examples.
Failure retires this supervision construction on this pool, not all
joint training. Do not relax thresholds, expand the search on the
same labels or interpret a fit oracle as generalization. Report the
first limiting step. Keep all identities private on Rio.
