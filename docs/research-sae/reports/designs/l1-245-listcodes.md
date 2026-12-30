# L1.245: how often do fresh slates teach an actual ranking decision?

Use only the L1.244 fixed TRAIN sequence, its original untrimmed
eligible lists and its label-blind alternating halves. No filtering
by slack, labels, length or outcomes. Each market contributes the same
prefix of up to 2,048 queries. First 32 per market as a reproducibility
pilot, then check 256 before extending. Stop on an invalid encoding
or a mismatch. Training and panel access remain out of scope here.

Freeze SlideOn Q64 / D<=384 as in L1.211. Same input roles, titles
truncated to 500 characters, FP16 values, ordered sparse dot products.
Compare identity, strength transfer and its exact reflection per L1.216.
Only the latter two share movement budget. All use the same support,
lengths and document scores per atom, without online reranking.
Preserve integer FP16 grid, mass, positive slots and 25% relative cap.

Primary inventory: count queries with any strict correctness change
for the raw transfer vs identity, then count positive / negative / zero
changes in the number of correctly ordered cross-grade pairs on each
half. Repeat for raw vs reflection. Tied scores receive no win. Use the
actual delta in correct count, not the number of changed pairs, for
direction. Report agreement when both halves are nonzero, and how many
full-list decisions differ from the half-list picture. Count one query
at most once. Report mean per-query strict accuracy (omit homogeneous
lists), and nDCG@10 using project E/S/C/I gains and fixed item order
for ties (omit zero ideal). This tests a static candidate list, not
full-corpus retrieval or composite BM25 ranking.

Require at least 64 queries with nonzero changes on both halves per
market for either binary decision as a first replication screen, never
as confirmation. Below this, retire direct split-vote supervision and
instead examine learned continuous atom directions on the same locked
list codes. If a market has under 128 full-list signed decisions even
for raw vs reflection, do not fit a binary direction classifier.
Archive full sparse codes and outcomes; no model updates.
