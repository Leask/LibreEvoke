# L1.22b: can query competition be learned without serving a peer?

DEV-only feasibility after locking the US large panels: just 32/1908
units had any opposite preference, seven had at least one strict A
comparison on each side. No expansion or opening of VERIFY, REPEAT or
RESERVE based on these counts. The 128-dyad pilot is included in DEV.

Return to already-exposed US small FIT. Pool the frozen opposing
queries once per distinct neighbor (not once per reversal). For a slot
of query q take the mean of min(1, peer weight / own weight) over those
neighbors. Large values mark shared evidence, not weak activation.
This is a privileged target, never an available neighbor at inference.
Test its negative (distinctive), the exact opposite, and substitution of
unrelated queries for peers. No label or product input for the student.

Fit a within-query linear ridge with standardized features in five
existing linked-group held blocks, each training query equally weighted.
Use log own activation, relative peak statistics, token concentration
and atom frequency from training queries. Compare training-target
shuffle, a trivial weight-only predictor and pure training rarity.
Use fixed bounded mass-preserving perturbations of Q64 (FP16, 25%
slot envelope), all arms use the same per-query budget. No online
reranker, new postings, peer input or global retuning of BM25.
First check the 128-unit pilot and one linked block, then all FIT.

Report strict dual accuracy and separate ordinary accuracy excluding
all dual product identities. Macro over components and linked groups
with the largest linked group removed as a sensitivity check. Require
positive dual changes over frozen and controls and ordinary retention
(-0.50pp) before considering confirmation. Same-data control labels
and historical FIT are diagnostic only. Preserve negative attempts.
