# L2.83: is the source frontier even in the supervision bank?

[Prior point and reversed ray](../l2-82b-ray.zh.md).
No training, target access, new model selection or deployment.
Use exposed Bengali FIT only. Original p7503 Hybrid and Token,
fixed L2.82b Forward and Reverse. Keep the original 243 groups,
seed 28201, 4096 paired draws. Do not search new scales.
Use Q64/D192, the original lexical scorer and all 297,265
passages per query. Archives contain metrics but not per-passage
rank events. Recover those events in memory only and verify all
four original per-topic endpoint hashes.

Measure exact binary nDCG@10 and R@100 changes, not the number
of pairs flipped. For the kth positive in descending positive
order, its rank is k plus the number of other (nonpositive)
documents above it. Partition those opponents into:
judged negatives, unjudged for this query but in the 3,530
document source bank, and all unjudged outside the bank.
Bank membership is an optimistic availability envelope: not
the 32 training entries, not proof of training inclusion, and
never an instruction to label an unjudged document negative.

Attribute changes in each metric by averaging all six orders
of replacing those counts between two endpoints. Rank slots
avoid double-counting exchanges between equally useful hits.
Handle exact ties by integrating the occupancy of the kth
positive in a uniformly shuffled tied block, using independent
permutations between endpoints and a shared order within the
same endpoint. Truncate probability beyond 100 without
renormalization; exclude nonpositive scores with no support.
Check additivity on each topic and compare to standard metrics.
These are accounting states, not predictions or causal effects.
Check 32, 256 and all queries and use an independent full sort
on the first 32 per arm. Include synthetic tie tests.

Primary contrasts: Forward minus Token (amplitude) and Forward
minus Reverse (direction). Report Token minus Hybrid for context.
For each class report signed differences, paired cluster 95%
intervals and its share of absolute topic-level attributable
nDCG changes. Call a class dominant only if it has more than
half of absolute movement AND a positive signed lower bound
in both primary contrasts. If outside, prioritize full-corpus
training-side opponent discovery with an offline teacher, not
more loss tuning inside the bank. If inside unjudged, audit
the 32-entry inclusion rule. If judged, prioritize human
wrong-way margin training. Otherwise report mixed results.
None of these rules promotes a model or changes Hindi.
