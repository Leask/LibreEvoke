# L1.44: compile synthetic intent into existing document slots

Conditional on L1.43's lexical screen. Old FIT only, no new panel.
Take a document and its nearest sparse neighbor. Convert each
title sketch to a synthetic query with the pinned, frozen SlideOn
query encoder, Q64 FP16. Use the difference of these independent
queries as the preferred contrast, oriented to each source item.
This is weak self-supervision, not proof that a user would prefer
that item. No online generator, no held query input to compilation,
no D384 or original hybrid coefficient change.

Primary: the cross-fitted L1.43 learned sketches. Compare matched
prefix, flipped-label, nearest-sibling distinction, random words,
a one-sided own sketch, the opposite, random atom priorities and
no update. Use L1.36 exact FP16 capacities and limits. Do not
modify identical or projected-zero directions. All runs should
preserve row mass and active IDs. First run block 1, then all
five if geometry and input identity pass.
Measure joint and net orientation, gains and harms vs alternatives.
Require positive pooled and outside, both macro estimates positive,
component >0.5pp, improved net, and separation from prefix,
flipped and random words before testing a larger product corpus.
No generalization claims from endpoint-only results.
