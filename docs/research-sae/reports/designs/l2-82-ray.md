# L2.82b: amplitude-only falsification on exposed source FIT

Before reading new scores, fix a single test of the explanation in
[L2.82](../l2-82-box.zh.md). No optimizer, validation, Hindi,
held-out material, new teaching or model selection. Use only the
original p7503 five-fold Token shifts, Hybrid, Q64/D192, fixed
BM25 and all 531 Bengali FIT queries over 297,265 documents.
No change to key support, visits or total mass.

For each centered relative shift x and its movement m as defined
in L2.82, the largest feasible multiple under the independent
raw box is b = 0.5 / (max(x) - min(x)). Necessity follows from
the range; sufficiency by shifting the midpoint to zero before
weighted centering. Zero rows stay fixed. Set c to the smallest
nonnegative value satisfying mean(m min(c,b)) =
0.042707042975149864, the archived Box average. Solve by
64 bisections, no tuning against retrieval results. Stop if
infeasible. Compare positive and sign-reversed shifts with the
same cap and amount per query. This is a corpus-level diagnostic;
it does not reproduce Box's per-query allocation or shared head.

Check first 32 full sorts, replay both controls at 32/256/all,
report the same pair counts as L2.82. Original seed 28201,
4,096 paired bootstrap draws over 243 connected components.
Report Forward versus Token, Hybrid and Reverse, also Reverse
versus Hybrid. Amplitude contributes evidence if Forward gains
at least .002 nDCG@10 over Token, with lower bounds positive
versus Token and Reverse. Report whether recall lower bounds
against Token and Hybrid meet -.002. Report fraction of the
observed Box minus Token point improvement recovered. No paired
comparison to Box: only aggregate result and table hash
`d60337b1f13ba02899d2fab89188b05822d21e99e4afb38b10427d277f2a354d` archived.
No equivalence claim, promotion or further scale searches.
