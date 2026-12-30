# L2.81: distinguish a missing decision from an impossible one

[Teacher](../l2-70-teachers.zh.md) · [Head](l2-75-projection.md) ·
[Imitation](../l2-80-front.zh.md) · [Previous least-squares bound](../l2-55-feasible.zh.md)

No new training, new data, budget search or eligibility for validation.
Return to the **original** Q64/D192 hybrid. L2.55 fit a surrogate on
different data. Here quantify which actual human preferences remain
impossible to express for a single pair, including the lexical offset.
Use all 531 Bengali FIT queries, 5,113 strict pair positions and the
full retrieval background. Never use this diagnostic at serving time.

## Pair certificates

Let d be a document difference (positive minus rival) on the active
coordinates, w the original semantic weights, l the lexical difference.
Write b = l + w'd, c_i = w_i(d_i - w'd/sum(w)). L2.75's centering
makes the new margin b + sum_i c_i e_i' W h_i. Three nested maxima:

1. Spectral: b + .25 nuclear_norm(sum_i c_i e_i h_i').
2. Box: b + .25 sum_i abs(c_i), independent pre-centering shifts.
3. Simplex: l + sum(w) max_i d_i, free nonnegative redistribution
   to any of the original keys with the same total mass.

The first follows directly by changing coordinates to the singular
vectors: every diagonal component has magnitude <=.25, and the polar
alignment attains all signs simultaneously for one pair. Use thin QR
on the two fixed bases; for 32 topics independently build a full
matrix and verify the maximizing witness. Check nesting, actual
Token margins and raw score reconstruction. Report maxima < -1e-10
as blocked, > 1e-10 as strictly possible, everything else as uncertain.
These are numerical checks with a buffer, not interval arithmetic.

## Action

Among strict Hybrid reversals corrected by the original WeMM embedding
on the same pair (both signed gaps outside tolerance), compare actual
out-of-fold Token repairs with potential ones. Report question counts
and equal-topic means, as well as raw pair totals. Separately measure
damage to already correct pairs. No teacher labels on unknowns.

If at least half of these teacher opportunities by raw count are
blocked even by the spectral oracle, stop scaling the unchanged head
for this task. Identify whether freeing the direction (Box) or
amplitude (Simplex) can cross that majority, or whether even that
leaves an obstacle. Otherwise do not claim support is the main limit.
Report disagreement with topic-weighted results. This decision does
not use or change the L2.76 acceptance gate.

As a second check, obtain actual full-corpus Hybrid top 100 nonpositive
witnesses per question (not marked relevant; not assumed negatives).
For each known positive count rivals it cannot overtake under each
relaxation. Lower bound its best rank by count + 1. Sort these ranks,
enforce distinct successive ranks greedily and compute optimistic
binary nDCG@10 and Recall@100 ceilings. This also bounds expected tie
credit. Cross-check against original Hybrid and Token results at
32, 256, all. Missing witnesses only weaken the bound. A high ceiling
does not imply joint attainability, trainability or a retrieval gain.
