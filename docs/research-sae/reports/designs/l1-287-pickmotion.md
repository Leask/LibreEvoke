# L1.287: separate action identity from orientation

The two-sign bound assumed uniform axes. Test whether other
products of this query can identify which action to use, not
just how to orient it. Same L1.245 ES/JP TRAIN lists and
fixed alternating family halves. Pilot 32 then 2,048 per site.
No new data, product model, reranker, US FIT or L1.22.

Use L1.246's 63 matched motions and exact mirrors per query.
They are discrete feasible allocations, not necessarily
orthogonal after rounding. The menu is shared between the
two halves and every method. For each source half use only
its frozen L1.251 H (equal human votes) and B (same unequal
grade pairs oriented by native scores). B also knows which
pairs have unequal grades. Compute signed responses by taking
each motion's inner product with the vote vector.

Cross two binary factors. First letter picks an axis by
maximum absolute response. Second letter chooses sign using
its own response on that axis. H = human, B = native. Average
over all argmax ties within 1e-12 and both signs on near-zero.
U selects uniformly. Compare HH to BH (same sign rule), BB,
UH (uniform with H orientation), fair, HH reversed, BB
reversed, raw and reflected raw, and unchanged. Include HB
and UB. Report L1.251 continuous full-action human as context,
not a menu-matched control. Use expected actual strict-pair
accuracy and nDCG@10, not ranking of expected scores.

Average the two half transfers within query. Keep all lists;
metrics undefined on a half have zero paired difference as
in L1.248. Report the factorial identity contrast
((HH-BH)+(HB-BB))/2 and orientation contrast
((HH-HB)+(BH-BB))/2; they sum to HH-BB. Test identity and
HH vs the named controls on the OTHER half. Require each
metric mean strictly positive (>1e-12) and a positive fifth
percentile for their equal average under L1.251's paired
2,000-query-resample screen on each market. Count distinct
nonflat source selections, switches and ties. A failure
means no student from this picker. A pass justifies testing
a student, not a claim of new-family generalization.
