# L1.139: reciprocal transfer on the two development banks

No fitting. Use only existing L1.135/136/138 coefficients and their
frozen L1.124 soft, L1.50 lexical and L1.68 document context. Evaluate
source A on B and B on A. Verify both training rosters and both controls.
Both banks have been analyzed and used for development. The other bank's
incoming model did not use its labels, but these are not new validation
sets and cannot confirm a ranking breakthrough.

Replay the L1.132 title prefix, stable length sort per 256 documents,
and L1.67 peak attachment. Require at least 99% support and mass coverage
per bank. Reuse the frozen document codes, reapply the original training
fold references and BM25 statistics local to each full target bank.
First replay fold 1 and 32 queries per bank; require exact prefix scores
in the full pass. Keep the known Q64 and up to D384 document postings.
Report both grid-only FP16 and the actual FP16 context-adjusted scores;
only the latter counts as the inference path. Archive compact score and
response arrays for reproducible attribution, not model states or text.

For each target compare guarded true, even and reverse, and unconstrained
true, even, reverse and half-flipped vs no addition. Count strict wins
(ties not wins), average each question's margin and win fraction over
its directed pairs, average metrics over the five fits within question,
then average over questions. No score ensemble. Count questions improved,
tied or degraded vs soft using exact win-count differences. Give separate
results for (i) the matched 512 selections, (ii) all strict pairs of
these same 256 queries, (iii) all pairs on the remaining two-disjoint-pair
eligible questions, (iv) questions with just one disjoint pair available.
Verify mutually exclusive query and pair accounting for ii-iv; do not
treat i as additional data. Exclude questions with all grades equal.
Report nDCG@3 over the 8 items (native E/S/C/I gains, roster-order ties)
on ii-iv. Report pair composition: Exact vs lower, adjacent vs nonadjacent.

Call matched ordinary transfer consistent only if in each direction
guarded TRUE strictly improves query-mean win rate vs the anchor, guarded
even, guarded reverse and unrestricted true on i, ii and iii, and
retains anchor nDCG@3 on ii and iii. Treat iv, slopes and the grid-only
scores as diagnostics. Do not promote controls or select sources.
