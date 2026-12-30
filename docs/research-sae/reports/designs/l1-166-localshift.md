# L1.166: local shared shift by hit identity and amplitude

No training, selection, or new panel. Use frozen historical FIT L1.164
powers and L1.165 held scores. Exact replay of both endpoints required.
Distinguish an average over all training queries from the local change
shared by the two actual queries about the same two products.

Let H be the predicted change in semantic score, substituting each
query posting amplitude before and after the change with its mean
among unique training queries containing that atom, respectively.
Use the mean of nonzero query postings on that side for unseen atoms.
Retain the actual FP16 document values and query support. This is not
a prediction of human preference. It is a diagnostic with two inner
products, not a same-cost student. E is the actual score change minus H.

For each L1.64 reversal or agreement, use human-oriented margins for
the two queries. For an opposing pair, shared document advantage has
form (s,-s); for agreement it has form (s,s). Orthogonally split
changes H and E into shared and remaining contrasts. Re-evaluate
all 16 subsets on unrounded intermediate margins, pinning empty/full
to saved scores. Average marginal effects over all 24 orders on
double wins and net wins for counts, components and linked groups.
Report the H-only and E-only changes in ordinary wins separately.
Use both full and outside-largest-fold samples. These attributions
are conditional on this specific reference, not causal effects.

Only call common bias predominant if it accounts for more than half
the opposing W and P losses by count in both scopes. Test the same
for H. A follow-up intervention using only single-query inputs needs
a measurable lead: the other isolated endpoint (H or E) must retain
at least half the ordinary gain and avoid more than half the W and P
loss in both scopes, without decreasing agreeing counts. Otherwise
do not fit another length coefficient. Use complement 1 pilot then
full exact replay. Independent confirmation and replica remain sealed.
