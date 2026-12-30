# L1.165: locate the radial conflict without refitting

Freeze L1.164 fitted powers, postings and lexical values. For every
fold first verify all input posting values, including zero-power
paths, are finite and exactly FP16-representable. Replay fitted
scores before and after FP16 rounding from historical FIT only.
Require every rounded held score and prior rank table to replay.

For each document d, B(d) is its mean change in semantic score on
all unique training queries (not on the judged or held candidates):

    B(d) = mean(q_new) dot d_new - mean(q_old) dot d_old

Compute with float64 sums of stored endpoint values and check against
explicit query-document products on a bounded sample. For sensitivity
also weight training linked groups equally, then queries within them.
A document-only offset cannot change the sum of the opposite human
margins. Verify that invariant. Residual I is the actual change minus B.
This definition is relative to the chosen reference, not a proof
that I is pure interaction on the candidate distribution.

Report actual ranking count, component and link performance for live,
continuous, rounded, B alone and I alone. Split the change in each
metric equally over both intervention orders. Inspect ordinary wins,
agreement wins, opposing wins W and net wins P, on all FIT held
predictions and outside fold zero. Report actual gains and drops
rather than only a net change.

For a robust mechanism lead, the same component must account for
over half the drop in W and P *and* over half the improvement in
ordinary wins by count in both scopes, under both reference measures.
Report if not. Rounding must explain under ten percent in magnitude
of each of these three absolute pooled and outside changes. Do not
treat either offline decomposition as an independently encoded policy.
No new search, hyperparameter adaptation or independent panel access.
