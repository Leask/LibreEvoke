# L1.269: leave out a whole query instead of a single atom

TRAIN diagnostic, not validation. Use both sites of L1.268 and the
same labels, projection features, loss, ridge rule and movement.
No changes to the frozen documents or lexical channels. No probes,
US FIT, L1.22, new candidate generation or downstream reranking.

Fit each site once, both H and native-far B. Let A = X'X + lambda I,
where lambda is the mean diagonal of X'X. For a query block Xq set
Kq = Xq inv(A) Xq'. The residual when deleting ALL 64 labels is
inv(I-Kq) (Yq-Xq beta). The unlabelled scale lambda stays fixed
and includes Xq, as do the reference lexical units. Compute by
Cholesky solves. Require agreement with direct refits at first,
middle and last query, and replay L1.268 parameters, foreign
actions and results. Pilot 32 with exact prefix fit replay before
2,048. The foreign comparator uses 2,048 not 2,047 source labels;
only a reference for diagnosis, not matched-size superiority.

Arms in order: whole-query-out H, in-fit H, foreign H, whole-out B,
direct H, strength, negative strength, unchanged, negative whole-out H.
Direct H uses both halves including the items scored; it is NOT unseen
evidence. Same rounding as L1.268, even on zero teacher rows. Report
squared error against H relative to zero and achieved dot product
with H divided by the summed direct-H budget value. Neither is ranking.

Use same pure and hybrid metrics as L1.268. Report by site:
does in-fit H beat no action on all four hybrid means? Does whole-out H?
Does whole-out also beat B and strength on all four, with positive
L1.251 paired screens against each and no pure loss vs unchanged?
Bootstrap keeps fitted predictions fixed, not a generalization CI.
If only in-fit survives both sites, target cross-query transfer and
stop scaling this head. If in-fit fails too, evaluate whether the
teacher itself lacks headroom or the mapping fails even on training.
No independent evidence from reused rows, no promotion in any case.
