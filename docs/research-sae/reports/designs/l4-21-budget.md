# L4.21 student lock after j72

A to B and B to A oracle gains .047356 and .051809; paired lower bound
vs S .040769, vs uniform .048098. These frames are templates, not new
judgments. No new data. All labels for the following fit come solely
from fit families f + b/c/a in rotation; calibration c/a/b; held a/b/c.

## What to learn

For each frame aggregate over the two fit panels. Let g be the positive
part of min(own gain, full net gain), h the maximum of zero, negated
own/net gain, and .1 for any strict S win loss or top-100 exit.
Credit = half the mean plus half the minimum of the two g values.
Risk = maximum h. Credit and risk can coexist; neither contains visits.
Only fit documents with positive evidence (judgments) in fit. Other
documents remain in the background of every ranking. No-change in a
request has zero observed gain and zero observed harm, not an explicit
negative judgment. No-contact is not proof of safety.

Fit independent Poisson-mean regressions (fractional targets, normalized
by their respective fit means) on the unchanged L4.20 document-only
features. 32 hidden SiLU, 120 full AdamW steps at .003 and .01 decay;
no checkpoint selection. Reinsert means on prediction. Use estimated
absolute credit minus estimated damage; compare also credit alone.
Within each document retain the union of the top ten L4.20 proposals
and ten least relative merit sacrifices; L4.20 candidate weights are
fit on the same folds. Log unrestricted coverage but do not expand the
serving proposal set after scoring. Score identical actions once.

## What to buy

One proposal per document. Disallow nonpositive expected net. For the
offline batch, veto observed own/net harm or protections broken in either
fit frame, serialize shared signed keys and affected fit requests in
descending expected net order. Do not feed held requests or answers into
this rule. Evaluate the pre-price ranked path, not only calibrated results.

Reconstruct change vectors for real signed posting lists on fit traffic.
First admit non-spending swaps by predicted net, then try spenders by
predicted net per added visit. At each step require the total and pooled
p95 of fit work to stay at or below S. No negative-utility funding edits.
The local arm is the identical first pass; the global arm can only add
edits. No claim of optimal packing. Also replay a count-matched random
choice among remaining spenders as a diagnostic where feasible, never
use its labels to select an index.

Primary: apply one cutoff on predicted credit/risk (1,2,4,8, strict)
to the proposals and rebuild both paths. Calibrate on the other exposed
panel by joint global nDCG gain above zero, no strict S loss or positive
exit, total and p95 at most S, prefer stricter ties; identity if none.
Freeze the matching local comparator at exactly that cutoff. Read out
all panels using locked decisions, not label-aware rollback. Include
fixed E as secondary, historical full R and L4.20 strict policy. The
transfer design's requirements stand; additionally require the paired
95% lower limit for primary global minus local nDCG to exceed zero to
claim successful allocation. Uncalibrated comparisons cannot promote.
