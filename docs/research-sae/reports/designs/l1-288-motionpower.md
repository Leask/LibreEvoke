# L1.288: distill action power separately from its orientation

L1.287 passed with a row-indexed action menu, but its teacher had
privileged access to one half of the products. Test a student with
only one independently encoded query. Both ES and JP are historical
TRAIN. Keep L1.245 lists and L1.211 episodes fixed, 32 then 2048
lists per market and 314 ES / 404 JP episodes. No reranking, US
FIT or L1.22. Do not search over menus, seeds, features or losses.

## Legal actions

Sort the 64 active atom IDs, serialize little-endian int32 and
expand with SHAKE256 to 64 x 64 little-endian uint16 tie keys.
Stable-sort the first row for a column permutation of nonconstant
Hadamard rows. Use the other 63 rows as secondary priorities in
ID order, then break ties with atom ID. Restore input order and
use L1.220's positive FP16 symmetric grid with 2.5% budget and
25% cap per atom. Both signs and every method use the same
menu per query, including when evaluated alone. No list index.
First repeat L1.287 with this new menu. Require its same gate
in both full sources before running the full student. Smoke may
exercise the whole pipeline regardless of statistical results.

## Model and controls

Compute seven slot features: the six L1.275 weighted angular
bands and current weight. Center and divide by slot RMS per
feature per query, keeping zeros zero. Project each candidate
movement onto these features divided by its positive moved mass
to get z in R7. Sign logits are linear in z. For identity regress
on vec(zz^T), centered across actions. This makes predicted
power invariant to reflection, and allows mean utility near
zero with large second moment across different product families.

Each L1.251 half separately supplies H and B vote projections
onto all actions, divided by the per-half RMS over actions.
Signed target is this response; power target is its square minus
one. Omit zero-evidence halves separately for H and B; fit to all
other halves with equal weight. Use independent ridge regressions
(mean squared loss plus 0.01 times squared norm, no intercept).
A matched null permutes H power labels across action indices
inside each query, same permutation for both halves (128801 +
source index). Check normal equations and single-query replay.
Select highest power and sign by predicted signed score. Ties
to lowest action index and then positive. Fix both source
models before evaluating either direction.

Compare H power + H sign to: absolute H signed predictor + H
sign; B power + H sign; mismatched H power + H sign; B power
+ B sign. Same inputs, actions and budget. Keep raw weight
transfer, its reflection, unchanged query, exact mirror and
fair independent sign control. Present relative H power captured
(mean square of chosen response over mean square across all
axes) and signed response on nonflat source and destination
halves only as diagnostics, never for policy selection.

Apply L1.276 gates on the other market: strict dominance over
controls for W, P and each lexical hybrid metric, paired screens
on both mixtures, V not below max(raw, unchanged), no regression
in ordinary pure pair accuracy or nDCG@10. Full success requires
both directions. If teacher passes but student fails, distinguish
failure to locate high power, failure to sign it, and a failure of
that surrogate to transfer. Do not treat teaching fit as ranking.
