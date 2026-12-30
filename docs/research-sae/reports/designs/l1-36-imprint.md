# L1.36: distill a document's response to a query bank

Historical FIT only. WeMM dual endpoints were cached before this
study. Do not use the held query to fit its documents. For each
block take all queries from other linked blocks; keep a seeded fifth
out of the bank to measure transfer to unused probes. They are not a
new test set. Train each document independently, with no human label
or other held document in the objective. Use cached dense cosine and
the fixed sparse hybrid as the two responses across the bank.

Optimize rank correlation with a one-step constrained update.
Within one document center and unit-normalize the ranks of its
teacher scores and center and unit-normalize the student scores.
Differentiate their inner product w.r.t. existing document weights.
Take its steepest linearized improvement under zero sum, 25% slot
cap and 1/32 total mass transfer per side (or smaller if necessary),
on an exactly representable FP16 grid. No new postings. Repeat with
the teacher assigned to permuted probes, the student's own ranks,
random priorities and the exact opposite direction. Same amount and
tie order. Report actual bank and unused-probe correlations before
and after. No teacher or bank at query time. Offline per-product
teacher inference and bank computation are substantial extra cost.

Run block 1 first. If the FP16 and baseline checks hold, evaluate
all dual fits, compare to L1.35 strict reversals and signed net,
using paired component, linked and outside results. Only consider
extending to ordinary documents if both macro point gains are
positive, component exceeds 0.5pp, pooled and outside are positive,
net direction improves and shuffled supervision is beaten.
A further fit, full ordinary retention and independent evaluations
would be necessary to establish generalization.
