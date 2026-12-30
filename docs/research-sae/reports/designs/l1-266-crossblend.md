# L1.266: does a fitted blend transfer to other products?

Only existing ES and JP TRAIN. No new tokenization, product order,
model or held split. Use both L1.264 lexical channels, base semantic
scores and the L1.265 counts. Replay a 32-query fit, verifying the
source inputs and local ceilings (not the changing pooled estimates)
as prefixes in the 2,048-query fits. Never read US or L1.22.

For each site, parity and lexical channel, use only that parity of
all queries as supervision; the products at the opposite parity are
only scored. Each query contributes its fraction of correctly
ordered human-strict pairs. Undefined means zero. Compare the
unsupervised L1.264 blend, the optimum shared coefficient, an
optimum per query, and a mismatched query. Optimize strict accuracy
only. Leave the semantic score fixed; the lexical multiplier can be
any positive real. Opposing strict score signs give all positive
crossings. Use rational events, exact grouped integer weights and
open cells. A tie cannot help strict accuracy.

Retain the reference when already optimal (including uninformative
queries). The reference is L1.264 for the shared fit, and the shared
fit for local fits. Otherwise take the geometric center of the
optimal cell closest to reference by absolute log distance of the
center, smaller on ties. Use half or twice the one finite endpoint
for exterior cells. Verify each realized source count. No free
hyperparameters. For a negative control rotate the local coefficients
by half a group in original order within the exact count of strict
opposing source comparisons. Singletons retain their coefficient.
Record coverage; don't discard uninformative queries.

Score strict accuracy and nDCG@10 on the other products with the
original denominators and no action. As a descriptive reference
include the original L1.264 human intervention. For every site and
tokenization require local to pass L1.251 paired screening against
the unchanged ratio, shared and rotated policies. Independently
report shared vs unchanged by the same rule. Do not open a new
confirmation panel, fit a gate or transfer any coefficient to US
based on a single favorable cell.
