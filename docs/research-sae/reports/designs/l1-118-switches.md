# L1.118: rank training by switching entire cells

FIT development only. Lock before smoke. No split changes. Within each
historical outer fold keep the previously fitted L1.50 lexical scores,
L1.68 document impacts D and L1.70 calibrated impacts S. Assign each
posting to the L1.66 training DF x relative activation cell. Learn one
global nine-bit word per fold. Zero chooses D, one S, after FP16 storage.
No second lookup, extra posting, routing, query peer or reranker. Total
document or cell mass is not a constraint.

Enumerate all 512 policies on **training** preferences only. A score is
lexical plus D plus selected sums of q*(S-D) on matched atoms. Verify
the actual sparse dot product and training decisions on the materialized
selected postings. Use float64 sums, strict ties. Test only locked
decisions and prespecified endpoints on the outer fold.

For ordinary W, same-winner W, reversal W and net P, compute three
training means: pooled, component-balanced and link-balanced (component
means within link). Primary guard requires all six ordinary and
same-winner means >= L1.50. Maximize the minimum improvement over L1.50
in W and P/2 across the three reversal means. P/2 places the signed
range on a unit scale. Break ties by mean improvement then fewer switched
cells then word ID. Compare at 12 decimal places. Include L1.50 abstention
if no strictly positive feasible minimum. Record feasible counts and best
train advantage, not just the chosen word.

Controls: unguarded, pooled-only guard and objective, same guarded search
with cell identities permuted within each document (same endpoints and
per-document counts, seeded 111801 plus fold; offline null only), L1.50,
G, D, S. No other selection or tuning. No held family, block, preference
or component information in any coefficient. Smoke fold 1 first.
Training metrics are in-sample with respect to upstream heads too.

Report W/P, outside fold 0 and ordinary/agree retention. Advance only on
strict improvement in all reversal summaries over L1.50, G, D, S and
trained controls, pooled W/P outside fold 0 above L1.50, and no decline
in any preservation summary vs L1.50. Even success is a development
screen, not evidence of fresh-family replication. On failure distinguish
infeasibility on train from transfer and decision instability.
