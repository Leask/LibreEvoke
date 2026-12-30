# L1.122: document-count control for reference shift

No optimization, new labels or held decisions. Historical FIT targets
1 through 4; smoke 1. Use exactly the L1.121 held document slots and
original query-document hit mass. For each target, A is the nonzero
training blocks, B the large training block 0, U their union. Reproduce
U vs A cell migration. Compare against 16 uniform |A|-document draws
from U and B. Target 0 has no such counterfactual and is excluded.
No weighting by number of labeled pairs.

Separately draw two independent subsets per source of floor(|A|/2)
distinct documents, 16 repetitions. Overlap BETWEEN draws is intentional
for independent sampling from the two fixed finite catalogs. For a
target slot compare mean mismatch across four A-B pairs vs average of
the one A-A and one B-B mismatch. If p and q are the induced category
probability vectors, the expected excess is half their squared distance.
Report this separately for cell, DF tier and strength tier, both flat
over slots and weighted by original hit mass. Keep negative estimates.
Average replicates before pooling by denominator. Repetitions quantify
sampling variability within FIT only. Document draws are not independent
new families. This does not test coefficient drift or measure ranking.

Advance to a matched upstream fit diagnosis only if for both cell
metrics the A vs U discrepancy exceeds the largest uniform U draw in
every target, and the same-size cross-source excess is positive in all
four targets. Never tune thresholds on the held documents.
