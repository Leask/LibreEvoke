# L1.23: can a document-only correction suppress common winners?

US small FIT only. Five pre-existing linked blocks. Start on the small
block 1 for implementation validation, then replay all five. Neither
block 1 nor a fresh tie seed is independent evidence. Do not open the
other L1.22 panels or the old CAL, HOLD, test or WANDS. Use the L1.22
peer test as parent. No product changes.

For opposite human preferences on a,b let m1 = s(i,a)-s(i,b) and
m2 = s(j,b)-s(j,a). Both must be positive. C = (m1+m2)/2 measures
contrast; B = (m1-m2)/2 is a common document advantage. A ranking
failure with positive C can still be caused by |B| >= C. A universal
per-document scale can address only systematic parts of this bias.

Fit a ridge on document shape differences to predict -B divided by
the average of the four semantic scores (floor 0.01), clipped to
[-0.5,0.5]. Equal weight per training component. Use only document
support size, L1, L2, maximum, entropy, and peak mass fractions.
Standardize on training documents alone. Project a multiplicative
correction to [0.90,1.10], quantize the original postings to FP16.
Keep all atom IDs, document support, Q64, lexical coefficient and one
sparse dot product. Check all evaluation document families are absent
from fit, including ordinary comparisons.

Compare the learned rule with frozen, random-sign target, shuffled
corrections (same marginal distribution), simple L1 and L2 length
normalization under the same cap, global scalar matching the learned
mean, and train-selected lexical calibration alone. Inspect removals of
common-winner errors vs contrast changes, strict joint accuracy,
ordinary preference retention and largest linked group sensitivity.
Escalate only with positive paired 95% lower bounds over frozen for
component and linked summaries, positive pooled and outside changes,
ordinary retention (-0.50pp lower and pooled bounds), and material
separation from cheap and random controls. Even a pass is development
evidence, not a product recommendation or new-data confirmation.
