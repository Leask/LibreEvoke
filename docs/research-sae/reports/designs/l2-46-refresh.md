# L2.46: refresh competitors without purchasing the entire tail

[Motivation](../l2-45-mass.zh.md) · [Common training](l2-44-background.md) · [ADORE](https://arxiv.org/pdf/2104.08051)

ADORE motivates updating competitors from a frozen document index while
training a query encoder. We do not copy its loss or assume unjudged rows
are human negatives. [M347](../m0300-m0399/ii42-m347-lambdarank-admission-report.md)
tried swap weighting. This time there is **no** swap weight or loss mixture.

Reuse only the same 3,096 FIT rows and same document background, five
folds, initialization, seed, optimizer, schedule, features, masks, inference
and tie-aware metrics of t4401. Compare two arms from scratch. For each
training question retain its original number k of distinct frontier rows
outside the known positives, and give every known positive unit weight.
Outside those positives take the k highest scores at **initialization**
(Static) or recompute those k at **each step** (Refresh). Split the final
slot mass evenly over boundary ties. If k=0 use only the positives. Do not
differentiate selection. Train directly on the known-positive cross entropy
conditional on this weighted set, no other losses. The two arms start
identically. Log the fraction of initial competitor mass replaced by the
last pass, with no gate tuned on this value.

For every query the eligible count is exactly that of L2.44 Local, not its
identities. Static is necessary to separate freshness from a different initial
pool. No candidate or extra search at inference. Require replacement of at
least 5% by mass before interpreting the test; require Refresh minus Static
and Refresh minus Local nDCG paired lower bounds > 0 and R@100 lower bounds
>= -.002. Check against Global as a secondary result. Keep the earlier
>= .005 nDCG, positive lower bound and recall retention requirements vs
Anchor, Q64 and Full. Five-fold outcomes are FIT diagnostics, not an
independent validation or a reduced-cost result. If unsuccessful stop
adjusting the denominator on this head. Do not resample, change k or the
temperature or adapt to the 1,000-question readout.
