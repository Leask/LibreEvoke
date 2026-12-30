# L2.86: separate within-frontier learning from band separation

Conditional diagnosis for [L2.85](l2-85-band.md), fixed before new
teacher capture. Not a promotion gate, another sampling sweep or a
substitute for the prospective Hindi transfer. Wait for all three
L2.85 receipts. Use only archived paired predictions on the training
sides and already acquired teacher vectors. No new model calls.

[SPLADE-v3 §2.1](https://arxiv.org/pdf/2403.06789) separates in-domain
improvement and transfer in mining. [Beyond Hard Negatives §4](https://arxiv.org/pdf/2604.04734)
measures teacher-score diversity on a fixed candidate pool. We have
student-rank strata, not teacher-score strata. [What Score Distillation
Transfers §5.5](https://arxiv.org/pdf/2607.11465) reports student-specific
effects and warns about row scale. Our Pearson objective is invariant
to positive affine rescaling of either row, but that invariance does
not separate a learned top-versus-tail distinction from fine ordering.

## Exact identity, no model selection

For each training row use the original 16+16 order of Band. Center
and unit-normalize teacher t and student s over the full row. Let H
and B subtract each half's mean in its own coordinates, with zeros
elsewhere. Let u be (+1 repeated 16, -1 repeated 16) / sqrt(32).
These three orthogonal subspaces span the centered row, hence

    corr(s,t) = (Hs)'Ht + (Bs)'Bt + (u's)(u't).

Compute the three terms separately for the frozen, Band and WrongBand
student scores on the same lists, against the correct teacher. Report
their paired changes, teacher energy fractions, and within-half pair
agreement against that teacher (exclude teacher ties, student ties get
half credit; disclose undefined halves). Check reconstruction of each
correlation to 1e-10 and of per-fold Band training alignment against
w8504 to 1e-8. Validate each reconstructed score against direct sparse
scoring. Average the four training exposures per topic before reporting
means. No inference from 2,124 dependent exposures as independent data.
Report each fold separately. Never turn teacher order into relevance.

## Decision

Only if Band fails its source gate: if total mean correlation improves
but the between-band term explains more than half the sum of absolute
mean component changes and either half has no greater within-half
agreement gain than WrongBand, prioritize a two-block supervision
intervention. Otherwise, if directional agreement improves against
WrongBand in both halves but full ranking fails, examine the missing
positive-to-competitor link before increasing teacher compute. No
change to the existing human scale, activation bounds or slates.
If neither, inspect attainable contrast at fixed posting support.
If Band passes, its prescribed independent replication takes priority
over any of these hypotheses. No target re-use.
