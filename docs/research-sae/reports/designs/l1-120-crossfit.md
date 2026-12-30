# L1.120: train the switch on scores for unseen products

Historical FIT only. Do not change any outer split or inspect other
labels. L1.118 ranked switches on products already used to fit the
upstream heads. Test whether that feedback matters. This is conditional
on the original frozen query encoder, FIT features and scoring recipe,
not a new corpus or a fresh-family validation claim.

For each outer i, each remaining block j is a selector-training panel.
Use upstream models trained without i or j: learn lexical roles with
L1.50, collapsed DF/activation cells with L1.66, 64-step contextual
document head with L1.68, bounded residual with L1.70. Recompute semantic
roles using only the three training blocks. Reuse a pair fit in the
opposite orientation, so four fits for smoke i=1, ten for full.
Verify product, link and block separation. Only the three-block ordinary
training labels enter the upstream fits. Frozen inputs retain historical
preprocessing. Do not train a model on outer labels to select a word for
that outer fold.

Within i, concatenate selector-training predictions and run the exact
L1.118 guarded objective (primary), and an unguarded control. Two
optimistic controls use the SAME four fitted heads, same number of
selector examples and same guard, but predict j with the model excluding
i and the next or previous other block in sorted circular order. Thus
j was seen upstream for controls. Heads see different populations and
sizes and receive unequal traffic; this is not random assignment. All
outer evaluations use identical original four-block document weights
and a single FP16 posting per slot. Also replay the original selector,
L1.50 and both endpoints plus the collapsed grid. No extra serving cost
in postings or query passes. No test-time teacher or peer.

Require primary strict improvement in reversal W and P pooled, by
component and by link vs every control, W and P outside fold 0 above
L1.50, ordinary and agreement retained on all three scales vs L1.50.
Report selector feasibility and abstention separately. If cross-fitting
removes apparent feasibility, stop fitting more same-support switch
objectives; determine whether new training data or new shared features
are needed. Do not choose a control after seeing results.
