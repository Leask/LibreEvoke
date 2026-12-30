# L1.66: document-side neighborhood roles

L1.65 measures potential under a different solution per question. Test
whether the role itself should depend on what other titles would say.
Use only the historical US small train FIT, feature computation
independent of the query and of counterpart identity. No online teacher,
re-ranking or new postings. Frozen Q64 and L1.50 lexical per training fold.
Train only the positive semantic multipliers and a nuisance scale.

Use the same 3 training-DF by 3 relative-strength bands from L1.60.
Replace position by occurrence count in the eight nearest products:
zero, one, two or three, four or more. One deterministic representative
per training family, sample at most 8192 uniformly, exclude the origin
family even on training documents. Each target can see its own title
and this panel only. Primary: cosine of existing WeMM title vectors.
Compare sparse document cosine, uniform random neighbors, L1.60 peak
location, and no fourth-way split. Same number of coefficients except
the collapsed ablation. Float32 similarities, stable ties by panel order.
Do not provide WeMM query embeddings, slates, pair logits or targets.
Use human ordinary margins, component-balanced logistic; use paired
reversals and agreements as in L1.64 only for a separate diagnostic arm.
Use baseline ordinary RMS, L1.50 penalty on deviation from unit response,
nuisance gain [0.02,4] and enforce document multipliers [0.5,1.5].
Evaluate actual positive FP16 document postings, exact lexical replay.

Run unit tests, block 1, then all five FIT folds if isolation, score
and support checks pass. Measure dual wins and net, ordinary wins and
agreement. Require component and pooled dual wins and net above both
L1.50 and frozen; no linked win loss and no component or pooled loss
on ordinary or agreement versus L1.50. Require higher component and
pooled wins and net than sparse, random and position to attribute a
specific advantage to dense neighborhoods. No new label panels.
Do not call the offline neighbor construction free.

## Before scoring: coverage correction

Smoke stopped in dot_features with ValueError: Teacher rows. The pinned
teacher archive covers all 44,454 products in the union of dual and
ordinary, not the 23 additional unscored catalog products in block 0.
Use the common judged inventory for every neighborhood pool, checking
all required teacher vectors, missing vectors and reverse mapping.
Keep every comparison and the original global DF inventory.

## Numerical retry before full metrics

The covered-inventory run passed smoke and completed blocks 0, 1, 2.
SLSQP stopped at its 250-iteration limit during block 3. No full
metrics were computed. Preserve this run separately; multiply value,
gradient and absolute loss tolerance by 100 and allow 1,500 iterations.
Do not relax the success, feasibility or final loss checks. No feature,
data, objective, held-out scoring or arm changes. Start fresh in
neighbors-v166b and compare smoke results to the earlier execution.
