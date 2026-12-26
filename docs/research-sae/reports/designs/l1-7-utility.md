# L1.7: expected utility near the moving top ten

Protocol before training or replay. This is a research decision on
previously exposed panels, not independent confirmation or a release gate.
Teacher inference on FIT can precede this document; it sees no judgments.

## Fixed experiment

Use L1.5 retrieved ESCI FIT only (4,096 x 20), no injected positives.
Use identical XA features, 32-unit SiLU trunk, four logits, AdamW 0.002,
six epochs of 128-query batches and seeds 41, 43, 47. Mask unknown labels.
The distribution is over I, C, S, E. Its cumulative probabilities are
ordered by construction. Every arm scores the expected linear gain:

    m = .01 P(C or better) + .09 P(S or better) + .90 P(E).

Compare squared error on m (S) with mean binary log loss on the three
thresholds (O). This tests extra grade supervision, not another algebraic
decomposition of scalar RankNet. See [ordinal learning](https://arxiv.org/abs/1901.07884);
we do not use the CORAL architecture. Keep the mapping on transfer.

Compare equal document mass to incident exchange sensitivity (GS, GO).
For independent Gaussian perturbations of initial scores b with pairwise
gap SD t = .126 (frozen approximate L1.5 gap RMS), the local derivative
of expected DCG with respect to b_i sums (gain_i - gain_j) times

    w_ij = NormalPDF(b_i - b_j; 0,t) E[D_K - D_(K+1) | tie].

Given a tie, its score is normal with mean (b_i+b_j)/2 and SD t/2.
K counts OTHER scores above that score. Integrate via 12-point Hermite
quadrature and truncated Poisson-binomial DP for ranks 0..9. Include all
competitors. Sum incident weights per document, mask unjudged endpoints
for pointwise targets and normalize to unit mass per labeled query.
This is a fixed local sensitivity proxy, NOT the actual global gradient
or an assumption that learned movements are independent. Inspired by
[StochasticRank](https://arxiv.org/abs/2003.02122). Report realized DCG.
GO is primary. Diagnostic GO-X removes the FIT least-squares projection
onto centered b from centered m before scaling. It shares GO weights.

## Secondary teacher probe

Use frozen Qwen3-Reranker-0.6B on FIT rows 0:1536 only. For positions
i<10, j>i with initial gap below .5 and absolute teacher margin >=2,
calibrate keep vs reverse separately on 0:512. For each grade threshold,
measure preference accuracy among pairs separated by the threshold with
both human grades. Average per query. Require >=30 queries and paired
query bootstrap 2.5th percentile >.5 for all three thresholds in a
direction. No selection on replay. Do not extrapolate this as certified
precision on unjudged pairs.

Distill on 512:1536 only, requiring at least one unknown endpoint.
Add .25 times a unit-mass within-query pairwise logistic term on logit(m).
Compare GO with all directions (ALL), reliable only (SEL) and random
selection with identical per-query counts (RND), seed fixed to 17.
Use the same gap and teacher margin filters for all. If no directions
qualify or both qualify, skip redundant arms. Never overwrite judgments.

### Calibration amendment before any training or evaluation

Only the keep direction passed. Add KEEP: match the number of SEL pairs
within each query and preserve the initial direction, drawing uniformly
from all close pairs with an unknown endpoint, without the teacher margin
filter. The count (not the identity) still depends on the teacher. This
separates teacher pair selection from generic resistance to movement.

## Decision

Rank each seed separately at L1.5 XA-P FIT RMS; average metrics within
query. Reuse L1.6 matched XA and scalar D, and unchanged hybrid.
Primary GO must improve retrieved ESCI nDCG@10 by >=.003 with bootstrap
lower endpoint >0, positive for every seed, recall@10 delta >=-.005,
positive mean vs XA, D and S, and nonnegative mean gain over start on
WANDS and TREC. Report paired uncertainty vs XA and all controls; a
positive mean alone is not statistical superiority. No secondary rescue.
Decompose actual change into judged-only and unknown-involved adjacent
crossings, and threshold increments with shared full ideal denominator.
Keep human-pool TREC years separate as well as pooled. No new evaluation
data unless all gates pass; do not change production ranking or postings.
