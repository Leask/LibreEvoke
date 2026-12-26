# L1.14: learning where a bounded update belongs

Baseline: 907a539b, [L1.13](../l1-13-consensus.zh.md). Freeze the
SlideOn query Q64, document D384, FP16 storage and lexical fusion
coefficient. No added postings, retrieval stage or reranker. This is a
FIT-only experiment, not model or release qualification.

## Protocol fixed before fitting

Use L1.13's broad constraints, product-family assignments 11420..11423,
rotating C through each bucket. For every query independently solve A
and B individually and the union of their within-bucket comparisons.
Never include C or cross-bucket pairs in a target or estimated posting
statistic. Measure A vs B stability on queries with two nontrivial
targets. Both questions of each C reversal must have a comparison in A
and B, as in L1.13. Do not require their teacher to move for ranking.

Split original FIT query components into five folds by a single seeded
permutation (11401). Train a new head on the other four folds for each
product split. No training access to the held-out query labels. Every
rectangle uses two predictions from the same held-out fold. Fit only
questions with A and B comparisons, weight components equally then
questions equally inside them. This tests new queries AND products.
The teachers in orientation/budget interventions do see the test
question's A+B labels; those interventions are diagnostics only.

For pooled correction u, use B = sum |u|, p = |u| / B. Below B = 0.01,
do not learn or score p; keep those rows for direct regression and
budget prediction and report unnecessary motion. Over all 64 positions
train softmax cross-entropy for p. Its logit gradient is predicted
minus target share, independent of B. Do not supply nonzero support.
Separate G-input heads predict signs (share-weighted logistic), total
(mean absolute coordinate, squared loss) and signed changes directly
(bounded squared loss). No shared trainable trunk between these tasks.
Restore a given budget by capped proportional allocation, not clipping
and forgetting the excess. In oracle-sign comparisons restrict every
allocator to the same nonzero support. In inference use all 64 slots.
Keep exact pooled and unmodified controls. Round updated weights to FP16
before evaluating strict positive margins on both sides of a reversal.

## Comparisons

- Uniform, original strength, equal token mass, smoothed training-fold
  atom mean, and strength times the A+B corpus posting standard
  deviation (independent document differences have twice the variance).
  The last is a collection control, not a query-only policy.
- K: strength and relative source features; T: add contextual query
  features; I/G: T plus random identity / frozen atom geometry,
  including source similarities. R: G plus corpus statistics (diagnostic).
  Hold architecture and schedule fixed: 32 hidden units, 96 full-batch
  AdamW steps, lr 0.003, independent fold/rotation seeds. No sweep.
- Preserve learned G mass per source while equalizing individual shares
  or permuting them within each source. This distinguishes token choice
  from atom choice. Also compare G shares using true signs and predicted
  budget, and the converse. Contrast true shares with predicted signs.
  Do not treat the oracle as a theoretical upper bound.

## Stop rule

Average observations within each original component, then components
equally. Paired percentile intervals use 4,000 component resamples;
also show split sensitivity and impact of shared supervision families.
Observations across splits are not independent. Primary share test:
G captures more target mass at its top eight positions than strength,
atom mean and within-source permutation (lower 95% endpoints positive),
and lowers JS vs strength. Use fractional credit for tied cutoffs.
Report same-sign/budget C ranking separately. Only advance to a future
retrieval experiment if query-only G also improves strict joint accuracy
by >=0.5 percentage points vs frozen, lower endpoints vs frozen, direct
regression and predicted-sign/budget strength are positive, and G beats
frozen on at least three assignments. No CAL, HOLD, test or WANDS here.
