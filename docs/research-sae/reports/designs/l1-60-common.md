# L1.60: supervised common-margin transfer at document encoding

L1.59 implicated B in both score units on component averages but
not on pooled net orientation. Target teacher B, not zero. Retain
the original C and ordinary margins. Use L1.50 as base, original
Q64 and lexical weights, positive FP16 adjustments to existing
document slots, no additional retrieval or reranking.

Use historic FIT, block 1 then all blocks. Reconstruct L1.50 and
L1.55 on both training and held rows separately for each outer fold
using the same training-only coefficients. Per atom compute training
DF and conditional positive mean as in L1.56. Use 36 document roles:
3 frequency bands by 3 relative strength buckets by 4 L1.53 origins
(unmapped or missing share the last role). Predict a single multiplier
in [0.5,1.5] per role. Recompute primary scores from actual documents.

Scale teacher by ratio of training weighted RMS of C in student
and teacher. Let the features be matching contributions aggregated
by role. Fit fractional changes by minimizing mean squared residuals
for B, C and ordinary margins divided by their own squared baseline
RMS, with equal component mass per task. Penalize 0.05 times mean
squared coefficient. Only train B toward teacher; C and ordinary
target zero change. Compare teacher C only, both axes, matching
B=0, random teacher B sign per training row (seed 16001 plus fold)
and scalar B fit. Human grades identify the cross and ordinary
panels, not the desired sign of a teacher adjustment.

Measure actual held B and C error under training scales and human
outcomes. Require gain over L1.50 and frozen on pooled and component
joint wins and net, no linked decline, and no ordinary regression
on pooled or component. Require beating random and zero-B controls
on both joint summaries for teacher specificity. No new holdout use.
