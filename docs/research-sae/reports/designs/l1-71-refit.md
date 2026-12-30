# L1.71: train in the measured spare range, not before calibration

L1.70 used a contextual vector optimized with a different constraint.
Freeze the nine multipliers and lexical weights fitted outside each
held block. Predict the same 768-dimensional token response as L1.68
but compile its centered, bounded score delta under L1.70 into a
linear operator from token responses to scores. Check that constants
map to zero. Use exact continuous scores for gradients. Recompute
the positive FP16 postings and sparse inner products before evaluation.

Primary: component-balanced ordinary preference logistic. Controls:
retrain with L1.68's fixed within-document permutation; replay L1.70;
use no contextual head. Mechanism diagnostics: repeat L1.64's
joint two-side loss on matched agreement and reversal dyads plus
ordinary, and compare to independent sides with the same examples.
No loss mix search. All new arms get zero initialization, one shared
head, Adam .003 for 64 full steps, ordinary training RMS, trainable
gain and .001 squared weight norm penalty. Same support, no reranker.

Run block 1 then five historical FIT folds. Report counts by fold to
distinguish general shifts from a large connected block. Check L1.70
and L1.50 replay. Require better reversal wins and directional net,
component and pooled, than L1.50, frozen and permutation; no linked
win decline or deterioration of ordinary or agreement component and
pooled against L1.50. Also require at least nine-bin pooled reversal
wins and net, and better component and pooled wins than replay to
claim a refit advantage. Secondary arms cannot replace the primary.
Do not access independent panels.
