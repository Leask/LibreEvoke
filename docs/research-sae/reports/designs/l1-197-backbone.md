# L1.197: learn document representations under missing lexical help

Historical FIT only. L1.195 does not support training on lexical ties
alone. L1.196 found no stable polarity of co-activation. Instead intervene
on TRAIN evidence. Do not read any new DEV or confirmation outcomes.

Frozen SlideOn in eval mode, original tokenization, layer inputs,
top-k and max pooling, with rank-4 trainable residuals on the last
two ModernBERT MLP output maps. A has random rows of input RMS
scale, B starts at zero. Keep the calibrated L1.152 Q64 and original
D384-or-shorter support and base weights. At fixed document slots
multiply by the adapted raw output divided by the paired frozen one,
clipped to [0.75, 1.25], identity at a zero reference, then cast FP16.
Use the same document batches and padding for both raw codes. Check
exact zero replay. No new postings or online teacher. The paired
document passes add build cost, not extra lookup-time scoring.

One fit per arm per complement. For the two correct-side semantic
margins m and lexical margins b, robust TRAIN minimizes

    log(1 + sum_i exp(-(m_i + min(0,b_i))/T)).

This equals the maximum loss masking either lexical contribution
independently. The matched control always uses b_i. T is TRAIN
ordinary hybrid margin RMS at zero. Add the mean of the ordinary
and same-winner retention penalties: on initially positive sides,
hinge at min(original margin, T) divided by T, zeros elsewhere.
In both arms use unmasked scores for retention and evaluation.
No model selection or early stopping on held rankings.

Sample four opposing pairs, two same-winner pairs and two ordinary
comparisons per step, half by row, half uniformly by link then by
row. Same examples, initialization and optimizer schedule, AdamW
(lr 0.001, zero weight decay), gradient clip 1, 96 steps, seed
119701 + block. Smoke-test the first four steps of block 1 on TRAIN
only before running all folds, starting with block 1. Require finite
gradients, actual parameter updates and exact first-step replay. Save
both adapters and schedules. Do not infer convergence from 96 steps.

Primary robust must strictly beat every reference on joint wins and
net wins by count, component and link, overall and without block 0,
and retain live, L1.50 and soft ordinary and same-winner means in all
views. Include the matched trained arm, L1.182 and its shuffled arm,
and hard cells. Require unchanged supports, nonzero FP16 and visits.
Even a pass requires further replication; otherwise do not tune LoRA
on these results.
