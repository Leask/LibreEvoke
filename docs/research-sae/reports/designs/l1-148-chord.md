# L1.148: did the held residual move in the wrong direction?

No training. Replay only L1.147 historical FIT, fold 1 then all five,
without a new split, teacher, calibration or any release panel. Verify
stored source, scores, ranks, fold scales and all held loss changes.

For each fold and actual FP16 endpoint (cone, mean, shuffled, reverse),
interpolate **scores**, not model weights, from the soft baseline.
Use the same six risks and the frozen training ordinary RMS. Each row's
loss is the maximum of convex logistic losses on affine signed margins.
At zero choose the smallest initial margin, breaking exact ties by the
smallest margin increment. This gives the right derivative, not an
arbitrary tie subgradient. Decompose the finite loss change as:

* right derivative along the score chord,
* convexity remainder for that original active side,
* maximum loss at the end minus that side's end loss.

The last two are nonnegative. A positive derivative rules out fixing
that loss by any positive common scale on that score chord, not by a
different parameter update. Use 1e-10 as numerical sign tolerance.
Separately check the symmetric displacement (cone minus reverse)/2 to
test sensitivity to endpoint asymmetry. It is not another candidate.

Check both comparison and linked weights for ordinary, opposite and
agreement. Count strict double-win gains and losses, affected links
and the largest single linked contribution. Report whether a sign is
robust to dropping any one linked group, not as a significance test.
Also compute pooled and outside-largest-fold results by weighting each
fold by the corresponding comparison or disjoint link count.

If linked agreement conflicts already in direction, stop shrinking
this displacement. Distinguish a conflict concentrated in a few links
from a widespread one before designing new supervision. If only the
finite step fails, prioritize controlling the motion, not new data.
These are diagnostic statements only, not the rank or release gate.
