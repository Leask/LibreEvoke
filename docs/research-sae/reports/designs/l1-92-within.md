# L1.92: Is the failure inside a matched text pair?

Historical FIT only. Replay all L1.91 held arms, first block 1 then
all five. Check every held log loss, Brier, prevalence and predicted
rate. No fit, adjustment, posting edit or new validation.

For each fixed query-item cell split binary Brier into squared cell
mean error plus within-cell residual (including the repeated exposure
variance). Report the centered forecast variance and its covariance
with the label. No use of observed means in an executable estimator.

Second, draw two matched atoms independently with replacement within
the cell, proportional to original hit mass. Measure the expected gain
in one-corner rate from taking the higher forecast over a random draw.
Ties split; identical draws count. For atom i, its contribution equals
its mass share times its event rate times the difference of lower and
higher mass shares. This is linear in each label so averaging exposures
first is exact. Sort by observed event rate only as a descriptive bound.
This is not an AUC or human ranking gain.

Report original and component-balanced weights, outside block zero and
each block. For evidence of a portable within-cell improvement require
lower residual and higher gain than product, base, both column controls
and shuffle, both weightings with and without block zero. A failure
retires the joint head, rather than tuning a held intercept. If even
the base has positive gain but the new head fails, investigate whether
the proxy is aligned with human winners before any more proxy fitting.
