# L1.76: is failure of joint ranking a gradient conflict?

On the same historical FIT examine the centered L1.68 document gate,
no fitting. Fixed lexical coefficients per outer fold. Differentiate
the continuous training model at zero and at that fold's fitted L1.68
vector. Fix the gain to one for all tasks and use the same ordinary
training RMS. No regularizer: this measures task geometry, not Adam's
actual update. Check a random directional derivative against centered
finite differences before using a fold. Verify actual FP16 replay.

Use component-balanced losses on (i) ordinary logistic, (ii) joint
reversal log(1+exp(-m1)+exp(-m2)), (iii) joint same-winner, and
(iv) reversal side-averaged logistic. The first three measure
compatibility, the last helps distinguish orientation and worst-side
pressure. Measure cosine of each pair of training gradients and
of training vs held gradients. Report per fold, not a pooled average.

Take a training-only diagnostic direction: project negative ordinary
gradient onto the two half spaces of non-increasing training reversal
and same-winner loss. Compare its alignment with held gradients and
its retained norm. A projection cannot prove non-decline in strict
accuracy. Held gradients are evaluation only. Never train on them or
adapt the projection per held result. If frequent training conflict is
corrected in held directions too, a constrained training trial is
motivated. If even training reversal steepest descent does not transfer,
separate generalization from optimization before attempting a new fit.
No reserved data or inference change.
