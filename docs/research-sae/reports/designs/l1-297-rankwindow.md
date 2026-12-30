# L1.297: train directly on the finite changes of graded comparisons

Only the historical L1.296 lists and reversal panels, same fixed
support, one document coefficient, grade order and four lexical
settings. No model selection using target sites. Reproduce a 32-list
and 16-episode panel per site first, repeat it then train on all
2,048 lists per market. Fit the two models before cross-scoring.
No US FIT, independent families, new splits, product or index changes.

1. Freeze the L1.296 logistic model. For source strict pairs project
   its pre-round score derivative onto the pure semantic margin using
   equal list mass then equal pair mass. Separate the first derivative
   of the loss reduction at zero into the semantic scale and residual
   contributions. On the other market decompose accuracy into the
   direct FP64 intervention and the extra change from FP16 rounding.
   Account for every changed comparison, including ties. Replicate
   L1.296 FP16 results from the same frozen model.
2. For each fitted direction from L1.296, maximize equally weighted
   strict accuracy averaged over a uniform interval of coefficient
   width 1/4 (one quarter of the old feasible range, no width search).
   Its center must lie in [-3/8, 3/8]. Each pair in each cell contributes
   a continuous ramp around its crossing or a constant if insensitive.
   Integrate slope changes at all knots. Take an endpoint or a knot
   (include zero); within numerically tied objectives rounded to 12
   decimal places prefer small absolute center then smaller center.
   Explicit no-op dominates if the maximum is not above unchanged
   at the same precision. Report width-averaged and point accuracies.
3. Apply just the center once, rounded to FP16 document weights.
   Keep the previous accuracy, nDCG, W, P and V conditions per
   destination including unchanged, raw, shuffled, DF, pure scale
   and reflected controls. Also require no loss against the
   previous logistic student on any of the five aggregates. These
   are TRAIN development measurements, not claims of significance.
   If the two fitted centers disagree in sign, diagnose reproducibility
   of source crossing votes before considering a richer head. If they
   agree but fail, distinguish shape effects from scaling effects
   rather than adjusting the interval.
