# L1.89: can independent encoders anticipate an exclusive match?

Historical FIT only. Repeat the L1.83 exposure join, checking its counts
and strict coverage; never select rectangles by direction, score or
grade difference. Each intersection occurrence has two binary attributes:
absent in the other query and absent in the other item. Both are true
exactly for the one-corner case in L1.88. Collapse repeated occurrences
of a (query,item,atom) into counts, retaining the actual joint count
rather than multiplying the two target rates. This is a supervised
support prediction, not a new human preference. No reweighting yet.

Fit separate query and item logistic regressions with intercept and
ridge .001 on standardized features. Each side uses only its text,
dictionary column and its own train-side frequencies. Base: log DF,
log activation, log activation relative to smoothed atom mean, and
log share of text activation. Add cosine of centered peak direction
and atom encoder column, peak residual length and fraction of text
mass at the peak. Compare a within-text permutation of the extra
triplet and a column permutation with same mass/length features.
One seed, four arms, no search. Null is each training prevalence.
Every incidence weighted by original impact, normalized equally per
component. Report both pooled impact and balanced across components.
No human target, teacher logit, family, peer or opposite end in the
inputs. Use only existing exposure eligibility.

Evaluate each side and the product of the predicted probabilities for
one-corner status on held occurrences, not the product of accuracies.
For deciding whether to test amplitudes require lower held binary log loss
and Brier score than the base and both permutations, component and pooled,
on the joint event and on at least one side, and lower joint component log
loss than base on at least four blocks including block zero. No decision on
an in-sample score. Block 1 small check then five folds. No new evaluation
pool or verification claim.
