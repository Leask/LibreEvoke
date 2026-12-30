# L2.82: per-activation safety instead of global singular-value safety

[Constraints](../l2-81-bounds.zh.md) · [Inputs and loss](l2-75-projection.md) ·
[Matched movement](../l2-75d-matched.zh.md) · [Series](l2-series.md)

## Prediction and scope

The L2.75 matrices were close to the spectral limit but that alone
does not prove that additional freedom helps. In L2.81, 128 of 476
opportunities were impossible under the spectral limit and possible
under independent bounded activations. Can a shared encoder learn
even some of these? A nonlinear readout need not realize the entire
box. This is a source experiment, not a transfer retry. No new split,
no target readout, no change to L2.76. No inference-time teacher,
ranking pass or new document keys.

## Fixed training

Use exactly the preexisting p7501 views, a7401 group folds, opponents,
teacher mismatch, scale, centering, human logistic loss, WeMM
correlation loss and Frobenius penalty from L2.75. Zero matrix for
each fit. New raw activation for atom i and winning state h_i:

    a_i = .25 tanh(4 e_i' W h_i)
    r_i = a_i - weighted_mean_w(a)
    new_weight_i = w_i (1 + r_i)

This has the old slope at zero; independently of the learned spectral
norm, factors are in [.5,1.5], mass, lexical weights and support fixed.
The matrix remains 128 x 128. Use deterministic FP64 CPU full-batch
L-BFGS with strong Wolfe, history 10, initial learning rate 1,
32 iterations, at most 64 closure evaluations (optimizer budget;
report actual count), tolerances 1e-9 gradient and 1e-12 change.
Unlike the former convex feasible set, the new loss is nonlinear.
Do not claim differences isolate the choice of optimizer. Report
training human loss, teacher alignment, spectral norm, saturation
fraction abs(a_i) >= .24, all model and loss trace hashes.
Retire any candidate that increases training human loss on any fold.

- Box is the single candidate. Human and Wrong fit new readouts
  omitting the teacher and using the same prior mismatched teacher.
- Clip uses Box's fitted W with singular values clipped to .25 and the
  same nonlinear transfer, without refit. This is not a new winner.
- Include original Token and Hybrid as locked. Compare both directions
  at the smaller per-query absolute moved mass (never amplify).
  These matched arms measure direction, they are not deployable.
- For every arm verify mass, exact per-query work, original baseline
  outputs at 32/256/all, 32 independent full sorts, all 531 questions
  and all 297,265 documents. Report how many of the 128 newly
  accessible pairs actually reverse, the overall 476 repairs,
  and damage to the original 4,426 correct pairs. These are descriptive.

## Advance only if

All training guards pass. Relative to Hybrid gain >=.005 nDCG@10 and
relative to Token, Clip, Wrong and Human >=.002. All five paired nDCG
lower bounds >0 and R@100 lower bounds >=-.002. Require positive
lower nDCG bound for matched Box versus matched Token, and at least
one realized reversal in the 128. Use the original 243 groups, 4,096
paired group draws, seed 28201. Failure retires this recipe without
tuning the bound or substituting a control. If held fit improves but
released pairs stay blocked in practice, review what the teacher loss
actually supervises before increasing model size.
