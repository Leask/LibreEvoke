# L1.81: locate the transfer gap, not another loss sweep

Use only the historical FIT and existing L1.80 complete-slate teacher,
student, matched human and shuffled heads. Evaluate disjoint training
and held rows separately in every original fold. Teacher coefficients
remain those fitted outside the held block. Do not select a head or
calibrate a score from a held comparison. Reproduce L1.80 FP16 counts.

Measure Bernoulli KL from teacher to predicted preferences on exactly
the L1.80 eligible family pairs. Use a shared positive score multiplier,
the scalar optimum for **unmodified** scores on training pairs only.
Report the effect of the encoded head alone at this fixed multiplier,
not logit temperature or regularization. Also measure held and training
human joint and ordinary wins. A training comparison is not evidence of
generalization. Separate model fit, target transfer and human ranking.

For the mixture student, take the negative gradient of teacher KL at
the unmodified score, with respect to pre-centering slot responses
in [-1,1]. Unmapped slots stay fixed. Sum the gradient inside each
peak-token group. Report (1) free token / free slot L1 gradient norms
and (2) the learned token responses' inner product with that gradient
divided by its token L1 norm. The latter includes response amplitude;
also report sign-only alignment and magnitude-weighted saturation.
Check the inner product by differentiating the actual sparse scores.
These are first-order diagnostics, not percentages of attainable wins.
Never apply any held gradient to a posting or optimizer.

If available token sensitivity is low compared to slots, prioritize
within-token discrimination. If the head captures little even in
training but sensitivity remains, test a richer contextual feature
basis. If in-sample improvements consistently reverse on held
products, prioritize additional independent data over head size.
If held KL improves but ranking does not, examine what transfers on
human conflicts. No confirmation set, new labels, or model deployment.
