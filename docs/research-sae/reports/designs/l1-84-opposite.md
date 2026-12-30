# L1.84: explicitly learn conditional order from exposure rectangles

L1.83 located the weak channel: marginal teacher gains were largely
agreement-conditional. On historical FIT, freeze the same L1.82
mixture-derived quadratic basis for every arm. Same 784+1 trainable
parameters from zero weights, same training pairs, exposure rectangles,
steps, regularizer, Adam configuration and exact held FP16 calculation.
No new label, deployment, reranker or peer at inference. Block 1 first.

Average the full-slate primary soft pair loss and a component-balanced
rectangle loss equally. For two queries and common item order, let x,y
be their respective teacher margins. Predict the probability of the
first query preferring the first product given opposite choices:
sigmoid(x-y). Train on *all* eligible training rectangles, not just
those with actual discord. Compare the same calculation with independent
fair sign flips of the target margin (keep its magnitude), conditioning
on agreement (sum), and repeating the two original side BCEs at the
same rectangle exposure. These change gradient scales; report actual
movement. The frozen basis and the ordinary term are the same for all
arms. Exact ties are never credited as strict wins.

Require lower unweighted opposite-conditional KL vs L1.82, sign flips
and repeated sides (pooled and component) on strict held reversals to
establish conditional transfer. Check teacher, original and learned
conditional direction against actual human intent and count strict
wins. The main screen still needs higher joint wins and directional
net (pooled and component) than all matched controls, L1.82, L1.50
and frozen; retain linked reversal and both component and pooled
ordinary and agreement results vs L1.50. A change in the sign of a
contrast without joint wins is not a breakthrough. Do not select
a secondary arm. Do not change validation pools.
