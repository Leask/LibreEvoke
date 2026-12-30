# L2.55: feasible repair inside the old posting support

[Training contract](l2-54b-impact.md) · [Algorithmic background](https://proceedings.mlr.press/v28/jaggi13.html)

L2.54c final Repair reduces the mean fitting-fold training target MSE
by under 1%. Before attributing this to support, bracket how much of the
target is realizable **separately per training question**, under the
same fixed mass, support and impact range. Use only the four training
partitions of fold zero (a predesignated instance, not pooled fold
replicas), no grading of the held fold and no new retrieval. Validate
the original zero-shift loss against p5402. Report both the full fit
population and each source. No subset tuning. This is not a model or
an estimate of achievable rank change.

With w the Q64 mass vector, x the updated vector, M = sum(w), allow
x_j = M w_j u_j / sum(w u), u in [1,4], the closure of the original
factor range after mass normalization. Zero padding stays zero. On
positive coordinates this is equivalent to sum x=M and x_i/w_i <=
4 x_j/w_j for all i,j with x>=0: a convex polytope. This relaxation
does not enforce a single network or even distinct feature vectors.

For the frozen impacts of the training slate in temperature units, H,
solve min mean((H(x-w) - target)^2) over valid entries. Start at w.
The Frank-Wolfe linear subproblem minimizes a weighted average of the
gradient components with weights w_i u_i. At optimum, components below
the optimal average use u_i=4 and those above it use 1, by moving a
single coordinate. Sort ascending and evaluate every prefix including
the empty one. Use exact segment line search. Track the best lower
bound max(0, f(x)+grad f(x) dot (s-x)) over all iterates with s a
linear minimizer. Verify monotonicity, mass, factor limits and lower
bound. Process up to 256 steps, one CPU thread. Solved examples receive
zero movement. Test the oracle against enumeration on small inputs.

Measure eliminated squared error as 1 - (mean final loss)/(mean initial
loss), and its upper bound via the mean lower certificate. If at least
25% can be removed and the fraction exceeds that of the actual shared
head on the same fold by >= .20, next try **training on feasible atom
movements** rather than more logit losses. If even the upper bound is
below 25%, retire fixed support for this target. Otherwise mark unresolved.
Do not reseat old questions for a new evaluation, rescore held outcomes,
or count any optimizer result as retrieval performance.
