# L1.98: isolate exposure in the tied readout

Historical US FIT only. L1.97 lost on block zero and gained on the other four.
This is not an experiment on a new pool. The target estimand is the effect of
changing only the supervision of the additional gate, conditional on the frozen
per-fold L1.50 lexical fit. That fit still used all non-held blocks. No retriever
change, reranker, target labels, or access to validation or test.

- Reproduce all held L1.97 counts from saved coefficients. Keep the same shared
  head, zero initialization, loss, component balance, 64 full-batch steps,
  FP16 semantic and float32 lexical publication. Count actual comparisons,
  components, questions, products and held movement. Equal steps do not mean
  equal training work.
- On fixed targets 1 through 4, train S on every remaining nonzero block.
  Draw the same number of comparisons from zero alone (G) and from all
  non-held blocks (M). Compare G against S for source dependence (component
  identities and counts necessarily differ). Compare full F against M for
  additional exposure in the same set of source components.
- On target zero compare F with half and quarter of the ordinary labels
  from the same components. Draws nested by a fixed random ordering within
  components where possible; do not interpret this as adding new families.
- Sample without replacement independent of score and winner. Fix a minimum
  of one comparison per component, allocate remaining capacity proportionally
  to remaining sizes by largest remainder, use seeds 19801, 19802, 19803.
  Smoke on target 1, first seed. Count each repeat separately. Never treat
  repeats as more independent test data.
- Primary contrast: pooled joint wins W and net direction P = W minus joint
  losses, within the same targets. Also report component means, per-fold
  results, ordinary and agreement wins. Require both W and P to improve on
  every draw in the predeclared aggregate and on at least three small targets
  for a consistent effect there. Require both increments on zero for a
  monotone dose response. No extrapolation beyond full data. No promotion.
  A weak or mixed pattern ends label-count scaling on this readout.
