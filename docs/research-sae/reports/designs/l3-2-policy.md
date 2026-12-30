# L3.2 / Can a query budget its own intervention?

Prospective TRAIN mechanism check after [L3.1](../l3-1-first.zh.md) and
[its joint transport witness](../l3-1-first-transport.zh.md). Not a selection
or release panel. The 256 singleton roots have already informed the hypothesis.
Do not read the 1,249, general, third-pair or sealed roles. Only use the first
256 full human signs and the two hash-locked tb3101 feature blocks. No unknown
documents as negatives. No model fitted to all 256 is reused.

L1.17 used outcomes in other pools of the same question. L2.82b already warns
against opening the step size globally. Predicting *difficulty* is not the
objective here; compare realized gains against doing nothing and identical
spending without query information (also see the [QPP study, sections 6-7](https://arxiv.org/html/2504.01101v1)).
Question: can a deployable query-only function predict the utility of specific
actions, without observing any candidate at inference?

## Fixed protocol before scoring

- Three independent 4-fold permutations of roots via NumPy default_rng,
  31011/31013/31019. Each outer direction sees 192 questions. Its controller
  learns from three inner held groups of 64 with directions fitted to the
  other 128; outer data never enter these steps. Refit the lexical coefficient
  in each fit only: semantic / lexical within-topic RMS over five passages.
- Four 3>2 plus four useful>explicit zero pairs. Ties count half. One direction,
  no search: on violated/tied fit pairs use the mass-preserving semantic
  derivative w*(passage contrast - weighted mean). Normalize each by L2,
  sum per root, map through the atom and token bases to one matrix per root.
  Normalize nonzero matrices by Frobenius, then normalize their sum. This
  optimizes the linearized aggregate alignment under unit Frobenius norm;
  the actual discrete intervention below need not optimize it.
- Sort active atoms by that bilinear query score, stable by original slot.
  Move b total probability from the bottom half of mass proportionally to
  the top quarter, splitting boundary atoms. Fixed support and total.
  b in {0,1/64,1/8,1/4} brackets L3.1 spent and required mass. With max
  original share <1/4 these endpoints are disjoint and actual TV equals b.
  Fail closed on a violated mass or constant-direction precondition, do not
  drop rows. Also test reversed direction as a diagnostic only.
- Controller: log total, entropy, maximum share, L2 of weighted mean token
  and atom states, weighted mean and SD of direction score and score range.
  Inner OOF standardization, constant features zeroed. Ridge for each
  nonzero action's **net change of eight-pair accuracy**, mean squared loss
  plus unit L2 penalty and free intercept. Choose highest predicted gain
  including zero with smaller action first. No answer or score features.
- Compare no-op, each global fixed action, same outer fold mean TV for every
  question and exact expected result under uniform permutation of predicted
  actions within fold. Uniform and permuted spending are diagnostics, not
  deployable policies. Count gross gains and damage separately. Report
  directional oracle (including no-op), reverse oracle, topics with no flips,
  net upside, only downside or offsetting flips. Oracles never train the head.
- Average out-of-fold differences over seeds per root, then paired percentile
  bootstrap over 256 roots, 4,096 resamples, seed 32019. Descriptive conditional
  intervals, not uncertainty over independent training sets. Positive mean
  over no-op, mean-spend and shuffled on all three partitions, pooled paired
  lower bounds above zero and no aggregate coarse loss required to justify
  another standalone controller trial. Otherwise stop this mechanism. If
  oracle room is small, address direction before budget. Do not tune on
  misses. Compare opposite direction, not only magnitude, to choose next test.
- One idle CPU, shared Rio lock, offline receipt if ClearML unavailable, 600s
  and 8 GiB cap. No full-corpus claims. The prelocked full-corpus comparison
  remains required independently of this result.
