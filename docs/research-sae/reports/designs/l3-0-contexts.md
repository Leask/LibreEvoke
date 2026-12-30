# L3.0: how many disjoint human contexts are actually available?

2026-12-29 UTC. Lock before counting. [Input](../l3-0-census.zh.md) ·
[Gradient hypothesis](../l3-0-coupled.zh.md) ·
[Why not rely on training accuracy](../l3-0-order-capacity.zh.md).

[L1.21](../l1-21-depth.zh.md) used endpoint-disjoint product families
on a sparse graph of actionable pairs. [L1.32](../l1-32-anchor.zh.md)
fixed winners. [L1.134](../l1-134-supervision.zh.md) counted disjoint
comparisons between any grades. Here a full Cartesian product of specified
roles makes each minimum exact (pair the kth member of each role). This
would only be an upper bound after filtering pairs by model scores.

Supply check on cached T²Ranking TRAIN and the common corpus only.
No model calls, scores, optimization, sample selection, text export, split,
or evaluation inputs. This cannot launch training, alter the L2.88 gate
or prove transfer. [The paper](https://arxiv.org/pdf/2304.03679#page=4)
describes passage clustering; distinct IDs do not certify distinct sites,
products or statistically independent samples.

## Question and estimand

Before considering a new support objective, test whether a fixed TRAIN
query could have one or two disjoint fine comparisons plus a third
untouched comparison, or even four plus one. A repeated positive anchor
and many negatives is a different learning problem. The grid counts
opportunities, not repeated samples or actual gains.

- Authenticate all 258,042 topics, 1,613,421 judgments, 1,554,600
  judged passages and 2,303,643 corpus IDs against t3002/i3002/f3001.
  Reuse the complete i3002 exact, full and prefix passage edges, including
  unjudged bridges. Do not union documents via a query in the **inner**
  partition. Cross-check the passage-only closure independently. Keep
  the complete f3001 query grouping **outside**; no group may be split.
- Compare raw IDs and document-only components. Within a topic discard
  every component judged at more than one grade (including grade 1);
  count a remaining component once. Never infer a negative from a
  missing judgment. Use 3>2 (primary), {2,3}>0, 3>0, and 3>2>0
  (same high, middle and low roles in each triple). Grade 1 is neither
  high nor low. Retain all topics, including zeros. The thresholds
  1/2/3/4/5 apply to the count of complete panels, not individual pairs.
- For counts h of highs and l of lows, raw pair opportunities h*l,
  distinct opponents with one fixed high 1[h>0]*l, disjoint pairs
  min(h,l). For triples use the product and the analogous minima, with
  both non-anchor roles distinct across panels. Check on small cases by
  explicit packing. Also report one fixed lower (swap roles for pairs).
  Verify that capacities cannot increase after deduplication.
- Report qualifying topics, full f3001 groups touched, largest group
  contribution, and qualifying topics that are the only TRAIN query
  in their entire group. Compute the latter against **all** topics,
  not just eligible ones. Count group coverage once per threshold,
  never per panel. Compare the same anchors to all-disjoint contexts.

## What is identifiable

The f3001 component table includes query and document links and cannot
be inverted to infer student-only document equivalence. Instead use its
verified raw-text student duplicate excess of 2,424. A spanning forest
of equal token inputs has that many edges, all internal to f3001 roots.
Allow every such edge to spoil one entire eligible root. Report
max(0, groups - 2424) and max(0, sole topics - 2424) as worst-case
floors, not observed counts. They are for the student's raw-text token
view, not the 768-character control, arbitrary embedding collisions,
missing source metadata, or an independent test set. No re-tokenization.
A sharper bound is not required to reject or support the pilot.

Use 512 sole roots after that deduction as a minimum **feasibility**
floor, not a power calculation or success criterion for ranking. Three
disjoint fine panels must clear the floor before proposing a 1 vs 2
comparison with a separate opponent pair. Five must clear it before
including 4 on a matched cohort; do not compare differently selected
queries. If the unadjusted count is below the target say insufficient;
if only the lower bound falls short say unresolved. Report all views;
never silently substitute coarse or same-anchor comparisons for fine.
The product-family and independent efficacy gates remain separate.

## Execution

First small counterexamples and exhaustive small packings, then deterministic
32/256/4096 TRAIN prefix checks and complete collection with all published
denominators. No fitting. Require upstream pins, labels, query and corpus
orders, binary hashes, memberships, atomic exclusive receipt directory
and readback. Only aggregate evidence may leave Rio. One idle Rio CPU,
nice 15, CUDA hidden, offline, supply.lock, no GPU lock changes, guard
the existing producer and waiter. Require 16 GiB available RAM and disk
before starting, <= 6 GiB peak RSS, 240 CPU seconds and 360 wall seconds.
Do not alter sealed results, producers, h3001/f3001 packages or locks.
Preserve failures; do not rerun a successful census to choose thresholds.
