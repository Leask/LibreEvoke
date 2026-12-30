# L1.83: is the missing teacher signal between intents?

The full-slate soft loss in L1.80 supervises a product pair once per
query. A lower average loss need not mean the student distinguished
two intents. Replay the fixed L1.82 primary, its unaugmented student
and the L1.82 permuted-basis control. No new weights or objective fit.

1. Build potential training rectangles on each original training fold,
without looking at signs or consuming new judgments. Canonicalize every
L1.80 eligible product pair by item ID. Within each existing component,
join two distinct queries on that same pair (all unordered pairs). Check
uniqueness, disjoint folds, and family exclusion. Count distinct queries,
components, dyads and rectangles, plus coverage of existing strict
reversal keys. Report concentration. Do not label a rectangle from its
membership; the historical catalog is already preference-selected.
2. On held products score all eligible rectangles and separately the
original strict reversal and same-winner panels. With common product
order and query margins x,y, conditional on opposite choices the log
odds of which query prefers item one is x-y, under independent Bernoulli
choices. Conditional on agreement the log odds of both preferring item
one is x+y. Decompose joint KL exactly into agreement-event,
opposite-conditional and same-conditional terms. Sum to the original
two marginal KLs. Also report unweighted conditional divergences,
human successes and directional net. Do not infer independence of
the human judgments from this probabilistic accounting. Use the scalar
calibration from L1.81, not a new one fitted on evaluation data.
3. Relative to L1.50 and unaugmented students, locate any advantage
in the two directions on strict reversals. Block 1 then five original
folds. Require replayed wins and exact KL accounting. With few eligible
training components, don't fit a new objective; if conditional transfer
is missing despite coverage, test explicit cross-intent supervision.
If conditional KL improves but human net does not, measure the conflict
between the teacher and actual preferences before adopting any new loss.
Historical FIT only. No held teacher or peer in any deployed score.
