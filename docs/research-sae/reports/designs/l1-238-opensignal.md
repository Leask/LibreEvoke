# L1.238: does one query carry evidence across product comparisons?

Use only L1.211 TRAIN codes. Recompute each query's movement from its
own unmodified strengths (L1.233 raw). Never feed cross-trained
movements back into a source bank. L1.237 raw results are a check only.
Use both private judgments as evidence, the shared pair as a diagnostic
target. Each episode has two queries, two shared and eight distinct
private proxy families. No new split, no fitting and no locked panels.

For each of three comparisons compute the best local signed increment
L under both signs of this movement by assignment. For each currently
idle atom j, permit it as the only new position; let G+ and G- be
the best improvement over L, floored at zero, for strictly positive
and strictly negative entry. Optimize all other occupied slots. Define
U=max(G+,G-), D=G+ minus G-. Flipping a judgment leaves U unchanged
and reverses D. Normalize both by the comparison's peak U (zero on
flat comparisons). Count nonflat support, including disjoint episodes.
Track originally incorrect strict sides which only an opening can make
strictly correct, and correct sides which only an opening can drive to
zero or worse. Those bounds use oracle inner assignment, not a student.

For each query choose a position maximizing the average private U;
average ties and abstain with zero contribution if both supply none.
Read normalized shared U there, and subtract its exact conditional
expectation for uniform choice among eligible positions fitting the
same number of nonzero increments. Such slots fit identical multisets
of absolute sizes. Separately measure signed agreement at the chosen
slot: sign(sum of normalized private D) times normalized shared D.
Compare against zero (symmetric coin) and sign(sum of D oriented by
the raw private winners instead of the grades), abstaining at ties.
Report selection accuracy even on original shared mistakes. A shared
margin tie is neither a mistake nor correct. Give every query equal
weight, averaging the two sides within an episode before resampling.

Preflight 32 episodes per market, check exact prefix on all arrays.
Require at least 64 distinct disjoint episodes with nonflat private
and shared signals on the same query per market. For position require
positive lower 5th percentile for the paired capacity-adjusted statistic
across 2,000 fixed-seed episode bootstraps in each market and positive
conditional mean on shared mistakes. For the signed recommendation
also require positive lower bounds vs coin and native, plus positive
signed mean on shared mistakes. These are descriptive TRAIN gates.
If only location passes, pursue location supervision separately from
direction. If neither passes, test whether the competitive evidence
itself must change before more training. Never use this evidence as
a claim of held-out ranking quality.
