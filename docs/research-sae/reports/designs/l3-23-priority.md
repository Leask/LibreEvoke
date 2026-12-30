# L3.23: can a query tell us whether BM25 is worth its postings?

2026-12-29 UTC. Lock before reading the two archived per-topic tables.
This is retrospective FIT analysis; the domain averages are known.
No new search, learning, tuning or selection of an operating point.

## Why not just learn another ratio?

[PolQA](../l3-22-polqa.zh.md) gave opposite signs for within-source
pair ordering and known R@100. That does not tell us whether a query
switch could help. [L2.72](../l2-72-window.zh.md) rejected the interval
learner on D96. Do not refit it. [Bengali](../l2-88c-results.zh.md)
also warns against extrapolating from the student to the teacher.
Use two full **D192** arms, no clipping, no new ratio. Determine whether
there is a ranking of requests by *incremental* value rather than a good
choice of a global intercept or a lucky lexically cheap subset.

Use only the already exposed [w7204 receipt](../l2-72c-transfer.json),
SHA-256 c25fda671da44d9becd48401f4cb7eca27ec0a6214a0d29c5aa08f1a1942ab4d, and its two
digest-pinned tables, Antique and FiQA. Read-only serial byte transfer
into local memory. No extra Rio workers. Validate the original receipt
and done marker first. Exclude all other studies, 531 topics, T2, PolQA
rows and every sealed split. Use the [original definitions](l2-72-window.md)
and [original mixed score stream](../../../../scripts/l2_window_eval.py).
Verify both complete column means, visits and multiplicities against
the published evidence; check the original group counts, frozen actions
and the lexical + semantic visit identity per topic. A zero lexical cost
must have zero endpoint change and still counts in topic averages.
Do not use test outcomes to filter questions or fit a threshold.

## Predeclared descriptive experiment

Per request retain the two observed endpoints **Full minus Semantic**
for nDCG@10 and R@100. Tabulate all nine gain / tie / loss cells with
1e-9 tolerance on each axis, their signed contributions and absolute
upside, so that opposing effects do not cancel. This measures question
outcomes, not the identity of a rescued document. Derive an unattainable
binary oracle: the better nDCG per request, defaulting to Full for exact
ties. Separately switch from Full to Semantic only on joint weak dominance
(no decrease in either and one strict improvement). These are hindsight
controls for these two actions only; never infer ability to generalize.

A single score to test: negative column 10 (zero-based) of the frozen
[feature table](../../../../scripts/l2_window.py), the lexical query's
mean log((N+1)/(DF+1)) weighted by its original positive coefficients,
zero for empty. Higher specificity first, **not** a prediction trained
on either table. Lexical DF is unaffected by D96. Contrast routing by
lower lexical cost first, a constant/random rate, and the original
out-of-source D96 Window and Shuffle actions in descending numeric order.
The last two check whether *ordering*, not the original discrete D96
operating point, carried over to D192. They use D96-derived statistics;
do not call them D192-native predictors. No grid, fitted policy, new
negative label, multiple live retrievals, calibration or contribution
to the pending [47-way analysis](l3-4-paired.md).

Use a Qini-style area (see [Sverdrup et al.](https://arxiv.org/pdf/2306.11979)
and [Yadlowsky et al.](https://arxiv.org/abs/2111.07966)). Here both
outcomes are observed. No causal identification or treatment inference.
For cost c_i = 1 (topic) or lexical visits (work), let B be total cost,
A_i the cost strictly ahead and T_i the entire tied cost including self.
A request receives the same fractional switch probability as its entire
tie as budget sweeps [0,1]. Integrating the gain relative to switching
every request with equal probability at that budget gives

    area = mean_i (delta_i * (0.5 - (A_i + T_i/2)/B)).

This follows by integrating a linear ramp across each tied range.
Zero cost changes contribute zero on the work axis. Uniform probabilities
match **expected** work, not realized p95. Also evaluate at half of
lexical spend, using the same ramp. Always include the semantic visits.
For each metric and axis separately, sorting by observed delta/cost is
an upper bound at exact fractional spend by an exchange argument.
These optimizing orders can conflict. Never combine them into one model.

## Gate and checks

Primary: specificity's work-area nDCG gain relative to uniform, and
its paired excess over cheap-first. Require positive means in both domains
and positive equal-domain 95% lower endpoints for both. Also require
positive topic-area nDCG in each and equal-domain work-area R@100
lower endpoint >= -0.002 relative to uniform. All conditions required
even to motivate another specificity study. Otherwise retire this signal
as a stand-alone router, no reversal, cutoff or new score on these rows.
Historical heads, half spend, oracle and cell summaries are diagnostic
only. No outcome changes the actual L3.4 decision rule.

Use 4096 paired percentile resamples with replacement over sorted component
IDs per domain, PCG64 int32 draws, seeds 32301 (Antique) and 32302 (FiQA).
Recompute weighted ranks, ties and cost denominator on every draw, average
all sampled **questions** per domain, then average domains equally.
Report conditional intervals, not independent confirmation. Validate
against a separate brute-force trapezoid integral and explicit root expansion,
including nonuniform costs, unequal groups, giant ties, zero cost, all
constant, reversed and scrambled rows. Check the first 32 and 256 before
all rows and compare a separate full-table direct integral. One local
numerical thread, no GPU, 180 seconds and 2 GiB per analysis run. Stop
on inconsistencies, preserve failures. No private data in outputs.
