# L1.21: how many independent product comparisons per query?

Lock before B scoring, following L1.20 (9c5c5c0c). ESCI US small train
FIT only. Same queries, Q64, D384, lexical coefficient, support, dose,
A1 and A2. No new human labels, external teacher, deployment, encoder
updates or held test. The estimator is a local empirical sign policy,
not a learned global reranker. Queries in A1/A2/T may recur in B, but
no product family may cross roles in one fold. Families are proxies.

## Acquisition

Two fresh schedules 12100..07 and 12120..27, 28 folds each, resplits of
the same judgments. Keep A1 when active unless A2 has actual comparisons
but no strict difference between signs. Only then acquire T judgments.
Select pairs without reading preference directions, by positive
|shift|-|gap|. No family may repeat within a query's prefix; 4 pairs
require 8 families. First maximize cardinality capped at four, then
prefer lexicographically larger slack sequences with canonical ID ties.
Use nested prefixes of that matching. Record how often this displaced
the best single pair. Do not claim global independence or maximum total
slack. Store choices and labels for both schedules before B scoring.

Use strict majority of acquired preferences, tie retains A1. The
estimated benefit of reversal is the mean signed win change on T.
Outside each cohort leave A1 unchanged, including no proposal or no
A2 comparison (frozen). Keep all B questions, not just those affected.

## Separate tests

1. Primary: at least two disjoint pairs, compare two against the same
   queries' first pair. Secondary: at least four, compare 1, 2, 4.
   Keep the all-available one-pair cohort separately. Compare a uniform
   choice of 1 and 2 among the same four using exact expectations
   (independent draws per query, shared over that query's appearances).
   For each depth compare with preserving the first label and making
   subsequent labels independent fair signs. Also compare with a
   permutation of the final action among queries of the same cohort,
   first sign, mass and B exposure count. No replacement within a
   stratum. Use only B exposure IDs for these controls.
2. Fixed cost: in each fold spend 4 times min(floor(N1/4),
   floor(N2/2), N4) comparison slots, where Nd is available queries.
   For each depth prioritize one query per linked group before any
   group's second, with seeded random priorities shared between arms.
   Include a flat-order control. Unselected queries keep A1. Count
   unique query/product pairs, queries and linked concentration as
   well as repeated slots. This is a policy comparison, not a pure
   depth effect. Empty-budget folds still contribute their B baseline.
3. Report conditional directional evidence on B, including signed
   support and harm at unanimity versus disagreement. Do not treat
   ties or absence as proof that reversing is harmful.

## Qualification

Use the fixed ordinary eligible sign-sensitive denominator excluding
all dual product pairs. Dual requires two strict correct rankings per
question on all 14,987 questions per repetition. Average repeated
observations within query component, then 4,000 paired percentile
resamples of component means and separately equally weighted linked
means; inspect removal of largest linked group and pooled counts.
Use L1.20's ordinary lower bound above -0.50 pp for both summaries and
pooled point loss at most 0.50 pp vs A1. For each candidate depth in
each batch require positive dual lower bounds, pooled and outside gains
vs A1, prior depth, fair additional labels and the matched control;
require at least 6/8 wins vs prior depth. For fixed cost require the
same preservation and dual superiority over A1 and the one-pair budget.
No claim of transfer on a single schedule, proxies or an exploratory
arm. Even a pass would call for new-data verification.
