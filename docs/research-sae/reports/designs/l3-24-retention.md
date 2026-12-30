# L3.24: same recall, same useful documents?

2026-12-29 UTC, before implementation. [L3.23](../l3-23-priority.zh.md)
has only aggregate topic outcomes; no new analysis of its queries.
[L3.4e](l3-4-trace.md) splits rank change by competitor type but not
useful identity across a tie. [L3.0](../l3-0-admission.zh.md) partitioned
historical gains by source rank, not by the joint law of two cutoffs.
Add an optional offline diagnostic using only the authenticated
[ledger](l3-4-ledgers.md). Do not change the producer, reference reader,
panels, protected supports, student, scoring, original 25 contrasts,
47 systems or [screen](l3-4-paired.md). No access to real evaluation
rows or permission to run on T2 here.

## Hypothesis and estimands

Even perfect agreement of per-document expected top-100 membership
can require some expected turnover when tie sizes differ. Each method
must retain its original **uniform marginal permutation of each tie**;
make no independence assumption across the two methods. Find sharp
bounds on expected same-position overlap among judged grades 2 and 3
divided by all such positions. Count duplicate document codes by ordinal.
Zero useful denominator means zero throughout. Sparse zeros are absent;
every signed position is eligible, including negative scores. Censored
unjudged counts in the trace suffice since they imply zero membership.

Only one tie per arm can straddle 100. For h useful documents partial
in both arms, each arm's count from this subset is hypergeometric.
Conditional on counts x and y, overlap lies between max(0,x+y-h)
and min(x,y). Try opposite and aligned quantiles for the count pair and
opposite and aligned ends of the same random permutation for this
subset. Prove attainability with correct marginal permutations, check
exhaustively and compare with looser per-document bounds. Motivation:
[McSherry and Najork](https://marc.najork.org/papers/ecir2008.pdf)
average ties within a ranking; [Puccetti and Wang, sections 2 and 3](https://sas.uwaterloo.ca/~wang/papers/2015Puccetti-Wang-STS.pdf)
discuss bivariate extremal dependence. Neither is evidence of a model gain.

For each topic and contrast report the endpoints, shared useful credit,
new and lost useful credit, and the smaller of the two expected totals
minus shared credit. This last amount cancels from the net difference;
it is not the expected minimum per realized permutation. Distinguish
unchanged recall with guaranteed cancellation from possible cancellation.
Use exact rational equality before averaging. Separately partition the
**positive and negative** changes in per-position graded nDCG@10 by
the lower-credit side's top-100 state (absent, below, partially admitted,
fully admitted). Include grade 1 for nDCG only. Do not claim a recovered
positive if the result only moves up inside the original top 100.

Always measure new minus old: SAE to frozen hybrid; signed WeMM to
WeMM+BM25; protected blind to protected both; frozen to protected both;
protected both to WeMM; frozen to WeMM. Compute nonlinear quantities per
seed then average within topic, not across unrelated seeds or averaged
scores. Conditional topic changes use the original 4,096 grouped draws,
full depth, general and without its largest group (sensitivity only).
Report means and individual percentile intervals of bounds, not a
joint confidence region; the pairwise couplings need not agree across
all arms. Original checks and ticket binding must precede any output.
No training, model choice, multiplicity claim or promotion rule here.

## Rejection tests

Use synthetic inputs only, one local numerical thread and process.
Independently enumerate tiny subset assignments and solve the extremal
coupling by finite transport; compare all possible nonempty common
subset sizes through tie widths five, and test one very large tie.
Check identical, disjoint, absent, grade-1, missing-useful, censored and
fractional cases, unjudged competitors, reversed ordinals, support and
metric defects, opposing seeds, unchanged expected recall, negative
signed scores and equal totals that hide complete replacement. Exercise
the 47-way serialized chain on generated full role counts including
the 233-topic group, verify original screen parity, bootstrap binding
and role isolation. No tables on disk. Limit the full rehearsal to
180 seconds and 3 GiB RSS. Stop on mismatches; preserve failures.
Even exact success only establishes what future authorized records
can identify. No masked-label or historical FIT lookups, no new Rio work.
