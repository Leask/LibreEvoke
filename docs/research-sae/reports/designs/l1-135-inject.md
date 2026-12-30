# L1.135: does new supervision change the transferable document grid?

Return to L1.124 in every respect except supplementary supervision.
Use only the L1.134 assigned development banks. Never evaluate on them.
Neither bank may be chosen after the fact. No new ranking judgments,
reweighting or representation changes from the held folds.

Freeze historical trained lexical roles and context per fold and full
internal reference for every arm. Externally construct ordinary pair
features for the same grid. Use the L1.22 scalar and fold lexical
roles with BM25 statistics from the whole corresponding training bank,
not FIT targets; document DF and relative SAE strength are computed
in the same internal training reference for all. This does not control
for lexical IDF shift or the different sampling scheme in the new pool.

Per external bank take the first 256 eligible questions, k disjoint
strict comparisons each (k = L1.134 rule). Pick a seeded random
feasible matching without replacement, not by model performance.
Compare each source against balanced random signs on identical pairs
and an equal-query budget of additional *weight* on existing ordinary
training comparisons. The latter is a recycling control, not an
independent source. For each fold check availability, never sample
a held row. Group each supplementary query as one new component;
each old component retains its old total unit weight. Include a
separate baseline with no supplement. Match added counts and
degrees of freedom, log actual dose by fold and support checks.

Train exactly nine gains and one nuisance scalar with L1.66 ordinary
logistic. FP16 replay with L1.124 document construction. Reproduce all
four historical baselines on every fold. Require each new source
to beat those baselines, recycled controls and its own placebo strictly
on W and P in all three resolutions and both all/nonzero scopes.
Require no decline vs L1.50 ordinary and same-direction wins.
Pilot old fold 1, not a second test. No online training or reranking.
Use the locked k=2 and seeds derived from 113501.
No lighter gate, no search over dose or random seeds. A positive result
would still require a cost check and independent replication.
