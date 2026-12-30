# L1.232: do the specific human corrections transfer?

L1.231 leaves most repairs reachable with covered output columns.
Test actual signed information, not another coverage metric. Replay
the frozen dual operator, query mean and increment lists of L1.229.
Do not train, sweep, select a control, or access other panels. All
episodes in both directions are previously used TRAIN only.

Orient the shared product contrast by the first source query. Human
is the actual label. Native is the orientation maximizing the sum of
the two frozen semantic margins with opposite desired winners, using
original document order at an exact tie. Keep the *same* selected
opposing episodes even for native: this removes label direction only,
not prior selection, inherited movement budgets or model pretraining.

Stratify by whether the original query winners strictly disagree and
by within-class quartile of the absolute difference of the two raw
document gaps, breaking rank ties by the fixed source order. Randomly
permute the human-vs-native correction flag within each stratum 127
times with a fixed seed. Every draw keeps the number of corrections
inside every stratum and reverses both sides together. Apply the
corresponding signs to the frozen output differences only. Since
the regularized dual inverse is label-independent this is equivalent
to the relevant counterfactual solution. No new features.

Compute every single-query assignment at original precision and cost
and all actual joint wins W, W minus joint losses P, and private
comparisons. Reproduce L1.229 primary priorities and steps exactly.
Run all 129 variants first for 32 destination episodes with the full
source operator, then require exact prefix agreement and regenerate
all totals from stored individual signed margins. Report native,
human, placebo mean and discrete 95th percentile (121st of 127) and
inclusive tails, not population p-values. Require both W and P
strictly over native and their respective 95th percentiles, and
private correct at least native on each market. Passing is evidence
for further study, not independent validation or a student promotion.

If transfer fails, separate insufficient within-market convergence
from cross-market failure by testing the representation on unexposed
TRAIN families of the same locale. Never repurpose a re-split as
confirmation, nor transfer a market-specific choice to US FIT.
