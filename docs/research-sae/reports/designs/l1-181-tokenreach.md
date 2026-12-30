# L1.181: which protected repairs can a token score ever nominate?

Historical FIT only, pilot excluding fold 0, then all five TRAIN complements.
L1.173 and L1.180 assign the same sign-specific utility to every posting
peaked at the same document token and multiply by stored mass. A positive
nomination must be the largest eligible mass within its token, with first
slot breaking ties. This is only a necessary restriction. Model weights,
token selection, item choice and signs remain privileged in the bound.

Rebuild L1.170 fixed 25% half-slack proposals and require exact original
packing and ranks. Count eligible rectangles before conflict resolution
(isolated reach) and replay deterministic compatible packing after filtering:
all, mapped, first maximum per token, and within-token maximum of stored
mass times mean TRAIN query activation (a label-free alternative among
positive masses, including deterministic ties). Report mapped rank <=2 as
a capacity diagnostic only. Do not compare greedy numbers as optima.
Check zero lost originally correct sides for every restricted replay.

If first maxima retain less than half the mapped isolated repairs in all
five complements, treat the restriction as material. If top two then recover
at least half the omitted mapped repairs in all complements, prioritize
learning a within-token comparison; otherwise test a distinct posting
representation. If mapping loses a majority on all folds, first handle
missing tokens. With mixed evidence do not infer a universal bottleneck.

On held items independently reconstruct L1.180 saved actions (including
L1.173), verify they respect the token maximum, and replay archived scores.
Separate actual item edits from changes visible to judged queries, gross
opposing gain and loss. No held score selects a training action. No fresh data.
