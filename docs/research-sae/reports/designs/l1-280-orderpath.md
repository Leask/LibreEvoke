# L1.280: exact order frontier on the source reversal panel

L1.279 did not support further changes of weights without testing
whether a single global mix can actually change ranks. Freeze
L1.276's two independent optima, A = bands (ordinary lists) and
B = duals (paired opposing preferences). Use only L1.211 TRAIN
on each corresponding source. No fit, target search, US FIT,
L1.22, deployment, reranker or model selection. Replay the first
32 episodes before all 314 ES / 404 JP.

For each atom independently bin the endpoint scores as in L1.276.
Consider the entire line (1-t)A + tB for 0 <= t <= 1. No second
rounding inside the segment; sorting these rational priorities
defines the diagnostic family. The endpoint actions must match
exactly. Use the same positive FP16 support, grid, capacity and
mass. Ascending atom ID breaks ties. If all priorities coincide
at a point fall back to native weight and ID.

Every change of order is at an endpoint or pairwise crossing.
Use integer comparisons at each rational event and for its
right limit (tie by B, then ID). Check integer ranges. Merge
all questions' changes in exact order with events at the same
time applied simultaneously. Keep strict dual win W, net W
minus dual loss P and private count V. Compute both common-t
frontiers and the separate per-episode maxima of each metric;
the latter are privileged and generally incompatible.

Record whether one t gives W and P strictly above unchanged,
both with and without V >= max(unchanged, raw). A stricter
necessary check also requires W and P above both endpoints.
Report isolated ties separately from open-region feasibility.
If both sources admit a positive-width region satisfying the
strict check, replay ordinary full lists in those regions next.
Otherwise retire this segment as a source of shared weights
without opening more data. This is a necessary source screen,
not proof about all directions, nonlinear policies, another
rounding convention, unseen families or retrieval performance.
