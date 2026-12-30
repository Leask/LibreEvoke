# L1.229: a source contrast map for query slot assignment

L1.228 opened only a slot selection test. No oracle actions, destination
labels or documents enter training or encoding. Keep the L1.226b
per-query step multiset or its negative (including zeros), re-encoded
from the frozen source field; match it exactly. This is a mechanistic
fit on old TRAIN episodes, not a production assignment algorithm.

For each source episode, L2-normalize both sparse Q64 vectors, subtract
the second from the first and normalize the difference X. Let Y be the
unit sparse difference of the two actual shared documents, oriented by
the first query's preference. A zero contrast stays zero. Minimize
||X B - Y||_F^2 + ||B||_F^2 with unit regularization because every
nonzero X row has norm one. Use the dual B = X' (X X' + I)^(-1) Y.
Use a single query's normalized code minus the source query mean as
input. Predict the signed preference difference at its own 64 slots,
not a score for any document. Set priorities on a 2^-32 grid. Assign
the fixed increments to maximize predicted margin gain, allowing
either global sign and respecting capacity. Prefer original sign at
equal utility. Use the same solver for all learned/control priorities.

Controls: fit independent diagonal ridge coefficients, uncentered
input, balanced source episode label flips, target rows of the training
matrix Y permuted among source episodes, original query weight,
and primary priorities restricted to the original nonzero locations.
Also compare the physical reverse, unmodified L1.226b actions, no
movement and all previous references in L1.226b. One fixed seed per
permutation. Check source pair exchange symmetry, one-query replay,
objective improvement, exact matching cost and unchanged Q64/FP16.
Report changes to nonzero locations and the original W/P and private
comparisons. Require strict W and P gain over every distinct control
and no private loss vs no movement on each destination. No score
averaging, best-control selection or parameter sweep.

First fit the map on 32 source episodes and score the first 32 opposite
episodes, with the already locked full source field as budget provider.
Require deterministic pilot replay. Then fit and score the two full
transfers. No extra labels, confirmation or replication access. A pass
would still require US FIT hybrid, retention and runtime cost checks.
