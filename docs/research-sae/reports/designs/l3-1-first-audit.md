# L3.1c: after-fit audit of attainable margins

After tc3101 exit, before examining any per-pair result. The protected
both-minus-blind fit difference is small (1.33 of 1,024 weighted pairs
per seed). This is an **exploratory** audit, not a hypothesis test.
No dev read, additional model, update or tuning.

Independently reconstruct the frozen and all 42 saved scores in NumPy
from retained IDs, directions and atom-token states. Verify lexical
scale, relative displacement, support, mass, the human ordering loss
and gains/harms for all models, including shuffled controls, without
using the optimization code. Use the two feature blocks only, 256 fit
rows, five explicitly judged passages. Verify the readback against
training receipts, 1e-10 absolute tolerance for float diagnostics,
exact half-win counts. Refuse if the logged tie behaviour differs.

Reuse the [L2.81 support function](../l2-81-bounds.zh.md) once to
interpret the *actual training gradients' outcomes*, not to propose
widening the head again. Restrict to strict initial 3-vs-2 losses.
Let x be the winner's minus loser's document values at the query
keys. With mass w and weighted mean m of x, the maximum increase to
this one margin is 0.25 times the nuclear norm of the sum of outer
products e_i h_i^T weighted by w_i (x_i - m). Compare also independent
0.25 coefficients and arbitrary nonnegative reallocation of the
same total mass. The lexical term stays fixed. Check nesting,
attainment of the spectral bound by an explicit matrix, and all
observed increases against the bound. Separate exact initial ties.
Require an attainable margin >1e-10 in calibrated units to count
as open; give the number within tolerance. These allocations cannot
be independently chosen by a shared learner.

Among open vs other errors, compare protected both vs blind on the
same seed and pair. Report improved, damaged and unchanged margins
(1e-10 tolerance), actual wins, and mean displacement. Also report
how many errors are already correct with only SAE, and only BM25,
without selecting new fusion weights. If most losses are impossible,
distinguish representation and frozen lexical offsets before any
larger fit. If most are possible, focus on why label-specific moves
are small. Neither finding authorizes another Bengali experiment.
Keep the planned primary readout unchanged.

One offline single CPU read on Rio under the shared L2 lock. No CUDA,
no learner, no raw or per-topic exports. 180 seconds, 4 GiB RSS,
16 GiB memory and disk headroom. Verify all input hashes and record
the exact script, versions, receipt hashes and time.
