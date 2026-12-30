# L3.11: what does the spectral ceiling constrain in the 42 existing heads?

2026-12-29 UTC. Descriptive TRAIN parameter audit, fixed before loading
any matrix here. [Original design](l3-1-first-fit.md) ·
[Prior fit](../l3-1-first.zh.md) · [Error bounds](../l3-10-repair.zh.md).
We already know all leading singular values reach 0.25 and the fit
differences are small. The outcome gate and 47-arm readout are unchanged.
This cannot qualify, select, retrain or resize a student.

## Material and invariants

Use only the original tc3101 receipt and its 42 finite 128 x 128 FP64
matrices, all three original orders, seven arms and both protections.
No texts, labels, features, traces, reserved data or scores. Read-only
bounded transport from known Rio paths, no remote computation beyond
reading and hashing, no files persisted from the stream. Verify raw
receipt and related terminal evidence, all original hashes and matrix
identities. Ann CPU one numerical thread. Re-run independently and
require identical summary. Reject changed input bytes and compare
synthetic exact constructions, including a common component which
misleads whole-head cosine. Check squared singular mass against direct
Frobenius mass within 1e-10 relative or 1e-12 absolute.

## Tests of mechanism, not significance

1. For each head count singular values within 1e-10 of 0.25; report
   stable rank, capped squared energy share and rank needed for 90%
   energy. A leading singular value at the cap does not imply saturation
   of most directions. Report whether at least half the directions or
   at least half the mass is capped in *all* 42. Final clipping is not
   an estimate of trajectories, gradient pressure or utility.
2. Compute same-seed contrasts against blind for all other arms. Report
   the three between-seed Frobenius cosines, average contrast norm
   relative to blind and coherence ||mean D||^2 / mean ||D||^2.
   Primary: both minus blind relative to noise minus blind. Call the
   true contrast consistently more reproducible only if all three paired
   cosine margins are positive in both protection settings. The noise
   signs are fixed across shuffles; alignment alone is not label learning.
3. Test linear superposition: A = (first - blind) + (second - blind).
   Report cosine with D = both - blind and ||D-A|| / ||D||. Call
   additive only if every seed in both settings has residual <= 0.25.
   Include both vs matched and the same-seed guard on/off difference
   relative to ||D||. Do not infer an interaction in the loss from
   non-additive parameters after Adam and spectral projection.
4. Treat angles of zero vectors as undefined, not zero. No pooling
   shuffles as independent training populations. No tuning, inference
   on examples, or alternative primary contrast after seeing results.
   The head geometry is not the input-weighted map or a test of transfer.
