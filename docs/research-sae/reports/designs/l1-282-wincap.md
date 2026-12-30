# L1.282: learn the center of a primary-win region

Both L1.281 sphere batches met the supply threshold. Do not mine
a winning coefficient with V or use the best scores on both sites.
Use TRAIN only. Pilot the first 32 episodes, 32 ordinary lists and
16 axes per bank, then 314 ES and 404 JP episodes, 2,048 lists/site
and both 512-axis banks. The two Monte Carlo batches are not new
validation data. Both markets are development markets.

For each source take only its six-dimensional sphere axes and
ternary main comparisons from L1.281. Ignore private votes, plane
and normal. A sign qualifies for training if W and P both beat
the native query and both strictly beat the reflected sign.
This threshold does not depend on the two trained heads. Average
all qualifying signed directions with equal weight and normalize
to unit length. It minimizes summed squared chord distances to
these points among unit vectors. Do not snap to a sample. A
vanishing sum (norm <= 1e-10) uses raw and fails. Track count,
mean length and cosine between independent bank fits. Require
both banks active and cosine >= 0.8. No threshold adaptation.

Compare a linear spherical moment with weights W+P (both signs),
one whole-episode target permutation (seed 128201 + site offset,
recompute native wins as well as spherical wins), and both L1.276
single-task policies. Keep the existing meanings of fields joint
(primary), average (linear), shuffle, duals (reversal), bands
(ordinary), plus base, raw, reflected raw, mirror and fair.
Both sites fit before scoring. Record the private votes only for
evaluation. No post-selection from the observed ordinary lists.
Use the same Q64, FP16, per-slot cap and matched movement budget
and the L1.276 ranking, retention and resampling screens on the
opposite site in both directions. Verify both prior single-task
policies reproduce their full allocations and hybrid results.

If the primary fails even locally, check whether taking a mean
leaves the winning region. If stable and locally successful but
not portable, distinguish common angular opportunity from a
transferable preference before spending more labels. No US FIT,
L1.22, reranker, new deployment or model release in this round.
