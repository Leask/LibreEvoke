# L1.308: check signed repeatability before capacity

Freeze L1.301 residuals and L1.307 query designs. Replay the first
32 then all 2048 original TRAIN lists per site. Do not recalibrate
on pilot or reselect. Use only queries with nonzero residual on both
original alternating product halves. Both sets have been seen and
this test is privileged. No L1.298 suffix, US FIT, or L1.22.

Normalize each half's 64-dimensional signed direction by its own
original norm. Compare the dot product between halves after projection
onto X, T, conjugated sham, all directions, and outside X and T.
No renormalization after projection. A rank-seven isotropic subspace
in the 56-dimensional centered complement of X would get 1/8 of
the outside-X product in expectation. Compare T to this and to sham.

Also allow each query its own coefficients via orthogonal projection
of the originating teacher only. Measure ordinary strict pair and
nDCG@10 changes on the opposite product half, both directions and
four BM25 settings equally, undefined deltas zero. Compare X+T to
X, X+sham, X-T, full R and no action. Use L1.301 teacher grid,
including its priority quantization, verify full R ranking.

Require positive paired 95% percentile lower bounds on T agreement
and both its excesses; require positive lower bounds on X+T minus X
and X+sham for both metrics and positive mean improvement over X-T
in both sites. Resample whole eligible queries 4096 times. If any
test fails, do not expand the graph encoder. If the repeatable
component outside X,T is positive in both markets, direct further
work toward external evidence for the missing direction rather than
more graph depth. No product or deployment change.
