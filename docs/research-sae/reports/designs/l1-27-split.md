# L1.27b: learn a binary partition of a shared collision

Precondition: L1.27a with four training components had 8,961
individually recoverable errors. A different mapping per example is
not a solution. Fit a single rule per eligible atom and fold using
training rectangles only. L1.26 is a witness, not an input to serving.

Use historical FIT. Fixed five blocks, block 1 first. For each atom
shared on all corners of rectangles in >=4 training components, build
a cross moment of query differences times product differences. Give
training components equal weight within an atom. Each side's only
features are its frozen sparse code projected through the existing
unit encoder directions and a fixed Gaussian sketch (64 dimensions);
normalize each feature row. No pair feature or joint inference.
Use the leading left and right singular directions as two classifiers,
split at their median on distinct training endpoints carrying that
atom in the training rectangles. Do not fit thresholds to held rates.

Primary: orient by the sign of the teacher's difference of differences,
not by raw logit amplitudes. This is a feasibility study of transfer
even if the teacher fails the standalone promotion gate. Also use
human orientation and shuffled signs per distinct unordered query
dyad; include random independent balanced-on-train projections.
Report frozen and controls, split rates, errors removed vs introduced,
and alignment on eligible held rectangles. Diagnose generalization vs
fit. No selecting which atoms to route using held examples. No mass
retuning. Child 0 retains the original ID, child 1 gets a new ID,
one child per side per occurrence; verify identical Q/D nonzeros
and scores by sparse replay. A larger vocabulary, routing compute
and model storage are extra costs, so this is not an equal-cost
production claim.

Report dual and ordinary preference paired changes under component,
cluster and pooled weighting, excluding largest cluster too. No new
verification panels unless both dual lower bounds >0, positive outside
and pooled, ordinary retention (both lower bounds and pooled >=
-0.50pp), and advantage against both matched negative controls. Report
all methods, not just the best. No online reranker.
