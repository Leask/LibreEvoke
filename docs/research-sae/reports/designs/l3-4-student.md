# L3.4r: close the student side of the fixed readout

2026-12-29 UTC. Before the integration rehearsal. The [reader](l3-4-readout.md),
[calibration](l3-4-paired.md) and [teacher](l3-4-capture.md) are unchanged.
No dispatch, role projection, grading, new supervised examples, parameter update
or access to real query/document data. Do not change frozen files.

Test whether the existing student predictor can supply both ledger inputs
without rerunning FIT or opening either development cohort in an encoder
process that also has labels. Use the caller's separately accepted calibration
and per-role projections. Reject FIT and missing approval before invoking the
reader. Use the original raw ICU query probe, not the parser or document TF.
Use mSlideOn's L3.1 query role and eight-row schedule, no length sort.
Retain the original **pre-token-mask** first maximum and dictionary vector;
this is a context choice, not a claim about which position emitted the posting.
Do not change it at inference for heads trained under the original definition.

Persist only one batch-framed numerical payload per role plus a fixed-size
private receipt. Bind the actual predictor input token bytes to its outputs
before placement. Recreate token IDs, terms and the frozen readout independently
on CPU; do not rerun the model. Use the exact L3.4q teacher output verifier,
L3.4i binding and original tc3101 bank. Training matrices are not query data.
Do not load any earlier private training inputs, labels or features.

Rehearse on the existing generated depth/general fixtures only. Require
157 / 256 calls, tails 1 / 8, byte agreement for every returned student
array, equal terms and exactly the pre-existing ledger identities. Corrupt
input order, move output before pinning, alter calibration or upstream evidence,
and truncate the final row. Each must fail. Compare all 45 sparse columns and
the two signed systems against the existing independent fixture path. Include
a run with the archived 42 TRAIN matrices transferred into Ann memory from
tc3101 only, subject to the existing receipt and exit pins; no model selection.
Use one numerical thread. Stop on mismatches or >3 GiB RSS or >120 s per local
rehearsal. These tests are not a real student forward, independent L2 singleton
equivalence test, teacher timing, rank improvement or release authorization.
A true run requires separate terminal evidence, a reviewed package, budgets
and single-writer supervision as in the parent designs.
