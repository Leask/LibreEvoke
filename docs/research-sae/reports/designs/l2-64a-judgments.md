# L2.64a: a source of explicit decisions, not inferred negatives

[Contract](l2-series.md) · [Last screen](../l2-63-veto.zh.md)

New source for research only: [Hashemi et al., ANTIQUE](https://arxiv.org/abs/1905.08957).
Use the [UMass CIIR training files and shared candidate corpus](https://ciir.cs.umass.edu/downloads/Antique/readme.txt)
only. No official test queries or judgments, no archive bundles, no downstream
release of data or weights. Verify published byte lengths and checksums against
[ir_datasets](https://github.com/allenai/ir_datasets/blob/master/ir_datasets/etc/downloads.json),
then pin SHA-256. Store only hashes and aggregate results in Ann.

This is a new mechanism screen, not an independent test of pretraining.
Unlike L2.63 there are explicit lower grades within the original question.
We distinguish Q0, E0 and U0 origins and keep all in evaluation. No answer ID,
author choice, order, origin flag or thread membership goes into the model.
Only judged pairs can contribute training preferences. Grade less one for graded
nDCG (linear gains), grades >= 3 for recall. Unjudged answers receive zero
evaluation credit, not negative training labels. Report judgment coverage.

Lock one split by the SHA-256 of '26401/' and NFKC/casefold/whitespace
normalized question, sorted ascending, at the normalized text group level.
First 60% (floor) fit, next 20% (floor at 80%) mechanism readout, remainder
unused. Entire question groups stay together. Preserve all judged edges of
non-fit questions; use identities, not grades, to purge fit edges sharing
an origin question (prefix of document ID), document ID or normalized
answer with either other partition. Also exclude answers originating with
a non-fit question even if not judged there. Do not remove any documents
from the retrieval corpus. This is a supervised split, not a topic split.

Count on fit only: labels by provenance, questions with a >=3 and <=2 pair,
questions with same-origin high and low judgments, and strict preferences.
Require >=512 questions with high/low, >=256 with same-origin high/low,
>=384 readout groups. Halt this direction on failure, no changing the split.
No metrics by model before the subsequent lock. No new readout scoring before
all systems, controls and advancement rules are frozen.
