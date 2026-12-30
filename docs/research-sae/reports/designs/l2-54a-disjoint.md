# L2.54a: independent components for preserving impact geometry

[Series](l2-series.md) · [Source audit](../l2-51-supply.zh.md) · [Motivation](../l2-53-cross.zh.md)

Before scores. Training research only; not an independent evaluation.
Restore the 12,288 historical NG80 TRAIN queries and NG67 document
identity through the pinned L2.51 code. Verify the complete L2.52 role
allocation before excluding all 1,621 connected components of that
experiment, not just the 2,474 selected rows. Verify remaining counts:
FEVER 890, NQ 3,501 and HotpotQA 3,532. Keep the earliest TRAIN row
in each component, including rows with multiple positives. Within each
source select the first 768 components sorted by the SHA256 of UTF-8
'25401/{component_id}', then assign index modulo five to the entire
component, separately per source. Interleave sources. Freeze IDs, native
positive labels, source, group and fold before ranking. No exclusions
based on performance, no replacements, no legacy query embeddings,
diagnostic, new inputs, validation, sealed or external data.

Use the verified u5201 233,009-row D192 and lexical document matrices.
Reproduce the lexical matrix exactly when building new query vectors.
Restore token winners and SlideOn inputs exactly as [before](l2-52a-views.md)
with the same 32, 256, full schedule and fresh witness checks. Q128 is
stored for audit; the new experiment uses only original Q64. Halt on
identity, coverage, finite-value or witness failure. Do not adjust this
cohort in response to later findings. The single factor of interest is
the training signal given identical frozen support: can a training target
that leaves solved rankings alone preserve general retrieval better than
competitive likelihood while actually improving unsolved questions?
