# L1.31: is a stronger independent teacher available on identical text?

Historical FIT only. No changes to serving or old weights. Use L1.1
pinned WeMM-Embedding-Omni-9B, default pure text and cosine, no additional
instruction, no BM25 calibration. Verify the exact loader, model sources,
tokenizer and weights before GPU inference. Use existing offline packages.
Start with the original batch probe (cos >.998), then the dual endpoints
of block 1 only. If identification and stability checks pass, extend
to all FIT dual endpoints. No old or new evaluation panels.

Use L1.26's identical 500-character title mapping, same strict ties.
Compare to frozen SlideOn Q64/D384 + inherited BM25 and the actual
offline Qwen witness. Hold out every fold from any teacher matching
or calibration. No pooling of query or product text in the encoder.
Count saves, losses and opportunities that neither existing model got.
Decompose joint, single-side and contrast-only wins. Bootstrap on
component/linked groups and show outside-largest and pooled changes.
Only if dual point gains exceed 1pp and both pooled and outside changes
are positive, consider extending the 9B computation to every ordinary
endpoint. Otherwise retain a diagnostic, not a new default teacher.
All results are offline and unmatched cost; neither standalone teacher
quality nor interpolation with its scores qualifies a student.
