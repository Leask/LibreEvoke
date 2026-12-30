# L1.56: learn separable semantic response curves, not extra postings

Use only the original US small FIT blocks and the fixed L1.50
lexical replay. No new judgments or candidate selection. Run block 1
before the complete five-block replay. Use L1.55 three-way soft scores
only during training, reconstructed with the same outer training
block coefficients, never using cross-fold stacking on training rows.

For each atom, compute the training product frequency only (below
2%, 2 to below 20%, or the rest). Separately on each side estimate
mean positive amplitude using 12 pseudo-observations at the training
side's overall positive mean. Bucket each active weight at 2/3 and
1.5 times its atom mean. Learn 9 multipliers for queries and 9 for
documents. Within a frequency band the 3 by 3 response must factor
into two positive vectors: no partner is needed during encoding.
Each multiplier is in [0.5, 2]. Keep IDs and quantize back to FP16.
No claim of constant total mass or of measured latency.

Optimize calibrated pairwise logistic loss on original human sides,
equal ordinary and dual task mass and uniform component weight within
each. Learn a positive nuisance gain (0.02 to 4 after baseline RMS
normalization). Penalize .001 times mean squared log multiplier.
Primary target: half human, half sigmoid of L1.55's calibrated
training margin. Controls: human only, taskwise shuffled teacher
(seed 15601 plus fold), taskwise constant teacher mean, and primary
with one response curve shared by all frequency bands. Compare actual
quantized scores to L1.50 and frozen. Reconstruct the teacher for
reference. Report paired and outside-largest effects.

Advance this student only if ordinary, both-correct and net polarity
improve on L1.50 and frozen in pooled and component terms without a
linked-mean regression. Require advantage over human and shuffled
controls on both tasks for a distillation claim. Historical screen
only. An apparent positive still needs a genuinely sealed replication.
