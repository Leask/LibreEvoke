# L1.171: learn independent action choices from compatible repairs

Historical FIT only. Precommit before execution. Smoke one held
fold (1), exactly replay and include it in all five. No fitting
on its results. For each fold rebuild L1.170 training assignments
with the actual fold's score function. Each assigned document
gets one vote: one signed slot, or the explicitly stationary
endpoint. Never infer a negative from an unselected example.
Check action counts and certificates against the prior receipt.
The assignment is a sufficient plan, not a unique optimum.

Model: two linear heads on the same features, one per sign. The
NOOP logit is zero. For each stored slot and sign the logit is
the linear response minus log(2 * support). This neutralizes the
prior multiplicity of possible moves. Minimize average conditional
cross entropy plus .01/2 squared parameter norm, intercept included,
using L-BFGS from zero. Use the document's log weight, log rank,
log weight relative to its maximum, log norm and log width,
log1p TRAIN document and query frequencies and log1p TRAIN query
weight sum. Standardize using assigned training positions only,
add an intercept and products of standardized log weight with
the last three features. Never use product or atom ID as learned
features. Break weight ties by atom number. No current query,
opponent, group, margin or human label at application. Apply one
inward FP16 25% move iff total action probability exceeds NOOP,
choosing the highest-response signed slot. Use active training
documents only for frequency estimates, unique TRAIN queries.

Controls: retrain identical model after permuting complete labels
among assigned documents (transport the fractional rank within
a document for unequal widths); reverse the chosen signs; keep
the same signs and documents but change the strongest slot instead.
Also compare forced action at every document using the same logits.
Only the gated model can advance. Include all L1.164 arms, verifying
the original score and traffic. Record training-side imitation of
NOOP, slot and direction separately and actual training rankings,
then held-fold rankings using a single independent encoding.

Use the historical screen: opposing W and P strictly above every
control under counts, component and linked weights, pooled and
excluding fold 0. Ordinary and agreeing wins must retain live, soft
and lexical on all weights and both scopes. Preserve support,
positive FP16 storage and posting visits. No new panel or release.
