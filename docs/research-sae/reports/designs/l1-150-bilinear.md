# L1.150: directly supervised interaction on existing sparse hits

L1.149 ended the source-constrained document head. L1.69 combined
independently trained heads. L1.87 compared token states at scoring.
Instead choose both directions jointly from the human-signed product
on the original overlap, and encode one scalar per existing posting.

## Frozen protocol

Use historical FIT only; replay L1.147 soft documents, queries, BM25
and fold risks. Use L1.67 peak inputs normalized as L1.68. Center
tokens by mapped posting mass within the input, on the actual soft
FP16 baseline. A missing peak has zero adjustment. Use only training
keys for the score gradient: negative average of the six L1.147
unit risk gradients in score coordinates. Do not use held labels,
held scores or a gradient from another transform to choose anything.

For each mapped hit between query token i and document token j, add
gradient benefit times baseline hit mass to A[i,j]. Form

    K = centered(Hq)^T A centered(Hd).

Choose unit left and right singular vectors u,v for the largest
singular value. These maximize u^T K v, the mixed coefficient with
linear infinitesimal gates, not the actual ranking or the finite
one-sided changes. Fit a matched control after shuffling document
features within each document before centering, including at inference.

Compute a tanh response per token before centering, multiply the
centered result by 0.25. Test both signs of this adjustment on each
side, respecting 0.5..1.5 times that side's current baseline before
FP16, not a bound relative to the pre-calibration document. Re-encode
each posting once from its own text. Same Q64/D384 supports. Use
lowest mean of the six training risks to choose between two signs
per arm: matched signs, opposite signs, query only, document only,
shuffled matched. The first in each pair breaks an exact tie. No
gradient steps, grid search or calibration. Verify a sparse product
reconstruction and report movement and mass balance.

## Diagnostic vs actual decision

Diagnose what the interaction alone would contribute, from the four
scores using D = (S++ + S-- - S+- - S-+)/4. Test soft + D vs
soft - D and shuffled soft + D. Compare RMS of D to the isolated two
main effects. These scores are not eligible students. Diagnostic
transfer requires higher reversal W and P counts and linked averages
than soft and both diagnostic controls in pooled and outside block 0,
without falling below soft on linked ordinary or agreement wins.

For the actual matched-sign model require strict improvement in all
six reversal W/P metrics versus soft, lexical, hard, L1.147 common
descent, L1.149 shared, opposite signs, shuffled and both one-sided
controls. Retain soft and lexical ordinary and agreement wins in all
three aggregations. Both scopes must pass. Pilot block 1 first and
require replay. If only the isolated product transfers, investigate
cancellation of main effects; if neither transfers, do not spend more
on this singular direction. No L1.22 confirmation or replication.
