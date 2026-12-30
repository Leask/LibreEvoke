# L1.180: compete on NOOP-relative value before choosing the slot

Historical FIT, pilot held 1 then five folds. Preserve L1.173's TRAIN
finite rewards, frozen document features and eight directional projections.
Replay norms, events and archived held scores exactly. For each objective
retain its original contrast norm for both components:

    D = sum p x (delta_up - delta_down) / norm
    B = sum p x (delta_up + delta_down) / norm
    predicted gain(slot, sign) = p x' (B + sign D)

Here the summation uses TRAIN; x is the document-centered unit token
state. This linear functional is twice an individual NOOP-relative
reward alignment in a common per-objective unit, not calibrated utility.
Both signs compete. Disallow actions with nonpositive predicted value
on any objective BEFORE maximizing total predicted gain (first slot,
then positive sign on exact ties). Abstain if no action is allowed.
One existing posting, 25% inward FP16. No query change or reranker.

Only the joint policy can advance. Compare against all prior score arms,
feasible-first with D alone, negated B, within-item shuffled B fit,
largest value before checking eight signs, and reversed final direction.
Controls use the same support, candidates and one-action cap; active
counts can differ. Save held action summaries for paired diagnostics.
Verify the original scoring and traffic. Require opposing W gain vs
live on every TRAIN complement. On held FIT and outside block 0 require
strict opposing W and P improvements over every comparator by count,
component and link, plus ordinary and agreement win retention on all
axes vs live, soft and lexical. Never open fresh panels on a failure.
