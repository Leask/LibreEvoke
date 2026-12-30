# L1.170: a single document codebook for many protected repairs

Historical FIT complements only. Pilot exclude 0, no held labels
or predictions used. Replay the L1.169 half-slack opportunities
and require exactly the same individual counts. Also restrict
the action to an inward-rounded 25% relative move (reject the
action if it would use more than half slack; no further clipping).
This restricts amplitude dependence on privileged labels.

One nonzero action per active document, positive weights only.
Each successful action on one document proposes a plan for
the rectangle: fix that document to that action and the other
document to NOOP. Rank plans by number of distinct rectangles
supporting the active action, then by ascending document, atom,
sign and rectangle. Accept when assignments agree with all
previous choices, including explicit NOOPs. Reuse is allowed.
Half slack protects each side against simultaneous movement
of its two endpoints. Check every original win, certified target
and resulting rank by recomputing the changed sparse matrices.
This is a constructive lower bound, not optimal packing.

Use the same document IDs, signs and nominal 25% budget as the
fixed arm for controls. Change the strongest positive posting,
or the posting maximizing weight times mean TRAIN query
activation (distinct queries), ties by atom ID. No oracle safety
clipping for controls. Report losses as well as gains. These
controls have privileged item and direction knowledge too.

Proceed to an independent document student only if in EVERY
training complement the fixed construction certifies at least
a quarter of the adaptive half-slack individual count in at
least ten linked groups, preserves all correct sides and strictly
beats both controls on net opposing wins. Do not persist actions,
target lists or labels. No new panel or product work.
