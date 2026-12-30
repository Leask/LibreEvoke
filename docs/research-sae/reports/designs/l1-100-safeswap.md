# L1.100: query-consistent feasibility with no lost preferences

Historical FIT only, after L1.99. Keep the locked 65-128 reserve and
full-precision L1.50 score construction from existing stored postings.
This is a privileged diagnostic, not training. Every change must be
applied to a single Q64 vector per query across all its products.
No choosing by target product or producing different vectors per item.

Allow up to four steps. Each step must turn at least one incorrect
reversal side into a strict win while preserving all current correct
sides, including ordinary preferences and matched agreements. Try
all still available one-step actions, never reusing a slot. Pick
the one recovering the most sides whose counterpart originally won,
then total new reversal sides, then lowest change to training DF for swaps only,
then first in fixed array order. Keep no-op if none qualify.
The other query's original outcome is privileged too, not iterated.

Primary: swap a weakest-16 slot for one unused reserve ID with no
increase in its fold-training document frequency. Controls: unconstrained
swap, deletion with the same safety conditions, and deletion of exactly
the primary outgoing slots without the incoming signal. The last control
does not enjoy a safety guarantee. Preserve FP16 and re-score from actual
vectors. Check strict W and P, general comparisons, agreement, number of
active queries, actions and held DF exposure as a proxy only.

Run target 1 and then five folds. Only consider training support changes
if the primary recovers at least 75 joint wins vs L1.50, at least 10
outside block zero, increases net direction, and beats both deletion
controls on pooled W and P. Never use these privileged results as predictions.
If combined feasibility fails, investigate whether the limitation is the
DF filter or conflicting actions; this greedy search does not prove impossibility.
