# L1.194: within-dyad margins after cancelling scale

Freeze L1.193 nonpilot DEV rows as-is (441). Do not train, read other
panel labels, change the row filter or change the primary after pilot.
Reuse pilot features for the smoke replay and report separately. For
the nonpilot batch, restore catalog query and product order before
text encoding. Encode only these two products and two queries per
unit with the unchanged L1.22 independent encoders. Keep local BM25
on the same nonpilot titles as a reference, not a fitted fusion.

Orient s strict, t tied, A preferred over B under s. Use the four
frozen semantic dot products. Primary test sign of

    score(s,A) score(t,B) - score(s,B) score(t,A).

A positive rescaling of an entire row or column preserves its sign.
Zeros need no logs or epsilon. Count ties as half. Raw margin difference
is descriptive. Compare against 1/2, the same determinant for BM25,
and the winner-only comparator sign(sign(a)-sign(b)), for a and b
the strict and tied margins. Also report the privileged strict-only
ranking, not a reference that can identify the strict question blind.
Report determinant on nonzero same-winner semantic pairs and by the
side of the strict question in the original catalog. Primary scores
do not receive orientation as input; multiply by labels to evaluate.

Resource gate for further relation training, NOT an evaluation gate:
on nonpilot DEV, require positive lower 2.5th percentile paired effects
against all three controls, raw accuracy above 1/2 in each catalog
orientation for the determinant, and a positive lower bound over chance
on >= 64 same-winner rows. Use 4,000 paired bootstrap resamples of
whole units, seed 119401, same-winner subset separately. No claims of
independent replication, family-level statistical significance or
reversal gains. Do not expand another scalar direction head.
