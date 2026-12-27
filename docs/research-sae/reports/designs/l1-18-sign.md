# L1.18: do relative atom weights and the sign of a swap transfer?

Parent [L1.17](../l1-17-step.zh.md), 86b502e6. Locked after checking
A/T counts on the first split, before B outcomes. Same ESCI FIT and
frozen scorer, 117's family protocol on 11800..11807 (8 x 28 folds).
A1 chooses the same endpoints and dyadic mass as before. Its proposed
sign is a baseline, not the label. A2 evaluates both full directions.
T labels other linked query groups for cross-fitting. Seal actions
before scoring B. No new queries, CAL, HOLD, test, WANDS or index changes.

For each pool let u+ and u- be the net gains in strict single
comparisons relative to frozen at the two signs. Let n count
comparisons where the two signs differ. For n>0 learn
D=(u+ - u-)/n and V=(u+ + u-)/n. Flipping the endpoint order
negates D but preserves V. Fit odd (no intercept) and even (intercept)
ridge with training-only scales, penalty 0.10 times query count, on
informative T queries only. Conditional utility is proportional to
V plus or minus D. No comparison or n=0 is not a tie label.
Cross-fit by linked blocks from L1.17. Include A1-only features
and shuffled paired training labels. Preserve all B observations.

Main sign test: all queries with an A1 proposal and A2 comparisons.
Compare learned sign with A1 sign, reverse, fair random sign, shuffled
labels, and a capacity-matched random legal pair with the same scoring
head. Random endpoints exclude the nominated unordered pair if an
alternative exists, otherwise retain it and flag. Test both signs at
the same mass. Compute sign-shuffle expectations within A1-relative
sign counts, eligibility, mass and B exposure (ID counts only).
Also test a learned gate V+abs(D)>0, and an A2 net-positive rule;
score the sign on the same active queries, and compare to shuffling
the gate with the signed step. Report single-side sign accuracy where
B distinguishes the signs separately from unconditional dual success.

Keep these evidence states separate:
1. No proposal or no independent A2 comparisons.
2. Neither sign changes any A2 comparison.
3. A2 changed comparisons, neither direction clearly useful:
   distinguish ties, one harmless alternative and bilateral harm.
4. Strictly positive unique best direction on A2.
5. Stronger stay candidate: both signs net negative and at least one
   loss under each sign using four distinct product families.

Use T on the same queries only as an independent diagnostic of those
A2 states, never to define them. Count uninformative T separately.
On B force each sign separately on each state, otherwise frozen.
Check per-state gains AND losses, not merely whether frozen ties.
No population stay claim unless both forced signs are worse with
paired upper bounds below zero, pooled signs agree, and the effect
survives linked and largest-cluster sensitivity. Never call unsupported
abstentions correct. Repeated appearances are not independent evidence.

Use the same 511-component metric and 4,000 paired resamples as L1.17.
A transferable sign needs positive lower bounds and pooled differences
against A1, shuffled signs, shuffled targets and random endpoints,
at least six wins over A1, and positive linked sensitivities.
Advancement additionally needs a gated gain of at least 0.25 pp vs
frozen and positive paired lower bounds vs frozen, gate shuffle and
same-support sign shuffle. Do not train a student if either fails.
Mark additional mechanism probes as post-hoc and keep FIT exploratory.
