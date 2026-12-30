# L1.35: reversal coverage versus orientation

Historical US small FIT only. No new training. Replay L1.34 frozen,
learned and flipped, L1.31 dense, L1.26 Qwen and L1.33 local priors.
Check original strict win counts. For each human reversal let W be
two positive margins and L two negative margins. Then R=W+L measures
strict reversal coverage, P=W-L measures signed orientation per trial
and W=(R+P)/2. Ties count as neither. Also report W/R for pooled
decided cases, not a comparable accuracy across different subsets.
Inspect paired differences in W, R and P against the parent, at
component and linked levels. Check orientation among the exact same
decisions; do not claim new student results.

Separately test whether Qwen and dense (raw, not prior-corrected)
offer a useful teacher certificate. Stratify by both reversing in
agreement, both reversing in conflict, only one reversing, neither.
Check pooled correctness, cluster spread and whether strong evidence
remains on cases where frozen does not reverse. Include contrast-only
consensus (sign of sum) to avoid silently losing denominator. Never
carry a certificate into inference or change the primary test set.
