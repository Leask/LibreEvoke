# L1.70: can the two document mechanisms coexist inside one box?

Use history only, no new training. L1.66's nine-bin document response
has higher pooled reversal wins than L1.50. L1.68's centered context
gate has better matched agreement and ordinary wins. Multiplying
coefficients directly could exceed the allowed [.5,1.5] range. Ask
whether context can allocate the remaining budget WITHIN each
(document, frequency, strength) group without altering the total
mass devoted to each frequency/strength group by the calibrated model.

For each mapped posting with original mass d, calibrated multiplier c
and saved L1.68 tanh response t, set

    c' = c + 0.5 * min(c - 0.5, 1.5 - c) * (t - mean_d(t)).

The mean uses mapped d within that group. Keep unmapped slots at c.
Check limits and all group totals before FP16, then compute the actual
sparse score. The correction is zero for saturated coefficients or
a single eligible origin in the group. Keep Q64 and L1.50 lexical.
No dynamic reranking.

Compare the nine bins alone, L1.68 alone, and the same correction
using L1.68's retrained permutation. Also negate the primary direction.
One additional diagnostic centers across the document with weights
d times slack rather than centering within each group; that keeps
only per-document calibrated mass. No scale or policy sweep.
Count available and changed slots, plus score-moving judgments and compare actual
paired strict judgments, including same-winner dyads.

Screen on historical FIT, block 1 first. Require higher component and
pooled dual wins and net than L1.50 and frozen with no linked decline.
Require ordinary and matched agreement retention versus L1.50 on
component and pooled, and higher ordinary and agreement than nine bins
without losing its pooled dual wins and net. Require superiority to the
permuted correction on dual pooled and component wins and net. Do not
advance an auxiliary arm as the primary. Keep all panels sealed.
