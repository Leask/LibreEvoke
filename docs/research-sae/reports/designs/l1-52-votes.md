# L1.52: which within-title votes matter?

Reuse L1.50 out-of-fold coefficients, no fitting or data expansion.
For each vote group (position, shape, field) use either each term's
vote or its document-weighted mean across all active lexical terms
of this title. Every subset must preserve the original learned
document mass before float32 rounding. Verify the empty and full
subsets against L1.51 prior and learned, respectively.

Compute all eight rankings and allocate the full minus prior gain
using the mean marginal contribution over all six vote orders.
Report ordinary wins, dual wins, component macro and signed net.
Use L1.47 paired uncertainty for complete vs leave-one-group-out.
Only consider migration of an effect into semantic postings if
the vote helps ordinary pooled and component outcomes and does
not lose joint and signed counts. This attribution test does not
prove that semantic peaks encode identical evidence.
