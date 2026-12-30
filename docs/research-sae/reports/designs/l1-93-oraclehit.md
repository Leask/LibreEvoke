# L1.93: Is exclusivity itself a target for human preference?

FIT, no training. Even perfect detection need not imply a useful proxy.
Reuse L1.88 support classes, cell orientation and both-winners metric.
Check exact agreement of baseline panel totals and class mass across
all five blocks after block 1. In each rectangle use true exclusivity
of a hit, which knows the peers but not labels, and redistribute within
the rectangle:

    delta = .25 * (one - semantic * sum(one) / sum(semantic))

Here one and semantic are four-vectors of mass. Zero change when
total is zero. Compare L1.50 plus delta and minus delta, exactly matched
absolute movement and conserved total. No individual cell can gain
or lose over 25% of original semantic mass. Compare a query-only
absence indicator (one + row) and an item-only absence indicator
(one + column), centered identically, for diagnosis not selection.

Report both correct W and W minus both wrong P on reverse and
same-winner panels, raw totals, component macro, fold changes and
without fold zero. Also report how often a nonzero intervention
changes strict outcomes. This oracle changes with competitors; no
claims on ordinary single comparisons, performance or deployability.
If increasing one does not improve both W and P vs unchanged and
decreasing, for both summaries with and without the largest fold,
or loses agreement W, do not pursue general exclusivity as a relevance
label. Never use another query, product or human preference at inference.
