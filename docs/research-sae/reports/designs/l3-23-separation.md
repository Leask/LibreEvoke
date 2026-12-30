# L3.23b: explain the work and topic discrepancy, not a second gate

2026-12-29 UTC. Post hoc, after [L3.23a](l3-23-priority.md) failed.
This only decomposes the four existing priority orders' work areas.
No new ranking, fitted model, reversal, grid, operating cutoff or decision.
Use the exact same two w7204 FIT tables with the original pins. No other data.

FiQA specificity has positive topic area but slightly negative work area.
A budget changes both which requests use the lexical channel and how
many. For a uniformly distributed fractional lexical spend let p_i be
each topic's integrated probability of receiving BM25. With g_i the
Full - Semantic difference, compute the exact split

    A = (mean(p)-1/2) mean(g) + mean((p-mean(p)) (g-mean(g))).

The first term is the effect of changing the number of queries switched
if they had average benefit; the second is selection relative to the
same number of random requests (not equal work). It does not identify a
causal effect, or isolate specificity conditional on cost. Negative
average treatment value rewards activating fewer requests, even when the
most expensive requests are being prioritized.

Independently count total cost strictly below minus strictly above each
score group, normalized by twice total cost, giving p_i-1/2. Evaluate
both components and the activation share for both domains by an
independent grouped calculation, original group resamples (including the
unequal FiQA root), reconstruct and compare all work-area estimates and
intervals to within 1e-11. Report sign and magnitude, not a new screen.
Reconcile nominal action counts under exact and 1e-9 tie conventions;
do not silently change the exact hindsight controls.

Same data, CPU and resource limits as before. Record the original output
and the decomposition separately. Existing model development stops on
this population irrespective of the outcome.
