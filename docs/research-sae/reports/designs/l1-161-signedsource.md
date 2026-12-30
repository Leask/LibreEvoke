# L1.161: can continuous preference predict finite utility across links?

Training-complement diagnostic only. Same historical FIT complements,
scores, 8 x 8 band, utility and cross-link occurrence graph as L1.160.
No scoring of a new student. First run fold 1 and require exact replay.

Deduplicate all training winner-loser sides from ordinary, opposing
and agreeing judgments. Let m be their original winner minus loser
margin and d the margin change under one action. Set t to the RMS
of these training margins. For each query accumulate

    Y = mean(0.5 d / t)
    B = mean((sigmoid(-m/t) - 0.5) d / t)
    G = Y + B.

Y reverses if labels reverse, B does not. Also compute the same
components on only comparisons with unchanged strict sign under all
64 exchanges, including their transitions to and from ties in the
test for change. Divide by total comparisons even for this subset.
These two source populations are not size-matched.

Average over the opposite side, center each side and divide Y and B
by the same sum of their two norms on that query and side. This
preserves additivity. Match only through the L1.160 identity operator
(same role and atom, different linked group), without context fitting.
Target the L1.160 normalized signed finite utility, not another margin.
Report query and linked mean inner products. Verify that the operator
transpose gives the same attribution by source linked group.

For each side and source population require Y to be positive above
the 95th percentile of 511 whole-source-link sign randomizations,
to exceed B, to remain positive dropping any one source contribution
without refitting, and G to be positive. Require both weightings in
every complement. Null flips change only the sources of the directional
alignment; the target, graph, weights and label magnitudes stay fixed.
Not an independent test or a significance claim. Keep confirmation,
replication and reserve closed.
