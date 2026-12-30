# L1.305: where does the lost signal go?

Replay all seven frozen L1.304 policies on the L1.245 original TRAIN
lists only. Use 32 then 2048 queries per market; check all four
lexical cells against the archived endpoints. This is an attribution,
not training or a selection of price tables or shuffles.

For every strict human pair let m be the human-oriented baseline
margin and R the largest increment obtainable by that pair's
individually optimal L1.220 balanced action. A baseline win can be
lost when m <= R, while a failed pair can be repaired only when
m + R > 0. Use exact endpoint scores for decisions and reconcile
boundary ties. An individual upper bound is not a joint policy.

For each arm report the squared semantic margin displacement averaged
over all strict pair-cells, and separately over reachable baseline
wins and reachable failures. These are pooled moments, not ranking
metrics. For actual ranking split accuracy into repairs and losses,
normalizing within list first. For nDCG use the exact telescoping sum
of changes of top-k cumulative graded gain times D(k)-D(k+1), with
D(11)=0. Split positive and negative prefix terms without choosing
a swap path. All list changes average cells then queries, undefined
changes zero. For A/B minus greedy use paired query resampling
(4096 draws) on each signed component, not on independent cells.

A risk transfer requires strictly lower squared disturbance on
reachable wins in both markets for both prices vs greedy. Distinguish
attenuation (smaller positive AND negative prefix mass) from harmful
retargeting (larger negative prefix mass); do not infer causal
mechanism from these descriptive splits. If transfer without
retention, do not try a bigger price. Test whether within-query
unlabelled product contrasts predict the at-risk directions better
than global document variance before pricing any more actions.
No use of the L1.298 suffix, US FIT, or L1.22.
