# L1.152: a paired zero for real query selection

No training. Keep L1.151's strict historical failure. Use its live
query rows in original order without editing a single weight. Require
identical support to the historical query and identical per-query
posting traffic, even though bitwise weight equality already failed.
For each original FIT fold, rebuild that fold's soft document transform
and lexical coefficients for *all* rows. Score both queries using
these identical inputs. Replay historical held scores exactly against
L1.150. Pilot block 1, require identical replay, then run all five.

Count gains, drops and changes in strict wins, double losses, net
and individual comparison signs including ties. Report separately
for ordinary, dual and agreement on pooled and outside block 0.
No tolerances on signs. The rank-equality flag requires no sign
changes; it is not a condition for using a properly paired zero.

Archive per-fold lexical scores and FP16 document weights (shared
support retained by reference) for same-transform training. Never fit
on pooled held scores. A subsequent intervention must be compared
both to the no-update query on the same inference path and to all
historical baselines. No label tuning, new panels or live changes.
