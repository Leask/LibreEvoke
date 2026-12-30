# L1.176: gross and net ordinary loss concentration

Post-hoc mechanism audit on historical FIT only. Replay the prior
ordinary totals. Pilot fold 3, then all, outside fold 0, each of
the five folds, and the worst-count link in each fold. Report the
fold-3 link singled out in L1.175; no exclusion or model tuning.

Count gross gains and losses, not only net. On a flipped comparison
split its +/-1 credit equally across both endpoint orders: average
the change when that endpoint moves first and when it moves last.
Check the two credits sum to the flip and have its sign. Ignore
internal cancellations on unchanged comparisons for this gross
statistic. Attribute loss mass by changed item, query, changed key
and unordered product pair; report count, top share, effective
count (inverse concentration), and items needed for 80% of losses.
Separate winner lowered, loser raised, single vs double changes.

Also compute the most ordinary wins one could restore by rolling
back any one item's move within the scope. Count all its incident
comparisons, including previously unchanged ones. This is privileged
counterfactual sensitivity, not a policy or held performance.
No IDs saved. If one item or query has >= 50% of gross loss on
the identified link, classify that concentration as dominant;
otherwise separate key exposure, event magnitude, and group-wide
direction before considering a posting-level guard.
