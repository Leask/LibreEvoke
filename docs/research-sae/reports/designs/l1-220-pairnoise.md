# L1.220: coefficient uncertainty under fixed source features

L1.219 found higher sensitivity to changing the learned coefficients
than the lookup bank. Hold bank, source design, scaling and allocation
fixed. Conditional on these objects, how much can ordinary resampling
of the supervised comparisons change the learned action?

Resample n whole original TRAIN episodes with replacement from n.
Both queries, both intercept views and their sensitivities stay
together. Never draw individual labels, sides or reflected copies.
Repeat the original constrained 64-step fit. Use independent seeds
122001 and 122002 for ES and JP, respectively. Pilot the first eight
draws per market before 256 each; replay all pilot estimates. Compare
the original and switched point estimates to L1.217 and L1.219.
Measure only unlabeled action on the frozen US FIT query weights.
Do not load US outcomes, switch banks within a comparison, tune or
promote a model. The fixed design contains statistics computed on
other episodes: this is conditional sensitivity, not uncertainty
including refitting those statistics or a formal population test.

Primary measure: per replicate, mean normalized Q64 distance from
the original rule on the same source bank as in L1.219. Compare
its median and linear 95th percentile with the effect of switching
coefficients on that bank. Also show angular drift and marginal sign
agreement. If both medians meet or exceed their respective switch
distances, first reduce estimation variance. If both upper percentiles
are below the switches, study market heterogeneity. Otherwise call it
unresolved and separate reliable from unreliable feature contrasts.
No extra confirmation families or label-dependent choice of runs.
