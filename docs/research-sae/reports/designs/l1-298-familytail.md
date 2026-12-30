# L1.298: is the sign stable on the rest of a market?

A transfer stress test, not fresh independent validation. L1.244
already counted TRAIN grades and fixed the list order and proxy family
exclusions before L1.245 encoded the first 2048 lists per market.
Use every remaining list: 268 ES, 1602 JP. Do not refit, resplit,
choose by label, change the roster or use US FIT or L1.22. Verify
query, product and declared family disjointness in the roster and
that no reserved family is admitted. Keep the exact previously scored
paired probes for the secondary retention check, not as new data.

Freeze L1.297 local coefficients and their source banks before
encoding any held products. Main is the local relative head. Keep
its four equally trained alternatives, exact reflected coefficient,
unchanged, L1.296 local logistic relative and L1.297 foreign relative
(including foreign bank). Use the stored four scales and rebuild
BM25 statistics only from first-2048 titles. Check their scores and
the first 32 original query/document encodings. Encode held query and
title chunks of 32 without touching the original data files. First
score one held chunk per site, then verify this exact prefix on full
evaluation. No deployment or extra search-time computation.

Replicate L1.296 strict accuracy and nDCG differences on all lists,
assigning no change when undefined. Track actual FP16 ranks, average
over cells per list first. Use paired list resampling with replacement
(4096 draws, seed 129801; 2.5 and 97.5 percentiles). Report observed
gains and intervals vs unchanged, raw and reflected. Local sign
evidence requires both full-list mean metrics up vs unchanged and
reflected in each market; evidence for atom identity additionally
requires positive lower endpoints vs raw for both metrics. For any
promotion still require both ordinary metrics at least as good as
every control, summed W and P strictly above all controls and V
not below unchanged in each market. These are descriptive TRAIN
filters, not a confirmatory test. If unsupported, do not invert,
fit a market switch or recycle the held lists to retune the curve.
