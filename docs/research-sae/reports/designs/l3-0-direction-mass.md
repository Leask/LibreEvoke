# L3.0: how much directional supervision survives equal query weights?

[Direction controls](../l3-0-order-signal.zh.md) · [Census](../l3-0-census.zh.md)
· [Group imbalance](../l3-0-concentration.zh.md) · [Prior sham](../l2-23a-intent.zh.md)

**Pre-lock.** No student scores or model calls. TRAIN development only.
Do not choose folds or seeds. Do not touch the offline confirmation panels.
Run on the f3001 union, preserving every original bridge and group, and
reproduce the previous i3002 counts as a positive control. Use all 56,791
queries with at least one of each of grades 0/2/3; separately report the
established 56,789 subset without mixed normalized full or 768-character
aliases. Do not redefine this subset by student equivalence. Retain the
1-grade counts but exclude them from the loss. Report coverage relative to
all 258,042 and all 140,058 old coarse-eligible queries. Neither population
is an unconditional relevance sample.

With m=n2+n3, define r=n2*n3/choose(m,2) and t=r/(1+n0). These are the
fraction of different-grade pairs among useful pairs, and the L1 norm of
the F-minus-S logit gradient at equal scores, respectively. The second
identity needs independent autograd validation, including ties, grade 1,
padding, and multiple positives. Also verify the nonconstant-score
identity and its gradient. Use the same arithmetic mean across queries as
the training proposal. Contrast with treating n2*n3 as the weight.
Report means and nearest-rank p10/50/90 for r,t; report sum(t)/sum(r),
the decomposition of 1-mean(t), and mass on n0=1, 2-3, 4-7, 8+. No
interpretation of t as the actual gradient on real scores or parameters.

For the old clean subset and the full triple population, check root
concentration of four weights: query, raw cross-pair count, r, t. Record
the largest query group's share of each mass, the share of the sum of
squared group masses it explains, and the RMS signed imbalance under
independent fair group flips of direction (no Monte Carlo, no seed draw).
Also report RMS outside that same group, not as an alternative estimate.
Compare a naive query-wise flip as a mathematical control only. Show the
largest and runner-up group sizes and verify the old clean distribution.
If t/r in aggregate is below 1/2, require a score-based attenuation
measurement before attributing a null effect to absent directional labels.
If RMS of the group-flipped t exceeds 0.05, do not rely on a single
realization as a neutral negative control. Contrast paired opposite shams
with S algebraically. No change to loss, thresholds or real training.

Rio L3 single CPU 15, idle priority, exclusive supply lock, no GPU, no
network, no data export. Reuse the verified f3001 code and load the
additional source by digest in memory. Check the pilot and graph chain,
f3001 receipt, roots, source digests and order before use. Verify the
TRAIN-only exclusions independently by grade pairs. Check 32/256/4096
synthetic or ordered eligible examples against direct enumeration before
the full calculation; verify the result on every included query. Require
>=16 GiB free memory and disk, <=180 CPU seconds, 240 wall seconds and
4 GiB address space. Keep aggregate receipts only. No scoring on failure.
