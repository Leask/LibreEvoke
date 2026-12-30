# L1.306: local competition or unconditional attenuation?

Use only the existing L1.245 original TRAIN lists, L1.264 offsets and
six nonzero L1.304 actions. Start at 32 per market and verify this
prefix at 2048. The alternating halves and both markets have already
been used: this is not a holdout or a new teacher fitted on the test.

Within each query forecast the relative effect of A versus misplaced A,
B versus misplaced B and uniform spread versus greedy. Use the opposite
product half without grades, in both directions, at least two donors.
Forecast squared pairwise score changes by twice the sample variance of
document shifts, and compare with dropping off-diagonals, with global
diagonal variance averaged over both banks, and with squared action length.
For each action pair use (left-right)/(left+right), zero if both silent.

On the target half use L1.305 reachable wins and failures separately.
Targets: same relative energy contrast on each stratum, and difference
in actual loss or repair rates among that stratum's pair-cells. Exclude
empty strata, not score ties. Weight queries equally within outcome,
then eligible sides equally. Remove each action-pair/side intercept from
both predictor and target, pool the residuals over these six groups,
report Pearson correlation (zero if degenerate). Resample whole queries
4096 times, recomputing centers, for paired local-minus-control intervals.

To justify local second moments require the local reachable-win energy
correlation positive and its lower 95% percentile difference over each
control above zero in both markets. Also require positive correlation
with actual losses exceeding that with repairs to consider selective
protection. Even success does not permit online candidate access.
Otherwise stop variance pricing and train signed, source-only preference
directions. Do not open the L1.298 suffix, US FIT or either L1.22 panel.
