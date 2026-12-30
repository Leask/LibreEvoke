# L3.18: can one Q64 update put the target in the top ten?

2026-12-29 UTC, before loading model outputs. Offline method check only.
[Historical counterexample](../l3-0-joint-results.zh.md) · [FIT geometry](../l3-1-first-transport.zh.md)
· [Spectral response](l3-11-response.md) · [TRAIN lock](l3-4-paired.md).

Do not touch T2, any benchmark, held data, third pairs or the trained
heads. Do not tune on these examples, change the 47 arms or train here.
Test the gap between “individually beatable” and “one update beats enough
of them”. A previous full-corpus replay showed that fixing the selected
pairs can bring in new competitors. The order supplement alone cannot
distinguish an impossible movement from a student that never attempted it.

## Material

Fix the 250 Chinese L1 reports 1 to 250, omitting separate decisions,
ordered numerically. SHA256 of filename + NUL + bytes + NUL per file,
concatenated: 0d2a04e7c1cd4e3db3c1abc3c8ea57e75c6e2d775326a27195a2f58aa6f6c366.
Title to original report is a provenance problem, not a relevance judgment.
Strip the title from the body, Markdown links, URLs, code and experiment
identifiers. Use Han characters only, first 200 in each body. Keep all
positions, including collisions. Require a nonempty title and body.
Cyclic next title as a control, identical corpus and processing.

Use the pinned local mSlideOn with the original feature function, eight
rows or the tail, Q64/D192 FP16. One score per document. Primary:
fixed L3.1 alpha, canonical lexical scorer with within-string overlapping
Han bigrams (not T2 ICU; no rescaling). Also report SAE alone and BM25
alone, never pick a coefficient. Use k=10 only. Require correctly linked
hybrid strict hits to be at least 25 above cyclic hits before interpreting
any mechanism on this fixture. Report exact duplicates and body title
occurrences. No new model comparison or inference about other data.

## Decision and controls

For each active key let w be its original weight and let d be the vector
of a rival's document impacts minus the target's. Keep lexical fixed.
Form c_i = w_i (d_i - w.d / sum(w)). Under W of operator norm <= .25,
the change to this gap is the inner product of W and E^T diag(c) H.
Use .25 times the nuclear norm as the two-sided radius. Compare against
a relaxed independent box of radius .25 ||e_i|| ||h_i|| per raw offset,
before subtracting its weighted mean. Box includes the spectral family.
Use the exact trained feature convention, not per-token pooled weights
as a substitute for hidden states. Neither space changes the active set.

An ineligible target or ten strictly unavoidable rivals rule out entry.
Keep equality and poorly separated comparisons unresolved (guard at
least 1e-9 times max(1, maximum frozen score)). Count a baseline hit
only when positive with fewer than ten rivals above or tied, including
the numerical guard. Keep partial ties separate. No assumed tie breaks.

Positive control: exempt the nine best frozen rivals in stable order.
For up to 32 steps, take the best response to the current strongest
nonexempt rival and average it into the iterate with weight 2/(t+2),
t starting at zero, using .24999 instead of .25. Use the SVD polar
factor with reversed sign for the spectral case, opposite coordinate
signs for the box. No convergence claim. Test each iterate against ALL
documents. Require strict entry and mass, positivity, norm and score
checks. Verify a spectral witness with the original projector. It is
also a witness in the box. Neither failure nor individual beatability
means an infeasibility or feasibility result. Report new entrants vs
initial top ten at each successful correction. No label available at
inference would permit choosing these per-case updates.

Retain the method for possible later, separately approved investigation
only if it verifies both exclusions and corrections on true hybrid
misses (at least five of each). Count strictly stronger evidence against
the spectral parameterization ONLY when the box has a concrete witness
and ten spectral blockers are certified for the SAME target. No lift
claim from such a gap. Unknown cases remain unknown, including exact
ties. Otherwise report limitations, not a new loss or more search.

## Validation

One numerical thread on Ann, no network or GPU. Start with 16 targets,
then 250, same complete 250-document pool. Require first 16 reproducible
with the same grouping, two matching full readouts and independent score
reconstruction. Budget per invocation 300 s and 4 GiB peak RSS.
Check zero matches, censored ties, a common rival switch, exact small
solutions, nuclear vs box ordering, malformed inputs and deterministic
counterexamples before the larger run. Preserve only summaries and hashes.
A small corpus cannot estimate T2 rates, generalization, latency or the
shared head's ability to learn. Not an additional TRAIN readout.

## Additional paired audit, after the two complete marginal replays

2026-12-29 UTC. Exploratory, not an independent trial. The linked
hybrid has 150 strict hits; 73 of 100 misses are spectral exclusions,
versus SAE 112 hits and 100 exclusions. Adjacent cyclic hybrid hits
are 59. No joint rows or per-case vectors were retained. No changes
to weights, assignment, exclusions, witnesses or the two score routes.

Recompute and verify the original marginal and ordered outcome hashes
before interpretation. Cross the two methods on each original target,
keeping strict hits, actual witnesses, proven misses, inactive targets,
unresolved and boundary ties distinct. Count cases where removing
the fixed lexical channel without touching the semantic vector already
gets a strict hit on a spectral exclusion, and the reverse. Also compare
the union of fixed score hits with the maximum count not yet ruled out
for each family. Do not claim the union can be learned. Report both
controls and the stronger box separately. Compare to BM25 only.
Compute the exact expected number of hits from assigning a uniformly
wrong target to each query, counting only robust top-ten membership.
This expectation is linear and also holds for a uniform derangement.
Do not replace the predeclared cyclic control with this expectation.

## Ex post falsification: can ANY nonnegative scalar resolve these exclusions?

2026-12-29 UTC after the first paired tables. Of 73 linked spectral
exclusions at fixed mix, 70 are also excluded without BM25, 5 are hits
under pure lexical. Endpoint failures alone say nothing about mixtures.
On the same diagnostic only, before calculating any intermediate result:

- For each rival use the semantic gap minus its support radius at t=0
  and fixed positive lexical gap scale at t=1 (the gap may be negative).
  The convex interpolation of these endpoints lower-bounds the rival
  gap simultaneously for every allowed head and lexical mixture.
  Subtract 1e-9 times max(1, both maximum channel scores) throughout.
- Count the minimum number of strictly positive lines over the entire
  closed interval, keeping endpoints and simultaneous zeros. Order the
  crossing times of the rounded, guarded endpoints exactly as rational
  numbers. Also count the weaker test of ten fixed rivals ahead at both
  endpoints. Test these against a direct rational enumeration and an
  interior-only opportunity. No coefficient selection, scores as a new
  arm, extra training, or repeat on any other data.
- If at least 1/3 of original linked hybrid strict misses remain excluded
  under **both** relaxed parameters (box and any lexical ratio), reject
  a scalar-only explanation as sufficient for that fraction on this
  fixture. Fewer exclusions would not certify the complement. Verify
  every exclusion was blocked with frozen alpha, at zero lexical scale
  and by at least ten strict lexical rivals. Recheck original hashes.
  Report the cyclic result. Reproduce twice under the original limits.
