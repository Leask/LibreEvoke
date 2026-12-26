# L1.11: crossed preferences without score shortcuts

Freeze after input counts and disjoint splits, before fitting or checking
performance. All scoring uses single-pass sparse dot + alpha BM25,
Q64/D384 from L1.9, FP16 impacts only. Train the shared 3,328-parameter
head, no teacher at train or serve, no rerank or extra postings.

## Data and decision

Mine observed, strictly reversed human preferences in US small ESCI train.
Group normalized queries and take the first ID; remove same normalized title
pairs. Build connected components of query and normalized product title
nodes. Do not split a component. Weight components equally, then rectangles
equally within a component. For (i,j,a,b) require i prefers a to b and j
prefers b to a. Calibration only: maximize the macro probability of BOTH
directions correct, breaking ties by single-side accuracy then first in grid.
Use alpha_0 from L1.9 times [1, 1/0.75^2, 0, 0.25, 0.5, 2.5, 4, 8, 16, 32].
Use that one frozen coefficient for every arm; separately report re-calibration
of each student on the same grid for the paired task only. No test labels
for tuning. Evaluate three seeds independently, average within observation,
then paired 4,000-draw bootstrap over components or retrieval queries.

Primary X must improve joint accuracy by at least 1 percentage point against
the calibrated reference with a positive lower endpoint, and beat its radial
and shuffled controls with positive lower endpoints. Require positive lower
endpoint for net fixes on pairs where both channels agree strictly beyond
1e-6 raw margin (macro over components with eligible pairs). Confirm on a
separate 1,024-query US test subcatalog with positive nDCG@10 lower endpoint
vs both calibrated reference and radial control and at most 0.002 Recall@100
loss. WANDS transfer must not lose more than 0.002 mean nDCG@10. If a gate
fails retain diagnostic results only. Not a production qualification.

## Targets

For each orientation let s,l be native semantic and lexical margins and
m = (s + alpha*l)/scale, scale the FIT median absolute hybrid margin.
The response is the student's semantic change in units of 0.10*scale.
Regress this change on these targets using component-balanced squared loss:

- U: r = clip(1-m,0,1).
- O: remove the weighted least squares prediction by [s,l] from r, no
  intercept (equivalent to including sign-reversed copies of every pair).
- X: average r across the two directions, remove its projection on the
  two similarly averaged channels, broadcast equally to both directions.
  Opposite corrections that only favor a document have zero target.
- N: X with one random sign per rectangle before projection, seed 11103.
- A: X with the two contextual sketches zeroed (L1.9 ablation).

Use 64 full-batch AdamW steps at 0.002, seeds 41/43/47, no checkpoint
selection. Measure the actual projection of the learned changes too:
orthogonal targets do not guarantee orthogonal predictions.
For the matched radial control use the scalar least squares projection
of each learned vector on its own original vector. Requantize before use.
Whole-catalog evaluation: frozen at original and calibrated weight,
X/U/O/N/A and radial X on the separate ESCI panel; calibrated baseline,
X and radial X on WANDS. Exclude train, L1.4 and L1.10 query groups from
the new test; exclude normalized titles used in the crossed pool.
This is a task-specific contrast set, not an unbiased sample of deployment.
