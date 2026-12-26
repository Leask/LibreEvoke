# L1.10: teach decisions, not teacher scores

Protocol frozen before fitting. No teacher, reranking or candidate features at serving.
Use L1.9's 3,328-parameter impact network, same ±25% change, Q64/D384
FP16, same alpha and lexical scorer. No architecture or data volume sweep.

## FIT only

Use the same 1,536 ESCI queries and 20 candidates. Keep pairs with different
human grades and both judged. A high-grade document is always the preferred
one, irrespective of the teacher. Normalize query mass equally, skipping
empty queries. Score the final hybrid margin in units of L1.9 FIT scale.
Optimize a Huberized hinge on the shortfall from +0.25 units: derivative
saturates for deficits above 0.25; adequate margins need no correction.
The target is about 1/16 of a typical FIT semantic score SD. Recompute the
student gap each update; fix eligibility and priority at baseline. No mining
from the test set. Keep seeds 41/43/47, AdamW 0.002, 6 epochs, batches of 64.

- U: equal weight within a query.
- B: add static priority proportional to grade gain difference times absolute
  change in top-10 discount on swapping baseline ranks inside the FIT slate,
  with 20% uniform mass. This is not dynamic LambdaRank or a global nDCG loss.
- G (primary): B times 2 for teacher agreement or 0.5 otherwise, renormalized.
- S: G with agreement flags shuffled within ordered human grades, baseline
  gap buckets and top-10 participation. Check the actual number changed.
- D: B with the native query side frozen at fit and at retrieval.
- V: B inversely weighted by local sensitivity to independent query and
  document impact perturbations, clipped to [0.5, 2] relative to the median.
  This is a first-order preconditioner, not the parameter gradient norm.

On FIT compare finite-step projected optimization of independent occurrence
versus shared product scalar changes within ±25%, and neural-head corrections.
These see the labels, do not report as retrieval quality or proven optima.

## Decision

After lock, score the whole catalog, no shortlist; no test-based checkpoint or
seed selection. Include the frozen reference and L1.9 H/T. New-to-L1.9 panel:
seed 11001, 2,048 grouped US test queries outside all small US train groups
and all L1.4 benchmark groups. Use union of their judged products, same title
truncation as L1.4. Frozen encoding allowed before lock, no grades. Report product
overlap, not a claim of unseen documents or a blind external benchmark. Also
check the original ESCI and WANDS catalogs. Gains, tie order and query bootstrap
match L1.9. Report paired changes, Recall@100 and strict Exact. No claims of
production latency, beating dense, or generalization beyond these tests.

Require primary G hybrid nDCG@10 on new queries >= +0.003 over native with
positive 95% paired lower endpoint and positive seeds; also beat B and S
with positive paired lower endpoints; no mean loss vs native on prior ESCI or
WANDS; Recall@100 regression at most 0.002 on every panel; no change in nominal
posting work. Other arms are diagnostic only. No post-hoc substitution.
