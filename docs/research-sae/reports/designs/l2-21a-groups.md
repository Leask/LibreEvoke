# L2.21a: grouped human competitors for a sparse encoder

[Series](l2-series.md) · [L1.2](../l1-2-rank.zh.md) · [L2.12](../l2-12a-breadth.zh.md) · [L2.15](../l2-15a-wins.zh.md) · [Pool](l2-17a-merge.md) · [Compression decision](../l2-20a-joint.zh.md)

**Before any gradient.** L2.20 terminates the allocation family. Return to uncompressed mSlideOn Q64/D348, train the two actual matrices, not static multipliers or an oracle. A + B form a single training bank; its ordering, grading and evaluation complement were fixed in L2.15 and L2.17. Same prior calibrations and full exposed JP FIT. No DEV or seals. Not confirmation.

[Training Dense Retrievers with Multiple Positive Passages, §§3–6](https://arxiv.org/abs/2602.12727) contrasts positive allocation objectives for dense encoders. Its LSEPair aggregates all positive-negative exponentials before taking a logarithm. We test a graded extension; their data and results are not evidence of transfer here. Unlike L1.2 (candidate reranking / multi-positive CE) and L2.15 (each strict edge or signed win), break a slate into **disjoint sets of strict edges**. For each occupied grade above the minimum, let P be every item at that grade, N all items strictly below it. Omit higher grades from that event. Equal weight per query then per event; no comparison within a tie. This includes every strict judgment exactly once. Preflight counts: A and B contain 325 and 311 events, 284 and 274 with multiple positives. Out of 34,828 strict pairs, 34,133 are in these multi-positive events.

## Intervention

Raw deployed hybrid scores z, fixed BM25 and semantic scales. For one event let t_i = logsumexp(z_N) − z_i, i in P. Test:

- Group: softplus(logsumexp(t)). Equivalently log(1 + sum over edges exp(z_neg − z_pos)). The within-event positive gradient allocation is softmax(−z_P), negatives softmax(z_N). Concentrates training on high-scoring lower grades and the weakest member of a tied better grade, without asking positives to beat each other.
- Single: mean softplus(t_i), the exact expected loss for choosing one uniform positive against all N, excluding other positives. Do not claim this is the same gradient as Group.
- Edge: mean softplus(z_neg − z_pos) in each event, with identical query and event weights.
- Sham: Group with human grades independently permuted once within every training slate, RNG 22101 in natural A then B order. Same counts.
- zero: frozen b01, including replay of vm1701. Controls are not candidates.

All four fits from zero, same unmodified lexical channel. Use b01 and w1501 fingerprints, projected cumulative gradients, full Wo and lift updates as in L2.15, 398 slates once in A then B order, four per step (last two), 100 steps, same endpoint radii, linear radius schedule, seed 22021. No checkpoint selection. Single free GPU0, exclusive lock, no online teacher, no assumed negative outside lists. Record direct training endpoints on true labels and weak-positive coverage (fraction of events where every strict positive beats every negative, equality counts half). Check small synthetic equivalents and slopes first. Preserve frozen scores of both A and B and verify b01 code replay for **all** original batch boundaries before accepting test artifacts.

Use the same 1,138-query, 18,810-title historical remainder as L2.17, with 783 strict lists. Evaluate every row and full remaining pool known-E@100; no imputations. Report event coverage on all informative queries as a mechanism measurement, and tied nDCG@10 on all lists as primary. Paired bootstrap by query 4096 draws seed 22001. Require Group nDCG gains >=.001 vs zero, Edge, Single and Sham with positive lower bound vs zero, positive event coverage gain vs Edge and zero, strict accuracy and known E changes >=−.002 vs zero, posting count and mean/p95 combined visits <=1.02x zero. No replacement by best control. If fit does not transfer, no loss tuning; shift to **new evidence** rather than local objective edits. Even a pass requires independent training seeds, broader domains, real costs and all series gates.
