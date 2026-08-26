# Static Semantic Index-Pruning Closure

Date: 2026-08-26

## Decision

This offline closure is superseded in part by the native A/B in
[Index-Time Semantic Alpha-Mass Native A/B](index-time-alpha-mass-native-ab-2026-08-26.md).
No complete-term DF rule justifies changing the II42 product publisher, but
document alpha-mass pruning is now retained as an approximate fast-profile
candidate rather than closed.

The useful new result is occurrence-level, document-centric alpha-mass
pruning. It transfers from the four development corpora to the unseen SciDocs
surface and is safer than deleting complete high-DF terms. However, the frozen
P2 b1.125 surface already applies a strong fixed per-document semantic budget,
so a second pruning pass has little aggregate work left to remove. A bounded
publisher reconstructed from the full semantic source saves only 2.1% of
query-weighted posting touches at the best conservative operating point. More
aggressive settings save at most 15.0% in the offline touch model. Native
product-route evaluation later showed that this model understated accelerator
benefits: `alpha=0.50` reduced hot p50 by 8.48% on full FiQA and 15.03% on a
500K PubMed scale surface.

The bit-exact gate is not part of this decision. Approximate retrieval is
allowed when its quality loss is measured and compensated by a material native
latency or resource reduction. The offline touch model alone looked weak; the
later native product-route result is the authority for retaining the candidate.

## Question

Can high-DF semantic cost be removed while publishing the index, without
retraining the encoder?

The answer for the current representation is limited:

- complete-term deletion is unsafe because high-DF atoms still carry
  document-specific impact;
- occurrence-level pruning is valid and can be applied at publication time;
- the current fixed-budget surface limits the remaining occurrence-level
  reduction, but native accelerator locality amplifies the surviving gain;
- larger gains still require either a different representation or corpus-DF-aware
  training, not another global DF threshold.

## Prior Evidence Matrix

| Line | Evidence | Decision |
| --- | --- | --- |
| Global DF blacklist | FIQA DF75% gave O@100 0.9657; DF50% gave 0.9315 | Closed; DF is a cost signal, not a safe deletion rule |
| Query-aware term budget | 1% error budget reduced decoded work 10.4% but improved latency only 3-5% | Closed as a primary product route; fixed planning/decode costs dominate |
| Centered high-DF exceptions | Approximately 99% of occurrences remained exceptions | Closed; no sparse constant background exists in the current output |
| Fixed per-term impact/DF caps | Quality degraded before work reduction became material | Closed |
| Exact impact ordering | M1569 saved only 0.07-0.17% entries because semantic impacts are flat | Closed |
| Utility/DF selectors | M320/M321 and M1932 did not transfer beyond the impact baseline | Closed |
| DF-FLOPS canary | M1518 identified the correct corpus-level pressure, but universal semantic latents remained active across the corpus | Training evidence retained; not an index-time solution |
| Essential-term MaxScore | Exact and quality-budgeted executors saved about 9-11% postings but doubled NFCorpus latency | Closed for the current implementation and surface |
| Block/superblock pruning | Current BMP stores 16-document block and 256-document superblock bounds and skips both levels | Already implemented; not a missing engine feature |
| Geometry/SEISMIC route | Fast geometry did not preserve enough exact or qrels recall on the hard large-corpus surfaces | Retained only as an explicit approximate accelerator, not a DF cure |

## Literature Boundary

[Static Pruning Across Sparse Retrieval Regimes](https://arxiv.org/abs/2608.16309)
reports that index-side document and posting-list pruning transfers across an
exhaustive engine, BMP, and SEISMIC. Its BMP result is especially relevant:
document alpha-mass pruning shortens lists, tightens block bounds, and provides
about 1.2-1.4x latency improvement at a 34-36% index reduction. It also reports
that document pruning is safer than query pruning for sparse-query encoders.

That result motivated the only previously untested index-time control in this
closure: document alpha-mass pruning applied to the semantic namespace while
leaving lexical postings exact.

The magnitude does not transfer directly to II42. The paper starts from a much
less pruned representation. P2 b1.125 already retains only 49.3% of the full
semantic source in FiQA, 62.4% in ArguAna, 87.3% in NFCorpus, and 84.0% in
SciFact. A second document-centric pass therefore operates after much of the
easy mass has already been removed.

[DF-FLOPS](https://arxiv.org/abs/2505.15070) supports the next-model conclusion:
ordinary per-document sparsity does not control corpus term DF, while a
corpus-aware regularizer can selectively suppress high-DF activations during
training. It is relevant only after this index-time closure; it does not make
complete-term deletion safe for an already-trained checkpoint.

[Dynamic Superblock Pruning](https://arxiv.org/abs/2504.17045) does not identify
a missing II42 structure. The current BMP authority already publishes term-local
superblock and child-block min/max impacts and performs conservative two-level
skipping. Historical II42 experiments also found that exact coordinate and
centroid bounds are too loose when learned sparse documents within a physical
range are not geometrically cohesive.

## Experimental Contract

The audit is implemented by
`scripts/audit_static_index_pruning.py` and covered by
`tests/test_audit_static_index_pruning.py`.

The contract is deliberately not bit exact:

- lexical postings remain unchanged;
- only semantic document occurrences are pruned;
- quality is measured with NDCG@10, MAP@100, Recall@100, MRR@20, O@10, and
  O@100;
- work is measured with semantic postings, total postings, and
  query-frequency-weighted posting touches;
- four M1933 selection corpora are the development surface;
- SciDocs is held out as an unseen transfer surface;
- no dataset-specific threshold is selected;
- the capped method computes alpha mass from the full semantic source but never
  publishes more semantic occurrences for a document than frozen P2 b1.125.

The capped form is:

```text
for each document d:
    order semantic occurrences by descending absolute impact
    retain the shortest prefix carrying alpha of document mass
    cap retained count at the existing P2 b1.125 count for d
```

This is an index-publication transform. It requires no query-time policy and no
additional lifecycle authority.

## Results

### Conservative frontier

The table aggregates FiQA, ArguAna, NFCorpus, SciFact, and unseen SciDocs.
Posting and touch ratios are weighted by their actual counts; metric deltas are
unweighted corpus macro averages.

| Capped document AM | Semantic postings | Total postings | Query touches | NDCG@10 delta | MAP@100 delta | Recall@100 delta | MRR@20 delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.95 | 0.9896 | 0.9945 | 0.9985 | +0.000048 | +0.000236 | +0.000235 | +0.000328 |
| 0.75 | 0.9153 | 0.9551 | 0.9792 | -0.000546 | -0.000717 | -0.002749 | -0.001058 |

AM 0.95 is quality-neutral but removes only 0.15% of query-weighted work. AM
0.75 looks attractive in an unweighted corpus table, but its actual aggregate
touch reduction is only 2.08%. The large FiQA and ArguAna workloads are already
near their P2 fixed caps and remain at 0.9976 and 0.9989 of baseline touches.

The most important row-level failure at AM 0.75 is SciFact Recall@100
(-0.008333). This remains unacceptable even after removing bit-exact overlap as
a gate.

### Aggressive frontier

| Capped document AM | Semantic postings | Total postings | Query touches | NDCG@10 delta | MAP@100 delta | Recall@100 delta | MRR@20 delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.6138 | 0.7955 | 0.8500 | -0.007746 | -0.006466 | -0.006411 | -0.011881 |
| 0.55 | 0.6949 | 0.8385 | 0.8870 | -0.005473 | -0.004434 | -0.004658 | -0.009939 |
| 0.60 | 0.7770 | 0.8820 | 0.9227 | -0.003377 | -0.002856 | -0.002115 | -0.007492 |
| 0.65 | 0.8352 | 0.9128 | 0.9475 | -0.002911 | -0.002619 | -0.001725 | -0.006548 |
| 0.70 | 0.8782 | 0.9355 | 0.9651 | -0.002657 | -0.002741 | -0.002195 | -0.005601 |

The best work reduction is 15.0%, not the 34-82% reductions reported from less
pre-pruned indexes. Historical II42 same-engine evidence shows that removing
10.4% logical work yielded only about 3-5% latency improvement because metadata,
block planning, candidate accumulation, and final scoring remain. The aggressive
frontier therefore cannot plausibly produce a transformative PubMed or ArXiv
latency reduction, while its MRR and worst-row losses are already material.

### High-DF interpretation

Document alpha mass does shorten some high-DF posting lists, but it does not
preferentially erase the hottest terms. High-impact occurrences in those terms
are often retained at a higher fraction than lower-DF terms. This confirms the
earlier centered-exception result: common terms are not a rank-invariant
constant. Their per-document residual remains useful and dense.

The correct unit is therefore an occurrence, not a term. The current model does
not expose enough low-utility occurrences beyond the existing P2 budget to make
a second static transform valuable.

## Revised Product Recommendation

1. Keep the current publisher default at `alpha=1.0`.
2. Retain `alpha=0.50` as a research fast-profile candidate for a fixed-policy
   broader native qrels matrix.
3. Do not expose it as a stable product option until broader quality and
   fallback-tail gates pass.
4. Do not add a global DF blacklist, per-term DF cap, or a second
   static-pruning lifecycle.
5. For a next model, make corpus DF/load a first-class training objective.

## Stop Rule

Index-time DF pruning for the current P2 representation should not admit any
additional method unless it demonstrates all of the following before native
implementation:

- at least 20% aggregate query-weighted touch reduction on the five-corpus
  matrix;
- macro NDCG@10 loss no worse than 0.008 and macro MRR@20 loss no worse than
  0.012 on the fixed broader matrix;
- no catastrophic individual-row Recall@100 loss;
- the same global policy transfers to an unseen corpus;
- a same-binary native A/B confirms a material hot-latency reduction rather
  than only an offline posting-count reduction.

The offline frontier did not meet these conditions, but the native A/B did meet
the physical-work and latency parts on FiQA, held-out SciDocs, and PubMed 500K.
The remaining unmet condition is broader qrels validation. The final conclusion
is therefore "retained candidate, not default", not "index-time route closed".
