# Index-Time Semantic Alpha-Mass Native A/B

Date: 2026-08-26

## Decision

Retain document alpha-mass pruning as an approximate II42 fast-profile
candidate. Do not promote it as the default publisher yet.

The previous offline closure underestimated this route. A native same-binary
A/B with the current product accelerator shows that `alpha=0.50` removes enough
semantic occurrences to tighten cluster selection, reduce forward reads, and
improve hot latency at scale. The gain is not visible through the page-native
TaaT route, so posting-touch estimates alone were not an adequate product
decision surface.

The method is not a complete-term DF blacklist. It removes low-impact
occurrences independently inside each document field while retaining lexical
postings and the current per-document semantic budget. It therefore shortens
high-DF semantic lists without asserting that any globally frequent atom is
useless in every document.

## Native Contract

The isolated branch adds a hidden A/B control,
`ii42.test_build_semantic_document_alpha_mass`, whose default is `1.0`.
It is startup-fixed so initial and eventual publication cannot silently use
different values inside one cluster.
For each document field, the publisher:

1. sorts semantic occurrences by descending positive impact;
2. retains the shortest prefix carrying the configured fraction of the field's
   semantic mass;
3. caps that prefix by the existing semantic posting budget;
4. restores term order before publication.

The same transform is applied to initial publication and eventual semantic
completion. Lexical postings, root authority, accelerator publication, WAL,
retirement, and reclamation are unchanged. No query-time policy or second
lifecycle is added.

All native runs used a fresh local PostgreSQL 18 cluster and staged II42 binary.
Twenty Azure runtimes on port `8042` performed only document encoding. Existing
local databases, Shadow, Elm, and the main worktree were not modified.

## Scale Ladder

### Product accelerator

| Surface | Profile | Index bytes | p50 | p95 | NDCG@10 | Recall@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FiQA 57.6K, 648 official queries | 1.00 | 318.2 MB | 24.12 ms | 26.65 ms | 0.32863 | 0.62308 | 0.40775 |
| FiQA 57.6K, 648 official queries | 0.50 | 293.6 MB | 22.08 ms | 24.29 ms | 0.34060 | 0.63885 | 0.42417 |
| SciDocs 2K, 100 held-out queries | 1.00 | 66.7 MB | 11.80 ms | 12.98 ms | 0.45847 | 0.73000 | 0.69424 |
| SciDocs 2K, 100 held-out queries | 0.50 | 63.5 MB | 11.32 ms | 12.13 ms | 0.45453 | 0.74600 | 0.70676 |
| PubMed 500K, 50 self queries | 1.00 | 3.699 GB | 45.57 ms | 57.37 ms | 0.95861 | 1.00000 | 0.95167 |
| PubMed 500K, 50 self queries | 0.50 | 2.958 GB | 38.72 ms | 48.95 ms | 0.96000 | 1.00000 | 0.95444 |

Relative native effects for `alpha=0.50`:

| Surface | Index bytes | p50 | p95 | Clusters / refs | Scored docs | Forward bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FiQA | -7.72% | -8.48% | -8.83% | -16.15% | -2.11% | -13.23% |
| SciDocs | -4.73% | -4.06% | -6.56% | -35.11% | -7.98% | -28.45% |
| PubMed 500K | -20.03% | -15.03% | -14.68% | -42.01% | -9.17% | -16.64% |

The larger corpus produces the largest gain. Forty-nine of fifty PubMed scale
queries were faster. The remaining query safely fell back to TaaT and retained
its relevant document, but its latency increased from approximately 36 ms to
68 ms. This fallback outlier must be included in any future broad latency gate.

PubMed uses deterministic title self-queries and is a scale/physical-cost
surface, not an independent retrieval-quality benchmark. FiQA is the strongest
quality evidence. SciDocs is held out from the earlier four-corpus selection
surface, but its local fixture contains 2,000 documents rather than the full
official corpus.

### Fixed shared15 transfer matrix

The same `alpha=0.50` profile was then evaluated without per-dataset tuning on
all fifteen available shared fixtures. These are qrels-bearing, deterministic
sampled-corpus rows, not full official BEIR corpora.

| Dataset | p50 | p95 | NDCG@10 delta | MAP@100 delta | Recall@100 delta | MRR@20 delta | Index bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArguAna | -0.92% | -3.98% | +0.03622 | +0.04689 | +0.01000 | +0.04724 | -3.81% |
| Climate-FEVER | -4.97% | -5.70% | +0.02205 | +0.01799 | -0.00667 | +0.02159 | -4.54% |
| CQADupStack | -1.73% | -3.27% | +0.00099 | +0.01160 | -0.00035 | +0.01919 | -3.32% |
| DBPedia | +3.23% | -0.18% | -0.00576 | -0.00238 | +0.00112 | -0.00843 | -0.55% |
| FEVER | -4.08% | +1.10% | -0.00211 | -0.00417 | +0.00000 | +0.00000 | -4.65% |
| FiQA | -3.73% | -5.55% | +0.00024 | -0.00532 | +0.00000 | -0.01241 | -3.08% |
| HotpotQA | -2.91% | -3.01% | +0.00000 | -0.00045 | +0.00000 | +0.00000 | -0.70% |
| MSMARCO | -6.81% | -3.70% | -0.00006 | -0.00056 | +0.00023 | +0.00000 | -0.27% |
| NFCorpus | -3.36% | -3.00% | -0.01091 | -0.01291 | -0.02053 | -0.01898 | -8.21% |
| NQ | -1.76% | -4.83% | +0.00000 | +0.00011 | +0.01000 | +0.00000 | -1.48% |
| Quora | -1.11% | -1.61% | +0.00007 | +0.00012 | +0.00000 | +0.00000 | -0.09% |
| SciDocs | -4.88% | -5.89% | -0.00394 | +0.00193 | +0.01600 | +0.01252 | -4.73% |
| SciFact | -3.45% | -1.81% | -0.00862 | -0.01140 | -0.00200 | -0.01048 | -7.60% |
| TREC-COVID | -17.20% | -15.96% | +0.01659 | +0.00424 | -0.00161 | -0.01000 | -14.84% |
| Webis-Touche | -4.68% | -5.35% | -0.00385 | +0.00449 | +0.00249 | -0.01020 | -4.82% |
| **Macro** | **-3.89%** | **-4.18%** | **+0.00273** | **+0.00335** | **+0.00058** | **+0.00200** | **-4.18%** |

Across 1,342 queries, 995 were faster. Query-weighted accelerator clusters and
document references fell by 23.3%, forward bytes by 22.1%, scored documents by
4.9%, and owned accelerator bytes by 25.8%. Mean cross-profile overlap was
0.868 at top 10 and 0.869 at top 100.

The macro result passes the declared approximate budget, but NFCorpus is an
important counterexample: NDCG@10 fell 0.01091, Recall@100 0.02053, and MRR@20
0.01898 while p50 improved only 3.36%. DBPedia also became 3.23% slower at p50
despite slightly less physical work. This rules out a universal default change.
It does not erase the material large-root gain; it defines the profile as an
explicit speed/quality trade rather than an automatic replacement.

### Lifecycle closure

The existing convergent SAE lifecycle smoke was run with the same hidden
`alpha=0.50` publication profile and passed all 70 gates. This covered initial
publication, immediate lexical visibility, eventual semantic completion,
insert/update/delete, stale-version rejection, crash recovery, restart,
reindex, derived accelerator invalidation/republication, and storage/RSS
plateau behavior. The candidate therefore does not require a second mutation
or maintenance lifecycle.

### Exact TaaT control

On full FiQA, the page-native exact TaaT route changed from 28.52/30.92 ms
p50/p95 to 28.39/31.08 ms. This is effectively flat despite a 12.30% reduction
in examined postings. The product gain therefore comes from tighter current
accelerator clusters and lower forward work, not merely decoding fewer TaaT
postings.

## Quality Boundary

The profile is approximate and materially changes rankings:

| Surface | O@10 mean / min | O@100 mean / min |
| --- | ---: | ---: |
| FiQA | 0.676 / 0.10 | 0.721 / 0.40 |
| SciDocs | 0.820 / 0.50 | 0.828 / 0.69 |
| PubMed 500K | 0.748 / 0.40 | 0.768 / 0.53 |

Bit identity is not an admission gate. The relevant question is whether the
declared retrieval-quality loss is stable and justified by native latency and
resource gains. FiQA improved all measured retrieval metrics. SciDocs traded a
`0.00394` NDCG@10 loss for `+0.016` Recall@100 and `+0.01252` MRR@20. These two
qrels surfaces are encouraging but insufficient for a default change.

## Recommendation

1. Keep `alpha=1.0` as the product default.
2. Retain `alpha=0.50` as the only index-time approximate fast-profile
   candidate from this research line.
3. The fixed shared15 transfer matrix passes the macro quality budget, but its
   NFCorpus row prevents promotion as a universal default.
4. If productized, expose it only as an explicit approximate index profile with
   the documented quality trade. Do not tune alpha per dataset.
5. Preserve deterministic product fallback and report fallback rate and tail
   latency. Do not hide slow fallback queries behind median-only reporting.
6. Do not run a full 7.9M PubMed rebuild merely to repeat the same scale trend;
   PubMed 500K already establishes physical scaling. A full rebuild becomes
   useful only after broader qrels validation admits the profile.

This result closes the immediate index-time exploration. The research question
has a positive but bounded answer: index-time occurrence pruning can reduce
current-model cost without retraining, but the aggressive profile is
corpus-sensitive. The next step, if requested, is product/API review for an
opt-in profile, not another DF threshold, alpha sweep, or query-time gate.

## Artifacts

```text
/Volumes/Betty/Tmp/ii42-alpha-mass-fiqa-full-a100-product.json
f1e288c095e049d997ecc243c653fcb17922b9d3a30a3cdca39cab86440c3c78

/Volumes/Betty/Tmp/ii42-alpha-mass-fiqa-full-a050-product.json
0154181ae0f34ab84c46aa767a193fe91cf98ddec28bb8584e878f0dad834fe6

/Volumes/Betty/Tmp/ii42-alpha-mass-scidocs2k-a100-product.json
9ba853990394fd1b21a9f7dd39486a77dce90e75dc5506b21e348bfeff761cb5

/Volumes/Betty/Tmp/ii42-alpha-mass-scidocs2k-a050-product.json
87219419f4fd1b3354c3793970b8797d4eff46098639a461eb3694ff5ad8a05e

/Volumes/Betty/Tmp/ii42-alpha-mass-pubmed500k-a100-product.json
d08bbb5a34ed201ac3768f1329163b1a9edd9666430f9283209b56171e5a379b

/Volumes/Betty/Tmp/ii42-alpha-mass-pubmed500k-a050-product.json
65f80321eb2c703d27c130dc167bf5ef1b6c96f869dba0c680f40ea27a1b89e0

/Volumes/Betty/Tmp/ii42-alpha-mass-shared15/manifest.sha256
30a2c9b4c01decaefc04501aed8785774679a5c2609e2414e5e9a3adb3438c23

/Volumes/Betty/Tmp/ii42-alpha-mass-lifecycle-a050-final.json
1d81b42684e65a8e300742f13735a806037d6eb1c20042fe2570a2755d148e10
```
