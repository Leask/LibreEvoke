# ii42 M310 Surface Taxonomy And Policy Report

Date: 2026-06-18

## Status

M310 is still below the full15 dense baseline, but the failure mode is now
clearer. The primary blocker is not raw candidate admission. On the available
M310 posting surfaces, relevant documents usually enter the candidate pool, but
the final scorer fails to keep them high enough.

The current full15 dense gap snapshot is:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.7092 | 0.6670 | 0.5874 | 0.4318 |
| Best M310 | 0.6831 | 0.6276 | 0.5477 | 0.3973 |
| Gap | -0.0260 | -0.0394 | -0.0397 | -0.0346 |
| Raw SAE | 0.6436 | 0.5979 | 0.5122 | 0.3656 |
| Raw posting score | 0.6335 | 0.5576 | 0.4773 | 0.3374 |

Best M310 is meaningfully better than raw SAE and raw posting score, but still
does not close the dense ranking gap.

## Evidence Surfaces

The root-cause pass used preserved M310B posting surfaces:

```text
/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/fiqa_all_official_clean/cache_hit
/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/scidocs_all_official/cache_hit
/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/scifact_all_official_clean/cache_hit
/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/nfcorpus_all_official_clean/cache_hit
/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/trec_covid_all_official_clean/cache_hit
/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/nq_q200_official/cache_hit
```

Local copies of generated reports are under:

```text
/Volumes/Betty/Tmp/ii42-m310-surface-taxonomy-v1
/Volumes/Betty/Tmp/ii42-m310-policy-sweep-v1
```

Scripts:

```text
scripts/research_sae_m310_surface_taxonomy.py
scripts/research_sae_m310_policy_sweep.py
scripts/research_sae_m310_latent_bm25_canary.py
```

## Root Cause

Across the six checked surfaces:

| Scope | Rows | Candidate-hit rows | Candidate-hit rate |
| --- | ---: | ---: | ---: |
| Six-surface taxonomy | 2,521 | 2,437 | 0.9667 |

The focus-policy failure buckets were:

| Cause | Count | Interpretation |
| --- | ---: | --- |
| `hit_top_rank` | 1,776 | Already solved by current policy. |
| `hit_but_low_rank` | 483 | Candidate exists, but scorer ranks it too low. |
| `relevant_has_both_evidence_but_ranked_out` | 97 | Evidence exists in multiple sources, but final score loses it. |
| `candidate_miss` | 84 | True candidate-generation miss. |
| `sae_hit_suppressed` | 41 | SAE has the hit, final policy suppresses it. |
| `bm25_hit_suppressed` | 20 | BM25 has the hit, final policy suppresses it. |
| `sae_evidence_ranked_out` | 10 | SAE evidence exists but not in top rank. |
| `latent_hit_suppressed` | 9 | Latent score has the hit, final policy suppresses it. |
| `bm25_evidence_ranked_out` | 1 | BM25 evidence exists but not in top rank. |

The exact conclusion is:

- Candidate generation is not the dominant blocker on these surfaces.
- The dominant loss is top-rank scoring/admission.
- Raw `posting_score` is not strong enough as a final score.
- Latent BM25-style atom scoring is useful, but it needs BM25 and raw SAE source
  scores kept as separate normalized evidence channels.

## Per-Surface Snapshot

| Surface | Rows | Candidate-hit rate | Focus policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `fiqa` | 648 | 0.9614 | `bm25 + latent w0.35` | 0.7623 | 0.5250 | 0.4465 | 0.3850 |
| `scidocs` | 1,000 | 0.9670 | `bm25 + latent w0.50` | 0.4565 | 0.3601 | 0.2054 | 0.1442 |
| `scifact` | 300 | 1.0000 | `bm25 + latent w0.35` | 0.9767 | 0.7608 | 0.7910 | 0.7485 |
| `nfcorpus` | 323 | 0.9288 | `bm25 + latent w0.50` | 0.3197 | 0.5398 | 0.3419 | 0.1604 |
| `trec-covid` | 50 | 1.0000 | `bm25 + latent w0.35` | 0.1558 | 0.9500 | 0.8500 | 0.1235 |
| `nq_q200` | 200 | 0.9850 | `bm25 + latent w0.35` | 0.9425 | 0.4753 | 0.5113 | 0.4595 |

`trec-covid` has low Recall@100 because each query has many relevant documents;
top-rank metrics are already strong. It should not drive representation changes.

## Policy Sweep

The targeted adjustment tested runtime-safe fixed policies over the same
candidate surfaces. Each policy combines normalized source scores:

```text
score = latent_weight * latent_binary_bm25
      + bm25_weight * bm25
      + sae_weight * sae
```

### Train FIQA/SciDocs/SciFact/NFCorpus, Validate NQ/TREC

Best train policy:

```text
lin_latent1_bm250p75_sae1
```

| Split | Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| Train baseline `sae` | `sae` | 0.5785 | 0.4722 | 0.3551 | 0.2829 |
| Train baseline `latent` | `latent_binary_bm25` | 0.5735 | 0.4618 | 0.3475 | 0.2760 |
| Train best | `latent1 + bm25.75 + sae1` | 0.5963 | 0.4900 | 0.3748 | 0.2995 |
| Validation baseline `sae` | `sae` | 0.7578 | 0.5516 | 0.5607 | 0.3728 |
| Validation best-train | `latent1 + bm25.75 + sae1` | 0.7857 | 0.5720 | 0.5826 | 0.3946 |

### Train NQ/TREC, Validate FIQA/SciDocs/SciFact/NFCorpus

Best train policy:

```text
lin_latent1p25_bm250p75_sae0p5
```

| Split | Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| Train baseline `sae` | `sae` | 0.7578 | 0.5516 | 0.5607 | 0.3728 |
| Train baseline `latent` | `latent_binary_bm25` | 0.7722 | 0.5421 | 0.5529 | 0.3699 |
| Train best | `latent1.25 + bm25.75 + sae.5` | 0.7857 | 0.5716 | 0.5844 | 0.3937 |
| Validation baseline `sae` | `sae` | 0.5785 | 0.4722 | 0.3551 | 0.2829 |
| Validation best-validation | `latent1 + bm25.75 + sae1` | 0.5963 | 0.4900 | 0.3748 | 0.2995 |

Both directions converge to the same policy family:

```text
latent_binary_bm25 weight: 1.0 to 1.25
BM25 weight: 0.75
SAE source weight: 0.5 to 1.0
```

This is stronger evidence than a single-dataset tuned profile, because the
policy survives a reverse holdout split.

### Six-Surface Candidate Selfcheck

After narrowing the grid to the cross-holdout policy family, the same six
available surfaces were evaluated together.

| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lin_latent1_bm250p75_sae1` | 0.6151 | 0.4981 | 0.3954 | 0.3089 | 0.8281 |
| `lin_latent1p25_bm250p75_sae1` | 0.6151 | 0.4971 | 0.3940 | 0.3081 | 0.8261 |
| `lin_latent1p25_bm250p75_sae0p5` | 0.6147 | 0.4969 | 0.3939 | 0.3074 | 0.8255 |
| `lin_latent1_bm250p75_sae0p5` | 0.6143 | 0.4958 | 0.3938 | 0.3058 | 0.8242 |
| `max_semantic_bm250p75` | 0.6089 | 0.4900 | 0.3889 | 0.3010 | 0.8141 |
| `sae` | 0.5963 | 0.4801 | 0.3755 | 0.2918 | 0.7905 |
| `latent_binary_bm25` | 0.5932 | 0.4697 | 0.3679 | 0.2853 | 0.7763 |
| `posting_score` | 0.5394 | 0.4231 | 0.3269 | 0.2446 | 0.6898 |
| `bm25` | 0.4641 | 0.3592 | 0.2701 | 0.1974 | 0.5746 |

The best fixed policy improves over raw SAE by `+0.0188` Recall@100,
`+0.0180` MRR@20, `+0.0199` NDCG@10, and `+0.0171` MAP@100 on this
six-surface selfcheck.

## Current Decision

Do not restart Stage A or train a new atom model based on this evidence.

The first targeted adjustment has been landed in the M310 evaluator:

```text
lin_latent1_bm250p75_sae1
lin_latent1p25_bm250p75_sae0p5
```

Smoke validation on the existing NFCorpus surface passed. The new evaluator
metrics were:

| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `sae` | 0.3045 | 0.5253 | 0.3167 | 0.1404 |
| `latent_binary_bm25` | 0.3009 | 0.5035 | 0.3045 | 0.1364 |
| `bm25_plus_latent_binary_bm25_additive_w0p5` | 0.3197 | 0.5398 | 0.3419 | 0.1604 |
| `lin_latent1_bm250p75_sae1` | 0.3228 | 0.5398 | 0.3389 | 0.1581 |
| `lin_latent1p25_bm250p75_sae0p5` | 0.3246 | 0.5379 | 0.3413 | 0.1601 |

This is a controlled scoring-profile adjustment, not a new model claim.

The next targeted adjustment sequence should be:

1. Promote the `latent + BM25 + SAE` fixed policy family into the M310 evaluator
   as an explicit candidate policy. This is now implemented.
2. Run official full-matrix evaluation where preserved surfaces exist.
3. Regenerate missing posting surfaces with `KEEP_SURFACES=1` or shard-level
   policy evaluation for large datasets.
4. If the fixed policy closes a meaningful part of the dense gap, freeze it as
   the M310B default scoring profile.
5. If the fixed policy improves but remains short, train a small runtime-safe
   scorer using the same three normalized evidence channels plus rank/fanout
   features. That should be the next training surface, not another atom encoder
   restart.

## Open Items

- Large surfaces are still incomplete for some of the worst dense-gap datasets:
  `climate-fever`, `dbpedia-entity`, `hotpotqa`, `fever`, `cqadupstack`, and
  `msmarco`.
- Full15 promotion must wait for those surfaces or for an equivalent
  shard-level evaluator that does not require materializing every surface in one
  file.
- The local BEIR15 PostgreSQL database is now available for exact examples and
  BM25/dense verification, but the M310 SAE policy still depends on M310 posting
  surfaces until the SAE payload is queryable inside the database.
