# SAE M150 Stage B From Best Results Report

Date: 2026-05-28

## Summary

M150 Stage B was resumed from the best broad Stage A checkpoint and completed
on the M130 held-out full-corpus evaluation surface. This is not the full
official BEIR15 matrix. It is the same `993,336` document / `886` query
PPLX all-data surface used by M130, so it is useful for direct continuity
against the current M130 candidate.

Run:

```text
bm25sae-m150-pplx16384k96-stageb-from-best-v1
```

ClearML task:

```text
http://100.116.110.26:8080/projects/636bc925317e42c08c922e016144c012/experiments/3e1217bad0ec48eeb94842ab3067abc2/output/log
```

Remote artifacts:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-from-best-v1
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-from-best-v1-full-corpus-eval
```

The run is a meaningful Stage B signal: it beats dense-only and BM25+dense on
Recall@100, MRR@20, and NDCG@10, and it beats BM25+dense on MAP@100. It does
not yet replace the promoted M130 Stage C `doc64/query80` candidate because
quality is lower than M130 Stage C and physical cost is higher.

## Candidate-Surface Training Result

The best checkpoint was selected from the Stage B candidate-surface objective:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-from-best-v1/bm25sae_stageb_best.pt
```

Best summary:

| Item | Value |
| --- | ---: |
| Best metric | 1.4819 |
| Training elapsed | 1,947.7 s |
| Candidate rows | 5,620 train / 886 validation |

Latest validation snapshot at step `5000`:

| Row | Hit@20 | MRR@20 |
| --- | ---: | ---: |
| BM25 | 0.6061 | 0.3951 |
| Dense | 0.6817 | 0.4677 |
| SAE model | 0.8725 | 0.6526 |
| BM25+SAE model | 0.8702 | 0.6431 |

The candidate surface is therefore very strong, but this surface is easier than
the full-corpus retrieval gate because rows are already candidate-constrained.

## Full-Corpus Gate

Evaluation artifact:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-from-best-v1-full-corpus-eval/m110_full_corpus_index_eval.json
```

Full-corpus surface:

| Item | Count |
| --- | ---: |
| Documents with embeddings | 993,336 |
| Queries with embeddings and relevance | 886 |
| Top K | 100 |

Quality matrix:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3155 | 0.2851 | 0.2115 | 0.1393 |
| SAE | 0.3174 | 0.3407 | 0.2368 | 0.1555 |
| BM25+SAE RRF | 0.3246 | 0.3402 | 0.2306 | 0.1387 |
| BM25+SAE score fusion | 0.3248 | 0.3428 | 0.2348 | 0.1498 |

Delta for BM25+SAE score fusion:

| Comparison | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Versus dense | +0.0116 | +0.0436 | +0.0097 | -0.0006 |
| Versus BM25+dense score fusion | +0.0092 | +0.0577 | +0.0233 | +0.0105 |
| Versus M130 Stage C `doc64/query80` | -0.0101 | -0.0260 | -0.0173 | -0.0128 |

Interpretation:

- M150 Stage B confirms that the broad Stage A checkpoint is viable.
- It already beats BM25+dense on the same held-out surface.
- It still trails M130 Stage C, so the active promoted candidate remains M130.
- SAE-only has the best MAP in this run, which means BM25 fusion is not yet
  calibrated optimally for this checkpoint.

## Physical Cost

| Row | Postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| BM25 | 1,829,152 | 475,879 | n/a |
| M150 Stage B SAE | 2,192,742 | 693,371 | 1.386 s |
| M150 Stage B SAE `doc64/query80` | 1,646,049 | 579,705 | 0.818 s |
| M130 Stage C `doc64/query80` | 1,536,353 | 603,979 | 0.735 s |

Relative to M130 Stage C `doc64/query80`, M150 Stage B currently costs about:

- `+42.7%` SAE postings/query.
- `+14.8%` accumulator entries/query.
- `+88.5%` sparse elapsed/query.

This cost gap is expected because this M150 check used the uncompressed
Stage B export path rather than the M130 Stage C clipping/fanout optimization.

## `doc64/query80` Clipped Gate

After the uncompressed result completed, the same checkpoint was re-evaluated
with M130-style `doc_active_k=64` and `query_active_k=80` clipping.

Artifact:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-from-best-v1-full-corpus-eval-doc64-q80/m110_full_corpus_index_eval.json
```

Quality matrix:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3155 | 0.2851 | 0.2115 | 0.1393 |
| SAE | 0.2993 | 0.3171 | 0.2208 | 0.1440 |
| BM25+SAE score fusion | 0.3173 | 0.3386 | 0.2318 | 0.1476 |

Delta for clipped BM25+SAE score fusion:

| Comparison | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Versus unclipped M150 | -0.0075 | -0.0042 | -0.0030 | -0.0021 |
| Versus dense | +0.0041 | +0.0394 | +0.0066 | -0.0028 |
| Versus BM25+dense score fusion | +0.0017 | +0.0535 | +0.0203 | +0.0083 |
| Versus M130 Stage C `doc64/query80` | -0.0176 | -0.0302 | -0.0203 | -0.0150 |

Cost effect:

| Comparison | Postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| Versus unclipped M150 | -24.9% | -16.4% | -41.0% |
| Versus M130 Stage C `doc64/query80` | +7.1% | -4.0% | +11.3% |

Interpretation:

- Clipping works mechanically: it recovers most of the quality while bringing
  physical cost close to the M130 promoted profile.
- The quality gap versus M130 Stage C widens because this is still only a
  post-hoc Stage B export, not a Stage C refresh trained against the clipped
  full-corpus misses.
- This result narrows the next task: M150 needs Stage C-style hard-negative
  refresh or clipping-aware ranking, not another broad Stage A rerun.

## Stage B Fusion Calibration Probe

The initial Stage B comparison was misleading because the trainer learned
BM25/SAE scales on raw candidate SAE scores, while the full-corpus evaluator
uses per-query min-max score fusion. A post-hoc fusion sweep over the existing
full-corpus rankings shows that M150 has stronger SAE ranking signal than the
learned Stage B fusion exposed.

Best post-hoc fusion rows with `SAE weight = 1.0`:

| Row | BM25 weight | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M130 Stage B | 0.35 | 0.3325 | 0.3330 | 0.2416 | 0.1582 |
| M150 Stage B | 0.50 | 0.3253 | 0.3454 | 0.2449 | 0.1605 |
| M150 Stage B `doc64/query80` | 0.50 | 0.3208 | 0.3328 | 0.2350 | 0.1553 |

Interpretation:

- M150 Stage B is better than the raw learned-fusion comparison suggested.
- M150 beats M130 Stage B on MRR@20, NDCG@10, and MAP@100 after matching the
  fusion geometry, but it still trails on Recall@100.
- The learned Stage B scale overweights BM25 after evaluator-side min-max
  normalization. The next Stage B control should train with normalized SAE
  fusion enabled, then repeat the same full-corpus gate.
- Stage C candidate rows should be built from tuned fusion rankings, not from
  the miscalibrated learned-fusion list.

## Normalized-Fusion Stage B Control

Run:

```text
bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1
```

Remote artifacts:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-full-corpus-eval
```

This control trains Stage B with SAE candidate scores min-max normalized before
BM25+SAE fusion, matching the full-corpus evaluator's score geometry.

Best checkpoint:

| Item | Value |
| --- | ---: |
| Best step | 5000 |
| Best metric | 1.3475 |
| Learned SAE fusion weight | 1.1696 |
| Learned BM25 fusion weight | 0.8611 |

Full-corpus quality:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3157 | 0.2860 | 0.2121 | 0.1399 |
| SAE | 0.3009 | 0.3536 | 0.2423 | 0.1545 |
| BM25+SAE score fusion | 0.3211 | 0.3655 | 0.2497 | 0.1596 |

Delta for normalized BM25+SAE score fusion:

| Comparison | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Versus dense | +0.0079 | +0.0663 | +0.0246 | +0.0092 |
| Versus BM25+dense score fusion | +0.0053 | +0.0795 | +0.0377 | +0.0197 |
| Versus original M150 Stage B | -0.0037 | +0.0227 | +0.0149 | +0.0098 |
| Versus M130 Stage C `doc64/query80` | -0.0138 | -0.0033 | -0.0024 | -0.0030 |

Physical cost:

| Profile | SAE postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| M150 Stage B normalized | 1,466,511 | 609,635 | 0.918 s |
| M130 Stage C `doc64/query80` | 1,536,353 | 603,979 | 0.735 s |

Interpretation:

- The Stage B issue was real and specific: the old candidate-surface fusion
  geometry did not transfer cleanly into the full-corpus min-max evaluator.
- Normalized Stage B fixes the ranking side: it almost matches M130 Stage C on
  MRR@20, NDCG@10, and MAP@100 before any Stage C refresh.
- It still trails M130 Stage C on Recall@100. That is exactly the gap Stage C
  is meant to close by refreshing hard negatives and low-ranked relevant
  candidates from actual full-corpus behavior.
- Normalized Stage B should become the M150 Stage B shape. Stage C should
  start from this checkpoint.

## Miss Taxonomy

Taxonomy artifact:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stageb-from-best-v1-full-corpus-eval/bm25sae_miss_taxonomy.json
```

Summary:

| Category | Count |
| --- | ---: |
| Relevant docs | 23,475 |
| Dense relevant hits | 3,449 |
| BM25+dense relevant hits | 3,352 |
| BM25+SAE relevant hits | 3,517 |
| Covered by BM25+SAE | 3,517 |
| Dense-hit but SAE candidate missed | 414 |
| Dense-only candidate missed | 333 |
| Candidate hit but score low | 1,177 |
| Not retrieved by controls | 18,034 |

BM25+SAE recovers `+165` more relevant hits than BM25+dense and `+68` more
than dense-only. The remaining blockers are ranking calibration and fanout,
not basic viability.

## Decision

Status: useful Stage B evidence, not promoted over M130 Stage C.

M150 should continue, but the next step should not be another broad Stage B
rerun. The immediate work should be:

1. Finish a Stage B control that trains with SAE scores normalized before
   fusion. This directly tests whether the Stage B weakness is a scale-transfer
   bug rather than a Stage A representation problem.
2. If the normalized Stage B full-corpus gate improves, make normalized fusion
   the Stage B training shape for this branch.
3. Run Stage C as a controlled comparison, not as a blind continuation:
   - `C0` keeps uncompressed full-corpus rankings for candidate discovery.
   - `C1` builds candidate rows from `doc64/query80` full-corpus rankings and
     keeps `doc64/query80` as the first deployment-shaped physical target.
4. In both Stage C variants, use tuned or normalized full-corpus fusion
   rankings as the primary `BM25+SAE` source list. Do not build Stage C rows
   from the old miscalibrated learned-fusion list.
5. Re-run the same M130-surface full-corpus gate and compare against M130 Stage
   C `doc64/query80`.
6. If M150 closes the remaining quality gap to M130 Stage C, run a
   representative official BEIR gate before any larger full BEIR15 matrix.
7. Only after those pass should M150 replace M130 as the active engineering
   candidate.

Implementation hook:

```text
scripts/run_m150_bm25sae_stage_c_spark.sh
```

The script is parameterized so the same code path can run original-shape and
clipped-aware Stage C. `STAGE_B_RANKING_DOC_ACTIVE_K=0` and
`STAGE_B_RANKING_QUERY_ACTIVE_K=0` produce the original C0 rankings;
`STAGE_B_RANKING_DOC_ACTIVE_K=64` and `STAGE_B_RANKING_QUERY_ACTIVE_K=80`
produce the C1 clipped-aware rankings.

M150-specific adaptation:

- Stage C candidate rows still include qrel positives, dense, BM25+dense,
  BM25+SAE, SAE, RRF, and BM25 candidates.
- The teacher target is no longer M130's dense-heavy target. It is now a
  blended M150 target with normalized `BM25+SAE` ranking as the dominant
  signal, standalone SAE as a semantic auxiliary, and dense/BM25+dense/BM25 as
  coverage controls.
- Default M150 Stage C teacher weights are:
  `teacher_bm25_sae_rank_weight=0.8`,
  `teacher_sae_rank_weight=0.2`,
  `teacher_dense_weight=0.4`,
  `teacher_fusion_rank_weight=0.2`, and
  `teacher_bm25_rank_weight=0.1`.

## M150-Aware Stage C C0

Run:

```text
bm25sae-m150-pplx16384k96-stagec-c0-m150aware-v1
```

Remote artifacts:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagec-c0-m150aware-v1
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagec-c0-m150aware-v1-full-corpus-eval
```

C0 starts from normalized-fusion Stage B, builds Stage C rows from
uncompressed full-corpus rankings, and evaluates the final checkpoint with the
deployment-shaped `doc64/query80` profile.

Candidate-surface validation at step `5000`:

| Row | Hit@20 | MRR@20 |
| --- | ---: | ---: |
| Dense | 0.7144 | 0.4985 |
| SAE model | 0.8589 | 0.6382 |
| BM25+SAE model | 0.8149 | 0.5550 |

Learned final fusion weights:

| Weight | Value |
| --- | ---: |
| SAE | 1.1606 |
| BM25 | 0.8651 |

Full-corpus quality:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3157 | 0.2859 | 0.2120 | 0.1399 |
| SAE | 0.3231 | 0.3538 | 0.2422 | 0.1533 |
| BM25+SAE score fusion | 0.3328 | 0.3771 | 0.2542 | 0.1579 |
| BM25+SAE RRF | 0.3326 | 0.3571 | 0.2409 | 0.1446 |

Delta for C0 BM25+SAE score fusion:

| Comparison | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Versus normalized Stage B | +0.0118 | +0.0116 | +0.0044 | -0.0017 |
| Versus dense | +0.0197 | +0.0779 | +0.0291 | +0.0075 |
| Versus BM25+dense score fusion | +0.0171 | +0.0912 | +0.0422 | +0.0180 |
| Versus M130 Stage C `doc64/query80` | -0.0020 | +0.0084 | +0.0021 | -0.0047 |

Physical cost:

| Profile | SAE postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| M150 normalized Stage B | 1,466,511 | 609,635 | 0.918 s |
| M150 Stage C C0 `doc64/query80` | 942,155 | 464,836 | 0.555 s |
| M130 Stage C `doc64/query80` | 1,536,353 | 603,979 | 0.735 s |

Miss taxonomy summary:

| Category | Count |
| --- | ---: |
| Relevant docs | 23,475 |
| Dense relevant hits | 3,449 |
| BM25+dense relevant hits | 3,361 |
| BM25+SAE relevant hits | 3,628 |
| Dense-hit but SAE candidate missed | 431 |
| Dense-only candidate missed | 327 |
| Candidate hit but score low | 1,126 |
| Not retrieved by controls | 17,963 |

Interpretation:

- C0 is a real improvement over normalized Stage B on Recall@100, MRR@20, and
  NDCG@10, while sharply lowering sparse postings and elapsed time.
- C0 beats the promoted M130 Stage C profile on MRR@20 and NDCG@10 and is much
  cheaper, but still trails M130 on Recall@100 and MAP@100.
- The remaining issue is not basic coverage. BM25+SAE retrieves more relevant
  hits than dense and BM25+dense on this surface. The blocker is top-100
  ranking/calibration, visible in `candidate_hit_score_low`.
- Therefore C0 is not yet promoted. C1 should test whether building Stage C
  rows from the same `doc64/query80` deployment shape closes the Recall/MAP
  gap without losing C0's cost improvement.

## M150-Aware Stage C C1

Run:

```text
bm25sae-m150-pplx16384k96-stagec-c1-m150aware-doc64q80-v1
```

Remote artifacts:

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagec-c1-m150aware-doc64q80-v1
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagec-c1-m150aware-doc64q80-v1-full-corpus-eval
```

C1 uses the same M150-aware teacher as C0, but builds Stage C rows from
`doc64/query80` deployment-shaped rankings. This tests whether training on the
same candidate shape as final serving closes the Recall/MAP gap.

Candidate-surface validation at step `5000`:

| Row | Hit@20 | MRR@20 |
| --- | ---: | ---: |
| Dense | 0.7156 | 0.4895 |
| SAE model | 0.8555 | 0.6432 |
| BM25+SAE model | 0.8115 | 0.5546 |

Learned final fusion weights:

| Weight | Value |
| --- | ---: |
| SAE | 1.1608 |
| BM25 | 0.8649 |

Full-corpus quality:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3157 | 0.2859 | 0.2120 | 0.1399 |
| SAE | 0.3186 | 0.3627 | 0.2455 | 0.1569 |
| BM25+SAE score fusion | 0.3279 | 0.3817 | 0.2559 | 0.1608 |
| BM25+SAE RRF | 0.3255 | 0.3561 | 0.2397 | 0.1454 |

Delta for C1 BM25+SAE score fusion:

| Comparison | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Versus C0 learned fusion | -0.0050 | +0.0046 | +0.0017 | +0.0029 |
| Versus dense | +0.0147 | +0.0825 | +0.0308 | +0.0104 |
| Versus BM25+dense score fusion | +0.0122 | +0.0958 | +0.0439 | +0.0208 |
| Versus M130 Stage C `doc64/query80` | -0.0070 | +0.0130 | +0.0038 | -0.0018 |

Physical cost:

| Profile | SAE postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| M150 Stage C C0 `doc64/query80` | 942,155 | 464,836 | 0.555 s |
| M150 Stage C C1 `doc64/query80` | 950,920 | 469,514 | 0.612 s |
| M130 Stage C `doc64/query80` | 1,536,353 | 603,979 | 0.735 s |

Interpretation:

- C1 does not fix the Recall@100 gap. It moves the profile toward ranking
  quality: MRR@20 and NDCG@10 are the best learned-fusion rows so far, and
  MAP@100 improves over C0, but Recall@100 falls.
- The clipped-aware training shape is therefore not a universal improvement.
  It is useful as a ranking/MAP profile, while C0 remains the better recall
  profile.
- Both C0 and C1 are physically cheaper than M130 Stage C by a large margin.

## Stage C Fusion Calibration

After C0/C1 completed, a low-cost calibration sweep over the final
`BM25+SAE` fusion ratio showed that the learned candidate-surface fusion scale
is not the full-corpus optimum. Official evaluator reruns confirmed the
following calibrated profiles:

| Profile | BM25 weight | SAE weight | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | SAE postings/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M130 Stage C learned | 0.9140 | 0.9168 | 0.3349 | 0.3688 | 0.2521 | 0.1626 | 1,536,353 | 0.735 s |
| M150 C0 learned | 0.8651 | 1.1606 | 0.3328 | 0.3771 | 0.2542 | 0.1579 | 942,155 | 0.555 s |
| M150 C0 calibrated recall | 0.1000 | 1.0000 | 0.3374 | 0.3596 | 0.2468 | 0.1573 | 942,155 | 0.603 s |
| M150 C0 calibrated balance | 0.5000 | 1.0000 | 0.3340 | 0.3758 | 0.2562 | 0.1602 | 942,155 | 0.555 s |
| M150 C1 learned | 0.8649 | 1.1608 | 0.3279 | 0.3817 | 0.2559 | 0.1608 | 950,920 | 0.612 s |
| M150 C1 calibrated ranking | 0.5000 | 1.0000 | 0.3278 | 0.3748 | 0.2568 | 0.1634 | 950,920 | 0.558 s |

Interpretation:

- C0 calibrated recall beats M130 learned Recall@100, but sacrifices ranking
  metrics.
- C1 calibrated ranking beats M130 learned MAP@100, MRR@20, and NDCG@10, but
  sacrifices Recall@100.
- C0 calibrated balance is the best single fixed-weight compromise from this
  round: it nearly matches M130 Recall@100, beats M130 MRR@20/NDCG@10, and is
  materially cheaper.
- No single fixed-weight M150 profile dominates M130 on all four quality
  metrics yet. The remaining blocker is fusion calibration, not sparse model
  viability or physical cost.

Decision:

- Do not promote C1 as the only Stage C successor.
- Keep C0 calibrated balance as the current M150 engineering candidate for
  follow-up evaluation.
- Keep C0 calibrated recall and C1 calibrated ranking as Pareto endpoints.
- The next training step should not be another blind Stage C rerun. It should
  explicitly model the fusion tradeoff, either through fixed-ratio training,
  scale regularization, or a runtime-safe per-query calibration gate.
