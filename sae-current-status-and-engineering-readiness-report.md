# SAE Current Status And Engineering Readiness Report

Date: 2026-06-02

## Executive Decision

The project has two active SAE/BM25+SAE tracks:

1. M130 is the current candidate/result baseline. It preserves the best
   production-shaped `BM25+SAE` result from the PPLX/DiffSAE route and defines
   the comparison gate against `BM25+dense`.
2. M150 is the latest completed BM25-aware training route. It produced several
   useful Stage-B/Stage-C Pareto points but did not become a single-profile
   replacement for M130 on official broader distributions.
3. M160A is the active Stage-A reset. It corrects the M150 execution gap by
   actually training on a broad BEIR + Wikipedia/arXiv/PubMed PPLX manifest.
   The primary run is complete and saved as a milestone, but Stage A is not
   closed because late straight-through training still improved top-rank
   dense-fidelity metrics.

No SQL/API/native-index productization is approved yet. Engineering work is
allowed only if it prepares reproducible evaluation, artifact management,
runtime harnesses, or later read-only integration around these two tracks.

## Current Root Documents

The repository root is intentionally small. Active entrypoints are:

| File | Role |
| --- | --- |
| `README.md` | Main extension entrypoint |
| `sae-current-status-and-engineering-readiness-report.md` | This current status file |
| `sae-m130-bm25-sae-super-recall-plan.md` | Canonical M130 `bm25sae` training/evaluation plan |
| `sae-m130-bm25-sae-results-report.md` | Current M130 candidate result and physical-cost report |
| `sae-m150-broad-stage-a-from-scratch-plan.md` | M150 model/data plan |
| `sae-m150-execution-control-plan.md` | Live M150 execution and machine-assignment plan |
| `sae-m150-stage-b-from-best-results-report.md` | Latest M150 Stage B result and full-corpus gate |
| `sae-m150-stage-c-c5-rescue-plan.md` | Completed C5 Stage C rescue plan |
| `sae-m150-stage-c-c6-official-dense-miss-plan.md` | Completed C6 official non-test dense-miss plan |
| `sae-m150-c6-posthoc-fusion-diagnostic-report.md` | C6 low-cost fusion diagnostic |
| `sae-m150-c7-fusion-policy-diagnostic-report.md` | C7 fixed profile and runtime gate diagnostic |
| `sae-m150-c7-official-representative-gate-plan.md` | Active C7 official representative gate plan |
| `sae-m150-c7-official-representative-gate-report.md` | Running C7 official representative gate report |
| `sae-m151-ranking-first-stageb-report.md` | Closed ranking-first high-active Stage-B probe |
| `sae-m152-broad-supervised-stage-b-plan.md` | Paused/stopped canary before M160A reset |
| `sae-m160-broad-neutral-stage-a-plan.md` | Active M160A broad neutral Stage-A plan |
| `sae-m160a-stage-a-results-report.md` | Completed M160A primary Stage-A milestone |

Historical M27-M129 reports, the M130 initial wiring note, and the M140 quick
probe have been archived under `docs/research-reports/`.

## M130 Status

M130 remains the strongest completed candidate. The promoted
production-shaped profile is Stage C with `doc_active_k=64` and
`query_active_k=80`:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3154 | 0.2849 | 0.2111 | 0.1391 |
| BM25+SAE score fusion | 0.3349 | 0.3688 | 0.2521 | 0.1626 |

Physical-cost readout for the same profile:

| Profile | SAE postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| Stage C default `doc96/query96` | 1,980,963 | 691,958 | 1.125 s |
| Stage C clipped `doc64/query80` | 1,536,353 | 603,979 | 0.735 s |

Interpretation:

- M130 proves the BM25+SAE direction is viable on the staged PPLX all-data
  held-out surface.
- The result is not enough for product freeze because it is not yet the full
  official BEIR15 matrix and the sparse fanout is still high.
- M140 downstream calibration is archived as diagnostic evidence only. It
  showed ranking/admission signal but did not solve the `scidocs` recall gap.

## M150 Status

M150 is the active route. It deliberately starts Stage A from scratch rather
than inheriting M130/M128/M52 checkpoints. The latest completed checkpoint is
Stage B resumed from the best broad Stage A checkpoint:

```text
bm25sae-m150-pplx16384k96-stageb-from-best-v1
```

The completed full-corpus check used the M130 continuity surface
(`993,336` documents, `886` queries), not the final full official BEIR15
matrix.

Latest M150 Stage B full-corpus matrix:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3155 | 0.2851 | 0.2115 | 0.1393 |
| SAE | 0.3174 | 0.3407 | 0.2368 | 0.1555 |
| BM25+SAE score fusion | 0.3248 | 0.3428 | 0.2348 | 0.1498 |
| BM25+SAE score fusion `doc64/query80` | 0.3173 | 0.3386 | 0.2318 | 0.1476 |
| BM25+SAE normalized-fusion Stage B | 0.3211 | 0.3655 | 0.2497 | 0.1596 |
| BM25+SAE Stage C C0 `doc64/query80` | 0.3328 | 0.3771 | 0.2542 | 0.1579 |
| BM25+SAE Stage C C0 calibrated balance | 0.3340 | 0.3758 | 0.2562 | 0.1602 |
| BM25+SAE Stage C C0 calibrated recall | 0.3374 | 0.3596 | 0.2468 | 0.1573 |
| BM25+SAE Stage C C1 `doc64/query80` | 0.3279 | 0.3817 | 0.2559 | 0.1608 |
| BM25+SAE Stage C C1 calibrated ranking | 0.3278 | 0.3748 | 0.2568 | 0.1634 |
| BM25+SAE Stage C C2 mixed-surface | 0.3294 | 0.3691 | 0.2545 | 0.1614 |
| BM25+SAE Stage C C3 miss-aware | 0.3252 | 0.3900 | 0.2583 | 0.1629 |

Interpretation:

- M150 Stage B beats BM25+dense score fusion on all four tracked metrics.
- M150 Stage B beats dense on Recall@100, MRR@20, and NDCG@10, but trails
  dense MAP@100 by `0.0006`.
- The `doc64/query80` clipped eval preserves the BM25+dense win while reducing
  M150 sparse elapsed/query from `1.386 s` to `0.818 s`.
- A post-hoc fusion sweep showed the original learned Stage B BM25/SAE scale
  was miscalibrated for the full-corpus evaluator.
- The normalized-fusion Stage B control fixes most of the ranking side:
  compared with original M150 Stage B it trades `-0.0037` Recall@100 for
  `+0.0227` MRR@20, `+0.0149` NDCG@10, and `+0.0098` MAP@100.
- Normalized Stage B still trails the promoted M130 Stage C `doc64/query80`
  profile by `-0.0138` Recall@100, `-0.0033` MRR@20, `-0.0024` NDCG@10,
  and `-0.0030` MAP@100.
- M150-aware Stage C C0 learned fusion beats M130 Stage C on MRR@20 by
  `+0.0084` and NDCG@10 by `+0.0021`, while reducing SAE postings/query from
  `1,536,353` to `942,155`.
- C0 calibrated balance improves the single fixed-weight tradeoff:
  Recall@100 is only `-0.0009` behind M130, MRR@20 is `+0.0070`, NDCG@10 is
  `+0.0041`, and sparse cost is much lower.
- C1 calibrated ranking beats M130 MAP@100 by `+0.0008`, MRR@20 by `+0.0060`,
  and NDCG@10 by `+0.0046`, but Recall@100 is `-0.0071`.
- C2 mixed-surface training is cheaper than C0/C1 and beats BM25+dense on every
  tracked metric, but it does not dominate the existing C0/C1 Pareto frontier:
  compared with C0 balance it is `-0.0046` Recall@100, `-0.0067` MRR@20,
  `-0.0018` NDCG@10, and `+0.0012` MAP@100.
- C3 miss-aware training is the strongest ranking endpoint so far. It beats
  M130 Stage C by `+0.0212` MRR@20, `+0.0062` NDCG@10, and `+0.0003` MAP@100,
  but it is `-0.0097` behind on Recall@100.
- C3's Recall@100 loss also appears in standalone SAE, so the problem is not
  just the fixed fusion weight. The C3 representation is too hard-negative
  shaped for broad top-100 coverage.
- A C0/C1/C2/C3 endpoint oracle shows real complementarity. A per-query
  Recall@100 oracle reaches `0.3613`, while the best fixed Recall@100 endpoint
  is C0 recall at `0.3374`. This makes runtime-safe endpoint/weight gating the
  next highest-value step before more Stage C training.
- The first runtime-safe gate probe is negative for Recall@100. Ridge and
  stump selectors can slightly improve C3 ranking metrics, but they do not
  recover C0/M130 recall. This means the current diagnostics are not enough to
  pick the recall endpoint reliably.
- C4 recall-preserving Stage C is complete. It is a useful Pareto point:
  compared with C3, it recovers `+0.0058` Recall@100; compared with C0 balance,
  it improves MRR@20/NDCG@10/MAP@100. It still remains `-0.0039` Recall@100
  behind M130 Stage C `doc64/query80`, so it is not promoted as the default.
- A post-hoc active-budget diagnostic found the missing lever: C4
  `doc64/query96` reaches `0.3363` Recall@100, `0.3833` MRR@20, `0.2606`
  NDCG@10, and `0.1647` MAP@100. This beats M130 Stage C `doc64/query80` on
  all tracked quality metrics while using fewer SAE postings/query
  (`1,026,844` vs `1,536,353`).
- The focused doc-budget continuation found the stronger active-budget profile:
  C4 `doc96/query96` reaches `0.3409` Recall@100, `0.4073` MRR@20, `0.2720`
  NDCG@10, and `0.1711` MAP@100 with `1,368,358` SAE postings/query.
  `doc128/query96` is identical, so `96` is the effective active budget ceiling.
- Query-time DF pruning then improves the same profile. C4
  `doc96/query96/max_df_ratio=0.12` reaches `0.3458` Recall@100, `0.4050`
  MRR@20, `0.2742` NDCG@10, and `0.1719` MAP@100 with `1,196,693` SAE
  postings/query. This is the current balanced M150 candidate. A lower
  `max_df_ratio=0.10` reaches higher Recall@100 (`0.3497`) but loses too much
  MRR/NDCG to be the default; `0.05` collapses quality.
- The official BEIR gate then exposed a broader distribution gap. On
  `cqadupstack/all-test`, dense reaches `0.7826` Recall@100, standalone SAE
  reaches `0.6782`, BM25+dense reaches `0.7686`, and BM25+SAE reaches
  `0.6993`. This is too large to fix with only post-hoc fusion weights.
- C5 completed on the M130 continuity surface. It reached `0.3405` Recall@100,
  `0.3973` MRR@20, `0.2696` NDCG@10, and `0.1720` MAP@100 with
  `1,145,063` SAE postings/query. This improves over normalized Stage B and
  M130 Stage C, but it does not beat C4 `doc96/query96/max_df_ratio=0.12` on
  Recall, MRR, or NDCG. C5 is therefore not promoted.
- The C5 failure is explainable: the generated train rows contained only
  `31 / 5620` `dense_miss` rows. Upweighting that category could not repair
  the official dense-hit/SAE-miss failure because the category was too rare.
- Conclusion: C4 remains the current balanced candidate, but it is not the
  final endpoint. The active blocker has moved from physical cost to semantic
  coverage under official large-query distributions. C6 now builds a larger
  official non-test qrels surface from `train`/`dev` splits to create real
  dense-miss and score-low Stage-C rows without using official test qrels for
  training.
- C6 completed on the M130 continuity surface. Standalone SAE reached
  `0.3899` Recall@100, `0.4363` MRR@20, `0.3120` NDCG@10, and `0.2107`
  MAP@100. The learned BM25+SAE fusion reached only `0.3841` Recall@100,
  `0.4271` MRR@20, `0.3010` NDCG@10, and `0.2008` MAP@100. This confirms the
  C6 representation is not the immediate bottleneck on this surface; final
  BM25 fusion is over-weighted.
- A post-hoc C6 fusion diagnostic found better points without retraining:
  `w0.2_bm25top20` reaches `0.3927` Recall@100, `w0.05_bm25top100` reaches
  `0.2128` MAP@100, and `w0.1_bm25top100` reaches `0.3122` NDCG@10. MRR@20
  remains strongest with standalone SAE at `0.4363`, so BM25 is useful for
  recall/MAP but risky for top-rank order.
- C7 fixed-profile diagnostics confirm the same pattern. `rank_boost`
  (`w0.05_bm25top100`) reaches `0.3921` Recall@100 and `0.2128` MAP@100;
  `recall_boost` (`w0.2_bm25top20`) reaches `0.3927` Recall@100; standalone
  SAE remains best on MRR@20. A simple runtime-safe gate does not promote: its
  5-fold result is `0.3893` Recall@100, `0.4316` MRR@20, `0.3113` NDCG@10,
  and `0.2101` MAP@100. The oracle upper bound is still higher, so policy
  selection has value, but current runtime-safe features are not enough.
- The C7 official representative gate is now running. The first partial
  official results on `fiqa` and `scidocs` show C7 fixed profiles improve
  Recall@100 versus C6 learned fusion, but dense is still ahead on all macro
  metrics. This is not a promotion result; `cqadupstack`, `trec-covid`, and
  `msmarco` are still needed.
- M151 tested a high-active ranking-first Stage-B continuation directly from
  Stage A using C6 official dense-miss rows. It improved the local
  candidate-surface ranking signal, but official full-corpus BM25+SAE score
  fusion reached only `0.3016` Recall@100, `0.2711` MRR@20, `0.2065`
  NDCG@10, and `0.1434` MAP@100. This is below dense and far below C6, so
  M151 is closed as a negative result. The useful lesson is that hard-negative
  ranking should be applied on a broad Stage-B surface before C6-style
  dense-miss correction, not by jumping from Stage A directly into narrow C6
  rows.

Inventory totals:

| Item | Count |
| --- | ---: |
| Official BEIR datasets | 15 |
| Official BEIR corpus documents | 33,860,495 |
| Official BEIR queries | 778,054 |
| Train qrel queries | 706,648 |
| Dev qrel queries | 24,984 |
| Test qrel queries | 46,422 |

Latest completed execution state:

| Step | State |
| --- | --- |
| Broad Stage A | Completed enough to provide the current best checkpoint |
| Stage B from Stage A best | Completed |
| Normalized-fusion Stage B control | Completed |
| M150-aware Stage C C0 from normalized Stage B | Completed, not promoted |
| M150-aware Stage C C1 clipped-aware refresh | Completed, not promoted |
| Stage C fixed-weight calibration | Completed |
| M150A2 hard-row Stage B | Completed, not promoted |
| A1 C2 mixed-surface Stage C | Completed, not promoted |
| A1 C3 from-B miss-aware Stage C | Completed, ranking endpoint only |
| A1 C0/C1/C2/C3 endpoint gate | Completed, negative for recall |
| A1 C4 recall-preserving Stage C | Completed, Pareto point only |
| A1 C4 active-budget diagnostic | Completed; active ceiling is `doc96/query96` |
| A1 C4 DF-pruning diagnostic | Completed; current balanced candidate `doc96/query96/max_df_ratio=0.12` |
| A1 C5 Stage C rescue | Completed, not promoted |
| A1 C6 official dense-miss Stage C | Completed; fusion over-weighting confirmed |
| A1 C6 post-hoc fusion diagnostic | Completed; low BM25 weights dominate learned scale |
| A1 C7 fusion-policy diagnostic | Completed; fixed profiles useful, adaptive gate not promoted |
| A1 C7 official representative gate | Running; fixed profiles must transfer to official full-corpus datasets |
| M151 ranking-first high-active Stage B | Completed, not promoted |
| M130-surface full-corpus gate | Completed |
| Miss taxonomy | Completed |
| Full official BEIR15 matrix | Running; C4 gate shows large QA semantic gap |

Operational constraints:

- HomeAI GPU0 must remain untouched.
- HomeAI GPU1 can receive a new task only after `msmarco` finishes.
- `fever` is now owned by Asa; local MPS `fever` was stopped to avoid duplicate
  work.
- `climate-fever` is temporarily on xiaoni. A takeover watcher will move the
  partial output to Spark and resume there after `hotpotqa` completes.
- Static host assignment details should be checked from
  `sae-m150-execution-control-plan.md` and live worker logs before restarting
  any queue. Do not restart generic queues that duplicate explicit assignments.

## Engineering Readiness

Allowed while M150 materialization runs:

- Build a manifest-based Stage A input layer that consumes per-dataset shards
  rather than a single legacy `documents.jsonl`/`queries.jsonl`.
- Add row-count and embedding-policy validation for every shard before
  training.
- Add reproducible artifact manifests for local/Spark/HomeAI/Asa roots.
- Prepare evaluation harnesses for representative official BEIR datasets:
  `trec-covid`, `fiqa`, `scidocs`, one of `nq`/`hotpotqa`, and `msmarco`.
- Keep the M130 result as the baseline that M150 must justify replacing.

Not allowed yet:

- No product SQL/API freeze.
- No mutable native SAE index work.
- No dense-removal claim.
- No further Stage B/Stage C training without a specific full-corpus failure
  target, an acceptance gate, and a physical-cost gate.

## Next Work

1. Treat C6 as the current representation checkpoint for official gate
   evaluation, but do not promote its learned BM25+SAE scale.
2. Use C7 fixed profiles as the next gate: `sae`, `rank_boost`,
   `ndcg_boost`, `recall_boost`, and `recall20_boost`.
3. Run the official representative full-corpus gate for `fiqa`, `scidocs`,
   `cqadupstack`, `trec-covid`, and `msmarco`.
4. Treat the adaptive C7 runtime gate as negative for now. Do not spend more
   time fitting simple gates over the same diagnostics unless a new
   runtime-safe feature source is added.
5. Keep C4 `doc96/query96/max_df_ratio=0.12` and M130 Stage C as comparison
   baselines until the C7 official representative gate finishes.
6. If C7 fixed profiles transfer, product scoring should expose a small number
   of stable BM25 admission policies before learning a gate.
7. If C7 fixed profiles do not transfer, the next model work should target
   official semantic coverage directly rather than more continuity-surface
   fusion tuning.
8. Do not retry Stage-A-to-C6 hard-negative training directly. If ranking-first
   training is retried, use a broad all-data Stage-B surface first, then enter
   official dense-miss correction.
