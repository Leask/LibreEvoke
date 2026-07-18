# SAE Current Status And Engineering Readiness Report

Date: 2026-06-16

## Executive Decision

The current project state should be read as two separate tracks:

1. Product engineering is active and may continue without waiting for the final
   model checkpoint.
2. Model quality and dense-removal claims remain gated by the training line and
   official full-corpus quality/cost evidence.

The engineering route has converged on this product shape:

```text
string query -> shared text-to-atoms runtime -> unified BM25+SAE sparse index
```

Current engineering status:

- `ii42_search(...)` is the product-facing string query entrypoint for both
  ordinary and model-backed indexes.
- Model sessions belong to the shared runtime holder, not caller backends.
- Runtime encode requests use a bounded FIFO queue with cancellation,
  orphan-response, and worker-restart recovery counters.
- ONNX Runtime provider selection is explicit: fixture/model manifests can
  request `cpu`, `cuda`, `coreml`, or `auto`, and runtime diagnostics report
  both requested and active providers.
- BM25 token postings and SAE atom postings share one sparse-posting lifecycle.
- Mutable model-backed indexes use semantic debt, semantic deltas, tombstones,
  and ordinary ii42 maintenance surfaces rather than a separate SAE scheduler.
- The remaining engineering work is release hardening: final artifact contract,
  runtime/provider packaging, large-corpus generation stress, lifecycle
  crash/concurrency/VACUUM stress, and operational runbooks.

Latest engineering maturity evidence, 2026-06-15:

- `scripts/run_product_maturity_suite.py` passed all nine release-hardening
  steps in `29.9 s`;
- suite output:
  `/Volumes/Betty/Tmp/ii42_product_maturity_suite_20260615_v2.json`;
- benchmark output:
  `/Volumes/Betty/Tmp/ii42_product_maturity_suite_20260615_v2.benchmark.json`;
- restart suite output:
  `/Volumes/Betty/Tmp/ii42_product_maturity_suite_20260615_restart.json`;
- stress profile: `75k` BM25 docs, `12k` SAE docs, `96` concurrent product
  text queries;
- runtime requests/successes: `101` / `101`;
- runtime failures, busy rejections, canceled requests, orphan responses, and
  worker recoveries: all `0`;
- FIFO max depth was `6` and max wait was `8 ms` in the v2 suite benchmark.
- `scripts/test_runtime_service_restart_smoke.py` passed with runtime worker
  PID changing after termination; product search recovered after PostgreSQL
  restarted the shared worker and caller-backend model loading remained
  disabled.
- `scripts/test_model_generation_build_job_restart_smoke.py` passed at `2048`
  source docs with `257`-row chunks; partial build progress and the staging
  atom table survived PostgreSQL restart, then resumed to publish and product
  search succeeded.
- `scripts/test_model_generation_build_job_smoke.py` also passed a medium
  generation build stress run at `20k` source docs with `1000`-row chunks.

Provider/runtime evidence, 2026-06-16:

- `scripts/test_runtime_service_temp_pg.py` passed after rebuilding the local
  extension with ONNX Runtime support.
- `scripts/test_onnxruntime_provider_matrix.py --providers cpu coreml cuda auto
  --iterations 5` passed on local Mac for `cpu`, `coreml`, and explicit
  `auto -> coreml`.
- Local ONNX Runtime available providers were `CPUExecutionProvider` and
  `CoreMLExecutionProvider`; `cuda` was skipped locally because
  `CUDAExecutionProvider` is unavailable.
- `asa` is reachable at `leask@100.101.231.72`; its Proxmox VM CPU type was
  updated to `x86-64-v3`, exposing `avx`, `avx2`, and `fma`. NVIDIA PyTorch
  CUDA smoke passed on the RTX 3090 after that fix.
- `asa` CUDA ONNX Runtime provider matrix passed with official
  `onnxruntime-linux-x64-gpu-1.21.0` and local cuDNN runtime libraries:
  `scripts/test_onnxruntime_provider_matrix.py --providers cuda auto cpu
  --iterations 3 --strict` passed direct-debug and shared-worker checks.
- A follow-up ASA CUDA stability smoke with `--iterations 20 --strict` also
  passed: `cuda`, `auto -> cuda`, and `cpu` completed 60 shared-worker
  requests with `0` failures and queue max depth `1`.
- Debian's system `libonnxruntime-dev` remains CPU-only. Release packaging
  still needs a clean CUDA provider package so production deployments do not
  rely on hand-assembled `LD_LIBRARY_PATH` values.

Product freeze is still not approved. The blocker is no longer the engineering
shape; it is final model nomination plus release-grade stress and quality/cost
evidence.

## Current Engineering Entrypoints

| File | Role |
| --- | --- |
| `docs/research-reports/designs/ii42-sae-productization-plan.md` | Canonical product engineering plan and maturity matrix |
| `docs/research-reports/designs/ii42-mutable-hybrid-index-plan.md` | Shared BM25+SAE mutable lifecycle contract |
| `docs/examples/model-runtime-contract.md` | Runtime ownership and model checkout contract |
| `docs/examples/model-backed-index-quickstart.md` | Product path setup and query quickstart |
| `docs/examples/model-backed-operations-guide.md` | Operator-facing mutable lifecycle and runtime guide |
| `docs/testing-and-validation.md` | Current smoke, benchmark, and maturity test surface |

The older training milestone list below is preserved as model-line context. It
should not be interpreted as the product engineering roadmap.

## Model-Line Context

The project has two active SAE/BM25+SAE tracks:

1. M130 is the current candidate/result baseline. It preserves the best
   production-shaped `BM25+SAE` result from the PPLX/DiffSAE route and defines
   the comparison gate against `BM25+dense`.
2. M150 is the latest completed BM25-aware training route. It produced several
   useful Stage-B/Stage-C Pareto points but did not become a single-profile
   replacement for M130 on official broader distributions.
3. M160A/C6/B12 is the current ii42 milestone checkpoint. It starts from the
   correct broad M160 Stage-A line, uses a full-corpus BM25/dense/SAE/qrels row
   surface, and beats dense on `Recall@100`, `MRR@20`, and `MAP@100`. The
   remaining blocker is `NDCG@10`/top-rank scoring, not broad representation
   coverage.
4. M170 is the active reset. M170A first reruns broad Stage A with the M160
   BEIR + Wikipedia/arXiv/PubMed PPLX/1024-dimensional data contract and M150
   coverage loss; M170B/C then applies the M150 dense-miss/score-low/BM25+dense
   correction target.

SQL/API/native-index product freeze is not approved yet. Engineering
productization may continue as a model-swappable layer around registry,
runtime-service encoding, generation publishing, mutable lifecycle, and
operations tooling. The project must not claim dense-removal readiness until
the official full-corpus quality and cost gates pass.

## Current Root Documents

The repository root is intentionally small. Active entrypoints are:

| File | Role |
| --- | --- |
| `README.md` | Main extension entrypoint |
| `docs/research-reports/milestones/sae-current-status-and-engineering-readiness-report.md` | This current status file |
| `docs/research-reports/designs/ii42-sae-productization-plan.md` | Current model-swappable product engineering plan |
| `docs/research-reports/designs/ii42-mutable-hybrid-index-plan.md` | Current mutable BM25+SAE shared sparse lifecycle plan |
| `docs/research-reports/m0100-m0199/sae-m130-bm25-sae-super-recall-plan.md` | Canonical M130 `bm25sae` training/evaluation plan |
| `docs/research-reports/m0100-m0199/sae-m130-bm25-sae-results-report.md` | Current M130 candidate result and physical-cost report |
| `docs/research-reports/m0100-m0199/sae-m150-broad-stage-a-from-scratch-plan.md` | M150 model/data plan |
| `docs/research-reports/m0100-m0199/sae-m150-execution-control-plan.md` | Live M150 execution and machine-assignment plan |
| `docs/research-reports/m0100-m0199/sae-m150-stage-b-from-best-results-report.md` | Latest M150 Stage B result and full-corpus gate |
| `docs/research-reports/m0100-m0199/sae-m150-stage-c-c5-rescue-plan.md` | Completed C5 Stage C rescue plan |
| `docs/research-reports/m0100-m0199/sae-m150-stage-c-c6-official-dense-miss-plan.md` | Completed C6 official non-test dense-miss plan |
| `docs/research-reports/m0100-m0199/sae-m150-c6-posthoc-fusion-diagnostic-report.md` | C6 low-cost fusion diagnostic |
| `docs/research-reports/m0100-m0199/sae-m150-c7-fusion-policy-diagnostic-report.md` | C7 fixed profile and runtime gate diagnostic |
| `docs/research-reports/m0100-m0199/sae-m150-c7-official-representative-gate-plan.md` | Active C7 official representative gate plan |
| `docs/research-reports/m0100-m0199/sae-m150-c7-official-representative-gate-report.md` | Running C7 official representative gate report |
| `docs/research-reports/m0100-m0199/sae-m151-ranking-first-stageb-report.md` | Closed ranking-first high-active Stage-B probe |
| `docs/research-reports/m0100-m0199/sae-m152-broad-supervised-stage-b-plan.md` | Paused/stopped canary before M160A reset |
| `docs/research-reports/m0100-m0199/sae-m160-broad-neutral-stage-a-plan.md` | Active M160A broad neutral Stage-A plan |
| `docs/research-reports/m0100-m0199/sae-m160a-stage-a-results-report.md` | M160A Stage-A milestone plus direct Stage-B continuity pass |
| `docs/research-reports/m0100-m0199/sae-m160-stageb-reset-plan.md` | M160-specific official-distribution Stage-B reset plan |
| `docs/research-reports/m0100-m0199/ii42-m160a-admission-fusion-diagnostic-report.md` | Latest official partial admission/fusion diagnostic |
| `docs/research-reports/m0100-m0199/ii42-m160a-stage-c-admission-ranker-report.md` | Stage-C admission ranker result and next decision |
| `docs/research-reports/m0100-m0199/ii42-m160-bm25-dense-sae-fullsurface-continuation-report.md` | Current B12 milestone and post-hoc scoring-profile diagnostic |
| `docs/research-reports/m0100-m0199/ii42-m160-b12-named-scoring-profile-report.md` | B12 named profile matrix, failed adaptive/profile searches, and product tradeoff decision |
| `docs/research-reports/m0100-m0199/ii42-m170-m160-rigor-m150-c6-plan.md` | Active M170 reset plan: M160 data rigor plus M150 C6 training target |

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

M150 is now a completed comparison route, not the active training route. It
remains useful because it documents the earlier BM25-aware Stage-B/Stage-C
Pareto frontier and the official-distribution gap that M160A was designed to
correct. The latest completed checkpoint was Stage B resumed from the best
broad Stage A checkpoint:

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
  `docs/research-reports/m0100-m0199/sae-m150-execution-control-plan.md` and live worker logs before restarting
  any queue. Do not restart generic queues that duplicate explicit assignments.

## M160A/M160B Status

M160A fixed the earlier M150 Stage-A execution gap: the Stage-A run did use the
broad BEIR + Wikipedia/arXiv/PubMed PPLX manifest. That part is now considered
the correct Stage-A direction. The later Stage-B/Stage-C work is not closed as
a promoted model.

Stage-A latest continuity full-corpus gate:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3152 | 0.2815 | 0.2086 | 0.1375 |
| M160A Stage-A SAE | 0.2866 | 0.2670 | 0.1970 | 0.1342 |
| M160A Stage-A BM25+SAE | 0.3020 | 0.2739 | 0.2002 | 0.1343 |

Best direct M160 Stage-B continuity gate:

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3173 | 0.2994 | 0.2262 | 0.1493 |
| M160B SAE | 0.3369 | 0.3542 | 0.2487 | 0.1553 |
| M160B BM25+SAE score fusion | 0.3421 | 0.3581 | 0.2528 | 0.1557 |

That continuity result was useful but not sufficient. A later C6/B12
continuation rebuilt rows from a full-corpus source surface with BM25, dense,
SAE, BM25+SAE ranks, qrels, and explicit rank-regression examples. B12 is now
the current M160 milestone:

```text
ii42-m160a-c6-b12-rankreg-admission-v1
```

Artifact roots:

```text
/home/huoju/leask/runs/ii42-m160a-c6-b12-rankreg-admission-v1
/home/huoju/leask/runs/ii42-m160a-c6-b12-rankreg-admission-v1-full-corpus-eval
```

B12 full-corpus result:

| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| `dense` | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| `sae` | 0.3274 | 0.2975 | 0.2221 | 0.1539 |
| `bm25_dense_score_fusion` | 0.3185 | 0.2970 | 0.2256 | 0.1499 |
| `bm25_sae_score_fusion` | 0.3344 | 0.3017 | 0.2225 | 0.1526 |

Compared with dense, B12 BM25+SAE is better on `Recall@100`, `MRR@20`, and
`MAP@100`, but still slightly lower on `NDCG@10`.

The earlier official 9-dataset BEIR partial from M160A+C6 fixed-policy
artifacts remains useful as a diagnostic, but it is no longer the current
best checkpoint:

| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.4518 | 0.5625 | 0.4894 | 0.4195 | 0.2849 |
| `dense` | 0.5520 | 0.6726 | 0.5999 | 0.5357 | 0.3748 |
| `bm25_dense_score_fusion` | 0.5562 | 0.6734 | 0.6010 | 0.5342 | 0.3716 |
| `sae` | 0.5220 | 0.6436 | 0.5483 | 0.4791 | 0.3382 |
| `bm25_sae_score_fusion` | 0.5393 | 0.6574 | 0.5764 | 0.5055 | 0.3573 |

Admission/fusion diagnostics show useful candidate headroom:

| Signal | Value |
| --- | ---: |
| BM25+SAE oracle pool Recall@100 | 0.6912 |
| Current BM25+SAE Recall@100 | 0.6574 |
| BM25+dense Recall@100 | 0.6734 |

The Stage-C-only admission ranker probe is closed as negative. Full-row LODO
training over `4,749,578` feature rows produced only a tiny NDCG gain:

| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_sae_score_fusion` | 0.5393 | 0.6574 | 0.5764 | 0.5055 | 0.3573 |
| `m160_admission_residual` | 0.5389 | 0.6574 | 0.5766 | 0.5063 | 0.3572 |
| `bm25_dense_score_fusion` | 0.5562 | 0.6734 | 0.6010 | 0.5342 | 0.3716 |

Current M160 decision:

- M160A Stage-A remains useful and correctly executed.
- M160 B8/direct Stage-B is not promoted.
- B12 is promoted as the current ii42 milestone checkpoint.
- The biggest remaining actionable taxonomy bucket is
  `candidate_hit_score_low`; this points to top-rank scoring/admission rather
  than another broad Stage-A representation run.
- A B12 post-hoc fusion sweep found that `residual_w0.5_bm25top100` reaches
  `0.2278` `NDCG@10` and `0.1586` `MAP@100`, beating dense on both. It loses
  `MRR@20` versus the checkpoint fusion, so the next step is named scoring
  profiles, not generic adaptive gates.
- The useful immediate profiles are:
  `bm25_sae_score_fusion` for MRR-oriented ranking and
  `residual_w0.5_bm25top100` for NDCG/MAP-oriented ranking.
- A constrained runtime-safe profile selector was tested and failed under
  leave-one-dataset-out validation. The selector oracle has headroom, but the
  current query/ranking distribution features cannot capture it reliably.
- A focused residual balanced-profile sweep also failed under strict
  per-dataset collapse checks. The best macro candidate improved NDCG/MAP, but
  it caused a `trec-covid` MRR drop around `-0.087`. Do not force one balanced
  default from this sweep.
- A doc-level adaptive scorer was tested as a stronger runtime-safe adaptive
  route. It still did not beat the two fixed profiles under LODO, so adaptive
  scoring is not promoted from the current evidence.
- A final SAE-protected residual sweep also failed. It improved macro
  `NDCG@10` and `MAP@100`, but the same `trec-covid` and `scifact` top-rank
  collapse remained. This closes the current fixed-formula geometry route.
- Further admission/ranking training is justified only if the product cannot
  accept explicit `ii42_mrr` and `ii42_ndcg_map` profiles. That training should
  solve balance inside the loss, not by post-hoc profile search.

## Engineering Readiness

Allowed while M160 admission/ranking work continues:

- Build a manifest-based Stage A input layer that consumes per-dataset shards
  rather than a single legacy `documents.jsonl`/`queries.jsonl`.
- Add row-count and embedding-policy validation for every shard before
  training.
- Add reproducible artifact manifests for local/Spark/HomeAI/Asa roots.
- Formalize B12 named scoring profiles in evaluation/reporting:
  MRR-oriented checkpoint fusion and NDCG/MAP-oriented
  `residual_w0.5_bm25top100`. Do not promote the current selector or the
  balanced/protected residual sweeps as a single default. Use the
  checkpoint-emitted profile as the safest default if one default must be
  chosen.
- Prepare streaming/sharded evaluation and row-building for large official
  BEIR datasets when the next gate requires it: `nq`, `dbpedia-entity`,
  `hotpotqa`, `fever`, `climate-fever`, and `msmarco`.
- Keep M130 and BM25+dense as the baselines that any M160 continuation must
  justify replacing.

Not allowed yet:

- No product SQL/API freeze.
- No mutable native SAE index work.
- No dense-removal claim.
- No more low-cost runtime profile/scorer search on the current feature set.
  Further Stage B/Stage C work must use an explicit balance-preserving
  admission/ranking loss.

## Next Work

1. Add the B12 NDCG/MAP profile
   `residual_w0.5_bm25top100` as a named evaluation profile beside the
   checkpoint MRR profile.
2. Re-run/report the official per-dataset matrix with both named B12 profiles
   and compare against dense and BM25+dense.
3. Do not continue selector/adaptive-scorer/protected-residual work with the
   current runtime-safe feature set. Only if fixed named profiles leave an
   unacceptable product tradeoff, train a supervised admission/ranking
   objective using:
   - BM25-only qrel positives.
   - SAE positives dropped by fusion.
   - high-BM25 non-qrel false positives.
   - dense-only positives outside `SAE top100 ∪ BM25 top100`.
   The loss must explicitly penalize per-dataset top-rank collapse and protect
   SAE first-hit stability while allowing BM25 residual admission.
4. Keep the streaming/sharded evaluator work available for larger official
   gates, but do not block the narrow B12 scoring-profile decision on new
   representation work.
5. Do not freeze SQL/API, start mutable native-index work, or claim
   dense-removal until the official full-corpus gate and cost gate pass.
