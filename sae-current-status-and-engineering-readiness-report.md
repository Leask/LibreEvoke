# SAE Current Status And Engineering Readiness Report

Date: 2026-05-28

## Executive Decision

The project has two active SAE/BM25+SAE tracks:

1. M130 is the current candidate/result baseline. It preserves the best
   production-shaped `BM25+SAE` result from the PPLX/DiffSAE route and defines
   the comparison gate against `BM25+dense`.
2. M150 is the active new exploration route. Its broad Stage A checkpoint has
   now produced a viable Stage B result on the M130 held-out full-corpus
   surface. The normalized-fusion Stage B control nearly matches M130 Stage C,
   and M150-aware Stage C now has two useful Pareto profiles. C0 calibrated
   balance nearly matches M130 Recall while beating M130 MRR/NDCG at much
   lower sparse cost. C1 calibrated ranking beats M130 MAP/MRR/NDCG but gives
   up Recall. M150 is therefore viable but not yet a single-profile replacement
   for M130.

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
- Conclusion: the active blocker is no longer sparse model viability or
  physical cost. It is the fixed fusion calibration tradeoff between
  Recall@100 and ranking metrics.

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
| M130-surface full-corpus gate | Completed |
| Miss taxonomy | Completed |
| Full official BEIR15 matrix | Not completed in this run |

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
- No Stage B training before Stage A shows a materially smaller standalone
  SAE-vs-dense gap on representative datasets.

## Next Work

1. Treat normalized fusion as the M150 Stage B/Stage C training geometry.
2. Keep C0 calibrated balance as the current M150 engineering candidate for
   representative BEIR gates: `BM25=0.5`, `SAE=1.0`, `doc64/query80`.
3. Keep C0 calibrated recall and C1 calibrated ranking as Pareto endpoints for
   diagnosis, not as separate product defaults.
4. Do not run another blind Stage C variant. The next model step should
   explicitly target fusion calibration: fixed-ratio training, fusion-scale
   regularization, or a runtime-safe per-query calibration gate.
5. Keep M130 Stage C as the baseline until M150 either dominates it on the
   M130-surface gate or wins the representative official BEIR gates clearly
   enough to justify the Recall/MAP tradeoff.
