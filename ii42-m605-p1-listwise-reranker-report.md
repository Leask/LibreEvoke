# M605 / P1 Global Reranker

Status: M605-A global logistic reranker has a positive query-split signal on
the initial M604 audit rows. This is not yet a promotion result.

## Scope

M605 keeps the P1 encoder/posting generator frozen. It trains only a global
scorer over native candidate features exported by M604:

- No dataset id feature.
- No per-dataset threshold.
- No learned gate reuse.
- No change to atom generation.
- Candidate upper bound must remain unchanged; otherwise the evaluation is not
  testing a reranker.

The first implementation is deliberately interpretable: balanced logistic
regression over P1/BM25/fused score and rank features. It is M605-A, not the
final listwise reranker.

## Inputs

Initial training/eval inputs:

- `runs/m604_p1_scorer_gap_audit_v1/webis_touche2020_full/webis-touche2020_m604_p1_scorer_gap.jsonl`
- `runs/m604_p1_scorer_gap_audit_v1/nfcorpus_full/nfcorpus_m604_p1_scorer_gap.jsonl`

The split is query-level with salt `m605-a-webis-nfcorpus-v1`, using 80% train
queries and 20% eval queries.

## Initial Result

Artifacts:

- `runs/m605_p1_global_reranker_v1/m605_a_webis_nfcorpus_logistic.json`
- `runs/m605_p1_global_reranker_v1/m605_a_webis_nfcorpus_logistic.md`
- `runs/m605_p1_global_reranker_v1/m605_a_webis_nfcorpus_logistic_model.json`

Macro eval split:

| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Candidate UB |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1-a0125 fixed scorer | 0.301461 | 0.118230 | 0.282587 | 0.513045 | 0.692911 |
| M605-A logistic | 0.333835 | 0.139130 | 0.309284 | 0.538157 | 0.692911 |

Per-dataset eval split:

| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| `nfcorpus` | P1-a0125 fixed scorer | 0.307703 | 0.116565 | 0.265103 | 0.498291 |
| `nfcorpus` | M605-A logistic | 0.337449 | 0.135424 | 0.282126 | 0.526061 |
| `webis-touche2020` | P1-a0125 fixed scorer | 0.245282 | 0.133212 | 0.439942 | 0.645833 |
| `webis-touche2020` | M605-A logistic | 0.301312 | 0.172487 | 0.553703 | 0.647024 |

## Interpretation

The first reranker probe is directionally positive:

- Recall@100 improves from `0.282587` to `0.309284`.
- MAP@100 improves from `0.118230` to `0.139130`.
- NDCG@10 and MRR@20 also improve.
- Candidate upper bound is unchanged, as required for a reranker-only test.

This supports the M604 diagnosis that a non-trivial portion of P1-a0125 loss is
ranking/scoring loss, not candidate-generation loss.

The result is still insufficient for promotion because:

- It only uses two datasets.
- It has not yet included `cqadupstack` or `quora`, two known weak rows.
- It is not yet integrated as a native reranker evaluation path.
- It is a query-split seen-regression probe, not a full official matrix.

## Next Step

Continue M605-A before listwise M605-B:

1. Export bounded M604 shards for `cqadupstack` and `quora`.
2. Retrain the same global logistic reranker with those rows included.
3. Add a native reranker evaluator that consumes DB candidate rows and applies
   the saved global scorer.
4. Only if M605-A remains positive, test a small listwise/LambdaRank-style
   reranker.
