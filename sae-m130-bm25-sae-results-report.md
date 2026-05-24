# SAE M130 bm25sae Results Report

Date: 2026-05-24

## Status

M130 is active. Stage A and Stage B have completed on the full PPLX
all-data surface. Stage B passes the canonical M130 gate against BM25+dense on
the held-out full-corpus evaluator. Stage C is running because the stricter
"beat dense on every reported metric" target still has a tiny MAP@100 gap.

## Data Surface

| Surface | Rows |
| --- | ---: |
| Full document index | 993,336 |
| Representation queries | 205,059 |
| Qrel-backed train queries | 5,620 |
| Held-out eval queries | 886 |

Held-out eval artifacts:

```text
/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
```

Stage-B full-corpus artifacts:

```text
/home/huoju/leask/runs/bm25sae-pplx16384k96-stageb-v2
/home/huoju/leask/runs/bm25sae-pplx16384k96-stageb-v2-full-corpus-eval
```

## Stage A

Run:

```text
bm25sae-pplx16384k96-stagea-v2
```

Checkpoint:

```text
/home/huoju/leask/runs/bm25sae-pplx16384k96-stagea-v2/bm25sae_stagea_best.pt
```

Summary:

| Metric | Value |
| --- | ---: |
| Examples processed | 3,595,185 |
| Document examples | 2,980,008 |
| Query examples | 615,177 |
| Best step | 5,500 |
| Best loss | 0.023576 |
| Best neighbor overlap | 0.858594 |

## Stage B Candidate-Surface Result

Run:

```text
bm25sae-pplx16384k96-stageb-v2
```

The candidate-surface eval is strong but is not the promotion gate:

| Row | hit@20 | MRR@20 |
| --- | ---: | ---: |
| BM25 | 0.6061 | 0.3951 |
| Dense | 0.6817 | 0.4677 |
| SAE model | 0.8623 | 0.6247 |
| BM25+SAE model | 0.8578 | 0.6203 |

## Stage B Full-Corpus Gate

Held-out full-corpus eval:

```text
/home/huoju/leask/runs/bm25sae-pplx16384k96-stageb-v2-full-corpus-eval/m110_full_corpus_index_eval.json
```

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3155 | 0.2851 | 0.2115 | 0.1393 |
| SAE | 0.3185 | 0.3308 | 0.2341 | 0.1505 |
| BM25+SAE RRF | 0.3266 | 0.3374 | 0.2289 | 0.1390 |
| BM25+SAE score fusion | 0.3281 | 0.3448 | 0.2351 | 0.1495 |

Interpretation:

- BM25+SAE score fusion beats BM25+dense score fusion on Recall@100, MRR@20,
  NDCG@10, and MAP@100.
- BM25+SAE score fusion beats dense-only on Recall@100, MRR@20, and NDCG@10.
- BM25+SAE score fusion is still slightly behind dense-only on MAP@100
  (`0.1495` vs `0.1504`).
- SAE alone has the best MAP@100 among the Stage-B rows (`0.1505`), but the
  promoted product path is still BM25+SAE because the goal is one unified
  lexical/semantic evidence surface.

## Physical Cost

Stage-B full-corpus diagnostics:

| Row | Postings touched/query | Accumulator entries/query | Elapsed/query |
| --- | ---: | ---: | ---: |
| BM25 | 1,829,152 | 475,879 | n/a |
| SAE | 1,752,814 | 652,513 | 1.065 s |

Interpretation:

- Stage-B quality is strong enough to pass the canonical M130 gate.
- SAE query fanout is still too high for a production-shaped query path.
- Stage C should therefore optimize MAP and fanout together, not just ranking
  quality.

## Miss Taxonomy

Stage-B miss taxonomy:

```text
/home/huoju/leask/runs/bm25sae-pplx16384k96-stageb-v2-full-corpus-eval/bm25sae_miss_taxonomy.json
```

| Category | Count |
| --- | ---: |
| Covered by BM25+SAE | 3,638 |
| BM25+dense relevant hits | 3,351 |
| Dense relevant hits | 3,449 |
| Candidate hit but score low | 1,252 |
| Dense hit but SAE candidate missed | 359 |
| Dense-only candidate missed | 320 |
| Not retrieved by controls | 17,906 |

Interpretation:

- BM25+SAE is recovering more relevant hits than BM25+dense in this held-out
  surface.
- The actionable remaining gap is split between score ordering and dense-only
  semantic misses.
- Stage C should refresh candidate rows from actual Stage-B full-corpus
  behavior and continue training without using eval qrels as train labels.

## Stage C

Stage C has been launched:

```text
tmux session: bm25sae_stage_c_v1
log: /home/huoju/leask/logs/bm25sae_stage_c_v1.log
```

Stage C is configured to:

- generate train split full-corpus Stage-B rankings against
  `/home/huoju/leask/runs/m130-pplx-all-data-corpus`;
- build `candidate_k=120` candidate rows from actual BM25+SAE, SAE, dense,
  BM25+dense, and BM25 rankings;
- continue from `bm25sae-pplx16384k96-stageb-v2`;
- re-run the held-out full-corpus gate with BM25 rankings reused from cache.

Promotion target for Stage C:

- keep or improve Recall@100, MRR@20, and NDCG@10 over Stage B;
- close the dense-only MAP@100 gap;
- reduce or at least not worsen SAE postings/query and elapsed/query.
