# Q2 Stage-B Checkpoint Alias Manifest

更新日期：2026-06-23

## 目的

本文把 Q2 Stage-B 当前冻结候选固化成稳定 alias，供后续 eval、runtime policy
实验和报告引用。

这是 **research checkpoint alias manifest**，不是 A150/A170 product checkout。
当前 artifact 仍是 PyTorch BM25-SAE research checkpoint；没有 ONNX encoder、
tokenizer、checksum artifact set，也不能直接按 `ii42_model_register` 的 A170
runtime manifest 使用。

## Aliases

| alias | role | checkpoint | status |
|---|---|---|---|
| `q2_stageb_current` | M311-main default | B5 step1500 | promoted |
| `q2_stageb_safe` | lower-concentration fallback | B2 step6000 | fallback |
| `q2_stageb_official_diag` | official/TREC/oldpos diagnostic | B5 step2500 | diagnostic |

## Canonical Paths

```text
q2_stageb_current:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt

q2_stageb_safe:
  /home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt

q2_stageb_official_diag:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt
```

## Default Eval Profile

Primary profile:

```text
profile = m311_latent_bm25
datasets = scifact,nfcorpus,fiqa
scorer = bm25_latent_bm25_score_fusion
bm25_weight = 0.75
query_active_k = 64
doc_active_k = 96
encode_query_feature_k = 64
encode_doc_feature_k = 96
max_df_ratio = 0.12
latent_bm25_k1 = 1.2
latent_bm25_b = 0.0
latent_bm25_tf_transform = binary
latent_bm25_query_transform = raw
latent_bm25_length_mode = l0
fusion_mode = additive
```

Secondary gates:

```text
official_sparse:
  bm25_sae_policy_sparse_bm25

trec_qrels:
  trec2020_g0, trec2020_g01
  bm25_weight = 0.75

oldpos:
  oldpos_all
  oldpos_injected

cost_geometry:
  M313 macro

highdf:
  B10/B11/B12 causal audit
```

## Current Decision

```text
q2_stageb_current:
  Use as current M311-main Stage-B checkpoint.

q2_stageb_safe:
  Use when strict per-domain noharm or lower concentration matters more than
  M311 macro MRR/MAP.

q2_stageb_official_diag:
  Use as diagnostic/reference for official sparse, TREC qrels, and oldpos
  repair analysis.
```

B13 remains disabled:

```text
B13_status = do_not_start
reason = B10/B11/B12 did not show high-DF as a concrete failure cause.
```

## Gate Summary

| gate | status |
|---|---|
| M311 macro promotion | pass |
| strict per-domain M311 noharm | mixed |
| official sparse strict gate | mixed |
| TREC qrels strict gate for B5 step1500 | fail |
| oldpos | pass vs B2, mixed vs B5 step2500 |
| cost/geometry | mixed |
| high-DF causal | pass for no-B13 |

## Files

Machine-readable manifest:

```text
docs/research-reports/q2-stageb-checkpoint-aliases.json
```

Decision and gate reports:

```text
docs/research-reports/q2-stageb-b5-b13-promotion-closure-report.zh.md
docs/research-reports/q2-stageb-b5-b13-promotion-manifest.json
docs/research-reports/q2-stageb-b5-step1500-noharm-cost-gate.zh.md
docs/research-reports/q2-stageb-b5-step1500-noharm-cost-gate.json
```
