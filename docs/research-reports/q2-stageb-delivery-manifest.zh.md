# Q2 Stage-B 交付包冻结说明

更新日期：2026-06-23

## 结论

交付包已冻结为三个互不替代的角色：

| alias | checkpoint | 角色 | 决策 |
|---|---|---|---|
| `q2_stageb_current` | B5 step1500 | M311-main / quality profile | 当前主推 |
| `q2_stageb_safe` | B2 step6000 | strict lower-concentration fallback / safe-cost profile | 严格 fallback |
| `q2_stageb_official_diag` | B5 step2500 | official/TREC/oldpos diagnostic | 诊断参考 |

机器可读 manifest：

```text
docs/research-reports/q2-stageb-delivery-manifest.json
```

## Checkpoints

```text
q2_stageb_current:
  path=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt
  sha256=9dabda2194bbe380b152f7f33d6df236e57f06c3dd4978027fbc5cd357cdda80
  size=268616621
  local_exists=false
  remote_verified=true

q2_stageb_safe:
  path=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt
  sha256=3ef803f1dee6ba70ba6e3b6b8c4a80031fd4b8fe57069ccdc71f1998a8e4d761
  size=268616557
  local_exists=false
  remote_verified=true

q2_stageb_official_diag:
  path=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt
  sha256=091ca7ad8a127b8635ad748aa74a4b3567c3127e0ddf9afdc84644364a88845e
  size=268616621
  local_exists=false
  remote_verified=true
```

## 不可互换约束

- B5 step1500 是 M311-main，不等价于 strict fallback 或 official/TREC default。
- B2 step6000 是 strict lower-concentration fallback，不是 M311 质量主胜者。
- B5 step2500 是 official/TREC/oldpos diagnostic，不得因 official/TREC 局部强而替代 B5 step1500 主线。

如果要替换任一角色，必须重新跑对应 gate，而不是只改 alias。

## 冻结配置

主线 M311 profile：

```text
datasets = scifact,nfcorpus,fiqa
primary_scorer = bm25_latent_bm25_score_fusion
fusion_mode = additive
bm25_weight = 0.75
m310_latent_weight = 1.0
m310_sparse_weight = 1.0
query_active_k = 64
doc_active_k = 96
encode_query_feature_k = 64
encode_doc_feature_k = 96
max_df_ratio = 0.12
latent_bm25.k1 = 1.2
latent_bm25.b = 0.0
latent_bm25.idf_gamma = 1.0
latent_bm25.tf_transform = binary
latent_bm25.query_transform = raw
latent_bm25.length_mode = l0
lexical_bm25.k1 = 1.2
lexical_bm25.b = 0.75
```

secondary gates：

- official sparse scorer：`macro_bm25_sae_policy_sparse_bm25`
- TREC roots：`trec2020_g0`、`trec2020_g01`
- oldpos groups：`all`、`category:oldpos_injected:bm25_sae_hit`
- geometry/cost profile：M313 macro

## 冻结快照

Latent atom DF/IDF 状态通过训练 run 的 `df_idf_snapshots` 冻结：

```text
q2_stageb_current:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/df_idf_snapshots/step001500_train_ema.pt
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/df_idf_snapshots/step001500_train_ema.json

q2_stageb_safe:
  /home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/df_idf_snapshots/step006000_train_ema.pt
  /home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/df_idf_snapshots/step006000_train_ema.json

q2_stageb_official_diag:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/df_idf_snapshots/step002500_train_ema.pt
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/df_idf_snapshots/step002500_train_ema.json
```

这些 snapshot 的 `doc_length_snapshot_path` 为 `null`。BM25 的 DF/IDF/doc length
状态通过各 run 的 `_bm25_cache` 冻结：

```text
M311:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m311-checkpoint-sweep-v1/_bm25_cache
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1/_bm25_cache

official sparse:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-official-sparse-checkpoint-sweep-v1/_bm25_cache
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1/_bm25_cache

TREC:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-trec-qrels-gate-v1/_bm25_cache
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-trec-qrels-gate-v1/_bm25_cache

high-DF audit:
  /home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1/_bm25_cache
```

geometry/high-DF audit JSON 作为额外证据冻结：

```text
/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m313-geometry-audit-v1/b5_step1500/m313_geometry_audit.json
/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m313-geometry-audit-v1/b2_step6000/m313_geometry_audit.json
/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m313-geometry-audit-v1/b5_step2500/m313_geometry_audit.json
/home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1/q2_highdf_causal_audit.json
```

## 冻结评估包

| pack | remote/local evidence |
|---|---|
| M311 pack | B5/B2 checkpoint sweep summaries + closure report |
| official sparse pack | B5/B2 official sparse summaries + noharm/cost gate |
| TREC pack | B5/B2 TREC qrels gate summaries |
| oldpos pack | B5/B2 oldpos bucket summaries |
| geometry/cost pack | B5/B2 M313 geometry summaries |
| high-DF pack | B10/B11/B12 causal audit JSON/MD |
| B16 repair pack | top-rank audit、judged-pair audit、LLM pseudo、pseudo-root、20-step smoke |

## 停止线

当前停止以下训练或修复线：

- B13/B14/B15
- B8/B9
- B16 pseudo-pair training
- oldpos positive-only repair
- soup grid
- B5 longer continuation
- TREC overlay
- mined-hard overlay
- BM25 noharm loss
- teacher-KL / dense-KL / reconstruction / complement

## 下一步

下一阶段是 runtime / noharm / cost / official sparse 下游验证，不是继续 checkpoint
训练。可执行计划见：

```text
docs/research-reports/q2-stageb-runtime-noharm-validation-plan.zh.md
```
