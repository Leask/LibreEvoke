# M190 q80/d64 MTEB Eval Run

日期：2026-06-23 / 完成：2026-06-24

## 目的

在清理错误/过时 MTEB run 和 Q2/B5-for-M310B checkpoint 副本后，用真正的 old
BEIR strong checkpoint `M190` 重新跑 MTEB English retrieval 10 task。

## 运行配置

- Session: `mteb_eng_v2_m190_q80d64_m310surface_v1`
- Run root: `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1`
- Log: `/home/huoju/leask/logs/mteb_eng_v2_m190_q80d64_m310surface_v1.log`
- Checkpoint: `/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt`
- Shared MTEB tasks: `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks`
- Surface profile: `doc_active_k=64`, `query_active_k=80`
- Encode feature-k override: `encode_doc_feature_k=0`, `encode_query_feature_k=0`
- Candidate/profile: `candidate_k=300`, `latent_weight=0.35`, `latent_query_k3=8.0`, `top_k=300`
- Qrels mode: `doc_id_alias_mode=materialized`, `NO_FORCE_POSITIVES=1`

## 启动命令

```bash
env \
  SESSION=mteb_eng_v2_m190_q80d64_m310surface_v1 \
  RUN_ROOT=/home/huoju/leask/runs/mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1 \
  LOG_PATH=/home/huoju/leask/logs/mteb_eng_v2_m190_q80d64_m310surface_v1.log \
  CHECKPOINT=/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt \
  SHARED_ROOT=/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks \
  DOC_ACTIVE_K=64 \
  QUERY_ACTIVE_K=80 \
  ENCODE_DOC_FEATURE_K=0 \
  ENCODE_QUERY_FEATURE_K=0 \
  CANDIDATE_K=300 \
  LATENT_WEIGHT=0.35 \
  LATENT_QUERY_K3=8.0 \
  TOP_K=300 \
  SKIP_EXISTING_SURFACE=0 \
  bash scripts/run_mteb_eng_v2_m310_surface_eval_tmux.sh
```

## 完成状态

运行已完成，tmux session `mteb_eng_v2_m190_q80d64_m310surface_v1` 已退出。

- 完成时间：`2026-06-24T00:06:07Z`
- 全部 `10` 个 task 都生成了 `posting_surface_summary.json`。
- Run root size: about `19G`
- Report:
  - `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1/_report/mteb_m310_surface_scores.json`
  - `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1/_report/mteb_m310_surface_scores.md`

## Macro NDCG@10

| Source | NDCG@10 |
| --- | ---: |
| BM25 | 0.38950 |
| SAE | 0.47782 |
| latent_binary_bm25 | 0.47131 |
| posting_score | 0.46350 |
| BM25 + latent w0.35 | 0.51576 |
| BM25 + latent w0.5 | 0.52385 |
| lin_latent1_bm250p75_sae1 | 0.52695 |
| lin_latent1p25_bm250p75_sae0p5 | 0.52671 |

结论：M190 在 MTEB 10 task 上不是 B5 那种 near-zero 失效。SAE-only 已经明显高于
BM25，mixed/fusion scorer 达到 `0.52695`，与 simple_c6 的 MTEB 10 task 结果处于
同一量级。

## Per-task NDCG@10

| Task | BM25 | SAE | latent binary | w0.5 fusion | lin fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArguAna | 0.30940 | 0.41295 | 0.40771 | 0.41854 | 0.42203 |
| CQADupstackGamingRetrieval | 0.47599 | 0.49068 | 0.49562 | 0.56051 | 0.55760 |
| CQADupstackUnixRetrieval | 0.28532 | 0.36840 | 0.36874 | 0.40093 | 0.40687 |
| ClimateFEVERHardNegatives | 0.13959 | 0.31412 | 0.28455 | 0.30722 | 0.32387 |
| FEVERHardNegatives | 0.52572 | 0.82691 | 0.81681 | 0.86280 | 0.86091 |
| FiQA2018 | 0.23600 | 0.42921 | 0.41930 | 0.44469 | 0.45379 |
| HotpotQAHardNegatives | 0.56811 | 0.58303 | 0.59035 | 0.69395 | 0.68357 |
| SCIDOCS | 0.15176 | 0.18237 | 0.18214 | 0.19761 | 0.19986 |
| TRECCOVID | 0.58031 | 0.65382 | 0.62497 | 0.71711 | 0.73004 |
| Touche2020Retrieval.v3 | 0.62284 | 0.51667 | 0.52288 | 0.63510 | 0.63096 |
