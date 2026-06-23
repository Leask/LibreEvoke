# M310B b5_step1500 在 MTEB English 10-task Standard Gate 的结果

日期：2026-06-23

## 结论

10 个 MTEB-style English retrieval task 已具备，并且本次已对远端
`192.168.100.11` 上的 M310B 主候选 checkpoint 做完一次完整 10-task standard
gate。

本次使用的 checkpoint：

```text
remote: ssh 192.168.100.11
remote checkpoint: /home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt
local checkpoint:  /home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt
label: m310b_b5_step1500
```

选择 `b5_step1500` 的原因：本地 B16 audit 记录中 `main_label=b5_step1500`，
该 checkpoint 是 M310B/B16 对比里的主候选。远端 M310B bundle 还包含
`b2_step6000.pt` 和 `b5_step2500.pt`，但本轮先按主候选跑。

## 运行信息

```text
run:    /home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-v1
report: /home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-v1/_report/history_checkpoint_comparison.json
log:    /home/huoju/leask/logs/mteb_eng_v2_m310b_b5_step1500_v1.log
tasks:  10
status: ok
```

复用了已有 10-task materialized roots、PPLX embeddings 和 BM25 cache：

```text
_shared     -> /home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared
_bm25_cache -> /home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_bm25_cache
```

评估配置：

```text
model=perplexity-ai/pplx-embed-v1-0.6B
top_k=1000
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
eval_doc_batch_size=1024
```

## 重要口径说明

这次结果是当前 MTEB standard gate 的 `m110` scorer 口径：

```text
sae = raw sparse dot ranking
bm25_sae_score_fusion = checkpoint additive score fusion
```

但 M310B 原始 cached gate 的主可比行不是这个 scorer，而是 M307/M310
posting-surface 的 `bm25_plus_latent_binary_bm25_additive`：

```text
query_active_k=64
doc_active_k=96
latent_weight=0.35
sae_score_scale=20.0
latent-binary-BM25 style scoring
candidate_k=300
```

因此本报告只能说明：M310B checkpoint 在当前 standard SAE scorer 下不适配。
它不能否定 M310B 原始 scorer/pipeline 的 cached-gate 表现。

## Macro 结果

| Label | BM25+SAE | SAE | Dense | BM25+Dense | BM25 |
|---|---:|---:|---:|---:|---:|
| `m310b_b5_step1500` | 0.09377 | 0.00035 | 0.57263 | 0.56764 | 0.39282 |
| historical `m150_a1_c6_dense_miss` | 0.53492 | 0.47950 | 0.57263 | 0.56647 | 0.39282 |
| historical `b2_recall020_broad_step12000` | 0.52722 | 0.48666 | 0.57263 | 0.58275 | 0.39282 |

附加观察：raw `m110_full_corpus_index_eval.json` 中的 `bm25_sae_rrf` macro 为
`0.25544`，明显高于 score fusion 的 `0.09377`，但仍远低于历史 checkpoint。
RRF 不在本地 MTEB standard report 的主汇总源列表中，只作为 scorer mismatch
诊断信号。

## 分数据集结果

| Dataset | M310B BM25+SAE | M310B SAE | M310B BM25+SAE RRF raw | Hist m150 BM25+SAE | Hist b2 SAE | Dense | BM25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ArguAna | 0.00254 | 0.00000 | 0.18282 | 0.43275 | 0.40778 | 0.45573 | 0.34200 |
| CQADupstackGamingRetrieval | 0.13697 | 0.00038 | 0.32108 | 0.56157 | 0.53428 | 0.62516 | 0.47610 |
| CQADupstackUnixRetrieval | 0.08547 | 0.00000 | 0.19534 | 0.41442 | 0.38938 | 0.47787 | 0.28531 |
| ClimateFEVERHardNegatives | 0.03523 | 0.00000 | 0.08369 | 0.32982 | 0.29473 | 0.38527 | 0.13860 |
| FEVERHardNegatives | 0.17788 | 0.00000 | 0.38314 | 0.85643 | 0.83987 | 0.91027 | 0.52576 |
| FiQA2018 | 0.06075 | 0.00000 | 0.16109 | 0.47945 | 0.43921 | 0.51808 | 0.23755 |
| HotpotQAHardNegatives | 0.15675 | 0.00000 | 0.42173 | 0.69804 | 0.65165 | 0.74637 | 0.56629 |
| SCIDOCS | 0.02952 | 0.00038 | 0.08839 | 0.19577 | 0.19575 | 0.22582 | 0.15042 |
| TRECCOVID | 0.12540 | 0.00278 | 0.34161 | 0.67298 | 0.55300 | 0.75076 | 0.58265 |
| Touche2020Retrieval.v3 | 0.12721 | 0.00000 | 0.37553 | 0.70792 | 0.56092 | 0.63097 | 0.62349 |

## 判断

1. M310B checkpoint 在 standard raw SAE scorer 下几乎全线失效，SAE macro 只有
   `0.00035`。
2. BM25+SAE score fusion macro `0.09377` 也显著低于 BM25-only `0.39282`，
   说明 checkpoint 内 additive scale 与当前 `m110` scorer 不兼容。
3. `bm25_sae_rrf` raw macro `0.25544` 高于 score fusion，但仍远低于历史
   `m150` / `b2`。这说明即使用 rank fusion 缓解 scale mismatch，也不能把
   M310B checkpoint 直接纳入当前 standard SAE gate。
4. 若要公平评估 M310B 在 10-task 上的位置，下一步应把 MTEB materialized roots
   接到 M307/M310-style `latent_binary_bm25` scorer，而不是继续用 raw sparse dot。

