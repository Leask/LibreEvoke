# Q3 对齐诊断重跑：M311 latent_bm25-only 全库矩阵

日期：2026-06-23

## 结论

这次把 simple_c6、b2_recall020、Q2、Q3 checkpoint 全部放到同一个 evaluator、同一批 official roots/qrels、同一套 latent_bm25 参数、同一组 q/d active-k profile 下重跑。

结论很明确：

1. `latent_bm25-only` evaluator 本身没有把 SAE 结果固定打成 0。simple_c6 和 b2_recall020 在同一口径下仍然是高分 positive control。
2. Q2/Q3 checkpoint 在 FIQA 上仍然全 0；q96d96 也不救。
3. Q3 短续训基本只是继承 Q2 的失败状态，没有把 latent_bm25 排名通道修回来。
4. 这些 Q2/Q3 checkpoint 不是“没有候选”：FIQA 的 latent accumulator 仍有数千条/query，但正确文档没有进 top100。因此问题不是空向量或 eval 空跑，而是 latent atom/权重结构没有形成可检索排序。

## 对齐口径

远端：`100.86.174.112`，GPU0 only。  
远端输出：`/home/huoju/leask/runs/ii42-q3-aligned-m311-latent-only-matrix-v1`。  
远端日志：`/home/huoju/leask/logs/ii42_q3_aligned_m311_latent_only_matrix_v1.log`。  
本地结果目录：`docs/research-reports/q3-aligned-m311-latent-only-matrix-v1/`。

统一 evaluator：

- `scripts/research_sae_m311_latent_only_eval.py`
- 只跑 SAE `latent_bm25`
- 不跑 BM25、dense、BM25+SAE fusion，避免 scorer 混杂

统一数据：

- `scifact`
- `nfcorpus`
- `fiqa`
- root：`/home/huoju/leask/runs/ii42-m310b-official-roots-v1`

统一 latent_bm25 参数：

- `tf_transform=binary`
- `query_transform=raw`
- `length_mode=l0`
- `k1=1.2`
- `b=0.0`
- `idf_gamma=1.0`
- `max_df_ratio=0.12`
- `top_k=100`

统一 profile：

- `q64d96`: query active/encode k = 64, doc active/encode k = 96
- `q96d96`: query active/encode k = 96, doc active/encode k = 96

## Macro 结果

三数据集 macro，指标来自同一 `latent_bm25` 排名。

### q64d96

| label | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
|---|---:|---:|---:|---:|
| simple_c6 | 0.676539 | 0.602680 | 0.508236 | 0.416634 |
| b2_recall020 | 0.674397 | 0.606368 | 0.512793 | 0.420686 |
| q2_b5_step1500 | 0.033581 | 0.012553 | 0.006901 | 0.002711 |
| q2_b2_step6000 | 0.029786 | 0.014050 | 0.006813 | 0.003220 |
| q2_b5_step2500 | 0.033862 | 0.011693 | 0.006387 | 0.002617 |
| q3_b5_step1500_s500 | 0.033557 | 0.012472 | 0.006482 | 0.002674 |
| q3_b2_step6000_s500 | 0.029711 | 0.014203 | 0.006979 | 0.003212 |
| q3_b5_step2500_s500 | 0.033842 | 0.011660 | 0.006311 | 0.002610 |

### q96d96

| label | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
|---|---:|---:|---:|---:|
| simple_c6 | 0.679478 | 0.599929 | 0.510711 | 0.419363 |
| b2_recall020 | 0.676101 | 0.601707 | 0.513550 | 0.421741 |
| q2_b5_step1500 | 0.030834 | 0.012480 | 0.006544 | 0.002281 |
| q2_b2_step6000 | 0.026553 | 0.012816 | 0.006644 | 0.002815 |
| q2_b5_step2500 | 0.031453 | 0.012392 | 0.006517 | 0.002314 |
| q3_b5_step1500_s500 | 0.031998 | 0.012253 | 0.006514 | 0.002295 |
| q3_b2_step6000_s500 | 0.026530 | 0.012846 | 0.006530 | 0.002816 |
| q3_b5_step2500_s500 | 0.031199 | 0.012233 | 0.006506 | 0.002294 |

## FIQA 结果

FIQA 是最能暴露这次问题的数据集。simple_c6/b2_recall020 正常，Q2/Q3 全 0。

| profile | label | Recall@100 | NDCG@10 | MAP@100 | latent accum/query |
|---|---|---:|---:|---:|---:|
| q64d96 | simple_c6 | 0.770509 | 0.433173 | 0.370522 | 40733.5 |
| q64d96 | b2_recall020 | 0.756475 | 0.439372 | 0.379549 | 40271.2 |
| q64d96 | q2_b5_step1500 | 0.000000 | 0.000000 | 0.000000 | 4762.1 |
| q64d96 | q2_b2_step6000 | 0.000000 | 0.000000 | 0.000000 | 5507.0 |
| q64d96 | q2_b5_step2500 | 0.000000 | 0.000000 | 0.000000 | 4680.8 |
| q64d96 | q3_b5_step1500_s500 | 0.000000 | 0.000000 | 0.000000 | 4751.7 |
| q64d96 | q3_b2_step6000_s500 | 0.000000 | 0.000000 | 0.000000 | 5497.0 |
| q64d96 | q3_b5_step2500_s500 | 0.000000 | 0.000000 | 0.000000 | 4672.9 |
| q96d96 | simple_c6 | 0.775735 | 0.442808 | 0.381043 | 46316.2 |
| q96d96 | b2_recall020 | 0.764116 | 0.446347 | 0.384158 | 45946.1 |
| q96d96 | q2_b5_step1500 | 0.000000 | 0.000000 | 0.000000 | 7458.8 |
| q96d96 | q2_b2_step6000 | 0.000000 | 0.000000 | 0.000000 | 8602.8 |
| q96d96 | q2_b5_step2500 | 0.000000 | 0.000000 | 0.000000 | 7337.1 |
| q96d96 | q3_b5_step1500_s500 | 0.000000 | 0.000000 | 0.000000 | 7443.2 |
| q96d96 | q3_b2_step6000_s500 | 0.000000 | 0.000000 | 0.000000 | 8571.5 |
| q96d96 | q3_b5_step2500_s500 | 0.000000 | 0.000000 | 0.000000 | 7319.3 |

## 判断

这次对齐重跑排除了两个疑点：

1. 不是 simple_c6 和 Q2/Q3 用了不同诊断方式导致的差异。
2. 不是 q64d96 active-k 太小导致 Q2/Q3 为 0，因为 q96d96 仍然为 0。

更合理的解释是：Q2/Q3 的 SAE latent 空间和 latent_bm25 评分目标没有对齐。它们会产生候选集合，但候选排序与 qrels 正例无关；simple_c6/b2_recall020 则在同一评价路径下能稳定把正例排进 top100。

因此，若 Q3 目标仍是“latent_bm25 + embedding coordinate mixed 的 SAE 训练目标”，不能接受当前 Q2/Q3 checkpoint 作为基础继续推广。下一步应该回到 simple_c6/b2_recall020 成功路径，逐项核对 Q2 训练目标、pair 构造、loss 符号/权重、query/doc SAE encode k、以及是否把最终需要的 mixed scorer 训练成了另一个 sparse-dot/BM25 proxy。

## 产物

- `q3_aligned_m311_latent_only_manifest_v1.json`
- `q3_aligned_m311_latent_only_matrix.tsv`
- `q3_aligned_m311_latent_only_matrix_summary.json`
- `remote_log_tail.txt`
