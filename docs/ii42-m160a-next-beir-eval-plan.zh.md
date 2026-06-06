# II-42 M160A Next BEIR Eval Plan

日期：2026-06-05

## 目标

用官方 BEIR full-corpus eval 验证当前 M160A 下一候选：

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt
```

P0 已经把这个候选定为 `b2-recall020-broad-step12000`。下一步 BEIR eval
只做评估和诊断，不重新训练，不删除 checkpoint，不把 test qrels 用回训练。

## 已找到的历史证据

本机文档里有完整的历史上下文：

- `sae-m150-c7-official-representative-gate-plan.md`：C7 official gate 的
  原始计划，默认 `doc_active_k=96`、`query_active_k=96`、
  `max_df_ratio=0.12`，优先 `fiqa/scidocs/cqadupstack/trec-covid/msmarco`。
- `sae-m150-c7-official-representative-gate-report.md`：M150/C7 official
  representative gate 的结果和 root-cause 诊断，确认 official BEIR 上
  dense 仍领先，主要问题不是纯语义覆盖，而是 top-100 ranking/calibration。
- `sae-current-status-and-engineering-readiness-report.md`：记录 official
  BEIR15 总规模为 15 个数据集、33,860,495 docs、778,054 queries，并把
  M160A 的下一 blocker 定义为 official BEIR representative validation。

本机保留的数据和日志：

- `/home/huoju/leask/runs/m150-beir-full-pplx`：本机只有
  `nfcorpus/quora/scifact/fiqa` 四个已 materialize 的 PPLX 数据集。
- `/home/huoju/leask/logs/*beir*.log`：保留 M130/M150 official BEIR 日志。
  这些日志包含 `m110_full_corpus_index_eval.json` 的 metric 输出，但本机
  没有对应的完整 run 目录。

远端 `ssh 192.168.100.11` 上找到了更完整的产物：

- `/home/huoju/leask/runs/m150-beir-full-pplx`：15 个 BEIR 数据集已
  materialize。
- `/home/huoju/leask/runs/ii42-m160a-c6-fixed-policy-official-beir-v1`：
  M160A C6 official all-test 运行目录，已有多个 dataset 的
  `eval/m110_full_corpus_index_eval.json` 和 rankings。
- `/home/huoju/leask/runs/ii42-m160a-c6-fixed-policy-official-beir-v1-fixed-policy-matrix-partial/m150_c7_official_profiles.md`：
  C6 checkpoint 在 8 个 all-test 数据集上的 fixed-policy partial matrix。
- `/home/huoju/leask/runs/ii42-m160a-c6-fixed-policy-official-beir-v1-fusion-grid-partial/m160_fusion_grid_search.md`：
  fixed fusion grid diagnostic。
- `/home/huoju/leask/runs/ii42-m160a-c6-fixed-policy-official-beir-v1-admission-diagnostic-partial/m160_admission_fusion_diagnostic.md`：
  admission/fusion 诊断。

远端 M160A C6 partial macro 结果：

| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.4518 | 0.5625 | 0.4894 | 0.4195 | 0.2849 |
| `dense` | 0.5520 | 0.6726 | 0.5999 | 0.5357 | 0.3748 |
| `bm25_dense_score_fusion` | 0.5562 | 0.6734 | 0.6010 | 0.5342 | 0.3716 |
| `sae` | 0.5220 | 0.6436 | 0.5483 | 0.4791 | 0.3382 |
| `bm25_sae_score_fusion` | 0.5393 | 0.6574 | 0.5764 | 0.5055 | 0.3573 |

结论：BEIR eval 已经有可复用 harness 和强 baseline。当前候选不应直接跑
BEIR15 全量；先复现小集并对齐 C6 partial matrix，再逐步补缺失数据集。

## 缓存原则

不能跨 checkpoint 缓存 SAE decode/postings/index/rankings。我们评估的就是 SAE
模型，每次 checkpoint 或 decode 参数变化后，doc/query sparse atoms、score、排名都会变。

可以复用的缓存：

- official BEIR raw corpus/query/qrels：`/home/huoju/leask/data/beir_official`。
- PPLX document/query embeddings：前提是 PPLX encoder、文本清洗和 doc/query id
  规则不变。
- BM25 index/cache/rankings：前提是 corpus text、tokenization、BM25 参数和 doc id
  不变。
- 同一 SAE checkpoint 的中间产物：只能在 checkpoint hash、`doc_active_k`、
  `query_active_k`、`max_df_ratio`、fusion profile 完全一致时复用。

每个新候选至少要重新生成 SAE sparse eval，并写入 config/checkpoint/hash 信息。

## 数据集顺序

### B0：harness 和 determinism smoke

先跑两个小集，不做 full BEIR15：

1. `scifact`
2. `nfcorpus`

要求：

- 使用 full corpus，不 sample docs。
- 每个 dataset 跑两次同配置，确认 metric 和 ranking/hash 稳定。
- 输出 `m110_full_corpus_index_eval.json`、`m110_full_corpus_rankings.jsonl`、
  log、checkpoint path、doc/query active k、max_df_ratio。
- 如果现有 evaluator 缺少 ranking/config hash，先补 hash 再跑。

### B1：已有 C6 partial 的 8 个 all-test 对齐

对当前 `b2-recall020-broad-step12000` 跑以下 8 个数据集：

```text
arguana
cqadupstack
fiqa
nfcorpus
scidocs
scifact
trec-covid
webis-touche2020
```

这些数据集在远端已有 C6 partial baseline，可以直接做 apples-to-apples
对比。`quora` 在远端有 eval artifact，但 fixed-policy collector 报告里显示缺失，
需要先 reconcile collector 逻辑，再决定是否纳入 B1 或 B2。

### B2：补齐 BEIR15 缺失面

B1 通过后再补：

```text
quora
nq
dbpedia-entity
hotpotqa
fever
climate-fever
msmarco
```

大集策略：

- `msmarco` 和 `fever/climate-fever` 先跑 query canary，确认 runner、缓存和
  物理成本，再跑 full all-test。
- 不把 canary 结果当 promotion gate，只作为工程风险控制。

### B3：official BEIR15 汇总

B1/B2 全部完成后，用 collector 生成：

```text
official_beir_all-test_matrix.md
official_beir_all-test_matrix.json
official_beir_mainline_matrices.json
```

`strict-heldout` 只作为训练泄漏控制和诊断，不替代 official all-test 报告。

## 对比对象

每个数据集至少报告：

- `bm25`
- `dense`
- `bm25_dense_score_fusion`
- `sae`
- `bm25_sae_score_fusion`
- 预声明 fixed profiles：`rank_boost`、`ndcg_boost`、`recall_boost`、
  `recall20_boost`
- M160 diagnostic 里已经出现的 residual profiles：
  `fixed_balanced_residual_w0.5_bm25top100`、
  `fixed_recall_excess_w0.3_bm25top100`、
  `fixed_r20_residual_w0.75_bm25top50`

如果做 fusion grid，只能标为 diagnostic，不能用 test-set grid search 结果作为
promotion policy。

## 指标和验收

主指标：

- BEIR 标准：`NDCG@10`
- 项目连续性：`Recall@100`
- 排序质量：`MRR@20`、`MAP@100`

成本指标：

- SAE `postings_touched`
- SAE `accumulator_entries`
- sparse elapsed/query
- BM25 cache hit/miss
- dataset docs/queries/qrels counts

B0 通过标准：

1. `scifact` 和 `nfcorpus` 两次同配置结果完全稳定，或差异能由明确的
   non-deterministic tie 解释并修复。
2. evaluator 输出包含足够复现实验的 config、checkpoint、dataset 和 metric 信息。

B1 通过标准：

1. 当前候选的 macro `Recall@100/NDCG@10/MAP@100` 不低于 C6 partial
   `bm25_sae_score_fusion`；如低于 `0.005` 以上，需要先停下做 failure analysis。
2. `sae` 到 `bm25_sae_score_fusion` 的增益仍为正；如果 fusion 伤害多个数据集，
   不继续跑 B2。
3. `fiqa/scidocs/cqadupstack/trec-covid` 不出现单集大幅 collapse。

B2/B3 通过标准：

1. full BEIR15 macro 相比 C6 partial 和 M130/M150 历史 baseline 有清楚提升，
   或至少证明当前候选在哪些 official distribution 上失败。
2. 不把 sampled canary、shared-sample surface 或缺失列报告成 official
   full-corpus 结果。

## 建议产物路径

远端运行根目录：

```text
/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-v1
```

日志：

```text
/home/huoju/leask/logs/ii42_m160a_next_beir_b2_broad_step12000_<split>_<dataset>.log
```

汇总：

```text
/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-v1/_report/
```

## 执行前改动

1. 从 `scripts/run_m130_official_beir_dataset_spark.sh` 派生一个 M160A next
   runner，避免继续使用 M130 命名。
2. 明确 `SPARK_HOST=huoju@192.168.100.11`、`REMOTE_ROOT=/home/huoju/leask`、
   `REPO_DIR` 和当前代码版本同步方式。
3. runner 必须使用 tmux detached session，并打印 session、PID/container、
   log path、work root。
4. 对 `REUSE_DOCS_FROM=/home/huoju/leask/runs/m150-beir-full-pplx/<dataset>`
   的复用加校验：doc id prefix、query id、qrels doc id 必须一致。
5. collector 需要能同时收集原始 score-fusion 和 fixed profiles；`quora`
   的已有 eval artifact 与 fixed-policy matrix 缺失状态需要先查明。

## 暂定命令形态

先不要直接执行；正式跑之前先生成专用 runner 并 review。

```bash
SPARK_HOST=huoju@192.168.100.11 \
RUN_NAME=ii42-m160a-next-beir-b2-broad-step12000-v1 \
DATASET=scifact \
SPLIT_NAME=all-test \
CHECKPOINT=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt \
DOC_ACTIVE_K=96 \
QUERY_ACTIVE_K=96 \
MAX_DF_RATIO=0.12 \
REUSE_DOCS_FROM=/home/huoju/leask/runs/m150-beir-full-pplx/scifact \
bash scripts/run_ii42_m160a_next_official_beir_dataset_spark.sh
```

汇总命令形态：

```bash
python3 scripts/research_sae_collect_official_beir_mainline.py \
  --root /home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-v1 \
  --split all-test \
  --output-dir /home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-v1/_report
```

## 停止条件

- B0 determinism 不稳定。
- `scifact/nfcorpus` 中任一出现明显 schema/qrel/doc-id 错配。
- B1 macro 相比 C6 partial 明显退化。
- 物理成本超过当前 `doc96/query96/max_df=0.12` envelope 太多，且没有质量收益。
- 任一长任务未写 log/session/work root，不继续启动下一项。
