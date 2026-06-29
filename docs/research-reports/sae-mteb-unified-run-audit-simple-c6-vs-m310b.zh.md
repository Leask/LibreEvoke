# SAE MTEB 统一 Run 审计：Simple C6 vs M310B

日期：2026-06-23

## 目的

验证 Simple C6 和 M310B 在同一批 MTEB English retrieval task 上的结果是否可以直接比较。核心原则是：只要 query、corpus、qrels、cutoff 和最终 ranking surface 一致，NDCG、MAP、Recall、MRR 这些指标只衡量排序正确性，与生成排序的算法无关。

## 统一审计方式

新增脚本：

- `scripts/research_sae_mteb_unified_run_audit.py`

输入：

- Simple C6 ranking：`/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/simple_c6/tasks/<TASK>/eval/m110_full_corpus_rankings.jsonl`
- M310B surface：`/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-m310surface-v1/tasks/<TASK>/cache_hit/posting_surface.jsonl`
- 统一 qrels：`/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks/<TASK>/quality_qrels.json`

输出：

- 汇总 JSON：`/home/huoju/leask/runs/mteb-eng-v2-unified-run-audit-v1/unified_mteb_run_audit.json`
- 汇总 Markdown：`/home/huoju/leask/runs/mteb-eng-v2-unified-run-audit-v1/unified_mteb_run_audit.md`
- TREC qrels/run：`/home/huoju/leask/runs/mteb-eng-v2-unified-run-audit-v1/trec/`

本次导出了 10 个 qrels 文件和 110 个 run 文件，共 120 个 TREC 文件，输出目录约 9.8G。

## Macro 结果

| System | Source | NDCG@10 | MAP@100 | R@100 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Simple C6 | BM25 | 0.39282 | 0.27435 | 0.59578 | 0.46343 |
| Simple C6 | Dense | 0.57263 | 0.43535 | 0.74803 | 0.64871 |
| Simple C6 | BM25+Dense | 0.58275 | 0.44010 | 0.75312 | 0.64716 |
| Simple C6 | SAE | 0.48474 | 0.36825 | 0.70260 | 0.57503 |
| Simple C6 | BM25+SAE | 0.52603 | 0.39904 | 0.72184 | 0.60435 |
| M310B surface | BM25 | 0.38950 | 0.27180 | 0.59261 | 0.46140 |
| M310B surface | Posting score | 0.38833 | 0.27125 | 0.59257 | 0.45672 |
| M310B surface | SAE | 0.00036 | 0.00011 | 0.00205 | 0.00116 |
| M310B surface | Latent binary BM25 | 0.00005 | 0.00006 | 0.00176 | 0.00008 |
| M310B surface | BM25+latent w0.35 | 0.00162 | 0.00096 | 0.01507 | 0.00244 |
| M310B surface | BM25+latent w0.5 | 0.00739 | 0.00357 | 0.04926 | 0.00988 |

## Per-task NDCG@10

| Task | Simple C6 SAE | Simple C6 BM25+SAE | M310B SAE | M310B Posting | M310B BM25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArguAna | 0.41013 | 0.41948 | 0.00000 | 0.30910 | 0.30940 |
| CQADupstackGamingRetrieval | 0.53422 | 0.57074 | 0.00038 | 0.47452 | 0.47599 |
| CQADupstackUnixRetrieval | 0.38534 | 0.40944 | 0.00000 | 0.28439 | 0.28532 |
| ClimateFEVERHardNegatives | 0.30329 | 0.31665 | 0.00000 | 0.13889 | 0.13959 |
| FEVERHardNegatives | 0.83743 | 0.86086 | 0.00000 | 0.52680 | 0.52572 |
| FiQA2018 | 0.43976 | 0.46032 | 0.00000 | 0.23652 | 0.23600 |
| HotpotQAHardNegatives | 0.65066 | 0.71773 | 0.00000 | 0.56680 | 0.56811 |
| SCIDOCS | 0.19729 | 0.20653 | 0.00048 | 0.15135 | 0.15176 |
| TRECCOVID | 0.52602 | 0.61205 | 0.00278 | 0.57432 | 0.58031 |
| Touche2020Retrieval.v3 | 0.56322 | 0.68650 | 0.00000 | 0.62062 | 0.62284 |

## 结论

统一 evaluator 复核后，Simple C6 和 M310B 的 BM25 数字处于同一水平，说明 shared qrels、doc id 映射和指标计算本身没有整体错位。

M310B 的 `posting_score` 也基本等于 BM25，说明 surface replay 能正常读到候选和 qrels。但是 M310B 的 SAE/latent-only 排序在 10 个 task 上几乎全为 0，即使做 BM25+latent fusion 也远低于 BM25。这说明异常不来自 NDCG/MAP/Recall 指标不可比，而来自 M310B 在 MTEB surface 上生成的 SAE/latent ranking 本身。

后续 root-cause 审计进一步发现：这里的 “M310B” 需要拆开理解。old
`ii42-m310b-cached-scaleup-v1` BEIR 强 surface 实际加载的是 M190 checkpoint；
本报告中的 MTEB surface 加载的是 Q2 B5 step1500 checkpoint。因此，这里的异常
不应表述为“同一 M310B checkpoint 在 BEIR 强、MTEB 近零”，而应表述为：

```text
B5 step1500 的 MTEB latent surface 真实失效；old BEIR 强 baseline 实际是 M190
surface，二者不是同一个 checkpoint。
```

因此，后续排查重点应放在 checkpoint/profile 对齐，而不是继续怀疑指标口径：

- checkpoint 与 encoder/scorer 配置是否完全匹配；
- query/doc active-k、feature-k、阈值和归一化是否与 BEIR 成功路径一致；
- M310B 在 BEIR 使用的 ranking 路径是否与当前 MTEB `posting_surface.jsonl` replay 路径一致；
- MTEB materialized id、PPLX embedding、SAE encoder 输出与 posting 构建之间是否存在跨阶段错配。

本次审计支持的判断是：指标可比，B5 的 MTEB SAE/latent ranking 是真实异常；
但 old BEIR strong baseline 不能直接当作 B5 的 BEIR strong 证据。
