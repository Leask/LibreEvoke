# M310B B5 Step1500 MTEB Surface 评估

生成时间：2026-06-23

## 结论

这次评估使用 M310/M307 posting-surface 口径，而不是旧 MTEB gate 的 raw sparse-dot scorer。结果显示：B5 step1500 在 M310 surface 下的 BM25/posting 通道在 10 个 MTEB English retrieval task 上正常，但 SAE/latent 通道仍然几乎没有有效排序能力。

宏平均 NDCG@10：

| Source | Macro NDCG@10 |
| --- | ---: |
| `bm25` | 0.38950 |
| `posting_score` | 0.38833 |
| `sae` | 0.00036 |
| `latent_binary_bm25` | 0.00005 |
| `bm25_plus_latent_binary_bm25_additive_w0p35` | 0.00162 |
| `bm25_plus_latent_binary_bm25_additive_w0p5` | 0.00739 |
| `lin_latent1_bm250p75_sae1` | 0.00326 |
| `lin_latent1p25_bm250p75_sae0p5` | 0.00430 |

因此，之前“标准 MTEB gate 对 M310B 使用了不匹配 scorer”的判断是正确的，但修正到 M310 surface scorer 后，B5 step1500 的 latent channel 在这批 MTEB task 上仍然失败。后续 root-cause 审计显示，这不应被解读为同一个 old M310B checkpoint 的 BEIR/MTEB 迁移矛盾；old BEIR 强 baseline 实际加载的是 M190 checkpoint，本报告加载的是 Q2 B5 step1500 checkpoint。

## 运行配置

- Checkpoint: `/home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt`
- Run root: `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-m310surface-v1`
- Report:
  - `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-m310surface-v1/_report/mteb_m310_surface_scores.json`
  - `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-m310surface-v1/_report/mteb_m310_surface_scores.md`
- Materialized MTEB roots: `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks`
- Surface config: `candidate_k=300`, `q64/d96`, `encode_query_feature_k=64`, `encode_doc_feature_k=96`, `latent_weight=0.35`, `NO_FORCE_POSITIVES=1`
- Scoring: MTEB-style graded qrels, main score `ndcg_at_10`

## 分任务结果

| Task | BM25 | Posting | SAE | Latent binary BM25 | Additive w0.35 | Additive w0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ArguAna | 0.30940 | 0.30910 | 0.00000 | 0.00000 | 0.00000 | 0.00021 |
| CQADupstackGamingRetrieval | 0.47599 | 0.47452 | 0.00038 | 0.00033 | 0.00280 | 0.00981 |
| CQADupstackUnixRetrieval | 0.28532 | 0.28439 | 0.00000 | 0.00000 | 0.00148 | 0.00865 |
| ClimateFEVERHardNegatives | 0.13959 | 0.13889 | 0.00000 | 0.00000 | 0.00020 | 0.00087 |
| FEVERHardNegatives | 0.52572 | 0.52680 | 0.00000 | 0.00000 | 0.00163 | 0.00418 |
| FiQA2018 | 0.23600 | 0.23652 | 0.00000 | 0.00000 | 0.00000 | 0.00320 |
| HotpotQAHardNegatives | 0.56811 | 0.56680 | 0.00000 | 0.00000 | 0.00036 | 0.00330 |
| SCIDOCS | 0.15176 | 0.15135 | 0.00048 | 0.00021 | 0.00137 | 0.00414 |
| TRECCOVID | 0.58031 | 0.57432 | 0.00278 | 0.00000 | 0.00555 | 0.02017 |
| Touche2020Retrieval.v3 | 0.62284 | 0.62062 | 0.00000 | 0.00000 | 0.00283 | 0.01941 |

## 解释

1. BM25 sanity check 通过。BM25 macro 0.38950，与之前标准 MTEB gate 的 BM25 macro 0.39282 非常接近，说明 materialization、qrels 和 MTEB scoring 口径是可用的。

2. `posting_score` 基本等同 BM25。M310 surface 的 posting traversal 在这些 task 上没有从 SAE/latent channel 获得正收益，宏平均 0.38833，略低于 BM25。

3. SAE/latent 排序几乎失效。`sae`、`latent_binary_bm25`、latent additive/source fusion 的分数都接近 0，说明在 MTEB task 的候选集合里，B5 step1500 的 latent score 没有把相关文档排到 top-10。

4. 后续 root-cause 审计修正了这个解释：该结果不同于 old BEIR gate 的好结果，
   主要不是因为 MTEB 任务分布或 namespace 本身，而是因为两次比较实际不是同一
   checkpoint。old `ii42-m310b-cached-scaleup-v1` BEIR surface 记录的真实
   checkpoint 是 `/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt`；
   本报告评估的是 `/home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt`。
   B5 step1500 自己在 BEIR 三域的 strict latent/M310B-style surface 也接近失效，
   因此当前结果应解读为 B5 latent surface 失效，而不是同一 old M310B checkpoint
   出现 “BEIR 强、MTEB 近零” 的矛盾。

## 实现改动

- 新增 `scripts/research_sae_mteb_m310_surface_eval.py`：读取 M307/M310 `posting_surface.jsonl`，使用 MTEB graded qrels 计算 `ndcg_at_10` 等指标。
- 新增 `scripts/run_mteb_eng_v2_m310_surface_eval_tmux.sh`：按 10 个 MTEB task 顺序构建 surface，并在最后统一 scoring。
- 修改 `scripts/research_sae_m307_build_posting_surface.py` 和 `scripts/run_ii42_m307_posting_surface_dataset.sh`：增加 `doc_id_alias_mode=materialized`，用于已经 namespaced 的 MTEB roots；默认仍保持旧 BEIR prefix 行为。

## 下一步

更有价值的下一步先是做只读对齐 eval，再决定是否训练：

- 用 old M190 checkpoint 和原 `q80/d64` profile 跑 MTEB 10 task surface，验证
  old strong SAE channel 在 MTEB task 上的真实迁移能力。
- 用 B5 step1500 在 BEIR 三域按 old M310B/M190 profile 做严格同面复核，明确
  B5 的失败来自 checkpoint 本身、active-k/profile，还是 scorer family 不匹配。

如果只读对齐确认需要训练，再用 MTEB 10 task 构建真实训练/验证数据，直接训练一个小的 MTEB-aware SAE/reranker smoke：

- 以 BM25/Dense top-k 为候选，构造 MTEB qrels-backed hard negatives。
- 保留 M310 q64/d96 surface，但训练目标改为 MTEB graded top-rank objective。
- 加强 query-side latent calibration，避免 latent score 在新 task 上支配 BM25 后把相关文档推下去。
- 先用小规模 task mix 做 1-2 个 checkpoint，对比 `posting_score` 是否能超过 BM25，再决定是否扩大。
