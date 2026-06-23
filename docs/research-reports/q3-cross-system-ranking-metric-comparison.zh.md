# Q3 / Q2 / M310B / simple_c6 Ranking Metric 对比

日期：2026-06-23

## 结论

同一数据集、同一 qrels、同一 corpus、同一 cutoff 下，`NDCG@10`、`MAP@100`、
`MRR@20`、`R@100` 是可以跨算法比较的。scorer 可以不同，因为这些指标只消费
最终 ranked list；但 candidate-surface、不同 corpus root、不同 query/qrels
集合不能混在同一个主表里当作严格横比。

当前证据支持三个判断：

1. simple_c6 / b2-recall020 用自己的 fixed BM25+SAE scorer 跑到同一
   `scifact,nfcorpus,fiqa` official roots 后，质量是正常且很强的：b2-recall020
   三域 macro `R@100=0.695917`、`MRR@20=0.617909`、`NDCG@10=0.530884`、
   `MAP@100=0.434030`。
2. old M310B 仍是 M310B-style scorer 的最强参考；但按“各自 scoring system，
   同一数据集指标横比”的规则，simple_c6/b2-recall020 fixed fusion 已经至少
   达到 old M310B 级别。
3. Q2 的 B5 step1500 在自己的 M311 scorer 下成立，但放到 M310B latent/source
   scorer 下明显失配，不能作为 M310B drop-in replacement。
4. 当前 Q3 short-cont promotion gate 实际验证的是 strict `latent_bm25` SAE-only
   surface，不是原始预期中的 final BM25+SAE mixed scorer；该 surface 没有恢复
   Q2/M310B 级别排序质量。

因此，当前最重要的结论不是“SAE 不行”，而是：

```text
strict latent_bm25-only 目标不行；
fixed BM25+SAE fusion / sparse-dot 目标在同三域 official roots 上是成立的。
```

## 可比性规则

可直接比较：

- 同一 query 集合；
- 同一 qrels；
- 同一 corpus/docid 空间；
- 同一 cutoff，例如 `NDCG@10`、`MRR@20`、`MAP@100`、`R@100`；
- full-corpus retrieval，且不强行注入 positive。

不可直接混为主表：

- candidate-row/candidate-surface metric；
- 不同 corpus root 或不同 query/qrels split；
- 只看训练 eval row 的 `hit@20/MRR@20`；
- SAE-only diagnostic 与 final product scorer 混淆为同一个 scorer。

## 三域主表

下面主表聚焦 `scifact,nfcorpus,fiqa` 三域 macro。M310B、simple_c6/b2-recall020
fixed fusion、Q2/M310B cached gate、Q3 promotion gate 都使用同一 M310B
official roots。Q2/M311 行使用 Q2 自己的 M311 scorer，作为“同任务、不同
scorer”的结果读数。

| System / checkpoint | Scorer / surface | R@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| b2-recall020 | fixed BM25+SAE, q96/d96 | 0.695917 | 0.617909 | 0.530884 | 0.434030 |
| simple_c6 | fixed BM25+SAE, q96/d96 | 0.693780 | 0.617513 | 0.527867 | 0.431800 |
| old M310B | best_m310_fixed | 0.686210 | 0.608511 | 0.526497 | 0.431324 |
| old M310B | w0.5 latent fusion | 0.684021 | 0.607566 | 0.524548 | 0.430376 |
| simple_c6 | SAE-only sparse dot, q96/d96 | 0.687235 | 0.593236 | 0.507673 | 0.410964 |
| b2-recall020 | SAE-only sparse dot, q96/d96 | 0.685793 | 0.594257 | 0.512823 | 0.416650 |
| old M310B | SAE | 0.668318 | 0.593842 | 0.504637 | 0.413769 |
| old M310B | latent_binary_bm25 | 0.666617 | 0.575177 | 0.491631 | 0.402359 |
| old M310B | BM25 only | 0.550307 | 0.481964 | 0.401233 | 0.315983 |
| Q2 B5 step1500 | M311 `bm25_latent_bm25_score_fusion` | 0.504613 | 0.165708 | 0.180414 | 0.109107 |
| Q2 B5 step1500 | M310B BM25 only | 0.544657 | 0.481878 | 0.401233 | 0.315769 |
| Q2 B5 step1500 | M310B w0.5 latent fusion | 0.267238 | 0.053585 | 0.044567 | 0.030364 |
| Q2 B5 step1500 | M310B source fusion main | 0.152501 | 0.035558 | 0.026091 | 0.017464 |
| Q2 B5 step1500 | M310B SAE | 0.039785 | 0.012955 | 0.007129 | 0.002899 |
| Q2 B5 step1500 | M310B latent_binary_bm25 | 0.032482 | 0.012457 | 0.006693 | 0.002657 |
| Q3 B2 step6000 s500 | Q3 strict `latent_bm25` | 0.029711 | 0.014203 | 0.006979 | 0.003212 |
| Q3 B5 step1500 s500 | Q3 strict `latent_bm25` | 0.033557 | 0.012472 | 0.006482 | 0.002674 |
| Q3 B5 step2500 s500 | Q3 strict `latent_bm25` | 0.033842 | 0.011660 | 0.006311 | 0.002610 |

读法：

- simple_c6 / b2-recall020 的 fixed BM25+SAE 与 SAE-only sparse-dot 都不是 0；
  它们在同三域 official roots 上达到了 old M310B 级别。b2-recall020 的 fused
  macro 略强于 simple_c6，主要体现在 `NDCG@10/MAP@100`。
- old M310B 的 SAE/latent channel 是有效排序 channel，明显超过 BM25-only。
- Q2 在 M310B cached gate 下，BM25-only 正常，但 SAE/latent/source fusion
  反而大幅低于 BM25-only，说明 Q2 checkpoint 与 M310B scorer/latent 语义失配。
- Q3 strict `latent_bm25` 与 Q2 在同一 strict latent_bm25 诊断面上接近，未出现
  新的排序恢复；这解释了为什么 promotion gate 看到 SAE 接近 0。
- Q2 的 M311 行不能被 M310B 行否定；它说明 Q2 在自己的 product scorer 下有
  排序质量，但不是 M310B-style scorer 的可替代实现。

## Q3 Promotion Gate 内部对比

当前 Q3 gate 的 `metric_source=latent_bm25`，配置为 `query_active_k=64`、
`doc_active_k=96`、`score_fusion_bm25_weight=0.0`。因此它回答的是：

```text
strict latent_bm25 SAE-only 是否能在三域 full-corpus promotion gate 上独立成立？
```

答案是否定的。Q3 short continuation 相对 frozen Q2 checkpoint 没有显著改善：

| Label | R@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| q2_b2_step6000 | 0.029786 | 0.014050 | 0.006813 | 0.003220 |
| q3_b2_step6000_s500 | 0.029711 | 0.014203 | 0.006979 | 0.003212 |
| q2_b5_step1500 | 0.033581 | 0.012553 | 0.006901 | 0.002711 |
| q3_b5_step1500_s500 | 0.033557 | 0.012472 | 0.006482 | 0.002674 |
| q2_b5_step2500 | 0.033862 | 0.011693 | 0.006387 | 0.002617 |
| q3_b5_step2500_s500 | 0.033842 | 0.011660 | 0.006311 | 0.002610 |

这不是“所有 Q3 想法失败”的证据，而是“strict latent_bm25-only q64/d96 目标没有
形成 promotable 排序”的证据。它尚未覆盖 `m310_latent_plus_sparse_dot` 或 final
BM25+SAE fusion 目标。

补充审计：同一个 `research_sae_m311_full_corpus_latent_bm25_eval.py` evaluator
并不是天然会把 latent_bm25 打成 0。用 simple_c6 checkpoint 在 FIQA official
root 上按 q96/d96、binary/l0/raw、BM25 weight 0.0 跑 latent_bm25-only，结果为：

| Checkpoint / dataset | Surface | R@100 | MRR@20 | NDCG@10 | MAP@100 | Accumulators/query |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| simple_c6 / fiqa | latent_bm25-only q96/d96 | 0.775735 | 0.530738 | 0.442808 | 0.381043 | 46316.2 |
| q3_b5_step1500_s500 / fiqa | latent_bm25-only q64/d96 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 4751.7 |

这说明 Q3 gate 的 0 不是指标计算器无法工作，而是该 gate 下的 Q2/Q3 checkpoint
与 strict latent_bm25 scoring 严重失配。FIQA 上 accumulator 数量比 simple_c6
少一个数量级，top100 没有任何 relevant。这个结果进一步支持：`latent_bm25-only`
可以作为诊断，但不能单独代表原始 Q3 mixed scorer 目标。

## simple_c6 同面补跑

为避免只引用历史 `m130-pplx-all-data-eval-corpus` surface，已在远端
`100.86.174.112` 用 GPU0 对 simple_c6 / b2-recall020 补跑同三域 official
roots eval。该 eval 不训练，只读取 checkpoint 并输出 rankings/metrics。

运行记录：

```text
session=ii42_q3_cross_system_simple_c6_official_fixed_eval_v1
log=/home/huoju/leask/logs/ii42_q3_cross_system_simple_c6_official_fixed_eval_v1.log
output_dir=/home/huoju/leask/runs/ii42-q3-cross-system-simple-c6-official-fixed-eval-v1
roots=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/{scifact,nfcorpus,fiqa}
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
top_k=100
```

| Checkpoint | Surface | R@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| b2-recall020 | BM25+SAE fixed fusion | 0.695917 | 0.617909 | 0.530884 | 0.434030 |
| simple_c6 | BM25+SAE fixed fusion | 0.693780 | 0.617513 | 0.527867 | 0.431800 |
| b2-recall020 | SAE-only sparse dot | 0.685793 | 0.594257 | 0.512823 | 0.416650 |
| simple_c6 | SAE-only sparse dot | 0.687235 | 0.593236 | 0.507673 | 0.410964 |

这说明 `multi-positive CE + fixed BM25/SAE fusion` 能在同一 official 三域上产生
非零且强的 sparse channel。它和本次 Q3 strict `latent_bm25` 的失败不矛盾：

- simple_c6 训练和选择目标直接服务 final BM25+SAE fused scores；
- Q3.3 promotion gate 当前验证的是 pure latent_bm25 SAE-only；
- 两者不是同一个 scorer；strict `latent_bm25` 不能代表 final BM25+SAE/sparse-dot
  目标。

因此 simple_c6 / b2-recall020 应作为 Q3 纠偏的正向 control：如果 Q3 的目标是
原始预期的 final BM25+SAE mixed scorer，就不应该再用 strict `latent_bm25-only`
作为唯一 promotion gate。

## 下一步对比实验

strict simple_c6 同面 eval 已补完。下一步应补的是 Q3 自身的 mixed scorer eval，
不重启训练：

1. 在 `100.86.174.112` 上使用 GPU0，只跑 eval。
2. 数据集固定为 `/home/huoju/leask/runs/ii42-m310b-official-roots-v1/{scifact,nfcorpus,fiqa}`。
3. 对每个 system 输出同格式 rankings 和 macro/per-domain metrics。
4. Q3 补跑 `m310_latent_plus_sparse_dot` 和 final BM25+SAE fusion，而不是只看
   strict `latent_bm25`。
5. simple_c6 / b2-recall020 可加 q64/d96 兼容诊断，但主读数已经按 own-profile
   q96/d96 完成。

这样得到的 `NDCG@10/MAP@100/MRR@20/R@100` 才是严格回答“各系统按自己的评分体
系，在同一数据集上谁的正确性更好”的结果。

## 来源

- Q2 M311 noharm/cost gate:
  `docs/research-reports/q2-stageb-b5-step1500-noharm-cost-gate.json`
- Q2 under M310B cached gate:
  `docs/research-reports/q2-stageb-m310b-cached-gate-v1/q2_stageb_m310b_cached_gate_summary.json`
- old M310B comparison:
  `docs/research-reports/q2-stageb-m310b-comparison-report.zh.md`
- Q3 promotion gate:
  `/home/huoju/leask/runs/ii42-q3-sae-promotion-gate-lr1e6-q64d96-v1/q3_sae_promotion_gate_report.json`
- simple_c6 latent_bm25 audit:
  `docs/research-reports/q3-latentbm25-audit-simple-c6-v1/simple_c6_q96d96_fiqa_m311_full_corpus_latent_bm25_eval.json`
- simple_c6:
  `docs/research-reports/q3-cross-system-simple-c6-official-fixed-eval-v1/simple_c6_official_fixed_eval_summary.json`
  and `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt`
- b2-recall020:
  `docs/research-reports/q3-cross-system-simple-c6-official-fixed-eval-v1/simple_c6_official_fixed_eval_summary.json`
  and `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1/bm25sae_stageb_best.pt`
