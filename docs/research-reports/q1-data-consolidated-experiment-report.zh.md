# Q1-DATA 实验总报告

日期：2026-06-19

## 一句话结论

Q1-DATA v1 作为 Stage-B 数据配方是有效的：在 matched candidate-surface 对照里，`old_init + Q1-DATA` 和 `new_init + Q1-DATA` 都稳定优于对应的 old_data。

但 Q1-DATA v1 还没有证明可以作为 promotion 配方：`old_init + Q1-DATA` 在 M311 full-corpus 三域评估中略低于 old_data old_init reference；后续 E1/E2/E5 采样/noharm/row_weight 调整也没有超过 clean D1 b2000。因此，Q1-DATA 可以作为下一阶段训练的数据基底，但下一步应加入 full-corpus mined hard negatives，而不是继续直接扩大当前 E1/E2/E5。

## 核心问题

Q1-DATA 的目标不是“混更多数据”，而是建立一个可归因的数据实验面，回答：

1. 新数据面是否单独提升 old_init 的 Stage-B 质量？
2. 新 pretrain 是否在 old_data 上优于 old_init？
3. new_init + Q1-DATA 是否有叠加收益？
4. candidate-surface 收益是否能转化为 full-corpus 收益？
5. 采样、row_weight、BM25 noharm 是否能修复 full-corpus 转化问题？

因此实验采用四格 matched 对照：

| cell | init | data | 目的 |
| --- | --- | --- | --- |
| A | old_init | old_data | old baseline |
| B / D1 | old_init | Q1-DATA | 测新数据单独收益 |
| C | new_init | old_data | 测 new pretrain 单独收益 |
| D / D3 | new_init | Q1-DATA | 测组合收益 |

## 数据构建条件

数据 bank：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1
```

构建脚本：

```text
scripts/build_rlt_sae_q1_data_bank.py
scripts/build_rlt_sae_q1_balanced_splits.py
scripts/materialize_rlt_sae_q1_text_candidate_roots.py
```

Q1-DATA v1 的设计原则：

| slice | 目的 |
| --- | --- |
| C6 continuity | 保留 fiqa/scifact/nfcorpus/quora 与旧 surface 可比性 |
| BEIR QA/fact | 补 QA、fact verification、evidence style |
| scientific / biomedical / technical | 补 scifact/nfcorpus/trec-covid 类科学域 |
| entity / finance | 补 dbpedia/fiqa 类实体与金融匹配 |
| long-tail / StackExchange | 补自然问题、accepted answer、duplicate question |
| web-search weak | 低权重使用 MS MARCO / TREC DL web-search 分布 |
| argument / failure domains | 覆盖 arguana、webis、nfcorpus fallback 等失败模式 |
| noharm retention | 保持 already-good / first-positive retention |

Materialized data bank 状态为 `partial`，原因是 LoTTE / BRIGHT 未进入 v1，部分 BEIR 数据只有 qrel/query metadata，没有本地 candidate surface。实际 v1 仍覆盖 15 个数据集族，`source_file_count=80`。

总行数预览：

| kind | rows |
| --- | ---: |
| BEIR qrel rows | 1,258,873 |
| BEIR query rows | 778,054 |
| local candidate rows | 32,100 |
| StackExchange pair rows | 27,289 |
| TREC DL candidate source rows | 420,576 |
| TREC DL qrel rows | 46,002 |
| TREC DL query rows | 400 |

Source-balanced split：

| split | target rows | actual entries | unique identities |
| --- | ---: | ---: | ---: |
| train | 100,000 | 98,356 | 87,733 |
| gate_dev | 30,000 | 27,746 | 26,917 |
| heldout | 30,000 | 26,400 | 26,329 |
| mining | 50,000 | 50,000 | 50,000 |

Train split 的 bucket policy：

| bucket | target share |
| --- | ---: |
| beir_qa_fact | 25% |
| c6_continuity | 20% |
| scientific_biomedical_technical | 15% |
| entity_finance | 10% |
| long_tail_stackexchange | 10% |
| web_search_weak | 8% |
| argument_failure | 7% |
| noharm_retention | 5% |

## Candidate Root 与 Embedding 条件

候选 root 使用 `candidate_k=80`。文本 root 再经过 pplx embedding 生成 embedded root。

Embedding 条件：

| item | value |
| --- | --- |
| model | `perplexity-ai/pplx-embed-v1-0.6B` |
| runner | `scripts/research_sae_m130_st_embed_jsonl.py` |
| 推理方式 | SentenceTransformer / PyTorch 脚本 |
| 是否 TEI | 否 |
| normalize | false |
| max_seq_length | 512 |
| max_text_chars | 6000 |
| document batch | 24 |
| query batch | 128 |

Embedded roots：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots/q1_train_pplx_candidate_root
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots/q1_gate_dev_pplx_candidate_root
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots/q1_heldout_pplx_candidate_root
```

Embedded candidate root 规模：

| split | candidate rows | query rows | document rows | qrel pairs |
| --- | ---: | ---: | ---: | ---: |
| train | 84,966 | 47,469 | 95,296 | 129,378 |
| gate_dev | 15,050 | 8,597 | 135,857 | 16,846 |
| heldout | 15,093 | 7,201 | 15,517 | 11,423 |

Train root bucket 分布：

| bucket | rows |
| --- | ---: |
| beir_qa_fact | 24,329 |
| c6_continuity | 13,157 |
| scientific_biomedical_technical | 13,197 |
| long_tail_stackexchange | 9,984 |
| entity_finance | 8,570 |
| argument_failure | 6,145 |
| web_search_weak | 5,931 |
| noharm_retention | 3,653 |

主要 train dataset 分布：

| dataset | rows |
| --- | ---: |
| nfcorpus | 25,396 |
| fiqa | 18,151 |
| hotpotqa | 13,631 |
| fever | 10,698 |
| stackexchange-accepted-answer | 7,339 |
| msmarco | 5,931 |
| stackexchange-duplicate | 2,645 |
| scifact | 1,175 |

当前远端存储占用：

| artifact | size |
| --- | ---: |
| Q1-DATA v1 data + embedded roots | 5.1G |
| D1 old_init Q1-DATA b9000 run | 3.1G |
| D3 new_init Q1-DATA b9000 run | 3.1G |
| E1/E2/E5 b2000 each | 1.3G |

## Stage-B 训练条件

主训练脚本：

```text
scripts/research_sae_m130_bm25sae_stage_b_train.py
scripts/q1_stageb_d1_gpu0_remote_job.sh
```

远端训练主机：

```text
100.86.174.112
```

GPU 约束：

```text
docker --gpus device=0
CUDA_VISIBLE_DEVICES=0
NVIDIA_VISIBLE_DEVICES=0
```

Docker image：

```text
nvcr.io/nvidia/pytorch:26.03-py3
```

共同训练参数：

| item | value |
| --- | --- |
| candidate_k | 80 |
| n_features | 16,384 |
| feature_k | 64 |
| query_feature_k | 32 |
| doc_feature_k | 64 |
| lr | 5.0e-6 |
| batch size | 24 |
| eval batch size | 64 |
| amp dtype | bf16 |
| torch compile | off |
| fusion scales | frozen |
| initial_sae_scale | 1.0 |
| initial_bm25_scale | 0.45 |
| scorer | latent_bm25 additive |
| latent tf/query transform | sqrt / sqrt |
| latent length mode | sum |
| latent BM25 k1 / b | 1.2 / 0.75 |

Clean CE loss recipe：

| loss | value |
| --- | ---: |
| loss_multi_ce | 1.0 |
| loss_single_ce | 0.0 |
| loss_teacher_kl | 0.0 |
| loss_recall | 0.0 |
| loss_complement | 0.0 |
| loss_hard_pairwise | 0.0 |
| loss_bm25_noharm | 0.0 |
| loss_reconstruction | 0.0 |
| loss_k_budget | 0.0 |

Selection metric：

```text
selection = BM25+SAE MRR@20 + BM25+SAE hit@20
hit_k = 20
mrr_weight = 1.0
hit_weight = 1.0
```

初始化 checkpoint：

| init | checkpoint | notes |
| --- | --- | --- |
| old_init | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt` | old successful Stage-A |
| new_init | `/home/huoju/leask/runs/ii42-rlt-sae-v1-small-stagea-v1/bm25sae_stagea_best.pt` | pretrain_samples=192,000, pretrain_steps=500 |

## 实验过程

### 1. 数据计划与构建

先将原始“补数据”计划改写为可归因方案：

```text
RLT-SAE-Q1-DATA
= source-balanced data bank
+ typed hard-negative bank
+ noharm/failure-domain bank
+ frozen split / lineage tracking
+ matched Stage-B data ablation
```

执行内容：

1. 下载/整理 BEIR、TREC DL 2019/2020、MS MARCO、StackExchange 额外源。
2. 构建 enriched rows、source-balanced splits、text candidate roots。
3. 因本地 GPU 被占用，embedding 和 Stage-B 训练放到远端 `100.86.174.112` 的 GPU0。
4. 使用 pplx embedding 脚本生成 train/gate_dev/heldout embedded candidate roots。
5. 做 Stage-B preflight 和 batch speed check，选择 batch size 24。

### 2. Matched Stage-B clean CE

训练预算：

```text
2k / 5k / 9k
eval_every=500
save checkpoints at eval steps
```

四格对照在 2k、5k、9k 都完成。关键 9k 结果：

| cell | init | data | selection | BM25+SAE MRR@20 | BM25+SAE hit@20 | SAE MRR@20 | SAE hit@20 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | old_init | old_data | 1.779584 | 0.821908 | 0.957676 | 0.800246 | 0.958752 |
| B / D1 | old_init | Q1-DATA | 1.810837 | 0.849508 | 0.961329 | 0.852853 | 0.971761 |
| C | new_init | old_data | 1.763167 | 0.810155 | 0.953013 | 0.771793 | 0.934362 |
| D / D3 | new_init | Q1-DATA | 1.794404 | 0.828158 | 0.966246 | 0.783075 | 0.960997 |

数据收益：

| comparison | selection | BM25+SAE MRR@20 | BM25+SAE hit@20 | SAE MRR@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B - A | +0.031253 | +0.027600 | +0.003653 | +0.052607 | +0.013009 |
| D - C | +0.031236 | +0.018003 | +0.013233 | +0.011282 | +0.026635 |

初始化影响：

| comparison | selection | BM25+SAE MRR@20 | BM25+SAE hit@20 | SAE MRR@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C - A | -0.016416 | -0.011753 | -0.004663 | -0.028453 | -0.024390 |
| D - B | -0.016433 | -0.021350 | +0.004917 | -0.069778 | -0.010764 |

解释：

1. Q1-DATA 在 old_init 和 new_init 下都提供稳定 candidate-surface 收益。
2. new_init 当前弱于 old_init，且弱点主要在 MRR/SAE MRR，不是简单 hit@20。
3. 在当前证据下，后续应以 old_init + Q1-DATA 作为主要诊断线，不应急着推广 new_init。

### 3. D1 vs D3 学习曲线

D1 old_init Q1-DATA 在 9k 内始终强于 D3 new_init Q1-DATA。

| checkpoint | D1 selection | D3 selection | D1-D3 selection | D1 BM25+SAE MRR@20 | D3 BM25+SAE MRR@20 | D1-D3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1.809341 | 1.787834 | +0.021507 | 0.847614 | 0.826372 | +0.021242 |
| 5k | 1.810416 | 1.792375 | +0.018041 | 0.848688 | 0.828056 | +0.020633 |
| 8k | 1.812012 | 1.794748 | +0.017264 | 0.850417 | 0.829765 | +0.020653 |
| 9k | 1.810837 | 1.794404 | +0.016433 | 0.849508 | 0.828158 | +0.021350 |

D1 best：

```text
step 1500
selection 1.812676
BM25+SAE MRR@20 0.850151
SAE MRR@20 0.855063
```

D3 best：

```text
step 8000
selection 1.794748
BM25+SAE MRR@20 0.829765
SAE MRR@20 0.784106
```

### 4. Full-Corpus M311 评估

评估条件：

```text
datasets = fiqa, nfcorpus, scifact
profile = q32/d64
max_df_ratio = 0.12
top_k = 100
skip_dense = 1
primary = bm25_latent_bm25_score_fusion macro average
```

宏平均结果：

| run | MRR@20 | NDCG@10 | R@20 | R@100 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| old_data old_init M329 q32 | 0.569991 | 0.482102 | 0.537406 | 0.658088 | 0.392195 |
| old_data new_init M329 q32 | 0.467693 | 0.396252 | 0.478548 | 0.614677 | 0.322313 |
| Q1-DATA D1 old_init b9000 q32 | 0.566304 | 0.477445 | 0.533667 | 0.657642 | 0.388573 |
| Q1-DATA D3 new_init b9000 q32 | 0.456268 | 0.385177 | 0.477957 | 0.613149 | 0.313790 |

D1 old_init Q1-DATA 相对 old reference：

| dataset | MRR@20 | NDCG@10 | R@20 | R@100 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | -0.006321 | -0.006720 | -0.002340 | -0.007933 | -0.005479 |
| nfcorpus | +0.000224 | -0.001372 | -0.003877 | -0.000073 | +0.000495 |
| scifact | -0.004967 | -0.005879 | -0.005000 | +0.006667 | -0.005885 |

宏平均 delta：

| metric | D1 - old reference |
| --- | ---: |
| MRR@20 | -0.003687 |
| NDCG@10 | -0.004657 |
| R@20 | -0.003739 |
| R@100 | -0.000446 |
| MAP@100 | -0.003622 |

q96/d192 profile sweep：

```text
Q1-DATA D1 q96/d192 与 q32/d64 数值完全相同。
```

解释：

1. Q1-DATA 的 candidate-surface 增益没有转化为 full-corpus promotion。
2. D1 接近 old reference，但 MRR/MAP 宏平均仍略低。
3. D3/new_init 在 full-corpus 上继续明显弱于 D1。
4. q96/d192 不改善，说明问题不在 query/doc profile 的简单宽度。

### 5. 采样 / hard-negative / row_weight 实验

基于 full-corpus 结果，设计 E1/E2/E5 2k short-gate：

| ID | 配置 | 目的 |
| --- | --- | --- |
| E1 | existing row_weight + weighted sampling | 测现有 row_weight 是否有效 |
| E2 | E1 + BM25 noharm pairwise | 防 already-good / BM25-strong positive 退化 |
| E5 | row_weight v2 + weighted sampling | 强化 full-corpus/failure/noharm rows，降低 weak web/StackExchange 干扰 |

E2 noharm 参数：

```text
LOSS_FINAL_BM25_NOHARM=0.05
LOSS_SAE_BM25_NOHARM=0.02
BM25_NOHARM_MIN_POSITIVE=0.75
BM25_NOHARM_MARGIN=0.05
BM25_NOHARM_TOP_NEGATIVES=16
```

E5 row_weight v2：

| row_weight | rows |
| ---: | ---: |
| 0.3 | 5,931 |
| 0.5 | 9,984 |
| 0.7 | 24,329 |
| 1.5 | 40,535 |
| 2.0 | 3,520 |
| 2.5 | 56 |
| 4.0 | 611 |

E5 top row categories：

| category | rows |
| --- | ---: |
| human_qrel | 48,872 |
| bm25_sae_hit | 18,744 |
| stackexchange_accepted_answer_positive | 7,339 |
| weak_qrel | 5,931 |
| stackexchange_duplicate_question_positive | 2,645 |
| not_retrieved_by_controls | 768 |
| dense_miss | 611 |
| candidate_hit_score_low | 56 |

2k final 结果：

| run | selection | d_sel | BM25+SAE MRR@20 | d_BM25+SAE | BM25+SAE hit@20 | SAE MRR@20 | d_SAE | SAE hit@20 | short gate | clean beat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean D1 b2000 | 1.813165 | 0.000000 | 0.850706 | 0.000000 | 0.962458 | 0.854530 | 0.000000 | 0.969037 | baseline | baseline |
| E1 weighted v1 | 1.811766 | -0.001399 | 0.850171 | -0.000536 | 0.961595 | 0.852316 | -0.002214 | 0.968837 | pass | fail |
| E2 weighted + noharm | 1.808157 | -0.005008 | 0.845832 | -0.004875 | 0.962326 | 0.851043 | -0.003487 | 0.969236 | fail | fail |
| E5 row_weight v2 | 1.810207 | -0.002958 | 0.848347 | -0.002360 | 0.961860 | 0.854126 | -0.000404 | 0.970233 | pass | fail |

Best events：

| run | best step | selection | d_sel | BM25+SAE MRR@20 | d_BM25+SAE | SAE MRR@20 | d_SAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 weighted v1 | 1500 | 1.812467 | -0.000698 | 0.850540 | -0.000167 | 0.854607 | +0.000077 |
| E2 weighted + noharm | 1000 | 1.812677 | -0.000488 | 0.850219 | -0.000488 | 0.852131 | -0.002399 |
| E5 row_weight v2 | 1500 | 1.813019 | -0.000146 | 0.850959 | +0.000252 | 0.853672 | -0.000858 |

解释：

1. E1 不崩，但 final 不赢 clean D1。
2. E2 noharm 没有净收益，final selection 跌破 short gate。
3. E5 是最接近 clean 的变体，best step 的 BM25+SAE MRR@20 略高于 clean，但 selection 仍未超过 clean，final 回落。
4. 仅靠当前 candidate-root 内部 row_weight / sampling 调整，不足以修复 full-corpus 转化。

## 总结论

### 已证明

Q1-DATA v1 在 matched Stage-B candidate-surface 上有效：

```text
old_init: Q1-DATA - old_data selection = +0.031253 at b9000
new_init: Q1-DATA - old_data selection = +0.031236 at b9000
```

这说明数据配方方向成立：多域、source-balanced、failure/noharm/long-tail rows 比旧 C6-style surface 更适合当前 latent-BM25 Stage-B。

### 未证明

Q1-DATA v1 没有通过 full-corpus promotion：

```text
old_data old_init M329 q32 macro MRR@20 = 0.569991
Q1-DATA D1 old_init q32 macro MRR@20 = 0.566304
```

MAP@100、NDCG@10 也略低；q96/d192 没有改善。

E1/E2/E5 也没有产生 clean beater，因此不能证明“调采样/row_weight/noharm”足以把 candidate-surface 收益转成 full-corpus 收益。

### 当前判断

1. Q1-DATA 可以作为下一阶段训练的数据基底。
2. 不应直接把 E1/E2/E5 扩到 5k/9k。
3. 不应把 new_init 作为当前主线，除非 old_init 路线先过 full-corpus gate。
4. 下一步应构建 full-corpus mined hard-negative root，从 M311 三域 full-corpus 失败样本中抽取高分 false positives、missed positives、already-good noharm rows。

## 下一步建议

建议启动 `Q1-DATA-MINED-HARD-v1`：

| step | 内容 |
| --- | --- |
| 1 | 从 D1 b9000 full-corpus eval 的 fiqa/nfcorpus/scifact run 中抽取 high-score false positives |
| 2 | 标注 hard_negative_type：high_df_collision、broad_topic_intruder、entity_intruder、answer_missing、same_topic_not_answer |
| 3 | 加入 already-good retention rows，保持 BM25+SAE 不伤害旧 reference |
| 4 | 构建新的 train/gate-dev root，不重新混入更多 weak web rows |
| 5 | 先跑 old_init 2k short gate，再决定是否扩 5k/full-corpus |

建议 gate：

| gate | threshold |
| --- | --- |
| 2k candidate-surface | selection 和 BM25+SAE MRR@20 不低于 clean D1 b2000，且 SAE MRR@20 不 collapse |
| 5k full-corpus | macro MRR@20 > 0.569991，MAP@100 > 0.392195，R@100 >= 0.658088 |
| domain noharm | fiqa/scifact/nfcorpus 任一域 MRR@20 不低于 old reference - 0.005 |

## 主要 Artifacts

计划与结果报告：

```text
q1-data-plan.md
docs/research-reports/q1-data-hard-negative-sampling-experiment-plan.zh.md
docs/research-reports/q1-data-hard-negative-sampling-experiment-results.zh.md
docs/research-reports/q1-data-consolidated-experiment-report.zh.md
```

Q1-DATA data bank：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1
```

Matched Stage-B comparison：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-4cell-b2000-compare-v1/summary.md
/home/huoju/leask/runs/ii42-rlt-sae-q1data-4cell-b5000-compare-v1/summary.md
/home/huoju/leask/runs/ii42-rlt-sae-q1data-4cell-b9000-compare-v1/summary.md
/home/huoju/leask/runs/ii42-rlt-sae-q1data-d1-d3-b9000-compare-v1/summary.md
```

Full-corpus comparison：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-b9000-full-corpus-compare-v1/summary.md
/home/huoju/leask/runs/ii42-rlt-sae-q1data-b9000-full-corpus-profile-sweep-v1/summary.md
```

Sampling/noharm/row_weight experiments：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1e2e5-b2000-compare-v1/summary.md
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1-old_init-b2000-weighted-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e2-old_init-b2000-weighted-noharm-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e5-old_init-b2000-weighted-v2-v1
```

关键脚本：

```text
scripts/download_rlt_sae_q1_missing_data.sh
scripts/build_rlt_sae_q1_data_bank.py
scripts/build_rlt_sae_q1_balanced_splits.py
scripts/materialize_rlt_sae_q1_text_candidate_roots.py
scripts/q1_pplx_embed_gpu0_remote_job.sh
scripts/q1_stageb_d1_gpu0_remote_job.sh
scripts/build_q1_weighted_candidate_root.py
scripts/run_q1data_e1e2e5_b2000_gpu0_remote.sh
scripts/research_sae_q1data_sampling_report.py
```
