# Q1-DATA 负样本/采样实验计划

日期：2026-06-19

## 背景结论

Q1-DATA v1 的 matched Stage-B ablation 已完成 2k / 5k / 9k：

```text
A old_init + old_data
B old_init + Q1-DATA
C new_init + old_data
D new_init + Q1-DATA
```

9k candidate-surface 结果显示，Q1-DATA 作为数据配方有稳定正收益：

| comparison | selection | BM25+SAE MRR@20 | BM25+SAE hit@20 | SAE MRR@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B - A | +0.031253 | +0.027600 | +0.003653 | +0.052607 | +0.013009 |
| D - C | +0.031236 | +0.018003 | +0.013233 | +0.011282 | +0.026635 |

但 full-corpus M311 三域验证没有通过 promotion gate：

| run | profile | score-fusion macro MRR@20 | R@100 | MAP@100 |
| --- | --- | ---: | ---: | ---: |
| M329 old_data old_init reference | q32/d64 | 0.569991 | 0.658088 | 0.392195 |
| Q1-DATA D1 old_init | q32/d64 | 0.566304 | 0.657642 | 0.388573 |
| Q1-DATA D1 old_init | q96/d192 | 0.566304 | 0.657642 | 0.388573 |
| Q1-DATA D3 new_init | q32/d64 | 0.456268 | 0.613149 | 0.313790 |

结论：

```text
Q1-DATA 数据配方有效；
但 clean CE 没有把 candidate-surface 收益稳定转化为 full-corpus 收益；
下一步应改训练采样、row_weight、hard-negative/noharm loss，而不是继续比较 new_init。
```

## 实验目标

1. 保持 Q1-DATA v1 数据面，验证训练采样或负样本 loss 是否改善 full-corpus 转化。
2. 优先使用 `old_init + Q1-DATA`，隔离 pretrain 差异。
3. 先跑低成本 2k short gate，再把 winner 扩到 5k 和 full-corpus M311。
4. 只有 old_init 路线过 full-corpus gate 后，再迁移到 new_init。

## 可执行实验矩阵

| ID | run suffix | 训练数据 | 采样/loss 改动 | 目的 | 优先级 |
| --- | --- | --- | --- | --- | --- |
| E1 | `weighted-v1` | Q1-DATA v1 | `--weighted-row-sampling` | 测现有 row_weight 是否有效 | P0 |
| E2 | `weighted-noharm-v1` | Q1-DATA v1 | E1 + BM25 noharm pairwise | 防 already-good / BM25-strong positive 退化 | P0 |
| E3 | `hardpair-v1` | Q1-DATA v1 | hard pairwise loss | 压 row 内 hardest false positives | P1 |
| E4 | `weighted-hardpair-v1` | Q1-DATA v1 | E1 + E3 | 测采样和 hard-pairwise 是否叠加 | P1 |
| E5 | `weighted-v2-v1` | Q1-DATA row_weight v2 | weighted sampling | 强化 full-corpus 三域/noharm rows，降低弱 web/StackExchange 干扰 | P0 |

## 参数定义

### E1: weighted sampling

```text
WEIGHTED_ROW_SAMPLING=1
LOSS_MULTI_CE=1.0
all other auxiliary losses = 0
```

### E2: weighted + BM25 noharm

```text
WEIGHTED_ROW_SAMPLING=1
LOSS_MULTI_CE=1.0
LOSS_FINAL_BM25_NOHARM=0.05
LOSS_SAE_BM25_NOHARM=0.02
BM25_NOHARM_MIN_POSITIVE=0.75
BM25_NOHARM_MARGIN=0.05
BM25_NOHARM_TOP_NEGATIVES=16
```

### E3: hard pairwise

```text
LOSS_MULTI_CE=1.0
LOSS_FINAL_HARD_PAIRWISE=0.05
LOSS_SAE_HARD_PAIRWISE=0.02
HARD_PAIRWISE_TOP_NEGATIVES=32
```

### E4: weighted + hard pairwise

```text
WEIGHTED_ROW_SAMPLING=1
LOSS_MULTI_CE=1.0
LOSS_FINAL_HARD_PAIRWISE=0.05
LOSS_SAE_HARD_PAIRWISE=0.02
HARD_PAIRWISE_TOP_NEGATIVES=32
```

### E5: row_weight v2 + weighted sampling

构建新 train root，仅重写 `candidate_rows.jsonl` 的 `row_weight`，不重新 embedding。

权重规则：

| source / category | row_weight |
| --- | ---: |
| `noharm_retention:*` | 2.0 |
| `c6_continuity:fiqa/nfcorpus/scifact` | 1.5 |
| `scientific_biomedical_technical:nfcorpus/scifact` | 1.5 |
| `entity_finance:fiqa` | 1.5 |
| `argument_failure:nfcorpus` | 1.5 |
| `bm25_sae_hit` | 0.75 |
| `web_search_weak:msmarco` | 0.3 |
| `long_tail_stackexchange:*` | 0.5 |
| `beir_qa_fact:*` | 0.7 |
| `dense_miss` | at least 4.0 |
| `candidate_hit_score_low` | at least 2.5 |
| `not_retrieved_by_controls` | at least 1.5 |

## 运行策略

### Stage 1: 2k short gate

先跑：

```text
E1 weighted-v1
E2 weighted-noharm-v1
E5 weighted-v2-v1
```

如果三者都没超过 clean D1 b2000，则不继续 5k，转向真正 full-corpus mined hard negatives。

### Stage 2: 5k full-corpus gate

只把 2k winner 扩到 5k，并跑 M311 full-corpus 三域：

```text
scifact nfcorpus fiqa
q32/d64
max_df_ratio=0.12
top_k=100
skip_dense=1
```

### Stage 3: 9k promotion candidate

只有 5k full-corpus 超过 M329 old q32 reference 时，才跑 9k。

## Short Gate

2k candidate-surface 通过标准：

| metric | threshold |
| --- | ---: |
| selection | >= clean D1 b2000 - 0.005 |
| BM25+SAE MRR@20 | >= clean D1 b2000 - 0.005 |
| SAE MRR@20 | no collapse, >= clean D1 b2000 - 0.015 |

clean D1 b2000 reference：

```text
selection             1.813165
BM25+SAE MRR@20      0.850706
BM25+SAE hit@20      0.962458
SAE MRR@20           0.854530
SAE hit@20           0.969037
```

## Full-Corpus Gate

5k/9k promotion gate 使用 M311 score-fusion 宏平均：

| metric | threshold |
| --- | ---: |
| macro MRR@20 | > 0.569991 |
| macro MAP@100 | > 0.392195 |
| macro R@100 | >= 0.658088 |
| nfcorpus R@100 | >= 0.305509 |

此外，单域不能出现明显退化：

```text
fiqa/scifact/nfcorpus score-fusion MRR@20 任一域不得低于 old reference - 0.005。
```

## Stop Rules

停止继续烧 GPU 的条件：

1. 2k candidate-surface 未超过 clean D1 或明显低于 clean D1。
2. 5k full-corpus 低于 M329 old q32 reference，且 q96/d192 无收益。
3. noharm loss 导致 BM25+SAE hit@20 或 SAE hit@20 明显下降。
4. D3/new_init 不作为当前主线，除非 old_init 路线先过 full-corpus gate。

## Artifact Paths

计划文件：

```text
docs/research-reports/q1-data-hard-negative-sampling-experiment-plan.zh.md
```

row_weight v2 构建脚本：

```text
scripts/build_q1_weighted_candidate_root.py
```

训练 wrapper：

```text
scripts/q1_stageb_d1_gpu0_remote_job.sh
/home/huoju/leask/q1_train_scripts/q1_stageb_d1_gpu0.sh
```

预期输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1-old_init-b2000-weighted-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e2-old_init-b2000-weighted-noharm-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e5-old_init-b2000-weighted-v2-v1
```
