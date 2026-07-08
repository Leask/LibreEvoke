# RankStage-L2 S28 SAE Synthetic Atom Transformer 结果

日期：2026-07-07

## 结论

S28a 证明了 atom transformer rerank head 能在 **同分布 NQ synthetic holdout** 上学习 Qwen teacher 的排序模式，但当前 **NQ-only teacher synthetic 数据不能泛化到 OOD**。

因此这轮不应直接结论为“网络结构失败”。更准确的判断是：

```text
atom rerank head 有效；
NQ-only synthetic teacher 数据覆盖不足；
当前 checkpoint 不能作为 always-on OOD reranker。
```

下一步应先扩大 teacher synthetic 数据覆盖，做 multi-dataset SAE-candidate teacher distillation，而不是继续只在 NQ 上加深网络。

## 数据与设置

冻结 retriever：

```text
/home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
```

候选生成方式：

```text
M6E step4000 SAE retrieval top20
```

不是 BM25 候选。Qwen teacher 只用于给 SAE 候选打分并生成 pseudo positive。

NQ synthetic pseudo root：

```text
/home/huoju/leask/runs/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s27c-sae-synthetic-nq-train-full_20260707T113435Z/candidate_roots/nq_m6e_sae_top20_qwen_pseudo
```

总行数：

```text
21434
```

S28a split：

```text
train:   19291 rows
holdout:  2143 rows
```

cross-synthetic test：

```text
cqadupstack_m6e_sae_top20_qwen_pseudo: 3616 rows
```

## 模型结构

S28a head：

```text
AtomSlateTransformer
atom_dim = 96
pool_topk = 128
d_model = 256
transformer_layers = 4
transformer_heads = 8
transformer_ffn = 768
dropout = 0.10
delta_activation = tanh
delta_scale = 1.0
base_bm25_weight = 0.0
```

训练参数量：

```text
head trainable parameters = 4,425,113
retriever trainable parameters = 0
```

loss：

```text
multi_ce = 0.45
teacher_kl = 0.40
teacher_rank_pairwise = 0.15
m6e_noharm = 0.02
bm25_noharm = 0.0
original_noharm = 0.0
delta_l1 = 0.001
```

训练输出：

```text
/home/huoju/leask/runs/rankstage-l2-s28-nq-synthetic-transformer-v1/ii42-rankstage-l2-s28a-nq-synthetic-atom-transformer_20260707T184245Z
```

best checkpoint：

```text
/home/huoju/leask/runs/rankstage-l2-s28-nq-synthetic-transformer-v1/ii42-rankstage-l2-s28a-nq-synthetic-atom-transformer_20260707T184245Z/rankstage_l2_atom_transformer_best.pt
```

## NQ holdout 结果

NQ holdout 上 teacher signal 很强：

| model | NDCG@20 |
| --- | ---: |
| M6E atom baseline | 0.608228 |
| head step0 | 0.608228 |
| head best step400 | 0.803329 |
| head final step3000 | 0.779563 |
| Qwen teacher | 0.998379 |

best step：

```text
step = 400
```

这说明 head 学到了明显的 atom rerank 模式：

```text
best delta vs M6E on NQ holdout = +0.195101 NDCG@20
```

但 step400 后开始回落，说明当前训练目标/数据仍有分布特化或过拟合。

## Cross-synthetic 结果

在 cqadupstack synthetic test 上，head 低于 M6E baseline：

| model | NDCG@20 |
| --- | ---: |
| M6E atom baseline | 0.892575 |
| S28a head | 0.807322 |
| Qwen teacher | 0.998775 |

```text
head delta vs M6E = -0.085253 NDCG@20
```

这已经说明 NQ-only teacher synthetic 不能直接迁移到另一个 BEIR family。

## Q1 OOD 结果

OOD eval 输出：

```text
/home/huoju/leask/runs/rankstage-l2-s24-transformer-ood-eval-v1/ii42-rankstage-l2-s28b-nq-synthetic-best-ood-q1_20260707T185524Z/rankstage_l2_atom_transformer_ood_eval_summary.json
```

Validation：

| model | NDCG@20 | delta vs M6E |
| --- | ---: | ---: |
| M6E atom | 0.617423 | 0.000000 |
| S28a head | 0.500876 | -0.116547 |
| Qwen teacher | 0.662023 | +0.044600 |
| original | 0.655972 | +0.038549 |

Head bootstrap CI95 for delta NDCG@20:

```text
[-0.131518, -0.102693]
```

Test：

| model | NDCG@20 | delta vs M6E |
| --- | ---: | ---: |
| M6E atom | 0.629416 | 0.000000 |
| S28a head | 0.517546 | -0.111871 |
| Qwen teacher | 0.669586 | +0.040170 |
| original | 0.662403 | +0.032987 |

Head bootstrap CI95 for delta NDCG@20:

```text
[-0.127282, -0.095954]
```

OOD 结论：

```text
teacher 在 Q1 OOD 上仍有正向 signal；
S28a head 没有学到可迁移的 teacher behavior；
S28a always-on OOD rerank reject。
```

## 工程修复

独立 OOD eval loader 之前没有恢复 `delta_activation` / `delta_scale`，会把 tanh residual checkpoint 当成 linear residual 评估。

已修复：

```text
scripts/eval_rankstage_l2_atom_transformer_reranker.py
scripts/train_rankstage_l2_atom_transformer_reranker.py
```

训练内部 summary/test 没受这个问题影响，因为训练脚本是在同一个 tanh-config head 对象上加载 best state 后测试。

## 判断

S28a 的正向证据：

1. 4.4M 参数 atom transformer head 可以在冻结 M6E atoms 上显著提高 NQ holdout teacher-pseudo NDCG。
2. Qwen teacher 分数确实能通过 atom features 被部分蒸馏。
3. 训练没有错误地更新 retriever，retriever trainable parameters 为 0。

S28a 的负向证据：

1. best step 仍较早，step400 后 holdout 开始回落。
2. cqadupstack synthetic test 明显低于 M6E baseline。
3. Q1 OOD validation/test 显著低于 M6E baseline，且 bootstrap CI 全负。

综合判断：

```text
当前瓶颈不是 head 容量；
当前瓶颈是 teacher synthetic 数据只覆盖 NQ，导致学习到 NQ-specific rerank pattern。
```

## 下一步

S29 应改成 multi-dataset teacher synthetic distillation：

```text
candidate generation:
  M6E step4000 SAE retrieval top20/top50

teacher:
  Qwen3-Reranker-4B fixed tokenizer/scoring

datasets:
  nq
  cqadupstack
  scidocs
  fiqa
  nfcorpus
  trec-covid
  fever / climate-fever where available
```

训练设计：

1. 每个 dataset 建 SAE-candidate teacher pseudo root，候选必须来自 SAE retrieval。
2. 用 source-balanced sampler 或 dataset-balanced merge，避免 NQ 数量压倒其它 family。
3. selection metric 不再只看 NQ holdout；改为 multi-dataset holdout macro NDCG@20。
4. 保留一个完全未参与训练的 OOD eval package，不能混入训练数据。
5. 先证明 mixed synthetic head 在至少部分 held-out families 上正向，再考虑更深 head 或 gate。

验收线：

```text
ID/mixed holdout:
  macro NDCG@20 vs M6E > 0

cross-family synthetic:
  no large negative family hotspot

true OOD package:
  validation/test NDCG@20 delta should be near-zero or positive;
  if仍显著负向，则不能进入 gate 训练。
```
