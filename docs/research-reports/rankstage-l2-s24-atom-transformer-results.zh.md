# RankStage-L2 S24 Atom Transformer Results

更新时间：2026-07-07

## 结论

S24 证明了更强的 atom reranker 在 ID local20 上有效，但 **always-on OOD rerank 仍不成立**。

关键结论：

```text
S24a ID test:
  head_model NDCG@20 = 0.898403
  M6E atom   NDCG@20 = 0.888878
  delta      NDCG@20 = +0.009525

S24b OOD package test:
  head_model NDCG@20 = 0.622527
  M6E atom   NDCG@20 = 0.629416
  delta      NDCG@20 = -0.006889

S24 raw H160 heldout:
  head_model NDCG@20 = 0.768899
  M6E atom   NDCG@20 = 0.818805
  delta      NDCG@20 = -0.049906
```

因此，S24a 不能作为 deployable always-on reranker。下一步应进入 S24c：

```text
base = M6E atom / base_score
head = atom transformer residual
gate = query/slate no-harm classifier
final = base + gate * residual_delta
```

---

## S24.0 数据审计

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s24-data-audit-v1/
ii42-rankstage-l2-s24-data-audit-m6e-step4000-local20_20260707T022454Z/
rankstage_l2_s24_data_ledger.json
```

审计对象：

```text
frozen retriever = M6E step4000
candidate roots = S20 Qwen4 local20 train/validation/test
teacher = dense_scores = Qwen4 local20 negative_log_rank alpha=0.5
```

整体 teacher vs M6E atom：

| split | rows | Qwen4 NDCG@20 | M6E atom NDCG@20 | delta | teacher win rate | teacher loss rate |
|---|---:|---:|---:|---:|---:|---:|
| train_local20 | 5626 | 0.934307 | 0.885764 | +0.048543 | 18.15% | 3.71% |
| validation_local20 | 746 | 0.929183 | 0.882265 | +0.046917 | 19.44% | 4.42% |
| test_local20 | 710 | 0.931651 | 0.888878 | +0.042773 | 17.32% | 4.37% |

判断：

```text
Go: 数据中同时存在足够 teacher-better 和 teacher-worse 样本。
这足以训练 rerank head，也足以训练后续 no-harm/gate。
```

---

## S24a Atom Transformer

训练输出：

```text
/home/huoju/leask/runs/rankstage-l2-s24-atom-transformer-v1/
ii42-rankstage-l2-s24a-m6e-atom-transformer-local20_20260707T023206Z/
```

Best checkpoint：

```text
/home/huoju/leask/runs/rankstage-l2-s24-atom-transformer-v1/
ii42-rankstage-l2-s24a-m6e-atom-transformer-local20_20260707T023206Z/
rankstage_l2_atom_transformer_best.pt
```

结构：

```text
trainable params = 1,382,041
retriever trainable params = 0
atom_dim = 64
pool_topk = 96
d_model = 128
layers = 2
heads = 4
ffn = 256
base_bm25_weight = 0.45
```

训练现象：

```text
best validation NDCG@20 = 0.899651 at step 100
step 1000 validation NDCG@20 = 0.882846
```

解释：模型很快学到 teacher/local20 信号，但继续训练会过拟合或破坏 no-harm。

ID test：

| scorer | NDCG@20 | MRR@20 | hit@20 |
|---|---:|---:|---:|
| head_model | 0.898403 | 0.873263 | 1.000000 |
| M6E atom | 0.888878 | 0.862734 | 1.000000 |
| base_score | 0.895290 | 0.869231 | 1.000000 |
| BM25 | 0.905016 | 0.882226 | 1.000000 |
| original | 0.894410 | 0.868905 | 1.000000 |
| Qwen4 teacher | 0.931651 | 0.913489 | 1.000000 |

判断：

```text
ID 有效：head vs M6E atom NDCG@20 +0.009525, MRR@20 +0.010529。
但它主要超过 M6E atom，不超过 BM25，也只略高于 base_score。
```

---

## S24b OOD Package

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s24-transformer-ood-eval-v1/
ii42-rankstage-l2-s24b-transformer-ood-q1-package-local20_20260707T023417Z/
rankstage_l2_atom_transformer_ood_eval_summary.json
```

Q1 OOD package：

| split | scorer | NDCG@20 | MRR@20 | hit@20 |
|---|---|---:|---:|---:|
| validation | head_model | 0.610462 | 0.612244 | 0.700960 |
| validation | M6E atom | 0.617423 | 0.622001 | 0.700960 |
| validation | original | 0.655972 | 0.667455 | 0.700960 |
| validation | Qwen4 teacher | 0.662023 | 0.678759 | 0.700960 |
| test | head_model | 0.622527 | 0.621887 | 0.698413 |
| test | M6E atom | 0.629416 | 0.634562 | 0.698413 |
| test | original | 0.662403 | 0.670340 | 0.698413 |
| test | Qwen4 teacher | 0.669586 | 0.679890 | 0.698413 |

Head vs M6E atom：

```text
validation delta NDCG@20 = -0.006960
validation bootstrap CI95 = [-0.016409, +0.002617]

test delta NDCG@20 = -0.006889
test bootstrap CI95 = [-0.015239, +0.000967]
```

分组现象：

```text
positive:
  validation beir_qa_fact:fever +0.016787
  validation c6_continuity:quora +0.003543
  test c6_continuity:fiqa +0.011425
  test web_search_weak:msmarco +0.003646

negative:
  validation entity_finance:fiqa -0.157057
  validation stackexchange accepted-answer -0.247628
  test entity_finance:fiqa -0.079147
  test scientific_biomedical_technical:nfcorpus -0.106037
```

判断：

```text
Hard promotion gate failed.
Diagnostic gate passed: 有少数 OOD family 正向，说明可以继续做 gated residual。
```

---

## S24 Raw H160 OOD

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s24-transformer-ood-eval-v1/
ii42-rankstage-l2-s24c-transformer-q1-raw-h160-local20_20260707T_manual/
rankstage_l2_atom_transformer_ood_eval_summary.json
```

Raw H160：

| split | scorer | NDCG@20 | MRR@20 | hit@20 |
|---|---|---:|---:|---:|
| gate_dev | head_model | 0.704856 | 0.710699 | 0.795276 |
| gate_dev | M6E atom | 0.716349 | 0.731471 | 0.795276 |
| gate_dev | base_score | 0.713720 | 0.727677 | 0.795276 |
| gate_dev | original | 0.737240 | 0.749615 | 0.795276 |
| gate_dev | Qwen4 teacher | 0.756197 | 0.780634 | 0.795276 |
| heldout | head_model | 0.768899 | 0.761147 | 1.000000 |
| heldout | M6E atom | 0.818805 | 0.844729 | 1.000000 |
| heldout | base_score | 0.799891 | 0.816838 | 1.000000 |
| heldout | original | 0.924362 | 1.000000 | 1.000000 |
| heldout | Qwen4 teacher | 0.924362 | 1.000000 | 1.000000 |

Head vs M6E atom：

```text
gate_dev delta NDCG@20 = -0.011493
gate_dev CI95 = [-0.013129, -0.009632]

heldout delta NDCG@20 = -0.049906
heldout CI95 = [-0.052251, -0.047195]
```

分组现象：

```text
positive:
  gate_dev fever +0.016166
  gate_dev hotpotqa +0.010954
  heldout hotpotqa +0.017831
  heldout fever +0.009937

negative:
  gate_dev entity_finance:fiqa -0.143438
  gate_dev stackexchange accepted-answer -0.129981
  heldout cqadupstack -0.132021
  heldout trec-covid -0.058749
```

判断：

```text
Raw OOD confirms always-on head is unsafe。
问题不是模型完全无效，而是缺少 fallback/gate。
```

---

## 下一步

进入 S24c gated residual reranker：

1. 保留 S24a transformer head 作为 residual candidate。
2. 增加 query/slate gate，默认靠近 fallback。
3. Gate label 用 teacher-vs-base 与 qrel no-harm 构造：
   - teacher/base improve rows => gate positive；
   - teacher/base worse 或 OOD-risk slices => gate negative。
4. 训练目标从 “always improve ranking” 改为：

```text
improve where teacher/base signal supports rerank
fallback where rerank would hurt M6E/base/original positives
```

验收目标：

```text
ID: 不低于 S24a head 的主要收益太多。
OOD: overall >= M6E atom 或至少 >= base_score，并消除大类负向回撤。
```
