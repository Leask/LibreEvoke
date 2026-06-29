# M310B BEIR vs MTEB 近零差异 Root Cause 审计

日期：2026-06-23

## 结论

当前没有证据支持“同一个 M310B/SAE checkpoint 在 BEIR 很强、但在 MTEB
几乎为 0”。更准确的结论是：

```text
BEIR 强结果来自 old cached-scaleup surface，但该 surface 实际加载的是 M190
checkpoint；当前 MTEB 10 task 评估加载的是 Q2 B5 step1500 checkpoint。
```

因此这不是一个单纯的 MTEB evaluator、qrels、doc id namespace 或指标实现故障，
而是 eval 目标和 checkpoint 标签混用造成的对比错位。

## 关键证据

### 1. 两条 surface 使用的 checkpoint 不同

| Surface | Run path | Checkpoint | Profile |
| --- | --- | --- | --- |
| old `M310B cached-scaleup` BEIR | `/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1` | `/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt` | `doc_active_k=64`, `query_active_k=80`, encode feature-k 默认 |
| MTEB M310 surface | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-m310surface-v1` | `/home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt` | `doc_active_k=96`, `query_active_k=64`, `encode_doc_feature_k=96`, `encode_query_feature_k=64` |

old surface 的 run 目录名包含 `m310b`，但 `posting_surface_summary.json` 中记录的
真实 checkpoint 是 M190。这一点在 `scifact/nfcorpus/fiqa` 三个 BEIR official
roots 上一致。

### 2. MTEB qrels / ID 映射 / metric 不是主因

把 old `M310B cached-scaleup` 的 FiQA BEIR surface 映射到 MTEB FiQA qrels 空间
后重新计分，SAE 仍然是强结果：

| Source | NDCG@10 | MAP@100 | R@100 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.23600 | 0.18862 | 0.50861 | 0.29372 |
| SAE | 0.43018 | 0.37431 | 0.74281 | 0.51101 |
| latent_binary_bm25 | 0.41876 | 0.36347 | 0.73799 | 0.49620 |
| BM25 + latent w0.35 | 0.44654 | 0.38504 | 0.76228 | 0.52035 |
| BM25 + latent w0.5 | 0.44322 | 0.38224 | 0.75904 | 0.51825 |
| posting_score | 0.33172 | 0.27597 | 0.64145 | 0.40486 |

这说明 MTEB-style scoring 本身可以给 old surface 的 SAE/latent 排序打出正常高分。
如果 qrels、doc id mapping 或 NDCG/MAP 实现有系统性错误，old surface 在这个复核
中也应该被打低，但事实不是这样。

### 3. 同一 FiQA query 级别能看到 latent surface 断开

FiQA query `10034` 的相关文档 `181942` 在两条 surface 中都被 BM25 找到，但
SAE/latent 分数完全不同：

| Surface | Query SAE atoms | Latent updates | Candidate positives | Doc 181942 BM25 rank | Doc 181942 SAE rank | BM25 | SAE | latent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old cached-scaleup / M190 | 80 | 111777 | 2/2 | 4 | 1 | 22.373696 | 8.479637 | 17.034219 |
| MTEB / B5 step1500 | 64 | 3026 | 1/2 | 4 | 642 | 22.373460 | 0.000000 | 0.000000 |

BM25 的 raw doc 命中基本一致，说明 corpus/qrels/docid 没有整体错位。差异集中在
B5 surface 的 SAE atom overlap 和 latent posting fanout：相关文档仍在候选内，
但 SAE/latent channel 对它不给分。

### 4. B5 自己在 BEIR 三域 latent-only 也不强

`docs/research-reports/q2-stageb-runtime-noharm-validation-v1/b5_step1500_m311_noharm_policy_sweep.json`
显示，B5 step1500 在自己的 M311 policy sweep 中，最佳 fixed policy 是 `bm25`，
不是 latent：

| Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.355348 | 0.278518 | 0.527394 | 0.433665 |
| BM25 + latent w0.05 | 0.352911 | 0.276397 | 0.524535 | 0.433037 |
| BM25 latent score fusion | 0.157146 | 0.096087 | 0.481213 | 0.147684 |
| latent_bm25 | 0.005114 | 0.001968 | 0.024305 | 0.009479 |

Per-domain `latent_bm25` 也接近失效：

| Dataset | NDCG@10 | MAP@100 | R@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: |
| fiqa | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| nfcorpus | 0.012565 | 0.002711 | 0.029076 | 0.032610 |
| scifact | 0.008139 | 0.005421 | 0.071667 | 0.005048 |

这进一步说明：B5 并不存在“BEIR latent channel 很强但 MTEB 归零”的事实。B5 在
BEIR 三域的 strict latent surface 本来就很弱；old strong baseline 是另一条
M190 surface。

## Root Cause

根因是命名和验收目标混淆：

- `ii42-m310b-cached-scaleup-v1` 是 old M310B-style cached surface 名称，但它的
  checkpoint 是 M190。
- `ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt` 是 Q2/B5 checkpoint，
  它不是 old M310B/M190 SAE checkpoint 的 drop-in replacement。
- MTEB 10 task 的 near-zero SAE/latent 结果是真实的 B5 latent surface 失效，
  但不能用来推断 old M310B/M190 在 MTEB 上也会 near-zero。

因此，原问题里的“理论上不应该存在 BEIR 成功但 MTEB 几乎为 0”是对的；审计后
看到的实际情况是：这个矛盾并没有在同一 checkpoint 上发生。

## 已排除

- 指标不可比：统一 TREC/MTEB scorer 已验证 BM25、Simple C6、M310B surface 可在
  同 qrels 下横比。
- MTEB qrels 或 doc id namespace 整体错位：old FiQA surface 映射到 MTEB qrels
  后仍然强。
- evaluator 天然把 latent 打成 0：Simple C6 在同类 latent/sparse surface 上能
  得到强非零结果。

## 下一步

为了把结论闭环，下一步应该做两个只读 eval，不重启训练：

1. 用 old M190 checkpoint 和原 `q80/d64` profile 跑 MTEB 10 task surface，验证
   old strong SAE channel 在 MTEB task 上的真实迁移能力。
2. 用 B5 step1500 在 BEIR 三域按 old M310B/M190 profile 做一次严格同面复核，
   明确 B5 的失败是 checkpoint 本身、active-k/profile，还是 scorer family 不匹配。

如果目标是继续训练，B5 不应再被当作 old M310B strong SAE 的代表；训练基线应把
old M190/Simple C6 作为正向 control，B5 作为失败对照。
