# Q2 Stage-B B5 step1500 Noharm / Cost Gate

更新日期：2026-06-23

## 结论

B5 step1500 通过当前 Stage-B 的 **M311 macro promotion gate**，但不应表述为
通过所有 strict noharm / qrels / cost gate。

当前推荐保持：

```text
C_main = B5 step1500
C_safe = B2 step6000
C_official_diag = B5 step2500
```

其中 B5 step1500 是 M311 主质量候选；B2 step6000 是 lower-concentration /
strict fallback；B5 step2500 是 official/TREC/oldpos diagnostic。B13 仍不启动。

## Gate 定义

本 gate 不使用 raw BM25 作为直接 noharm baseline。原因是当前 SAE fusion 与 raw
BM25 在评估语义上不是同一个 deployment baseline；在 SciFact 等域，raw BM25
本身远高于所有当前 SAE fusion，直接用它会把所有 Stage-B candidate 都判为
失败，无法区分 checkpoint 之间的 promotion 风险。

本轮 noharm/cost 判断使用冻结候选之间的同面比较：

```text
main candidate:
  B5 step1500

fallback baseline:
  B2 step6000

official diagnostic reference:
  B5 step2500
```

## M311 Gate

scorer：`bm25_latent_bm25_score_fusion`

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.165708 | 0.180414 | 0.504613 | 0.109107 |
| B2 step6000 | 0.163219 | 0.178031 | 0.504517 | 0.106013 |
| B5 step2500 | 0.163996 | 0.178514 | 0.503339 | 0.108185 |

判定：**PASS for macro promotion**。

B5 step1500 对 B2 step6000 的 macro delta：

```text
MRR@20   +0.002489
NDCG@10  +0.002383
R@100    +0.000096
MAP@100  +0.003093
```

但它不是 strict per-domain all-metric noharm：

| domain | MRR delta vs B2 | NDCG delta vs B2 | R@100 delta vs B2 | MAP delta vs B2 |
|---|---:|---:|---:|---:|
| fiqa | +0.002254 | +0.002067 | -0.005221 | +0.001504 |
| nfcorpus | -0.002059 | -0.000839 | +0.002175 | -0.000369 |
| scifact | +0.007273 | +0.005922 | +0.003333 | +0.008145 |

解释：B5 step1500 的收益主要来自 SciFact 和 FIQA top-rank，NFCorpus 小幅回退，
FIQA Recall 有轻微回退。因此它适合作 main quality candidate，不适合作
strict per-domain noharm fallback。

## Official Sparse Gate

scorer：`macro_bm25_sae_policy_sparse_bm25`

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.161711 | 0.174871 | 0.506024 | 0.104730 |
| B2 step6000 | 0.161438 | 0.176995 | 0.505987 | 0.104592 |
| B5 step2500 | 0.162591 | 0.175809 | 0.506132 | 0.105905 |

判定：**MIXED**。

B5 step1500 相对 B2 step6000：

```text
MRR@20   +0.000273
NDCG@10  -0.002123
R@100    +0.000036
MAP@100  +0.000137
```

B5 step2500 在 official sparse MRR/MAP/Recall 上更好，因此保留为
official-oriented diagnostic。B5 step1500 不能宣称通过 official strict
noharm。

## TREC Qrels Gate

配置：BM25 weight `0.75`

| candidate | root | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---|---:|---:|---:|---:|
| B5 step1500 | trec2020_g0 | 0.199995 | 0.140657 | 0.658845 | 0.130712 |
| B2 step6000 | trec2020_g0 | 0.204487 | 0.150976 | 0.660529 | 0.132074 |
| B5 step2500 | trec2020_g0 | 0.203941 | 0.147446 | 0.663861 | 0.133733 |
| B5 step1500 | trec2020_g01 | 0.175868 | 0.118907 | 0.609595 | 0.105138 |
| B2 step6000 | trec2020_g01 | 0.174971 | 0.123868 | 0.600411 | 0.108926 |
| B5 step2500 | trec2020_g01 | 0.181449 | 0.127548 | 0.604580 | 0.107084 |

判定：**FAIL for strict TREC qrels gate**。

B5 step1500 在 TREC g0 四项均弱于 B2 step6000 和 B5 step2500；在 g01 只有
MRR/R@100 的部分点可取，NDCG/MAP 弱。若 deployment gate 以 TREC qrels 为
主，应优先参考 B5 step2500 或 B2 step6000，而不是直接使用 B5 step1500。

## Oldpos Gate

| candidate | all hit20 | all mrr20 | injected hit20 | injected mrr20 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.882056 | 0.683793 | 0.840625 | 0.539863 |
| B2 step6000 | 0.854114 | 0.634068 | 0.831250 | 0.501306 |
| B5 step2500 | 0.884073 | 0.690122 | 0.838542 | 0.542290 |

判定：**PASS vs B2, MIXED vs B5 step2500**。

B5 step1500 明显强于 B2 step6000；B5 step2500 的 oldpos-all 和 injected MRR
更高，但 B5 step1500 的 injected hit20 略高。因此 oldpos 支持 B5 family，
不支持回退到 B2；但也不单独支持用 B5 step2500 替代主推。

## Cost / Geometry Gate

M313 macro：

| candidate | top1% live share | DF Gini | q high-DF mass | postings | accepted | crossing |
|---|---:|---:|---:|---:|---:|---:|
| B5 step1500 | 0.226704 | 0.731386 | 0.000477 | 2341.6 | 2175.7 | 51.3 |
| B2 step6000 | 0.211874 | 0.717373 | 0.000460 | 2661.6 | 2460.6 | 47.3 |
| B5 step2500 | 0.228163 | 0.732761 | 0.000472 | 2308.0 | 2145.5 | 53.0 |

判定：**MIXED**。

B5 step1500 相对 B2 step6000：

```text
postings touched      lower by ~320/query
accepted docs         lower by ~285/query
top1% postings share  higher by ~0.0148
DF Gini               higher by ~0.0140
crossing atoms        higher by ~4.0
```

解释：B5 step1500 的 raw traversal proxy 低于 B2 step6000，但 concentration /
crossing 更重。因此 B2 step6000 是 lower-concentration fallback，不是简单的
lower-cost fallback。

B5 step1500 相对 B5 step2500：

```text
concentration/crossing slightly safer;
raw postings/accepted docs slightly higher.
```

因此 B5 step2500 不应因 cost proxy 替代 B5 step1500。

## High-DF Gate

B10/B11/B12 causal audit 已完成：

```text
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b10_b12_highdf_causal_audit_v1.log
```

关键结论：

```text
B5 step1500 H4 fixed mask:
  delta_mrr20 = 0.000000
  delta_map100 = 0.000000

B5 step1500 dynamic df>0.12 final_all:
  delta_mrr20 = +0.000303
  delta_map100 = +0.000290
  delta_recall100 ~= -0.001931

B11 candidate_gen_nonhead_rerank_full:
  no macro delta vs full/full
```

判定：**PASS for no-B13**。

high-DF 当前不是足够明确的 failure cause，不启动 B13/B14。

## Final Gate Decision

| gate | decision | note |
|---|---|---|
| M311 macro promotion | PASS | B5 step1500 主推成立 |
| strict per-domain M311 noharm | MIXED | NFCorpus top-rank 与 FIQA Recall 有轻微回退 |
| official sparse strict gate | MIXED | step2500/B2 在部分指标更适合 |
| TREC qrels strict gate | FAIL | 不以 B5 step1500 作为 TREC-first candidate |
| oldpos | PASS vs B2, MIXED vs step2500 | B5 family 明显优于 B2 |
| cost/geometry | MIXED | raw traversal lower than B2, concentration higher than B2 |
| high-DF causal | PASS | 不启动 B13 |

最终状态：

```text
B5 step1500:
  promote as current M311-main Stage-B candidate.

B2 step6000:
  keep as lower-concentration / strict fallback.

B5 step2500:
  keep as official/TREC/oldpos diagnostic.

B13:
  do not start.
```

## Source Artifacts

```text
M311:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m311-checkpoint-sweep-v1
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1

official sparse:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-official-sparse-checkpoint-sweep-v1
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1

TREC:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-trec-qrels-gate-v1
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-trec-qrels-gate-v1

oldpos:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-oldpos-bucket-eval-v1
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1

M313 geometry/cost:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m313-geometry-audit-v1
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m313-geometry-audit-v1

high-DF:
  /home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1
```
