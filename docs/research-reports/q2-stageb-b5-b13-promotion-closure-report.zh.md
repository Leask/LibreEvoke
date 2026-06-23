# Q2 Stage-B B5/B13 Promotion Closure Report

更新日期：2026-06-23

## 结论

当前 Stage-B 不启动 B13。B10/B11/B12 high-DF causal audit 没有证明 high-DF
是 B5 step1500 的主要质量或成本根因；H4 fixed mask 在 B5 step1500 上对
`bm25_m310_semantic_score_fusion` 的宏观质量影响为 0，dynamic DF mask 也只
带来极小的 MRR/MAP 正向扰动并伴随 Recall 下降。现阶段继续训练一个
DF-aware checkpoint 的信息收益不够。

推荐冻结三候选：

| role | checkpoint | decision |
|---|---|---|
| `C_main` | B5 step1500 | 当前主推，M311 macro MRR/MAP 最好 |
| `C_safe` | B2 step6000 | lower-concentration/crossing fallback，不作为默认主推 |
| `C_official_diag` | B5 step2500 | official/TREC/oldpos 诊断点，不作为默认主推 |

B5 step1500 checkpoint：

```text
/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt
```

## Promotion Pack

### M311 Full-Corpus Macro

scorer：`bm25_latent_bm25_score_fusion`

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.165708 | 0.180414 | 0.504613 | 0.109107 |
| B2 step6000 | 0.163219 | 0.178031 | 0.504517 | 0.106013 |
| B5 step2500 | 0.163996 | 0.178514 | 0.503339 | 0.108185 |

判断：B5 step1500 是主推候选。它不是所有 gate 都最高，但在当前最关键的
M311 full-corpus MRR/MAP 上领先。

### Official Sparse Macro

scorer：`macro_bm25_sae_policy_sparse_bm25`

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.161711 | 0.174871 | 0.506024 | 0.104730 |
| B2 step6000 | 0.161438 | 0.176995 | 0.505987 | 0.104592 |
| B5 step2500 | 0.162591 | 0.175809 | 0.506132 | 0.105905 |

判断：B5 step2500 在 official sparse 的 MRR/MAP/Recall 上最好，B2 step6000
在 NDCG 上最好。因此 B5 step2500 保留为 official-oriented diagnostic，但
M311 弱于 step1500，不能替代主推。

### TREC Qrels Gate

配置：BM25 weight `0.75`

| candidate | qrels | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---|---:|---:|---:|---:|
| B5 step1500 | trec2020_g0 | 0.199995 | 0.140657 | 0.658845 | 0.130712 |
| B5 step1500 | trec2020_g01 | 0.175868 | 0.118907 | 0.609595 | 0.105138 |
| B2 step6000 | trec2020_g0 | 0.204487 | 0.150976 | 0.660529 | 0.132074 |
| B2 step6000 | trec2020_g01 | 0.174971 | 0.123868 | 0.600411 | 0.108926 |
| B5 step2500 | trec2020_g0 | 0.203941 | 0.147446 | 0.663861 | 0.133733 |
| B5 step2500 | trec2020_g01 | 0.181449 | 0.127548 | 0.604580 | 0.107084 |

判断：TREC 不是 B5 step1500 的优势面。B5 step2500 更适合作为后续 official
repair 的参照，不应直接推翻 M311 主线选择。

### Oldpos Bucket

| candidate | all hit20 | all mrr20 | injected hit20 | injected mrr20 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.882056 | 0.683793 | 0.840625 | 0.539863 |
| B2 step6000 | 0.854114 | 0.634068 | 0.831250 | 0.501306 |
| B5 step2500 | 0.884073 | 0.690122 | 0.838542 | 0.542290 |

判断：B5 family 明显优于 B2。B5 step2500 oldpos-all 最强，但 injected hit20
略低于 B5 step1500。oldpos 不支持回退到 B2。

### Geometry / Cost Proxy

M313 macro：

| candidate | top1% share | DF Gini | q high-DF mass | latent R100 | latent R1000 | postings | accepted | crossing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B5 step1500 | 0.231856 | 0.731386 | 0.000477 | 0.033581 | 0.185567 | 2341.6 | 2175.7 | 51.3 |
| B2 step6000 | 0.216499 | 0.717373 | 0.000460 | 0.029786 | 0.178696 | 2661.6 | 2460.6 | 47.3 |
| B5 step2500 | 0.233336 | 0.732761 | 0.000472 | 0.033862 | 0.187318 | 2308.0 | 2145.5 | 53.0 |

判断：B2 step6000 的 top1% share、Gini、crossing 更保守，但 raw postings 和
accepted docs 更高。它是 lower-concentration fallback，不应被简单称为
lower-cost fallback。B5 step2500 concentration 最高，支持只作 diagnostic。

## High-DF Causal Audit

产物：

```text
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b10_b12_highdf_causal_audit_v1.log
json=/home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1/q2_highdf_causal_audit.json
md=/home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1/q2_highdf_causal_audit.md
```

完成状态：

```text
status=completed
finished_at=2026-06-23T06:05:33+00:00
elapsed_seconds=5854
rows=507
macro_rows=169
```

关键结果：

| audit | candidate | result |
|---|---|---|
| B10 fixed H4 mask | B5 step1500 | `delta_mrr20=0.000000`, `delta_map100=0.000000` |
| B10 dynamic `df>0.12` final-all | B5 step1500 | `delta_mrr20=+0.000303`, `delta_map100=+0.000290`, Recall 下降约 `-0.001931` |
| B11 candidate-gen nonhead / rerank full | B5 step1500 | 与 full/full 相同 |
| B11 rerank nonhead | B5 step1500 | 仅 `delta_mrr20=-0.000006`, `delta_map100=+0.000002` |

解释：

- 当前 H4 head atoms 不是 B5 step1500 的显性质量风险。
- dynamic DF mask 有轻微 top-rank 收益，但牺牲 Recall，幅度不足以支撑训练期
  B13。
- candidate-generation nonhead / rerank-full 无差异，说明当前 high-DF head
  atoms 也不是主要 candidate-generation 风险。
- B8/B9 的负结果仍成立：score-side IDF weighting 和弱 soft proxy 不足以证明
  train-time DF control 有价值。

## Decision

1. Promote B5 step1500 as current Stage-B main candidate.
2. Keep B2 step6000 as strict fallback for lower concentration/crossing risk.
3. Keep B5 step2500 as official/TREC/oldpos diagnostic, not default.
4. Do not start B13 now.
5. Do not do oldpos positive-only injection as a repair path.
6. SciFact/top-rank repair should only start after a narrow top-rank gap audit, not from
   high-DF assumptions.

## Next Work

Immediate next step is downstream validation around B5 step1500, not another training
run:

```text
1. Freeze checkpoint aliases / manifest for C_main, C_safe, C_official_diag.
2. Run or assemble a final noharm/cost gate for the intended runtime path.
3. If runtime path needs policy work, test index/runtime head policy on B5 step1500
   without retraining.
4. Only if a later gate shows a concrete high-DF failure, reopen B13 with hard-DF-aligned
   TopK selection bias.
```

## Source Artifacts

```text
M311 B5:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m311-checkpoint-sweep-v1
M311 B2:
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1

official sparse B5:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-official-sparse-checkpoint-sweep-v1
official sparse B2:
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1

TREC B5:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-trec-qrels-gate-v1
TREC B2:
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-trec-qrels-gate-v1

oldpos B5:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-oldpos-bucket-eval-v1
oldpos B2:
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1

M313 B5:
  /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m313-geometry-audit-v1
M313 B2:
  /home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m313-geometry-audit-v1

high-DF audit:
  /home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1
```
