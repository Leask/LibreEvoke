# Q2 Stage-B Runtime / Noharm Validation Report

更新日期：2026-06-23

## 结论

Step 2 已完成到 **proxy validation** 层：M311 noharm sweep、M313 runtime/cost proxy、
official sparse、TREC、oldpos 都已汇总。结论不是“单 checkpoint 无条件上线”，而是继续保留两个部署 profile：

```text
quality profile:
  q2_stageb_current = B5 step1500

safe/cost profile:
  q2_stageb_safe = B2 step6000

diagnostic:
  q2_stageb_official_diag = B5 step2500
```

B5 step1500 仍是 M311-main quality profile；B2 step6000 仍是 strict fallback /
safe-cost profile。缺少真实 latency p50/p95/p99、serialized index size、真实
candidate docs opened、CN-T0/entity-confusion/broad-topic stress 之前，不应强行
宣布单一 deployment default。

## 执行记录

M311 noharm sweep 已由执行 subagent 在远程完成，没有启动训练。

```text
remote_output=/home/huoju/leask/runs/ii42-q2-stageb-runtime-noharm-validation-v1/m311_noharm_policy_sweep
remote_log=/home/huoju/leask/runs/ii42-q2-stageb-runtime-noharm-validation-v1/m311_noharm_policy_sweep/policy_sweep_20260623.log
tmux=q2_m311_noharm_sweep_20260623
status=ALL_DONE 2026-06-23T14:28:01+00:00
```

本地结果：

```text
docs/research-reports/q2-stageb-runtime-noharm-validation-v1/b5_step1500_m311_noharm_policy_sweep.json
docs/research-reports/q2-stageb-runtime-noharm-validation-v1/b2_step6000_m311_noharm_policy_sweep.json
docs/research-reports/q2-stageb-runtime-noharm-validation-v1/b5_step2500_m311_noharm_policy_sweep.json
```

## Gate A：Runtime / Cost Proxy

M313 只覆盖 proxy，不覆盖真实产品 latency。

| candidate | postings touched | candidate docs opened proxy | top1% live share | DF Gini | crossing atoms | query/doc active_k |
|---|---:|---:|---:|---:|---:|---|
| B5 step1500 | 2341.646 | 2175.657 | 0.226704 | 0.731386 | 51.333 | 64 / 96 |
| B2 step6000 | 2661.554 | 2460.553 | 0.211874 | 0.717373 | 47.333 | 64 / 96 |
| B5 step2500 | 2307.984 | 2145.509 | 0.228163 | 0.732761 | 53.000 | 64 / 96 |

判断：mixed。

B5 step1500 相比 B2 step6000 raw traversal proxy 更低，但 concentration /
crossing 更高。B2 更适合作 strict lower-concentration fallback；B5 不应因 cost
proxy 被直接替换，也不应被宣称为 strict lower-risk profile。

缺失项：

- latency p50/p95/p99
- serialized index size bytes
- true candidate docs opened
- per-query / per-doc active atom distribution

## Gate B：M311 Noharm

口径：`bm25_latent_bm25_score_fusion` 相对 BM25 baseline 的 already-good retention
和 first-positive non-demotion。

| candidate | already_good@10 | already_good@20 | already_good@100 | first_positive top20 | first_positive top100 |
|---|---:|---:|---:|---:|---:|
| B5 step1500 | 814/1394 = 0.583931 | 1188/1815 = 0.654545 | 2391/2983 = 0.801542 | 22/848 = 0.025943 | 25/974 = 0.025667 |
| B2 step6000 | 824/1394 = 0.591105 | 1184/1815 = 0.652342 | 2398/2983 = 0.803889 | 22/848 = 0.025943 | 24/974 = 0.024641 |
| B5 step2500 | 812/1394 = 0.582496 | 1191/1815 = 0.656198 | 2382/2983 = 0.798525 | 22/848 = 0.025943 | 25/974 = 0.025667 |

判断：mixed / not global noharm。

B5 step1500 在 already_good@20 和 first_positive_top100 上不差，但 already_good@10
和 @100 弱于 B2 step6000。三个候选的 first-positive non-demotion pass rate 都很低，
说明当前 latent fusion 不能作为 ungated global BM25 replacement。该结果支持保留
双 profile 和 downstream gate，而不是继续 checkpoint 训练。

## Gate C：Official Sparse

Official sparse macro：

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.161711 | 0.174871 | 0.506024 | 0.104730 |
| B2 step6000 | 0.161438 | 0.176995 | 0.505987 | 0.104592 |
| B5 step2500 | 0.162591 | 0.175809 | 0.506132 | 0.105905 |

B5 step1500 vs B2 step6000 per-domain delta：

| domain | MRR | NDCG | R@100 | MAP |
|---|---:|---:|---:|---:|
| FIQA | +0.002254 | +0.002067 | -0.005221 | +0.001504 |
| NFCorpus | -0.002059 | -0.000839 | +0.002175 | -0.000369 |
| SciFact | +0.007273 | +0.005922 | +0.003333 | +0.008145 |

判断：mixed。

SciFact 和 FIQA top-rank 支持 B5；NFCorpus 是反例域；B5 step2500 是 official/TREC
诊断参考，不替代 B5 step1500 主线。

## Gate D：TREC / Oldpos

TREC qrels gate：B5 step1500 strict fail。

| candidate | qrels | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---|---:|---:|---:|---:|
| B5 step1500 | trec2020_g0 | 0.199995 | 0.140657 | 0.658845 | 0.130712 |
| B2 step6000 | trec2020_g0 | 0.204487 | 0.150976 | 0.660529 | 0.132074 |
| B5 step2500 | trec2020_g0 | 0.203941 | 0.147446 | 0.663861 | 0.133733 |
| B5 step1500 | trec2020_g01 | 0.175868 | 0.118907 | 0.609595 | 0.105138 |
| B2 step6000 | trec2020_g01 | 0.174971 | 0.123868 | 0.600411 | 0.108926 |
| B5 step2500 | trec2020_g01 | 0.181449 | 0.127548 | 0.604580 | 0.107084 |

Oldpos gate：

| candidate | all hit20 | all mrr20 | injected hit20 | injected mrr20 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.882056 | 0.683793 | 0.840625 | 0.539863 |
| B2 step6000 | 0.854114 | 0.634068 | 0.831250 | 0.501306 |
| B5 step2500 | 0.884073 | 0.690122 | 0.838542 | 0.542290 |

判断：TREC 不支持 B5 step1500 作为 TREC-first default；oldpos 支持 B5 family，
但不支持 oldpos positive-only repair。

## Stress Gate

CN-T0 / entity-confusion / broad-topic stress 未跑。

原因：当前 Q2 Stage-B 冻结包中没有可直接复用的正式 stress input/root 或 launcher。
这不是 pass，也不是 fail；它是 final deployment promotion 前的缺口。

## 最终判断

当前应继续保持：

```text
quality profile = B5 step1500
safe/cost profile = B2 step6000
diagnostic = B5 step2500
```

不启动新训练。下一步如果要把 profile 变成产品默认值，需要补真实 runtime gate
和 stress input pack；如果只做研究交付，当前 Step 2 已足够支撑“交付主候选 +
fallback 管理风险”的结论。
