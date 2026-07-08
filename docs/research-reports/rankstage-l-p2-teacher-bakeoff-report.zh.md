# RankStage-L P2 Teacher Bake-off Report

日期：2026-07-03

## 结论

上一版 top100 smoke closure 结论失效。用户指出的异常是成立的：专业 reranker
不应整体弱于当前 B800 RRF baseline。复查发现 Qwen/mxbai 这类 causal reranker 的
scoring prompt 被错误地整体 `max_length=512` 截断，长文档会把 assistant/answer
suffix 截掉，导致 yes/no 或 0/1 logit 取在错误位置。

修复后重新跑 fixed top100 smoke，结果与预期一致：`Qwen3-Reranker-8B-fixedtok`
是当前 winner，并且通过 smoke promotion gate：

```text
winner = Qwen3-Reranker-8B-fixedtok
overall ΔNDCG@20 = +0.060855
bootstrap 95% CI = [+0.035428, +0.088222]
mix_dev_fullold ΔNDCG@20 = +0.070557
qa_heldout ΔNDCG@20 = +0.051835
hit@50/hit@100 no-harm = true
RRF-hit-control lost hit@20/50/100 = 0/0/0
```

因此当前决策不是 closure。top200 q128 expansion 已通过；top200 full validation 已完成，
主指标显著为正，但 full no-harm 不干净：

```text
do_not_start_student_yet = true
top200_q128_expansion = pass
top200_full_validation = ndcg_pass_but_noharm_regression
best_teacher_for_expansion = Qwen3-Reranker-8B-fixedtok
```

`Qwen3-Reranker-4B-fixedtok` 也干净通过 gate，可作为 fallback；`Qwen3-Reranker-0.6B`
和 `mxbai-rerank-large-v2-logit-fixedtok` 也转正，但分数低于 8B/4B，mxbai 另有一个
headroom_21_50 的 lost hit@50=1，需要保留为风险记录。

## 远端环境

所有模型下载、teacher 推理和评估均在 `ssh homeai` 上执行。推理/评估使用 Docker：

```text
image = q1-pplx-embed:st
gpu = --gpus device=0
CUDA_VISIBLE_DEVICES=0
model mount = /data/public/models:/data/public/models
hf cache mount = /data/public/models/huggingface:/data/public/models/huggingface
HF_HOME = /data/public/models/huggingface
HF_HUB_CACHE = /data/public/models/huggingface/hub
```

运行期间只使用 GPU0。fixed rerun 峰值观测：

| model | batch | peak GPU0 memory |
|---|---:|---:|
| mxbai logit fixed | 16 | 13724 MiB |
| Qwen3-Reranker-4B fixed | 4 | 10016 MiB |
| Qwen3-Reranker-8B fixed | 2 | 18538 MiB |

最终检查 GPU0/GPU1 均空闲，且无残留 `rankstage_l_*` tmux session。

## 修复内容

修复文件：

```text
scripts/score_rankstage_l_teacher.py
scripts/rankstage_l_common.py
scripts/audit_rankstage_l_losses.py
```

修复点：

1. causal reranker 改为 prefix/suffix preserving tokenization：只截断中间的
   query/document 内容，保证 assistant suffix 永远在末尾。
2. Qwen yes/no backend 使用 fixed suffix：
   `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`。
3. mxbai logit backend 使用 fixed suffix：
   `<|im_end|>\n<|im_start|>assistant\n`。
4. tie-breaker 从 `(-score, doc_id, index)` 改为 `(-score, original_index)`，分数相同
   时保持 B800 原始顺序，避免 doc_id 字典序重排。
5. 新增 loss-query audit 工具，用于跨 rerank depth 汇总 lost hit@20/50/100 query、
   cohort/source/dataset 分布和 safer-depth tradeoff。

本地语法检查通过：

```text
PYTHONPYCACHEPREFIX=/tmp/ii42_pycache python3 -m py_compile \
  scripts/rankstage_l_common.py \
  scripts/score_rankstage_l_teacher.py \
  scripts/eval_rankstage_l.py \
  scripts/audit_rankstage_l_losses.py
```

远端同步后的 sha256 与本地一致：

```text
score_rankstage_l_teacher.py = e0a89aae62d71f0c0f7389bbb399aba7f1feefdcd5bb5f4d0485107518651085
rankstage_l_common.py = 16162f59bfe78023243c6ce8e58fabc1010450defd90bad36c4c2173e0049ec8
```

## 前置产物

P0 manifest：

```text
/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json
manifest_id = rankstage-l-eval-daa989a56bf74e3a
```

P1 B800 RRF baseline：

```text
/home/huoju/leask/runs/rankstage-l-p1-baseline-eval-v1/b800_rrf_summary.json
```

| surface | queries | NDCG@20 | hit@20 | hit@50 | hit@100 |
|---|---:|---:|---:|---:|---:|
| qa_heldout | 5769 | 0.753100 | 0.892009 | 0.924250 | 0.942104 |
| mix_dev_fullold | 10110 | 0.821679 | 0.931256 | 0.952028 | 0.964095 |
| overall | 15879 | 0.796764 | 0.916997 | 0.941936 | 0.956106 |

注意：teacher smoke 的对照不是单个 SAE checkpoint，而是这个强 B800 RRF baseline。

## Models

模型下载到 `/data/public/models/huggingface/hub`：

| model | snapshot |
|---|---|
| mixedbread-ai/mxbai-rerank-large-v2 | `/data/public/models/huggingface/hub/models--mixedbread-ai--mxbai-rerank-large-v2/snapshots/ca7e1ee484c37c0ddd8d178a9a5c33cec575c5e6` |
| Qwen/Qwen3-Reranker-0.6B | `/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-0.6B/snapshots/e61197ed45024b0ed8a2d74b80b4d909f1255473` |
| Qwen/Qwen3-Reranker-4B | `/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5` |
| Qwen/Qwen3-Reranker-8B | `/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-8B/snapshots/77d193c791ed757ca307ee72715aa132723da912` |

下载 manifest：

```text
/home/huoju/leask/runs/rankstage-l-p2-teacher-bakeoff-v1/model_downloads/download_manifest.json
```

## Smoke 设置

fixed smoke 使用：

```text
split = validation
top_k = 100
max_queries_per_surface = 128
rerank_depth = 100
bootstrap_samples = 1000
```

文本 coverage 对 fixed teacher 一致：

```text
input_queries = 256
scored_queries = 247
surface_counts = {mix_dev_fullold: 119, qa_heldout: 128}
missing_query_text = 2
missing_doc_text_queries = 7
missing_doc_text_total = 54
found_queries = 254 / 256
found_docs = 18635 / 18716
```

缺失主要来自 `stackexchange:dba.stackexchange.com:*`，这 9 个 query 未进入 paired eval。
paired metrics 只覆盖成功打分的 `247` queries。

## Fixed Smoke Metrics

| teacher | overall ΔNDCG@20 | CI95 ΔNDCG@20 | overall Δhit@20 | overall Δhit@50 | overall Δhit@100 | gate |
|---|---:|---|---:|---:|---:|---|
| bge-reranker-v2-m3 | +0.026024 | [-0.001508, +0.053855] | +0.016194 | +0.004049 | +0.000000 | fail: qa negative, CI lower <= 0 |
| Qwen3-Reranker-0.6B-fixedtok | +0.041394 | [+0.014459, +0.071394] | +0.016194 | +0.008097 | +0.000000 | pass, below 8B/4B |
| mxbai-rerank-large-v2-logit-fixedtok | +0.041510 | [+0.013909, +0.071618] | +0.012146 | +0.004049 | +0.000000 | pass with headroom_21_50 caveat |
| Qwen3-Reranker-4B-fixedtok | +0.045450 | [+0.019609, +0.071431] | +0.024291 | +0.008097 | +0.000000 | pass clean |
| Qwen3-Reranker-8B-fixedtok | +0.060855 | [+0.035428, +0.088222] | +0.024291 | +0.008097 | +0.000000 | pass clean, winner |

Surface deltas：

| teacher | mix q | mix ΔNDCG@20 | mix Δhit@50 | mix Δhit@100 | qa q | qa ΔNDCG@20 | qa Δhit@50 | qa Δhit@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bge-reranker-v2-m3 | 119 | +0.067164 | +0.000000 | +0.000000 | 128 | -0.012223 | +0.007812 | +0.000000 |
| Qwen3-Reranker-0.6B-fixedtok | 119 | +0.066978 | +0.000000 | +0.000000 | 128 | +0.017610 | +0.015625 | +0.000000 |
| mxbai-rerank-large-v2-logit-fixedtok | 119 | +0.065218 | +0.000000 | +0.000000 | 128 | +0.019469 | +0.007812 | +0.000000 |
| Qwen3-Reranker-4B-fixedtok | 119 | +0.045216 | +0.000000 | +0.000000 | 128 | +0.045667 | +0.015625 | +0.000000 |
| Qwen3-Reranker-8B-fixedtok | 119 | +0.070557 | +0.000000 | +0.000000 | 128 | +0.051835 | +0.015625 | +0.000000 |

RRF-hit-control deltas：

| teacher | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20 | lost hit@50 | lost hit@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bge-reranker-v2-m3 | 226 | +0.018239 | -0.004425 | +0.000000 | +0.000000 | 1 | 0 | 0 |
| Qwen3-Reranker-0.6B-fixedtok | 226 | +0.036350 | -0.004425 | +0.000000 | +0.000000 | 1 | 0 | 0 |
| mxbai-rerank-large-v2-logit-fixedtok | 226 | +0.035470 | -0.008850 | +0.000000 | +0.000000 | 2 | 0 | 0 |
| Qwen3-Reranker-4B-fixedtok | 226 | +0.038411 | +0.000000 | +0.000000 | +0.000000 | 0 | 0 | 0 |
| Qwen3-Reranker-8B-fixedtok | 226 | +0.052891 | +0.000000 | +0.000000 | +0.000000 | 0 | 0 | 0 |

Boundary 51-100 no-harm：

| teacher | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@50 | lost hit@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-Reranker-4B-fixedtok | 2 | +0.381325 | +1.000000 | +1.000000 | +0.000000 | 0 | 0 |
| Qwen3-Reranker-8B-fixedtok | 2 | +0.650515 | +1.000000 | +1.000000 | +0.000000 | 0 | 0 |

## Top200 Q128 Expansion

`Qwen3-Reranker-8B-fixedtok` 已完成 top200 q128 validation expansion。

```text
split = validation
top_k = 200
max_queries_per_surface = 128
rerank_depth = 200
query_count = 244
```

相对同一批已评估 query 的 B800 RRF baseline：

| metric | baseline | top200 candidate | delta |
|---|---:|---:|---:|
| NDCG@20 | 0.768076 | 0.841368 | +0.073292 |
| NDCG@10 | 0.756340 | 0.834225 | +0.077885 |
| NDCG@100 | 0.779192 | 0.848371 | +0.069179 |
| MRR@20 | 0.753492 | 0.829417 | +0.075925 |
| hit@20 | 0.913934 | 0.954918 | +0.040984 |
| hit@50 | 0.934426 | 0.959016 | +0.024590 |
| hit@100 | 0.942623 | 0.971311 | +0.028689 |

Bootstrap：

```text
ΔNDCG@20 CI95 = [+0.043295, +0.103001]
Δhit@50 CI95 = [+0.004098, +0.049180]
```

Surface deltas：

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 116 | +0.077418 | +0.025862 | +0.008621 | +0.008621 |
| qa_heldout | 128 | +0.069553 | +0.054688 | +0.039062 | +0.046875 |

No-harm：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20 | lost hit@50 | lost hit@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 223 | +0.051811 | +0.000000 | +0.000000 | +0.000000 | 0 | 0 | 0 |
| boundary_51_100 | 2 | +0.644532 | +1.000000 | +1.000000 | +0.000000 | 0 | 0 | 0 |
| headroom_21_50 | 5 | +0.354005 | +0.800000 | -0.200000 | +0.000000 | 0 | 1 | 0 |

主 gate 继续通过：overall/surface NDCG 为正、bootstrap lower CI 大于 0、overall
hit@50/100 为正、RRF-hit-control 和 boundary no-harm。`headroom_21_50 lost_hit@50=1`
作为风险记录，不阻断 full validation。

## Top200 Full Validation

`Qwen3-Reranker-8B-fixedtok` 已完成 top200 full validation。

```text
split = validation
top_k = 200
max_queries_per_surface = 0
rerank_depth = 200
query_count = 1560
missing_score_rows = 63
```

相对同一批已评估 query 的 B800 RRF baseline：

| metric | baseline | top200 candidate | delta |
|---|---:|---:|---:|
| NDCG@20 | 0.791488 | 0.854704 | +0.063216 |
| NDCG@10 | 0.782428 | 0.849303 | +0.066875 |
| NDCG@100 | 0.802617 | 0.860015 | +0.057398 |
| MRR@20 | 0.777436 | 0.838689 | +0.061253 |
| hit@20 | 0.912821 | 0.955769 | +0.042949 |
| hit@50 | 0.940385 | 0.963462 | +0.023077 |
| hit@100 | 0.953846 | 0.969231 | +0.015385 |

Bootstrap：

```text
ΔNDCG@20 CI95 = [+0.052040, +0.075262]
Δhit@50 CI95 = [+0.014103, +0.032692]
Δhit@100 CI95 = [+0.008974, +0.021795]
```

Surface deltas：

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 968 | +0.059890 | +0.041322 | +0.020661 | +0.011364 |
| qa_heldout | 592 | +0.068656 | +0.045608 | +0.027027 | +0.021959 |

No-harm audit：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20 | lost hit@50 | lost hit@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 1424 | +0.039536 | -0.005618 | -0.002107 | +0.000000 | 8 | 3 | 0 |
| boundary_51_100 | 21 | +0.408800 | +0.761905 | +0.952381 | +0.000000 | 0 | 0 | 0 |
| headroom_101_800 | 47 | +0.234808 | +0.425532 | +0.468085 | +0.531915 | 0 | 0 | 0 |
| headroom_21_50 | 43 | +0.527836 | +0.906977 | -0.069767 | -0.023256 | 0 | 3 | 1 |

结论：full validation 证明 teacher upper bound 的 NDCG 收益很强，并且 overall 与两个
surface 的 hit@20/50/100 均上升；但严格 no-harm 不能视为干净通过，因为
`rrf_hit_control` 有 `lost_hit@20=8`、`lost_hit@50=3`，`headroom_21_50` 有
`lost_hit@50=3`、`lost_hit@100=1`。因此 full 结果不能直接放行 student；下一步应先做
loss-query audit 或 query-gated/safer-depth 分析。

## Safer-Depth Loss Audit

在不重新跑 teacher 推理的前提下，复用 `Qwen3-Reranker-8B-fixedtok` top200 score，
分别用 `rerank_depth=200/100/50` 重新评估 full validation。该步骤为 CPU-only
Docker 评估和审计，未使用 GPU。

审计产物：

```text
/home/huoju/leask/runs/rankstage-l-p2-teacher-bakeoff-v1/loss_audit_Qwen3-Reranker-8B-fixedtok_depths/
Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depths_summary.json
Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depths_lost_queries.csv
Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depths_report.md
```

独立 subagent 也用远端系统 `python3` 做了只读复核，输出：

```text
/home/huoju/leask/runs/rankstage-l-p2-teacher-bakeoff-v1/loss_query_audit_rankstage_l_qwen8_fixed_top200_validation_20260703T170014Z/
```

两份审计的 lost-query 计数和分布一致。CSV merge key 为 `surface, query_id`；
分布列为 `dataset, surface, source_family, baseline_cohort`；lost hit 判定为
baseline `hit@K=1` 且 candidate `hit@K=0`。三种 depth 都覆盖同一批 `1560` 个
evaluated validation query。

Depth tradeoff：

| depth | queries | ΔNDCG@20 | CI95 ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20 | lost hit@50 | lost hit@100 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 200 | 1560 | +0.063216 | [+0.052040, +0.075262] | +0.042949 | +0.023077 | +0.015385 | 8 | 6 | 1 |
| 100 | 1560 | +0.057305 | [+0.046657, +0.069021] | +0.031410 | +0.012821 | +0.000000 | 6 | 1 | 0 |
| 50 | 1560 | +0.051454 | [+0.041277, +0.062564] | +0.021795 | +0.000000 | +0.000000 | 4 | 0 | 0 |

Cohort no-harm：

| depth | cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20 | lost hit@50 | lost hit@100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | rrf_hit_control | 1424 | +0.039536 | -0.005618 | -0.002107 | +0.000000 | 8 | 3 | 0 |
| 200 | headroom_21_50 | 43 | +0.527836 | +0.906977 | -0.069767 | -0.023256 | 0 | 3 | 1 |
| 200 | boundary_51_100 | 21 | +0.408800 | +0.761905 | +0.952381 | +0.000000 | 0 | 0 | 0 |
| 200 | headroom_101_800 | 47 | +0.234808 | +0.425532 | +0.468085 | +0.531915 | 0 | 0 | 0 |
| 100 | rrf_hit_control | 1424 | +0.040348 | -0.004213 | +0.000000 | +0.000000 | 6 | 0 | 0 |
| 100 | headroom_21_50 | 43 | +0.530171 | +0.883721 | -0.023256 | +0.000000 | 0 | 1 | 0 |
| 100 | boundary_51_100 | 21 | +0.435400 | +0.809524 | +1.000000 | +0.000000 | 0 | 0 | 0 |
| 100 | headroom_101_800 | 47 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 | 0 | 0 |
| 50 | rrf_hit_control | 1424 | +0.040699 | -0.002809 | +0.000000 | +0.000000 | 4 | 0 | 0 |
| 50 | headroom_21_50 | 43 | +0.518931 | +0.883721 | +0.000000 | +0.000000 | 0 | 0 | 0 |
| 50 | boundary_51_100 | 21 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 | 0 | 0 |
| 50 | headroom_101_800 | 47 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 | 0 | 0 |

Lost-query 分布：

| depth | metric | lost | surface split | dataset split | cohort split |
|---|---|---:|---|---|---|
| 200 | hit@20 | 8 | mix=3, qa=5 | climate-fever=2, cqadupstack=2, quora=2, fiqa=1, hotpotqa=1 | rrf_hit_control=8 |
| 200 | hit@50 | 6 | mix=2, qa=4 | cqadupstack=1, fiqa=1, hotpotqa=1, nfcorpus=1, quora=1, scidocs=1 | rrf_hit_control=3, headroom_21_50=3 |
| 200 | hit@100 | 1 | mix=1 | fiqa=1 | headroom_21_50=1 |
| 100 | hit@20 | 6 | mix=2, qa=4 | climate-fever=2, cqadupstack=1, fiqa=1, hotpotqa=1, quora=1 | rrf_hit_control=6 |
| 100 | hit@50 | 1 | mix=1 | fiqa=1 | headroom_21_50=1 |
| 100 | hit@100 | 0 | none | none | none |
| 50 | hit@20 | 4 | mix=2, qa=2 | cqadupstack=1, fiqa=1, hotpotqa=1, quora=1 | rrf_hit_control=4 |
| 50 | hit@50 | 0 | none | none | none |
| 50 | hit@100 | 0 | none | none | none |

Depth 50 的 4 个剩余 hit@20 regression：

```text
beir15:fiqa:q:7703                       baseline rank 3  -> candidate rank 22
beir15:quora:q:525139                    baseline rank 1  -> candidate rank 31
beir15:cqadupstack:q:mathematica_28056   baseline rank 13 -> candidate rank 27
beir15:hotpotqa:q:5ae1e6d95542997283cd22c3 baseline rank 2 -> candidate rank 27
```

解释：depth 200 的 NDCG 和 overall hit 收益最高，但会把一部分原本已命中的
RRF-control query 推出 hit@20/50，并且让 `headroom_21_50` 出现 hit@50/100 loss。
depth 100 移除了 hit@100 loss，且 RRF-control hit@50 loss 清零，但仍有 1 个
headroom hit@50 loss。depth 50 是当前最安全的 ungated rerank depth：hit@50/100
loss 清零，NDCG@20 仍显著为正；代价是放弃 `boundary_51_100` 和 `headroom_101_800`
的深层召回恢复，overall hit@50/100 不再提升，并仍有 4 个 hit@20 regression。

因此本轮 loss audit 后的 go/no-go 是：

```text
teacher_bakeoff_status = complete_with_noharm_caveat
do_not_start_student_yet = true
best_upper_bound_teacher = Qwen3-Reranker-8B-fixedtok
best_ungated_depth_for_ndcg = 200
safest_ungated_depth_candidate = 50
next_required_step = hit@20-loss mitigation or query-gated cascade design before slate/student
```

## Superseded Runs

这些旧结果仅作为 bug 证据保留，不再用于决策：

| run | old status | reason |
|---|---|---|
| Qwen3-Reranker-0.6B old | overall ΔNDCG@20 = -0.009859 | causal suffix 可能被截断 |
| Qwen3-Reranker-4B old | overall ΔNDCG@20 = -0.006558 | causal suffix 可能被截断 |
| Qwen3-Reranker-8B old | overall ΔNDCG@20 = -0.016168 | causal suffix 可能被截断 |
| mxbai-rerank-large-v2-logit old | overall ΔNDCG@20 = +0.024564 | mxbai suffix 未保留，结果偏低 |
| mxbai-rerank-large-v2 ST wrapper diagnostic | overall ΔNDCG@20 = -0.251221 | 当前容器 wrapper score compressed，非正式 backend |

## mxbai Backend Note

`mxbai-rerank-large-v2` 的 snapshot 包含 SentenceTransformers `LogitScore` 模块，
但底层 `config.json` 是 `Qwen2ForCausalLM`。直接使用当前容器内
`sentence_transformers.CrossEncoder.predict` 会得到明显错误的 compressed score。

正式 mxbai fixed 结果使用模型自带 `1_LogitScore/config.json`：

```text
true_token_id = 16
false_token_id = 15
backend = mxbai_logit_score
score = log P(1) over {0, 1}
truncation = causal prompt middle truncation max_length=512; suffix preserved
```

## Commands And Logs

长任务均使用 detached tmux。每个 tmux 命令记录在同名 `.command.txt`。

| task | session | pane PID | log |
|---|---|---:|---|
| model download | `rankstage_l_teacher_download_v1` | 409524 | `/home/huoju/leask/logs/rankstage_l_teacher_download_v1.log` |
| BGE top100 q128 | `rankstage_l_bge_t100_q128` | 403683 | `/home/huoju/leask/logs/rankstage_l_bge_t100_q128.log` |
| Qwen0.6B old top100 q128 | `rankstage_l_qwen06_t100_q128` | 410551 | `/home/huoju/leask/logs/rankstage_l_qwen06_t100_q128.log` |
| mxbai ST diagnostic | `rankstage_l_mxbai_t100_q128` | 412168 | `/home/huoju/leask/logs/rankstage_l_mxbai_t100_q128.log` |
| mxbai old logit top100 q128 | `rankstage_l_mxbai_logit_t100_q128` | 414049 | `/home/huoju/leask/logs/rankstage_l_mxbai_logit_t100_q128.log` |
| Qwen4B old top100 q128 | `rankstage_l_qwen4_t100_q128` | 415292 | `/home/huoju/leask/logs/rankstage_l_qwen4_t100_q128.log` |
| Qwen8B old top100 q128 | `rankstage_l_qwen8_t100_q128` | 417450 | `/home/huoju/leask/logs/rankstage_l_qwen8_t100_q128.log` |
| Qwen0.6B fixed top100 q128 | `rankstage_l_qwen06_fixedtok_t100_q128` | 419951 | `/home/huoju/leask/logs/rankstage_l_qwen06_fixedtok_t100_q128.log` |
| mxbai fixed logit top100 q128 | `rankstage_l_mxbai_logit_fixedtok_t100_q128` | 420949 | `/home/huoju/leask/logs/rankstage_l_mxbai_logit_fixedtok_t100_q128.log` |
| Qwen4B fixed top100 q128 | `rankstage_l_qwen4_fixedtok_t100_q128` | 422398 | `/home/huoju/leask/logs/rankstage_l_qwen4_fixedtok_t100_q128.log` |
| Qwen8B fixed top100 q128 | `rankstage_l_qwen8_fixedtok_t100_q128` | 423914 | `/home/huoju/leask/logs/rankstage_l_qwen8_fixedtok_t100_q128.log` |
| Qwen8B fixed top200 q128 | `rankstage_l_qwen8_fixedtok_t200_q128` | 426000 | `/home/huoju/leask/logs/rankstage_l_qwen8_fixedtok_t200_q128.log` |
| Qwen8B fixed top200 full validation | `rankstage_l_qwen8_fixedtok_t200_qall` | 461694 | `/home/huoju/leask/logs/rankstage_l_qwen8_fixedtok_t200_qall.log` |

Fixed score/eval 输出目录：

```text
/home/huoju/leask/runs/rankstage-l-p2-teacher-bakeoff-v1/
```

正式 fixed eval summary：

```text
eval_Qwen3-Reranker-0.6B-fixedtok_top100_validation_q128/Qwen3-Reranker-0.6B-fixedtok_top100_validation_q128_smoke_summary.json
eval_mxbai-rerank-large-v2-logit-fixedtok_top100_validation_q128/mxbai-rerank-large-v2-logit-fixedtok_top100_validation_q128_smoke_summary.json
eval_Qwen3-Reranker-4B-fixedtok_top100_validation_q128/Qwen3-Reranker-4B-fixedtok_top100_validation_q128_smoke_summary.json
eval_Qwen3-Reranker-8B-fixedtok_top100_validation_q128/Qwen3-Reranker-8B-fixedtok_top100_validation_q128_smoke_summary.json
eval_Qwen3-Reranker-8B-fixedtok_top200_validation_q128/Qwen3-Reranker-8B-fixedtok_top200_validation_q128_smoke_summary.json
eval_Qwen3-Reranker-8B-fixedtok_top200_validation_qall/Qwen3-Reranker-8B-fixedtok_top200_validation_qall_smoke_summary.json
eval_Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depth100/Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depth100_summary.json
eval_Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depth50/Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depth50_summary.json
loss_audit_Qwen3-Reranker-8B-fixedtok_depths/Qwen3-Reranker-8B-fixedtok_top200_validation_qall_depths_summary.json
```

CPU-only loss audit log：

```text
/home/huoju/leask/logs/rankstage_l_loss_audit_qwen8_depths.log
```

## Next Decision

Step 3 teacher bake-off 已完成，旧的 teacher-upper-bound closure 不成立。best teacher
upper bound 明确是 `Qwen3-Reranker-8B-fixedtok`，且 top100 smoke、top200 q128 expansion、
top200 full validation 都证明 NDCG 收益显著为正。

但 full no-harm 仍未完全干净：depth200 不能作为 ungated 默认放行；depth50 是当前最安全
的 ungated depth candidate，但仍有 4 个 RRF-hit-control query 的 hit@20 regression。

因此下一步仍不启动 student 训练。进入 Step 4 slate dataset 前，应先做二选一：

1. 设计 query gate / fallback policy：对低置信 query 或 high-risk family 保留 B800 原始
   排序，目标是保住 depth50 的 NDCG 收益并消除 4 个 hit@20 loss。
2. 做 targeted loss-query mitigation：围绕 `fiqa:7703`、`quora:525139`、
   `cqadupstack:mathematica_28056`、`hotpotqa:5ae1e6d95542997283cd22c3` 检查 teacher
   prompt、doc truncation、judged-positive ambiguity 和 score margin。

只有 hit@20 no-harm 风险被解释并受控后，才进入 Step 4 slate dataset 和后续 student。
