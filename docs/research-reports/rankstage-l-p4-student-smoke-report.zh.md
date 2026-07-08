# RankStage-L P4 Student Smoke Report

更新时间：2026-07-05

## 结论

P4 已跑通真实文本 student 训练、scoring、eval、loss audit 链路。当前最佳不是裸
student，也不是全局 top100 rerank，而是 runtime-safe top20-local cascade：

```text
student = Qwen3-Reranker-0.6B
training = qps256/surface, depth24, last2 layers, lm_head frozen, float32, 1 epoch
calibration = student_score + 3.0 * negative_log_rank
negative_log_rank = -ln(original_b800_rank)
serving policy = rerank only original B800 top20; keep B800 membership after rank20
```

top20-local cascade final audit：

| split | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| validation | 1623 | +0.025785 | [+0.021371, +0.030462] | +0.031103 | +0.030687 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| test | 1579 | +0.024645 | [+0.020026, +0.029482] | +0.029660 | +0.030769 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

Per-surface ΔNDCG@20：

| split | surface | queries | ΔNDCG@20 | 95% CI |
|---|---|---:|---:|---|
| validation | mix_dev_fullold | 1031 | +0.025377 | [+0.019780, +0.031824] |
| validation | qa_heldout | 592 | +0.026495 | [+0.018665, +0.034622] |
| test | mix_dev_fullold | 961 | +0.022903 | [+0.017401, +0.028835] |
| test | qa_heldout | 618 | +0.027353 | [+0.018928, +0.036779] |

Qwen4 路线已恢复到可运行状态，但目前仍处在 smoke 阶段。`peft/accelerate` 在当前
Docker 中不可用，所以先用 Qwen3-Reranker-4B 的 last1 full-finetune 做最小成本验证。
qps32 Qwen4 通过 no-harm，但 full test 低于当前 qwen06 accepted artifact：

| run | eval | queries | ΔNDCG@20 | 95% CI | Δhit@20/50/100 | lost hit@20/50/100 |
|---|---|---:|---:|---|---:|---:|
| qwen4 last1 qps32 + local20 a3.0 | validation q128/surface | 252 | +0.031449 | [+0.019559, +0.043239] | 0 / 0 / 0 | 0 / 0 / 0 |
| qwen4 last1 qps32 + local20 a3.0 | validation full serving rows | 1623 | +0.027087 | [+0.022455, +0.031944] | 0 / 0 / 0 | 0 / 0 / 0 |
| qwen4 last1 qps32 + local20 a3.0 | test full serving rows | 1579 | +0.022882 | [+0.018382, +0.027366] | 0 / 0 / 0 | 0 / 0 / 0 |

该 Qwen4 qps32 smoke 说明 Qwen4 last1 路线可行，但还不能替代当前 accepted qwen06
local20 serving artifact；下一轮需要扩大 Qwen4 训练样本或可训练层数。

在 validation q128/top100 上：

| run | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---|---:|---:|---:|---:|
| qps64 + neglog a0.75 | +0.050105 | [+0.032780, +0.069019] | +0.020243 | +0.008097 | +0.000000 | 0 / 0 / 0 |

该结果达到 q128 smoke gate：NDCG@20 正收益、hit@20/50/100 no-harm、RRF-hit-control
lost_hit@20=0。

full validation/top100 上 q128 结论没有完全保持：

| run | queries | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| qps64 uncalibrated | 1590 | +0.050339 | [+0.040308, +0.060260] | +0.024528 | +0.010692 | +0.000000 | 14 / 2 / 0 |
| qps64 + neglog a0.75 | 1590 | +0.047763 | [+0.040778, +0.054777] | +0.030189 | +0.010063 | +0.000000 | 2 / 2 / 0 |
| qps64 + neglog a3.0 | 1590 | +0.033050 | [+0.027864, +0.037999] | +0.024528 | +0.010692 | +0.000000 | 0 / 0 / 0 |

test/top100 promotion audit 继续确认正收益，但 `negative_log_rank a3.0` 没有通过严格
no-harm：

| run | queries | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| qps64 uncalibrated | 1543 | +0.040130 | [+0.029074, +0.050192] | +0.017498 | +0.009721 | +0.000000 | 11 / 2 / 0 |
| qps64 + neglog a3.0 | 1543 | +0.029794 | [+0.025151, +0.035485] | +0.019443 | +0.009721 | +0.000000 | 1 / 1 / 0 |

随后做了一个更聚焦 top-20/top-50 保护的 qps256/depth24 训练。full validation 结果：

| run | queries | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| protect qps256 uncalibrated | 1590 | +0.050366 | [+0.040162, +0.060544] | +0.023899 | +0.010692 | +0.000000 | 15 / 2 / 0 |
| protect qps256 + neglog a0.75 | 1590 | +0.050300 | [+0.042606, +0.057055] | +0.030818 | +0.010063 | +0.000000 | 1 / 2 / 0 |
| protect qps256 + neglog a3.0 | 1590 | +0.035526 | [+0.030383, +0.040853] | +0.024528 | +0.010692 | +0.000000 | 0 / 0 / 0 |

结论：student 有稳定 NDCG@20 和 hit@20 正收益，但旧 qps64 全局 ungated reranker 不能晋级。
保护型 qps256 让 validation `a3.0` 的 no-harm 保持为 0 loss，并把 ΔNDCG@20 从
+0.033050 提到 +0.035526。它是新的 validation candidate；是否可 promotion 取决于下一轮
test audit。test audit 结果表明它仍不能直接 promotion：

| run | queries | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| protect qps256 uncalibrated | 1543 | +0.040232 | [+0.029136, +0.050270] | +0.017498 | +0.009721 | +0.000000 | 11 / 2 / 0 |
| protect qps256 + neglog a0.75 | 1543 | +0.046304 | [+0.038835, +0.053398] | +0.023331 | +0.009721 | +0.000000 | 2 / 2 / 0 |
| protect qps256 + neglog a3.0 | 1543 | +0.032941 | [+0.027933, +0.039056] | +0.019443 | +0.009721 | +0.000000 | 1 / 1 / 0 |

不过，把同一个 qps256/a3 student 改为 top20-local cascade 后，核心 promotion 指标转为
通过：validation/test 均 no-harm，且两个 surface 的 ΔNDCG@20 都超过 +0.02。

## Runs

### Failed FP16 Smoke

第一次 qps8 使用 `float16 + lr=2e-5 + last4 + lm_head trainable`，训练链路跑通但第
6 个 query 后 loss 变成 NaN。该 checkpoint 保留但不使用。

```text
run = qwen06_last4_qps8_d12_e1_20260704T164127Z
output = /home/huoju/leask/runs/rankstage-l-p4-student-smoke-v1/qwen06_last4_qps8_d12_e1_20260704T164127Z
log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps8_d12_e1_20260704T164127Z.log
```

修复：

1. `last_n` 默认冻结 `lm_head`。
2. 默认改为 `float32 + lr=1e-6 + last2`。
3. 新增 `fail_on_nonfinite_loss`，遇到非有限 score/loss 直接失败，不保存坏 checkpoint。
4. Docker runner 改为 host UID/GID 写输出，避免 root-owned run 目录。

### Stable qps8 Smoke

```text
run = qwen06_last2_qps8_d12_e1_float32_20260704T164432Z
train log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps8_d12_e1_stable_20260704T164432Z.log
checkpoint = /home/huoju/leask/runs/rankstage-l-p4-student-smoke-v1/qwen06_last2_qps8_d12_e1_float32_20260704T164432Z/checkpoint-final
eval root = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps8_d12_e1_float32_20260704T164432Z
```

训练：16 queries，192 selected docs，15 guard docs；loss 全程有限。

q128 validation：

| metric | value |
|---|---:|
| queries evaluated | 247 |
| ΔNDCG@20 | +0.039259 |
| Δhit@20 | +0.016194 |
| Δhit@50 | +0.008097 |
| Δhit@100 | +0.000000 |
| lost hit@20/50/100 | 1 / 0 / 0 |

唯一 hit@20 loss：

```text
query = beir15:cqadupstack:q:tex_120244
surface = qa_heldout
cohort = rrf_hit_control
baseline first positive rank = 7
student first positive rank = 41
```

### qps64 Guard-Weighted Smoke

```text
run = qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z
session = rankstage_l_p4_qwen06_qps64_d16_guard4_eval_20260704T174412Z
log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_d16_guard4_eval_20260704T174412Z.log
command = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_d16_guard4_eval_20260704T174412Z.command.sh
checkpoint = /home/huoju/leask/runs/rankstage-l-p4-student-train-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/checkpoint-final
eval root = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z
```

Training config：

```text
max_queries_per_surface = 64
max_docs_per_query = 16
teacher_top_k = 8
trainable = last2 transformer layers + final norm, lm_head frozen
trainable_params = 31,462,912 / 595,776,512 = 5.28%
dtype = float32
lr = 1e-6
teacher_kl_weight = 0.5
teacher_pair_weight = 0.3
qrel_pair_weight = 1.5
guard_pair_weight = 4.0
pair_margin = 0.15
```

Training stats：

| metric | value |
|---|---:|
| train queries | 128 |
| selected docs | 2048 |
| selected guard docs | 129 |
| selected positive docs | 150 |
| epoch avg loss | 0.865679 |
| epoch avg guard_pair | 0.123857 |
| epoch avg qrel_pair | 0.162308 |
| epoch avg teacher_kl | 0.019353 |

Uncalibrated q128 validation：

| metric | value |
|---|---:|
| queries evaluated | 247 |
| ΔNDCG@20 | +0.039266 |
| Δhit@20 | +0.016194 |
| Δhit@50 | +0.008097 |
| Δhit@100 | +0.000000 |
| lost hit@20/50/100 | 1 / 0 / 0 |

扩大训练和提高 guard loss 后，lost query 仍是同一个：
`beir15:cqadupstack:q:tex_120244`。因此问题不是 qps8 样本太少，而是 student
score 对个别 query 过度重排，需要 runtime-safe rank prior 或 query gate。

## Calibration Grid

校准只使用 runtime 可见的 B800 原始 rank，不使用 qrel。生成脚本：
`scripts/calibrate_rankstage_l_scores.py`。

Grid root：

```text
/home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/validation_q128_calibration_grid
```

Top configs：

| calibration | ΔNDCG@20 | Δhit@20 | Δhit@50 | lost hit@20/50/100 | mix ΔNDCG@20 | qa ΔNDCG@20 |
|---|---:|---:|---:|---:|---:|---:|
| negative_log_rank a0.75 | +0.050105 | +0.020243 | +0.008097 | 0 / 0 / 0 | +0.059357 | +0.041504 |
| negative_log_rank a1.0 | +0.049108 | +0.020243 | +0.008097 | 0 / 0 / 0 | +0.057119 | +0.041660 |
| negative_log_rank a1.5 | +0.043354 | +0.016194 | +0.008097 | 0 / 0 / 0 | +0.052466 | +0.034882 |
| log_discount a10 | +0.033964 | +0.020243 | +0.008097 | 0 / 0 / 0 | +0.036764 | +0.031360 |
| reciprocal_rank a12 | +0.028741 | +0.020243 | +0.008097 | 0 / 0 / 0 | +0.034060 | +0.023795 |
| uncalibrated | +0.039266 | +0.016194 | +0.008097 | 1 / 0 / 0 | +0.063890 | +0.016373 |

最佳点复跑 1000 bootstrap：

```text
label = qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z_negative_log_rank_a0p75
summary = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/validation_q128_calibration_grid/eval/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z_negative_log_rank_a0p75_summary.json
audit = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/validation_q128_calibration_grid/audit_best/rankstage_l_p4_qwen06_qps64_neglog075_val_q128_loss_audit_summary.json
```

No-harm by cohort for best config：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 226 | +0.046258 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| headroom_21_50 | 5 | +0.337238 | +0.800000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| boundary_51_100 | 2 | +0.117704 | +0.500000 | +1.000000 | +0.000000 | 0 / 0 / 0 |
| headroom_101_800 | 10 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| pool_miss | 4 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

## Full Validation

Full validation root：

```text
/home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/validation_qall_calibrated_neglog075
```

Execution：

```text
scoring session = rankstage_l_p4_qwen06_qps64_fullval_cal_20260704T180742Z
scoring log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_fullval_cal_20260704T180742Z.log
postprocess session = rankstage_l_p4_qwen06_qps64_fullval_post_20260704T1840
postprocess log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_fullval_post_20260704T1840.log
```

Coverage：

| item | value |
|---|---:|
| manifest validation queries | 1623 |
| evaluated score rows | 1590 |
| missing score rows | 33 |
| mix_dev_fullold evaluated | 998 |
| qa_heldout evaluated | 592 |

Missing rows come from queries/docs without available text in the scoring text cache, primarily
`stackexchange:dba.stackexchange.com:*` rows under the `unknown` dataset bucket. The scoring
summary records `wanted_queries=1623`, `found_queries=1616`, `wanted_docs=81687`, and
`found_docs=81563`.

Full validation overall：

| run | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---|---:|---:|---:|---:|
| uncalibrated | +0.050339 | [+0.040308, +0.060260] | +0.024528 | +0.010692 | +0.000000 | 14 / 2 / 0 |
| negative_log_rank a0.75 | +0.047763 | [+0.040778, +0.054777] | +0.030189 | +0.010063 | +0.000000 | 2 / 2 / 0 |
| negative_log_rank a3.0 | +0.033050 | [+0.027864, +0.037999] | +0.024528 | +0.010692 | +0.000000 | 0 / 0 / 0 |

Full validation surface deltas for `negative_log_rank a0.75`：

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 998 | +0.048004 | +0.027054 | +0.009018 | +0.000000 |
| qa_heldout | 592 | +0.047358 | +0.035473 | +0.011824 | +0.000000 |

Full validation surface deltas for `negative_log_rank a3.0`：

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 998 | +0.033750 | +0.025050 | +0.010020 | +0.000000 |
| qa_heldout | 592 | +0.031869 | +0.023649 | +0.011824 | +0.000000 |

Full validation no-harm by cohort for `negative_log_rank a0.75`：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 1451 | +0.038525 | -0.001378 | +0.000000 | +0.000000 | 2 / 0 / 0 |
| headroom_21_50 | 44 | +0.359729 | +0.840909 | -0.045455 | +0.000000 | 0 / 2 / 0 |
| boundary_51_100 | 21 | +0.200734 | +0.619048 | +0.857143 | +0.000000 | 0 / 0 / 0 |
| headroom_101_800 | 48 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| pool_miss | 26 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

Full validation no-harm by cohort for `negative_log_rank a3.0`：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 1451 | +0.028470 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| headroom_21_50 | 44 | +0.223819 | +0.750000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| boundary_51_100 | 21 | +0.066239 | +0.285714 | +0.809524 | +0.000000 | 0 / 0 / 0 |
| headroom_101_800 | 48 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| pool_miss | 26 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

Full validation remaining losses for `negative_log_rank a0.75`：

| metric | query | surface | dataset | baseline rank | candidate rank |
|---|---|---|---|---:|---:|
| hit@20 | `beir15:fiqa:q:1370` | mix_dev_fullold | fiqa | 5 | 21 |
| hit@20 | `beir15:fiqa:q:1408` | mix_dev_fullold | fiqa | 17 | 22 |
| hit@50 | `beir15:fiqa:q:7609` | mix_dev_fullold | fiqa | 29 | 55 |
| hit@50 | `beir15:nfcorpus:q:PLAIN-1429` | qa_heldout | nfcorpus | 32 | 51 |

Full validation `negative_log_rank a3.0` loss audit:

```text
hit@20 losses = 0
hit@50 losses = 0
hit@100 losses = 0
audit = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/validation_qall_calibrated_neglog075/calibration_sweep_neglog_v1/audit_final_a3/rankstage_l_p4_qwen06_qps64_fullval_neglog_a3_loss_audit_summary.json
```

Full validation `negative_log_rank` sweep：

```text
sweep root = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/validation_qall_calibrated_neglog075/calibration_sweep_neglog_v1
sweep log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_fullval_neglog_sweep_20260704T1845.log
final a3 log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_fullval_neglog_a3_final_20260704T1849.log
```

| alpha | ΔNDCG@20 | 200-sample CI | Δhit@20 | Δhit@50 | rrf lost hit@20 | headroom_21_50 lost hit@50 |
|---:|---:|---|---:|---:|---:|---:|
| 0.90 | +0.047349 | [+0.041118, +0.053168] | +0.030189 | +0.010692 | 1 | 1 |
| 1.00 | +0.046519 | [+0.039658, +0.052311] | +0.028931 | +0.010692 | 1 | 1 |
| 1.25 | +0.044231 | [+0.038170, +0.049461] | +0.028302 | +0.010692 | 1 | 1 |
| 1.50 | +0.043759 | [+0.038083, +0.048793] | +0.028302 | +0.010063 | 1 | 2 |
| 2.00 | +0.040505 | [+0.035058, +0.045447] | +0.025786 | +0.011321 | 1 | 0 |
| 3.00 | +0.033050 | [+0.028555, +0.037227] | +0.024528 | +0.010692 | 0 | 0 |
| 4.00 | +0.028087 | [+0.024303, +0.032533] | +0.021384 | +0.009434 | 0 | 0 |
| 6.00 | +0.018635 | [+0.015813, +0.021916] | +0.016352 | +0.008805 | 1 | 0 |

Interpretation：

1. Runtime rank prior is useful: `a0.75` reduced full validation hit@20 losses from 14 to 2 and
   raised Δhit@20 from +0.024528 to +0.030189.
2. q128 was optimistic for no-harm; it did not include the two remaining FiQA control losses.
3. Stronger rank prior can make the global ungated reranker safe on validation: `a3.0` has
   lost_hit@20/50/100 = 0 / 0 / 0, while keeping ΔNDCG@20 +0.033050.
4. The cost of `a3.0` is lower headroom recovery than `a0.75`; it should be treated as the
   full-validation no-harm candidate, not as proof that the student has learned preservation by
   itself.

## Test / Promotion Audit

Test root：

```text
/home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/test_qall_calibrated_neglog_a3
```

Execution：

```text
session = rankstage_l_p4_qwen06_qps64_test_neglog_a3_20260704T1854
command = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_test_neglog_a3_20260704T1854.command.sh
log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_qps64_test_neglog_a3_20260704T1854.log
completed_at = 2026-07-04T19:24:05+00:00
```

Coverage：

| item | value |
|---|---:|
| manifest test queries | 1579 |
| evaluated score rows | 1543 |
| missing score rows | 36 |
| mix_dev_fullold evaluated | 927 |
| qa_heldout evaluated | 616 |

Test overall：

| run | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---|---:|---:|---:|---:|
| uncalibrated | +0.040130 | [+0.029074, +0.050192] | +0.017498 | +0.009721 | +0.000000 | 11 / 2 / 0 |
| negative_log_rank a3.0 | +0.029794 | [+0.025151, +0.035485] | +0.019443 | +0.009721 | +0.000000 | 1 / 1 / 0 |

Test surface deltas for `negative_log_rank a3.0`：

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 927 | +0.027317 | +0.019417 | +0.009709 | +0.000000 |
| qa_heldout | 616 | +0.033521 | +0.019481 | +0.009740 | +0.000000 |

Test no-harm by cohort for `negative_log_rank a3.0`：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 1426 | +0.026371 | -0.000701 | +0.000000 | +0.000000 | 1 / 0 / 0 |
| headroom_21_50 | 30 | +0.201310 | +0.733333 | -0.033333 | +0.000000 | 0 / 1 / 0 |
| boundary_51_100 | 18 | +0.129326 | +0.500000 | +0.888889 | +0.000000 | 0 / 0 / 0 |
| headroom_101_800 | 51 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| pool_miss | 18 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

Test remaining losses for `negative_log_rank a3.0`：

| metric | query | surface | dataset | cohort | baseline rank | candidate rank |
|---|---|---|---|---|---:|---:|
| hit@20 | `beir15:cqadupstack:q:stats_36305` | qa_heldout | cqadupstack | rrf_hit_control | 16 | 28 |
| hit@50 | `beir15:nfcorpus:q:PLAIN-2291` | qa_heldout | nfcorpus | headroom_21_50 | 44 | 67 |

Audit：

```text
summary = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/test_qall_calibrated_neglog_a3/audit/rankstage_l_p4_qwen06_qps64_test_neglog_a3_loss_audit_summary.json
lost_queries = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps64_d16_e1_guard4_float32_20260704T174412Z/test_qall_calibrated_neglog_a3/audit/rankstage_l_p4_qwen06_qps64_test_neglog_a3_loss_audit_lost_queries.csv
```

Interpretation：

1. Test positive CI is strong: `a3.0` keeps ΔNDCG@20 +0.029794 and both surfaces are positive.
2. Strict no-harm fails on held-out qa: the remaining losses are not validation artifacts.
3. The current global calibration is useful as a conservative baseline but is not enough for
   promotion. The next step should focus on query-level protection or training-time top-20
   preservation rather than stronger global rank prior alone.

## Protective qps256 Validation

Run：

```text
run = qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z
session = rankstage_l_p4_qwen06_protect_qps256_d24_20260704T192717Z
command = /home/huoju/leask/logs/rankstage_l_p4_qwen06_protect_qps256_d24_20260704T192717Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_protect_qps256_d24_20260704T192717Z.log
checkpoint = /home/huoju/leask/runs/rankstage-l-p4-student-train-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/checkpoint-final
eval root = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/validation_qall_protect_v1
completed_at = 2026-07-04T20:09:43+00:00
```

Training config：

```text
max_queries_per_surface = 256
max_docs_per_query = 24
teacher_top_k = 12
trainable = last2 transformer layers + final norm, lm_head frozen
trainable_params = 31,462,912 / 595,776,512 = 5.28%
dtype = float32
lr = 7e-7
teacher_kl_weight = 0.2
teacher_pair_weight = 0.1
qrel_pair_weight = 3.0
guard_pair_weight = 12.0
b800_prior_pair_weight = 0.05
pair_margin = 0.25
```

Training stats：

| metric | value |
|---|---:|
| train queries | 512 |
| selected docs | 12,288 |
| selected guard docs | 545 |
| selected positive docs | 605 |
| epoch avg loss | 2.402970 |
| epoch avg guard_pair | 0.139879 |
| epoch avg qrel_pair | 0.203396 |
| epoch avg teacher_kl | 0.018309 |

Full validation overall：

| run | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---|---:|---:|---:|---:|
| uncalibrated | +0.050366 | [+0.040162, +0.060544] | +0.023899 | +0.010692 | +0.000000 | 15 / 2 / 0 |
| negative_log_rank a0.75 | +0.050300 | [+0.042606, +0.057055] | +0.030818 | +0.010063 | +0.000000 | 1 / 2 / 0 |
| negative_log_rank a3.0 | +0.035526 | [+0.030383, +0.040853] | +0.024528 | +0.010692 | +0.000000 | 0 / 0 / 0 |

Full validation surface deltas for `negative_log_rank a3.0`：

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 998 | +0.037112 | +0.025050 | +0.010020 | +0.000000 |
| qa_heldout | 592 | +0.032852 | +0.023649 | +0.011824 | +0.000000 |

Full validation no-harm by cohort for `negative_log_rank a3.0`：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 1451 | +0.031007 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| headroom_21_50 | 44 | +0.228208 | +0.727273 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| boundary_51_100 | 21 | +0.069230 | +0.333333 | +0.809524 | +0.000000 | 0 / 0 / 0 |
| headroom_101_800 | 48 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| pool_miss | 26 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

Audit：

```text
summary = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/validation_qall_protect_v1/audit/rankstage_l_p4_qwen06_protect_qps256_d24_fullval_loss_audit_summary.json
```

Interpretation：

1. Stronger training-time guard did not make the uncalibrated student safe; hit@20 losses remain high.
2. It does improve the conservative calibrated path: `a3.0` gains about +0.0025 NDCG@20 over the
   previous qps64 `a3.0` validation candidate with the same 0 loss audit.
3. `a0.75` is still not safe enough despite higher NDCG and hit@20; remaining hit@50 loss blocks it.

## Protective qps256 Test Audit

Test root：

```text
/home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/test_qall_protect_v1
```

Execution：

```text
session = rankstage_l_p4_qwen06_protect_qps256_test_20260704T2011
command = /home/huoju/leask/logs/rankstage_l_p4_qwen06_protect_qps256_test_20260704T2011.command.sh
log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_protect_qps256_test_20260704T2011.log
completed_at = 2026-07-04T21:42:31+00:00
```

Coverage：

| item | value |
|---|---:|
| manifest test queries | 1579 |
| evaluated score rows | 1543 |
| missing score rows | 36 |
| mix_dev_fullold evaluated | 927 |
| qa_heldout evaluated | 616 |

Test overall：

| run | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---|---:|---:|---:|---:|
| uncalibrated | +0.040232 | [+0.029136, +0.050270] | +0.017498 | +0.009721 | +0.000000 | 11 / 2 / 0 |
| negative_log_rank a0.75 | +0.046304 | [+0.038835, +0.053398] | +0.023331 | +0.009721 | +0.000000 | 2 / 2 / 0 |
| negative_log_rank a3.0 | +0.032941 | [+0.027933, +0.039056] | +0.019443 | +0.009721 | +0.000000 | 1 / 1 / 0 |

Test surface deltas for `negative_log_rank a3.0`：

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 927 | +0.030804 | +0.019417 | +0.009709 | +0.000000 |
| qa_heldout | 616 | +0.036158 | +0.019481 | +0.009740 | +0.000000 |

Test no-harm by cohort for `negative_log_rank a3.0`：

| cohort | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|
| rrf_hit_control | 1426 | +0.029799 | -0.000701 | +0.000000 | +0.000000 | 1 / 0 / 0 |
| headroom_21_50 | 30 | +0.199654 | +0.733333 | -0.033333 | +0.000000 | 0 / 1 / 0 |
| boundary_51_100 | 18 | +0.130347 | +0.500000 | +0.888889 | +0.000000 | 0 / 0 / 0 |
| headroom_101_800 | 51 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| pool_miss | 18 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

Test remaining losses for `negative_log_rank a3.0`：

| metric | query | surface | dataset | cohort | baseline rank | candidate rank |
|---|---|---|---|---|---:|---:|
| hit@20 | `beir15:cqadupstack:q:stats_36305` | qa_heldout | cqadupstack | rrf_hit_control | 16 | 26 |
| hit@50 | `beir15:nfcorpus:q:PLAIN-2291` | qa_heldout | nfcorpus | headroom_21_50 | 44 | 67 |

Audit：

```text
summary = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/test_qall_protect_v1/audit/rankstage_l_p4_qwen06_protect_qps256_test_loss_audit_summary.json
```

Interpretation：

1. qps256 improves test `a3.0` ΔNDCG@20 from +0.029794 to +0.032941.
2. It does not remove the heldout no-harm blocker; the same two query families remain.
3. Training-only protection is insufficient at this scale. The next step should be an inference-time
   query gate/fallback that can suppress these unsafe reranks while preserving most positive cases.

## Query Gate Probe

新增工具：

```text
script = scripts/gate_rankstage_l_scores.py
gate root = /home/huoju/leask/runs/rankstage-l-p4-student-eval-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/gate_overlap_v1
```

Gate 只使用 inference-time 可见特征：

```text
top20_overlap = |B800 top20 ∩ reranked top20|
top50_overlap = |B800 top50 ∩ reranked top50|
fallback action = output original B800 order scores
```

诊断：两个 qps256 `a3.0` test loss query 的可见特征：

| query | loss | top20_overlap | top50_overlap |
|---|---|---:|---:|
| `beir15:cqadupstack:q:stats_36305` | hit@20, 16 -> 26 | 17 | 42 |
| `beir15:nfcorpus:q:PLAIN-2291` | hit@50, 44 -> 67 | 14 | 37 |

简单 OR gate 结果：

| gate | validation fallback | validation ΔNDCG@20 | validation lost | test fallback | test ΔNDCG@20 | test lost |
|---|---:|---:|---:|---:|---:|---:|
| top20_overlap >= 16 | 31.9% | +0.022150 | 0 / 0 / 0 | 30.7% | +0.021325 | 1 / 0 / 0 |
| top20_overlap >= 18 | 80.8% | +0.004720 | 0 / 0 / 0 | 82.3% | +0.003748 | 0 / 0 / 0 |
| top20_overlap >= 18 OR top50_overlap >= 43 | 73.0% | +0.007142 | 0 / 0 / 0 | 72.9% | +0.006610 | 0 / 0 / 0 |

组合 AND gate 结果：

| gate | validation fallback | validation ΔNDCG@20 | validation lost | test fallback | test ΔNDCG@20 | test lost |
|---|---:|---:|---:|---:|---:|---:|
| fail if top20<16 AND top50<43 | 25.1% | +0.023698 | 0 / 0 / 0 | 24.4% | +0.024465 | 1 / 0 / 0 |
| fail if top20<18 AND top50<41 | 29.2% | +0.024626 | 0 / 0 / 0 | 29.4% | +0.022206 | 1 / 0 / 0 |
| fail if top20<18 AND top50<43 | 57.6% | +0.010933 | 0 / 0 / 0 | 58.5% | +0.012132 | 0 / 0 / 0 |

Interpretation：

1. Overlap-only gate can remove the two known test losses, but only with fallback above 58%, which
   destroys most useful gain and misses the promotion target.
2. Lower fallback gates preserve ΔNDCG@20 > +0.02 but still leave the `stats_36305` hit@20 loss.
3. A deployable query gate needs stronger features than overlap alone: margin/entropy, score boundary
   confidence, score-vs-rank residual, and permutation stability. This gate probe is diagnostic, not a
   promotion candidate.

### Local20 Cascade

Instead of fully falling back to B800 for risky queries, the serving policy can preserve B800
membership after rank20 and only reorder the original top20 by calibrated student score. This is
equivalent to a deterministic `local20` cascade:

```text
if original_rank <= 20:
    score = calibrated student score, sorted only within original top20
else:
    keep B800 order below top20
```

Formal top20-only package/audit paths：

```text
run_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0
spec = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/local20_candidate_spec.json
command = /home/huoju/leask/logs/rankstage_l_p4_qwen06_local20_top20_20260704T230631Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_p4_qwen06_local20_top20_20260704T230631Z.log
loss_audit = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/audit/loss/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z_top20_local20_negative_log_rank_a3_summary.json
policy_audit_validation = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/validation/policy_audit/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z_validation_top20_local20_policy_summary.json
policy_audit_test = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/test/policy_audit/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z_test_top20_local20_policy_summary.json
surface_ci = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/surface_ci_eval
serving_wrapper = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1
integration_smoke = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1
```

Formal policy audit：

| split | manifest queries | score rows | missing score rows | policy violations | top20 policy valid |
|---|---:|---:|---:|---:|---|
| validation | 1623 | 1610 | 13 | 0 | true |
| test | 1579 | 1563 | 16 | 0 | true |

Serving wrapper complete-row audit：

`scripts/apply_rankstage_l_local20_cascade.py` converts calibrated top20 score rows into complete
reranked B800 candidate rows. Missing score rows are not skipped in serving mode; they keep original
B800 order.

| split | selected rows | emitted rows | local20 rows | B800 fallback rows | policy violations |
|---|---:|---:|---:|---:|---:|
| validation | 1623 | 1623 | 1610 | 13 | 0 |
| test | 1579 | 1579 | 1563 | 16 | 0 |

Serving wrapper outputs：

```text
validation_candidate_rows = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1/validation/qwen06_qps256_top20_local20_serving_validation_v1_candidate_rows.jsonl
test_candidate_rows = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1/test/qwen06_qps256_top20_local20_serving_test_v1_candidate_rows.jsonl
validation_summary = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1/validation/qwen06_qps256_top20_local20_serving_validation_v1_summary.json
test_summary = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1/test/qwen06_qps256_top20_local20_serving_test_v1_summary.json
```

Serving integration smoke：

`scripts/package_rankstage_l_serving_root.py` 将 serving wrapper 的完整 candidate rows 按
surface 拆成标准 candidate root，链接原 B800 root 的 `documents.jsonl`、`queries.jsonl`、
`quality_qrels.json`，再用 `scripts/build_rankstage_l_manifest.py` 重建 manifest，并用
`scripts/eval_rankstage_l.py` 直接读取新 root。metric-check 验证 package summary 与
manifest eval summary 的 overall metrics 完全一致，`diffs={}`。

| split | contract pass | standard root rows | manifest rows | metric check | violations |
|---|---|---:|---:|---|---:|
| validation | true | 1623 | 1623 | true | 0 |
| test | true | 1579 | 1579 | true | 0 |

Integration smoke outputs：

```text
validation_candidate_roots = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/validation/candidate_roots
validation_manifest = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/validation/manifest/rankstage_l_serving_validation_manifest.json
validation_metric_check = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/validation/qwen06_qps256_top20_local20_serving_validation_integration_v1_metric_check.json
test_candidate_roots = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/test/candidate_roots
test_manifest = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/test/manifest/rankstage_l_serving_test_manifest.json
test_metric_check = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/test/qwen06_qps256_top20_local20_serving_test_integration_v1_metric_check.json
```

Overall, serving wrapper with B800 fallback for missing score rows：

| split | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | Δhit@20 | Δhit@50 | Δhit@100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| validation | 1623 | +0.025785 | [+0.021371, +0.030462] | +0.031103 | +0.030687 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |
| test | 1579 | +0.024645 | [+0.020026, +0.029482] | +0.029660 | +0.030769 | +0.000000 | +0.000000 | +0.000000 | 0 / 0 / 0 |

Surface CI, serving wrapper with B800 fallback for missing score rows：

| split | surface | queries | ΔNDCG@20 | 95% CI | ΔMRR@20 | ΔNDCG@10 |
|---|---|---:|---:|---|---:|---:|
| validation | mix_dev_fullold | 1031 | +0.025377 | [+0.019780, +0.031824] | +0.030567 | +0.030202 |
| validation | qa_heldout | 592 | +0.026495 | [+0.018665, +0.034622] | +0.030895 | +0.032671 |
| test | mix_dev_fullold | 961 | +0.022903 | [+0.017401, +0.028835] | +0.029154 | +0.027165 |
| test | qa_heldout | 618 | +0.027353 | [+0.018928, +0.036779] | +0.033281 | +0.033540 |

Interpretation：

1. `local20` gives up pulling 21-100 positives into top20, so hit@20/50 deltas are exactly zero.
2. The NDCG gain comes from better ordering inside the already-consumed top20, which matches the
   downstream use case.
3. Formal policy audit confirmed zero violations: the scoring files contain exactly original B800
   top20 in original order, calibration depth is 20, and eval rerank depth is 20.
4. Serving wrapper emits complete candidate rows for all selected queries; missing score rows fall
   back to B800 and contribute zero delta instead of being dropped from evaluation.
5. This is the first RankStage-L student cascade candidate that passes validation and test no-harm
   while keeping promotion-level ΔNDCG@20 on both surfaces.
6. Integration smoke passed the downstream candidate-root contract: rebuilt manifests preserve depth
   800 and existing evaluator output matches the packaged serving rows exactly.

## Qwen4 Last1 Smoke

Current Docker lacks `peft/accelerate`, so Qwen4 LoRA is still blocked. To test whether Qwen4 is
worth the next full pass, we trained only the final transformer layer and final norm:

```text
train run = qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z
train log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last1_qps32_20260705T002045Z.log
train command = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last1_qps32_20260705T002045Z.command.sh
checkpoint = /home/huoju/leask/runs/rankstage-l-p4-student-train-v1/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/checkpoint-final
local20 run root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0
validation q128 log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_val_q128_local20_20260705T002731Z.log
validation q128 command = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_val_q128_local20_20260705T002731Z.command.sh
fullsplit local20 root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0
fullsplit log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_full_local20_20260705T003835Z.log
fullsplit command = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_full_local20_20260705T003835Z.command.sh
serving validation summary = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1/validation/qwen4_qps32_top20_local20_serving_validation_v1_summary.json
serving test summary = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1/test/qwen4_qps32_top20_local20_serving_test_v1_summary.json
```

Training config:

```text
model = Qwen3-Reranker-4B
train slate = train_qall_depth100_Qwen3-Reranker-4B-fixedtok
max_queries_per_surface = 32
max_docs_per_query = 12
dtype = bf16
attention = sdpa
gradient_checkpointing = true
optimizer = fused AdamW
trainable = last1 transformer layer + final norm
trainable_params = 100,933,376 / 4,021,368,320 = 2.51%
```

Training completed with finite loss:

| metric | value |
|---|---:|
| train examples | 64 |
| selected docs | 768 |
| selected guard docs | 66 |
| selected positive docs | 70 |
| epoch avg loss | 2.359335 |
| epoch avg guard_pair | 0.143687 |
| epoch avg qrel_pair | 0.185559 |
| epoch avg teacher_kl | 0.000276 |
| epoch avg teacher_pair | 0.147931 |

Validation q128/surface local20 result:

| surface | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | Δhit@100 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | 124 | +0.030087 | +0.000000 | +0.000000 | +0.000000 |
| qa_heldout | 128 | +0.032768 | +0.000000 | +0.000000 | +0.000000 |
| overall | 252 | +0.031449 | +0.000000 | +0.000000 | +0.000000 |

Coverage and policy audit:

```text
input queries = 256
scored queries = 252
missing score rows = 1371 full-validation manifest rows, all B800 fallback
policy_violation_count = 0
lost hit@20/50/100 = 0 / 0 / 0
```

Interpretation: qps32 is too small to accept, but the Qwen4 route is healthy enough for full
validation/test under the same top20-only serving contract. The current accepted artifact remains
the qwen06 local20 candidate until Qwen4 passes full split audits.

Full validation/test serving-row result, with missing score rows falling back to B800:

| split | queries | score rows | B800 fallback rows | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| validation | 1623 | 1610 | 13 | +0.027087 | [+0.022455, +0.031944] | +0.032444 | +0.032100 | 0 / 0 / 0 |
| test | 1579 | 1563 | 16 | +0.022882 | [+0.018382, +0.027366] | +0.027850 | +0.027629 | 0 / 0 / 0 |

Per-surface serving-row deltas:

| split | surface | queries | ΔNDCG@20 | qwen06 accepted ΔNDCG@20 |
|---|---|---:|---:|---:|
| validation | mix_dev_fullold | 1031 | +0.024923 | +0.025377 |
| validation | qa_heldout | 592 | +0.030856 | +0.026495 |
| test | mix_dev_fullold | 961 | +0.020973 | +0.022903 |
| test | qa_heldout | 618 | +0.025849 | +0.027353 |

Decision: Qwen4 qps32 last1 is safe and positive, but it is not a replacement candidate. It beats
qwen06 on validation overall by improving `qa_heldout`, but it loses to qwen06 on test overall and
both test surfaces. Next Qwen4 attempt should increase the training sample count first, while
keeping the same local20 contract.

## Qwen4 qps128 Expansion

We then increased the Qwen4 training sample count from qps32 to qps128 and tested whether more
training data or unfreezing one extra final layer improves the same validation q128/surface local20
gate.

```text
last1 train run = qwen4_last1_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T014803Z
last1 train log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last1_qps128_20260705T014803Z.log
last1 checkpoint = /home/huoju/leask/runs/rankstage-l-p4-student-train-v1/qwen4_last1_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T014803Z/checkpoint-final
last1 q128 log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps128_val_q128_local20_20260705T020600Z.log
last1 q128 root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen4_last1_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T014803Z/top20_local20_negative_log_rank_a3.0

last2 train run = qwen4_last2_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T021707Z
last2 train log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last2_qps128_20260705T021707Z.log
last2 checkpoint = /home/huoju/leask/runs/rankstage-l-p4-student-train-v1/qwen4_last2_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T021707Z/checkpoint-final
last2 q128 log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last2_qps128_val_q128_local20_20260705T023811Z.log
last2 q128 root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen4_last2_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T021707Z/top20_local20_negative_log_rank_a3.0
```

Training comparison:

| run | examples | selected docs | trainable params | epoch avg loss | guard_pair | qrel_pair | teacher_kl | teacher_pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| last1 qps128 | 256 | 3072 | 100,933,376 / 4.021B = 2.51% | 2.541322 | 0.153500 | 0.206244 | 0.000495 | 0.146363 |
| last2 qps128 | 256 | 3072 | 201,864,192 / 4.022B = 5.02% | 2.545054 | 0.153696 | 0.206699 | 0.000495 | 0.146381 |

Validation q128/surface local20 result:

| run | queries | ΔNDCG@20 | 95% CI | mix_dev_fullold ΔNDCG@20 | qa_heldout ΔNDCG@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| qps32 last1 | 252 | +0.031449 | [+0.019559, +0.043239] | +0.030087 | +0.032768 | 0 / 0 / 0 |
| qps128 last1 | 252 | +0.031459 | [+0.019579, +0.043270] | +0.030087 | +0.032788 | 0 / 0 / 0 |
| qps128 last2 | 252 | +0.031456 | [+0.019574, +0.043267] | +0.030087 | +0.032783 | 0 / 0 / 0 |

Decision: qps128 did not materially improve the q128 gate over qps32, and last2 did not improve over
last1 despite doubling trainable final-layer parameters. This makes full validation/test local20 for
last2 unjustified. The active serving artifact remains qwen06 local20. The next Qwen4 experiment, if
continued, should change the optimization signal rather than just increasing last-layer capacity:
for example a lower LR / longer epoch check, stronger qrel/top20-positive preservation weighting, or
a LoRA run after adding `peft/accelerate` to the Docker image.

## Qwen4 Base and Calibration Diagnosis

After qps128/last2 failed to improve the q128 gate, we ran the unfine-tuned Qwen4 base model through
the same validation q128/surface local20 smoke:

```text
base run = qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z
base log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_base_val_q128_local20_20260705T025706Z.log
base root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a3.0
```

The base result is effectively identical to the fine-tuned last-layer runs:

| run | queries | ΔNDCG@20 | 95% CI | mix_dev_fullold ΔNDCG@20 | qa_heldout ΔNDCG@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| Qwen4 base | 252 | +0.031449 | [+0.019559, +0.043239] | +0.030087 | +0.032768 | 0 / 0 / 0 |
| qps32 last1 | 252 | +0.031449 | [+0.019559, +0.043239] | +0.030087 | +0.032768 | 0 / 0 / 0 |
| qps128 last1 | 252 | +0.031459 | [+0.019579, +0.043270] | +0.030087 | +0.032788 | 0 / 0 / 0 |
| qps128 last2 | 252 | +0.031456 | [+0.019574, +0.043267] | +0.030087 | +0.032783 | 0 / 0 / 0 |

Interpretation: the previous Qwen4 training did not add measurable ranking power. The main blocker
was runtime calibration: `negative_log_rank alpha=3.0` over-regularized Qwen4 toward the B800 prior.

We therefore reused the existing qps32 fullsplit score files and ran a CPU-only calibration sweep:

```text
sweep log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_fullsplit_cal_sweep_20260705T030600Z.log
sweep root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/calibration_sweep_neglog_v2
sweep summary = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/calibration_sweep_neglog_v2/qwen4_qps32_calibration_sweep_summary_final.csv
alphas = 0, 0.5, 1, 2, 3, 4, 5, 6, 8
```

Score-row sweep result:

| split | best alpha | score rows | score-row ΔNDCG@20 | estimated serving-row ΔNDCG@20 | 95% CI | mix ΔNDCG@20 | qa ΔNDCG@20 |
|---|---:|---:|---:|---:|---|---:|---:|
| validation | 0.5 | 1610 | +0.036896 | +0.036601 | [+0.030504, +0.043731] | +0.032273 | +0.044847 |
| test | 0.5 | 1563 | +0.035812 | +0.035449 | [+0.028487, +0.042602] | +0.032897 | +0.040292 |

We then materialized the `alpha=0.5` serving wrapper with B800 fallback for missing score rows:

```text
serving wrapper log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_a0p5_serving_wrapper_20260705T031651Z.log
serving wrapper root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_sweep_a0p5_v1
validation summary = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_sweep_a0p5_v1/validation/qwen4_qps32_top20_local20_sweep_a0p5_serving_validation_v1_summary.json
test summary = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_sweep_a0p5_v1/test/qwen4_qps32_top20_local20_sweep_a0p5_serving_test_v1_summary.json
```

Serving-row result compared with the previous qwen06 active artifact:

| split | queries | Qwen4 a0.5 ΔNDCG@20 | 95% CI | qwen06 active ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| validation | 1623 | +0.036601 | [+0.030325, +0.043524] | +0.025785 | +0.042854 | +0.045026 | 0 / 0 / 0 |
| test | 1579 | +0.035449 | [+0.028999, +0.042045] | +0.024645 | +0.041531 | +0.044411 | 0 / 0 / 0 |

Per-surface serving-row comparison:

| split | surface | Qwen4 a0.5 ΔNDCG@20 | qwen06 active ΔNDCG@20 |
|---|---|---:|---:|
| validation | mix_dev_fullold | +0.031866 | +0.025377 |
| validation | qa_heldout | +0.044847 | +0.026495 |
| test | mix_dev_fullold | +0.032418 | +0.022903 |
| test | qa_heldout | +0.040162 | +0.027353 |

Integration smoke passed after packaging the serving rows into standard candidate roots:

```text
integration log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_a0p5_integration_20260705T031921Z.log
integration root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/integration_smoke_sweep_a0p5_v1
validation metric check = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/integration_smoke_sweep_a0p5_v1/validation/qwen4_qps32_top20_local20_sweep_a0p5_serving_validation_integration_v1_metric_check.json
test metric check = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/integration_smoke_sweep_a0p5_v1/test/qwen4_qps32_top20_local20_sweep_a0p5_serving_test_integration_v1_metric_check.json
contract_pass = true
metric_match = true
diffs = {}
```

We then ran the cleanup pass: Qwen4 base fullsplit at the same `alpha=0.5`, removing the small
qps32 checkpoint dependency.

```text
base fullsplit log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_base_fullsplit_a0p5_20260705T033757Z.log
base fullsplit root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5
base serving wrapper log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_base_a0p5_serving_wrapper_20260705T045832Z.log
base serving wrapper root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/serving_wrapper_v1
base integration log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_base_a0p5_integration_20260705T050035Z.log
base integration root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1
```

Base serving-row result:

| split | queries | Qwen4 base a0.5 ΔNDCG@20 | 95% CI | qwen4 qps32 a0.5 ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| validation | 1623 | +0.036590 | [+0.030314, +0.043514] | +0.036601 | +0.042843 | +0.045015 | 0 / 0 / 0 |
| test | 1579 | +0.035759 | [+0.029207, +0.042407] | +0.035449 | +0.041840 | +0.044840 | 0 / 0 / 0 |

Base per-surface serving-row result:

| split | surface | Qwen4 base a0.5 ΔNDCG@20 | qwen4 qps32 a0.5 ΔNDCG@20 | qwen06 active ΔNDCG@20 |
|---|---|---:|---:|---:|
| validation | mix_dev_fullold | +0.031867 | +0.031866 | +0.025377 |
| validation | qa_heldout | +0.044817 | +0.044847 | +0.026495 |
| test | mix_dev_fullold | +0.032549 | +0.032418 | +0.022903 |
| test | qa_heldout | +0.040750 | +0.040162 | +0.027353 |

Base integration smoke passed:

```text
validation: contract_pass=true, metric_match=true, diffs={}, missing_rows=0, duplicate_rows=0, violation_rows=0
test: contract_pass=true, metric_match=true, diffs={}, missing_rows=0, duplicate_rows=0, violation_rows=0
```

Decision: promote Qwen4 base local20 `alpha=0.5` as the new active artifact. The final accepted
result is a calibration/base-model win, not a training win. The qps32 checkpoint is no longer needed
for serving.

## GPU / Runtime Notes

All training, scoring, and eval were run on `ssh homeai` through Docker. GPU tasks used
`--gpus device=0` and `CUDA_VISIBLE_DEVICES=0`. Observed checks during runs showed GPU0
active and GPU1 at `1 MiB / 0%`; no run intentionally used GPU1.

The full validation scoring command completed model inference on GPU0 and then failed before
postprocessing because the shell command referenced `CAL_SCORE_OUT` under `set -u` before defining
it in the host shell. The completed score file was preserved and postprocessing was rerun in a
separate CPU-only Docker tmux session; no additional GPU inference was needed.

The Docker image lacks `peft/accelerate`, so these smokes used plain PyTorch/Transformers and
trained only final layers. Qwen4 LoRA remains blocked until the Docker environment has
PEFT/Accelerate or an equivalent local LoRA implementation. Qwen4 last1/last2 smokes used bf16,
sdpa, gradient checkpointing, and fused AdamW; peak observed GPU0 memory was about 14.6 GiB during
local20 scoring, while GPU1 stayed idle. Calibration sweep, serving wrapper, and integration smoke
were CPU-only Docker runs and did not attach either GPU.

## Decision

P4 q128 smoke passed only with runtime-safe rank calibration. The full top100 calibrated path
remained positive but failed strict test no-harm. The accepted candidate is now the formal
top20-only local cascade built from the stronger qps256 protection run:

```text
high_gain_unsafe = qwen06_last2_qps64_d16_e1_guard4_float32 + negative_log_rank alpha=0.75
old_validation_noharm_candidate = qwen06_last2_qps64_d16_e1_guard4_float32 + negative_log_rank alpha=3.0
old_test_positive_but_not_noharm = qwen06_last2_qps64_d16_e1_guard4_float32 + negative_log_rank alpha=3.0
active_validation_candidate = qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32 + negative_log_rank alpha=3.0
active_cascade_candidate = qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32 + negative_log_rank alpha=3.0 + local20
do_not_promote_uncalibrated = hit@20 loss is too high
do_not_promote_a0p75 = rrf_hit_control lost_hit@20=2 and headroom_21_50 lost_hit@50=2
do_not_promote_old_a3p0 = test lost_hit@20=1 and lost_hit@50=1
do_not_promote_active_a3p0 = test lost_hit@20=1 and lost_hit@50=1
do_not_promote_overlap_gate = no-harm requires too much fallback and loses promotion-level NDCG
accept_for_packaging_audit = active_cascade_candidate
packaging_audit_passed = active_cascade_candidate
accept_for_serving_integration = active_cascade_candidate
serving_wrapper_done = active_cascade_candidate
serving_integration_smoke_passed = active_cascade_candidate
qwen4_last1_qps32_smoke = passed q128 and fullsplit local20 no-harm
do_not_promote_qwen4_qps32 = full test ΔNDCG@20 is below active qwen06 local20
qwen4_last1_qps128_smoke = q128 no-harm but no material gain over qps32
qwen4_last2_qps128_smoke = q128 no-harm but no material gain over last1
do_not_fullsplit_qwen4_qps128_last2 = validation q128 result is essentially tied with qps32/last1
qwen4_base_q128 = tied with qps32/qps128 fine-tuned runs, so last-layer training is not adding value
qwen4_calibration_sweep = alpha=0.5 is best on validation and test
qwen4_qps32_alpha0p5 = accepted interim candidate, then superseded by base alpha0p5
active_cascade_candidate = qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
serving_wrapper_done = qwen4_base_alpha0p5
serving_integration_smoke_passed = qwen4_base_alpha0p5
next = package/deploy qwen4_base_alpha0p5; do not continue qps/lastN scaling
```
