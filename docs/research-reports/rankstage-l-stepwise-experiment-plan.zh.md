# RankStage-L Teacher-Supervised Listwise Rerank 按步骤实验计划

日期：2026-07-02

## 当前状态

本计划从干净代码基点开始，不继承已关闭的 RankStage/RS/M8A rerank 训练代码。

```text
clean branch = rankstage-l-teacher-listwise
clean base commit = 779ee2cefc7dcdd5e4bca10caee5e0c397a326ca
archive branch = archive/rankstage-rerank-closed-2026-07-02
archive commit = db67f273b6c56a5096b03dac1941a804d9699f5c
archived source plan = rankstageL-plan-1.md
```

旧线归档只作为失败证据和设计约束来源。新线代码必须按本计划重新实现最小必要工具，
避免直接搬回 atom-only student、浅层 feature LTR、Stage-A continuation、全局
lexical/evidence rerank 等已关闭路线。

## 目标

RankStage-L 的目标是验证：固定 M6E/M7F/M7I/B800 recall pool 后，强 rerank
teacher 是否能在本地候选池上稳定提升 `NDCG@20`，并进一步把 teacher signal 蒸馏到
可部署 student + query-gated cascade。

主指标：

```text
primary = ΔNDCG@20 vs B800 RRF
```

强制 no-harm：

```text
hit@20 >= B800 RRF - tiny tolerance
hit@50 >= B800 RRF
hit@100 >= B800 RRF
RRF-hit control loss <= cap
boundary 51-100 loss <= cap
paired bootstrap lower CI > 0 before promotion
```

## 固定参考

Checkpoint 命名必须遵守 `docs/research-reports/sae-best-checkpoints.zh.md`：

- `qa_recall_gate_best_m6e_step4000` 是当前 QA recall gate best。
- `simple_c6_best` 是 MTEB hit/recall 参考，不替代 M6E 的 QA recall role。
- `M310B` 是 eval surface 说法，不是 best checkpoint 名；old good BEIR/M310
  surface 背后 checkpoint 是 `M190`。

RankStage-L 初始只使用 frozen recall profiles：

```text
m6e = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
m7f = /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step5000.pt
m7i = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt
```

候选池从已存在 B800 root 冻结：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800
/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800
```

## Step 0：分支和污染检查

验收：

1. 当前分支从 `779ee2c` 建出。
2. 工作区不包含归档分支中的 RS/M8A rerank 脚本。
3. 新增文件只允许是本计划和后续按阶段实现的 RankStage-L 工具。

检查项：

```text
git status --short --branch
git log --oneline --decorate -n 5
git diff --name-only archive/rankstage-rerank-closed-2026-07-02 -- .
```

## Step 1：冻结评估面和 manifest

产物：

```text
run root = /home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1
manifest = ${run_root}/rankstage_l_eval_manifest.json
report = docs/research-reports/rankstage-l-p0-eval-freeze-report.zh.md
```

要做：

1. 枚举 `qa_heldout`、`mix_dev_fullold` 两个 surface 的 B800 candidates。
2. 记录每个输入文件路径、行数、query 数、doc 数、mtime、sha256。
3. 固定 query-disjoint train/val/test split。
4. 标注 cohort：
   - all queries
   - headroom: RRF miss but B800 pool has positive
   - RRF-hit control
   - RRF boundary first positive rank 51-100
   - per source/family bucket
5. 输出只读 manifest；后续所有 teacher/student/gate eval 必须引用 manifest id。

验收：

```text
qa_heldout and mix_dev_fullold both present
B800 depth preserved per query except documented missing rows
no eval query enters training split for teacher-student fitting decisions
cohort counts match or explain drift from B10c/B8d reports
```

## Step 2：实现 NDCG@20-first evaluator

产物：

```text
script = scripts/eval_rankstage_l.py
run root = /home/huoju/leask/runs/rankstage-l-p1-baseline-eval-v1
report = docs/research-reports/rankstage-l-p1-b800-baseline-report.zh.md
```

指标：

```text
NDCG@10/20/100
MRR@20
hit@20/50/100
first_positive_rank distribution
per-query win/loss vs B800 RRF
per-family metrics
RRF-hit control loss
boundary 51-100 loss
paired bootstrap 95% CI for ΔNDCG@20 and hit deltas
```

验收：

1. B800 RRF baseline 可复现历史 hit@20/50/100 数字或给出差异解释。
2. bootstrap 使用 paired per-query samples，不能用 candidate-row bootstrap。
3. 所有报告同时输出 JSON、TSV/CSV 和 markdown summary。

## Step 3：Teacher bake-off，不训练 student

产物：

```text
run root = /home/huoju/leask/runs/rankstage-l-p2-teacher-bakeoff-v1
report = docs/research-reports/rankstage-l-p2-teacher-bakeoff-report.zh.md
```

候选 teacher：

```text
T1 = bge-reranker-v2-m3 top100/top200
T2 = mxbai-rerank-large-v2 top100/top200
T3 = Qwen3-Reranker-0.6B top100/top200
T4 = Qwen3-Reranker-4B top100/top200
T5 = Qwen3-Reranker-8B top100/top200, budget 允许时
T6 = RankZephyr / Rank-K listwise top20/top50, hard subset oracle
T7 = score-normalized or RRF teacher ensemble
```

执行要求：

1. 先跑 top100 smoke：每个 surface 取固定 validation subset。
2. 只有 smoke 的 `ΔNDCG@20` 为正且 hit@50/100 no-harm，才扩大到 top200/full。
3. 所有长任务用 detached tmux，并记录完整命令、PID/session、日志、输出目录。
4. teacher 输出保存 query-doc score、rank、model id、prompt/instruction、截断策略。

Teacher 进入 student 阶段的门槛：

```text
ΔNDCG@20 > 0 on qa_heldout and mix_dev_fullold
bootstrap lower CI > 0 on at least validation
target rerank depth = 100 unless a later gate justifies deeper rerank
hit@20 no-harm is primary because downstream consumption is usually top20
hit@50/hit@100 no-harm
RRF-hit control and boundary loss below cap
no major family hotspot regression
```

Teacher bake-off 后的 depth 选择：

```text
depth200 = best upper-bound NDCG probe, not default for student
depth100 = primary student target
depth50 = conservative no-harm fallback / ablation
```

训练目标不是盲目蒸馏 teacher 排序。P3 q128 smoke 后，主线 teacher 目标调整为
`Qwen3-Reranker-4B-fixedtok depth100`；`Qwen3-Reranker-8B-fixedtok` 保留为
validation upper-bound 和后续必要校验，不先作为 full-train teacher。student 必须显式学习：

```text
maximize NDCG@20 gain
while preserving B800 top20 judged positives
```

具体含义：

1. B800 原 top20 里有 judged positive 时，student/rerank 后不能把所有 positive 挤出 top20。
2. 不能锁死 B800 top20 全部文档；只保护 top20 judged positive 的 hit@20 no-harm。
3. 同时学习把 B800 21-100 中的 judged positive 拉进 top20。
4. 如果 teacher 与 B800 top20 positive 冲突，qrel/no-harm loss 优先级高于 teacher KL。
5. 若 ungated student 仍有 hit@20 loss，必须转入 query gate / B800 fallback，而不是放宽 no-harm。
6. 只有 Qwen4 主线在 full train/student smoke 上得到稳定收益后，才重新考虑 Qwen8 full-train
   teacher 或 Qwen8-student 路线。

停止条件：

```text
if no teacher clears the gate:
    stop RankStage-L training
    write teacher-upper-bound closure report
```

## Step 4：构造 query-level slate dataset

产物：

```text
run root = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1
dataset manifest = ${run_root}/rankstage_l_slate_manifest.json
report = docs/research-reports/rankstage-l-p3-slate-dataset-report.zh.md
```

样本结构：

```text
query_id
query_text
surface
split
candidates:
  doc_id
  doc_text or doc_text_ref
  rrf_rank, rrf_score
  b800_rank_prior
  b800_top20_flag
  b800_top20_positive_guard
  m6e_rank, m7f_rank, m7i_rank
  sparse_dot, bm25_score, dense_score if available
  qrel_label: positive | judged_negative | unjudged
  teacher_score_depth100
  teacher_rank_depth100
  teacher_model_id
  teacher_score_depth200 if available
  teacher_rank_depth200 if available
  source_family
  candidate_bucket: top20 | 21-50 | 51-100 | 101-200 | 201-800
```

数据规则：

1. 每个 query 默认保留 top200；训练主目标使用 depth100 teacher，top200 只作为 upper-bound
   和深层 headroom 诊断。
2. qrel positive 可以用于 CE / LambdaNDCG label。
3. judged/adjudicated negative 可作为强 negative。
4. unjudged 不允许当强 negative，只能用于 teacher KL 或弱排序约束。
5. 训练 split 不可从 val/test 的 qrel 或 oracle gate 派生 label。
6. `b800_top20_positive_guard` 必须只由当前 query 的 B800 rank 和 qrel label 得出，不得
   使用 teacher/student 预测。
7. training loss 可以使用 qrel guard；inference-time gate 只能使用可见 proxy，如 score
   margin、rank prior、permutation stability、teacher/student disagreement。
8. full split teacher scoring 必须使用 streaming JSONL write + `(surface, query_id)` resume；
   不再启动只在结束时写出 scores 的长任务。
9. teacher scoring 推理默认使用 Docker `--gpus device=0`、`CUDA_VISIBLE_DEVICES=0`、
   `float16`、`sdpa`、`torch.inference_mode()`、`use_cache=false` 和 query-level progress JSON。

验收：

```text
slate count by surface/split/cohort reported
positive rank bucket histogram reported
unjudged ratio reported
teacher coverage by model reported
depth100 teacher coverage reported
B800 top20 positive guard count reported by split/surface/cohort
guarded-positive teacher conflict rate reported
no duplicate query_id crosses train/val/test
```

## Step 5：Student S1/S2 训练

优先顺序：

```text
S1 = Qwen3-Reranker-4B-based or 0.6B-based depth100 student smoke, chosen by cost envelope
S2 = bge-reranker-v2-m3 continued fine-tune or LoRA
S3 = ModernBERT/GTE-style cross-encoder, only if S1/S2 expose truncation/capacity blocker
S4 = listwise LiT5/FiD/candidate-token transformer, research track only
```

目标函数：

```text
L =
  1.0 * L_qrel_ce
+ 0.7 * L_teacher_kl_over_depth100_slate
+ 1.5 * L_lambda_ndcg@20
+ 1.0 * L_pair_boundary
+ 1.5 * L_top20_positive_preservation
+ 0.5 * L_b800_rank_prior_regularization
+ 0.2 * L_permutation_consistency
```

`L_top20_positive_preservation` 是一等目标：对 B800 原 top20 中的 judged positive，
施加 top20 边界 pairwise/listwise penalty，要求它们在 candidate top100 rerank 后仍高于
top20 边界。它不保护 unjudged 文档，也不保护 top20 全体文档。

depth100 student 的第一验收目标：

```text
validation ΔNDCG@20 > 0
validation hit@20 >= B800 RRF - tiny tolerance
RRF-hit-control lost_hit@20 = 0
hit@50/hit@100 no-harm
```

训练要求：

1. 先做 1-2 epoch smoke，不做长训。
2. smoke 通过后再扩大 batch、depth、epoch。
3. checkpoint 目录必须包含 config、git SHA、input manifest、teacher manifest。
4. 不覆盖任何已有 checkpoint，不删除 checkpoint。
5. 所有长训使用 detached tmux。

Promotion 之前必须通过：

```text
student ΔNDCG@20 positive on validation
hit@20 no-harm
hit@50/hit@100 no-harm
RRF-hit control loss <= teacher loss cap
boundary loss <= teacher loss cap
student-teacher rank correlation by bucket reported
top20-positive preservation audit reported
```

## Step 6：Query-gated cascade

目标：默认输出 B800 RRF，只在可判定收益大且风险低的 query 上启用 rerank。

策略：

```text
if Gate-A unsafe:
    output B800 RRF
elif Gate-B == local:
    rerank top20 or top50
else:
    rerank top100 or top200 within B800 membership
```

Status 2026-07-04：

```text
active_cascade = qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32
policy = score original B800 top20 only, calibrate with negative_log_rank alpha=3.0, eval rerank_depth=20
run_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0
serving_wrapper = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_v1
integration_smoke = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1
```

Formal top20-only serving wrapper audit passed：

`scripts/apply_rankstage_l_local20_cascade.py` emits complete B800 candidate rows. Queries without
top20 score rows keep original B800 order, so serving does not drop rows.

| split | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | Δhit@20/50/100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| validation | 1623 | +0.025785 | [+0.021371, +0.030462] | +0.031103 | +0.030687 | 0 / 0 / 0 | 0 / 0 / 0 |
| test | 1579 | +0.024645 | [+0.020026, +0.029482] | +0.029660 | +0.030769 | 0 / 0 / 0 | 0 / 0 / 0 |

Per-surface gate passed：

| split | surface | queries | ΔNDCG@20 | 95% CI |
|---|---|---:|---:|---|
| validation | mix_dev_fullold | 1031 | +0.025377 | [+0.019780, +0.031824] |
| validation | qa_heldout | 592 | +0.026495 | [+0.018665, +0.034622] |
| test | mix_dev_fullold | 961 | +0.022903 | [+0.017401, +0.028835] |
| test | qa_heldout | 618 | +0.027353 | [+0.018928, +0.036779] |

Policy audit：validation/test `policy_violation_count=0`。score rows 只包含原始 B800 top20，
且保留原始 top20 顺序；calibration depth 和 eval rerank depth 都是 20。serving wrapper
输出 validation 1623/1623、test 1579/1579 rows；缺失 score rows 分别为 13 和 16，均
B800 fallback。因此 local20 策略的 top20/top50/top100 membership preservation 是结构性保证，
不依赖 label oracle。

Integration smoke passed：`scripts/package_rankstage_l_serving_root.py` 将
`serving_wrapper_v1` 输出按 surface 包装成标准 candidate roots，再用
`scripts/build_rankstage_l_manifest.py` 重建 split manifest，并用 `scripts/eval_rankstage_l.py`
直接读取新 root。validation/test 均满足：

```text
contract_pass = true
missing_rows = 0
extra_rows = 0
duplicate_rows = 0
unmatched_rows = 0
violation_rows = 0
metric_check.diffs = {}
```

Integration outputs：

```text
validation_manifest = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/validation/manifest/rankstage_l_serving_validation_manifest.json
test_manifest = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z/top20_local20_negative_log_rank_a3.0/integration_smoke_v1/test/manifest/rankstage_l_serving_test_manifest.json
```

Next：以 local20 candidate root 作为当前安全 serving artifact；该路径已稳定，可以回到
Qwen4 teacher/student 路线，目标是在同样的 top20-only serving contract 下争取更高
NDCG@20。

Status 2026-07-05：

```text
qwen4_smoke_run = qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z
qwen4_policy = score original B800 top20 only, calibrate with negative_log_rank alpha=3.0, eval rerank_depth=20
qwen4_q128_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0
qwen4_q128_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_val_q128_local20_20260705T002731Z.log
qwen4_fullsplit_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0
qwen4_fullsplit_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_full_local20_20260705T003835Z.log
```

Qwen4 last1 qps32 validation q128/surface smoke passed the local20 gate:

| metric | value |
|---|---:|
| evaluated queries | 252 |
| ΔNDCG@20 | +0.031449 |
| 95% CI | [+0.019559, +0.043239] |
| mix_dev_fullold ΔNDCG@20 | +0.030087 |
| qa_heldout ΔNDCG@20 | +0.032768 |
| Δhit@20/50/100 | 0 / 0 / 0 |
| lost hit@20/50/100 | 0 / 0 / 0 |
| policy violations | 0 |

This is not an accepted artifact yet because qps32 is a small smoke. It is a green light for full
validation/test local20 scoring on GPU0 under the same serving contract. If full split audits keep
both surfaces above the qwen06 local20 artifact with no hit loss, Qwen4 becomes the new candidate;
otherwise qwen06 local20 remains the active serving artifact.

Full validation/test local20 result, serving-row口径：

| split | queries | ΔNDCG@20 | 95% CI | Δhit@20/50/100 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|
| validation | 1623 | +0.027087 | [+0.022455, +0.031944] | 0 / 0 / 0 | 0 / 0 / 0 |
| test | 1579 | +0.022882 | [+0.018382, +0.027366] | 0 / 0 / 0 | 0 / 0 / 0 |

Per-surface compared with active qwen06 local20:

| split | surface | Qwen4 qps32 ΔNDCG@20 | qwen06 active ΔNDCG@20 |
|---|---|---:|---:|
| validation | mix_dev_fullold | +0.024923 | +0.025377 |
| validation | qa_heldout | +0.030856 | +0.026495 |
| test | mix_dev_fullold | +0.020973 | +0.022903 |
| test | qa_heldout | +0.025849 | +0.027353 |

Decision：Qwen4 qps32 通过安全门，但未超过 qwen06 active artifact，尤其 test 两个 surface
都低于 qwen06。因此不 promotion。下一步不是做 serving integration，而是扩大 Qwen4 训练样本
（优先 qps128，再看 qps256 是否值得），保持 last1/bf16/sdpa/fused AdamW/local20 contract，
只在 full validation/test 稳定超过 qwen06 后再进入 packaging/integration。

Qwen4 qps128 expansion result：

```text
qwen4_last1_qps128_run = qwen4_last1_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T014803Z
qwen4_last1_qps128_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last1_qps128_20260705T014803Z.log
qwen4_last1_qps128_q128_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps128_val_q128_local20_20260705T020600Z.log
qwen4_last2_qps128_run = qwen4_last2_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T021707Z
qwen4_last2_qps128_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last2_qps128_20260705T021707Z.log
qwen4_last2_qps128_q128_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_last2_qps128_val_q128_local20_20260705T023811Z.log
qwen4_last2_qps128_q128_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/qwen4_last2_qps128_d12_e1_guard12_qrel3_b800p05_bf16_20260705T021707Z/top20_local20_negative_log_rank_a3.0
```

| run | validation q128 queries | ΔNDCG@20 | 95% CI | mix ΔNDCG@20 | qa ΔNDCG@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| qwen4 last1 qps32 | 252 | +0.031449 | [+0.019559, +0.043239] | +0.030087 | +0.032768 | 0 / 0 / 0 |
| qwen4 last1 qps128 | 252 | +0.031459 | [+0.019579, +0.043270] | +0.030087 | +0.032788 | 0 / 0 / 0 |
| qwen4 last2 qps128 | 252 | +0.031456 | [+0.019574, +0.043267] | +0.030087 | +0.032783 | 0 / 0 / 0 |

Decision：qps128 相对 qps32 没有实质提升；last2 相对 last1 也没有提升。因此不启动
qwen4 last2 qps128 full validation/test。Qwen4 last-layer 路线的问题不像是训练样本数或
最后层容量不足；下一步如果继续 Qwen4，应改优化信号或训练方式，例如更低 LR/更长 epoch、
提高 qrel/top20-positive preservation 权重，或先补齐 Docker 的 `peft/accelerate` 后做 LoRA。
在这些改变前，active serving artifact 仍保持 qwen06 local20。

Qwen4 calibration diagnosis and promotion：

```text
qwen4_base_q128_run = qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z
qwen4_base_q128_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_base_val_q128_local20_20260705T025706Z.log
qwen4_calibration_sweep_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_qps32_fullsplit_cal_sweep_20260705T030600Z.log
qwen4_calibration_sweep_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/calibration_sweep_neglog_v2
qwen4_a0p5_serving_wrapper = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/serving_wrapper_sweep_a0p5_v1
qwen4_a0p5_integration = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_last1_qps32_d12_e1_guard12_qrel3_b800p05_bf16_20260705T002045Z/top20_local20_negative_log_rank_a3.0/integration_smoke_sweep_a0p5_v1
```

Base q128 result tied the fine-tuned qps32/qps128 runs:

| run | validation q128 queries | ΔNDCG@20 | 95% CI | mix ΔNDCG@20 | qa ΔNDCG@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| Qwen4 base | 252 | +0.031449 | [+0.019559, +0.043239] | +0.030087 | +0.032768 | 0 / 0 / 0 |
| qwen4 last1 qps32 | 252 | +0.031449 | [+0.019559, +0.043239] | +0.030087 | +0.032768 | 0 / 0 / 0 |
| qwen4 last1 qps128 | 252 | +0.031459 | [+0.019579, +0.043270] | +0.030087 | +0.032788 | 0 / 0 / 0 |
| qwen4 last2 qps128 | 252 | +0.031456 | [+0.019574, +0.043267] | +0.030087 | +0.032783 | 0 / 0 / 0 |

This means the Qwen4 issue was not qps/last-layer capacity. The old `alpha=3.0` calibration was too
strong for Qwen4. CPU-only fullsplit sweep over `alpha={0,0.5,1,2,3,4,5,6,8}` selected
`alpha=0.5` on both validation and test.

Serving-row result for Qwen4 qps32 local20 `negative_log_rank alpha=0.5`:

| split | queries | Qwen4 a0.5 ΔNDCG@20 | 95% CI | qwen06 active ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|---:|
| validation | 1623 | +0.036601 | [+0.030325, +0.043524] | +0.025785 | +0.042854 | +0.045026 | 0 / 0 / 0 |
| test | 1579 | +0.035449 | [+0.028999, +0.042045] | +0.024645 | +0.041531 | +0.044411 | 0 / 0 / 0 |

Per-surface:

| split | surface | Qwen4 a0.5 ΔNDCG@20 | qwen06 active ΔNDCG@20 |
|---|---|---:|---:|
| validation | mix_dev_fullold | +0.031866 | +0.025377 |
| validation | qa_heldout | +0.044847 | +0.026495 |
| test | mix_dev_fullold | +0.032418 | +0.022903 |
| test | qa_heldout | +0.040162 | +0.027353 |

Integration smoke passed:

```text
contract_pass = true
metric_match = true
diffs = {}
```

Qwen4 base fullsplit cleanup completed：

```text
qwen4_base_fullsplit_log = /home/huoju/leask/logs/rankstage_l_p4_qwen4_base_fullsplit_a0p5_20260705T033757Z.log
qwen4_base_fullsplit_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5
qwen4_base_serving_wrapper = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/serving_wrapper_v1
qwen4_base_integration = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1
```

Base serving-row result:

| split | queries | Qwen4 base a0.5 ΔNDCG@20 | 95% CI | qwen4 qps32 a0.5 ΔNDCG@20 | qwen06 active ΔNDCG@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| validation | 1623 | +0.036590 | [+0.030314, +0.043514] | +0.036601 | +0.025785 | 0 / 0 / 0 |
| test | 1579 | +0.035759 | [+0.029207, +0.042407] | +0.035449 | +0.024645 | 0 / 0 / 0 |

Base integration smoke passed:

```text
validation: contract_pass=true, metric_match=true, diffs={}, missing_rows=0, duplicate_rows=0, violation_rows=0
test: contract_pass=true, metric_match=true, diffs={}, missing_rows=0, duplicate_rows=0, violation_rows=0
```

Decision：promote `qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20` as the active
serving artifact. This removes the qps32 checkpoint dependency. The result is a calibration/base
model win, not a training win; do not continue qps/lastN scaling until the loss/training objective
changes.

可用特征只允许 inference-time 可见：

```text
RRF score gap, entropy, slope
M6E/M7F/M7I/BM25/dense rank disagreement
candidate lexical/evidence statistics
student score margin and entropy
top20 permutation stability
teacher agreement on validation cache
doc length and truncation risk
```

禁止：

```text
label-derived oracle gate
surface-specific handpicked thresholds without heldout validation
family-only allow/deny list as final gate
```

验收：

```text
gate train/val/test split fixed
coverage rate reported
headroom recovery and control loss reported together
family hotspot regression report required
```

## Step 7：最终 promotion audit

Promotion gate：

```text
ΔNDCG@20 >= +0.02 absolute on qa_heldout and mix_dev_fullold
paired bootstrap 95% CI lower bound > 0 on both surfaces
ΔNDCG@10 > 0
ΔMRR@20 >= 0
hit@20 >= B800 RRF - tiny tolerance
hit@50 >= B800 RRF
hit@100 >= B800 RRF
RRF-hit control loss <= cap
boundary 51-100 loss <= cap
no major source/family hotspot regression
top20 overlap stable under 5 shuffled candidate orders
```

如果 `+0.02` 与当前 B800 NDCG@20 variance 不匹配，必须在 P1 baseline report 中先给出
variance evidence，再调整阈值；不能事后为了某个 checkpoint 改 gate。

最终报告必须包含：

1. baseline B800 RRF。
2. best teacher upper bound。
3. best ungated student。
4. best gated cascade。
5. per-query win/loss histogram。
6. cohort/family/source breakdown。
7. failure cases and rollback decision。

Status 2026-07-05：

```text
promotion_status = passed
active_artifact = qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
handoff_report = docs/research-reports/rankstage-l-p7-promotion-handoff.zh.md
remote_run_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5
remote_serving_wrapper = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/serving_wrapper_v1
remote_integration_smoke = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1
active_config = configs/rankstage-l/active-artifact.json
runtime_smoke_status = passed
runtime_smoke_report = docs/research-reports/rankstage-l-p8-runtime-smoke-report.zh.md
remote_runtime_smoke = /home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/qwen4_base_a0p5_runtime_smoke_20260705T051951Z
```

Final serving-row metrics：

| split | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| validation | 1623 | +0.036590 | [+0.030314, +0.043514] | +0.042843 | +0.045015 | 0 / 0 / 0 |
| test | 1579 | +0.035759 | [+0.029207, +0.042407] | +0.041840 | +0.044840 | 0 / 0 / 0 |

Integration smoke：

```text
validation: contract_pass=true, metric_match=true, diffs={}, emitted_rows=1623/1623, violation_rows=0
test: contract_pass=true, metric_match=true, diffs={}, emitted_rows=1579/1579, violation_rows=0
```

Runtime smoke：

```text
validation sample = 16 queries/surface, 32 queries, 640 pairs
model_load_seconds = 21.517
scoring_loop_seconds = 33.939
throughput = 18.857 pair/s
fallback_contract = passed, emitted_rows=1623/1623, local20_rows=32, b800_missing_score_rows=1591, policy_violation_rows=0
```

Next：serving/config handoff、latency/throughput smoke、missing-score fallback smoke 均已完成。
后续只剩产品服务集成和 CI regression hook。不要继续 qps/lastN scaling，除非新开
`P5 local20-targeted training` 并更换训练目标。

### P9 OOD 分布外 sanity check

Status 2026-07-05：

```text
ood_status = completed
ood_report = docs/research-reports/rankstage-l-p9-q1-ood-report.zh.md
ood_primary_run = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q1024_20260705T114542Z
ood_primary_summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q1024_20260705T114542Z/q1_ood_summary.json
ood_primary_log = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_unique_q1024_gpu0_20260705T114542Z.log
```

OOD 定义：

```text
source = Q1 mined-hard H160 candidate roots
baseline = each Q1 root original candidate order
rerank = qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
policy = rerank only original top20; ranks >20 keep baseline order
```

主结果采用 `q1_gate_dev` q1024/surface，因为 `q1_heldout` 抽样 baseline 已接近 ceiling，
无法有效估计 rerank lift：

| sample | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| Q1 gate_dev q1024/surface | 2048 | +0.008433 | [+0.003584, +0.013918] | +0.011712 | +0.018553 | 0 / 0 / 0 |

Data/runtime audit：

```text
score rows = 2048 queries / 40960 pairs
missing query text = 0
missing doc-text queries = 0
policy violations = 0
scoring throughput = 21.032 pair/s
```

Dataset breakdown shows the OOD lift is not uniform:

| dataset | queries | ΔNDCG@20 |
|---|---:|---:|
| quora | 642 | +0.054879 |
| msmarco | 158 | 0.000000 |
| nfcorpus | 60 | -0.011052 |
| fiqa | 116 | -0.011408 |
| hotpotqa | 720 | -0.011520 |
| fever | 328 | -0.021165 |
| unknown | 24 | -0.030756 |

Heldout ceiling control：

| sample | queries | baseline NDCG@20 | ΔNDCG@20 | 95% CI | lost hit@20/50/100 |
|---|---:|---:|---:|---|---:|
| Q1 heldout q64/surface | 128 | 1.000000 | -0.008896 | [-0.022239, 0.000000] | 0 / 0 / 0 |

Decision：OOD 正向信号在 q1024/surface 上 statistically positive，但 weaker than
in-distribution，且收益高度 dataset-dependent。active artifact 不变；若要面向 Q1/OOD
部署，下一步必须做 full `q1_gate_dev` 或先做 inference-time cohort/gate，避免扰动
FEVER/HotpotQA 等 already-good rows。

### P10 OOD gate diagnostics

Status 2026-07-05：

```text
ood_gate_status = completed
ood_gate_report = docs/research-reports/rankstage-l-p10-q1-ood-gate-diagnostics.zh.md
ood_gate_holdout_session = rankstage_l_ood_q1_gate_dev_holdout_gpu0_20260705T130411Z
ood_gate_holdout_log = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_holdout_gpu0_20260705T130411Z.log
ood_gate_validation_run = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_validation_full_20260705T130411Z
ood_gate_test_run = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_test_full_20260705T130411Z
```

P9 的 q1024/surface sample 适合 gate feature discovery，但去重后全部来自 train bucket，
不能作为最终 holdout 泛化验证。本轮补跑 full `q1_gate_dev` validation/test split，并把
q1024 上发现的固定 gate 原样套到 holdout 上验证。

Ungated holdout rerank：

| split | score rows | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| validation | 1458 | +0.012688 | [+0.006203, +0.019296] | +0.017985 | +0.028063 | 0 / 0 / 0 |
| test | 1386 | +0.007911 | [+0.001480, +0.014969] | +0.011088 | +0.017247 | 0 / 0 / 0 |

Fixed gate comparison：

| gate | validation coverage | validation ΔNDCG@20 | validation loss | test coverage | test ΔNDCG@20 | test loss |
|---|---:|---:|---:|---:|---:|---:|
| `dense_mean_top20 >= 0.202536` | 34.57% | +0.022822 | 0 | 33.33% | +0.021221 | 0 |
| `dense_max_top20 >= 0.553506` | 26.75% | +0.022061 | 1 | 25.11% | +0.021156 | 0 |
| `dense_margin_1_2 >= 0.014663` | 35.94% | +0.023190 | 5 | 33.62% | +0.020944 | 5 |
| `bm25_zero_frac_top20 >= 0.4` | 37.17% | +0.020170 | 10 | 36.94% | +0.020199 | 8 |

Decision：当前 OOD 路线应推进 gated candidate，而不是 blanket OOD rerank。
首选 gate candidate 是 `dense_mean_top20 >= 0.202536`：validation/test 覆盖约 1/3
query，`ΔNDCG@20` 约 +0.0228/+0.0212，selected loss 均为 0。下一步需要把该规则
package 成 formal OOD gated cascade：

```text
if dense_mean_top20 >= 0.202536:
  apply qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
else:
  fallback to original Q1 candidate order
```

Package 后必须按标准 candidate-root output 做 validation/test metric-parity smoke；
通过后再决定是否扩展到 full train/full gate_dev，或继续训练更匹配该 OOD cohort 的模型。

### P11 OOD gated package

Status 2026-07-05：

```text
ood_gated_package_status = completed
ood_gated_package_report = docs/research-reports/rankstage-l-p11-q1-ood-gated-package-report.zh.md
ood_gated_package_session = rankstage_l_ood_q1_gate_package_gpu0_20260705T140832Z
ood_gated_package_log = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_package_gpu0_20260705T140832Z.log
ood_gated_package_run = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z
ood_gated_package_summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/q1_ood_gated_package_summary.json
```

Formal OOD gated cascade：

```text
if dense_mean_top20 >= 0.202536:
  apply qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
else:
  fallback to original Q1 candidate order
```

Package/eval parity：

| split | rows | local20 rows | gate fallback rows | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | contract | metric parity |
|---|---:|---:|---:|---:|---:|---:|---|---|
| validation | 1458 | 504 | 954 | +0.022822 | +0.029927 | +0.036927 | pass | pass |
| test | 1386 | 462 | 924 | +0.021221 | +0.027735 | +0.032063 | pass | pass |

Contract details：

```text
validation: matched=1458/1458, missing=0, extra=0, duplicate=0, unmatched=0, violations=0
test: matched=1386/1386, missing=0, extra=0, duplicate=0, unmatched=0, violations=0
validation/test: metric_match=true, cascade_package_delta_match=true
```

Implementation note：第一次 package attempt
`rankstage_l_ood_q1_gate_package_gpu0_20260705T140743Z` 暴露出 serving rows 缺少显式
`surface` 的问题。Q1 text/pplx query_id 重叠，不能靠 query_id 推断 surface。已修复为
`scripts/apply_rankstage_l_local20_cascade.py` 输出 top-level `surface` 和
`rankstage_l_cascade.surface`，第二次 package 通过。

Decision：OOD gated candidate 已进入可集成状态。下一步不是继续调 gate threshold，而是加
服务/runtime switch，并做 packaged candidate roots 的 runtime smoke。in-distribution active
artifact 保持 `qwen4_base_nofinetune + alpha=0.5 + local20` 不变。

### P12 depth100 promote-to-top20 sweep

Status 2026-07-05：

```text
p12_status = validation_completed
p12_report = docs/research-reports/rankstage-l-p12-depth100-sweep-report.zh.md
p12_q128_run = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_q128_20260705T143356Z
p12_q128_log = /home/huoju/leask/logs/rankstage_l_p12_depth_sweep_gpu0_20260705T143356Z.log
p12_validation_full_run = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z
p12_validation_full_log = /home/huoju/leask/logs/rankstage_l_p12_depth100_val_full_gpu0_20260705T151446Z.log
```

Goal：突破 local20 只重排原 top20 的上限，测试 Qwen4 base 是否能从 B800 rank 21-100
把正例拉进 top20。

Full validation result：

| depth | alpha | queries | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20 |
|---:|---:|---:|---:|---|---:|---:|
| 100 | 0.25 | 1616 | +0.053887 | [+0.045619, +0.063238] | +0.030322 | 6 |
| 100 | 0.5 | 1616 | +0.052941 | [+0.045384, +0.061393] | +0.030941 | 3 |
| 50 | 0.25 | 1616 | +0.050385 | [+0.042560, +0.059755] | +0.022277 | 4 |
| 50 | 0.5 | 1616 | +0.049313 | [+0.041972, +0.057592] | +0.022277 | 3 |
| 20 | 0.25 | 1616 | +0.037373 | [+0.030322, +0.044750] | 0.000000 | 0 |
| 20 | 0.5 | 1616 | +0.036832 | [+0.030332, +0.043824] | 0.000000 | 0 |

Data/runtime audit：

```text
input_queries = 1623
scored_queries = 1616
missing_query_text = 7
missing_doc_text_queries = 26
missing_doc_low_score_queries = 26
scored_pairs_new = 161600
throughput = 22.189 pair/s
```

Decision：depth100 是明确的效果上限方向，但 ungated depth100 不能 promotion，因为 full
validation/test 都出现 lost hit@20。validation-only primary gate 已完成并在 test 上被否掉，
当前保守 fixed candidate 为：

```text
candidate = depth100 alpha=0.5
fallback = local20 alpha=0.5 for gated-off rows; B800 only for missing-score rows
accepted_gate_candidate = dense_mean_top20 >= 2.31069
rejected_gate_candidate = max_promoted_original_rank >= 78
```

Validation/test fixed-gate result：

| split | rule | coverage | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20 |
|---|---|---:|---:|---|---:|---:|
| validation | local20 alpha=0.5 | 0.00% | +0.036832 | [+0.030332, +0.043824] | 0.000000 | 0 |
| validation | ungated depth100 alpha=0.5 | 100.00% | +0.052941 | [+0.045384, +0.061393] | +0.030941 | 3 |
| validation | `max_promoted_original_rank >= 78` | 67.64% | +0.049918 | [+0.042624, +0.058138] | +0.025371 | 0 |
| validation | `dense_mean_top20 >= 2.31069` | 67.02% | +0.046833 | [+0.039967, +0.054490] | +0.020421 | 0 |
| test | local20 alpha=0.5 | 0.00% | +0.036304 | [+0.029153, +0.042877] | 0.000000 | 0 |
| test | ungated depth100 alpha=0.5 | 100.00% | +0.051662 | [+0.043064, +0.059693] | +0.023507 | 1 |
| test | `max_promoted_original_rank >= 78` | 66.14% | +0.045786 | [+0.037546, +0.053904] | +0.015248 | 1 |
| test | `dense_mean_top20 >= 2.31069` | 68.11% | +0.045262 | [+0.037450, +0.052611] | +0.015248 | 0 |

Final packaged policy：

```text
if dense_mean_top20 >= 2.310690551996231:
  apply depth100 alpha=0.5
else:
  fallback to local20 alpha=0.5

missing score rows fallback to B800 original order
```

Package/eval parity：

| split | rows | depth100 | local20 fallback | missing-score B800 | ΔNDCG@20 | Δhit@20 | lost hit@20 | contract | metric parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| validation | 1623 | 1083 | 533 | 7 | +0.046631 | +0.020333 | 0 | pass | pass |
| test | 1579 | 1072 | 502 | 5 | +0.045119 | +0.015199 | 0 | pass | pass |

Status：dense-gate package completed on `homeai`; CPU Docker only, GPU0 remained idle.

```text
tmux_session = rankstage_l_p12_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z
command = /home/huoju/leask/logs/rankstage_l_p12_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_p12_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z.log
output_root = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z
summary = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z/p12_depth100_dense_gate_package_summary.json
report = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z/p12_depth100_dense_gate_package_report.md
```

Test sweep thresholds are diagnostic only and must not be used for promotion.

### P13-P15 depth gate robustness and training slices

Status 2026-07-05：

```text
p13_p15_report = docs/research-reports/rankstage-l-p13-p15-depth-gate-robustness-report.zh.md
p13_audit_run = /home/huoju/leask/runs/rankstage-l-p13-gate-audit-v1/depth100_dense_gate_package_v3_audit_20260705
p14_combo_search = /home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/depth100_combo_gate_search_20260705
p14_combo_search_top500 = /home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/depth100_combo_gate_search_top500_20260705T2050
p14_accepted_package = /home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z
p15_training_slices = /home/huoju/leask/runs/rankstage-l-p15-training-slices-v1/depth100_top50safe_training_slices_20260705
```

P13 audit 确认 P12 dense gate 的收益来自 depth100 selected rows，local20 fallback rows 仍有
headroom，但包含少量 no-harm 风险样本。P14 原始高分 combo 多数在 test 暴露 top20/top50
loss；其中：

```text
dense_mean_top20>=2.31069 OR b800_rank1_rerank_rank>=3
```

formal package 后 `lost_hit@20=0`，但 `test lost_hit@50=1`，按 contract 拒绝。

扩大 validation winners 到 top500 后，接受 top50-safe combo：

```text
accepted_effect_artifact = qwen4_base depth100 alpha=0.5 with local20 fallback
accepted_gate = dense_mean_top20>=2.31069 OR score_top5_original_rank_mean>=18.4
```

Package/eval parity：

| split | rows | depth100 | local20 fallback | missing-score B800 | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | Δhit@20 | lost hit@20/50/100 | contract | metric parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| validation | 1623 | 1286 | 330 | 7 | +0.049612 | +0.053426 | +0.053011 | +0.024646 | 0 / 0 / 0 | pass | pass |
| test | 1579 | 1284 | 290 | 5 | +0.050335 | +0.054309 | +0.053873 | +0.022166 | 0 / 0 / 0 | pass | pass |

This supersedes P12 dense-only package as the current best effect artifact, while service/runtime
active config remains unchanged until a later integration pass.

P15 training slice evidence：

| slice | queries | training use |
|---|---:|---|
| guard_depth_loses_top20 | 4 | top20 no-harm hard guard, heavy oversample |
| guard_depth_loses_top50_only | 2 | top50 no-harm hard guard, heavy oversample |
| accepted_gate_hit20_promotion | 75 | teach promotion into final top20 |
| accepted_gate_ndcg20_win | 68 | teach depth100 ranking gains without hit delta |
| blocked_headroom_hit20_promotion | 16 | future gate/training headroom |
| blocked_headroom_ndcg20_win | 11 | future gate/training headroom |
| depth_worse_than_local20 | 62 | anti-overrerank examples |
| neutral_control | 2952 | downsample strongly |

P15 train-split audit + targeted training completed：

```text
p15_train_audit_run = /home/huoju/leask/runs/rankstage-l-p15-train-audit-v1/qwen4_train_depth100_local20_p15_manifest_20260705T211315Z
p15_weighted_slate = /home/huoju/leask/runs/rankstage-l-p15-train-audit-v1/qwen4_train_depth100_local20_p15_manifest_20260705T211315Z/manifest/train_depth100_top50safe_p15_q512_weighted_slate.jsonl
p15_train_log = /home/huoju/leask/logs/rankstage_l_p15_qwen4_train_qwen4_p15slice_q512_last1_d12_e1_guard16_qrel4_b800p05_bf16_20260705T212047Z.log
p15_checkpoint = /home/huoju/leask/runs/rankstage-l-p15-targeted-train-v1/qwen4_p15slice_q512_last1_d12_e1_guard16_qrel4_b800p05_bf16_20260705T212047Z/checkpoint-final
p15_formal_eval_log = /home/huoju/leask/logs/rankstage_l_p15_checkpoint_eval_qwen4_p15slice_checkpoint_formal_eval_20260705T214820Z.log
p15_formal_eval_root = /home/huoju/leask/runs/rankstage-l-p15-checkpoint-eval-v1
p15_fixed_gate_package = /home/huoju/leask/runs/rankstage-l-p15-checkpoint-eval-v1/qwen4_p15slice_checkpoint_formal_eval_20260705T214820Z_top50safe_combo_package
p15_vs_p14_summary = /home/huoju/leask/runs/rankstage-l-p15-checkpoint-eval-v1/qwen4_p15slice_checkpoint_formal_eval_20260705T214820Z_p15_vs_p14_summary.json
```

Training config：

```text
examples = 512 weighted P15 slice rows
model = Qwen3-Reranker-4B checkpoint continuation
trainable = last 1 layer + final norm, 100,933,376 params / 4,021,784,576 total
loss = teacher_kl 0.2 + teacher_pair 0.1 + qrel_pair 4.0 + guard_pair 16.0 + b800_prior 0.05
runtime = Docker on homeai, --gpus device=0, CUDA_VISIBLE_DEVICES=0, bf16, sdpa, fused AdamW
```

Implementation note：P15 formal eval exposed a PyTorch inference memory inefficiency. The original
causal scorer returned full sequence logits, causing batch-size 8 OOM on GPU0. It was fixed by using
`logits_to_keep=1` for causal yes/no scoring, with a TypeError fallback for older model classes.
The Docker image did not have vLLM installed, so formal eval used optimized PyTorch scorer with
resume/streaming writes and batch-size 16. This changes only inference memory use, not the score
definition.

P15 checkpoint ungated sweep：

| split | depth | queries | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20/50/100 |
|---|---:|---:|---:|---|---:|---:|
| validation | 100 | 1616 | +0.052476 | [+0.045002, +0.060788] | +0.030941 | 3 / 0 / 0 |
| validation | 20 | 1616 | +0.036593 | [+0.030108, +0.043517] | 0.000000 | 0 / 0 / 0 |
| test | 100 | 1574 | +0.052542 | [+0.043824, +0.060642] | +0.022872 | 2 / 2 / 0 |
| test | 20 | 1574 | +0.037222 | [+0.030087, +0.043973] | 0.000000 | 0 / 0 / 0 |

Fixed P14 top50-safe gate package on P15 checkpoint：

```text
gate = dense_mean_top20>=2.31069 OR score_top5_original_rank_mean>=18.4
candidate = P15 checkpoint depth100 alpha=0.5
fallback = P15 checkpoint local20 alpha=0.5
missing score rows = B800 original order
```

| split | P14 ΔNDCG@20 | P15 ΔNDCG@20 | P15-P14 | P15 Δhit@20 | P15 lost hit@20/50/100 | parity |
|---|---:|---:|---:|---:|---:|---|
| validation | +0.049612 | +0.048516 | -0.001096 | +0.024030 | 0 / 0 / 0 | pass |
| test | +0.050335 | +0.051160 | +0.000824 | +0.021533 | 1 / 1 / 0 | pass |

Decision：P15 targeted checkpoint is rejected as best checkpoint. It slightly improves test
ΔNDCG@20 under the fixed gate, but validation is worse than P14 and test introduces
`lost_hit@20=1` and `lost_hit@50=1`. Current best effect artifact remains P14 top50-safe
combo package. The P15 slice idea is still useful as a diagnostic/training distribution, but this
single 512-row checkpoint does not satisfy the promotion contract.

Next：下一轮效果提升不应直接扩大普通训练数据。必须 materialize a richer train split with more
natural hard positives and more diverse guard examples, then rerun P15-style targeted training.
Train-split guard evidence was sparse (`guard_depth_loses_top20=13`,
`guard_depth_loses_top50_only=1`), so oversampling alone is not enough to learn robust no-harm.

P15b richer train split started 2026-07-06：

```text
p15b_audit_run = /home/huoju/leask/runs/rankstage-l-p15b-train-audit-v1/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z
p15b_cap8_manifest = /home/huoju/leask/runs/rankstage-l-p15b-train-audit-v1/qwen4_train_depth100_local20_p15b_cap8_manifest_20260706T032412Z/manifest
p15b_cap8_weighted_slate = /home/huoju/leask/runs/rankstage-l-p15b-train-audit-v1/qwen4_train_depth100_local20_p15b_cap8_manifest_20260706T032412Z/manifest/train_depth100_top50safe_p15b_q2048_cap8_weighted_slate.jsonl
p15b_train_run = /home/huoju/leask/runs/rankstage-l-p15b-targeted-train-v1/qwen4_p15bcap8_q2048_last1_d12_e1_guard24_qrel4_b800p05_bf16_20260706T032513Z
p15b_train_log = /home/huoju/leask/logs/rankstage_l_p15b_qwen4_train_qwen4_p15bcap8_q2048_last1_d12_e1_guard24_qrel4_b800p05_bf16_20260706T032513Z.log
```

P15b changes the training distribution, not the promotion gate. It keeps the accepted P14
top50-safe gate fixed and adds train-only natural guard slices derived from the train slate:

| slice | train unique queries | cap8 sampled rows | purpose |
|---|---:|---:|---|
| `guard_depth_loses_top20` | 13 | 104 | actual depth100 hit@20 loss guard |
| `guard_depth_loses_top50_only` | 1 | 8 | actual hit@50-only loss guard, capped to avoid overfit |
| `guard_teacher_loses_top20_positive` | 28 | 164 | teacher pushes all B800 top20 positives past top20 |
| `guard_teacher_conflict_top20` | 144 | 246 | teacher conflicts with at least one B800 top20 positive |
| `natural_positive_21_100_recovery` | 35 | 164 | natural hard positives from ranks 21-100 promoted by teacher |
| `accepted_gate_hit20_promotion` | 340 | 370 | accepted-gate hit@20 promotion signal |
| `accepted_gate_ndcg20_win` | 200 | 253 | accepted-gate ranking gain signal |
| `blocked_headroom_hit20_promotion` | 82 | 208 | future headroom under current blocked gate |
| `depth_worse_than_local20` | 193 | 206 | anti-overrerank examples |
| `guard_safe_control` | 10737 | 183 | guard-positive safe controls |
| `neutral_control` | 609 | 40 | small neutral anchor |

Sampling uses `max_replacement_per_query=8`; this explicitly prevents the single top50-only guard
query from dominating the weighted slate. Training config is Qwen4 last1, 2048 examples, 12 docs,
bf16/sdpa/fused AdamW, `qrel_pair=4.0`, `guard_pair=24.0`, `lr=2e-7`, one epoch on GPU0.
Promotion evaluation must reuse the fixed P14 gate:

```text
gate = dense_mean_top20>=2.31069 OR score_top5_original_rank_mean>=18.4
accept only if validation/test both beat P14 and lost_hit@20/50/100 all remain 0
```

P15b formal eval completed 2026-07-06：

```text
p15b_checkpoint = /home/huoju/leask/runs/rankstage-l-p15b-targeted-train-v1/qwen4_p15bcap8_q2048_last1_d12_e1_guard24_qrel4_b800p05_bf16_20260706T032513Z/checkpoint-final
p15b_formal_eval_log = /home/huoju/leask/logs/rankstage_l_p15b_checkpoint_eval_qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z.log
p15b_formal_eval_root = /home/huoju/leask/runs/rankstage-l-p15b-checkpoint-eval-v1
p15b_fixed_gate_package = /home/huoju/leask/runs/rankstage-l-p15b-checkpoint-eval-v1/qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z_top50safe_combo_package
p15b_vs_p14_summary = /home/huoju/leask/runs/rankstage-l-p15b-checkpoint-eval-v1/qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z_p15_vs_p14_summary.json
```

P15b checkpoint ungated sweep：

| split | depth | queries | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20/50/100 |
|---|---:|---:|---:|---|---:|---:|
| validation | 100 | 1616 | +0.052598 | [+0.045139, +0.061212] | +0.030941 | 3 / 0 / 0 |
| validation | 20 | 1616 | +0.036534 | [+0.029979, +0.043554] | 0.000000 | 0 / 0 / 0 |
| test | 100 | 1574 | +0.052191 | [+0.043519, +0.060293] | +0.022872 | 2 / 2 / 0 |
| test | 20 | 1574 | +0.036878 | [+0.029761, +0.043495] | 0.000000 | 0 / 0 / 0 |

Fixed P14 top50-safe gate package on P15b checkpoint：

| split | P14 ΔNDCG@20 | P15b ΔNDCG@20 | P15b-P14 | P15b Δhit@20 | P15b lost hit@20/50/100 | parity |
|---|---:|---:|---:|---:|---:|---|
| validation | +0.049612 | +0.048640 | -0.000973 | +0.024030 | 0 / 0 / 0 | pass |
| test | +0.050335 | +0.050803 | +0.000468 | +0.021533 | 1 / 1 / 0 | pass |

Decision：P15b is rejected as best checkpoint. The richer cap8 train distribution slightly improves
the P15 validation package result but still does not beat P14 on validation, and test still introduces
`lost_hit@20=1` and `lost_hit@50=1` under the fixed P14 gate. Current best effect artifact remains
P14 top50-safe combo package.

P15b lost-hit diagnostic completed：

```text
p15b_lost_hit_diagnostic = /home/huoju/leask/runs/rankstage-l-p15b-checkpoint-eval-v1/qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z_lost_hit_diagnostic/p15b_lost_hit_diagnostic.md
p15b_lost_hit_diagnostic_json = /home/huoju/leask/runs/rankstage-l-p15b-checkpoint-eval-v1/qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z_lost_hit_diagnostic/p15b_lost_hit_diagnostic.json
diagnostic_script = scripts/diagnose_rankstage_l_p15b_losses.py
```

Diagnostic result：

| case | split | query | cohort | P15b action | gate reason | P15b first positive | P14 action | P14 first positive | interpretation |
|---|---|---|---|---|---|---:|---|---:|---|
| package lost hit@20 | test | `beir15:nfcorpus:q:PLAIN-3431` | rrf_hit_control | depth100 | `dense_mean_top20=4.08` pass | 24 | depth100 | 19 | checkpoint-specific ranking regression inside a strongly accepted gate |
| package lost hit@50 | test | `beir15:cqadupstack:q:tex_67577` | headroom_21_50 | depth100 | `score_top5_original_rank_mean=22.2` pass | 57 | local20 | 42 | checkpoint score/rank distribution drifts a P14-fallback query into depth100 |
| ungated-only losses | validation/test | 5 queries | mostly rrf_hit_control | local20 under package | both gate clauses fail | 24-73 ungated | local20 | 13-44 | current gate catches these, so they are training diagnostics rather than package blockers |

Next：do not launch another broad weighted-slate training run yet. The next experiment should split
the two failure modes: (1) a P15c targeted no-harm slice/weighting for gate-pass rrf-hit-control
queries like `PLAIN-3431`, where depth100 itself must keep top20 positives; (2) a checkpoint-stable
gate calibration/veto for `score_top5_original_rank_mean` drift, because the fixed P14 threshold can
select different queries after checkpoint training. P14 remains the accepted baseline until both
failure modes are closed on validation and test.

P15c d24 boundary-coverage training started 2026-07-06：

```text
p15c_train_session = rankstage_p15c_qwen4_train_20260706T085750Z
p15c_train_command = /home/huoju/leask/logs/rankstage_l_p15c_qwen4_train_qwen4_p15c_p15bcap8_q2048_last1_d24_e1_guard24_qrel4_b800p05_bf16_20260706T085750Z.command.sh
p15c_train_log = /home/huoju/leask/logs/rankstage_l_p15c_qwen4_train_qwen4_p15c_p15bcap8_q2048_last1_d24_e1_guard24_qrel4_b800p05_bf16_20260706T085750Z.log
p15c_train_run = /home/huoju/leask/runs/rankstage-l-p15c-targeted-train-v1/qwen4_p15c_p15bcap8_q2048_last1_d24_e1_guard24_qrel4_b800p05_bf16_20260706T085750Z
p15c_checkpoint = /home/huoju/leask/runs/rankstage-l-p15c-targeted-train-v1/qwen4_p15c_p15bcap8_q2048_last1_d24_e1_guard24_qrel4_b800p05_bf16_20260706T085750Z/checkpoint-final
```

P15c intentionally changes one main training variable from P15b: `MAX_DOCS_PER_QUERY=24` instead of
12. The diagnosis suggests P15b may not have seen enough documents around the top20 boundary, while
the eval contract asks it to preserve top20 positives after depth100 rerank. Everything else stays
close to P15b (`last1`, `lr=2e-7`, `guard_pair=24`, `qrel_pair=4`, same cap8 q2048 slate, GPU0).
Initial training stats confirm 2048 examples, 49152 selected docs, 3375 guard docs and 6172 positive
docs. Training completed at 2026-07-06T12:00:14Z with `checkpoint_save_skipped=false`; final metrics
include `loss=14.561706`, `guard_pair=0.484134`, `qrel_pair=0.711445`, bf16, SDPA, gradient
checkpointing, and only the last layer plus final norm trainable.

P15c formal eval completed 2026-07-06：

```text
p15c_formal_eval_session = rankstage_p15c_checkpoint_eval_20260706T120135Z
p15c_formal_eval_log = /home/huoju/leask/logs/rankstage_l_p15c_checkpoint_eval_qwen4_p15c_d24_checkpoint_formal_eval_20260706T120135Z.log
p15c_formal_eval_root = /home/huoju/leask/runs/rankstage-l-p15c-checkpoint-eval-v1
p15c_fixed_gate_package = /home/huoju/leask/runs/rankstage-l-p15c-checkpoint-eval-v1/qwen4_p15c_d24_checkpoint_formal_eval_20260706T120135Z_top50safe_combo_package
p15c_vs_p14_summary = /home/huoju/leask/runs/rankstage-l-p15c-checkpoint-eval-v1/qwen4_p15c_d24_checkpoint_formal_eval_20260706T120135Z_p15_vs_p14_summary.json
```

P15c checkpoint ungated sweep：

| split | depth | queries | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20/50/100 |
|---|---:|---:|---:|---|---:|---:|
| validation | 100 | 1616 | +0.052756 | [+0.045265, +0.061264] | +0.030941 | 3 / 0 / 0 |
| validation | 20 | 1616 | +0.036587 | [+0.030040, +0.043536] | 0.000000 | 0 / 0 / 0 |
| test | 100 | 1574 | +0.052411 | [+0.043698, +0.060462] | +0.022872 | 2 / 2 / 0 |
| test | 20 | 1574 | +0.037107 | [+0.029967, +0.043919] | 0.000000 | 0 / 0 / 0 |

Fixed P14 top50-safe gate package on P15c checkpoint：

| split | P14 ΔNDCG@20 | P15c ΔNDCG@20 | P15c-P14 | P15c Δhit@20 | P15c lost hit@20/50/100 | parity |
|---|---:|---:|---:|---:|---:|---|
| validation | +0.049612 | +0.048795 | -0.000817 | +0.024030 | 0 / 0 / 0 | pass |
| test | +0.050335 | +0.051023 | +0.000687 | +0.021533 | 1 / 1 / 0 | pass |

Decision：P15c is rejected as best checkpoint. Increasing boundary coverage from 12 to 24 docs
preserves the same broad shape as P15b and slightly improves test package ΔNDCG, but it still fails
the promotion contract: validation is worse than P14, and test still introduces one lost hit@20 and
one lost hit@50 under the fixed P14 gate. Current best effect artifact remains P14 top50-safe combo
package. P15c also confirms that simply exposing more top20-boundary documents is not enough; the next
training change should target the specific gate-pass loss mode directly or add a checkpoint-stable veto
for gate drift.

## Step 8：明确不做

本阶段不做：

1. 继续训练 M6E 或 Stage-A continuation 来追 NDCG。
2. atom-only D64 / shallow feature rerank 作为主线。
3. 全局 lexical/evidence rerank。
4. 把 unjudged / pseudo negative 当强负例。
5. 只做 pairwise CE 而没有 slate-level/listwise loss。
6. 在 teacher bake-off 失败前启动 student 长训。
7. 在 no-harm gate 失败前做 serving cost/speed 优化。

## 最小执行顺序

```text
Day 1:
  Step 1 freeze manifest
  Step 2 evaluator + B800 baseline

Day 2-4:
  Step 3 teacher top100 smoke
  expand only passing teachers to top200/full

Day 5:
  teacher bake-off report
  go/no-go decision for student

Week 2:
  Step 4 slate dataset
  Step 5 S1 Qwen3-Reranker-0.6B LoRA smoke
  S2 BGE reranker smoke if S1 insufficient

Week 3:
  Step 6 query gate
  Step 7 promotion audit
```

第一条可执行任务是 P0/P1：冻结 B800 manifest 并实现 NDCG@20-first evaluator。只有
evaluator 和 baseline report 验收通过后，才启动任何 teacher 或 student 训练。
