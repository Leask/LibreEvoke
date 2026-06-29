# Qa 下一阶段 no-harm 提升实验计划

更新时间：2026-06-25

## 结论先行

Qa 系列不应继续沿用普通 CE continuation 扫 step、LR 或 replay ratio。
最新 mix-replay 与 replay-only control 已经证明：同一 recipe 可以让 `qa_dev`
小幅上涨，但会稳定损伤 `qa_heldout`。下一阶段目标不是让训练继续下降 loss，
而是验证是否存在 **受约束的可推广增量**。

本计划排除 adapter/residual scorer 路线，避免增加 serving 与实验复杂度。

## 当前证据

已完成的 replay-only control：

```text
old3360: qa_dev SAE MRR@20 +0.003151, qa_heldout SAE MRR@20 -0.014880
old1680: qa_dev SAE MRR@20 +0.003418, qa_heldout SAE MRR@20 -0.016492
old1008: qa_dev SAE MRR@20 +0.004586, qa_heldout SAE MRR@20 -0.015963
old672:  qa_dev SAE MRR@20 +0.003811, qa_heldout SAE MRR@20 -0.014870
```

解释：

```text
1. 新增 missing-family 数据不是唯一原因。
2. 当前 simple_c6 continuation + dev-only selection 本身会产生 heldout 回退。
3. 继续 ratio sweep 或加长训练不会解决主问题。
```

## Promotion Gate v2

任何新 checkpoint 只有同时满足以下条件才能进入下一轮：

```text
hard gate:
  qa_heldout bm25_sae_model MRR@20 >= simple_c6 - 0.0005
  qa_heldout sae_model MRR@20 >= simple_c6 - 0.0020
  qa_heldout hit@20 不得显著下降

target gate:
  missing_dev bm25_sae_model MRR@20 > simple_c6
  或 target full-corpus internal-test 至少一个目标 family 有正向 NDCG/MRR，
  且其他已测目标 family 无显著回退

cost/geometry guardrail:
  不接受 high-DF concentration 或 postings_touched 明显上升的 checkpoint
```

如果一个实验只让 `qa_dev` 上升，但不满足 hard gate，结果记为 diagnostic only。

## 实验顺序

### P0. Composite Gate 复评

目的：用 Promotion Gate v2 复评已完成的 mechanism、mix-replay、replay-only
结果，建立新的对照表。

状态：无需 GPU，可以直接从已有 summary 计算。

验收：

```text
确认旧 checkpoint 均不通过 Gate v2；
输出每个 run 的 gate pass/fail 和失败项。
```

### P1. Anchored No-Harm Smoke

目的：验证 teacher-anchor / no-harm loss 能否抑制 heldout 回退。

第一轮只使用已经存在的 `r1_1` mix root，避免等待新增 embedding：

```text
train_root=/home/huoju/leask/runs/ii42-qa-missing-family-mix-replay-smoke-v1/data/r1_1/train
dev_root=/home/huoju/leask/runs/ii42-qa-missing-family-mix-replay-smoke-v1/data/r1_1/dev
init=simple_c6_best
teacher=simple_c6_best
steps=250
save/eval checkpoints=100,250
qk/dk=96/96
lr=2e-6
```

第一批 variants：

```text
tkl02:
  loss_multi_ce=1.0
  loss_teacher_kl=0.20
  loss_teacher_rank_pairwise=0.0
  loss_teacher_positive_ce=0.0
  bm25_noharm=0.0

tkl05:
  loss_multi_ce=1.0
  loss_teacher_kl=0.50
  loss_teacher_rank_pairwise=0.0
  loss_teacher_positive_ce=0.0
  bm25_noharm=0.0

tpos02_rank005:
  loss_multi_ce=1.0
  loss_teacher_kl=0.0
  loss_teacher_positive_ce=0.20
  loss_teacher_rank_pairwise=0.05
  bm25_noharm=0.0
```

第一轮先跑 `tkl02`。如果 `tkl02` 仍有明显 heldout 回退，再跑 `tkl05`
和 `tpos02_rank005`。如果 `tkl02` no-harm 通过但 target 不动，再调 target
loss 和 hard-negative objective。

验收：

```text
必须评估 simple_c6 baseline 与 candidate checkpoint:
  qa_dev_proxy_v2
  qa_heldout_fullcorpus_proxy_v2
  missing_dev
  r1_1 mix_dev

优先比较 step100、step250、best.pt。
```

执行记录，2026-06-25：

```text
v1:
  run_root=/home/huoju/leask/runs/ii42-qa-anchored-noharm-smoke-v1
  session=ii42_qa_anchored_noharm_smoke_gpu0_v1
  log=/home/huoju/leask/logs/ii42_qa_anchored_noharm_smoke_gpu0_v1.log
  variants=tkl02
  summary=/home/huoju/leask/runs/ii42-qa-anchored-noharm-smoke-v1/anchored_noharm_summary.json

v2:
  run_root=/home/huoju/leask/runs/ii42-qa-anchored-noharm-smoke-v2
  session=ii42_qa_anchored_noharm_smoke_gpu0_v2
  log=/home/huoju/leask/logs/ii42_qa_anchored_noharm_smoke_gpu0_v2.log
  variants=tkl05 tpos02_rank005
  summary=/home/huoju/leask/runs/ii42-qa-anchored-noharm-smoke-v2/anchored_noharm_summary.json
```

P1 result table, all deltas vs simple_c6 baseline:

```text
variant/checkpoint     qa_dev MRR@20        qa_heldout MRR@20     missing_dev MRR@20    mix_dev MRR@20       gate
tkl02/best             SAE +0.003017 F +0.002754  SAE -0.014799 F -0.003477  SAE -0.002659 F -0.000336  SAE +0.002867 F +0.005298  fail
tkl02/step100          SAE +0.003088 F +0.002571  SAE -0.014708 F -0.003956  SAE -0.007123 F -0.000495  SAE +0.000542 F +0.005215  fail
tkl02/step250          SAE +0.003104 F +0.002398  SAE -0.015376 F -0.004032  SAE -0.005665 F -0.000495  SAE +0.001302 F +0.005215  fail
tkl05/best             SAE +0.003017 F +0.002754  SAE -0.014799 F -0.003477  SAE -0.002659 F -0.000336  SAE +0.002867 F +0.005298  fail
tkl05/step100          SAE +0.003088 F +0.002571  SAE -0.014708 F -0.003956  SAE -0.007123 F -0.000495  SAE +0.000542 F +0.005215  fail
tkl05/step250          SAE +0.003071 F +0.002436  SAE -0.015236 F -0.003998  SAE -0.005665 F -0.000495  SAE +0.001302 F +0.005215  fail
tpos02_rank005/best    SAE +0.002946 F +0.002718  SAE -0.014552 F -0.004052  SAE -0.002659 F -0.000336  SAE +0.002867 F +0.005298  fail
tpos02_rank005/step100 SAE +0.003305 F +0.002771  SAE -0.014456 F -0.004522  SAE -0.007123 F -0.000495  SAE +0.000542 F +0.005215  fail
tpos02_rank005/step250 SAE +0.003071 F +0.002561  SAE -0.012573 F -0.003683  SAE -0.005665 F -0.000495  SAE +0.001302 F +0.005215  fail
```

P1 read:

```text
1. Light teacher KL does not change the update direction.
   tkl02 and tkl05 are effectively identical on all measured surfaces.

2. Teacher-positive + teacher-rank preservation also does not solve no-harm.
   The least bad heldout SAE regression appears at tpos02_rank005/step250
   but still misses the hard gate by a wide margin.

3. None of the anchored variants improves missing_dev fusion MRR@20.
   Target gate also fails.

4. The failure pattern is still qa_dev/mix_dev up, qa_heldout down.
   Therefore the current issue is not merely lack of teacher anchoring. The
   candidate-row distribution and final-CE update direction remain misaligned
   with heldout generalization.
```

Decision after P1:

```text
Do not promote any anchored no-harm smoke checkpoint.
Do not continue sweeping teacher_kl / teacher_positive weights on the same
r1_1 diagnostic test-qrels mix root.

Next useful work:
  prioritize P2 leakage-safe data root construction after materialization;
  or build a true heldout-proxy no-harm training/eval split where preservation
  rows are explicit old-surface ranking constraints, not just teacher regularizers
  on the same mixed rows.
```

### P2. Leakage-Safe Missing-Family 数据根

目的：等 `nq` 和 `climate-fever` PPLX materialization 完成后，构建不复用
BEIR test qrels 的训练根。

2026-06-25 计划修订：

```text
本地 BEIR source 中，当前目标 missing-family corpora
trec-covid/scidocs/cqadupstack/nq/climate-fever 只有 test qrels。
因此 P2 不能把这些 test qrels 切分成 train/dev。

P2 训练根先使用 materializer 生成的 synthetic query -> source_doc
pseudo-qrels；若某个 dataset 未来存在 official train/dev qrels，则只在
include_official_train_dev=1 时加入。BEIR test qrels 仍只做 eval。
```

约束：

```text
BEIR test qrels 只能做 eval；
qa_heldout_fullcorpus_proxy_v2 不能作为训练证据；
每个 dataset 必须写 SOURCE/TRAINING_DATA_DO_NOT_DELETE marker；
每个 train/dev/test split 必须有 manifest。
```

新增执行入口：

```text
safe split preparer:
  scripts/research_sae_qa_prepare_leakage_safe_missing_family_splits.py

wait/build wrapper:
  scripts/run_qa_p2_leakage_safe_missing_family_build_gpu0_remote.sh
```

当前 watcher：

```text
session=ii42_qa_p2_leakage_safe_missing_family_build_gpu0_v1
pid=130284
log=/home/huoju/leask/logs/ii42_qa_p2_leakage_safe_missing_family_build_gpu0_v1.log
output=/home/huoju/leask/runs/ii42-qa-p2-leakage-safe-missing-family-build-v1
status=waiting for nq/climate-fever materialization
poll_seconds=600
```

P2a quick3 机制 smoke，2026-06-25：

```text
目的：
  不等待 climate-fever 全量 materialization，先验证 leakage-safe
  synthetic_source_doc + old replay 的 anchored no-harm 机制是否还有正向信号。

scope:
  datasets=trec-covid scidocs cqadupstack
  excluded_now=nq climate-fever
  reason:
    nq full-corpus eval 在 2,681,468 docs / 64 train queries 上长时间停留在
    reading document rows；为尽快获得机制 smoke，已中断 nq/train eval，
    不删除已产出数据。

safe split:
  max_train_queries_per_dataset=64
  max_dev_queries_per_dataset=16
  train rows=192
  dev rows=48
  source_counts=synthetic_source_doc only
  test_qrels_used_for_training=false
  train/dev/test query overlap=0

candidate rows:
  trec-covid train/dev=64/16, all bm25_sae_hit
  scidocs train/dev=64/16, all bm25_sae_hit
  cqadupstack train/dev=64/16, all bm25_sae_hit

mix r1_1:
  train rows=384 = new 192 + replay 192
  dev rows=96 = new 48 + replay 48
  train row_category_counts:
    bm25_sae_hit=241, human_qrel=103, dense_miss=3,
    not_retrieved_by_controls=4, stackexchange_accepted_answer_positive=16,
    stackexchange_duplicate_question_positive=6, weak_qrel=11

build:
  run_root=/home/huoju/leask/runs/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1
  finalize_session=ii42_qa_p2a_quick3_finalize_gpu0_v1
  summary=/home/huoju/leask/runs/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/p2_build_summary.json

smoke:
  session=ii42_qa_p2a_quick3_anchored_noharm_smoke_gpu0_v1
  log=/home/huoju/leask/logs/ii42_qa_p2a_quick3_anchored_noharm_smoke_gpu0_v1.log
  output=/home/huoju/leask/runs/ii42-qa-p2a-quick3-anchored-noharm-smoke-v1
  variant=tpos02_rank005, lr=2e-6, steps=250
```

P2a quick3 smoke result，delta vs simple_c6：

```text
checkpoint  qa_dev MRR@20            qa_heldout MRR@20         missing_dev MRR@20        mix_dev MRR@20          gate
best/step100 SAE +0.003386 F +0.002689  SAE -0.014453 F -0.003527  SAE +0.015625 F +0.020238  SAE +0.017955 F +0.014947  fail
step250      SAE +0.004621 F +0.002952  SAE -0.015930 F -0.003103  SAE +0.015625 F +0.020139  SAE +0.017955 F +0.014896  fail
```

Decision:

```text
Do not promote P2a quick3 checkpoints.
Result is consistent with P1: leakage-safe synthetic rows can move
missing_dev/mix_dev up, but continuation still damages qa_heldout.

The target gate is true, but Promotion Gate v2 hard gate is false for every
checkpoint. This makes P2a quick3 diagnostic-only.
```

解释约束：

```text
P2a quick3 不是完整 P2，也不能证明 nq/climate-fever 的 target effect。
它只回答：在 leakage-safe synthetic rows 上，继续 anchored no-harm 短训是否
能避免 qa_heldout 回退，并且不牺牲已有 surface。
```

验收：

```text
输出 per-family train/dev/test qrel source 表；
确认 train/dev/heldout query/doc overlap；
再用 P1 中最好的 anchored recipe 做短训。
```

### P3. Qa1 v2 From-Zero

只有 P1 或 P2 证明 no-harm gate 可以工作后才启动。

原则：

```text
从训练开始就使用 macro-family sampling；
显式保存所有 eval checkpoint；
使用 Promotion Gate v2 做选择；
加入 first-positive/top20-aware objective；
加入 high-DF/posting-cost selection penalty；
不默认扩大到 32k capacity。
```

验收：

```text
Qa1 v2 必须同时超过 simple_c6 和 Qa1 saved-best 的 heldout-stable surface；
否则继续保持 simple_c6 为 canonical baseline。
```

## GPU 调度

所有训练和 eval 都在远端 GPU0：

```text
host=100.86.174.112
repo=/home/huoju/Work/II-42-dev
gpu=0 only
long jobs=tmux detached
```

当前 PPLX materialization 可恢复。若需要立即跑 P1，需要先暂停 materialization，
记录当前行数、container、log，再在 P1 完成后恢复。
