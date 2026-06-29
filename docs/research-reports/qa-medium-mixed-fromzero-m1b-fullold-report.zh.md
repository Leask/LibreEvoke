# Qa M1b Full-Old + New From-Zero 实验报告

更新时间：2026-06-25

## 目标

M1 已证明：补入 11k 级别 leakage-safe medium source-doc rows 后，目标
`medium_dev` 有正向信号，但 M1 只使用了旧 Qa replay 子集，不能直接说明“完整
Qa1 数据 + 新数据”是否比 Qa1 saved-best 更强。

M1b 目标是做严格比较：

```text
data:
  full old Qa train_root_v2
  + all M1 leakage-safe medium source-doc train rows

model:
  Qa Stage-A sparse-dot CE
  q_active = 128
  d_active = 256
  batch_size = 384
  lr = 1e-4
  train from zero

steps:
  3000 = 与 Qa1 saved-best 同等 optimizer/sample budget
  3400 = 约等于 Qa1 每行曝光量
  4000/5000/6000 = 观察 3000 之后继续训练是否仍有提升
```

## 为什么需要 M1b

M1 的训练样本数与 Qa1 接近：

```text
Qa1 pretrain_samples ~= 1,151,274
M1  pretrain_samples ~= 1,151,148
```

但 unique candidate row coverage 不同：

```text
Qa1 train rows = 87,219
M1  train rows = 56,165
```

因此 M1 的结论只能说明小型混合机制有效，不能说明新增数据在完整 Qa1 分布上仍
有效。M1b 必须保留完整旧数据，再加入新数据。

预期 M1b rows：

```text
old Qa train_root_v2 = 87,219
new medium train     = 11,233
total                = 98,452
```

同样 3000 steps * batch 384 下，每行平均曝光量会低于 Qa1：

```text
Qa1: 1,151,274 / 87,219  ~= 13.2 samples/row
M1b: 1,151,148 / 98,452  ~= 11.7 samples/row
```

所以 M1b 同时评估：

```text
3000 steps: same compute
3400 steps: same approximate per-row exposure
4000-6000 steps: post-3000 continuation curve
```

## 数据构建计划

构建入口：

```text
script = scripts/run_qa_medium_mixed_fromzero_m1b_fullold_build_remote.sh
session = ii42_qa_medium_mixed_fromzero_m1b_fullold_build_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_build_v1.log
run_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1
```

输入：

```text
old_train = /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2
old_dev   = /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_dev_proxy_v2
new_train = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/combined/data/qa_train_medium_source_doc
new_dev   = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/combined/data/qa_dev_medium_source_doc
```

输出：

```text
train_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/data/full_old_plus_new/train
dev_root   = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/data/full_old_plus_new/dev
summary    = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/m1b_fullold_build_summary.json
```

构建约束：

```text
1. 保留 full old rows，不做 old replay 抽样。
2. 加入 all new rows。
3. candidate rows shuffle，但不改变 row labels。
4. 输出目录写 TRAINING_DATA_DO_NOT_DELETE.md。
5. 如果 old/new 中 query/doc id 重名但内容不同，build 直接失败。
```

## 训练计划

训练入口：

```text
script = scripts/run_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_remote.sh
session = ii42_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_b6000_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_b6000_v1.log
output_dir = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1
```

参数：

```text
GPU = only GPU0
max_steps = 6000
batch_size = 384
lr = 1e-4
q_active = 128
d_active = 256
save_steps = 500,1000,1500,2000,2500,3000,3400,4000,5000,6000
coverage_max_rows = 8192
candidate_eval_rows = 4096
```

启动条件：

```text
当前 GPU0 被 climate-fever materialization 占用：
  session = ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
  container = ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1_climate_fever

训练启动前需要：
  1. 等 climate-fever 完成；或
  2. 暂停 climate-fever container，释放 GPU0，训练后再 resume。
```

## Eval 计划

Eval 入口：

```text
script = scripts/run_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_remote.sh
session = ii42_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_v1.log
output_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-eval-v1
```

评估 checkpoints：

```text
m1b_best_mrr20
m1b_step1000
m1b_step2000
m1b_step3000
m1b_step3400
m1b_step4000
m1b_step5000
m1b_step6000
qa1_savedbest
qa1_savepeak_step1000
```

评估 surfaces：

```text
qa_dev      = original qa_dev_proxy_v2
qa_heldout  = original qa_heldout_fullcorpus_proxy_v2
medium_dev  = M1 leakage-safe medium source-doc dev
mix_dev_fullold = full old qa_dev_proxy_v2 + medium_dev
```

## 接受标准

Promotion 级别结论必须同时满足：

```text
1. m1b_step3000 用于 same compute 比较，不低于 Qa1 saved-best 的 qa_dev/qa_heldout。
2. m1b_step3400 用于 same per-row exposure 比较，不低于 Qa1 saved-best 的 qa_dev/qa_heldout。
3. medium_dev 明显高于 Qa1 saved-best。
4. 4000/5000/6000 如果继续提升，才说明 3000 后仍未饱和。
5. 如果 medium_dev 提升但 qa_dev 或 qa_heldout 明显回退，不 promotion。
```

## 执行记录

### 2026-06-25 初始化

状态：

```text
report file created
new merge builder added:
  scripts/research_sae_qa_merge_full_old_new_candidate_roots.py
new build wrapper added:
  scripts/run_qa_medium_mixed_fromzero_m1b_fullold_build_remote.sh
new train wrapper added:
  scripts/run_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_remote.sh
new eval wrapper added:
  scripts/run_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_remote.sh
```

执行前状态：

```text
GPU0 currently occupied by climate-fever materialization.
M1b build is CPU/I/O and can run before GPU0 is free.
M1b training must wait for GPU0 or pause climate-fever.
```

待更新：

```text
build summary
training start/done
post-train eval summary
promotion decision
```

### 2026-06-25 build 启动

状态：

```text
session = ii42_qa_medium_mixed_fromzero_m1b_fullold_build_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_build_v1.log
host_script = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_build_v1.host.sh
run_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1
```

### 2026-06-25 build 完成

状态：

```text
done_at = 2026-06-25T21:35:25+00:00
summary = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/m1b_fullold_build_summary.json
```

结果：

```text
train:
  rows = 98,452
  old_rows = 87,219
  new_rows = 11,233
  doc_embeddings = 111,651
  query_embeddings = 57,599
  qrels = 149,267

dev:
  rows = 15,888
  old_rows = 13,081
  new_rows = 2,807
  doc_embeddings = 287,741
  query_embeddings = 10,110
  qrels = 19,312

same_per_row_exposure_steps_estimate = 3386
```

ID 一致性检查：

```text
train query duplicate_same = 0, unique = 57,599
train doc duplicate_same = 0, unique = 111,651
dev query duplicate_same = 0, unique = 10,110
dev doc duplicate_same = 0, unique = 287,741
```

说明：

```text
M1b 数据构建通过。3400-step checkpoint 可作为与 Qa1 saved-best 近似同等
per-row exposure 的比较点。
```

### 2026-06-25 training 启动

资源处理：

```text
climate-fever materialization container stopped to release GPU0:
  container = ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1_climate_fever
  GPU0 after stop = util 0%, memory 1 MiB

说明：已写出的 climate-fever documents.jsonl 保留；训练/eval 完成后再使用
resume 逻辑继续。
```

训练启动：

```text
session = ii42_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_b6000_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_b6000_v1.log
host_script = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_b6000_v1.host.sh
output_dir = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1
train_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/data/full_old_plus_new/train
eval_root = /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_dev_proxy_v2
```

启动校验：

```text
Qa0 leakage gate passed:
  diagnostic_only_count_in_train_root = 0
  pair_loss_default_enabled = false
  train_dev_query_overlap_count = 0
  train_final_test_overlap_count = 0
  train_heldout_query_overlap_count = 0
```

### 2026-06-25 training 完成

状态：

```text
done_at = 2026-06-25T22:04:11+00:00
summary = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_summary.json
steps = 6000
examples = 2,303,050
elapsed_seconds = 1456.12
source_counts:
  document = 1,128,019
  query = 1,175,031
```

已保存 checkpoint：

```text
bm25sae_stagea_best.pt
bm25sae_stagea_best_candidate_mrr20.pt
bm25sae_stagea_step500.pt
bm25sae_stagea_step1000.pt
bm25sae_stagea_step1500.pt
bm25sae_stagea_step2000.pt
bm25sae_stagea_step2500.pt
bm25sae_stagea_step3000.pt
bm25sae_stagea_step3400.pt
bm25sae_stagea_step4000.pt
bm25sae_stagea_step5000.pt
bm25sae_stagea_step6000.pt
```

训练期 qa_dev proxy candidate eval 参考：

```text
best_candidate_mrr20 = 0.847597
best_candidate_mrr10 = 0.846070
best_candidate_hit20 = 0.963379
best_candidate_hit10 = 0.938477
```

训练期 MRR@20 曲线：

```text
step1    0.819563
step500  0.827112
step1000 0.827512
step1500 0.847597
step2000 0.833714
step2500 0.839463
step3000 0.838174
step3400 0.841986
step4000 0.826669
step5000 0.832437
step6000 0.829143
```

说明：

```text
训练期 selection surface 在 3000 后没有稳定提升；6000 主要用于判断更长训练
是否在正式 eval surfaces 上恢复或继续回退。
```

### 2026-06-25 post-train eval 启动

状态：

```text
session = ii42_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_v1.log
host_script = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_v1.host.sh
output_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-eval-v1
```

评估矩阵：

```text
checkpoints:
  m1b_best_mrr20
  m1b_step1000
  m1b_step2000
  m1b_step3000
  m1b_step3400
  m1b_step4000
  m1b_step5000
  m1b_step6000
  qa1_savedbest
  qa1_savepeak_step1000

surfaces:
  qa_dev
  qa_heldout
  medium_dev
  mix_dev_fullold
```

### 2026-06-25 post-train eval 完成

状态：

```text
done_at = 2026-06-25T22:54:40+00:00
summary = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-eval-v1/eval_summary.json
eval_files = 40
```

`m1b_best_mrr20` 对应训练期 `mrr@20` best checkpoint：

```text
best_candidate_mrr20 step = 1500
training qa_dev proxy candidate mrr@20 = 0.847597
```

All-surface MRR@20，delta 相对 `qa1_savedbest`：

```text
surface          checkpoint          SAE      dSAE      hit20    dhit20
qa_dev           m1b_best_mrr20       0.821645 +0.011317 0.951991 +0.001911
qa_dev           m1b_step3000         0.810512 +0.000184 0.955432 +0.005351
qa_dev           m1b_step3400         0.811587 +0.001259 0.956120 +0.006039
qa_dev           m1b_step4000         0.805483 -0.004845 0.950998 +0.000917
qa_dev           m1b_step5000         0.809468 -0.000860 0.955049 +0.004969
qa_dev           m1b_step6000         0.808556 -0.001772 0.952603 +0.002523

qa_heldout       m1b_best_mrr20       0.726142 +0.003066 0.934722 -0.001516
qa_heldout       m1b_step3000         0.724601 +0.001526 0.933844 -0.002394
qa_heldout       m1b_step3400         0.718107 -0.004969 0.935919 -0.000319
qa_heldout       m1b_step4000         0.725591 +0.002515 0.938473 +0.002234
qa_heldout       m1b_step5000         0.701986 -0.021090 0.934642 -0.001596
qa_heldout       m1b_step6000         0.702883 -0.020193 0.932328 -0.003910

medium_dev       m1b_best_mrr20       0.942044 +0.013546 0.987887 +0.002850
medium_dev       m1b_step3000         0.936457 +0.007959 0.988956 +0.003919
medium_dev       m1b_step3400         0.941179 +0.012681 0.991094 +0.006056
medium_dev       m1b_step4000         0.936148 +0.007650 0.988600 +0.003563
medium_dev       m1b_step5000         0.936407 +0.007909 0.987531 +0.002494
medium_dev       m1b_step6000         0.938690 +0.010192 0.987531 +0.002494

mix_dev_fullold  m1b_best_mrr20       0.843602 +0.011694 0.957956 +0.001259
mix_dev_fullold  m1b_step3000         0.832119 +0.000211 0.961480 +0.004784
mix_dev_fullold  m1b_step3400         0.834872 +0.002964 0.961921 +0.005224
mix_dev_fullold  m1b_step4000         0.828277 -0.003631 0.957767 +0.001070
mix_dev_fullold  m1b_step5000         0.831835 -0.000073 0.960096 +0.003399
mix_dev_fullold  m1b_step6000         0.830139 -0.001769 0.958711 +0.002014
```

Qa1 对照：

```text
qa1_savedbest:
  qa_dev MRR@20 = 0.810328
  qa_heldout MRR@20 = 0.723076
  medium_dev MRR@20 = 0.928498
  mix_dev_fullold MRR@20 = 0.831908

qa1_savepeak_step1000:
  qa_dev MRR@20 = 0.811119
  qa_heldout MRR@20 = 0.726434
  medium_dev MRR@20 = 0.929228
  mix_dev_fullold MRR@20 = 0.832423
```

Medium target per-family delta，相对 `qa1_savedbest`：

```text
m1b_best_mrr20:
  cqadupstack rows=914  +0.003422
  nq          rows=1500 +0.027674
  scidocs     rows=51   +0.000000
  trec-covid  rows=342  +0.002924

m1b_step3000:
  cqadupstack rows=914  +0.001633
  nq          rows=1500 +0.017790
  scidocs     rows=51   +0.000000
  trec-covid  rows=342  +0.000225

m1b_step3400:
  cqadupstack rows=914  +0.004075
  nq          rows=1500 +0.024444
  scidocs     rows=51   +0.000000
  trec-covid  rows=342  +0.000244
```

## 当前判断

M1b 回答了本轮两个问题：

```text
1. 同等 3000 steps * batch 384：
   m1b_step3000 相对 qa1_savedbest 没有伤旧能力。
   qa_dev +0.000184，qa_heldout +0.001526，medium_dev +0.007959。

2. 3000 之后继续训练：
   3400 在 qa_dev / medium_dev / mix_dev_fullold 上更好，但 qa_heldout -0.004969。
   4000 改善 qa_heldout，但 qa_dev / mix_dev_fullold 回退。
   5000/6000 明显不如 3000/3400，尤其 qa_heldout 约 -0.02。
   因此没有证据支持“继续训练到 5000/6000 会更好”。
```

最强候选是 `m1b_best_mrr20`：

```text
checkpoint = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_best_candidate_mrr20.pt
selected_at_step = 1500

vs qa1_savedbest:
  qa_dev +0.011317
  qa_heldout +0.003066
  medium_dev +0.013546
  mix_dev_fullold +0.011694
```

但相对 `qa1_savepeak_step1000`，`m1b_best_mrr20` 的 `qa_heldout`
略低：

```text
qa1_savepeak_step1000 qa_heldout MRR@20 = 0.726434
m1b_best_mrr20        qa_heldout MRR@20 = 0.726142
delta = -0.000292
```

结论：

```text
M1b 是目前 Qa 系列里第一个清楚显示“full-old + new 从零训练”可以在
canonical qa1_savedbest 上同时提升旧 QA surface 和 medium target 的结果。

不过，长训到 6000 不提升；最佳点反而在 step1500。下一步如果要 promotion，
应把 m1b_best_mrr20 作为候选，补 official/full-corpus test gate，而不是继续
加训练步数。
```

## Recall vs Ranking 诊断

说明：

```text
这里的 hit@k 是 candidate-row 内的 positive hit@k，可作为候选召回/覆盖的
proxy；它不是 full-corpus recall。若 hit@20 基本不掉但 MRR@20 掉，说明主要是
top-rank 排序位置变化，而不是正例完全找不到。
```

相对 `qa1_savedbest` 的 aggregate delta：

```text
surface          checkpoint     dMRR20    dHit1     dHit5     dHit10    dHit20
qa_dev           m1b_step3000   +0.000184 -0.000994 -0.004969 -0.001988 +0.005351
qa_dev           m1b_step3400   +0.001259 -0.000688 -0.001835 +0.001070 +0.006039
qa_dev           m1b_step6000   -0.001772 -0.004969 -0.003822 +0.002141 +0.002523

qa_heldout       m1b_step3000   +0.001526 +0.008459 +0.007023 +0.001676 -0.002394
qa_heldout       m1b_step3400   -0.004969 -0.007102 -0.009018 +0.006464 -0.000319
qa_heldout       m1b_step5000   -0.021090 -0.029607 -0.007342 -0.003751 -0.001596
qa_heldout       m1b_step6000   -0.020193 -0.030484 -0.005826 -0.001835 -0.003910

medium_dev       m1b_step3000   +0.007959 +0.008194 +0.004988 +0.005344 +0.003919
medium_dev       m1b_step3400   +0.012681 +0.013538 +0.013181 +0.011400 +0.006056
medium_dev       m1b_step6000   +0.010192 +0.012825 +0.005344 +0.006769 +0.002494

mix_dev_fullold  m1b_step3000   +0.000211 -0.001259 -0.004280 +0.000189 +0.004784
mix_dev_fullold  m1b_step3400   +0.002964 +0.000944 +0.001259 +0.003462 +0.005224
mix_dev_fullold  m1b_step6000   -0.001769 -0.004721 -0.002706 +0.003021 +0.002014
```

诊断结论：

```text
1. 3000 step：
   qa_dev / mix_dev_fullold 的 hit@20 上升，但 hit@1/hit@5 小降，MRR 基本持平。
   这不是召回损失，而是 top-rank 排序有轻微重排。

2. 3400 step：
   qa_heldout MRR -0.004969，但 hit@20 只 -0.000319，hit@10 反而 +0.006464。
   这是典型排序/first-rank 问题，不是 candidate 覆盖问题。

3. 5000/6000 step：
   qa_heldout MRR 约 -0.02，hit@1 约 -0.03，但 hit@20 只 -0.0016/-0.0039。
   长训主要损害 top-1/top-rank 排序，而不是大幅损害 hit@20 覆盖。

4. medium_dev 的提升同时出现在 MRR、hit@1、hit@10、hit@20。
   新数据带来的不是纯排序噪声，而是真正改善了 target surface 的覆盖和排序。
```

`qa_heldout` family 级别定位：

```text
m1b_step3400 主要回退：
  trec-covid rows=2739  dMRR=-0.066856 dHit1=-0.077401 dHit20=+0.023731
  nfcorpus   rows=142   dMRR=-0.034041 dHit1=-0.014085 dHit20=-0.070423
  nq         rows=108   dMRR=-0.021296 dHit1=-0.037037 dHit20=+0.000000

m1b_step6000 主要回退：
  trec-covid rows=2739  dMRR=-0.124870 dHit1=-0.193136 dHit20=+0.023731
  nfcorpus   rows=142   dMRR=-0.082802 dHit1=+0.000000 dHit20=-0.049296
  trec-dl    rows=611   dMRR=-0.041293 dHit1=-0.093290 dHit20=+0.000000
  cqadupstack rows=2519 dMRR=-0.016769 dHit1=-0.017864 dHit20=-0.009528
```

进一步判断：

```text
长训后的 heldout 回退主要来自排序竞争，尤其是 trec-covid / trec-dl 这类
scientific/web passage surface 的 first-rank 质量被压低。很多 family 的 hit@20
没有同步下降，甚至上升，因此不能简单归因于召回能力丢失。

这解释了为什么继续训练会变成取舍：模型仍能把正例放入 top20，但不同分布对
top1/top5 的排序偏好发生冲突，MRR 对这种变化非常敏感。
```

## Recall@100 诊断

说明：

```text
为区分 candidate recall 和 ranking，扩展 rank_metrics 输出 hit@50 / hit@100，
并独立重跑 M1b eval，不覆盖原 eval：

session = ii42_qa_medium_mixed_fromzero_m1b_recall100_eval_gpu0_v1
output_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-recall100-eval-v1
summary = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-recall100-eval-v1/eval_summary.json
eval_files = 40
```

注意：这里的 `hit@100` 是 candidate-row 内 top100 hit，不是 full-corpus recall。
但 candidate window 为 160，因此它是当前 candidate-surface 的 recall/admission proxy。

相对 `qa1_savedbest` 的 aggregate delta：

```text
surface          checkpoint     dMRR20    dHit20    dHit50    dHit100
qa_dev           m1b_best_mrr20  +0.011317 +0.001911 +0.003287 -0.000459
qa_dev           m1b_step3000    +0.000184 +0.005351 +0.004587 +0.001223
qa_dev           m1b_step3400    +0.001259 +0.006039 +0.005810 +0.001070
qa_dev           m1b_step6000    -0.001772 +0.002523 +0.004128 +0.000382

qa_heldout       m1b_best_mrr20  +0.003066 -0.001516 +0.000638 +0.000080
qa_heldout       m1b_step3000    +0.001526 -0.002394 +0.001756 +0.002554
qa_heldout       m1b_step3400    -0.004969 -0.000319 +0.001436 +0.001516
qa_heldout       m1b_step6000    -0.020193 -0.003910 -0.000239 +0.000718

medium_dev       m1b_best_mrr20  +0.013546 +0.002850 -0.001069 +0.001425
medium_dev       m1b_step3000    +0.007959 +0.003919 -0.000713 +0.000356
medium_dev       m1b_step3400    +0.012681 +0.006056 +0.000356 -0.000356
medium_dev       m1b_step6000    +0.010192 +0.002494 +0.000000 -0.000712

mix_dev_fullold  m1b_best_mrr20  +0.011694 +0.001259 +0.002832 -0.000378
mix_dev_fullold  m1b_step3000    +0.000211 +0.004784 +0.004217 +0.001196
mix_dev_fullold  m1b_step3400    +0.002964 +0.005224 +0.005161 +0.000566
mix_dev_fullold  m1b_step6000    -0.001769 +0.002014 +0.004028 -0.000063
```

3000 之后，相对 `m1b_step3000` 的 aggregate delta：

```text
surface          checkpoint   dMRR20    dHit20    dHit50    dHit100
qa_dev           step3400     +0.001075 +0.000688 +0.001223 -0.000153
qa_dev           step4000     -0.005028 -0.004434 +0.000229 -0.001300
qa_dev           step5000     -0.001044 -0.000382 +0.000382 -0.001223
qa_dev           step6000     -0.001956 -0.002829 -0.000459 -0.000841

qa_heldout       step3400     -0.006494 +0.002075 -0.000319 -0.001037
qa_heldout       step4000     +0.000989 +0.004628 -0.001117 -0.001277
qa_heldout       step5000     -0.022615 +0.000798 -0.001915 -0.001756
qa_heldout       step6000     -0.021719 -0.001516 -0.001995 -0.001835

medium_dev       step3400     +0.004722 +0.002138 +0.001069 -0.000712
medium_dev       step4000     -0.000309 -0.000356 +0.000356 -0.000712
medium_dev       step5000     -0.000050 -0.001425 +0.000000 -0.000356
medium_dev       step6000     +0.002233 -0.001425 +0.000713 -0.001069

mix_dev_fullold  step3400     +0.002753 +0.000441 +0.000944 -0.000629
mix_dev_fullold  step4000     -0.003842 -0.003713 +0.000063 -0.001511
mix_dev_fullold  step5000     -0.000284 -0.001385 +0.000378 -0.001196
mix_dev_fullold  step6000     -0.001980 -0.002769 -0.000189 -0.001259
```

Family-level recall/admission check：

```text
medium_dev:
  m1b_best_mrr20 / step3000 / step3400 / step5000 / step6000
  均没有 family 级 hit@100 明显回退。

mix_dev_fullold:
  step3000 没有 family 级 hit@100 明显回退。
  step3400 没有 family 级 hit@100 明显回退。
  step5000/6000 的小回退集中在 entity_finance:fiqa / c6_continuity:nfcorpus。

qa_heldout:
  step3000 的 hit@100 总体 +0.002554。
  step3400 的 hit@100 总体 +0.001516。
  step6000 的 hit@100 总体 +0.000718。
  局部回退主要是 climate-fever / nfcorpus / argument_failure:nfcorpus，
  但 aggregate recall@100 没有塌陷。
```

Recall 诊断结论：

```text
M1b 的核心收益可以被视为 candidate/admission 层面的进步：
  - step3000 相对 qa1_savedbest 在 qa_dev / qa_heldout / medium_dev / mix_dev_fullold
    的 hit@100 全部不降或上升。
  - medium_dev 的 MRR、hit@20、hit@50、hit@100 整体改善。
  - 3000 之后的长训回退主要体现在 MRR / hit@1 / hit@20，而 hit@100 基本守住。

因此可以把排序问题单独放到下一阶段处理。当前阶段如果目标是 recall-stage
candidate generator，M1b step3000 和 m1b_best_mrr20 都有价值；但 promotion
时应明确声明它们首先是 candidate/admission 改善，而不是最终 ranker 完成态。
```

## Best-Recall Checkpoint 决策

基于当前已经完成的 coarse checkpoint 轨迹，`m1b_step3000` 是现有
best-recall checkpoint：

```text
checkpoint =
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_step3000.pt

相对 qa1_savedbest 的 hit@100 delta:
  qa_dev          +0.001223
  qa_heldout      +0.002554
  medium_dev      +0.000356
  mix_dev_fullold +0.001196
```

3000 之后的第一个 coarse 保存点 `step3400` 已经出现 aggregate
hit@100 回落：

```text
avg_hit100 across qa_dev / qa_heldout / medium_dev / mix_dev_fullold:
  step3000 = 0.994457
  step3400 = 0.993824
  step4000 = 0.993257
  step5000 = 0.993324
  step6000 = 0.993206
```

因此当前 recall-stage 结论是：

```text
如果不再做更细粒度搜索，best-recall promotion candidate 就是 step3000。

如果要压榨 3000-3400 之间可能存在的局部小峰值，应从 step3000 resume，
每 50 步保存 3050/3100/3150/3200/3250/3300/3350/3400，并只用
hit@100/multi-surface average 作为 early-stop 依据。

排序问题应基于 best-recall checkpoint 另开下一阶段处理，不把 MRR/top1
波动作为 recall-stage 的停止条件。
```

Fine-probe 执行入口：

```text
train wrapper =
  scripts/run_qa_medium_mixed_fromzero_m1b_recall_fineprobe_3000_3400_gpu0_remote.sh

eval wrapper =
  scripts/run_qa_medium_mixed_fromzero_m1b_recall_fineprobe_eval_gpu0_remote.sh
```

Fine-probe 执行结果：

```text
train_session = ii42_qa_medium_mixed_fromzero_m1b_recall_fineprobe_3000_3400_gpu0_v1
train_log     = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_recall_fineprobe_3000_3400_gpu0_v1.log
train_output  = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-recall-fineprobe-3000-3400-v1
resume_from   = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_step3000.pt
saved_steps   = 3050,3100,3150,3200,3250,3300,3350,3400
done_at       = 2026-06-26T01:05:35+00:00
```

Eval early-stop：

```text
eval_session = ii42_qa_medium_mixed_fromzero_m1b_recall_fineprobe_eval_gpu0_v1
eval_log     = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1b_recall_fineprobe_eval_gpu0_v1.log
eval_output  = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-recall-fineprobe-3000-3400-eval-v1
summary      = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-recall-fineprobe-3000-3400-eval-v1/eval_summary_partial.json
decision     = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-recall-fineprobe-3000-3400-eval-v1/EARLY_STOP_DECISION.md
status       = stopped_after_3050_drop
```

四个 surface 的 `sae_model.hit@100`：

```text
surface          qa1_savedbest  m1b_step3000  m1b_fine_step3050  d3050_vs_3000
qa_dev           0.992355       0.993578      0.992738           -0.000841
qa_heldout       0.988828       0.991381      0.990903           -0.000479
medium_dev       0.997862       0.998219      0.998575           +0.000356
mix_dev_fullold  0.993454       0.994650      0.993832           -0.000818
avg              0.993125       0.994457      0.994012           -0.000445
```

Fine-probe 结论：

```text
3050 是 3000 之后第一个完整 multi-surface eval 点。
它的 avg hit@100 已经低于 step3000，因此按 early-stop 规则停止后续 3100+
eval。训练过程中已经保存了 3100..3400 checkpoint，但它们不再改变当前
best-recall 决策。

best-recall checkpoint 仍然是：
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_step3000.pt
```

保留标记：

```text
marker =
  docs/research-reports/qa-m1b-step3000-best-recall-do-not-delete.zh.md

remote marker copy =
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/BEST_RECALL_CHECKPOINT_DO_NOT_DELETE.md
```

## 下一阶段：更大数据 + Hit-Oriented 训练

当前判断：

```text
step3000 是一个好的 recall-stage 样本，应固定为 Qa 系列后续对照基线。
后续不再用“单纯继续训练 step3000”作为主要方向。
```

等待项：

```text
等待 /home/huoju/leask/runs/m150-beir-full-pplx 下缺失/大型数据 materialization 完成，
尤其是 climate-fever 等当前仍在 GPU0 上生成的 embedding。
```

下一轮实验目标：

```text
1. 合并更大的训练数据集：
   - full-old Qa train/dev；
   - 已验证有正向信号的新 source-doc 数据；
   - materialization 完成后的 larger BEIR/MTEB 补充数据；
   - 保留 family/source 标识，便于按分布采样和诊断。

2. 修改训练方法：
   - 主目标从单纯 sparse-dot CE 转向 hit/admission-oriented；
   - 重点优化 hit@100 / hit@50；
   - 同时把 mrr@20 / hit@20 / hit@1 作为 guardrail，而不是主 early-stop 指标；
   - 引入 replay/anchor，避免 step3000 已有 recall 能力被继续训练抹掉。

3. 对比标准：
   - baseline: qa1_savedbest；
   - recall-stage baseline: M1b step3000；
   - new run checkpoints: larger-data hit-oriented training checkpoints。

4. 验收：
   - 四 surface avg hit@100 必须超过 M1b step3000；
   - qa_dev / qa_heldout / medium_dev / mix_dev_fullold 不允许出现显著 hit@100 伤害；
   - 排序指标允许小幅波动，但 mrr@20 / hit@20 不能出现系统性回退。
```

## 收尾状态

训练和 post-train eval 完成后，恢复了先前为释放 GPU0 而暂停的
`climate-fever` materialization：

```text
session = ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1.log
datasets = climate-fever
resume_prefix_lines existing_lines = 4,277,320
status = restored/running on GPU0 after recall fine-probe
```
