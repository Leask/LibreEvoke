# Qa Medium Mixed From-Zero M1 实验报告

更新时间：2026-06-25

## 目标

验证一个中等规模的新分布补充方案：

```text
new data:
  leakage-safe synthetic query -> source_doc rows
  datasets = trec-covid, scidocs, cqadupstack, nq
  target train rows ~= 8k-12k
  target dev rows ~= 2k-3k

mix:
  old Qa replay : new rows = 4 : 1
  train from zero, not continuation

model:
  Qa Stage-A sparse-dot CE
  q_active=128, d_active=256
  max_steps=3000
```

这个实验只回答：在不使用 BEIR test qrels 做训练标签的前提下，补充
missing-family source-doc 数据并从零混训，是否能比当前 Qa 系列更稳。

## 为什么这样做

已完成的 continuation、mix-replay 和 anchored no-harm smoke 显示：

```text
1. 继续训练 simple_c6 / Qa checkpoint 很容易让 qa_dev 上涨但 qa_heldout 回退。
2. 单独加入小规模 missing-family 数据会给目标 dev 正信号，但旧 QA 能力受伤。
3. anchored teacher/no-harm loss 没能改变这个方向。
```

因此本轮不再做 continuation。改为从零训练，让原 Qa 数据和新增数据从一开始共同决定
表示几何，观察是否能避免“后续增量训练破坏旧能力”的问题。

## 数据方案

构建入口：

```text
script = scripts/run_qa_medium_mixed_fromzero_build_remote.sh
session = ii42_qa_medium_mixed_fromzero_build_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_build_v1.log
run_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1
materialized_root = /home/huoju/leask/runs/m150-beir-full-pplx
```

数据集：

```text
trec-covid
scidocs
cqadupstack
nq
```

当前不等待 `climate-fever`，因为它仍在 GPU0 上补 embedding，且本轮目标是先做
8k-20k 合理规模验证。`climate-fever` 完成后再作为 M2 扩展。

source-doc candidate row 构建：

```text
每个 query 的正例 = materializer 生成 synthetic query 时记录的 source_doc
负例 = 同一 dataset 中 train+dev synthetic source_doc positives 采样
candidate_k = 160
不使用 BEIR test qrels
```

预期规模：

```text
max_train_queries_per_dataset = 6000
max_dev_queries_per_dataset = 1500

预计 new train:
  trec-covid ~1371
  scidocs ~205
  cqadupstack ~3657
  nq 6000
  total ~11233

预计 new dev:
  trec-covid ~342
  scidocs ~51
  cqadupstack ~914
  nq 1500
  total ~2807

预计 mixed train:
  new ~11233
  old replay ~44932
  total ~56165
```

所有生成目录必须包含 `TRAINING_DATA_DO_NOT_DELETE.md`。

## 训练方案

训练入口：

```text
script = scripts/run_qa_medium_mixed_fromzero_m1_q128d256_gpu0_remote.sh
session = ii42_qa_medium_mixed_fromzero_m1_q128d256_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1_q128d256_gpu0_v1.log
output_dir = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-q128d256-b3000-v1
train_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/data/old4/train
eval_root = /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_dev_proxy_v2
```

训练参数：

```text
GPU = only GPU0
max_steps = 3000
batch_size = 384
lr = 1e-4
save_steps = 500,1000,1500,2000,2500,3000
q_active = 128
d_active = 256
coverage_max_rows = 8192
candidate_eval_rows = 4096
```

注意：训练期 best selection 仍使用原 Qa dev proxy，不用新增 target dev 做 checkpoint
选择。新增 target dev/test 只用于训练后判断。

## Eval / Promotion Gate

完成训练后评估：

```text
old QA:
  qa_dev_proxy_v2
  qa_heldout_fullcorpus_proxy_v2

new target:
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/combined/data/qa_dev_medium_source_doc
  BEIR official test for trec-covid/scidocs/cqadupstack/nq if available in existing eval wrappers
```

主要比较对象：

```text
Qa1 saved-best / Qa1 q128d256 long best
simple_c6 only as sanity baseline, not本轮主目标
```

接受标准：

```text
1. qa_heldout 不得出现 Qa2/continuation 那种稳定回退。
2. qa_dev 不应显著低于 Qa1 saved-best。
3. target dev 至少要明显好于旧 Qa 对该 medium source-doc dev 的表现。
4. 如果 target test 有提升但 qa_heldout 受伤，仍不 promotion。
```

## 执行记录

### 2026-06-25 初始化

状态：

```text
plan/report file created
new builder added:
  scripts/research_sae_qa_build_source_doc_candidate_rows.py
new build wrapper added:
  scripts/run_qa_medium_mixed_fromzero_build_remote.sh
new train wrapper added:
  scripts/run_qa_medium_mixed_fromzero_m1_q128d256_gpu0_remote.sh
```

### 2026-06-25 build 启动

状态：

```text
session = ii42_qa_medium_mixed_fromzero_build_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_build_v1.log
host_script = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_build_v1.host.sh
run_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1
```

说明：

```text
build 是 CPU/I/O 任务，不占 GPU0；当前可与 climate-fever embedding 并行。
训练启动前如果 climate-fever 仍占用 GPU0，需要先暂停或等待该 session。
```

### 2026-06-25 build 完成

状态：

```text
summary = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/medium_mixed_build_summary.json
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_build_v1.log
```

结果：

```text
candidate_k = 160

new train rows = 11233
new dev rows = 2807

new train by family:
  trec-covid = 1371
  scidocs = 205
  cqadupstack = 3657
  nq = 6000

new dev by family:
  trec-covid = 342
  scidocs = 51
  cqadupstack = 914
  nq = 1500

mixed train:
  rows = 56165
  new_rows = 11233
  old_replay_rows = 44932
  doc_embeddings = 111084
  query_embeddings = 38851

mixed dev:
  rows = 14035
  new_rows = 2807
  old_replay_rows = 11228
  doc_embeddings = 268080
  query_embeddings = 9264
```

数据泄漏检查：

```text
safe_source/leakage_safe_split_summary.json:
  test_qrels_used_for_training = false
  train_dev_query_overlap_count = 0
  per-dataset train_test_query_overlap_count = 0
  per-dataset dev_test_query_overlap_count = 0
```

资源状态：

```text
climate-fever materialization 仍在占用 GPU0。
最新进度约 embedded=737280, skipped=2883659, rows_per_s=95.33。
由于训练必须只用 GPU0，启动训练前先暂停该 materialization session；
后续可用同一 resume 逻辑继续。
```

待更新：

```text
training summary
post-train eval summaries
promotion decision
```

### 2026-06-25 training 启动

资源处理：

```text
climate-fever materialization container stopped to release GPU0:
  container = ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1_climate_fever
  last logged progress = embedded 737280, skipped 2883659, rows_per_s 95.33
  GPU0 after stop = util 0%, memory 1 MiB

说明：已写出的 climate-fever documents.jsonl 保留；后续继续时使用现有
--resume-prefix-lines / --resume 逻辑。
```

训练启动：

```text
session = ii42_qa_medium_mixed_fromzero_m1_q128d256_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1_q128d256_gpu0_v1.log
host_script = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1_q128d256_gpu0_v1.host.sh
output_dir = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-q128d256-b3000-v1
train_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/data/old4/train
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
done_at = 2026-06-25T20:09:49+00:00
summary = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-q128d256-b3000-v1/bm25sae_stagea_summary.json
steps = 3000
pretrain_samples = 1151148
source_counts:
  document = 672562
  query = 478586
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
```

训练期 qa_dev proxy candidate eval 参考：

```text
best_candidate_mrr20 = 0.834373
best_candidate_mrr10 = 0.832983
```

注意：这是训练期 4096-row qa_dev candidate eval，不是最终 promotion gate。

### 2026-06-25 post-train eval 启动

状态：

```text
session = ii42_qa_medium_mixed_fromzero_m1_eval_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1_eval_gpu0_v1.log
host_script = /home/huoju/leask/logs/ii42_qa_medium_mixed_fromzero_m1_eval_gpu0_v1.host.sh
output_root = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-eval-v1
```

评估矩阵：

```text
checkpoints:
  m1_best_mrr20
  m1_step1000
  m1_step2000
  m1_step3000
  qa1_savedbest
  qa1_savepeak_step1000

surfaces:
  qa_dev_proxy_v2
  qa_heldout_fullcorpus_proxy_v2
  medium_dev
  mix_dev
```

### 2026-06-25 post-train eval 完成

状态：

```text
done_at = 2026-06-25T20:44:31+00:00
summary = /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-eval-v1/eval_summary.json
eval_files = 24
```

All-surface MRR@20，delta 相对 `qa1_savedbest`：

```text
surface      checkpoint            SAE      dSAE      BM25+SAE  dBM25+SAE  hit20    dhit20
qa_dev       m1_best_mrr20          0.802859 -0.007469 0.802854 -0.007474  0.958413 +0.008333
qa_dev       m1_step1000            0.805163 -0.005165 0.805163 -0.005165  0.954744 +0.004663
qa_dev       m1_step2000            0.807752 -0.002576 0.807752 -0.002576  0.950539 +0.000459
qa_dev       m1_step3000            0.800054 -0.010273 0.800054 -0.010273  0.957878 +0.007798

qa_heldout   m1_best_mrr20          0.721255 -0.001821 0.721255 -0.001821  0.934243 -0.001995
qa_heldout   m1_step1000            0.731754 +0.008678 0.731754 +0.008678  0.933206 -0.003032
qa_heldout   m1_step2000            0.724810 +0.001734 0.724810 +0.001734  0.934642 -0.001596
qa_heldout   m1_step3000            0.727500 +0.004424 0.727500 +0.004424  0.933924 -0.002314

medium_dev   m1_best_mrr20          0.940125 +0.011627 0.940125 +0.011627  0.985750 +0.000713
medium_dev   m1_step1000            0.941484 +0.012986 0.941484 +0.012986  0.985394 +0.000356
medium_dev   m1_step2000            0.941093 +0.012595 0.941093 +0.012595  0.986462 +0.001425
medium_dev   m1_step3000            0.939587 +0.011089 0.939587 +0.011089  0.985394 +0.000356

mix_dev      m1_best_mrr20          0.830256 -0.004474 0.830243 -0.004487  0.963876 +0.006413
mix_dev      m1_step1000            0.832843 -0.001887 0.832843 -0.001887  0.961311 +0.003847
mix_dev      m1_step2000            0.834648 -0.000082 0.834648 -0.000082  0.957820 +0.000356
mix_dev      m1_step3000            0.827846 -0.006884 0.827846 -0.006884  0.963021 +0.005558
```

Qa1 对照：

```text
qa1_savedbest:
  qa_dev SAE/BM25+SAE MRR@20 = 0.810328
  qa_heldout SAE/BM25+SAE MRR@20 = 0.723076
  medium_dev SAE/BM25+SAE MRR@20 = 0.928498
  mix_dev SAE/BM25+SAE MRR@20 = 0.834730

qa1_savepeak_step1000:
  qa_dev SAE/BM25+SAE MRR@20 = 0.811119
  qa_heldout SAE/BM25+SAE MRR@20 = 0.726434 / 0.726421
  medium_dev SAE/BM25+SAE MRR@20 = 0.929228
  mix_dev SAE/BM25+SAE MRR@20 = 0.834381 / 0.834380
```

Medium target per-family delta，相对 `qa1_savedbest`：

```text
m1_step2000:
  cqadupstack rows=914  SAE +0.005690  BM25+SAE +0.005690
  nq          rows=1500 SAE +0.024069  BM25+SAE +0.024069
  scidocs     rows=51   SAE +0.000000  BM25+SAE +0.000000
  trec-covid  rows=342  SAE +0.001462  BM25+SAE +0.001462
```

## 当前判断

M1 从零混训验证了一个关键点：补入 11k 级别 leakage-safe source-doc 数据后，
确实能显著提升目标 medium_dev，并且不像 continuation smoke 那样必然损伤
`qa_heldout`。`m1_step1000`、`m1_step2000`、`m1_step3000` 在 `qa_heldout`
MRR@20 上都高于 `qa1_savedbest`。

但它还不能直接替代 Qa1：

```text
1. qa_dev MRR@20 仍低于 qa1_savedbest。
   最稳的 m1_step2000 仍低 -0.002576。

2. 训练期 best_candidate_mrr20 不是最终 gate 最优。
   m1_best_mrr20 在 qa_heldout 和 mix_dev 都弱于 step1000/step2000。

3. hit@20 多数 surface 不差甚至更高，但 MRR@20 的 first-rank 质量仍有 tradeoff。
```

当前最好候选：

```text
m1_step2000
  medium_dev +0.012595
  qa_heldout +0.001734
  mix_dev -0.000082
  qa_dev -0.002576
```

结论：

```text
M1 是正向机制信号，不是 promotion。
下一步值得对 m1_step2000 做更完整的 official BEIR/test 或 full-corpus eval，
同时保留 qa1_savedbest 作为当前 canonical Qa checkpoint。
```

## 收尾状态

训练和 post-train eval 完成后，恢复了先前为释放 GPU0 而暂停的
`climate-fever` materialization：

```text
session = ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1.log
datasets = climate-fever
resume_prefix_lines = 1
status = running after restart
```
