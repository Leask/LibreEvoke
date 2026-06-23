# Q2-StageA-SimpleA13-LT 执行记录

更新日期：2026-06-22

## 当前状态

远程 `100.86.174.112` 上 A0-direct、A1-anneal、A2-A13lite full training 均已完成。A2 已完成 old-only aux 数据修复、速度测试和 2000-step full run；三轮都按要求跑在 GPU0-only，使用 bf16、`torch.compile=on`、`reduce-overhead`。

重要修正：当前 H160 clean candidate root 不包含 `old_only_positive_flag` / `old_teacher_pairwise_preferences`。直接在该 root 上跑 A2 会导致 `old_only_row_count=0`、`old_only_pair_count=0`，退化成等价 A1。已改为主 H160 CE 不变，额外从 M330 teacher-v2 root 抽取 old-only aux batch，仅用于 gated old-only pairwise loss。

复核说明：后续对照 `RLT-SAE-Q1_3-stage1.md` 与本机 Q1_3 训练日志后确认，A13 old-only teacher 并非不存在。A13/M332 使用的 teacher-v2 artifact 就是：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1
```

该 root 包含 `old_teacher_pairwise_preferences`、`old_only_positive_flag`、`bridge_heavy_slice`、`raw_shared_atom_bridge_stats`、`filtered_shared_atom_bridge_stats`、`new_or_a11_scores`。统计为 `rows=6975`、`old_only_positive_flag_true=232`、`old_teacher_pairwise_rows=6701`、`old_teacher_pairwise_preferences_total=105118`、`bridge_heavy_slice_true=6156`。

M332 A13 full Stage-A 的日志确认使用该 root 作为 coverage root，并启用：

```text
COVERAGE_TRAIN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1
COVERAGE_CANDIDATE_K=100
COVERAGE_EVERY=4
WEIGHT_COVERAGE_DENSE_KL=0.05
WEIGHT_COVERAGE_OLD_PAIRWISE=0.01
COVERAGE_PAIRWISE_OLD_ONLY_ONLY=1
COVERAGE_OLD_ONLY_MULTIPLIER=8.0
COVERAGE_BRIDGE_HEAVY_MULTIPLIER=1.0
COVERAGE_BRIDGE_LOSS_RATIO_MULTIPLIER=0.0
```

因此当前 Q2 A2 使用的 M330 aux 数据源是正确的 A13 teacher-v2 信号源；但执行方式不是 M332 原样复现，而是“主 H160 clean CE + M330 old-only aux pairwise”的轻量接入。完整 M332 A13 Stage-A 训练产物在本机 `/home/huoju/leask/runs` 下可见，当前远端 `100.86.174.112` 只同步了 M330 teacher-v2 root，未同步完整 M332 A13 训练日志和 checkpoint。

```text
remote_host=100.86.174.112
remote_user=huoju
remote_hostname=homeai
```

## A0-direct 完成记录

```text
session=ii42_q2_stagea_simplea13_lt_a0_direct_b2000_v1
run_name=ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1
status=completed
started_at=2026-06-21T21:41:17+00:00
finished_at=2026-06-21T22:32:49+00:00
elapsed_seconds=3087.263288777962
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1
log_path=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a0_direct_b2000_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a0_direct_b2000_v1.host.sh
summary=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/bm25sae_stagea_summary.json
best_metric=0.6959828734397888
best_path=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/bm25sae_stagea_best.pt
final_step=2000
final_loss=4.924820899963379
final_selection_metric=0.6959828734397888
final_sae_mrr20=0.24846050143241882
final_sae_hit20=0.4310067892074585
final_bm25_sae_mrr20=0.2496102750301361
final_bm25_sae_hit20=0.4463725984096527
final_idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/df_idf_snapshots/step002000_train_ema.pt
high_df_atoms_at_step2000=1321,10410,13090
```

Saved checkpoints:

```text
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/bm25sae_stagea_step250.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/bm25sae_stagea_step500.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/bm25sae_stagea_step1000.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/bm25sae_stagea_step1500.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-b2000-v1/bm25sae_stagea_step2000.pt
```

## A1-anneal 速度测试

因为 A1 初期使用 q96/d192，比 A0 的 q64/d96 更重，A1 正式训练前单独做了 GPU0-only 速度测试。

```text
session=ii42_q2_stagea_simplea13_lt_a1_anneal_bench_v1
run_name=ii42-q2-stagea-simplea13-lt-a1-anneal-bench-v1
log=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a1_anneal_bench_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a1_anneal_bench_v1.host.sh
output=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-bench-v1
summary=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-bench-v1/bench_summary.json
```

结果：

```text
batch=16  seconds_per_step=7.9824  selection_metric=1.6266
batch=20  seconds_per_step=8.0606  selection_metric=1.6237
batch=24  seconds_per_step=8.0302  selection_metric=1.6311
```

选择 `batch_size=24`。理由：16/20/24 均跑通且显存安全，耗时几乎不随 batch 增长，说明当前主要成本来自 q96/d192 + linear active-k schedule + torch.compile 的固定编译/调度开销；batch 24 吞吐最好。

风险记录：

```text
A1 bench 明显慢于 A0 bench。当前判断是 active-k linear schedule 产生多个 k 值，torch.compile 可能对不同 k 做额外专门化/编译。
正式 A1 仍按计划启动，但需要在 step250 检查实际 wall time、selection metric 和 high-DF atom。
```

## A1-anneal 完成记录

```text
session=ii42_q2_stagea_simplea13_lt_a1_anneal_b2000_v1
run_name=ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1
status=completed
started_at=2026-06-21T23:15:04+00:00
finished_at=2026-06-22T00:12:46+00:00
elapsed_seconds=3456.344575467054
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1
log_path=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a1_anneal_b2000_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a1_anneal_b2000_v1.host.sh
summary=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_summary.json
best_metric=0.6982824802398682
best_path=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
active_k_schedule=linear
schedule_start=96/192
schedule_end=64/96
batch_size=24
amp_dtype=bf16
torch_compile=on
torch_compile_mode=reduce-overhead
loss_old_only_pairwise=0.0
final_step=2000
final_query_feature_k=64
final_doc_feature_k=96
final_loss=4.487124443054199
final_selection_metric=0.6982824802398682
final_sae_mrr20=0.25267544388771057
final_sae_hit20=0.43467625975608826
final_bm25_sae_mrr20=0.25336235761642456
final_bm25_sae_hit20=0.4449201226234436
final_idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/df_idf_snapshots/step002000_train_ema.pt
high_df_atoms_at_step2000=3271,13090
old_only_row_count=0.0
old_only_pair_count=0.0
```

Saved checkpoints:

```text
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_step250.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_step500.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_step1000.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_step1500.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_step2000.pt
```

A1 vs A0:

```text
A0 best_metric=0.6959828734397888
A1 best_metric=0.6982824802398682
A0 final_sae_mrr20=0.24846050143241882
A1 final_sae_mrr20=0.25267544388771057
A0 final_sae_hit20=0.4310067892074585
A1 final_sae_hit20=0.43467625975608826
A0 high_df_atoms_at_step2000=1321,10410,13090
A1 high_df_atoms_at_step2000=3271,13090
```

结论：A1 在 candidate gate 上小幅优于 A0，且 high-DF atom 数从 3 降到 2，保留进入后续对照的价值。

## A2-A13lite 数据修复、速度测试与启动

启动 A2 bench 前修复了两个 launcher 的默认参数问题：

```text
scripts/run_q2_stagea_simplea13_lt_smoke_gpu0.sh
scripts/run_q2_stagea_simplea13_lt_bench_gpu0.sh
```

修复点：`LOSS_OLD_ONLY_PAIRWISE` 不能先默认成 `"0.0"`，否则 A2 分支无法落到默认 `0.01`。修复后 A0/A1 默认 `0.0`，A2 默认 `0.01`。

A2 bench 记录：

```text
session=ii42_q2_stagea_simplea13_lt_a2_a13lite_bench_v1
run_name=ii42-q2-stagea-simplea13-lt-a2-a13lite-bench-v1
status=completed
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-bench-v1
log_path=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a2_a13lite_bench_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a2_a13lite_bench_v1.host.sh
summary=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-bench-v1/bench_summary.json
batch_size=24
elapsed_seconds=240.3889567910228
seconds_per_step=8.012965226367426
selection_metric=1.6311163902282715
loss=1.2229933738708496
loss_old_only_pairwise_arg=0.01
loss_old_only_pairwise_event=0.0
old_only_row_count=0.0
old_only_pair_count=0.0
```

数据字段检查：

```text
checked_train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
candidate_rows=87219
old_only_positive_flag_present=no
old_teacher_pairwise_preferences_present=no
bridge_heavy_slice_present=no
```

同时抽查了 Q1-DATA 相关 candidate roots，未发现 `old_only_positive_flag`、`old_teacher_pairwise_preferences`、`bridge_heavy_slice` 字段。

当时决策，针对直接在 H160 clean root 上跑 A2 的无 aux 方案：

```text
A2 full training status=not_started
reason=missing old-only/A13 teacher fields; old-only auxiliary has zero training signal
next_required_step=locate_or_build_teacher-v2/A13-old-only enriched candidate root before A2 full
```

后续只读检查发现本机已有 M330 teacher-v2 root，远程缺失。已同步必要数据到远程：

```text
old_only_aux_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1
old_only_aux_source=/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-old-teacher-candidate100-v1
embedding_source=/home/huoju/leask/runs/ii42-rlt-sae-v1-small-e3-candidate192-c6surface-v1-candidate-rows
```

M330 字段统计：

```text
rows=6975
candidate_k=100
old_only_positive_flag_true=232
old_teacher_pairwise_rows=6701
old_teacher_pairwise_preferences_total=105118
```

实现修正：

```text
scripts/research_sae_m130_bm25sae_stage_b_train.py
  --old-only-aux-root
  --old-only-aux-candidate-k
  --old-only-aux-batch-size
  --old-only-aux-max-rows
  --old-only-aux-every

scripts/run_q2_stagea_simplea13_lt_smoke_gpu0.sh
scripts/run_q2_stagea_simplea13_lt_bench_gpu0.sh
  A2 默认 old_only_aux_root=M330 teacher-v2
  A2 默认 old_only_aux_candidate_k=100
  A2 默认 old_only_aux_batch_size=4
```

aux smoke 验证：

```text
run_name=ii42-q2-a2-aux-smoke-remote-v1
status=completed
output_dir=/home/huoju/leask/runs/ii42-q2-a2-aux-smoke-remote-v1
loss_old_only_pairwise=0.6937210559844971
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.6937210559844971
old_only_main_row_count=0.0
old_only_aux_row_count=4.0
old_only_aux_pair_count=64.0
```

A2 aux speed bench：

```text
session=ii42_q2_stagea_simplea13_lt_a2_a13lite_aux_bench_v1
run_name=ii42-q2-stagea-simplea13-lt-a2-a13lite-aux-bench-v1
status=completed
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-aux-bench-v1
log_path=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a2_a13lite_aux_bench_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a2_a13lite_aux_bench_v1.host.sh
summary=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-aux-bench-v1/bench_summary.json
```

结果：

```text
batch=16  seconds_per_step=8.8937  selection_metric=1.6275  old_only_aux_pair_count=64
batch=20  seconds_per_step=8.9043  selection_metric=1.6355  old_only_aux_pair_count=64
batch=24  seconds_per_step=8.9514  selection_metric=1.6285  old_only_aux_pair_count=64
```

选择 `batch_size=24`。理由：16/20/24 每步耗时几乎相同，24 的主 H160 batch 吞吐最高；aux batch 固定为 4，且三档均确认 old-only pairwise 信号非零。

A2 full 当前运行记录：

```text
session=ii42_q2_stagea_simplea13_lt_a2_a13lite_b2000_v1
run_name=ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1
status=completed
started_at=2026-06-22T01:01:53+00:00
finished_at=2026-06-22T02:00:48+00:00
elapsed_seconds=3528.246760586975
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1
log_path=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a2_a13lite_b2000_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a2_a13lite_b2000_v1.host.sh
host_wrapper_pid=362972
docker_pid=362978
python_train_pid=363022
train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
eval_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
old_only_aux_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1
batch_size=24
old_only_aux_batch_size=4
candidate_k=160
old_only_aux_candidate_k=100
amp_dtype=bf16
torch_compile=on
torch_compile_mode=reduce-overhead
active_k_schedule=linear
loss_old_only_pairwise=0.01
save_checkpoint_steps=250,500,1000,1500,2000
summary=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_summary.json
best_metric=0.6961190402507782
best_step=1500
best_path=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_best.pt
```

step250 首个验收点：

```text
event_count=1
step=250
elapsed_seconds=729.9610395379714
loss=5.765048027038574
selection_metric=0.6865193545818329
current_query_feature_k=95
current_doc_feature_k=188
loss_old_only_pairwise=0.6345269680023193
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.6345269680023193
old_only_row_count=4.0
old_only_main_row_count=0.0
old_only_aux_row_count=4.0
old_only_pair_count=64.0
old_only_main_pair_count=0.0
old_only_aux_pair_count=64.0
eval_rows=13081
eval_sae_mrr20=0.2538434565067291
eval_sae_hit20=0.4326886236667633
eval_bm25_sae_mrr20=0.2538307309150696
eval_bm25_sae_hit20=0.4326886236667633
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/df_idf_snapshots/step000250_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step250.pt
best_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_best.pt
```

判断：A2 full 可继续。主 H160 clean root 仍然没有 old-only 字段，因此 main old-only 计数为 0；M330 teacher-v2 aux batch 提供了非零 old-only pairwise 信号，full run 没有退化成 A1。

step500 进展：

```text
event_count=2
step=500
elapsed_seconds=1131.3499694719794
loss=4.524508476257324
selection_metric=0.6873924732208252
current_query_feature_k=88
current_doc_feature_k=168
loss_old_only_pairwise=0.7153906226158142
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.7153906226158142
old_only_row_count=4.0
old_only_aux_row_count=4.0
old_only_pair_count=64.0
old_only_aux_pair_count=64.0
eval_rows=13081
eval_sae_mrr20=0.25543007254600525
eval_sae_hit20=0.43192416429519653
eval_bm25_sae_mrr20=0.25546830892562866
eval_bm25_sae_hit20=0.43192416429519653
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/df_idf_snapshots/step000500_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step500.pt
```

step750 进展：

```text
event_count=3
step=750
elapsed_seconds=1532.7326621370157
loss=4.283256530761719
selection_metric=0.6871159672737122
current_query_feature_k=81
current_doc_feature_k=148
loss_old_only_pairwise=0.6689252853393555
loss_old_only_pairwise_aux=0.6689252853393555
old_only_pair_count=64.0
old_only_aux_pair_count=64.0
```

step1000 进展：

```text
event_count=4
step=1000
elapsed_seconds=1931.6666350289597
loss=5.025362491607666
selection_metric=0.6886026561260223
current_query_feature_k=75
current_doc_feature_k=128
loss_old_only_pairwise=0.6153406500816345
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.6153406500816345
old_only_row_count=4.0
old_only_aux_row_count=4.0
old_only_pair_count=64.0
old_only_aux_pair_count=64.0
eval_rows=13081
eval_sae_mrr20=0.2550375163555145
eval_sae_hit20=0.43322375416755676
eval_bm25_sae_mrr20=0.25507310032844543
eval_bm25_sae_hit20=0.4335295557975769
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/df_idf_snapshots/step001000_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step1000.pt
```

step1250 进展：

```text
event_count=5
step=1250
elapsed_seconds=2331.026542251988
loss=4.375877380371094
selection_metric=0.6850468814373016
current_query_feature_k=68
current_doc_feature_k=108
loss_old_only_pairwise=0.6797852516174316
loss_old_only_pairwise_aux=0.6797852516174316
old_only_pair_count=64.0
old_only_aux_pair_count=64.0
```

step1500 进展：

```text
event_count=6
step=1500
elapsed_seconds=2729.7510119999642
loss=5.165152549743652
selection_metric=0.6961190402507782
current_query_feature_k=64
current_doc_feature_k=96
loss_old_only_pairwise=0.6661053895950317
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.6661053895950317
old_only_row_count=4.0
old_only_aux_row_count=4.0
old_only_pair_count=64.0
old_only_aux_pair_count=64.0
eval_rows=13081
eval_sae_mrr20=0.2507106363773346
eval_sae_hit20=0.4378105700016022
eval_bm25_sae_mrr20=0.2511989176273346
eval_bm25_sae_hit20=0.4449201226234436
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/df_idf_snapshots/step001500_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step1500.pt
```

step1750 进展：

```text
event_count=7
step=1750
elapsed_seconds=3129.3647066240082
loss=5.122791767120361
selection_metric=0.6936467289924622
current_query_feature_k=64
current_doc_feature_k=96
loss_old_only_pairwise=0.5306805968284607
loss_old_only_pairwise_aux=0.5306805968284607
old_only_pair_count=64.0
old_only_aux_pair_count=64.0
eval_sae_mrr20=0.2498662918806076
eval_sae_hit20=0.43421757221221924
eval_bm25_sae_mrr20=0.2504848837852478
eval_bm25_sae_hit20=0.44316184520721436
```

step2000 完成记录：

```text
event_count=8
step=2000
elapsed_seconds=3527.9158819299773
loss=4.238950252532959
selection_metric=0.6933578848838806
current_query_feature_k=64
current_doc_feature_k=96
loss_old_only_pairwise=0.7172157168388367
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.7172157168388367
old_only_row_count=4.0
old_only_main_row_count=0.0
old_only_aux_row_count=4.0
old_only_pair_count=64.0
old_only_main_pair_count=0.0
old_only_aux_pair_count=64.0
eval_rows=13081
eval_sae_mrr20=0.25051355361938477
eval_sae_hit20=0.4326886236667633
eval_bm25_sae_mrr20=0.25118985772132874
eval_bm25_sae_hit20=0.4421680271625519
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/df_idf_snapshots/step002000_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step2000.pt
best_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_best.pt
high_df_atoms_at_step2000=13090
```

Saved checkpoints:

```text
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step250.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step500.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step1000.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step1500.pt
/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a2-a13lite-b2000-v1/bm25sae_stagea_step2000.pt
```

A0/A1/A2 对比：

```text
A0 best_metric=0.6959828734397888  best_step=2000  final_high_df_atoms=1321,10410,13090
A1 best_metric=0.6982824802398682  best_step=2000  final_high_df_atoms=3271,13090
A2 best_metric=0.6961190402507782  best_step=1500  final_high_df_atoms=13090

A0 final_sae_mrr20=0.24846050143241882  final_sae_hit20=0.4310067892074585
A1 final_sae_mrr20=0.25267544388771057  final_sae_hit20=0.43467625975608826
A2 final_sae_mrr20=0.25051355361938477  final_sae_hit20=0.4326886236667633

A0 final_bm25_sae_mrr20=0.2496102750301361  final_bm25_sae_hit20=0.4463725984096527
A1 final_bm25_sae_mrr20=0.25336235761642456  final_bm25_sae_hit20=0.4449201226234436
A2 final_bm25_sae_mrr20=0.25118985772132874  final_bm25_sae_hit20=0.4421680271625519
```

结论：A2 确认使用了 old-only aux 信号，且 final high-DF atom 降到 1 个，但 candidate-gate 综合指标没有超过 A1。当前最佳仍是 A1-anneal；A2 可作为 high-DF 抑制更强、old-only 信号已接入的对照 checkpoint。

性能风险记录：日志出现过 `torch._dynamo hit config.recompile_limit (8)`，原因是同一个 `retriever.forward` 同时看到 aux batch 4 和主 batch 24 的 `doc_embs` batch 维变化。该 warning 未中断训练，full run 已完成；若后续继续扩展 A2，可考虑给 aux path 单独禁用 compile 或固定专门化路径。

## 远程数据确认

本机缺少 Q1-DATA H160 clean embedded candidate root，但远程 `100.86.174.112` 上数据完整，因此本轮在远程启动。

```text
train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
eval_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
docker_image=nvcr.io/nvidia/pytorch:26.03-py3
```

远程数据文件规模：

```text
train/candidate_rows.jsonl  849M
train/documents.jsonl       744M
train/quality_qrels.jsonl   7.2M
train/queries.jsonl         326M
eval/candidate_rows.jsonl   123M
eval/documents.jsonl        1.9G
eval/quality_qrels.jsonl    900K
eval/queries.jsonl          51M
```

## 远程工作区

未覆盖远程共享 `/home/huoju/leask/diffsae-codex`。本轮使用隔离工作区：

```text
repo_root=/home/huoju/leask/q2_stagea_simplea13_lt_work/II-42-dev
diffsae_root=/home/huoju/leask/q2_stagea_simplea13_lt_work/diffsae-codex
```

已同步脚本：

```text
scripts/research_sae_m130_bm25sae_stage_b_train.py
scripts/research_sae_m109_diffsae_aligned_train.py
scripts/research_sae_aim.py
scripts/research_sae_common.py
scripts/run_q2_stagea_simplea13_lt_smoke_gpu0.sh
scripts/run_q2_stagea_simplea13_lt_bench_gpu0.sh
docs/research-reports/q2-stagea-simplea13-lt-execution-log.zh.md
```

已同步 diffsae 改动：

```text
src/diffsae/sae.py
src/diffsae/retriever.py
```

## 速度测试

按要求在训练前完成 GPU0-only 速度测试：

```text
session=ii42_q2_stagea_simplea13_lt_a0_direct_bench_v4
run_name=ii42-q2-stagea-simplea13-lt-a0-direct-bench-v4
log=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a0_direct_bench_v4.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_simplea13_lt_a0_direct_bench_v4.host.sh
output=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-bench-v4
summary=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a0-direct-bench-v4/bench_summary.json
```

启动命令：

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 100.86.174.112 "REPO_ROOT=/home/huoju/leask/q2_stagea_simplea13_lt_work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/q2_stagea_simplea13_lt_work/diffsae-codex RUN_ID=a0-direct BENCH_RUN_NAME=ii42-q2-stagea-simplea13-lt-a0-direct-bench-v4 BENCH_BATCHES='8 12 16 20 24' /home/huoju/leask/q2_stagea_simplea13_lt_work/II-42-dev/scripts/run_q2_stagea_simplea13_lt_bench_gpu0.sh"
```

结果：

```text
batch=8   seconds_per_step=2.4934  selection_metric=1.6330
batch=12  seconds_per_step=2.5504  selection_metric=1.6252
batch=16  seconds_per_step=2.5667  selection_metric=1.6319
batch=20  seconds_per_step=2.5377  selection_metric=1.6278
batch=24  seconds_per_step=2.5405  selection_metric=1.6274
```

选择 `batch_size=24`。理由：batch 20 和 24 每步耗时几乎相同，24 的样本吞吐更高，且未触发 OOM 或 GPU1 占用。

## 已完成代码改动

### 1. active-k forward override

已在 `/home/huoju/leask/diffsae-codex/src/diffsae/sae.py` 增加 `active_k_override`：

```text
AdaptiveTopKSAE.predict_k(..., active_k_override=...)
AdaptiveTopKSAE.encode(..., active_k_override=...)
AdaptiveTopKSAE.forward(..., active_k_override=...)
```

已在 `/home/huoju/leask/diffsae-codex/src/diffsae/retriever.py` 增加 query/doc 分侧透传：

```text
query_active_k_override
doc_active_k_override
```

同时修复了 `torch.compile` 下 active-k override 引发的 graph break，避免在 forward 路径上做 host `.item()` / `.cpu()` 检查。

### 2. Q2 scorer / loss / logging

已扩展 `scripts/research_sae_m130_bm25sae_stage_b_train.py`，默认行为保持兼容。

新增能力：

```text
--sae-score-mode m310_latent_plus_sparse_dot
--m310-latent-score-weight 1.0
--m310-sparse-dot-weight 0.5

--active-k-schedule linear
--schedule-query-feature-k-start 96
--schedule-doc-feature-k-start 192
--schedule-query-feature-k-end 64
--schedule-doc-feature-k-end 96

--loss-old-only-pairwise 0.01
--old-only-pairwise-margin 0.05
--old-only-pairwise-multiplier 8.0

--latent-bm25-idf-source ema
--latent-bm25-idf-snapshot-every 250
```

新增日志字段：

```text
current_query_feature_k
current_doc_feature_k
active_k_schedule
loss_old_only_pairwise
old_only_row_count
old_only_pair_count
latent_idf_snapshot
```

### 3. launcher

新增：

```text
scripts/run_q2_stagea_simplea13_lt_smoke_gpu0.sh
scripts/run_q2_stagea_simplea13_lt_bench_gpu0.sh
```

两个 launcher 都默认只用 GPU0，并通过 detached tmux 记录长任务。

## 已执行验证

本地验证：

```text
compile scripts/research_sae_m130_bm25sae_stage_b_train.py
compile scripts/research_sae_m109_diffsae_aligned_train.py
compile /home/huoju/leask/diffsae-codex/src/diffsae/sae.py
compile /home/huoju/leask/diffsae-codex/src/diffsae/retriever.py
bash -n scripts/run_q2_stagea_simplea13_lt_smoke_gpu0.sh
bash -n scripts/run_q2_stagea_simplea13_lt_bench_gpu0.sh
```

远程验证：

```text
compile remote scripts and diffsae files: passed
bench-v4 batch 8/12/16/20/24: completed
A0-direct detached tmux launch: completed
A1-anneal detached tmux launch: completed
A2 no-aux bench batch 24: completed; old-only signal absent, full training not started
A2 aux smoke: completed; old-only aux signal nonzero
A2 aux bench batch 16/20/24: completed
A2 full detached tmux launch: running
```

## 下一步

1. 监控 A2 到 step250，检查 `loss_old_only_pairwise_aux`、`old_only_aux_pair_count`、selection metric、IDF snapshot 和 checkpoint。
2. A2 完成后比较 A0/A1/A2 best/final：确认 A13-lite aux 是否带来独立收益。
3. A0/A1/A2 checkpoint 齐全后，跑 q64/d96、q96/d192、q48/d96 的 M311/M310-style frozen eval 和 geometry audit。
4. 写 `stagea_decision.md`，再决定是否进入 8k/9k main。

## A2-Strong S0 审计

用户要求不再扩大当前 A2-AUX，而是先构建真正的 integrated old-only root。已按该方向新增：

```text
scripts/research_sae_q2_a2_oldonly_audit.py
```

该脚本只做 S0 数据审计：读取 M330 teacher-v2 rows，用当前 Q2 A1-best checkpoint 对同一 candidate surface 重新打分，统计 `teacher high / A1 low` 的 old-only failure rows。

远端执行：

```text
session=ii42_q2_a2_s0_audit_v1
log=/home/huoju/leask/logs/ii42_q2_a2_s0_audit_v1.log
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-s0-audit-v1
teacher_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1
student_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
student_query_k=64
student_doc_k=96
candidate_k=100
```

审计输出：

```text
/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-s0-audit-v1/a2_s0_oldonly_audit_summary.json
/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-s0-audit-v1/a2_s0_oldonly_gap_rows.jsonl
/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-s0-audit-v1/a2_s0_oldonly_audit_report.md
```

关键结果：

```text
total_rows=6975
scored_rows=6975
m330_old_only_positive_flag_rows=232
a2_s0_oldonly_failure_rows=2172
oldonly_query_count=2172
oldonly_positive_count=3518
rows_with_pairwise_preferences=2172
pair_preferences_total=34752
gap_class.old_only_top20_gap=2064
gap_class.old_only_rank_gap_ge20=2071
dataset_distribution.fiqa=1666
dataset_distribution.nfcorpus=255
dataset_distribution.scifact=251
teacher_rank_pos_p50=1.0
teacher_rank_pos_p90=14.0
student_rank_pos_p50=53.0
student_rank_pos_p90=90.0
rank_gap_p50=48.0
rank_gap_p90=85.0
overlap_with_gate_queries=0
judged_negative_ratio=0.0
unknown_negative_type_ratio=1.0
```

S0 判断：

```text
M330-only old-only failure signal exists and is strong by rank gap,
but it is not sufficient as the final A2-Strong root source.
```

原因：

```text
1. oldonly_failure_rows=2172，低于建议的 >=5000 门槛；
2. M330 candidate surface 是 candidate_k=100，无法发现 true absent positive outside top100/top160；
3. M330 pairwise preferences 没有 negative_judgement_type，safe-negative 审计无法通过；
4. 远端目前没有 M332 q96/d192 teacher checkpoint，也没有 M386/M401 gap roots，需要选择性同步后再扩展 mining。
```

下一步调整：

```text
不直接开 A2-S1/S3 训练。
先补齐 teacher/source artifact：
  - M332 A13 q96/d192 teacher checkpoint；
  - old reference / M310b surface；
  - M386/M401 q96 gap candidate roots（如需作为候选 surface 参考）；
然后重新做 expanded S0，目标是构建 source-aligned H160 old-only overlay，
并在 builder 阶段补 `negative_judgement_type`，避免把 unknown pairwise 直接进训练。
```

## A2-Strong expanded S0 与 CE-only root

M330-only S0 后，已按 A2-Strong 方案补做 expanded S0。由于远端缺少 M332 q96/d192 teacher checkpoint，先从本机同步 A13 q96/d192 best checkpoint 到远端：

```text
synced_teacher_checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt
```

新增并同步脚本：

```text
scripts/research_sae_q2_a2_checkpoint_gap_audit.py
scripts/research_sae_q2_a2_build_oldonly_overlay_root.py
```

expanded S0 使用 H160 clean train root 作为 candidate surface，用 M332 q96/d192 teacher 与当前 Q2 A1-best student 对同一 H160 candidate rows 打分：

```text
session=ii42_q2_a2_s0_h160_q96_vs_a1_v1
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-s0-h160-q96-vs-a1-audit-v1
train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
teacher_checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt
student_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
candidate_k=160
```

关键结果：

```text
total_rows=87219
scored_rows=87219
oldonly_failure_rows=39478
oldonly_query_count=32369
oldonly_positive_count=52184
rows_with_oldonly_positive_in_top160=39478
overlap_with_gate_queries=0
gap_class.old_only_top20_gap=37667
gap_class.old_only_top100_gap=2735
gap_class.old_only_rank_gap_ge20=38870
teacher_rank_pos_p50=1
teacher_rank_pos_p90=7
student_rank_pos_p50=41
student_rank_pos_p90=78
rank_gap_p50=39
rank_gap_p90=65
dataset_distribution.fever=7365
dataset_distribution.fiqa=8228
dataset_distribution.hotpotqa=10454
dataset_distribution.msmarco=3845
dataset_distribution.nfcorpus=768
dataset_distribution.scifact=1074
dataset_distribution.unknown=7744
```

S0 判断：

```text
H160 + M332 q96 teacher expanded S0 通过 old-only row 数量门槛；
但第一版训练不引入 pairwise，因为当前没有 safe-negative judgement_type。
```

为降低 broad teacher signal 风险，第一版 CE-only overlay root 只纳入 A13 历史上更相关的 FIQA/NFCorpus/SciFact old-only gap rows，不纳入 Fever/Hotpot/MSMARCO/unknown：

```text
output_root=/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1
base_rows=87219
overlay_rows=10070
total_rows=97289
overlay_share=0.103506
overlay_dataset_distribution.fiqa=8228
overlay_dataset_distribution.nfcorpus=768
overlay_dataset_distribution.scifact=1074
candidate_k=160
old_teacher_pairwise_preferences_total=0
negative_judgement_type=none_ce_only
```

root smoke：

```text
loaded_rows_sample=2048
candidate_k=160
d_model=1024
teacher_pair_count_mean=0
teacher_pair_count_max=0
```

该 root 只用于 A2-S1 CE-only control。它不是 S2/S3 pairwise root。

## A2-S1 old-only root CE-only

训练前完成 GPU0-only 速度测试：

```text
session=ii42_q2_stagea_a2_s1_oldonly_ce_bench_v1
run_name=ii42-q2-stagea-a2-s1-oldonly-ce-bench-v1
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-bench-v1
log=/home/huoju/leask/logs/ii42_q2_stagea_a2_s1_oldonly_ce_bench_v1.log
train_root=/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1
loss_old_only_pairwise=0.0
old_only_aux_batch_size=0
torch_compile=on
amp_dtype=bf16
gpu_policy=GPU0 only
```

no-compile step250 首个验收点：

```text
event_count=1
step=250
elapsed_seconds=569.4155982099473
loss=5.530363082885742
selection_metric=0.6895658373832703
current_query_feature_k=95
current_doc_feature_k=188
loss_multi_ce=5.530363082885742
loss_old_only_pairwise=0.0
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.0
old_only_row_count=1.0
old_only_main_row_count=1.0
old_only_aux_row_count=0.0
old_only_pair_count=0.0
old_only_aux_pair_count=0.0
torch_compile=off
eval_rows=13081
eval_sae_mrr20=0.25982043147087097
eval_sae_hit20=0.42970719933509827
eval_bm25_sae_mrr20=0.259858638048172
eval_bm25_sae_hit20=0.42970719933509827
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step000250_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step250.pt
best_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_best.pt
```

判断：no-compile run 正常继续。step250 指标与 compile 版 step250 接近，日志未出现 dynamo/recompile warning。

no-compile step500：

```text
event_count=2
step=500
elapsed_seconds=996.5195561889559
loss=4.555507183074951
selection_metric=0.6865038573741913
current_query_feature_k=88
current_doc_feature_k=168
loss_multi_ce=4.555507183074951
loss_old_only_pairwise=0.0
old_only_row_count=3.0
old_only_main_row_count=3.0
old_only_pair_count=0.0
torch_compile=off
eval_sae_mrr20=0.2560977339744568
eval_sae_hit20=0.4303952157497406
eval_bm25_sae_mrr20=0.2561086416244507
eval_bm25_sae_hit20=0.4303952157497406
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step000500_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step500.pt
```

判断：step500 candidate metric 偏低于 A1/A2 同步轨迹，但 S1 是 CE-only data-source control，继续跑完 2000 steps 后再判断 old-only root 本身是否有益。

no-compile step750：

```text
event_count=3
step=750
elapsed_seconds=1421.922898928984
loss=4.048316478729248
selection_metric=0.6867324411869049
current_query_feature_k=81
current_doc_feature_k=148
loss_old_only_pairwise=0.0
old_only_row_count=4.0
old_only_pair_count=0.0
torch_compile=off
eval_sae_mrr20=0.25453177094459534
eval_sae_hit20=0.43215349316596985
eval_bm25_sae_mrr20=0.25450247526168823
eval_bm25_sae_hit20=0.4322299659252167
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step000750_train_ema.pt
```

no-compile step1000：

```text
event_count=4
step=1000
elapsed_seconds=1845.5370137909777
loss=5.107943534851074
selection_metric=0.6834436357021332
current_query_feature_k=75
current_doc_feature_k=128
loss_old_only_pairwise=0.0
old_only_row_count=2.0
old_only_pair_count=0.0
torch_compile=off
eval_sae_mrr20=0.2511156499385834
eval_sae_hit20=0.43200060725212097
eval_bm25_sae_mrr20=0.25113722681999207
eval_bm25_sae_hit20=0.4323064088821411
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step001000_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step1000.pt
```

判断：step1000 仍明显低于 A1-anneal 轨迹，是 A2-S1 CE-only root 的负信号。继续跑完 2000 steps 形成完整 control；在 S1 final/old-only bucket 没有反转证据前，不直接推进 S2 pairwise。

no-compile step1250：

```text
event_count=5
step=1250
elapsed_seconds=2270.169689043949
loss=5.076732635498047
selection_metric=0.687225878238678
current_query_feature_k=68
current_doc_feature_k=108
loss_old_only_pairwise=0.0
old_only_row_count=3.0
old_only_pair_count=0.0
torch_compile=off
eval_sae_mrr20=0.25032657384872437
eval_sae_hit20=0.432917982339859
eval_bm25_sae_mrr20=0.25056201219558716
eval_bm25_sae_hit20=0.4366638660430908
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step001250_train_ema.pt
```

no-compile step1500：

```text
event_count=6
step=1500
elapsed_seconds=2694.1550886769546
loss=5.254128932952881
selection_metric=0.6879037767648697
current_query_feature_k=64
current_doc_feature_k=96
loss_old_only_pairwise=0.0
old_only_row_count=3.0
old_only_pair_count=0.0
torch_compile=off
eval_sae_mrr20=0.24794931709766388
eval_sae_hit20=0.4306245744228363
eval_bm25_sae_mrr20=0.24856428802013397
eval_bm25_sae_hit20=0.4393394887447357
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step001500_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step1500.pt
```

判断：进入最终 q64/d96 后仍未恢复到 A1 水平，A2-S1 CE-only integrated root 暂定为负信号。等待 step2000 final 后再正式决定是否停止 S2/S3。

no-compile step1750：

```text
event_count=7
step=1750
elapsed_seconds=3118.8908865259727
loss=6.09277868270874
selection_metric=0.6894035637378693
current_query_feature_k=64
current_doc_feature_k=96
loss_old_only_pairwise=0.0
old_only_row_count=5.0
old_only_pair_count=0.0
torch_compile=off
eval_sae_mrr20=0.24813787639141083
eval_sae_hit20=0.43054813146591187
eval_bm25_sae_mrr20=0.24884092807769775
eval_bm25_sae_hit20=0.4405626356601715
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step001750_train_ema.pt
```

no-compile step2000 完成记录：

```text
session=ii42_q2_stagea_a2_s1_oldonly_ce_b2000_nocompile_v1
run_name=ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1
status=completed
finished_at=2026-06-22T04:20:54+00:00
elapsed_seconds=3545.4858468539896
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1
summary=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_summary.json
best_metric=0.695105254650116
best_step=2000
best_path=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_best.pt
final_step=2000
final_loss=5.062201499938965
final_selection_metric=0.695105254650116
final_query_feature_k=64
final_doc_feature_k=96
final_sae_mrr20=0.25041958689689636
final_sae_hit20=0.4307774603366852
final_bm25_sae_mrr20=0.2513318359851837
final_bm25_sae_hit20=0.44377341866493225
final_old_only_row_count=1.0
final_old_only_pair_count=0.0
final_idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/df_idf_snapshots/step002000_train_ema.pt
final_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step2000.pt
torch_compile=off
```

Saved checkpoints:

```text
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step250.pt
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step500.pt
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step1000.pt
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step1500.pt
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1/bm25sae_stagea_step2000.pt
```

A2-S1 与 A1/A2-AUX 对比：

```text
A1 best_metric=0.6982824802398682
A2-AUX best_metric=0.6961190402507782
A2-S1 best_metric=0.695105254650116

A1 final_bm25_sae_mrr20=0.25336235761642456
A2-AUX final_bm25_sae_mrr20=0.25118985772132874
A2-S1 final_bm25_sae_mrr20=0.2513318359851837

A1 final_bm25_sae_hit20=0.4449201226234436
A2-AUX final_bm25_sae_hit20=0.4421680271625519
A2-S1 final_bm25_sae_hit20=0.44377341866493225
```

Geometry / high-DF 观察：

```text
A2-S1 step250 high_df_atoms>=0.10: 3271
A2-S1 step2000 high_df_atoms>=0.10: 3271,10410,1321,13090,11760,15018
```

结论：A2-S1 CE-only integrated old-only overlay 是负结果。它没有超过 A1，也没有超过 A2-AUX；geometry 上 high-DF atom 反而恶化。按原计划的 gate，S1 低于 A1 时不应继续直接加 pairwise，所以暂停 S2 integrated pairwise 和 S3 tail alignment，先回到 old-only row 构造/采样策略审计。

结果：

```text
batch=16  seconds_per_step=8.0881  selection_metric=1.6274
batch=20  seconds_per_step=8.0801  selection_metric=1.6348
batch=24  seconds_per_step=8.1268  selection_metric=1.6261
```

选择 `batch_size=24`。理由：16/20/24 均跑通且 GPU1 未被使用；每步耗时接近，batch 24 吞吐更高。

正式 S1 已启动：

```text
session=ii42_q2_stagea_a2_s1_oldonly_ce_b2000_v1
run_name=ii42-q2-stagea-a2-s1-oldonly-ce-b2000-v1
status=running
started_at=2026-06-22T02:58:19+00:00
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-v1
log_path=/home/huoju/leask/logs/ii42_q2_stagea_a2_s1_oldonly_ce_b2000_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_a2_s1_oldonly_ce_b2000_v1.host.sh
train_root=/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1
eval_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
init_checkpoint=null
batch_size=24
steps=2000
eval_every=250
save_checkpoint_steps=250,500,1000,1500,2000
active_k_schedule=linear
schedule_start=96/192
schedule_end=64/96
loss_multi_ce=1.0
loss_old_only_pairwise=0.0
old_only_aux_batch_size=0
amp_dtype=bf16
torch_compile=on
torch_compile_mode=reduce-overhead
stage_b_rows_label=q2-stagea-a2-strong:h160-q96oldonly-fns-ce
```

step250 首个验收点：

```text
event_count=1
step=250
elapsed_seconds=668.0865802390035
loss=5.4802045822143555
selection_metric=0.6901908218860626
current_query_feature_k=95
current_doc_feature_k=188
loss_multi_ce=5.4802045822143555
loss_old_only_pairwise=0.0
loss_old_only_pairwise_main=0.0
loss_old_only_pairwise_aux=0.0
old_only_row_count=1.0
old_only_main_row_count=1.0
old_only_aux_row_count=0.0
old_only_pair_count=0.0
old_only_aux_pair_count=0.0
eval_rows=13081
eval_sae_mrr20=0.2601141333580017
eval_sae_hit20=0.43008944392204285
eval_bm25_sae_mrr20=0.2601013779640198
eval_bm25_sae_hit20=0.43008944392204285
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-v1/df_idf_snapshots/step000250_train_ema.pt
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-v1/bm25sae_stagea_step250.pt
best_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-v1/bm25sae_stagea_best.pt
```

判断：S1 可继续。CE-only 设置符合预期：pairwise loss 和 aux counts 为 0，old-only signal 通过 integrated root 进入 main CE rows。日志出现 `torch._dynamo hit config.recompile_limit (8)`，原因是 active-k schedule 过程中 `doc_active_k_override` 变化；训练未中断。

后续调整：该 warning 说明 `torch.compile` 因 active-k schedule 的 `query/doc_active_k_override` 变化反复专门化，实际速度显著受损。为避免继续浪费 GPU，主 agent 在保留 step250 checkpoint、IDF snapshot 和日志的前提下中断 compile 版 S1，没有删除任何 checkpoint。

```text
interrupted_session=ii42_q2_stagea_a2_s1_oldonly_ce_b2000_v1
interrupted_at_after_step=250
preserved_output_dir=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-v1
preserved_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-v1/bm25sae_stagea_step250.pt
reason=torch.compile recompile_limit warning and poor speed under active-k schedule
```

no-compile 速度测试：

```text
session=ii42_q2_stagea_a2_s1_oldonly_ce_nocompile_bench_v1
run_name=ii42-q2-stagea-a2-s1-oldonly-ce-nocompile-bench-v1
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-nocompile-bench-v1
log=/home/huoju/leask/logs/ii42_q2_stagea_a2_s1_oldonly_ce_nocompile_bench_v1.log
torch_compile=off
gpu_policy=GPU0 only
```

结果：

```text
batch=24  seconds_per_step=1.6373  selection_metric=1.6194
batch=32  seconds_per_step=1.6804  selection_metric=1.6345
batch=40  seconds_per_step=1.7263  selection_metric=1.6362
```

选择 `batch_size=24`。理由：no-compile b24 比 compile b24 的 `8.1268s/step` 明显更快；虽然 b40 吞吐更高，但为了和 A0/A1/A2 既有 2000-step batch=24 对照保持一致，正式 S1 仍使用 batch 24。

no-compile 正式 S1 已启动：

```text
session=ii42_q2_stagea_a2_s1_oldonly_ce_b2000_nocompile_v1
run_name=ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1
status=running
started_at=2026-06-22T03:21:45+00:00
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-oldonly-ce-b2000-nocompile-v1
log_path=/home/huoju/leask/logs/ii42_q2_stagea_a2_s1_oldonly_ce_b2000_nocompile_v1.log
train_root=/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1
batch_size=24
steps=2000
loss_old_only_pairwise=0.0
old_only_aux_batch_size=0
torch_compile=off
amp_dtype=bf16
gpu_policy=GPU0 only
```

## A2-S1 负结果后的 root audit 与路线修正

用户复核后给出新结论：A2-S1 的负结果应判定为当前 A2 设计方式有问题，尤其是把 old-only teacher-mined rows 作为普通 CE 数据源混入 Stage-A 主训练；但这不否定 A13 / old-only pairwise gate 本身。按该结论暂停当前 A2-S1/S2/S3 路线，不在当前 old-only CE root 上继续加 pairwise，Stage-A 主候选暂时回到 A1-anneal。

新增脚本：

```text
scripts/research_sae_q2_a2_oldonly_root_audit.py
```

该脚本只做行级数据审计，不重新打分、不启动训练、不构造 pairwise。审计口径：

```text
old-only row:
  old_only_positive_flag=true
  或 candidate_source_flags.oldonly_q96_teacher_high_a1_low=true

qrel positive:
  candidate label > 0，并用 quality_qrels.json 交叉校验

judged negative:
  只有 qrels 明确 grade <= 0 才计入

labels==0:
  在当前 positive-only qrels surface 上不计为 judged negative，
  只计为 unjudged/nonpositive CE denominator pressure
```

远端执行：

```text
session=ii42_q2_a2_s1_root_audit_v1
status=completed
root=/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1
gate_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-root-audit-v1
log=/home/huoju/leask/logs/ii42_q2_a2_s1_root_audit_v1.log
candidate_k=160
elapsed_seconds=14.328120149031747
```

输出文件：

```text
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-root-audit-v1/a2_s1_oldonly_root_audit_summary.json
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-root-audit-v1/a2_s1_oldonly_root_audit_report.md
/home/huoju/leask/runs/ii42-q2-stagea-a2-s1-root-audit-v1/a2_s1_oldonly_root_old_row_samples.jsonl
```

核心统计：

```text
total_rows=97289
base_rows=87219
old_only_rows=10070
old_only_query_count=3479
old_only_rows_per_query_p50=3
old_only_rows_per_query_p90=5
gate_overlap_old_only_queries=0

old_only_dataset_distribution:
  fiqa=8228
  nfcorpus=768
  scifact=1074

old_only_gap_classes:
  old_only_top20_gap=8963
  old_only_top100_gap=1495
  old_only_rank_gap_ge20=9662

teacher_rank_pos_p50=2
teacher_rank_pos_p90=23
student_rank_pos_p50=40
student_rank_pos_p90=124
rank_gap_p50=36
rank_gap_p90=96
rows_where_old_positive_absent_from_candidate=0
rows_where_old_positive_already_top20_under_a1=0
rows_where_student_rank_missing=0

rows_with_pairwise_preferences=0
pair_preferences_total=0
negative_judgement_type=none_ce_only
judged_negative_count_old_only=0
unjudged_candidate_ratio_old_only=0.9865367428003973
unjudged_among_label_nonpositive_old_only=1.0
old_label_positive_count_per_row_p50=2
old_label_positive_count_per_row_p90=4
old_unjudged_nonpositive_count_per_row_p50=158
old_unjudged_nonpositive_count_per_row_p90=159
```

审计结论：

```text
1. 当前 old-only overlay 的 rank gap 是真实的：
   teacher 高、A1 低，且没有 gate/dev query overlap。

2. 当前 root 不能作为 S2/S3 的训练 root 继续推进：
   old_teacher_pairwise_preferences 为空；
   judged_negative_count=0；
   old-only rows 的 label_nonpositive candidate 100% 都是 unjudged/nonpositive pressure。

3. A2-S1 负结果因此更应解释为：
   old-only rows 作为普通 CE 数据源会把大量未标注候选放进 CE 分母，
   产生隐式负压，并推动 broad/high-DF atom 风险。

4. 这不否定 A13 old-only pairwise gate。
   被否定的是 integrated old-only CE overlay data-source 方案。
```

路线修正：

```text
Stage-A 主线:
  A1-anneal best checkpoint

A2-S1:
  closed as negative data-overlay result

A2-S2 / 原 S3:
  do not run on current CE-only old-only root

后续 A2 只保留为新的 pair-only tail probe:
  init=A1-anneal best
  main=H160 clean CE
  aux=safe old-only pair source
  old-only CE weight=0 或极低
  global old-only pairwise weight 从 0.003~0.005 开始
  short 500/1000/1500 steps
  then H160 clean recovery 500/1000 steps
```

下一步不应继续训练，而是重建 safe pair-only old-only source：

```text
positive:
  qrel-positive only
  teacher_rank <= 20/100
  A1_rank > 20/100 或 absent

negative:
  judged nonrelevant only
  或明确低等级 qrel
  不使用 unjudged high-score docs
  不使用 teacher pseudo positives

training use:
  no CE denominator for old-only rows
  only gated pairwise repair
```

## A1-anneal eval 覆盖状态

复查远端 run 目录和执行记录后确认：

```text
A1-anneal best checkpoint 尚未做 M311 full-corpus smoke。
A1-anneal best checkpoint 尚未做 official M310-style surface smoke。
A1-anneal best checkpoint 尚未做完整 geometry/cost audit。
```

目前 A0/A1/A2/A2-S1 之间只有训练过程内的 H160 gate candidate-root eval 可以直接比较。这个比较面不能替代 full-corpus/official promotion gate。

当前同面排序：

```text
1. A1-anneal
   best_metric=0.6982824802398682
   best_step=2000
   sae_mrr20=0.25267544388771057
   sae_hit20=0.43467625975608826
   bm25_sae_mrr20=0.25336235761642456
   bm25_sae_hit20=0.4449201226234436
   high_df_atoms_final=3271,13090

2. A2-AUX
   best_metric=0.6961190402507782
   best_step=1500
   sae_mrr20=0.2507106363773346
   sae_hit20=0.4378105700016022
   bm25_sae_mrr20=0.2511989176273346
   bm25_sae_hit20=0.4449201226234436
   high_df_atoms_final=13090

3. A0-direct
   best_metric=0.6959828734397888
   best_step=2000
   sae_mrr20=0.24846050143241882
   sae_hit20=0.4310067892074585
   bm25_sae_mrr20=0.2496102750301361
   bm25_sae_hit20=0.4463725984096527
   high_df_atoms_final=1321,10410,13090

4. A2-S1-oldonly-CE
   best_metric=0.695105254650116
   best_step=2000
   sae_mrr20=0.25041958689689636
   sae_hit20=0.4307774603366852
   bm25_sae_mrr20=0.2513318359851837
   bm25_sae_hit20=0.44377341866493225
   high_df_atoms_final=1321,3271,10410,11760,13090
```

当前判断：

```text
在 Q2 Stage-A candidate gate 上，A1-anneal 是当前最好 checkpoint。
在 full-corpus / official / geometry promotion gate 上，A1 尚未完成全面评估，不能和 Q1 历史 best 做严格结论。
下一步若要 promotion，应先跑 A1-best 的 M311 full-corpus smoke、M310-style surface smoke 和 geometry/cost audit。
```

## A2-PositiveInjection root 构造与速度测试

用户复核 A2-S1 audit 后确认路线调整：

```text
old-only rank gap 是真信号；
old-only CE root 是错误训练形式；
A2 后续从 old-only rows as CE data 改为 old-only positives as repair targets。
```

因此新建 positive-injection root，只把 old-only qrel positives 注入 H160 clean 已有行，不复制 old-only root 的 teacher denominator / unjudged candidates。

实现脚本：

```text
scripts/research_sae_q2_a2_build_oldpos_injection_root.py
```

构造原则：

```text
base=H160 clean root
oldpos=A2-S1 old-only source 中 labels>0 的 qrel positives

只处理 base 已有 query；
不新建 old-only CE row；
candidate_k 仍为 160；
若候选已满，只替换非 qrel-positive candidate；
不替换 qrel positive；
注入行打上 old_positive_injection_flag；
row_category 改为 oldpos_injected:<base_row_category>，用于 eval 分桶。
```

保守版 root：

```text
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-v1
max_target_rows_per_query=1
max_docs_per_row=1
injected_rows=627
injected_query_count=627
injected_positive_count=627
replaced_candidate_was_qrel_positive=0
gate_overlap=0
```

全行版 v2 root，作为正式 probe 输入：

```text
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2
report=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2/q2_a2_oldpos_injection_root_report.md
summary=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2/q2_a2_oldpos_injection_root_summary.json

base_rows=87219
oldpos_unique_queries=3479
oldpos_unique_pairs=7529
oldpos_pairs_present_any_h160_before=7529
oldpos_pairs_missing_any_h160_before=0

injected_rows=980
injected_query_count=627
injected_positive_count=980
candidate_replacement_count=980
replaced_candidate_was_qrel_positive=0
injected_query_gate_overlap=0

dataset_distribution:
  fiqa=825
  nfcorpus=150
  scifact=5

row_category:
  oldpos_injected:bm25_sae_hit=960
  oldpos_injected:dense_miss=18
  oldpos_injected:not_retrieved_by_controls=2

injected_teacher_rank_p50=1
injected_teacher_rank_p90=13
injected_student_rank_p50=36
injected_student_rank_p90=121
injected_rank_gap_p50=34
injected_rank_gap_p90=114
```

判断：

```text
1. v2 root 的替换安全性过线：没有替换 qrel positive，gate query overlap 为 0。
2. 注入强度很小：980 / 87219 rows，约 1.12%。它只能作为 minimal positive repair probe，不能期待像完整新 root 一样提供大监督面。
3. SciFact 注入只有 5 条，不能用该 probe 证明 SciFact 修复；后续 promotion 仍需单独 full-corpus / official / SciFact-aware smoke。
4. oldpos_pairs_missing_any_h160_before=0 说明 H160 已覆盖这些 qrel positives；PI 的真实作用是把它们提升为当前 row 的显式 positive，而不是扩展全新 document coverage。
```

训练前按要求完成 GPU0-only 速度测试。由于 A2-S1 已观察到 `torch.compile` 在 active-k / batch shape 变化下可能反复编译，PI-tail 单独测试 compile 与 no-compile。

compile bench：

```text
session=ii42_q2_stagea_a2_pi_tail_allrows_compile_bench_v1
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-allrows-compile-bench-v1
log=/home/huoju/leask/logs/ii42_q2_stagea_a2_pi_tail_allrows_compile_bench_v1.log
torch_compile=on

batch_size=24 seconds_per_step=2.565854097066525
batch_size=32 seconds_per_step=2.6310274579678663
batch_size=40 seconds_per_step=2.65171050526745
```

no-compile b40 bench：

```text
session=ii42_q2_stagea_a2_pi_tail_allrows_nocompile_b40_bench_v1
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-allrows-nocompile-b40-bench-v1
log=/home/huoju/leask/logs/ii42_q2_stagea_a2_pi_tail_allrows_nocompile_b40_bench_v1.log
torch_compile=off
batch_size=40
seconds_per_step=1.7146943476652572
```

选择：

```text
A2-PI-tail 正式训练使用 torch_compile=off、batch_size=40。
理由：no-compile b40 明显快于 compile b40；PI-tail 没有 aux path，batch 40 显存安全，且该 probe 目标是低 LR A1-tail repair，不需要为了和 from-scratch A0/A1/A2 的 batch=24 保持完全同形而牺牲吞吐。
```

正式 probe 配置：

```text
Run:
  A2-PI-tail-v1

Init:
  /home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt

Train root:
  /home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2

Eval root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean

Loss:
  CE only
  no old-only pairwise
  no aux
  no KL / no reconstruction / no complement

Active-k:
  fixed q64/d96

LR:
  1.5e-6

Steps:
  1500
  save/eval at 250,500,1000,1500
```

正式训练已启动：

```text
session=ii42_q2_stagea_a2_pi_tail_allrows_v2_nocompile_v1
created=2026-06-22T05:33:47Z
host_script=/home/huoju/leask/logs/ii42_q2_stagea_a2_pi_tail_allrows_v2_nocompile_v1.host.sh
log=/home/huoju/leask/logs/ii42_q2_stagea_a2_pi_tail_allrows_v2_nocompile_v1.log
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1

TRAIN_ROOT=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2
INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
RUN_ID=a2-pi-tail
RUN_SUFFIX=allrows-v2-nocompile-v1
TRAIN_STEPS=1500
TRAIN_BATCH_SIZE=40
LR=1.5e-6
TORCH_COMPILE=off

docker:
  --gpus device=0
  CUDA_VISIBLE_DEVICES=0
  NVIDIA_VISIBLE_DEVICES=0
```

启动后只读检查：

```text
GPU0: 5238 MiB, 95% util
GPU1: 1 MiB, 0% util
```

step250 首个验收点：

```text
step=250
elapsed_seconds=551.3015389909851
selection_metric=0.6956847906112671
sae_mrr20=0.25265365839004517
sae_hit20=0.43031877279281616
bm25_sae_mrr20=0.25344032049179077
bm25_sae_hit20=0.4422444701194763
high_df_atoms>=0.10: 3271,13090
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step250.pt
best_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_best.pt
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/df_idf_snapshots/step000250_train_ema.pt
```

对比 A1：

```text
A1 best_metric=0.6982824802398682
A2-PI-tail step250 delta=-0.0025976896286010742
```

判断：

```text
step250 不是正信号，整体 candidate gate 已低于 A1-best。
但 high-DF atoms 仍为 A1 的 3271,13090，没有出现 A2-S1 那种 early broad-atom 扩散。
继续观察 step500；若 step500 仍低于 A1 且没有恢复趋势，应考虑提前关闭 PI-tail 或只保留到 500/1000 checkpoint 做诊断。
```

step500：

```text
step=500
elapsed_seconds=969.615318251017
selection_metric=0.6962621212005615
sae_mrr20=0.25286731123924255
sae_hit20=0.43054813146591187
bm25_sae_mrr20=0.2536354064941406
bm25_sae_hit20=0.4426267147064209
high_df_atoms>=0.10: 3271,13090
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step500.pt
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/df_idf_snapshots/step000500_train_ema.pt
```

对比：

```text
step250 -> step500 delta=+0.0005773305892944336
A1 best_metric=0.6982824802398682
step500 vs A1 delta=-0.0020203590393066406
```

判断：

```text
step500 有轻微恢复，但仍明显低于 A1。
geometry 风险暂时可控：high-DF crossing 与 A1 一样仍为 3271,13090，没有出现 A2-S1 的 5-6 个 high-DF atom 扩散。
继续跑到 step1000；若 step1000 仍低于 A1 且没有 oldpos 专项收益证据，则 A2-PI-tail 不应接 clean recovery，A2 Stage-A 方向应关闭或转为 Stage-B focused repair 线索。
```

step750 中间 eval：

```text
step=750
elapsed_seconds=1386.2072801010218
selection_metric=0.6985585987567902
sae_mrr20=0.2533842921257019
sae_hit20=0.43154191970825195
bm25_sae_mrr20=0.25425004959106445
bm25_sae_hit20=0.4443085491657257
high_df_atoms>=0.10: 3271,13090
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/df_idf_snapshots/step000750_train_ema.pt
```

对比：

```text
A1 best_metric=0.6982824802398682
step750 vs A1 delta=+0.00027611851692199707
```

判断：

```text
step750 首次超过 A1 candidate-gate best，是 A2-PI-tail 的第一个正信号。
bm25_sae_mrr20 高于 A1，但 hit20 仍略低于 A1；selection_metric 过线但幅度很小。
step750 不在 save-checkpoint-steps 内，因此无 step750 checkpoint；若 best selection 更新，bm25sae_stagea_best.pt 应指向该评估点附近状态。
继续跑到 step1000/1500，再决定是否接 clean recovery。
```

step1000：

```text
step=1000
elapsed_seconds=1801.6664747130126
selection_metric=0.6941734254360199
sae_mrr20=0.2511495053768158
sae_hit20=0.42840760946273804
bm25_sae_mrr20=0.2521582841873169
bm25_sae_hit20=0.442015141248703
high_df_atoms>=0.10: 13090
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step1000.pt
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/df_idf_snapshots/step001000_train_ema.pt
```

判断：

```text
step1000 明显回落，低于 A1，也低于 step750。
geometry 角度 high-DF 从 3271,13090 降为 13090，但 retrieval gate 没有同步变好。
当前模式更像窄窗口 positive injection repair：step750 有轻微正信号，但继续 CE tail 会过训或破坏 gate。
继续观察 step1250/1500；若不再超过 step750，A2-PI-tail best 只保留为短程 repair checkpoint，不直接视为稳定 Stage-A 主 checkpoint。
```

step1250：

```text
step=1250
elapsed_seconds=2216.9563689439674
selection_metric=0.694605141878128
sae_mrr20=0.24784553050994873
sae_hit20=0.43115970492362976
bm25_sae_mrr20=0.24884411692619324
bm25_sae_hit20=0.4457610249519348
high_df_atoms>=0.10: 3271,13090
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/df_idf_snapshots/step001250_train_ema.pt
```

判断：

```text
step1250 仍低于 A1 和 step750，未确认 step750 的正信号可稳定维持。
bm25_sae_hit20 高于 A1，但 MRR 明显下降，说明更多像 top20 coverage 变化，不是更好的 top-rank ranking。
因只剩 250 step，继续跑完 step1500，最终按 best checkpoint 与 final checkpoint 分开判定。
```

step1500 final：

```text
step=1500
elapsed_seconds=2631.833040967991
selection_metric=0.6926257312297821
sae_mrr20=0.24625995755195618
sae_hit20=0.4294014275074005
bm25_sae_mrr20=0.24739983677864075
bm25_sae_hit20=0.44522589445114136
high_df_atoms>=0.10: 3271,10410,11760,13090
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step1500.pt
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/df_idf_snapshots/step001500_train_ema.pt
summary=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_summary.json
```

summary confirmed best:

```text
best_step=750
best_metric=0.6985585987567902
best_path=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_best.pt
best_sae_mrr20=0.2533842921257019
best_sae_hit20=0.43154191970825195
best_bm25_sae_mrr20=0.25425004959106445
best_bm25_sae_hit20=0.4443085491657257
best_high_df_atoms>=0.10: 3271,13090

saved_step_checkpoints:
  step250=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step250.pt
  step500=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step500.pt
  step1000=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step1000.pt
  step1500=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_step1500.pt
```

完成状态：

```text
tmux session ended
GPU0 idle
GPU1 idle
no checkpoint deleted
```

A2-PI-tail 结论：

```text
1. PositiveInjection tail 有一个短程正信号：
   step750 best_metric=0.6985585987567902，比 A1 高 +0.00027611851692199707。

2. 该正信号不稳定：
   step1000=0.6941734254360199
   step1250=0.694605141878128
   step1500=0.6926257312297821

3. final checkpoint 不可用作 Stage-A 主 checkpoint：
   final 明显低于 A1，并且 high-DF atom 扩散到 3271,10410,11760,13090。

4. best checkpoint 只能作为 short-tail repair probe：
   它略高于 A1 的 candidate-gate selection_metric，bm25_sae_mrr20 也高于 A1；
   但 sae_hit20 / bm25_sae_hit20 没有全面超过 A1，且 online eval 没有 oldpos_injected bucket。
```

后续判断：

```text
不建议直接用 A2-PI-tail final。
是否接 clean recovery，只能从 step750 best 开始，不能从 step1500 final 开始。
在启动 recovery 前，最好先对 step750 best 做一个 targeted oldpos_injected bucket eval / audit；否则没有证据说明它真的修复了 old-only positive，而不是 candidate-gate noise。
```

## A2-PI-tail targeted oldpos bucket eval

为确认 step750 best 是否真的修复 oldpos，而不是 candidate-gate noise，新增 post-hoc group eval 脚本：

```text
scripts/research_sae_q2_eval_checkpoint_groups.py
```

该脚本复用训练脚本的 retriever/scorer/evaluate_model，只读 checkpoint + candidate root，输出 group metrics JSON；不训练、不写 checkpoint。

同面诊断 root：

```text
candidate_root=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2
```

A1 baseline：

```text
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
idf=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/df_idf_snapshots/step002000_train_ema.pt
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/posthoc_group_eval_a1_best_on_oldpos_root.json
```

A2-PI best：

```text
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_best.pt
idf=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/df_idf_snapshots/step000750_train_ema.pt
output=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/posthoc_group_eval_a2_pi_best_on_oldpos_root.json
```

关键对比：

```text
group=all
rows=87219
A1 bm25_sae_mrr20=0.33510464429855347
A2 bm25_sae_mrr20=0.3522220849990845
delta=+0.017117440700531006
A1 bm25_sae_hit20=0.5280386209487915
A2 bm25_sae_hit20=0.5484470129013062
delta=+0.02040839195251465

group=category:oldpos_injected:bm25_sae_hit
rows=960
A1 bm25_sae_mrr20=0.02057049423456192
A2 bm25_sae_mrr20=0.0347396545112133
delta=+0.014169160276651382
A1 bm25_sae_hit20=0.26249998807907104
A2 bm25_sae_hit20=0.328125
delta=+0.06562501192092896

group=category:oldpos_injected:dense_miss
rows=18
A1 bm25_sae_mrr20=0.002923976629972458
A2 bm25_sae_mrr20=0.05833332985639572
delta=+0.055409353226423264
A1 bm25_sae_hit20=0.0555555559694767
A2 bm25_sae_hit20=0.1111111119389534
delta=+0.0555555559694767

group=category:oldpos_injected:not_retrieved_by_controls
rows=2
A1/A2 both zero
```

判断：

```text
1. step750 best 确实修复了 oldpos_injected bucket，不是纯 candidate-gate noise。
2. 修复主要来自 fiqa/nfcorpus 的 bm25_sae_hit oldpos rows；dense_miss 样本太少，只能作方向参考。
3. final 退化说明 repair window 很短；后续若执行 recovery，必须从 step750 best 开始，而不是 step1500 final。
4. A2-PI best 满足“focused repair 有正信号”的最低条件，可以接一个短 clean recovery probe。
```

## A2-PI clean recovery 启动计划

依据 targeted oldpos eval，执行短 clean recovery：

```text
Run:
  A2-PI-recovery-v1

Init:
  /home/huoju/leask/runs/ii42-q2-stagea-a2-pi-tail-b1500-allrows-v2-nocompile-v1/bm25sae_stagea_best.pt
  # A2-PI-tail step750 best，不使用 step1500 final

Train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean

Eval root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean

Loss:
  CE only
  no old-only pairwise
  no aux
  no KL / no reconstruction / no complement

Active-k:
  fixed q64/d96

LR:
  1.5e-6

Steps:
  1000
  save/eval at 250,500,1000

Batch / compile:
  batch_size=40
  torch_compile=off
```

正式 recovery 已启动：

```text
session=ii42_q2_stagea_a2_pi_recovery_from_pi_step750_best_nocompile_v1
tmux_pane_pid=416563
host_script_pid=416564
docker_python_pid=416616
container=aef15047c2b5
output_dir=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1
log=/home/huoju/leask/logs/ii42_q2_stagea_a2_pi_recovery_from_pi_step750_best_nocompile_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stagea_a2_pi_recovery_from_pi_step750_best_nocompile_v1.host.sh

docker:
  --gpus device=0
  CUDA_VISIBLE_DEVICES=0
  NVIDIA_VISIBLE_DEVICES=0
```

启动后只读检查：

```text
GPU0: 5238 MiB, 100% util
GPU1: 1 MiB, 0% util
```

step250：

```text
step=250
elapsed_seconds=544.8858221429982
selection_metric=0.6975164711475372
sae_mrr20=0.25186437368392944
sae_hit20=0.4306245744228363
bm25_sae_mrr20=0.25282570719718933
bm25_sae_hit20=0.4446907639503479
high_df_atoms>=0.10: 3271,13090
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/bm25sae_stagea_step250.pt
best_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/bm25sae_stagea_best.pt
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/df_idf_snapshots/step000250_train_ema.pt
```

判断：

```text
step250 低于 A1 best=0.6982824802398682，也低于 PI-tail step750 best=0.6985585987567902。
它高于 PI-tail 后段退化点，说明 clean recovery 有恢复作用，但暂时没有恢复到可超过 A1 的水平。
high-DF 暂时保持 3271,13090，没有 final PI-tail 那种 4 个 high-DF atom 扩散。
继续看 step500。
```

step500：

```text
step=500
elapsed_seconds=966.1452116059954
selection_metric=0.6925345063209534
sae_mrr20=0.2495717853307724
sae_hit20=0.42695513367652893
bm25_sae_mrr20=0.2505958080291748
bm25_sae_hit20=0.44193869829177856
high_df_atoms>=0.10: 3271,13090
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/bm25sae_stagea_step500.pt
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/df_idf_snapshots/step000500_train_ema.pt
```

判断：

```text
step500 明显退化，低于 A1、PI-tail best 和 recovery step250。
当前 recovery 不成立；它没有把 focused PI repair 稳定迁移回 clean H160 gate。
因已启动到 1000 且只剩后半段，继续跑完形成完整负结果，但不再基于该 recovery 启动后续实验。
```

step750：

```text
step=750
elapsed_seconds=1384.2927172919735
selection_metric=0.6932654976844788
sae_mrr20=0.24984212219715118
sae_hit20=0.4275667071342468
bm25_sae_mrr20=0.25086814165115356
bm25_sae_hit20=0.4423973560333252
high_df_atoms>=0.10: 3271,13090
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/df_idf_snapshots/step000750_train_ema.pt
```

step1000 final：

```text
step=1000
elapsed_seconds=1802.462942785991
selection_metric=0.6930990666151047
sae_mrr20=0.24819165468215942
sae_hit20=0.42741379141807556
bm25_sae_mrr20=0.24932564795017242
bm25_sae_hit20=0.44377341866493225
high_df_atoms>=0.10: 3271,13090
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/bm25sae_stagea_step1000.pt
idf_snapshot=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/df_idf_snapshots/step001000_train_ema.pt
summary=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/bm25sae_stagea_summary.json
```

summary confirmed best:

```text
best_step=250
best_metric=0.6975164711475372
best_path=/home/huoju/leask/runs/ii42-q2-stagea-a2-pi-recovery-b1000-from-pi-step750-best-nocompile-v1/bm25sae_stagea_best.pt
best_sae_mrr20=0.25186437368392944
best_sae_hit20=0.4306245744228363
best_bm25_sae_mrr20=0.25282570719718933
best_bm25_sae_hit20=0.4446907639503479
best_high_df_atoms>=0.10: 3271,13090
```

完成状态：

```text
tmux session ended
GPU0 idle
GPU1 idle
no checkpoint deleted
```

A2-PI-recovery 结论：

```text
clean recovery 从 PI-tail step750 best 开始，但未能稳定保留 focused repair 收益。

recovery best=0.6975164711475372 < A1 best=0.6982824802398682
recovery final=0.6930990666151047 << A1 best

因此不接受 A2-PI-recovery 作为 Stage-A 主 checkpoint。
A2-PI-tail step750 仍保留为“oldpos positive injection 确有短程 repair 信号”的诊断 checkpoint，
但它没有通过 clean recovery 转化为稳定 Stage-A recipe。
```

当前 Stage-A 决策：

```text
Stage-A primary:
  A1-anneal best
  /home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt

A2-AUX:
  implementation/geometry signal only，不是质量胜出。

A2-S1:
  negative，old-only CE denominator unsafe。

A2-PI-tail:
  step750 short repair positive，targeted oldpos bucket 确认有效；
  final negative，不能直接用。

A2-PI-recovery:
  negative，不能把 short repair 稳定转成 clean Stage-A checkpoint。

结论：
  关闭 Stage-A A2 训练主线。
  A13/old-only 信号后移到 Stage-B / Stage-C focused repair，
  或只作为 targeted repair rows / diagnostics 使用。
  下一步若推进，应先对 A1-anneal best 做 M311 full-corpus smoke、official M310-style surface smoke 和 geometry/cost audit。
```

## Stage-B 主线决策

用户给出 Stage-B 总体决策后，Stage-A 正式收敛：

```text
Stage-A promoted init:
  /home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt

A2-AUX:
  old-only aux 实现有效，但质量不超过 A1。

A2-S1:
  old-only rows 作为普通 CE 数据源失败。

A2-PI:
  oldpos positive injection 有短程修复信号，但不稳定；
  PI-tail final high-DF 扩散，clean recovery 未保留收益。
```

Stage-B 主线改为：

```text
A1 init
+ H160 clean root
+ q64/d96
+ m310-style latent scorer
+ sparse-dot auxiliary channel
+ fixed BM25 boost
+ clean multi-positive CE
+ full-corpus sweep 选 checkpoint
```

明确禁止进入 Stage-B 主训练：

```text
oldpos CE / old-only CE
oldpos positive injection
teacher KL / dense_scores KL
reconstruction / complement
BM25 noharm loss
mined-hard unjudged FP negatives
row_weight / weighted sampling
TREC explicit-negative objective
learned global fusion scale
q96 teacher -> q64 KL distillation
```

## Stage-B B0 frozen profile candidate eval

B0 先做 frozen profile smoke，不直接开 9000-step 主训。

注意：现有 M311 full-corpus latent-BM25 eval 只支持 `latent + BM25`，official sparse-index eval 支持 `sparse_dot + BM25`；Stage-B 训练 scorer 是 `latent + sparse_dot + BM25`。因此先跑 candidate/oldpos root 的完整 combined scorer profile eval，再准备 full-corpus smoke，避免把不同 eval surface 混作同一指标。

新增/更新：

```text
scripts/research_sae_q2_eval_checkpoint_groups.py
  增加 profile override:
    --override-m310-latent-weight
    --override-m310-sparse-dot-weight
    --override-score-fusion-sae-weight
    --override-score-fusion-bm25-weight

scripts/run_q2_stageb_b0_candidate_profiles_gpu0.sh
  GPU0-only detached tmux launcher
  对 A1 frozen checkpoint 跑 gate root + oldpos root 的四个 profile
```

B0 candidate profile run 已启动：

```text
session=ii42_q2_stageb_b0_a1_frozen_profile_candidate_eval_v1
run_name=ii42-q2-stageb-b0-a1-frozen-profile-candidate-eval-v1
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b0-a1-frozen-profile-candidate-eval-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b0_a1_frozen_profile_candidate_eval_v1.log
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
idf=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/df_idf_snapshots/step002000_train_ema.pt
gate_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
oldpos_root=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2
```

Profiles:

```text
latent_only:
  latent=1.0
  sparse_dot=0.0
  semantic_scale=1.0
  bm25=0.000001

latent_bm25_046:
  latent=1.0
  sparse_dot=0.0
  semantic_scale=1.0
  bm25=0.46

B-low:
  latent=1.0
  sparse_dot=0.5
  semantic_scale=1.0
  bm25=0.46

B-m310:
  latent=1.0
  sparse_dot=1.0
  semantic_scale=1.0
  bm25=0.75
```

启动后只读检查：

```text
GPU0: 524 MiB, 0% util during first load
GPU1: 1 MiB, 0% util
```

B0 candidate profile eval 完成：

```text
output=/home/huoju/leask/runs/ii42-q2-stageb-b0-a1-frozen-profile-candidate-eval-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b0-a1-frozen-profile-candidate-eval-v1/b0_candidate_profile_summary.json
tmux session ended
GPU0 idle
GPU1 idle
```

H160 gate root all rows：

```text
latent_only:
  bm25_sae_mrr20=0.255597621
  bm25_sae_hit20=0.450194925

latent_bm25_046:
  bm25_sae_mrr20=0.295765340
  bm25_sae_hit20=0.681217015

B-low:
  bm25_sae_mrr20=0.263767570
  bm25_sae_hit20=0.535585940

B-m310:
  bm25_sae_mrr20=0.271198899
  bm25_sae_hit20=0.591544986
```

oldpos root all rows：

```text
latent_only:
  bm25_sae_mrr20=0.338914394
  bm25_sae_hit20=0.536052942

latent_bm25_046:
  bm25_sae_mrr20=0.403603643
  bm25_sae_hit20=0.693232000

B-low:
  bm25_sae_mrr20=0.379361868
  bm25_sae_hit20=0.603641391

B-m310:
  bm25_sae_mrr20=0.386848778
  bm25_sae_hit20=0.631892145
```

oldpos injected bucket:

```text
category:oldpos_injected:bm25_sae_hit, rows=960

latent_only:
  bm25_sae_mrr20=0.028769452
  bm25_sae_hit20=0.319791675

latent_bm25_046:
  bm25_sae_mrr20=0.068021014
  bm25_sae_hit20=0.467708319

B-low:
  bm25_sae_mrr20=0.049068116
  bm25_sae_hit20=0.380208343

B-m310:
  bm25_sae_mrr20=0.053869013
  bm25_sae_hit20=0.396874994
```

判断：

```text
1. candidate/oldpos surface 上 latent+BM25 0.46 最强，B-m310 次之，B-low 更保守。
2. 这不能直接决定 Stage-B profile，因为 candidate gate 与 official/full-corpus 历史上排序失配。
3. sparse_dot channel 在 frozen A1 candidate eval 中没有立刻提升 combined profile，甚至弱于 latent_bm25_046；是否训练后有价值要靠 B1/B2 和 full-corpus sweep 判断。
4. 下一步跑 M311 full-corpus smoke，显式使用 q64/d96 encode+clip 与 m310-style latent settings。
```

## Stage-B B0 M311 latent full-corpus smoke

新增：

```text
scripts/run_q2_stageb_b0_m311_latent_profiles_gpu0.sh
```

目的：

```text
对 A1-anneal best 做 frozen M311 full-corpus latent profile smoke；
不启动 B1/B2 训练；
用 full-corpus 三域结果校正 candidate/oldpos surface 的 profile 倾向。
```

限制：

```text
当前 M311 latent-BM25 evaluator 只支持 latent_m310 + BM25；
它不能把 sparse_dot 加入 full-corpus scorer。
因此 B-low / B-m310 在此处只是 latent+BM25 approximation：

B-low approx:
  latent=1.0
  sparse_dot=not_included
  BM25=0.46

B-m310 approx:
  latent=1.0
  sparse_dot=not_included
  BM25=0.75
```

配置：

```text
run_name=ii42-q2-stageb-b0-a1-frozen-m311-latent-profiles-v1
session=ii42_q2_stageb_b0_a1_frozen_m311_latent_profiles_v1
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
corpus_base=/home/huoju/leask/runs/ii42-m310b-official-roots-v1
datasets=scifact nfcorpus fiqa
q_active_k=64
d_active_k=96
encode_query_feature_k=64
encode_doc_feature_k=96
max_df_ratio=0.12
latent_bm25_tf_transform=binary
latent_bm25_query_transform=raw
latent_bm25_length_mode=l0
latent_bm25_b=0.0
fusion_mode=additive
GPU=0 only
```

Profile：

```text
latent_only:
  latent=1.0
  BM25=0.000001

b_low_latent_bm25046:
  latent=1.0
  BM25=0.46

b_m310_latent_bm25075:
  latent=1.0
  BM25=0.75
```

说明：

```text
max_df_ratio=0.12 是为了保持 M311 smoke 与 Q1-DATA M311 边界可比；
它不是 Stage-B scorer 永久依赖。
如需验证 no hard DF cap，需要单独跑 no-cap ablation。
```

B0 M311 latent full-corpus smoke 完成：

```text
output=/home/huoju/leask/runs/ii42-q2-stageb-b0-a1-frozen-m311-latent-profiles-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b0-a1-frozen-m311-latent-profiles-v1/b0_m311_latent_profile_summary.json
tmux session ended
GPU0 idle
GPU1 idle
```

三域 macro，`bm25_latent_bm25_score_fusion`：

| profile | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: |
| latent_only score_fusion | 0.014204 | 0.005322 | 0.260871 | 0.004187 |
| b_low_latent_bm25046 | 0.063553 | 0.050250 | 0.492485 | 0.042046 |
| b_m310_latent_bm25075 | 0.158391 | 0.171326 | 0.502694 | 0.101118 |

注意：

```text
latent_only 的 score_fusion 使用 BM25=0.000001；
因此 recall@100 会被极小 BM25 tie-break 污染。
真正 pure latent 要看 latent_bm25:
  scifact recall@100=0.023611
  nfcorpus recall@100=0.024832
  fiqa recall@100=0.001543
  macro recall@100≈0.016662
```

分域 `bm25_latent_bm25_score_fusion`：

| profile | dataset | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| b_low_latent_bm25046 | scifact | 0.074854 | 0.087372 | 0.857056 | 0.079928 |
| b_low_latent_bm25046 | nfcorpus | 0.087303 | 0.041072 | 0.198312 | 0.021372 |
| b_low_latent_bm25046 | fiqa | 0.028502 | 0.022306 | 0.422087 | 0.024837 |
| b_m310_latent_bm25075 | scifact | 0.203728 | 0.299640 | 0.860389 | 0.200546 |
| b_m310_latent_bm25075 | nfcorpus | 0.183337 | 0.124610 | 0.204393 | 0.044879 |
| b_m310_latent_bm25075 | fiqa | 0.088109 | 0.089727 | 0.443300 | 0.057930 |

BM25 baseline，同一 M311 corpus：

| dataset | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.632982 | 0.663177 | 0.882556 | 0.622866 |
| nfcorpus | 0.516081 | 0.305761 | 0.236000 | 0.138497 |
| fiqa | 0.300308 | 0.237551 | 0.508214 | 0.188892 |

判断：

```text
1. A1 frozen 的 latent_m310 full-corpus surface 仍然很弱；这不是可直接 promote 的 Stage-B surface。
2. 在 latent+BM25 approximation 中，BM25=0.75 明显强于 BM25=0.46：
   macro mrr@20 0.158391 vs 0.063553，
   macro ndcg@10 0.171326 vs 0.050250，
   macro map@100 0.101118 vs 0.042046。
3. 两个 latent+BM25 approximation 仍显著低于 BM25 baseline，说明 frozen A1 还没有 full-corpus ranking 能力；
   Stage-B clean CE 的必要性成立。
4. 这个结果不直接等价于 B-low/B-m310 训练 scorer，因为 sparse_dot 没有进入 M311 evaluator。
5. B1 仍应跑 B1-low 和 B1-m310 两个 2000-step short smoke；
   但 full-corpus smoke 给出一个倾向：如果只看 frozen M311 approximation，B-m310 更优。
```

## Stage-B B0 official sparse full-corpus smoke

新增/更新：

```text
scripts/research_sae_m110_full_corpus_index_eval.py
  新增可选参数：
    --encode-doc-feature-k
    --encode-query-feature-k
  默认 0，不改变旧行为。

scripts/run_q2_stageb_b0_official_sparse_profiles_gpu0.sh
  GPU0-only detached tmux launcher
```

目的：

```text
补 B0 的 official/sparse-side full-corpus smoke；
评估 A1 frozen checkpoint 的 sparse_dot + BM25 surface；
仍不启动 B1/B2 训练。
```

限制：

```text
M110 sparse evaluator 只支持 sparse_dot + BM25；
它不包含 latent_m310。
因此 sparse_bm25046 / sparse_bm25075 只是 B-low / B-m310 的 sparse-side approximation。
```

配置：

```text
run_name=ii42-q2-stageb-b0-a1-frozen-official-sparse-profiles-v1
session=ii42_q2_stageb_b0_a1_frozen_official_sparse_profiles_v1
checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
corpus_base=/home/huoju/leask/runs/ii42-m310b-official-roots-v1
datasets=scifact nfcorpus fiqa
q_active_k=64
d_active_k=96
encode_query_feature_k=64
encode_doc_feature_k=96
max_df_ratio=0.12
fusion_mode=additive
GPU=0 only
```

B0 official sparse smoke 完成：

```text
output=/home/huoju/leask/runs/ii42-q2-stageb-b0-a1-frozen-official-sparse-profiles-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b0-a1-frozen-official-sparse-profiles-v1/b0_official_sparse_profile_summary.json
tmux session ended
GPU0 idle
GPU1 idle
```

三域 macro：

| surface | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: |
| sparse_only / sae | 0.011568 | 0.005283 | 0.017549 | 0.001380 |
| sparse_bm25046 | 0.062701 | 0.049481 | 0.491381 | 0.043373 |
| sparse_bm25075 | 0.154607 | 0.168862 | 0.500762 | 0.100792 |
| BM25 | 0.483124 | 0.402163 | 0.542257 | 0.316752 |
| dense | 0.634198 | 0.540763 | 0.706388 | 0.446407 |

分域 sparse-side policy：

| surface | dataset | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| sparse_only | scifact | 0.003187 | 0.004933 | 0.030278 | 0.002839 |
| sparse_only | nfcorpus | 0.031518 | 0.010915 | 0.022370 | 0.001302 |
| sparse_only | fiqa | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| sparse_bm25046 | scifact | 0.075222 | 0.086564 | 0.857056 | 0.080902 |
| sparse_bm25046 | nfcorpus | 0.082158 | 0.036181 | 0.200161 | 0.023236 |
| sparse_bm25046 | fiqa | 0.030723 | 0.025700 | 0.416925 | 0.025981 |
| sparse_bm25075 | scifact | 0.197736 | 0.292457 | 0.858722 | 0.194064 |
| sparse_bm25075 | nfcorpus | 0.172929 | 0.118921 | 0.208791 | 0.045938 |
| sparse_bm25075 | fiqa | 0.093155 | 0.095210 | 0.434774 | 0.062373 |

判断：

```text
1. A1 frozen 的 sparse_dot full-corpus surface 也很弱：
   macro recall@100=0.017549，FIQA sparse-only 为 0。
2. sparse+BM25 approximation 与 M311 latent approximation 方向一致：
   BM25=0.75 明显强于 BM25=0.46。
3. frozen B0 不能证明 B-m310 训练一定优于 B-low；
   但它证明如果只看 frozen full-corpus surface，BM25 0.75 是更强 policy。
4. B1 仍按计划跑两个 2000-step short smoke：
   B1-low 和 B1-m310；
   profile selection 以 B1 checkpoint 的 M311/official smoke 为准，不按 candidate gate promotion。
```

## Stage-B B1 clean CE short smoke

新增：

```text
scripts/run_q2_stageb_b1_clean_ce_gpu0.sh
```

运行：

```text
session=q2_stageb_b1_clean_ce_q64d96_b2000_v1
run_id=both
log=/home/huoju/leask/logs/q2_stageb_b1_clean_ce_q64d96_b2000_v1.log
summary=/home/huoju/leask/runs/q2-stageb-b1-clean-ce-q64d96-b2000-v1-summary.json
init=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
train_root=H160 clean train
eval_root=H160 clean gate
steps=2000
batch=40
lr=5.0e-6
torch_compile=off
GPU=0 only
```

Profiles：

```text
B1-low:
  run=ii42-q2-stageb-b1-low-a1-h160-clean-ce-q64d96-b2000-v1
  score_B=latent1 + sparse_dot0.5 + BM25_0.46

B1-m310:
  run=ii42-q2-stageb-b1-m310-a1-h160-clean-ce-q64d96-b2000-v1
  score_B=latent1 + sparse_dot1.0 + BM25_0.75
```

Candidate gate results：

| run | step | selection | bm25_sae_mrr20 | bm25_sae_hit20 | sae_mrr20 | sae_hit20 | high-DF atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B1-low | 250 | 0.805998 | 0.268654 | 0.537344 | 0.250273 | 0.430472 | 2 |
| B1-low | 500 | 0.792747 | 0.264500 | 0.528247 | 0.251257 | 0.424585 | 2 |
| B1-low | 750 | 0.792232 | 0.266814 | 0.525419 | 0.249528 | 0.426267 | 3 |
| B1-low | 1000 | 0.795954 | 0.265643 | 0.530311 | 0.245684 | 0.425197 | 4 |
| B1-low | 1500 | 0.807100 | 0.269527 | 0.537574 | 0.245890 | 0.427872 | 6 |
| B1-low | 2000 | 0.814981 | 0.272667 | 0.542313 | 0.248864 | 0.429631 | 11 |
| B1-m310 | 250 | 0.864468 | 0.275293 | 0.589175 | 0.254872 | 0.430013 | 2 |
| B1-m310 | 500 | 0.857898 | 0.272851 | 0.585047 | 0.251663 | 0.427567 | 2 |
| B1-m310 | 750 | 0.849375 | 0.269679 | 0.579696 | 0.249817 | 0.429325 | 4 |
| B1-m310 | 1000 | 0.847669 | 0.268815 | 0.578855 | 0.247590 | 0.425656 | 4 |
| B1-m310 | 1500 | 0.851562 | 0.269190 | 0.582371 | 0.248104 | 0.427567 | 6 |
| B1-m310 | 2000 | 0.859703 | 0.273739 | 0.585964 | 0.249285 | 0.428255 | 11 |

判断：

```text
1. B1-m310 在 candidate gate 上明显强于 B1-low：
   best 0.864468 vs 0.814981；
   final 0.859703 vs 0.814981。
2. 两个 profile 都出现后段 high-DF 扩散：
   B1-low final=11；
   B1-m310 final=11。
3. B1-m310 扩散更晚：
   step250/500 high-DF 仍为 [3271,13090]；
   step750 后扩到 4。
4. candidate gate 不能 promotion；
   B1 full-corpus smoke 至少应覆盖 early checkpoint 和 final checkpoint。
```

推荐 B1 full-corpus smoke checkpoint：

```text
B1-low:
  step250
  step1000
  step2000

B1-m310:
  step250
  step500
  step1000
  step2000
```

### B1 M311 latent checkpoint sweep

新增：

```text
scripts/run_q2_stageb_b1_m311_checkpoint_sweep_gpu0.sh
```

运行完成：

```text
run_name=ii42-q2-stageb-b1-m311-checkpoint-sweep-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b1-m311-checkpoint-sweep-v1/b1_m311_checkpoint_sweep_summary.json
tmux session ended
GPU0 idle
GPU1 idle
```

限制：

```text
M311 sweep 只评估 latent_m310 + BM25 approximation；
sparse_dot 不进入 scorer。
BM25 weight 按各自 B1 profile：
  B1-low: 0.46
  B1-m310: 0.75
```

三域 macro，`bm25_latent_bm25_score_fusion`：

| checkpoint | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: |
| b1_low_step250 | 0.063557 | 0.050485 | 0.492491 | 0.042004 |
| b1_low_step1000 | 0.064611 | 0.051929 | 0.494411 | 0.042096 |
| b1_low_step2000 | 0.064577 | 0.053000 | 0.495094 | 0.042811 |
| b1_m310_step250 | 0.159110 | 0.170569 | 0.502926 | 0.100744 |
| b1_m310_step500 | 0.156593 | 0.168656 | 0.501710 | 0.098125 |
| b1_m310_step1000 | 0.160290 | 0.173044 | 0.501630 | 0.099912 |
| b1_m310_step2000 | 0.160224 | 0.173016 | 0.502226 | 0.101138 |

判断：

```text
1. M311 latent approximation 明确偏向 B1-m310。
2. B1-low 随训练略升，但绝对值远低于 B1-m310。
3. B1-m310 step1000/step2000 的 MRR/NDCG 接近；
   step2000 MAP 最好，step250 Recall@100 最好且 high-DF 最干净。
4. 因为 B1-m310 后段 high-DF 扩散，不能只按 M311 macro 直接选 step2000；
   还需要 official/sparse sweep 与 geometry/cost 判断。
```

### B1 official sparse checkpoint sweep

新增：

```text
scripts/run_q2_stageb_b1_official_sparse_checkpoint_sweep_gpu0.sh
```

运行完成：

```text
run_name=ii42-q2-stageb-b1-official-sparse-checkpoint-sweep-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b1-official-sparse-checkpoint-sweep-v1/b1_official_sparse_checkpoint_sweep_summary.json
tmux session ended
GPU0 idle
GPU1 idle
```

限制：

```text
official sparse sweep 只评估 sparse_dot + BM25 approximation；
latent_m310 不进入 scorer。
BM25 weight 按各自 B1 profile：
  B1-low: 0.46
  B1-m310: 0.75
```

三域 macro，`bm25_sae_policy_sparse_bm25`：

| checkpoint | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: |
| b1_low_step250 | 0.063485 | 0.049660 | 0.491414 | 0.044004 |
| b1_low_step1000 | 0.065446 | 0.052375 | 0.493126 | 0.044270 |
| b1_low_step2000 | 0.065079 | 0.053124 | 0.493774 | 0.044180 |
| b1_m310_step250 | 0.155298 | 0.167913 | 0.500769 | 0.100359 |
| b1_m310_step500 | 0.158106 | 0.170263 | 0.500922 | 0.101928 |
| b1_m310_step1000 | 0.160483 | 0.174259 | 0.501527 | 0.104302 |
| b1_m310_step2000 | 0.155870 | 0.169442 | 0.500246 | 0.099789 |

判断：

```text
1. official sparse approximation 同样明确偏向 B1-m310。
2. B1-m310 step1000 是 official sparse 的 macro MRR/NDCG/Recall/MAP 全部最优。
3. B1-m310 step2000 在 M311 latent approximation 上 MAP 最好，
   但 official sparse 下回落，且 candidate-side high-DF 已扩到 11。
4. B1-m310 step250/500 geometry 更干净，但 full-corpus approximation 指标低于 step1000。
```

### B1 profile 决策

B1 两个 full-corpus approximation 面一致：

```text
M311 latent approximation:
  B1-m310 >> B1-low
  best MRR/NDCG around step1000/2000

official sparse approximation:
  B1-m310 >> B1-low
  best overall at step1000
```

因此 B2 主线 profile 选：

```text
Profile = B-m310
score_B =
  1.0 * norm(latent_m310_binary_raw_l0_b0)
+ 1.0 * norm(sparse_dot)
+ 0.75 * norm(BM25)
```

注意：

```text
B1 只用于 profile 选择；
B2 不从 B1 checkpoint 继续，而是按计划从 A1-anneal best 重新初始化长训。
```

风险：

```text
1. B1-m310 后段 candidate-side high-DF 会扩散；
   B2 不能默认使用 final checkpoint，必须 full-corpus sweep 选点。
2. B0/B1 full-corpus smoke 是 approximation：
   M311 latent 不含 sparse_dot，official sparse 不含 latent_m310；
   B2 仍需要完整 M311 + official + geometry/cost sweep。
3. 若 B2 在 7000-9000 高 DF 扩散或 SciFact top-rank collapse，
   应优先考虑较早 checkpoint，而不是继续加 loss trick。
```

### B2 main clean CE launch

新增：

```text
scripts/run_q2_stageb_b2_main_clean_ce_gpu0.sh
```

启动：

```text
run_name=ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1
tmux=ii42_q2_stageb_b2_main_a1_h160_clean_ce_q64d96_m310profile_b9000_v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b2_main_a1_h160_clean_ce_q64d96_m310profile_b9000_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stageb_b2_main_a1_h160_clean_ce_q64d96_m310profile_b9000_v1.host.sh
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1
```

完整启动命令：

```bash
ssh 100.86.174.112 'cd /home/huoju/leask/q2_stagea_simplea13_lt_work/II-42-dev && REPO_ROOT=/home/huoju/leask/q2_stagea_simplea13_lt_work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/q2_stagea_simplea13_lt_work/diffsae-codex ./scripts/run_q2_stageb_b2_main_clean_ce_gpu0.sh'
```

配置：

```text
Init:
  A1-anneal best

Data:
  H160 clean train/eval root

Profile:
  q64/d96
  latent_m310_binary_raw_l0_b0 = 1.0
  sparse_dot = 1.0
  BM25 = 0.75

Loss:
  CE_multi only
  old-only / oldpos / noharm / KL / reconstruction / complement / pairwise all disabled

Runtime:
  GPU0 only
  batch_size=40
  bf16
  torch_compile=off
  lr=5.0e-6
  steps=9000
  save=250,500,750,1000,1500,2000,3000,4000,5000,6000,7000,8000,9000
```

启动后只读检查：

```text
tmux 存活；
docker container=ii42_q2_stageb_b2_main_a1_h160_clean_ce_q64d96_m310profile_b9000_v1_train；
Python training PID=556403；
GPU0 使用中，GPU1 未被该任务使用；
log 未见 error / traceback / exception / dynamo recompile warning；
events.jsonl 已创建，等待首个 step250 eval。
```

step250 首个 eval 已完成：

```text
events.jsonl lines=1
checkpoint=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step250.pt
best=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_best.pt
GPU0 active
GPU1 idle
```

H160 gate `eval:all`：

| step | selection | bm25_sae_mrr20 | bm25_sae_hit20 | sae_mrr20 | sae_hit20 | high-DF count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 0.863868 | 0.274769 | 0.589099 | 0.253731 | 0.430166 | 2 |

训练面 `train:all`：

| step | loss_multi_ce | bm25_sae_mrr20 | bm25_sae_hit20 | sae_mrr20 | sae_hit20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 250 | 4.229833 | 0.404737 | 0.641535 | 0.345588 | 0.519875 |

geometry：

```text
step250 high-DF atoms crossing threshold:
  [3271, 13090]

top df_ratio:
  atom 13090 = 0.134097
  atom 3271 = 0.125894
  atom 11760 = 0.113523
```

判断：

```text
1. B2 启动健康，step250 指标与 B1-m310 step250 同量级。
2. step250 high-DF 尚未扩散，仍为 A1/B1 early 常见的两个 atom。
3. 当前只说明训练正确进入；不作 promotion 判断。
```

速度依据：

```text
B1-low 同脚本同 batch/no-compile：2000 steps elapsed_seconds=3488.638062007958；
B1-m310 同脚本同 batch/no-compile：2000 steps elapsed_seconds=3470.3519675679854。
平均约 1.74 s/step，含在线 eval。
B2 9000 steps 预计训练主体约 4.3-4.5 小时，另需 full-corpus sweep。
```

B2 选择规则：

```text
在线 H160 gate 只作 smoke/progress；
不能用 candidate gate 直接 promotion。
B2 所有 saved checkpoints 必须再跑 M311 + official + geometry/cost sweep。
最终优先 full-corpus macro、SciFact no-collapse、latent-only R@1000 和 high-DF 不扩散。
```

### B2 main clean CE 完成

B2 训练完成：

```text
run_name=ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_summary.json
events=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/events.jsonl
elapsed_seconds=15117.477093506022
tmux=session ended
GPU0 idle
GPU1 idle
log error/traceback/recompile=none
```

保存 checkpoint：

```text
250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000,
6000, 7000, 8000, 9000

online best:
  bm25sae_stageb_best.pt
  best_step=8750
  best_selection=1.0284734070301056
```

H160 gate online trajectory：

| step | selection | bm25_sae_mrr20 | bm25_sae_hit20 | sae_mrr20 | sae_hit20 | high-DF count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 0.863868 | 0.274769 | 0.589099 | 0.253731 | 0.430166 | 2 |
| 500 | 0.857104 | 0.272439 | 0.584665 | 0.250663 | 0.427643 | 2 |
| 1000 | 0.845028 | 0.267932 | 0.577097 | 0.246608 | 0.426191 | 4 |
| 1500 | 0.856039 | 0.271374 | 0.584665 | 0.247962 | 0.429707 | 7 |
| 2000 | 0.863953 | 0.274167 | 0.589787 | 0.248992 | 0.426802 | 11 |
| 3000 | 0.882003 | 0.277768 | 0.604235 | 0.245336 | 0.424432 | 17 |
| 4000 | 0.910535 | 0.284206 | 0.626328 | 0.247969 | 0.419005 | 27 |
| 5000 | 0.935408 | 0.285993 | 0.649415 | 0.249472 | 0.416023 | 39 |
| 6000 | 0.959919 | 0.285276 | 0.674643 | 0.248782 | 0.412660 | 50 |
| 7000 | 0.980749 | 0.290970 | 0.689779 | 0.249988 | 0.409907 | 53 |
| 8000 | 1.005385 | 0.295653 | 0.709732 | 0.254046 | 0.409219 | 62 |
| 8750 best | 1.028473 | 0.305822 | 0.722651 | 0.256202 | 0.407385 | 69 |
| 9000 | 1.027990 | 0.303733 | 0.724257 | 0.255796 | 0.406238 | 73 |

判断：

```text
1. Candidate gate 持续上升，online best 在 step8750。
2. bm25_sae_hit20 随训练显著上升，但 sae_hit20 从 step250 的 0.430166 降到 step9000 的 0.406238。
3. high-DF atom count 从 2 扩到 73，符合 B2 期间观察到的 broad atom 扩散风险。
4. B2 不能按 candidate gate 直接 promotion；
   必须进入 B4 full-corpus / official / geometry sweep。
```

### B4 sweep 准备

复用并轻改已有 B1 sweep launcher：

```text
scripts/run_q2_stageb_b1_m311_checkpoint_sweep_gpu0.sh
scripts/run_q2_stageb_b1_official_sparse_checkpoint_sweep_gpu0.sh
```

新增可配置项：

```text
SWEEP_LABEL
SUMMARY_FILENAME
```

用途：

```text
不复制大脚本；
通过环境变量把同一 launcher 用于 B4/B2 checkpoint sweep；
输出 summary 文件名改为 B4 专用，避免继续写 b1_* 名称。
```

B4 checkpoint set：

```text
b2_step250, b2_step500, b2_step750, b2_step1000,
b2_step1500, b2_step2000, b2_step3000, b2_step4000,
b2_step5000, b2_step6000, b2_step7000, b2_step8000,
b2_step9000,
b2_best_step8750
```

所有 B2 checkpoint 使用：

```text
BM25 weight = 0.75
q64/d96
max_df_ratio=0.12
GPU0 only
```

B4 M311 sweep 已启动：

```text
run_name=ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1
tmux=ii42_q2_stageb_b4_b2_m311_checkpoint_sweep_v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_m311_checkpoint_sweep_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_m311_checkpoint_sweep_v1.host.sh
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1/b4_b2_m311_checkpoint_sweep_summary.json
```

启动命令使用 B1 M311 launcher，并通过环境变量覆盖：

```text
RUN_NAME=ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1
SWEEP_LABEL="Q2 Stage-B B4 B2 M311 checkpoint sweep"
SUMMARY_FILENAME=b4_b2_m311_checkpoint_sweep_summary.json
CHECKPOINT_SPECS=<14 B2 checkpoint specs, all bm25_weight=0.75>
```

启动后状态：

```text
GPU0 only；
启动前 GPU0 idle；
tmux alive；
当前已完成 b2_step250/scifact 和 b2_step250/nfcorpus；
当前进入 b2_step250/fiqa；
log error/traceback/exception/missing=none；
summary 尚未生成。
```

B4 M311 sweep 完成：

```text
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m311-checkpoint-sweep-v1/b4_b2_m311_checkpoint_sweep_summary.json
eval_json=42/42
tmux=session ended
GPU0 idle
GPU1 idle
log error/traceback/exception/missing=none
```

限制：

```text
M311 sweep 只评估 latent_m310 + BM25 approximation；
sparse_dot 不进入 scorer。
所有 B2 checkpoint 使用 bm25_weight=0.75。
```

三域 macro，`bm25_latent_bm25_score_fusion`：

| checkpoint | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: |
| b2_step250 | 0.158733 | 0.170276 | 0.502205 | 0.100363 |
| b2_step500 | 0.158068 | 0.168874 | 0.502071 | 0.099111 |
| b2_step750 | 0.159962 | 0.171685 | 0.502431 | 0.099024 |
| b2_step1000 | 0.157774 | 0.171417 | 0.501605 | 0.098513 |
| b2_step1500 | 0.160033 | 0.172222 | 0.503254 | 0.099640 |
| b2_step2000 | 0.161630 | 0.173982 | 0.504002 | 0.102640 |
| b2_step3000 | 0.160238 | 0.172621 | 0.504528 | 0.100875 |
| b2_step4000 | 0.162618 | 0.177442 | 0.503128 | 0.103376 |
| b2_step5000 | 0.159245 | 0.174127 | 0.504871 | 0.103544 |
| b2_step6000 | 0.163219 | 0.178031 | 0.504517 | 0.106013 |
| b2_step7000 | 0.163136 | 0.179264 | 0.503246 | 0.108040 |
| b2_step8000 | 0.164913 | 0.180848 | 0.504637 | 0.108645 |
| b2_step9000 | 0.161237 | 0.178053 | 0.505218 | 0.107293 |
| b2_best_step8750 | 0.163833 | 0.178645 | 0.503968 | 0.107526 |

M311 ranking：

```text
NDCG@10 best:
  1. b2_step8000 = 0.180848
  2. b2_step7000 = 0.179264
  3. b2_best_step8750 = 0.178645

MRR@20 best:
  1. b2_step8000 = 0.164913
  2. b2_best_step8750 = 0.163833
  3. b2_step6000 = 0.163219

MAP@100 best:
  1. b2_step8000 = 0.108645
  2. b2_step7000 = 0.108040
  3. b2_best_step8750 = 0.107526

Recall@100 best:
  1. b2_step9000 = 0.505218
  2. b2_step5000 = 0.504871
  3. b2_step8000 = 0.504637
```

判断：

```text
1. M311 latent approximation 不选择 online best step8750，而是偏向 step8000。
2. step8000 同时是 MRR/NDCG/MAP macro best，recall 也接近最高。
3. step9000 recall best，但 MRR/NDCG/MAP 低于 step8000，且 online high-DF count 更高。
4. 需要继续 B4 official/sparse sweep；
   只有 M311 + official + geometry/cost 合并后才能选择 B2 candidate checkpoint。
```

B4 official sparse sweep 已启动：

```text
run_name=ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1
tmux=ii42_q2_stageb_b4_b2_official_sparse_checkpoint_sweep_v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_official_sparse_checkpoint_sweep_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_official_sparse_checkpoint_sweep_v1.host.sh
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1/b4_b2_official_sparse_checkpoint_sweep_summary.json
```

启动命令使用 B1 official sparse launcher，并通过环境变量覆盖：

```text
RUN_NAME=ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1
SWEEP_LABEL="Q2 Stage-B B4 B2 official sparse checkpoint sweep"
SUMMARY_FILENAME=b4_b2_official_sparse_checkpoint_sweep_summary.json
CHECKPOINT_SPECS=<14 B2 checkpoint specs, all bm25_weight=0.75>
```

启动后状态：

```text
GPU0 only；
启动前 GPU0 idle；
tmux alive；
已完成 b2_step250/scifact 和 b2_step250/nfcorpus；
当前进入 b2_step250/fiqa；
log error/traceback/oom/missing=none；
summary 尚未生成。
```

### Stage-B 后置消融排期更新

根据 B2 训练中 high-DF 扩散现象，计划文件已追加后置消融：

```text
plan_file=Q2-StageA-SimpleA13-LT.md
section=14. Stage-B 后置消融补充：IDF-weighted sparse_dot / high-DF regularization
```

排期约束：

```text
不插队当前 Stage-B 主线。
必须先完成计划内 B2/B3/B4/B5 以及触发时的 B6/B7。
只有主线和条件修复完成并产出决策后，再补做 B8/B9。
```

后置消融：

```text
B8:
  IDF-weighted sparse_dot smoke
  detached latent IDF
  first variant = query-side IDF, gamma=0.5
  second variant = symmetric IDF, gamma=0.5
  CE-only, 2000/3000 steps

B9:
  high-DF regularizer smoke
  only if B8 insufficient and blocker is clearly high-DF / latent-only geometry
  lambda_high_df=1e-4 first
  <=2000 steps first
```

记录原则：

```text
B8/B9 是 ablation / diagnosis；
不是跳过 B2 full sweep、B5 continuation/soup 或条件 repair 的依据。
通过标准必须同时看 full-corpus quality、SciFact、latent-only/SAE-only geometry 和 high-DF/cost。
```

### B4 official/sparse checkpoint sweep 完成

B4 official/sparse sweep 已完成：

```text
run_name=ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-official-sparse-checkpoint-sweep-v1/b4_b2_official_sparse_checkpoint_sweep_summary.json
log=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_official_sparse_checkpoint_sweep_v1.log
status=completed
eval_json=42/42
error/traceback/oom/missing=none
```

official/sparse macro (`bm25_sae_policy_sparse_bm25`, bm25_weight=0.75):

```text
checkpoint          mrr@20    ndcg@10   recall@100 map@100
b2_step250         0.155285  0.167218  0.500862   0.100567
b2_step500         0.158884  0.170788  0.500632   0.103116
b2_step750         0.160780  0.172964  0.501664   0.103543
b2_step1000        0.158900  0.173631  0.501979   0.102999
b2_step1500        0.159040  0.171533  0.502175   0.101886
b2_step2000        0.158111  0.171566  0.499978   0.101788
b2_step3000        0.154568  0.167644  0.501194   0.100633
b2_step4000        0.157843  0.169096  0.501322   0.101760
b2_step5000        0.157548  0.171035  0.501731   0.102855
b2_step6000        0.161438  0.176995  0.505987   0.104592
b2_step7000        0.160179  0.176514  0.506166   0.103530
b2_step8000        0.160420  0.173877  0.506047   0.103700
b2_best_step8750   0.159291  0.174829  0.505233   0.103983
b2_step9000        0.158986  0.174378  0.505562   0.103900
```

official/sparse 选择：

```text
MRR@20 best:     b2_step6000 = 0.161438
NDCG@10 best:    b2_step6000 = 0.176995
MAP@100 best:    b2_step6000 = 0.104592
Recall@100 best: b2_step7000 = 0.506166
```

与 M311 latent approximation 对照：

```text
M311 MRR/NDCG/MAP best: b2_step8000
M311 Recall best:       b2_step9000
official/sparse best:   b2_step6000
official/sparse recall: b2_step7000
online candidate best:  b2_best_step8750
```

候选 step 的分域明细：

```text
M311 view:
checkpoint         dataset   mrr@20   ndcg@10  recall@100 map@100
b2_step6000        scifact   0.209910 0.310800 0.862056   0.207793
b2_step6000        nfcorpus  0.183136 0.126296 0.207641   0.046002
b2_step6000        fiqa      0.096610 0.096998 0.443855   0.064245
b2_step7000        scifact   0.216842 0.316706 0.862056   0.214537
b2_step7000        nfcorpus  0.177447 0.125250 0.207352   0.046260
b2_step7000        fiqa      0.095118 0.095835 0.440331   0.063323
b2_step8000        scifact   0.216033 0.316101 0.865389   0.214357
b2_step8000        nfcorpus  0.180010 0.127911 0.208473   0.046116
b2_step8000        fiqa      0.098696 0.098532 0.440048   0.065462
b2_best_step8750   scifact   0.213366 0.314279 0.868722   0.211852
b2_best_step8750   nfcorpus  0.180125 0.124025 0.208940   0.045198
b2_best_step8750   fiqa      0.098008 0.097631 0.434242   0.065529
b2_step9000        scifact   0.212977 0.314376 0.868722   0.211179
b2_step9000        nfcorpus  0.173305 0.121281 0.211698   0.044895
b2_step9000        fiqa      0.097428 0.098502 0.435234   0.065804

official/sparse view:
checkpoint         dataset   mrr@20   ndcg@10  recall@100 map@100
b2_step6000        scifact   0.214663 0.315465 0.862056   0.209324
b2_step6000        nfcorpus  0.178700 0.126208 0.208306   0.044628
b2_step6000        fiqa      0.090952 0.089311 0.447601   0.059824
b2_step7000        scifact   0.210272 0.312735 0.864556   0.205785
b2_step7000        nfcorpus  0.179943 0.125796 0.205274   0.045041
b2_step7000        fiqa      0.090322 0.091009 0.448669   0.059765
b2_step8000        scifact   0.211826 0.308717 0.864556   0.206201
b2_step8000        nfcorpus  0.177880 0.121800 0.206310   0.043871
b2_step8000        fiqa      0.091553 0.091113 0.447275   0.061028
b2_best_step8750   scifact   0.213164 0.311267 0.864556   0.207650
b2_best_step8750   nfcorpus  0.172593 0.121329 0.204875   0.042979
b2_best_step8750   fiqa      0.092114 0.091891 0.446269   0.061320
b2_step9000        scifact   0.212579 0.310044 0.864278   0.207140
b2_step9000        nfcorpus  0.173470 0.122052 0.206395   0.043514
b2_step9000        fiqa      0.090909 0.091037 0.446012   0.061045
```

B2 online geometry / candidate trajectory 对照：

```text
step  selection bm25_sae_mrr20 bm25_sae_hit20 sae_mrr20 sae_hit20 high_df_atoms
250   0.863868  0.274769       0.589099       0.253731  0.430166  2
500   0.857104  0.272439       0.584665       0.250663  0.427643  2
750   0.848809  0.268043       0.580766       0.246406  0.428484  4
1000  0.845028  0.267932       0.577097       0.246608  0.426191  4
1500  0.856039  0.271374       0.584665       0.247962  0.429707  7
2000  0.863953  0.274167       0.589787       0.248992  0.426802  11
3000  0.882003  0.277768       0.604235       0.245336  0.424432  17
4000  0.910535  0.284206       0.626328       0.247969  0.419005  27
5000  0.935408  0.285993       0.649415       0.249472  0.416023  39
6000  0.959919  0.285276       0.674643       0.248782  0.412660  50
7000  0.980749  0.290970       0.689779       0.249988  0.409907  53
8000  1.005385  0.295653       0.709732       0.254046  0.409219  62
8750  1.028473  0.305822       0.722651       0.256202  0.407385  69
9000  1.027990  0.303733       0.724257       0.255796  0.406238  73
```

当前判断：

```text
1. B2 有 full-corpus 正信号，但 online best/final 不能直接 promotion。
2. M311 视角偏向 step8000；official/sparse 视角偏向 step6000。
3. high-DF atom 随训练步数持续扩大，step6000=50、step8000=62、step8750=69、step9000=73。
4. step6000 是更保守的 official/sparse + high-DF 折中点；
   step8000 是 M311 latent approximation 的最优点。
5. 进入下一轮 B4 geometry/cost、TREC、oldpos bucket 时，候选集合应至少包含：
   b2_step6000, b2_step7000, b2_step8000, b2_step9000, b2_best_step8750。
```

### B4 M313 geometry/cost audit 启动

B4 geometry/cost audit 已由执行 subagent 启动：

```text
run_name=ii42-q2-stageb-b4-b2-m313-geometry-audit-v1
tmux=ii42_q2_stageb_b4_b2_m313_geometry_audit_v1
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m313-geometry-audit-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_m313_geometry_audit_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_m313_geometry_audit_v1.host.sh
```

启动命令：

```text
ssh 100.86.174.112 'tmux new-session -d -s ii42_q2_stageb_b4_b2_m313_geometry_audit_v1 "bash /home/huoju/leask/logs/ii42_q2_stageb_b4_b2_m313_geometry_audit_v1.host.sh >> /home/huoju/leask/logs/ii42_q2_stageb_b4_b2_m313_geometry_audit_v1.log 2>&1"'
```

候选 checkpoint：

```text
b2_step6000
b2_step7000
b2_step8000
b2_step9000
b2_best_step8750
```

配置：

```text
datasets=scifact,nfcorpus,fiqa
query_active_k=64
doc_active_k=96
max_df_ratio=0.12
top_k=1000
latent_bm25_k1=1.2
latent_bm25_b=0.0
latent_bm25_idf_gamma=1.0
latent_bm25_tf_transform=binary
latent_bm25_query_transform=raw
latent_bm25_length_mode=l0
baseline_checkpoint=/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt
GPU0 only
```

启动验收：

```text
tmux_alive=true
GPU0 used≈1898MiB
GPU1 idle
completed_json=0/5 at first check
log error/traceback/oom=none
visible_phase=b2_step6000, fiqa loading after scifact/nfcorpus baseline atom encoding
```

### B4 M313 geometry/cost audit 完成

B4 geometry/cost audit 已完成：

```text
run_name=ii42-q2-stageb-b4-b2-m313-geometry-audit-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-m313-geometry-audit-v1/m313_geometry_audit_summary.json
per_checkpoint_json=5/5
tmux=finished
GPU0 idle after completion
log error/traceback/oom=none
```

macro geometry/cost：

```text
checkpoint        R@100    R@1000   FP@20    FP@100   top1%post  df_gini  q_highdf  atoms>df  postings  accum    revived entropy
b2_step6000       0.029786 0.178696 0.055408 0.160430 0.216499   0.717373 0.000460 47.333    2661.554  2460.553 33.333  0.880044
b2_step7000       0.030993 0.182679 0.054376 0.157413 0.225132   0.724572 0.000472 50.000    2504.226  2320.516 34.667  0.875455
b2_step8000       0.033196 0.185330 0.052312 0.163246 0.231540   0.730365 0.000485 52.333    2375.495  2206.210 34.000  0.871883
b2_step9000       0.031051 0.182510 0.051280 0.155428 0.236982   0.735256 0.000496 55.333    2258.064  2100.626 35.333  0.868931
b2_best_step8750  0.031266 0.177409 0.050248 0.157492 0.236024   0.734249 0.000464 54.333    2284.902  2124.919 35.000  0.869481
```

分域要点：

```text
FIQA:
  latent-only R@100 基本为 0；
  step8000 仅到 0.001543；
  top1% postings share 从 step6000 0.334525 升到 step9000 0.373953。

NFCorpus:
  latent-only R@1000 在 step7000/8000 最高，约 0.237；
  FP@100 step6000=0.417957, step8000=0.414861, 后段回落。

SciFact:
  latent-only R@100/R@1000 step8000 最高，0.068333/0.315111；
  FP@20 全程约 0.03，没有 top-rank 修复信号。
```

当前解释：

```text
1. geometry audit 支持 step8000 作为 M311/latent 视角候选；
   它有最高 latent-only R@100/R@1000 和 FP@100。
2. step6000 是 official/sparse 视角的保守候选；
   high-DF/postings concentration 低于 step8000/8750/9000。
3. online best step8750 和 final step9000 不适合作为默认 promotion：
   geometry concentration 更重，latent-only recall/FP 不再领先。
4. FIQA latent-only 几何仍明显弱，说明 B2 的 full-corpus FIQA 提升更多来自 BM25/fusion surface，
   不是 SAE latent-only coverage 的充分恢复。
```

### B4 oldpos bucket eval 启动

oldpos bucket eval 已启动：

```text
run_name=ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1
tmux=ii42_q2_stageb_b4_b2_oldpos_bucket_eval_v1
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1/q2_oldpos_bucket_eval_summary.json
log=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_oldpos_bucket_eval_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stageb_b4_b2_oldpos_bucket_eval_v1.host.sh
```

输入：

```text
oldpos_root=/home/huoju/leask/runs/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2
groups=all + groups containing oldpos_injected or q2_a2_oldpos_injection
profile=B-m310, latent=1.0, sparse_dot=1.0, BM25=0.75
candidate_k=160
indexed_doc_bank=on
GPU0 only
```

启动后状态：

```text
tmux_alive=true
GPU0 used≈528MiB at first check
GPU1 idle
current_label=b2_step6000
completed_json=0/5 at first check
```

### B4 oldpos bucket eval 完成

oldpos bucket eval 已完成：

```text
run_name=ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1/q2_oldpos_bucket_eval_summary.json
per_checkpoint_json=5/5
tmux=finished
GPU0 idle after completion
log error/traceback/oom=none
```

注意：host script 末尾首次写 summary 时按扁平 key 取值，导致 summary 中 metric 为 null；per-checkpoint JSON 正确。已用修正后的嵌套字段逻辑基于 5 个 JSON 重写 summary，不重跑 eval。

主 bucket 结果：

```text
checkpoint        group                                  rows   BM25+SAE_MRR BM25+SAE_Hit SAE_MRR SAE_Hit BM25_MRR BM25_Hit Dense_MRR Dense_Hit
b2_step6000       all                                    87219  0.634068     0.854114     0.485392 0.640354 0.635233 0.820555 0.308213 0.377177
b2_step7000       all                                    87219  0.655914     0.868481     0.495174 0.641546 0.635233 0.820555 0.308213 0.377177
b2_step8000       all                                    87219  0.674432     0.878983     0.502665 0.642922 0.635233 0.820555 0.308213 0.377177
b2_step9000       all                                    87219  0.690383     0.886195     0.509696 0.641431 0.635233 0.820555 0.308213 0.377177
b2_best_step8750  all                                    87219  0.686468     0.884142     0.508176 0.641959 0.635233 0.820555 0.308213 0.377177

b2_step6000       oldpos_injected:bm25_sae_hit             960  0.501306     0.831250     0.297959 0.566667 0.384192 0.747917 0.655055 0.922917
b2_step7000       oldpos_injected:bm25_sae_hit             960  0.518169     0.836458     0.313235 0.571875 0.384192 0.747917 0.655055 0.922917
b2_step8000       oldpos_injected:bm25_sae_hit             960  0.536092     0.840625     0.335679 0.576042 0.384192 0.747917 0.655055 0.922917
b2_step9000       oldpos_injected:bm25_sae_hit             960  0.540992     0.839583     0.343994 0.569792 0.384192 0.747917 0.655055 0.922917
b2_best_step8750  oldpos_injected:bm25_sae_hit             960  0.541637     0.843750     0.343965 0.575000 0.384192 0.747917 0.655055 0.922917

b2_step6000       oldpos_injected:dense_miss                18  0.181481     0.333333     0.166667 0.166667 0.014815 0.166667 0.033862 0.277778
b2_step7000       oldpos_injected:dense_miss                18  0.181481     0.333333     0.166667 0.166667 0.014815 0.166667 0.033862 0.277778
b2_step8000       oldpos_injected:dense_miss                18  0.181481     0.333333     0.166667 0.166667 0.014815 0.166667 0.033862 0.277778
b2_step9000       oldpos_injected:dense_miss                18  0.181481     0.333333     0.166667 0.166667 0.014815 0.166667 0.033862 0.277778
b2_best_step8750  oldpos_injected:dense_miss                18  0.181481     0.333333     0.166667 0.166667 0.014815 0.166667 0.033862 0.277778
```

oldpos family 要点：

```text
FIQA oldpos family 随 step 上升较慢，step9000/8750 基本最高但幅度有限；
NFCorpus oldpos family 随 step 明显上升，step8750/9000 最强；
SciFact oldpos rows 只有 5 行，不能作为可靠选择依据。
```

当前解释：

```text
1. oldpos bucket 继续偏向 late checkpoint / online best；
   这说明 B2 长训确实在 oldpos train-root surface 上持续拟合。
2. 但 oldpos bucket 与 full-corpus / geometry checkpoint 选择不一致：
   official/sparse 选 step6000，M311 选 step8000，oldpos 选 step8750/9000。
3. 因此 oldpos bucket 只能诊断，不可单独用于 promotion。
4. dense_miss oldpos bucket 18 行完全不动，说明当前 clean CE 没自然修复这类窄 failure。
```

### B4 TREC qrels gate 完成

TREC qrels heldout gate 已完成：

```text
run_name=ii42-q2-stageb-b4-b2-trec-qrels-gate-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b4-b2-trec-qrels-gate-v1/q2_stageb_b4_trec_qrels_gate_summary.json
eval_json=20/20
tmux=finished
GPU0 idle after completion
log error/traceback/oom=none
```

配置：

```text
roots:
  trec2020_g0=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g0_ce_w1/eval
  trec2020_g01=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g01_ce_w1/eval

checkpoints:
  b2_step6000
  b2_step7000
  b2_step8000
  b2_step9000
  b2_best_step8750

bm25_weights:
  0.75  # B2 B-m310 profile
  0.46  # noharm reference

latent scorer:
  q64/d96
  binary/raw/l0
  b=0.0
```

TREC fused metrics:

```text
checkpoint        root          bm25w  mrr@20   ndcg@10  recall@100 map@100
b2_step6000       trec2020_g0   0.75   0.204487 0.150976 0.660529   0.132074
b2_step7000       trec2020_g0   0.75   0.201668 0.150358 0.652918   0.132843
b2_step8000       trec2020_g0   0.75   0.199849 0.142872 0.654601   0.129910
b2_step9000       trec2020_g0   0.75   0.223363 0.166434 0.658269   0.141830
b2_best_step8750  trec2020_g0   0.75   0.227470 0.162772 0.657638   0.140420

b2_step6000       trec2020_g01  0.75   0.174971 0.123868 0.600411   0.108926
b2_step7000       trec2020_g01  0.75   0.180219 0.131200 0.609759   0.111261
b2_step8000       trec2020_g01  0.75   0.174491 0.121735 0.610149   0.108282
b2_step9000       trec2020_g01  0.75   0.181509 0.123608 0.608824   0.110971
b2_best_step8750  trec2020_g01  0.75   0.180144 0.120680 0.607666   0.109450

b2_step6000       trec2020_g0   0.46   0.061998 0.028545 0.617942   0.072518
b2_step7000       trec2020_g0   0.46   0.057263 0.029061 0.617271   0.073428
b2_step8000       trec2020_g0   0.46   0.050708 0.020575 0.625496   0.071354
b2_step9000       trec2020_g0   0.46   0.059174 0.028596 0.620743   0.075364
b2_best_step8750  trec2020_g0   0.46   0.059089 0.033985 0.616113   0.074637

b2_step6000       trec2020_g01  0.46   0.046982 0.015503 0.562212   0.057431
b2_step7000       trec2020_g01  0.46   0.048166 0.020302 0.563755   0.059944
b2_step8000       trec2020_g01  0.46   0.044426 0.014872 0.560949   0.057868
b2_step9000       trec2020_g01  0.46   0.046137 0.020700 0.560809   0.060352
b2_best_step8750  trec2020_g01  0.46   0.042084 0.018350 0.558248   0.059269
```

TREC selection notes:

```text
trec2020_g0 @0.75:
  MRR best = b2_best_step8750
  NDCG/MAP best = b2_step9000
  Recall best = b2_step6000

trec2020_g01 @0.75:
  MRR best = b2_step9000
  NDCG/MAP best = b2_step7000
  Recall best = b2_step8000

bm25w=0.46:
  absolute fused scores are much lower than bm25w=0.75;
  useful as noharm reference, not as current B2 deployment profile.
```

当前解释：

```text
1. TREC gate 不支持单独选择 step8000 或 step6000；
   g0 偏 late checkpoint，g01 在 step7000/8000/9000 间分裂。
2. TREC recall 不支持 online best/final 全面领先：
   g0 recall step6000 best，g01 recall step8000 best。
3. B2 checkpoint promotion 仍应以 M311 + official/sparse + geometry 综合判断；
   TREC 只作为 qrels risk 标记。
```

### B4 综合选择与 B5 启动

B4 综合后 checkpoint 取舍：

```text
primary B2 candidate:
  b2_step8000

reason:
  M311 MRR/NDCG/MAP macro best；
  M313 latent-only R@100/R@1000 和 FP@100 best；
  TREC g01 recall best；
  但 high-DF/top1% postings 已明显高于 step6000。

conservative B2 candidate:
  b2_step6000

reason:
  official/sparse MRR/NDCG/MAP macro best；
  high-DF/top1% postings concentration 更低；
  TREC g0 recall best；
  但 M311/latent geometry 低于 step8000。

not default promotion:
  b2_best_step8750 / b2_step9000

reason:
  oldpos bucket 和部分 TREC-MRR 更高；
  但 M311/official 不领先，geometry concentration 更重，online high-DF 更高。
```

B5 low-LR continuation 已从 `b2_step8000` 启动：

```text
run_name=ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1
tmux=ii42_q2_stageb_b5_step8000_cont_lr1e6_b3000_v1
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b5_step8000_cont_lr1e6_b3000_v1.log
host_script=/home/huoju/leask/logs/ii42_q2_stageb_b5_step8000_cont_lr1e6_b3000_v1.host.sh

init_checkpoint=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step8000.pt
train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
eval_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
steps=3000
batch=40
lr=1.0e-6
qk=64
dk=96
profile=B-m310 latent=1.0 sparse_dot=1.0 BM25=0.75
loss=clean CE only
torch_compile=off
save_steps=500,1000,1500,2000,2500,3000
GPU0 only
```

启动验收：

```text
tmux_alive=true
docker_container=ii42_q2_stageb_b5_step8000_cont_lr1e6_b3000_v1_train
GPU0 active≈5.2GB / util≈96%
GPU1 idle
log error/traceback/oom/dynamo/recompile=none at first active check
```

备注：

```text
host log 第一行仍显示 “Q2 Stage-B B2 main clean CE start”，
这是复用 B2 launcher 的 echo 文案；
实际 run_name、init_checkpoint、checkpoint_stage、lineage、experiment_stage、stage_b_rows_label 均为 B5。
```

首次 eval 状态：

```text
checked_at=2026-06-22T21:04:44+00:00
tmux_alive=true
GPU0 active≈11.0GB / util≈86%
GPU1 idle
summary_file=not_yet_written
saved_step_checkpoint=not_yet_written

latest_eval_step=250
elapsed_seconds=551.669
selection_metric=1.0112876892089844
gate_bm25_sae_mrr20=0.2973514199256897
gate_bm25_sae_hit20=0.7139362692832947
gate_sae_mrr20=0.25271177291870117
gate_sae_hit20=0.40876078605651855
loss_multi_ce=2.1142845153808594
high_df_atoms_crossing_threshold=64
```

对照：

```text
B2 step8000 online high_df_count=62
B5 step250 high_df_count=64
```

初步判断：

```text
B5 仍在早段运行，没有完成。
step250 的 online gate 指标低于 B2 step8000 原始 online gate，
但 continuation 的有效性必须等待 step500/1000/1500 checkpoint 和 B4 同面 sweep。
high-DF 已轻微增加，后续需要重点观察是否继续加速扩散。
```

### B5 completion, sweep, soup

B5 low-LR continuation 已完成：

```text
finished_at=2026-06-22T22:19:01+00:00
run_name=ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_summary.json
checkpoints=500,1000,1500,2000,2500,3000
best_metric=1.0263124108314514
torch_compile=off
GPU0 only
```

Online gate trajectory：

| step | selection | bm25_sae_mrr20 | bm25_sae_hit20 | sae_mrr20 | sae_hit20 | high-DF |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1.013584 | 0.299189 | 0.714395 | 0.251425 | 0.408990 | 64 |
| 1000 | 1.015093 | 0.299017 | 0.716077 | 0.250685 | 0.408455 | 69 |
| 1500 | 1.018514 | 0.301749 | 0.716765 | 0.255509 | 0.409143 | 65 |
| 2000 | 1.021421 | 0.302286 | 0.719135 | 0.257701 | 0.408379 | 68 |
| 2500 | 1.021811 | 0.301606 | 0.720205 | 0.257399 | 0.408761 | 71 |
| 3000 | 1.026312 | 0.304961 | 0.721352 | 0.257845 | 0.408914 | 65 |

Online gate 继续上升，但仍只作为 smoke/debug；最终选择以 full-corpus sweep 为准。

#### B5 M311 full-corpus sweep

```text
run=ii42-q2-stageb-b5-step8000-cont-m311-checkpoint-sweep-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m311-checkpoint-sweep-v1/b5_m311_checkpoint_sweep_summary.json
eval_json=21/21
errors=none
```

Macro `bm25_latent_bm25_score_fusion`：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| b2_step8000 | 0.164913 | 0.180848 | 0.504637 | 0.108645 |
| b5_step500 | 0.163049 | 0.178944 | 0.505017 | 0.106614 |
| b5_step1000 | 0.164370 | 0.179494 | 0.504605 | 0.107836 |
| b5_step1500 | 0.165708 | 0.180414 | 0.504613 | 0.109107 |
| b5_step2000 | 0.164516 | 0.179911 | 0.504380 | 0.108373 |
| b5_step2500 | 0.163996 | 0.178513 | 0.503339 | 0.108185 |
| b5_step3000 | 0.164255 | 0.178727 | 0.503094 | 0.108537 |

M311 结论：

```text
MRR/MAP best = b5_step1500
NDCG best = b2_step8000
Recall best = b5_step500

B5 step1500 有 M311 MRR/MAP 小幅正信号，
但 NDCG/Recall 不支持它全面超过 B2 step8000。
```

#### B5 official/sparse sweep

```text
run=ii42-q2-stageb-b5-step8000-cont-official-sparse-checkpoint-sweep-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-official-sparse-checkpoint-sweep-v1/b5_official_sparse_checkpoint_sweep_summary.json
eval_json=21/21
errors=none
```

Macro `bm25_sae_policy_sparse_bm25`：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| b2_step8000 | 0.160420 | 0.173877 | 0.506047 | 0.103700 |
| b5_step500 | 0.161580 | 0.174051 | 0.506365 | 0.104266 |
| b5_step1000 | 0.161597 | 0.175019 | 0.505883 | 0.105098 |
| b5_step1500 | 0.161711 | 0.174871 | 0.506024 | 0.104730 |
| b5_step2000 | 0.161705 | 0.175177 | 0.506189 | 0.105053 |
| b5_step2500 | 0.162591 | 0.175809 | 0.506132 | 0.105905 |
| b5_step3000 | 0.162486 | 0.175386 | 0.506092 | 0.105678 |

Official/sparse 结论：

```text
MRR/NDCG/MAP best = b5_step2500
Recall best = b5_step500

official/sparse 明确支持 continuation，
但它偏向 step2500，而不是 M311 偏向的 step1500。
```

#### B5 geometry/cost audit

```text
run=ii42-q2-stageb-b5-step8000-cont-m313-geometry-audit-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-m313-geometry-audit-v1/m313_geometry_audit_summary.json
eval_json=7/7
errors=none
```

Macro：

| checkpoint | R@100 | R@1000 | FP@20 | FP@100 | top1% postings | DF gini | high-DF | postings touched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b2_step8000 | 0.033196 | 0.185330 | 0.052312 | 0.163246 | 0.231540 | 0.730365 | 52.333 | 2375.495 |
| b5_step500 | 0.030384 | 0.186480 | 0.053344 | 0.160509 | 0.231165 | 0.730370 | 51.333 | 2373.915 |
| b5_step1000 | 0.033437 | 0.185877 | 0.052312 | 0.159714 | 0.231365 | 0.730768 | 51.667 | 2362.306 |
| b5_step1500 | 0.033581 | 0.185567 | 0.055408 | 0.161778 | 0.231856 | 0.731386 | 51.333 | 2341.646 |
| b5_step2000 | 0.032428 | 0.185251 | 0.053344 | 0.157571 | 0.232660 | 0.732147 | 52.333 | 2324.505 |
| b5_step2500 | 0.033862 | 0.187318 | 0.051280 | 0.161778 | 0.233336 | 0.732761 | 53.000 | 2307.984 |
| b5_step3000 | 0.031263 | 0.187908 | 0.050248 | 0.159556 | 0.233866 | 0.733285 | 54.000 | 2297.784 |

Geometry 结论：

```text
R@100 best = b5_step2500
R@1000 best = b5_step3000
FP@20 best = b5_step1500

但 continuation 后段 top1% postings share、DF gini、high-DF 均上升；
b5_step2500/3000 的 recall 改善带有 concentration cost。
```

#### B5 oldpos bucket

```text
run=ii42-q2-stageb-b5-step8000-cont-oldpos-bucket-eval-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-oldpos-bucket-eval-v1/q2_oldpos_bucket_eval_summary.json
eval_json=7/7
errors=none
```

| checkpoint | all MRR | all hit20 | oldpos_hit MRR | oldpos_hit hit20 | dense_miss MRR | dense_miss hit20 |
|---|---:|---:|---:|---:|---:|---:|
| b2_step8000 | 0.674432 | 0.878983 | 0.536092 | 0.840625 | 0.181481 | 0.333333 |
| b5_step500 | 0.677366 | 0.880175 | 0.535998 | 0.840625 | 0.181481 | 0.333333 |
| b5_step1000 | 0.680716 | 0.881104 | 0.535497 | 0.840625 | 0.181481 | 0.333333 |
| b5_step1500 | 0.683793 | 0.882056 | 0.539863 | 0.840625 | 0.181481 | 0.333333 |
| b5_step2000 | 0.687207 | 0.883099 | 0.540339 | 0.841667 | 0.181481 | 0.333333 |
| b5_step2500 | 0.690122 | 0.884073 | 0.542290 | 0.838542 | 0.181481 | 0.333333 |
| b5_step3000 | 0.692954 | 0.884876 | 0.541167 | 0.836458 | 0.181481 | 0.333333 |

Oldpos 结论：

```text
All-oldpos bucket 随 continuation 上升。
oldpos_injected:bm25_sae_hit 的 MRR 在 b5_step2500 最高。
dense_miss bucket 完全不动，说明 clean continuation 没修复真正 dense-miss oldpos。
```

#### B5 TREC qrels gate

```text
run=ii42-q2-stageb-b5-step8000-cont-trec-qrels-gate-v1
summary=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-trec-qrels-gate-v1/q2_stageb_b4_trec_qrels_gate_summary.json
eval_json=28/28
errors=none
```

Primary `bm25w=0.75`：

| checkpoint | root | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---|---:|---:|---:|---:|
| b2_step8000 | g0 | 0.199849 | 0.142872 | 0.654601 | 0.129910 |
| b2_step8000 | g01 | 0.174491 | 0.121735 | 0.610149 | 0.108282 |
| b5_step1000 | g0 | 0.206674 | 0.147479 | 0.660003 | 0.133182 |
| b5_step1000 | g01 | 0.174982 | 0.121576 | 0.613343 | 0.108989 |
| b5_step1500 | g0 | 0.199995 | 0.140657 | 0.658845 | 0.130712 |
| b5_step1500 | g01 | 0.175868 | 0.118907 | 0.609595 | 0.105138 |
| b5_step2000 | g0 | 0.200030 | 0.141508 | 0.660774 | 0.130854 |
| b5_step2000 | g01 | 0.181542 | 0.124890 | 0.604580 | 0.109076 |
| b5_step2500 | g0 | 0.203941 | 0.147446 | 0.663861 | 0.133733 |
| b5_step2500 | g01 | 0.181449 | 0.127548 | 0.604580 | 0.107084 |
| b5_step3000 | g0 | 0.212817 | 0.157932 | 0.665018 | 0.139104 |
| b5_step3000 | g01 | 0.184737 | 0.134927 | 0.606895 | 0.110451 |
| b5_step500 | g0 | 0.202310 | 0.144191 | 0.657688 | 0.131360 |
| b5_step500 | g01 | 0.169824 | 0.117298 | 0.606699 | 0.105128 |

TREC 结论：

```text
g0 @0.75 明显偏 late，b5_step3000 最强。
g01 @0.75 的 MRR/NDCG/MAP 也偏 b5_step3000，但 R@100 best 是 b5_step1000。
TREC gate 不显示 continuation 的显著 qrels-side collapse；
但 g01 recall 在 b5_step2000/2500/3000 低于 b2_step8000。
```

#### B5 planned soup-b625

按计划构建单个 base-heavy soup：

```text
run=ii42-q2-stageb-b5-step8000-cont-soup-b625-v1
checkpoint=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-soup-b625-v1/checkpoints/soup-b625-step1500w1875-step2000w1875.pt

members:
  0.6250 * b2_step8000
  0.1875 * b5_step1500
  0.1875 * b5_step2000
```

Soup eval：

```text
M311 soup_b625:
  MRR@20=0.164469
  NDCG@10=0.179647
  R@100=0.504839
  MAP@100=0.108188

official/sparse soup_b625:
  MRR@20=0.161134
  NDCG@10=0.174456
  R@100=0.506326
  MAP@100=0.104368
```

Soup 结论：

```text
计划内 soup-b625 不通过。
M311 MRR/NDCG/MAP 低于 b2_step8000；
official/sparse 虽略高于 b2_step8000，但低于 b5_step2500。
因此不继续扩大 soup grid，也不做 soup fusion calibration。
```

B5 综合判断：

```text
Primary continuation candidate:
  b5_step1500

Reason:
  M311 MRR/MAP best；
  geometry FP@20 best；
  concentration cost 低于 b5_step2500/3000；
  oldpos 有改善。

Secondary / official-oriented candidate:
  b5_step2500

Reason:
  official/sparse MRR/NDCG/MAP best；
  oldpos_hit MRR best；
  geometry R@100 best；
  but top1% postings、DF gini、high-DF 上升更明显。

Do not promote by default:
  b5_step3000

Reason:
  online gate、oldpos all、TREC 都更强；
  but M311/official 不如 selected earlier checkpoints，
  geometry concentration 最重，FP@20/FP@100 下降。

Rejected:
  soup-b625
```

当前状态：

```text
GPU0 idle
GPU1 idle
running_tmux=none
next recommended step:
  以 b5_step1500 和 b5_step2500 作为 B5 候选，
  与 b2_step8000、b2_step6000 做最终 Stage-B selection review。
```

### Final Stage-B selection review

候选集合：

```text
b2_step6000:
  conservative / noharm fallback

b2_step8000:
  original B2 M311/latent baseline

b5_step1500:
  B5 primary candidate

b5_step2500:
  B5 official-oriented candidate
```

#### Four-candidate macro comparison

M311 macro：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| b2_step6000 | 0.163219 | 0.178031 | 0.504517 | 0.106013 |
| b2_step8000 | 0.164913 | 0.180848 | 0.504637 | 0.108645 |
| b5_step1500 | 0.165708 | 0.180414 | 0.504613 | 0.109107 |
| b5_step2500 | 0.163996 | 0.178514 | 0.503339 | 0.108185 |

Official/sparse macro：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| b2_step6000 | 0.161438 | 0.176995 | 0.505987 | 0.104592 |
| b2_step8000 | 0.160420 | 0.173877 | 0.506047 | 0.103700 |
| b5_step1500 | 0.161711 | 0.174871 | 0.506024 | 0.104730 |
| b5_step2500 | 0.162591 | 0.175809 | 0.506132 | 0.105905 |

Geometry / cost macro：

| checkpoint | R@100 | R@1000 | FP@20 | FP@100 | top1% postings | DF gini | high-DF | postings touched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b2_step6000 | 0.029786 | 0.178696 | 0.055408 | 0.160430 | 0.216499 | 0.717373 | 47.333 | 2661.554 |
| b2_step8000 | 0.033196 | 0.185330 | 0.052312 | 0.163246 | 0.231540 | 0.730365 | 52.333 | 2375.495 |
| b5_step1500 | 0.033581 | 0.185567 | 0.055408 | 0.161778 | 0.231856 | 0.731386 | 51.333 | 2341.646 |
| b5_step2500 | 0.033862 | 0.187318 | 0.051280 | 0.161778 | 0.233336 | 0.732761 | 53.000 | 2307.984 |

Oldpos bucket：

| checkpoint | all MRR | all hit20 | oldpos_hit MRR | oldpos_hit hit20 | dense_miss MRR | dense_miss hit20 |
|---|---:|---:|---:|---:|---:|---:|
| b2_step6000 | 0.634068 | 0.854114 | 0.501306 | 0.831250 | 0.181481 | 0.333333 |
| b2_step8000 | 0.674432 | 0.878983 | 0.536092 | 0.840625 | 0.181481 | 0.333333 |
| b5_step1500 | 0.683793 | 0.882056 | 0.539863 | 0.840625 | 0.181481 | 0.333333 |
| b5_step2500 | 0.690122 | 0.884073 | 0.542290 | 0.838542 | 0.181481 | 0.333333 |

TREC `bm25w=0.75`：

| checkpoint | root | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---|---:|---:|---:|---:|
| b2_step6000 | g0 | 0.204487 | 0.150976 | 0.660529 | 0.132074 |
| b2_step6000 | g01 | 0.174971 | 0.123868 | 0.600411 | 0.108926 |
| b2_step8000 | g0 | 0.199849 | 0.142872 | 0.654601 | 0.129910 |
| b2_step8000 | g01 | 0.174491 | 0.121735 | 0.610149 | 0.108282 |
| b5_step1500 | g0 | 0.199995 | 0.140657 | 0.658845 | 0.130712 |
| b5_step1500 | g01 | 0.175868 | 0.118907 | 0.609595 | 0.105138 |
| b5_step2500 | g0 | 0.203941 | 0.147446 | 0.663861 | 0.133733 |
| b5_step2500 | g01 | 0.181449 | 0.127548 | 0.604580 | 0.107084 |

#### Domain check

M311 per-domain notes：

```text
b5_step1500 vs b2_step8000:
  SciFact MRR/NDCG/MAP improve slightly:
    0.217183 / 0.316722 / 0.215938
    vs 0.216033 / 0.316101 / 0.214357

  NFCorpus MRR improves over b2_step8000,
  but NDCG/MAP remain below b2_step8000.

  FIQA MRR/NDCG/MAP improve slightly over b2_step8000,
  but Recall@100 drops:
    0.438634 vs 0.440048.
```

Official/sparse per-domain notes：

```text
b5_step2500 is strongest for official/sparse macro,
but it gets that with:
  weaker NFCorpus MRR/MAP than b2_step6000/b5_step1500;
  lower FIQA Recall@100 than b2_step6000/b5_step1500;
  heavier concentration in geometry.

b2_step6000 remains the strongest conservative NDCG/noharm-style fallback.
```

#### Final selection

Promote as Stage-B primary:

```text
checkpoint_id=b5_step1500
checkpoint=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt
```

理由：

```text
1. M311 macro MRR/MAP best among the four candidates.
2. M311 SciFact does not collapse; it slightly improves over b2_step8000.
3. Geometry FP@20 ties the best value and is better than b2_step8000.
4. high-DF count is lower than b2_step8000 and lower than b5_step2500.
5. Oldpos bucket improves over b2_step8000.
6. TREC g0/g01 does not show a hard collapse, although g01 NDCG/MAP are weaker than b2_step6000/b5_step2500.
```

Keep as conservative fallback:

```text
checkpoint_id=b2_step6000
checkpoint=/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt
```

理由：

```text
1. official/sparse NDCG remains strongest.
2. top1% postings share, DF gini, and high-DF are much lower.
3. TREC g0 and bm25w=0.46 conservative gate are stronger.
4. Use this when strict noharm / lower concentration matters more than M311 MRR/MAP.
```

Keep as official-oriented candidate, not default:

```text
checkpoint_id=b5_step2500
checkpoint=/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt
```

理由：

```text
official/sparse macro MRR/NDCG/MAP best,
oldpos_hit MRR best,
TREC g0/g01 @0.75 top-rank metrics strong.

But:
  M311 macro below b2_step8000 and b5_step1500;
  R@100 below b2_step8000;
  top1% postings / DF gini / high-DF concentration worse.
```

Demote:

```text
b2_step8000:
  good B2 reference, superseded by b5_step1500 for primary promotion.

b5_step3000:
  online / oldpos-all / TREC-late strongest,
  but not selected due to geometry concentration and weaker M311/official than earlier checkpoints.

soup-b625:
  rejected; do not expand soup grid.
```

Repair decision:

```text
Do not trigger SciFact repair now:
  b5_step1500 does not show SciFact collapse on M311.

Do not trigger oldpos repair now:
  dense_miss oldpos bucket remains unchanged,
  but current data still lacks safe judged negatives for pair repair.

Do not run IDF/sparse_dot regularization ablations yet:
  they remain post-plan ablations after main Stage-B selection is recorded.
```

Final Stage-B status:

```text
Stage-B primary promoted candidate:
  b5_step1500

Stage-B conservative fallback:
  b2_step6000

Stage-B official-oriented diagnostic candidate:
  b5_step2500
```

### Post-plan ablations: B8/B9

User request:

```text
After all planned Stage-B experiments, run the later-added ablations.
```

Implemented code support:

```text
Training:
  scripts/research_sae_m130_bm25sae_stage_b_train.py

Added inert-by-default options:
  --sparse-dot-idf-mode none|query|symmetric
  --sparse-dot-idf-gamma
  --loss-high-df-regularization
  --high-df-regularization-threshold

Candidate group eval:
  scripts/research_sae_q2_eval_checkpoint_groups.py
  now restores sparse_dot_idf_mode/gamma from checkpoint config
  and auto-loads checkpoint latent_idf_snapshot when available.

Official sparse full-corpus eval:
  scripts/research_sae_m110_full_corpus_index_eval.py
  now supports sparse-dot IDF query/symmetric weighting.

Launchers:
  scripts/run_q2_stageb_b8_idf_weighted_sparsedot_smoke_gpu0.sh
  scripts/run_q2_stageb_b8_m311_checkpoint_sweep_gpu0.sh
  scripts/run_q2_stageb_b8_official_sparse_checkpoint_sweep_gpu0.sh
  scripts/run_q2_stageb_b8_oldpos_bucket_eval_gpu0.sh
  scripts/run_q2_stageb_b8_m313_geometry_audit_gpu0.sh
  scripts/run_q2_stageb_b9_highdf_regularization_smoke_gpu0.sh
```

Verification:

```text
Local compile checks:
  research_sae_m130_bm25sae_stage_b_train.py
  research_sae_m110_full_corpus_index_eval.py
  research_sae_q2_eval_checkpoint_groups.py

Remote compile checks:
  same three Python scripts

Shell checks:
  B2 launcher
  official sparse sweep launcher
  B8/B9 launchers
```

#### B8 normalized sparse-dot IDF attempt

First attempted run:

```text
run=ii42-q2-stageb-b8-idf-query-gamma05-a1-h160-clean-ce-q64d96-b3000-v1
mode=query
gamma=0.5
intended scorer:
  normalize query/doc sparse codes
  apply detached IDF
  no renormalization after IDF
```

Issue:

```text
The first launch accidentally used:
  DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex

That diffsae copy did not support query_active_k_override/doc_active_k_override,
so the run failed before checkpointing.

Correct Q2 diffsae root:
  /home/huoju/leask/q2_stagea_simplea13_lt_work/diffsae-codex
```

After relaunch with the correct diffsae root, the normalized implementation was
too slow:

```text
No step250 event after roughly 9 minutes.
GPU0 was active, but the dense normalized scorer required full
batch*candidate*n_features operations.
```

Decision:

```text
Stop normalized B8 attempt.
Do not treat it as a quality result.
```

#### B8-fast raw query-active IDF smoke

To get an executable ablation, B8 was changed to:

```text
score_sparse_idf_fast =
  dot(query_z_active * detached_idf^0.5, doc_z_at_query_active_atoms)

No full-vector sparse normalization.
No high-DF regularization.
Row-minmax still applied inside m310_latent_plus_sparse_dot.
```

Run:

```text
run=ii42-q2-stageb-b8-fast-rawidf-query-gamma05-a1-h160-clean-ce-q64d96-b3000-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b8_fast_rawidf_query_gamma05_a1_h160_clean_ce_q64d96_b3000_v1.log
output=/home/huoju/leask/runs/ii42-q2-stageb-b8-fast-rawidf-query-gamma05-a1-h160-clean-ce-q64d96-b3000-v1
```

Stopped manually after step500 because the signal was negative and slow.

Step250:

```text
elapsed_seconds = 558.962
selection_metric = 0.874912
eval all bm25_sae_mrr20 = 0.2841316
eval all bm25_sae_hit20 = 0.5907805
high_df_atoms = [3271, 13090]
```

Step500:

```text
elapsed_seconds = 970.612
selection_metric = 0.871001
eval all bm25_sae_mrr20 = 0.2809846
eval all bm25_sae_hit20 = 0.5900161
high_df_atoms = [3271, 13090]
checkpoint=/home/huoju/leask/runs/ii42-q2-stageb-b8-fast-rawidf-query-gamma05-a1-h160-clean-ce-q64d96-b3000-v1/bm25sae_stageb_step500.pt
```

Interpretation:

```text
B8-fast is negative:
  candidate metric degraded from step250 to step500;
  high-DF crossing did not improve;
  runtime cost is high;
  no reason to run M311/official sweeps.

Do not continue B8.
```

#### B9 high-DF regularization smoke

Run:

```text
run=ii42-q2-stageb-b9-highdf-reg-lambda1e4-a1-h160-clean-ce-q64d96-b1000-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b9_highdf_reg_lambda1e4_a1_h160_clean_ce_q64d96_b1000_v1.log
output=/home/huoju/leask/runs/ii42-q2-stageb-b9-highdf-reg-lambda1e4-a1-h160-clean-ce-q64d96-b1000-v1

loss:
  CE_multi(score_B, qrels)
+ 1e-4 * loss_high_df_regularization

steps:
  1000 smoke
```

Step250 interim:

```text
elapsed_seconds = 561.935
selection_metric = 0.864990
eval all bm25_sae_mrr20 = 0.2763499
eval all bm25_sae_hit20 = 0.5886400
loss_high_df_regularization = 1.432e-09
high_df_atoms = [3271, 13090]
```

Interim interpretation:

```text
lambda=1e-4 is likely too weak with the current soft-presence proxy.
No high-DF reduction at step250.
B9 is still running to step1000 for a complete short smoke.
```
