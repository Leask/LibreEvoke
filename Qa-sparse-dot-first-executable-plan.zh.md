# Qa sparse-dot-first 可执行计划

更新时间：2026-06-25  
状态：执行版 v1，已补 2026-06-24 H160 v2、long probe、heldout posting coverage、断电恢复、Qa2-B0 LR bracket、Qa1 peak 复现、per-query 诊断、family reweight v1、missing-family 数据恢复、simple_c6 eval smoke、test-qrels split mechanism smoke、mechanism no-harm failed、mix-replay no-harm failed、replay-only continuation control failed、anchored no-harm smoke failed、P2 leakage-safe build watcher started；B1 暂停  
范围：从 0 重启一个独立于旧 Q1/Q2/Q3 命名体系的新 SAE retrieval 实验系列；主线改为 sparse-dot-first，latent-BM25 降级为 secondary / compatibility scorer。

---

## 0. 一页结论

Qa 是一个 clean restart series，不是 Q2 continuation，也不叫 Q3。

```text
Qa0 = 基础设施、冻结对照、数据重做、eval manifest，不训练
Qa1 = from-zero Stage-A，训练健康 sparse dictionary / posting surface
Qa2 = strict sparse-dot Stage-B，主 CE 使用 sparse_dot(q_z, d_z)
Qa3 = sparse-dot focused repair + base recovery
Qa4 = final benchmark、latent-BM25 compatibility、stress/runtime/cost
```

本计划的核心决策：

```text
primary route:
  sparse_dot(q_z, d_z)

health route:
  reconstruction MSE
  AuxK / dead latent control
  Multi-active / progressive active-k curve
  alive/dead、density、q/d overlap、positive posting inclusion

secondary route:
  latent_bm25 binary/raw/l0/b0
  m310_latent_plus_sparse_dot

final deployment route:
  BM25 + sparse_dot fusion
  BM25 + latent_bm25 fusion
  M311 / official / TREC / stress / runtime / cost
```

### 0.1 执行记录：2026-06-24 H160 v2

数据与 embedding：

```text
remote: 100.86.174.112, GPU0 only
text root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean
embedded root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624
do-not-delete note:
  embedded root/TRAINING_DATA_DO_NOT_DELETE.md
audit:
  ok=true
  train rows=87219 docs=97611 queries=46366
  gate_dev rows=13081 docs=273701 queries=7303
  heldout rows=12531 docs=16303 queries=5769
unsafe field hits:
  oldpos/pseudo/unjudged/blocker/llm/old_only = 0
```

Embedding 速度测试后采用：

```text
max_seq_length = 384
max_text_chars = 4000
doc_batch = 32
query_batch = 128
encode_buffer_size = 1024
```

Qa root：

```text
qa_manifest:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/manifests/qa0_manifest_index_v2.json
qa_train_root_v2:
  rows=87219 docs=97611 queries=46366 labels=2225061
qa_dev_proxy_v2:
  rows=13081 docs=273701 queries=7303 labels=16505
qa_heldout_fullcorpus_proxy_v2:
  rows=12531 docs=16303 queries=5769 labels=9240
leakage:
  train/dev overlap=0
  train/heldout overlap=0
  train/final overlap=0
  diagnostic_only_in_train=0
  pair_loss_default_enabled=false
```

Qa1 H160 v2 run summary，dev proxy sampled candidate eval：

```text
A1 q96/d192, 1000 steps:
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-sparsedot-ce-q96d192-h160-b1000-v1
  best step=250
  MRR@10=0.7558, hit@10=0.8828, hit@20=0.9551
  BM25 MRR@10=0.6528, dense MRR@10=0.4149
  note: step1000 hit@10=0.9297 but MRR@10 drops to 0.7332.

A1-wide q128/d256, 500 steps:
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b500-v1
  best MRR step=500
  MRR@10=0.7521, hit@10=0.9082, hit@20=0.9473
  note: wider active-k improves recall profile but does not beat q96 MRR.

A2 multi-active q96/d192 + 0.125*q128/d256 + 0.05*q64/d96, 1000 steps:
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a2-multiactive-q96d192-q128d256-q64d96-h160-b1000-v1
  best MRR step=250
  MRR@10=0.7524, hit@10=0.9102, hit@20=0.9492
  best hit@10=0.9238 at step750, MRR@10=0.7465
  note: multi-active keeps strong recall but still does not beat A1 q96 MRR.
```

当前判断：

```text
该判断已被 4096-row long probe 更新。
512-row sampled eval 对 Qa1-A1 q96/d192 过于乐观；
后续以 0.2 的 3000-step long probe 为准。
```

### 0.2 执行记录：2026-06-24 Qa1 long probe

Long probe 设置：

```text
remote: 100.86.174.112, GPU0 only
train_root:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2
eval_root:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_dev_proxy_v2
candidate_eval_rows:
  4096
steps:
  3000
eval_every/save_every:
  500
BM25 baseline on the 4096-row eval sample:
  MRR@10=0.83710
  hit@10=0.92163
```

Long probe results：

```text
A1 q96/d192, 3000 steps:
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-sparsedot-ce-q96d192-h160-b3000-v1
  best MRR step=2500
  MRR@10=0.83089, hit@10=0.92944, hit@20=0.95630
  best hit@10 step=500
  hit@10=0.93384, MRR@10=0.83055
  final step=3000
  MRR@10=0.82804, hit@10=0.92749
  note: improves recall vs BM25 but does not beat BM25 MRR.

A2 multi-active q96/d192 + 0.125*q128/d256 + 0.05*q64/d96, 3000 steps:
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a2-multiactive-q96d192-q128d256-q64d96-h160-b3000-v1
  best MRR step=2000
  MRR@10=0.83894, hit@10=0.93311, hit@20=0.96045
  best hit@10/final step=3000
  hit@10=0.93506, MRR@10=0.82381
  note: first recipe to beat BM25 MRR on the 4096-row dev-proxy sample, but final checkpoint over-optimizes recall/top-k at the cost of MRR.

A1-wide q128/d256, 3000 steps:
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1
  best MRR step=1000
  MRR@10=0.84015, hit@10=0.93115, hit@20=0.94922
  best hit@10 step=1500
  hit@10=0.93799, MRR@10=0.82577
  final step=3000
  MRR@10=0.81591, hit@10=0.93237
  note: best overall MRR in this long-probe batch; q128/d256 should not be dismissed as too large.
```

Updated judgment：

```text
Current Qa1 best by candidate MRR:
  A1-wide q128/d256 step1000

Current recall-friendly candidate:
  A2 multi-active step2000 / step3000 depending on MRR-vs-hit@10 objective

Do not select final-step checkpoints by default:
  both A2 and q128 show late MRR degradation while hit@10 remains high.

Before Qa2:
  run health / posting coverage / heldout proxy eval on:
    A1-wide q128/d256 step1000
    A2 multi-active step2000
    A1 q96/d192 best as control
  then run Qa2 sparse-dot smoke only on the selected init.
```

### 0.3 执行计划：low-LR long probe

0.2 不能解释为“已经到模型极限”。它只说明当前 `lr=1e-4`
from-zero recipe 在 3000 step 内出现早期 MRR 峰值，继续训练会把
MRR 换成更高 hit@10。下一轮要验证的是：

```text
lower LR 是否能把 early peak 推迟、稳定 MRR，并减少 final-step MRR degradation。
```

测试矩阵：

```text
q128/d256 primary route:
  Q128-LR5e5-B5000:
    active=q128/d256
    lr=5e-5
    steps=5000

  Q128-LR2e5-B5000:
    active=q128/d256
    lr=2e-5
    steps=5000

  Q128-LR5e5-B9000:
    active=q128/d256
    lr=5e-5
    steps=9000

  Q128-LR2e5-B9000:
    active=q128/d256
    lr=2e-5
    steps=9000

A2 multi-active route:
  A2-LR5e5-B5000:
    primary=q96/d192
    wide=q128/d256 weight=0.125
    compression=q64/d96 weight=0.05
    lr=5e-5
    steps=5000

  A2-Wide02-LR5e5-B5000:
    primary=q96/d192
    wide=q128/d256 weight=0.20
    compression=q64/d96 weight=0.05
    lr=5e-5
    steps=5000
```

共用设置：

```text
candidate_eval_rows=4096
eval_every=500
save_every=500
GPU policy=remote GPU0 only
selection must report:
  best-by-dev-MRR
  best-by-hit@10
  final
  heldout/health/posting coverage before any Qa2 promotion
```

执行记录：

```text
Q128-LR5e5-B5000:
  status=done
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b5000-lr5e5-v1
  best-by-MRR step=5000
    MRR@10=0.833659, hit@10=0.933350, hit@20=0.959717
  best-by-hit@10 step=4000
    MRR@10=0.824630, hit@10=0.935547, hit@20=0.960449
  summary-selected step=2000
    MRR@10=0.831322, hit@10=0.935303, hit@20=0.958496
  BM25 same sample:
    MRR@10=0.837103, hit@10=0.921631, hit@20=0.945312
  judgement:
    lr=5e-5 does not beat BM25 or previous q128/d256 lr=1e-4
    best MRR@10=0.840154 at step1000. It improves final stability
    versus q128/d256 lr=1e-4 step3000, but the objective still trades
    first-rank quality for hit@10/hit@20.

Q128-LR2e5-B5000:
  status=done
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b5000-lr2e5-v1
  best-by-MRR step=500
    MRR@10=0.828831, hit@10=0.933838, hit@20=0.956787
  best-by-hit@10 step=2500
    MRR@10=0.824088, hit@10=0.937988, hit@20=0.963867
  final step=5000
    MRR@10=0.824033, hit@10=0.932617, hit@20=0.958496
  summary-selected step=2500
    MRR@10=0.824088, hit@10=0.937988, hit@20=0.963867
  BM25 same sample:
    MRR@10=0.837103, hit@10=0.921631, hit@20=0.945312
  judgement:
    lr=2e-5 increases hit@10/hit@20 but does not improve MRR.
    Compared with lr=5e-5, it is weaker on best-by-MRR and final MRR.
    This argues against "q128 simply needs many more low-LR steps" as the
    primary explanation.

Next execution priority:
  run A2-LR5e5-B5000 and A2-Wide02-LR5e5-B5000 before spending GPU0 on
  Q128-LR5e5-B9000 / Q128-LR2e5-B9000. The 9000-step q128 tests remain
  in the matrix, but the two 5000-step q128 low-LR controls already show
  that single-route q128 is not fixing first-rank MRR.

A2-LR5e5-B5000:
  status=done
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a2-multiactive-q96d192-q128d256-q64d96-h160-b5000-lr5e5-v1
  objective:
    primary=q96/d192
    wide=q128/d256 weight=0.125
    compression=q64/d96 weight=0.05
  best-by-MRR step=1000
    MRR@10=0.829551, hit@10=0.935791, hit@20=0.961426
  best-by-hit@10/final step=5000
    MRR@10=0.824002, hit@10=0.943115, hit@20=0.960693
  summary-selected step=500
    MRR@10=0.829341, hit@10=0.938232, hit@20=0.962158
  BM25 same sample:
    MRR@10=0.837103, hit@10=0.921631, hit@20=0.945312
  judgement:
    A2 baseline improves hit@10 more than the q128 single-route runs,
    but does not improve MRR. The auxiliary wide/narrow CE terms still
    push top-k coverage more than first-rank ordering at lr=5e-5.

A2-Wide02-LR5e5-B5000:
  status=done
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a2-multiactive-wide02-q96d192-q128d256-q64d96-h160-b5000-lr5e5-v1
  objective:
    primary=q96/d192
    wide=q128/d256 weight=0.20
    compression=q64/d96 weight=0.05
  best-by-MRR step=1500
    MRR@10=0.828355, hit@10=0.937256, hit@20=0.961182
  best-by-hit@10 step=2000
    MRR@10=0.827475, hit@10=0.942871, hit@20=0.960938
  final step=5000
    MRR@10=0.825873, hit@10=0.936768, hit@20=0.960205
  summary-selected step=500
    MRR@10=0.827010, hit@10=0.939697, hit@20=0.960449
  BM25 same sample:
    MRR@10=0.837103, hit@10=0.921631, hit@20=0.945312
  judgement:
    Raising wide CE from 0.125 to 0.20 does not improve MRR. It keeps
    hit@10 high but remains below A2 baseline best-by-MRR and below
    q128/d256 lr=5e-5 best-by-MRR. This weakens the multi-active-as-is
    Qa2 init case.

Q128-LR5e5-B9000:
  status=done
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b9000-lr5e5-v1
  best-by-MRR step=3000
    MRR@10=0.832683, hit@10=0.937500, hit@20=0.962158
  best-by-hit@10 step=2500
    MRR@10=0.831203, hit@10=0.938477, hit@20=0.963135
  final step=9000
    MRR@10=0.823518, hit@10=0.932861, hit@20=0.959229
  summary-selected step=6000
    MRR@10=0.825682, hit@10=0.933594, hit@20=0.959717
  BM25 same sample:
    MRR@10=0.837103, hit@10=0.921631, hit@20=0.945312
  judgement:
    Extending lr=5e-5 to 9000 steps does not produce late MRR recovery.
    The best MRR shifts later than the old q128/d256 lr=1e-4 run, but
    still stays below BM25 and below the previous q128/d256 lr=1e-4
    best MRR@10=0.840154 at step1000. The final checkpoint again trades
    first-rank quality for relatively high top-k recall.

Q128-LR2e5-B9000:
  status=done
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b9000-lr2e5-v1
  best-by-MRR step=8500
    MRR@10=0.830577, hit@10=0.936279, hit@20=0.961670
  best-by-hit@10 step=4500
    MRR@10=0.825117, hit@10=0.939697, hit@20=0.960205
  final step=9000
    MRR@10=0.824510, hit@10=0.937744, hit@20=0.961182
  summary-selected step=6000
    MRR@10=0.824407, hit@10=0.937256, hit@20=0.961182
  BM25 same sample:
    MRR@10=0.837103, hit@10=0.921631, hit@20=0.945312
  judgement:
    lr=2e-5 shows one late MRR rebound at step8500, but it still remains
    below BM25, below Q128-LR5e5-B9000 best-by-MRR, and below the old
    q128/d256 lr=1e-4 best. The best hit@10 point again has materially
    weaker MRR, confirming that lower LR and longer training do not fix
    the first-rank ordering problem.

Interim judgement after completed low-LR controls:
  all low-LR controls improve hit@10/hit@20 relative to BM25, but none
  beats BM25 on MRR@10. The issue is unlikely to be "not enough steps"
  alone. The stronger hypothesis is objective/selection mismatch:
  Stage-A sparse-dot CE is learning top-k positive inclusion but not
  first-rank ordering.

Final low-LR conclusion:
  the 5000-step and 9000-step controls rule out "just train the same
  q128 sparse-dot CE objective longer/lower LR" as the next main path.
  Continue from objective/selection redesign, not from more steps of the
  same recipe. Any Qa2 promotion should use explicit dev-MRR checkpoint
  selection, because the training script summary metric selected
  lower-MRR checkpoints in both 9000-step runs.
```

### 0.4 执行记录：Qa1 saved-best heldout posting coverage 与断电恢复

Checkpoint persistence caveat：

```text
Original dev-MRR peak checkpoints were not persisted:
  A1-wide q128/d256 b3000:
    dev-MRR peak step=1000, MRR@10=0.840154
    persisted best.pt corresponds to script selection metric, not pure dev-MRR.

  A2 multi-active b3000:
    dev-MRR peak step=2000, MRR@10=0.838941
    persisted best.pt is not guaranteed to be the pure dev-MRR checkpoint.

  A1 q96/d192 b3000:
    dev-MRR peak step=2500, MRR@10=0.830895
    persisted best.pt is not guaranteed to be the pure dev-MRR checkpoint.

Non-equivalent rerun:
  q128 materialize-step1000 with max_steps=1000 produced MRR@10=0.832869.
  This must not be treated as the original step1000 checkpoint, because
  m130 uses progress = global_step / total_steps for the tau/ST schedule.
  Changing max_steps from 3000 to 1000 changes the training trajectory.
```

Heldout posting coverage already completed on saved-best checkpoints：

```text
q128 saved-best, heldout, sparse_dot, q64/d96:
  positive_overlap_mean=7.937229
  positive_overlap_zero_rate=0.038420
  positive_candidate_inclusion_rate=0.979719
  first_positive_top20=0.721789
  first_positive_top100=0.819899
  recall@100_proxy=0.744832
  mrr@20_proxy=0.549793
  postings_touched_mean=7870.752
  candidate_docs_opened_proxy_mean=5939.800

q128 saved-best, heldout, sparse_dot, q96/d192:
  positive_overlap_mean=16.445346
  positive_overlap_zero_rate=0.004978
  positive_candidate_inclusion_rate=0.998267
  first_positive_top20=0.807592
  first_positive_top100=0.882822
  recall@100_proxy=0.803211
  mrr@20_proxy=0.635086
  postings_touched_mean=22533.605
  candidate_docs_opened_proxy_mean=11573.900

q128 saved-best, heldout, sparse_dot, q128/d256:
  positive_overlap_mean=24.161472
  positive_overlap_zero_rate=0.000974
  positive_candidate_inclusion_rate=0.999480
  first_positive_top20=0.834807
  first_positive_top100=0.903449
  recall@100_proxy=0.823026
  mrr@20_proxy=0.663458
  postings_touched_mean=39223.288
  candidate_docs_opened_proxy_mean=14265.916

A2 saved-best, heldout, sparse_dot, q96/d192:
  positive_overlap_mean=16.441883
  positive_overlap_zero_rate=0.006710
  positive_candidate_inclusion_rate=0.997227
  first_positive_top20=0.806206
  first_positive_top100=0.879529
  recall@100_proxy=0.800511
  mrr@20_proxy=0.635436
  postings_touched_mean=22785.424
  candidate_docs_opened_proxy_mean=11629.482

q96 saved-best, heldout, sparse_dot, q96/d192:
  positive_overlap_mean=16.483225
  positive_overlap_zero_rate=0.010606
  positive_candidate_inclusion_rate=0.996880
  first_positive_top20=0.799792
  first_positive_top100=0.876062
  recall@100_proxy=0.799731
  mrr@20_proxy=0.633806
  postings_touched_mean=23217.366
  candidate_docs_opened_proxy_mean=11584.751
```

M313 geometry audit, heldout q96/d192:

```text
output:
  /home/huoju/leask/runs/ii42-qa1-m313-geometry-savedbest-heldout-q96d192-v1/m313_geometry_audit_summary.json

q128 saved-best:
  dead_atom_ratio_q32=0.0
  dead_atom_ratio_d64=0.0
  live_atom_count=16384
  activation_entropy=0.979812
  top1pct_postings_share=0.068606
  doc_df_gini=0.385705
  query_high_df_mass=0.0
  atoms_crossing_max_df_threshold=0
  latent_only_recall_100=0.849785
  latent_only_recall_1000=0.928754
  first_positive_top20=0.806552
  first_positive_top100=0.876755
  postings_touched=11597.024
  positive_negative_shared_atom_margin=2312.663

A2 saved-best:
  dead_atom_ratio_q32=0.0
  dead_atom_ratio_d64=0.0
  live_atom_count=16384
  activation_entropy=0.979390
  top1pct_postings_share=0.065716
  doc_df_gini=0.389692
  query_high_df_mass=0.0
  atoms_crossing_max_df_threshold=0
  latent_only_recall_100=0.849745
  latent_only_recall_1000=0.930827
  first_positive_top20=0.806032
  first_positive_top100=0.876582
  postings_touched=11728.519
  positive_negative_shared_atom_margin=2323.548
```

Gate read：

```text
Qa1-2 posting coverage:
  pass on saved-best heldout q96/d192.
  All three candidates have positive inclusion >0.996 and first_positive_top100
  >0.876, so sparse-dot posting surface is not collapsed.

Candidate comparison on heldout q96/d192:
  q128 saved-best has the best positive inclusion, top100, recall@100 proxy,
  and slightly lower posting/candidate cost.
  A2 saved-best has a tiny mrr@20 proxy edge.
  q96 saved-best is slightly weaker and should remain a control.

Candidate comparison on heldout q128/d256:
  q128 saved-best gets the strongest posting/ranking proxy so far:
  inclusion=0.999480, first_positive_top100=0.903449,
  recall@100_proxy=0.823026, mrr@20_proxy=0.663458.
  The tradeoff is cost: postings_touched_mean rises to 39223, versus
  22534 for the same checkpoint at q96/d192.

Qa1-3 Stage-B readiness:
  pass for a Qa2-B0 smoke, not for a long Stage-B promotion.
  Posting coverage and M313 geometry do not show sparse channel collapse.
  The remaining risk is checkpoint selection: original pure dev-MRR peaks were
  not saved, so any Stage-B smoke must explicitly state whether it initializes
  from persisted saved-best or from a rerun with per-eval checkpoint snapshots.
```

Power outage recovery, 2026-06-24：

```text
remote host:
  100.86.174.112 reachable again.
  reboot observed around 2026-06-24 12:01 UTC.

active work after reboot:
  tmux sessions: none
  docker containers: none
  GPU0: free

completed outputs verified after reboot:
  /home/huoju/leask/runs/ii42-qa1-health-posting-autopsy-heldout-controls-q96-v1/q3_sae_channel_autopsy_v1.tsv
  /home/huoju/leask/runs/ii42-qa1-health-posting-autopsy-savedbest-dev-heldout-v1/qa1_q128_savedbest/qa_heldout_fullcorpus_proxy_v2/q64d96/q3_sae_channel_autopsy.json
  /home/huoju/leask/runs/ii42-qa1-health-posting-autopsy-savedbest-dev-heldout-v1/qa1_q128_savedbest/qa_heldout_fullcorpus_proxy_v2/q96d192/q3_sae_channel_autopsy.json
  /home/huoju/leask/runs/ii42-qa1-health-posting-autopsy-q128-savedbest-heldout-q128d256-v1/q3_sae_channel_autopsy_v1.tsv
  /home/huoju/leask/runs/ii42-qa1-m313-geometry-savedbest-heldout-q96d192-v1/m313_geometry_audit_summary.json

interrupted work:
  q128 saved-best heldout q128/d256 profile was interrupted around
  scoring query 1900/5769 before reboot.
  It was rerun as a single-profile eval-only recovery run and completed at
  2026-06-24 12:27 UTC. Do not rerun the full matrix.
```

Immediate next step after outage：

```text
1. Do not restart training immediately.
2. Missing q128 saved-best heldout q128/d256 autopsy profile is now complete.
3. Narrow M313 geometry audit for q128 saved-best and A2 saved-best is complete.
4. Next: run Qa2-B0 strict sparse-dot smoke. Init choice:
   preferred smoke init = q128 saved-best; use q96/d192 as the primary
   cost-balanced profile and q128/d256 as a high-recall/high-cost profile.
   A2 saved-best remains a near-tie control only if GPU budget allows.
5. Before any long Qa2 run, fix checkpoint selection / per-eval checkpoint
   persistence so future dev-MRR peaks are not lost.
```

判定：

```text
如果 low-LR q128 在 5000/9000 step 保持或超过 q128@1000 的
MRR@10=0.84015，同时 final MRR 不再明显掉，说明 1e-4 是过快训练。

如果 low-LR 仍出现早期峰值和后期 MRR degradation，则问题更可能在
Stage-A CE objective / candidate-row distribution / selection metric，而不是步数不足。

如果 A2-wide0.2 提升 MRR 或稳定 hit@10 且不牺牲 MRR，则下一轮把
multi-active 作为 Qa2 init 候选；否则 q128/d256 primary 继续作为主候选。
```

为什么这么改：OpenAI SAE 论文讨论的是 TopK sparse autoencoder 本体：输入 activation 经过 TopK sparse latent，再用 decoder 重构 activation。它没有 BM25、IDF、DF、posting term saturation 这些 IR scorer 假设。因此迁移到本项目时，最自然的主线应是先学习健康的 shared sparse coordinate basis，再用 sparse_dot 检查 query/doc 是否在同一 sparse feature space 中对齐。latent-BM25 可以保留为 retrieval-specific scorer，但不应继续主导 Qa1/Qa2 的训练。

### 0.5 Post-Qa2 执行计划：Qa1 peak 保存 + 诊断优先

Qa2-B0 bracket 结论：

```text
q96/d192 lr=5e-7 / 1e-6 / 2e-6:
  no clear improvement over lr=1e-6 step250.

q128/d256 lr=1e-6:
  tiny dev-candidate improvement, but no heldout-MRR promotion over Qa1 init.

Decision:
  do not run Qa2-B1.
  do not start objective redesign before diagnostics.
```

当前执行顺序：

```text
1. Qa1-A1-wide q128/d256 b3000 rerun with explicit step checkpoint saves.
   Keep max_steps=3000 so tau/ST schedule matches the original trajectory.
   Save:
     500,1000,1500,2000,2500,3000
   Output:
     /home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-savepeaks-v1

2. Per-query wins/losses diagnostics.
   Compare Qa1 saved-best / Qa2-B0 q96 / Qa2-B0 q128 and then the new
   saved Qa1 peak checkpoints once available.
   Required output:
     rank delta, top20/top100 flip, inclusion flip, posting cost delta,
     query-family/domain aggregates.

3. Low-risk Qa1 representation/selection fixes only.
   Allowed now:
     checkpoint persistence, aligned eval, per-profile heldout autopsy.
   Not automatic:
     32k capacity or broad multi-active sweep.

4. Blocked until diagnostics:
   objective redesign.

5. Diagnostic-dependent branch:
   If failures are family/domain concentrated, prefer data/family reweighting.
   If failures are global first-positive-rank/top20 tradeoff, prefer objective
   redesign.
   If failures are posting geometry/capacity, return to Qa1 representation.
```

Execution record, 2026-06-24:

```text
Qa1-A1-wide q128/d256 b3000 savepeaks:
  output=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-savepeaks-v1
  log=/home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/logs/ii42_qa1_stagea_a1_wide_sparsedot_ce_q128d256_h160_b3000_savepeaks_v1.log
  active=q128/d256
  max_steps=3000
  saved checkpoints:
    step500, step1000, step1500, step2000, step2500, step3000

dev proxy candidate eval, 4096 rows:
  BM25:
    MRR@10=0.837103
    MRR@20=0.838693
    hit@10=0.921631
    hit@20=0.945313

  model step500:
    MRR@10=0.837303
    MRR@20=0.838955
    hit@10=0.932129
    hit@20=0.955566

  model step1000:
    MRR@10=0.840154
    MRR@20=0.841415
    hit@10=0.931152
    hit@20=0.949219

  model step1500:
    MRR@10=0.825766
    MRR@20=0.827164
    hit@10=0.937988
    hit@20=0.959229

  model step2000:
    MRR@10=0.823796
    MRR@20=0.825648
    hit@10=0.932373
    hit@20=0.960205

  model step2500:
    MRR@10=0.817699
    MRR@20=0.819673
    hit@10=0.927734
    hit@20=0.955811

  model step3000:
    MRR@10=0.815913
    MRR@20=0.817829
    hit@10=0.932373
    hit@20=0.958740

Interpretation:
  The original A1-wide step1000 MRR peak is reproducible when max_steps=3000
  is kept fixed. The selection-metric best remains step500, so future
  promotion must use explicit dev-MRR/heldout gates, not only summary best.pt.

Immediate next:
  run heldout q3 autopsy with WRITE_PER_QUERY=1 for q96 and q128 comparisons,
  then generate per-query delta reports.
```

Per-query heldout diagnostics, 2026-06-24:

```text
Autopsy outputs:
  q96:
    /home/huoju/leask/runs/ii42-qa-perquery-autopsy-qaheldout-q96-v1
  q128:
    /home/huoju/leask/runs/ii42-qa-perquery-autopsy-qaheldout-q128-v1

Delta report outputs:
  q96 Qa1 saved-best vs Qa2-B0:
    /home/huoju/leask/runs/ii42-qa-perquery-delta-qaheldout-q96-qa1saved-vs-qa2b0-v1
  q128 Qa1 saved-best vs Qa2-B0:
    /home/huoju/leask/runs/ii42-qa-perquery-delta-qaheldout-q128-qa1saved-vs-qa2b0-v1
  q128 Qa1 saved-best vs Qa1 savepeak step1000:
    /home/huoju/leask/runs/ii42-qa-perquery-delta-qaheldout-q128-qa1saved-vs-savepeak1000-v1

q96 Qa1 saved-best -> Qa2-B0:
  rank_delta_mean=-1.148984
  top20_gain/loss=12/7
  top100_gain/loss=5/3
  inclusion_gain/loss=0/0
  postings_touched_delta_mean=-3.556
  candidate_docs_opened_delta_mean=-0.919
  read:
    tiny mixed rank reshuffle; no coverage change; not a promotion signal.

q128 Qa1 saved-best -> Qa2-B0:
  rank_delta_mean=+0.343913
  top20_gain/loss=7/12
  top100_gain/loss=8/5
  inclusion_gain/loss=0/0
  postings_touched_delta_mean=-12.622
  candidate_docs_opened_delta_mean=-1.099
  read:
    tiny top100/mean-rank movement but top20 worsens; not a promotion signal.

q128 Qa1 saved-best -> Qa1 savepeak step1000:
  rank_delta_mean=-2.913662
  top20_gain/loss=106/138
  top100_gain/loss=82/93
  inclusion_gain/loss=2/0
  postings_touched_delta_mean=+831.382
  candidate_docs_opened_delta_mean=+8.958
  high_df_contribution:
    saved-best=0.008940
    savepeak_step1000=0.023801
  heldout aggregate:
    saved-best mrr@20_proxy=0.663458
    savepeak_step1000 mrr@20_proxy=0.659178
    saved-best recall@100_proxy=0.823026
    savepeak_step1000 recall@100_proxy=0.822061
  read:
    step1000 is a dev-candidate MRR peak, not a heldout full-corpus promotion.
    It increases positive overlap/inclusion slightly but worsens top20/top100,
    MRR, recall, posting cost, and high-DF concentration.

Family-level signal:
  savepeak step1000 regressions concentrate in nfcorpus, climate-fever,
  cqadupstack, and parts of hotpotqa/scidocs, while posting cost rises in
  several large families. This points more toward selection/generalization and
  data/family balance than toward simply training longer or promoting a
  different checkpoint.

Decision:
  Keep Qa1 saved-best as the current heldout-stable checkpoint.
  Preserve step1000 for analysis, but do not promote it.
  Next branch should prioritize family/data diagnostics or selection-metric
  repair before objective redesign or 32k capacity.
```

### 0.6 执行记录：family/data reweight v1

Family coverage report：

```text
output:
  /home/huoju/leask/runs/ii42-qa-family-reweight-report-v1

files:
  qa_family_reweight_report.md
  qa_family_reweight_report.json
  family_distribution.tsv
  family_delta_joined.tsv
```

Coverage diagnosis：

```text
Heldout families absent from current train root:
  beir15:trec-covid
  beir15:cqadupstack
  beir15:climate-fever
  beir15:scidocs
  beir15:nq
  trec-dl:2020

Large train-only family:
  beir15:fiqa
    train rows=23269
    train row share=26.7%
    heldout rows=0

Top heldout families:
  beir15:trec-covid rows=2739 share=21.9% train_rows=0
  beir15:cqadupstack rows=2519 share=20.1% train_rows=0
  beir15:hotpotqa rows=2504 share=20.0% train_rows=13514
  beir15:msmarco rows=1821 share=14.5% train_rows=4826
  beir15:climate-fever rows=703 share=5.6% train_rows=0
  beir15:fever rows=627 share=5.0% train_rows=10162
  trec-dl:2020 rows=611 share=4.9% train_rows=0
  beir15:nfcorpus rows=570 share=4.5% train_rows=23426
  beir15:scidocs rows=329 share=2.6% train_rows=0
  beir15:nq rows=108 share=0.9% train_rows=0

Interpretation:
  The largest heldout regressions are mostly not directly represented in
  qa_train_root_v2. Reweighting the existing train root can only test whether
  proxy families improve generalization; it cannot replace missing-family row
  generation.
```

Conservative weighted root：

```text
input:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2

output:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2_family_reweight_v1

do-not-delete note:
  output/TRAINING_DATA_DO_NOT_DELETE.md

scales:
  family beir15:fiqa=0.85
  family beir15:hotpotqa=1.15
  family beir15:msmarco=1.10
  family beir15:scifact=1.10
  bucket long_tail_stackexchange=1.10

summary:
  rows=87219
  changed_rows=53631
  total_weight_before=77143.950
  total_weight_after=78208.497
  rows are preserved; sidecars are symlinked; only row_weight changes.

weight movement:
  nfcorpus 20654.85 -> 20654.85
  hotpotqa 13514.00 -> 15541.10
  fiqa 16975.45 -> 14429.13
  fever 10162.00 -> 10162.00
  msmarco 4826.00 -> 5308.60
  scifact 1067.65 -> 1174.41
  StackExchange buckets +10%
```

Decision：

```text
Family reweight v1 is a low-risk Qa1 Stage-A smoke candidate. It should be
evaluated against Qa1 saved-best using the same q128/d256 heldout autopsy.
If it does not improve heldout top20/MRR without increasing high-DF/posting
cost, do not continue this branch by scaling weights more aggressively.

If it helps only partially, next data step should be adding heldout-like train
rows for missing families, not objective redesign:
  trec-covid / cqadupstack / climate-fever / scidocs / nq / trec-dl.

Objective redesign and 32k capacity remain blocked until this data-family
smoke and/or missing-family row availability is understood.
```

Qa1 family-reweight smoke：

```text
run:
  /home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b1500-familyreweight-v1

log:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/logs/ii42_qa1_stagea_a1_wide_sparsedot_ce_q128d256_h160_b1500_familyreweight_v1.log

setup:
  active=q128/d256
  max_steps=1500
  eval_every=500
  save checkpoints=500,1000,1500
  train_root=/home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2
  coverage_root=/home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2_family_reweight_v1

dev proxy candidate eval, 4096 rows:
  BM25:
    MRR@10=0.837103
    MRR@20=0.838693
    hit@10=0.921631
    hit@20=0.945313

  family-reweight step500:
    MRR@10=0.836216
    MRR@20=0.837927
    hit@10=0.931152
    hit@20=0.956543

  family-reweight step1000:
    MRR@10=0.840300
    MRR@20=0.842148
    hit@10=0.931885
    hit@20=0.957764

  family-reweight step1500:
    MRR@10=0.832995
    MRR@20=0.834962
    hit@10=0.927490
    hit@20=0.955811

Comparison to previous savepeaks run:
  Previous savepeaks step1000:
    MRR@10=0.840154
    MRR@20=0.841415
    hit@10=0.931152
    hit@20=0.949219

  Family-reweight step1000:
    MRR@10=+0.000146
    MRR@20=+0.000733
    hit@10=+0.000733
    hit@20=+0.008545

Read:
  family-reweight v1 gives a small positive dev-candidate signal at step1000,
  but step1500 already regresses. Treat step1000 as the only heldout-autopsy
  candidate; do not promote from dev candidate eval alone.

Next:
  run q128/d256 heldout q3 autopsy for family-reweight step1000 and compare
  against Qa1 saved-best and prior savepeak step1000 per-query outputs.
```

Family-reweight heldout autopsy：

```text
output:
  /home/huoju/leask/runs/ii42-qa-familyreweight-autopsy-qaheldout-q128-v1

checkpoint:
  /home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b1500-familyreweight-v1/bm25sae_stagea_step1000.pt

profile:
  q128/d256

sparse_dot heldout aggregate:
  positive_overlap_mean=24.454329
  positive_overlap_zero_rate=0.001082
  positive_candidate_inclusion_rate=1.000000
  first_positive_top20=0.828913
  first_positive_top100=0.898943
  recall@100_proxy=0.819859
  mrr@20_proxy=0.662577
  postings_touched_mean=40662.454
  candidate_docs_opened_proxy_mean=14302.748
  high_df_contribution_mean=0.030297

Comparison:
  Qa1 saved-best q128/d256:
    mrr@20=0.663458
    recall@100=0.823026
    first_positive_top20=0.834807
    first_positive_top100=0.903449
    postings_touched=39223.288
    high_df=0.008940

  Qa1 savepeak step1000 q128/d256:
    mrr@20=0.659178
    recall@100=0.822061
    first_positive_top20 lower than saved-best
    postings_touched=40054.669
    high_df=0.023801

Read:
  family-reweight step1000 is better than the previous savepeak step1000 on
  heldout MRR, but still does not beat Qa1 saved-best. It also raises posting
  cost and high-DF contribution versus saved-best.
```

Per-query deltas：

```text
Qa1 saved-best -> family-reweight step1000:
  output=/home/huoju/leask/runs/ii42-qa-perquery-delta-qaheldout-q128-qa1saved-vs-familyrw1000-v1
  rank_delta_mean=-5.271451
  top20_gain/loss=111/145
  top100_gain/loss=79/105
  inclusion_gain/loss=3/0
  postings_touched_delta_mean=+1439.166
  candidate_docs_opened_delta_mean=+36.832
  positive_overlap_delta_mean=+0.175

Qa1 savepeak step1000 -> family-reweight step1000:
  output=/home/huoju/leask/runs/ii42-qa-perquery-delta-qaheldout-q128-savepeak1000-vs-familyrw1000-v1
  rank_delta_mean=-2.358294
  top20_gain/loss=124/126
  top100_gain/loss=80/95
  inclusion_gain/loss=1/0
  postings_touched_delta_mean=+607.785
  candidate_docs_opened_delta_mean=+27.874
  positive_overlap_delta_mean=+0.135

Family reads vs saved-best:
  climate-fever:
    rank_delta_mean=-57.47, top20 24/33, postings +4890.79
  cqadupstack:
    rank_delta_mean=-17.93, top20 34/49, postings +1517.61
  nfcorpus:
    rank_delta_mean=+77.93, top20 3/10, postings +2412.75
  scidocs:
    rank_delta_mean=+123.33, top20 10/9, postings +3747.61
  hotpotqa:
    rank_delta_mean=+3.77, top20 35/35, postings +547.12

Decision:
  Do not promote family-reweight step1000.
  Do not continue this branch by increasing existing family weights.
  Next data branch should look for generating/adding rows for missing heldout
  families directly: trec-covid, cqadupstack, climate-fever, scidocs, nq,
  and trec-dl.
```

Missing-family source audit：

```text
remote:
  100.86.174.112

local available official BEIR source:
  /home/huoju/leask/data/beir_official/scidocs
    corpus.jsonl
    queries.jsonl
    qrels/test.tsv

not found under /home/huoju/leask/data/beir_official:
  trec-covid
  cqadupstack
  climate-fever
  nq
  fever
  hotpotqa
  msmarco

available TREC-DL source:
  /home/huoju/leask/data/trec_dl
    2019 qrels/top1000/query files
    2020 qrels/top1000/query files

previous TREC-DL generated roots:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1
  status=missing now; likely cleaned.

previous MSMARCO embedding dependency:
  /home/huoju/leask/runs/m150-beir-full-pplx-homeai/msmarco
  status=missing now; required by build_q1_trec_dl_explicit_negative_roots.py.
```

Missing-family data restoration execution：

```text
source root:
  /home/huoju/leask/data/beir_official

source downloader/auditor:
  scripts/research_sae_download_beir_official.py

restore target datasets:
  arguana
  climate-fever
  cqadupstack
  dbpedia-entity
  fever
  fiqa
  hotpotqa
  msmarco
  nfcorpus
  nq
  quora
  scidocs
  scifact
  trec-covid
  webis-touche2020

completed remote source download:
  session=ii42_beir_official_missing_download_v1
  log=/home/huoju/leask/logs/ii42_beir_official_missing_download_v1.log
  done=2026-06-24T18:10:59+00:00
  source_root_size=32G

required source markers:
  /home/huoju/leask/data/beir_official/SOURCE_DATA_DO_NOT_DELETE.md
  /home/huoju/leask/data/beir_official/<dataset>/SOURCE_DATA_DO_NOT_DELETE.md

PPLX materialized embedding root:
  /home/huoju/leask/runs/m150-beir-full-pplx

materializer wrapper:
  scripts/run_qa_beir_pplx_materialize_missing_gpu0_remote.sh

targeted PPLX materialization:
  session=ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
  log=/home/huoju/leask/logs/ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1.log
  host_script=/home/huoju/leask/logs/ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1.host.sh
  restarted=2026-06-24T20:45:38+00:00
  stopped_for_eval_smoke=2026-06-25T00:35Z
  scope=targeted missing families only
  datasets=trec-covid scidocs cqadupstack nq climate-fever

completed materialized datasets:
  trec-covid:
    documents=171331
    queries=1714
    done_marker=.materialized_done
  scidocs:
    documents=25657
    queries=257
    done_marker=.materialized_done
  cqadupstack:
    documents=457199
    queries=4572
    done_marker=.materialized_done

partial materialized datasets:
  nq:
    documents=994297 / 2681468
    queries=0
    status=running document embedding
  climate-fever:
    documents=636927 / 5416593
    queries=0
    status=paused before query embedding

current_status:
  resumed after eval smoke, then paused for mechanism smoke:
    session=ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
    pane_pid=60016
    resumed=2026-06-25T00:51:16+00:00
    datasets=nq climate-fever
    current_dataset=nq
    current_progress_at_2026-06-25T00:52Z=242686 / 2681468 docs
    gpu_policy=GPU0 only
    free_disk_at_resume=976G
  resumed after mechanism smoke:
    session=ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
    pane_pid=64617
    resumed=2026-06-25T01:52:51+00:00
    datasets=nq climate-fever
    current_dataset=nq
    current_progress_at_2026-06-25T01:53Z=481278 / 2681468 docs
    gpu_policy=GPU0 only
  resumed after replay-only control:
    session=ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
    pane_pid=110169
    resumed=2026-06-25T04:27:37+00:00
    datasets=nq climate-fever
    current_dataset=nq
    current_progress_at_2026-06-25T04:31Z=786426 / 2681468 docs
    resume_skip_count=778235
    first_new_progress=embedded 5120, rows_per_s 100.48
    log=/home/huoju/leask/logs/ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1.log
    output=/home/huoju/leask/runs/m150-beir-full-pplx
    gpu_policy=GPU0 only
  resumed after anchored no-harm smoke:
    session=ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1
    pane_pid=128879
    resumed=2026-06-25T05:32:17+00:00
    datasets=nq climate-fever
    current_dataset=nq
    current_progress_at_2026-06-25T05:36Z=932857 / 2681468 docs
    resume_skip_count=927738
    first_new_progress=embedded 5120, rows_per_s 100.39
    log=/home/huoju/leask/logs/ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1.log
    output=/home/huoju/leask/runs/m150-beir-full-pplx
    gpu_policy=GPU0 only
  progress at P2 watcher start:
    timestamp=2026-06-25T05:46Z
    nq_documents=994297 / 2681468
    climate_fever_documents=636927 / 5416593
    nq_queries=0
    climate_fever_queries=0
    gpu0_utilization=100%
    gpu1_utilization=0%

stopped full BEIR-15 materialization:
  reason:
    Storage is sufficient, but full BEIR-15 materialization is not needed for
    the immediate Qa missing-family branch and would spend several days on
    unrelated large corpora.
  full_docs=33,860,495
  targeted_missing_family_docs=8,752,249
  free_disk_at_decision=987G
  estimated_full_materialized_root=300-380G
  estimated_targeted_increment=<100G

wrapper repair:
  The first materialization launch failed because DATASETS contains spaces and
  was passed through ssh without shell-safe quoting. The wrapper now builds
  both the ssh command and tmux command with Bash arrays plus %q quoting.
  Resume handling was also repaired so .materialized_done is checked by
  existence and future completions write a timestamp instead of a zero-byte
  marker.
  Resume prepare was repaired so an interrupted dataset with existing
  documents.input.jsonl and queries.input.jsonl does not regenerate large
  input files unless FORCE_PREPARE=1.

batch/buffer probe:
  probe roots:
    /home/huoju/leask/runs/m150-beir-full-pplx/_batch_probe_20260624
    /home/huoju/leask/runs/m150-beir-full-pplx/_buffer_probe_20260624
  sample:
    climate-fever first 32768 document rows
  results:
    b32/buf1024  rows_per_s=128.804
    b64/buf2048  rows_per_s=120.227
    b128/buf4096 rows_per_s=116.101
    b256/buf8192 early rows_per_s ~=111; stopped
    b32/buf2048  rows_per_s=123.255
    b32/buf4096  rows_per_s=122.722
  decision:
    Do not increase SentenceTransformer microbatch or encode buffer for this
    PPLX path. The original doc_batch=32 and encode_buffer_size=1024 are the
    fastest tested settings on the representative climate-fever sample.

required embedding/training-data markers:
  /home/huoju/leask/runs/m150-beir-full-pplx/TRAINING_DATA_DO_NOT_DELETE.md
  /home/huoju/leask/runs/m150-beir-full-pplx/<dataset>/TRAINING_DATA_DO_NOT_DELETE.md

missing-family eval smoke:
  wrapper:
    scripts/run_qa_missing_family_eval_smoke_gpu0_remote.sh
  session:
    ii42_qa_missing_family_eval_smoke_simple_c6_gpu0_v1
  log:
    /home/huoju/leask/logs/ii42_qa_missing_family_eval_smoke_simple_c6_gpu0_v1.log
  run_root:
    /home/huoju/leask/runs/ii42-qa-missing-family-eval-smoke-simple-c6-v1
  marker:
    /home/huoju/leask/runs/ii42-qa-missing-family-eval-smoke-simple-c6-v1/EVAL_SMOKE_DO_NOT_DELETE.md
  checkpoint:
    /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
  datasets:
    trec-covid scidocs cqadupstack
  split:
    BEIR test qrels were used for evaluation only; do not use these rows for
    Qa training.
  completed:
    2026-06-25T00:47:38+00:00

eval smoke metrics, simple_c6 q96/d96, top_k=100:
  trec-covid:
    docs=171331
    eval_queries=50
    dense:
      ndcg@10=0.918419 map@100=0.138656 recall@20=0.044307 recall@100=0.167449 mrr@20=0.970000
    sae:
      ndcg@10=0.722897 map@100=0.093542 recall@20=0.035699 recall@100=0.129884 mrr@20=0.846333
    bm25_sae_score_fusion:
      ndcg@10=0.748242 map@100=0.096211 recall@20=0.037096 recall@100=0.131677 mrr@20=0.882857
    bm25_dense_score_fusion:
      ndcg@10=0.911603 map@100=0.128378 recall@20=0.043724 recall@100=0.156171 mrr@20=0.990000

  scidocs:
    docs=25657
    eval_queries=256
    dense:
      ndcg@10=0.233238 map@100=0.164241 recall@20=0.315820 recall@100=0.491732 mrr@20=0.390798
    sae:
      ndcg@10=0.220107 map@100=0.153560 recall@20=0.291081 recall@100=0.455404 mrr@20=0.384215
    bm25_sae_score_fusion:
      ndcg@10=0.222818 map@100=0.156310 recall@20=0.292839 recall@100=0.455208 mrr@20=0.388566
    bm25_dense_score_fusion:
      ndcg@10=0.228378 map@100=0.161552 recall@20=0.319141 recall@100=0.481185 mrr@20=0.394925

  cqadupstack:
    docs=457199
    eval_queries=256
    dense:
      ndcg@10=0.449624 map@100=0.412411 recall@20=0.612345 recall@100=0.772364 mrr@20=0.453738
    sae:
      ndcg@10=0.386599 map@100=0.355025 recall@20=0.550789 recall@100=0.733701 mrr@20=0.397522
    bm25_sae_score_fusion:
      ndcg@10=0.402733 map@100=0.369025 recall@20=0.566377 recall@100=0.706771 mrr@20=0.418347
    bm25_dense_score_fusion:
      ndcg@10=0.452667 map@100=0.415730 recall@20=0.618669 recall@100=0.755758 mrr@20=0.463269

eval smoke read:
  simple_c6 has real missing-family signal: SAE and BM25+SAE are well above
  BM25 on the completed missing-family datasets.
  However, BM25+SAE does not beat dense or BM25+dense. This is not evidence to
  promote simple_c6 as the solved objective; it is evidence that missing-family
  data can support targeted diagnosis before any larger Qa branch.

test-qrels split mechanism smoke:
  purpose:
    Check whether missing-family qrels can move the model when they are added
    as supervised rows. This intentionally splits BEIR test qrels into
    internal train/dev/test subsets and is not an official BEIR test result.
  wrapper:
    scripts/run_qa_missing_family_mechanism_smoke_gpu0_remote.sh
  split_builder:
    scripts/research_sae_qa_missing_family_mechanism_split.py
  log:
    /home/huoju/leask/logs/ii42_qa_missing_family_mechanism_smoke_gpu0_v1.log
  run_root:
    /home/huoju/leask/runs/ii42-qa-missing-family-mechanism-smoke-v1
  completed:
    2026-06-25T01:51:19+00:00
  marker:
    /home/huoju/leask/runs/ii42-qa-missing-family-mechanism-smoke-v1/MECHANISM_SMOKE_DO_NOT_DELETE.md
  init_checkpoint:
    /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
  trained_checkpoint:
    /home/huoju/leask/runs/ii42-qa-missing-family-mechanism-smoke-v1/train_simple_c6_continuation/bm25sae_stageb_best.pt
  train:
    rows=336
    steps=500
    lr=2e-6
    candidate_k=100
    qk/dk=96/96
    objective=final BM25+SAE multi-positive CE
    selection=internal dev candidate surface
  internal split:
    trec-covid train/dev/test=30/10/10
    scidocs train/dev/test=153/51/52
    cqadupstack train/dev/test=153/51/52
    total train/dev/test=336/112/114

mechanism smoke test deltas, trained best vs simple_c6 baseline:
  query-weighted over internal test:
    sae:
      ndcg@10 0.355871 -> 0.359765  delta=+0.003893
      recall@20 0.427899 -> 0.421759 delta=-0.006140
      recall@100 0.550439 -> 0.548199 delta=-0.002240
      map@100 0.250060 -> 0.250806 delta=+0.000746
      mrr@20 0.444631 -> 0.445547 delta=+0.000916
    bm25_sae_score_fusion:
      ndcg@10 0.350271 -> 0.353365 delta=+0.003095
      recall@20 0.423669 -> 0.423669 delta=+0.000000
      recall@100 0.569171 -> 0.569086 delta=-0.000086
      map@100 0.250007 -> 0.250763 delta=+0.000756
      mrr@20 0.453192 -> 0.454045 delta=+0.000853
    bm25_sae_rrf:
      ndcg@10 0.355398 -> 0.355023 delta=-0.000376
      recall@20 0.380996 -> 0.389768 delta=+0.008772
      recall@100 0.562043 -> 0.562057 delta=+0.000015

  by dataset, bm25_sae_score_fusion:
    trec-covid:
      ndcg@10 +0.000393
      recall@20 +0.000000
      recall@100 -0.000977
      map@100 -0.000679
      mrr@20 +0.000000
    scidocs:
      ndcg@10 +0.000298
      recall@20 +0.000000
      recall@100 +0.000000
      map@100 +0.000305
      mrr@20 +0.000357
    cqadupstack:
      ndcg@10 +0.006410
      recall@20 +0.000000
      recall@100 +0.000000
      map@100 +0.001483
      mrr@20 +0.001514

mechanism smoke read:
  The probe is positive but small. Missing-family supervised rows can move
  top-rank metrics, especially cqadupstack, without damaging BM25+SAE recall.
  It does not show broad recall@100 improvement and it still does not beat
  dense/BM25+dense. This is enough to justify building a real non-test training
  set for formal validation, but not enough to promote the test-qrels split
  checkpoint or claim official BEIR improvement.

mechanism no-harm check, 2026-06-25:
  purpose:
    Confirm whether the mechanism-smoke checkpoint damages existing Qa
    candidate surfaces outside the three internal split datasets.
  baseline:
    /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
  mechanism checkpoint:
    /home/huoju/leask/runs/ii42-qa-missing-family-mechanism-smoke-v1/train_simple_c6_continuation/bm25sae_stageb_best.pt
  output:
    /home/huoju/leask/runs/ii42-qa-missing-family-mechanism-noharm-v1
  log:
    /home/huoju/leask/logs/ii42_qa_missing_family_noharm_candidate_eval.log
  qa_dev_candidate, mechanism - simple_c6:
    sae_model:
      mrr@10 +0.003143
      mrr@20 +0.003127
      hit@10 +0.002981
      hit@20 +0.003134
    bm25_sae_model:
      mrr@10 +0.001355
      mrr@20 +0.002280
      hit@10 -0.013531
      hit@20 +0.000688
  qa_heldout_candidate, mechanism - simple_c6:
    sae_model:
      mrr@10 -0.014348
      mrr@20 -0.014669
      hit@10 +0.002633
      hit@20 -0.001516
    bm25_sae_model:
      mrr@10 -0.004225
      mrr@20 -0.003988
      hit@10 -0.003751
      hit@20 -0.000239
  largest heldout family regressions:
    sae_model mrr@20:
      web_search_weak:trec-dl-2020-passage -0.045952
      scientific_biomedical_technical:trec-covid -0.040278
      web_search_weak:msmarco -0.018717
    bm25_sae_model mrr@20:
      scientific_biomedical_technical:nfcorpus -0.089822
      argument_failure:nfcorpus -0.063033
      web_search_weak:trec-dl-2020-passage -0.029051
  no-harm read:
    No-harm gate fails. The internal mechanism smoke is positive, but it
    overfits or shifts ranking in a way that hurts qa_heldout, especially
    MRR on SAE-only and BM25+SAE candidate surfaces. Do not promote this
    checkpoint or use this split recipe as training evidence. The next useful
    step remains leakage-safe data construction plus a dev/heldout-safe
    selection repair, not longer training on the same test-qrels split.

mix-replay continuation smoke, 2026-06-25:
  purpose:
    Test whether adding stratified replay from qa_train_root_v2 can prevent
    missing-family continuation from damaging existing Qa dev/heldout surfaces.
  scripts:
    scripts/research_sae_qa_mix_replay_candidate_roots.py
    scripts/run_qa_missing_family_mix_replay_smoke_gpu0_remote.sh
  run:
    session=ii42_qa_missing_family_mix_replay_smoke_gpu0_v1
    log=/home/huoju/leask/logs/ii42_qa_missing_family_mix_replay_smoke_gpu0_v1.log
    output=/home/huoju/leask/runs/ii42-qa-missing-family-mix-replay-smoke-v1
    summary=/home/huoju/leask/runs/ii42-qa-missing-family-mix-replay-smoke-v1/mix_replay_candidate_summary.json
    completed=2026-06-25T03:30:02Z
  setup:
    init=simple_c6 saved-best
    steps=500
    lr=2e-6
    qk/dk=96/96
    candidate_k=100 for mixed missing-family roots
    qa_candidate_k=160 for qa_dev/qa_heldout no-harm eval
    objective=final BM25+SAE multi-positive CE, frozen fusion scales
    ratios:
      r1_9 = 1 new : 9 replay
      r1_4 = 1 new : 4 replay
      r1_2 = 1 new : 2 replay
      r1_1 = 1 new : 1 replay
  candidate no-harm deltas, checkpoint - simple_c6:
    r1_9:
      qa_dev mrr@20:
        sae_model +0.003428
        bm25_sae_model +0.002476
      qa_heldout mrr@20:
        sae_model -0.015463
        bm25_sae_model -0.003902
      missing_dev mrr@20:
        sae_model -0.011617
        bm25_sae_model -0.000336
    r1_4:
      qa_dev mrr@20:
        sae_model +0.003954
        bm25_sae_model +0.002820
      qa_heldout mrr@20:
        sae_model -0.015433
        bm25_sae_model -0.003587
      missing_dev mrr@20:
        sae_model -0.007178
        bm25_sae_model -0.000336
    r1_2:
      qa_dev mrr@20:
        sae_model +0.004118
        bm25_sae_model +0.002120
      qa_heldout mrr@20:
        sae_model -0.015675
        bm25_sae_model -0.003306
      missing_dev mrr@20:
        sae_model -0.011151
        bm25_sae_model -0.000198
    r1_1:
      qa_dev mrr@20:
        sae_model +0.004350
        bm25_sae_model +0.002571
      qa_heldout mrr@20:
        sae_model -0.015324
        bm25_sae_model -0.002689
      missing_dev mrr@20:
        sae_model -0.005120
        bm25_sae_model +0.000706
  heldout hit@20 deltas:
    r1_9:
      sae_model -0.001915
      bm25_sae_model -0.000399
    r1_4:
      sae_model -0.002075
      bm25_sae_model -0.000479
    r1_2:
      sae_model -0.001756
      bm25_sae_model -0.000399
    r1_1:
      sae_model -0.001676
      bm25_sae_model -0.000479
  target internal-test full-corpus deltas:
    Full-corpus target deltas are mixed and small. r1_2 improves
    cqadupstack bm25_sae_score_fusion ndcg@10 by +0.006410 and mrr@20 by
    +0.001395, but qa_heldout still regresses. r1_1 improves missing_dev
    fusion mrr@20 slightly, but hurts cqadupstack target mrr@20 on fusion
    by -0.007780.
  mix-replay read:
    Simple stratified replay does not solve the no-harm problem. All four
    ratios show the same pattern: qa_dev candidate MRR improves slightly, but
    qa_heldout MRR and hit@20 regress, while missing_dev does not reliably
    improve. Do not promote these checkpoints. The next useful branch is not
    more ratio sweeping of the same CE recipe; it should change either the
    data source to leakage-safe non-test rows, the objective/selection metric,
    or both.

replay-only continuation control, 2026-06-25:
  purpose:
    Separate two hypotheses for the surprising mix-replay failure:
      H1: the continuation recipe / checkpoint selection itself damages
          qa_heldout even when trained only on old QA replay rows;
      H2: the added missing-family rows push a conflicting update direction
          that replay cannot neutralize.
  local scripts:
    scripts/research_sae_qa_replay_only_candidate_roots.py
    scripts/run_qa_replay_only_control_smoke_gpu0_remote.sh
  remote command:
    bash scripts/run_qa_replay_only_control_smoke_gpu0_remote.sh
  remote run:
    session=ii42_qa_replay_only_control_smoke_gpu0_v1
    pid=94224
    log=/home/huoju/leask/logs/ii42_qa_replay_only_control_smoke_gpu0_v1.log
    output=/home/huoju/leask/runs/ii42-qa-replay-only-control-smoke-v1
  setup:
    init=simple_c6 saved-best
    objective/fusion/selection=same as mix-replay smoke
    steps=500
    lr=2e-6
    qk/dk=96/96
    candidate_k=100 for replay/missing-dev roots
    qa_candidate_k=160 for qa_dev/qa_heldout no-harm eval
    control rows match previous mix total row counts:
      old3360=train 3360/dev 1120
      old1680=train 1680/dev 560
      old1008=train 1008/dev 336
      old672=train 672/dev 224
  gate read:
    If replay-only also produces qa_heldout MRR/hit regressions close to
    mix-replay, the main defect is continuation objective/selection or
    sampled-replay mismatch, not the new missing-family rows alone.
    If replay-only is no-harm while mix-replay harms heldout, the new
    missing-family rows are carrying the conflict and the next branch should
    change missing-family data source/split before objective work.
  result:
    Replay-only also fails no-harm. All four controls improve qa_dev MRR@20
    slightly but regress qa_heldout MRR@20, with a magnitude close to
    mix-replay and no clear monotonic dependence on replay sample size.
    Therefore the immediate blocker is not the added missing-family rows by
    themselves; it is the current 500-step simple_c6 continuation recipe and
    dev-only selection surface.
  delta table, all vs simple_c6 baseline:
    label    train/dev   qa_dev_mrr20           qa_heldout_mrr20       missing_dev_mrr20      replay_dev_mrr20
    old3360  3360/1120   SAE +0.003151, F +0.002432   SAE -0.014880, F -0.003662   SAE -0.010155, F -0.000336   SAE +0.007595, F +0.003532
    old1680  1680/560    SAE +0.003418, F +0.002588   SAE -0.016492, F -0.003138   SAE -0.012661, F -0.000472   SAE +0.012715, F +0.008369
    old1008  1008/336    SAE +0.004586, F +0.002159   SAE -0.015963, F -0.004012   SAE -0.003800, F -0.000336   SAE +0.011702, F +0.004175
    old672   672/224     SAE +0.003811, F +0.002091   SAE -0.014870, F -0.003075   SAE -0.002610, F -0.000336   SAE +0.009853, F +0.008375
  qa_heldout hit@20 deltas:
    old3360: SAE -0.001835, F -0.000319
    old1680: SAE -0.001756, F -0.000559
    old1008: SAE -0.001995, F -0.000559
    old672:  SAE -0.001995, F -0.000479
  decision:
    Do not promote mix-replay or replay-only continuation checkpoints. Do not
    continue sweeping replay ratios under the same CE/selection recipe. Next
    useful experiment should change the objective/selection gate before adding
    more missing-family training, e.g. add heldout-proxy no-harm selection,
    choose by combined qa_dev + qa_heldout guardrail, or test much shorter /
    lower-LR adapter-style updates.

anchored no-harm smoke, 2026-06-25:
  plan:
    docs/research-reports/qa-next-noharm-experiment-plan.zh.md
  script:
    scripts/run_qa_anchored_noharm_smoke_gpu0_remote.sh
  runs:
    v1:
      output=/home/huoju/leask/runs/ii42-qa-anchored-noharm-smoke-v1
      log=/home/huoju/leask/logs/ii42_qa_anchored_noharm_smoke_gpu0_v1.log
      variants=tkl02
    v2:
      output=/home/huoju/leask/runs/ii42-qa-anchored-noharm-smoke-v2
      log=/home/huoju/leask/logs/ii42_qa_anchored_noharm_smoke_gpu0_v2.log
      variants=tkl05 tpos02_rank005
  result:
    All anchored variants fail Promotion Gate v2. Teacher KL 0.2/0.5 and
    teacher-positive+teacher-rank constraints do not change the core pattern:
    qa_dev/mix_dev improve slightly, qa_heldout regresses, and missing_dev
    does not improve.
  best observed heldout:
    tpos02_rank005/step250:
      qa_heldout sae_model MRR@20 delta=-0.012573
      qa_heldout bm25_sae_model MRR@20 delta=-0.003683
      missing_dev bm25_sae_model MRR@20 delta=-0.000495
  decision:
    Do not continue sweeping teacher-anchor weights on the same r1_1
    diagnostic test-qrels mix root. Next useful branch is P2 leakage-safe
    missing-family data construction, or explicit old-surface ranking
    constraints on a separate preservation root rather than teacher
    regularization on the same mixed candidate rows.

P2 leakage-safe missing-family build, 2026-06-25:
  source finding:
    Local BEIR source currently has only test qrels for the target
    missing-family corpora trec-covid/scidocs/cqadupstack/nq/climate-fever.
    Therefore P2 must not split those test qrels into train/dev again. Test
    qrels remain eval-only.
  training signal:
    Use materializer-generated synthetic query -> source_doc pseudo-qrels as
    the first leakage-safe train/dev signal. If future source roots contain
    official train/dev qrels, include them only via explicit
    include_official_train_dev=1.
  scripts:
    safe_split_preparer=scripts/research_sae_qa_prepare_leakage_safe_missing_family_splits.py
    wait_build_wrapper=scripts/run_qa_p2_leakage_safe_missing_family_build_gpu0_remote.sh
  watcher:
    session=ii42_qa_p2_leakage_safe_missing_family_build_gpu0_v1
    pane_pid=130284
    started=2026-06-25T05:46:28+00:00
    command=WAIT_FOR_MATERIALIZATION=1 WAIT_POLL_SECONDS=600 WAIT_TIMEOUT_SECONDS=172800 bash scripts/run_qa_p2_leakage_safe_missing_family_build_gpu0_remote.sh
    log=/home/huoju/leask/logs/ii42_qa_p2_leakage_safe_missing_family_build_gpu0_v1.log
    output=/home/huoju/leask/runs/ii42-qa-p2-leakage-safe-missing-family-build-v1
    status=waiting for nq/climate-fever queries.jsonl and .materialized_done
    gpu_policy=does not use GPU while waiting; later build/eval uses GPU0 only
  build outputs after materialization:
    safe_source=/home/huoju/leask/runs/ii42-qa-p2-leakage-safe-missing-family-build-v1/safe_source
    combined_train=/home/huoju/leask/runs/ii42-qa-p2-leakage-safe-missing-family-build-v1/combined/data/qa_train_root_p2safe
    combined_dev=/home/huoju/leask/runs/ii42-qa-p2-leakage-safe-missing-family-build-v1/combined/data/qa_dev_proxy_p2safe
    mix_r1_1_train=/home/huoju/leask/runs/ii42-qa-p2-leakage-safe-missing-family-build-v1/data/r1_1/train
    mix_r1_1_dev=/home/huoju/leask/runs/ii42-qa-p2-leakage-safe-missing-family-build-v1/data/r1_1/dev
  next after build:
    Start anchored smoke explicitly with TRAIN_ROOT/DEV_ROOT/MISSING_DEV_ROOT
    pointed at the P2 safe build outputs. Do not start from-zero Qa1 v2 until
    P2 smoke passes Promotion Gate v2.

P2a quick3 mechanism smoke, 2026-06-25:
  rationale:
    climate-fever materialization is still incomplete, and nq full-corpus eval
    is expensive enough to block a quick mechanism check. Run a smaller
    leakage-safe smoke first on already-complete target families.
  climate-fever pause point:
    documents_jsonl_rows=2883659 / 5416593
    queries_jsonl_rows=0
    materialized_done=false
    resume_command=DATASETS='climate-fever' SESSION=ii42_qa_beir_pplx_materialize_missing_families_gpu0_v1 bash scripts/run_qa_beir_pplx_materialize_missing_gpu0_remote.sh
  materialization resume optimization:
    scripts/research_sae_m130_st_embed_jsonl.py adds --resume-prefix-lines.
    scripts/run_qa_beir_pplx_materialize_missing_gpu0_remote.sh defaults
      RESUME_PREFIX_LINES=1.
    reason=avoid JSON-parsing existing embedding rows during resume; for this
      deterministic materializer output rows are an input prefix, so line-count
      prefix resume can append from input line existing_lines+1.
    observed_restart=resume_prefix_lines existing_lines 2883659, then GPU0
      encode resumed.
  initial quick4 attempt:
    datasets=trec-covid scidocs cqadupstack nq
    run_root=/home/huoju/leask/runs/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1
    session=ii42_qa_p2a_quick_leakage_safe_missing_family_build_gpu0_v1
    max_train_queries_per_dataset=64
    max_dev_queries_per_dataset=16
    status=stopped during nq/train eval
    reason=nq split has 2681468 documents; eval stayed in reading document rows
      with high RAM use and no GPU work, so it was not suitable for quick
      mechanism smoke. No checkpoint or completed candidate root was deleted.
  finalized quick3 build:
    datasets=trec-covid scidocs cqadupstack
    finalize_session=ii42_qa_p2a_quick3_finalize_gpu0_v1
    summary=/home/huoju/leask/runs/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/p2_build_summary.json
    safe_train_rows=192
    safe_dev_rows=48
    mix_r1_1_train_rows=384
    mix_r1_1_dev_rows=96
    test_qrels_used_for_training=false
    train_dev_query_overlap_count=0
    per_family_candidate_rows:
      trec-covid train/dev=64/16 all bm25_sae_hit
      scidocs train/dev=64/16 all bm25_sae_hit
      cqadupstack train/dev=64/16 all bm25_sae_hit
  smoke:
    session=ii42_qa_p2a_quick3_anchored_noharm_smoke_gpu0_v1
    log=/home/huoju/leask/logs/ii42_qa_p2a_quick3_anchored_noharm_smoke_gpu0_v1.log
    output=/home/huoju/leask/runs/ii42-qa-p2a-quick3-anchored-noharm-smoke-v1
    variant=tpos02_rank005:0.0:0.05:0.20:0.0:0.0:2.0e-6:250
    summary=/home/huoju/leask/runs/ii42-qa-p2a-quick3-anchored-noharm-smoke-v1/anchored_noharm_summary.json
  result, deltas vs simple_c6:
    best_or_step100:
      qa_dev SAE MRR@20 +0.003386, F MRR@20 +0.002689
      qa_heldout SAE MRR@20 -0.014453, F MRR@20 -0.003527
      missing_dev SAE MRR@20 +0.015625, F MRR@20 +0.020238
      mix_dev SAE MRR@20 +0.017955, F MRR@20 +0.014947
      gate=fail, target_gate=true, hard_gate=false
    step250:
      qa_dev SAE MRR@20 +0.004621, F MRR@20 +0.002952
      qa_heldout SAE MRR@20 -0.015930, F MRR@20 -0.003103
      missing_dev SAE MRR@20 +0.015625, F MRR@20 +0.020139
      mix_dev SAE MRR@20 +0.017955, F MRR@20 +0.014896
      gate=fail, target_gate=true, hard_gate=false
  decision:
    Do not promote P2a quick3. The result repeats the same failure mode:
    leakage-safe synthetic target rows improve missing_dev/mix_dev, but
    continuation still damages qa_heldout. This keeps P2a diagnostic-only.
  interpretation:
    quick3 is diagnostic-only. It can test whether the anchored no-harm recipe
    still damages qa_heldout on leakage-safe synthetic rows, but it does not
    prove the full missing-family target effect for nq/climate-fever.

execution constraints:
  Run source restore first, then run PPLX materialization on remote GPU0 only.
  Do not start the next training branch until source manifest, per-dataset
  source markers, materialization summary, and per-dataset training-data
  markers are present.
```

Implications：

```text
1. Do not train on current qa_heldout_fullcorpus_proxy_v2 rows.
   Those rows are exactly the heldout/final proxy evidence surface.

2. Do not use BEIR test qrels as Qa train rows for missing families.
   Several missing families are BEIR test-only in the available local source,
   and using them for training would invalidate the heldout comparison.

3. TREC-DL is the only clear non-overlap judged source currently visible
   because 2019 and 2020 can be separated. However, the previous TREC-DL
   explicit-negative and sensitivity reports found little/no useful movement
   with the current CE objective, and the generated roots were cleaned.

4. Therefore the immediate conclusion is:
   family-reweight v1 is not sufficient;
   three missing-family corpora now have PPLX embeddings and can support
   retrieval diagnosis/eval smoke;
   direct missing-family training rows are still not available as a clean,
   non-leaking train root because BEIR test qrels must stay eval-only;
   the next productive branch should either define a leakage-safe train split
   from restored sources or repair selection/objective before another
   same-objective data overlay.
```

Next allowed branch after this audit：

```text
Primary:
  finish targeted missing-family materialization for nq and climate-fever
  unless a smaller eval is explicitly prioritized. The three completed corpora
  already allow small retrieval diagnostics; they are not enough to declare
  a new training distribution.

  Then define a leakage-safe missing-family training candidate:
    use training/dev qrels where available;
    keep BEIR test qrels eval-only;
    avoid reusing qa_heldout_fullcorpus_proxy_v2 rows as train evidence;
    document per-family train/eval split before launching Qa training.

  In parallel, keep selection-metric repair for Qa1 Stage-A:
    persist dev-MRR best checkpoint explicitly,
    select by heldout-safe proxy only after dev-MRR screen,
    penalize high-DF/posting-cost regressions in selection,
    compare saved-best vs dev-MRR peak with identical max_steps schedule.

Secondary:
  objective repair:
    add first-rank/top20-aware sparse-dot term or hard-negative pairwise term,
    but only after a short smoke proves heldout MRR/top20 can improve without
    high-DF/posting cost explosion.

Blocked until split is defined:
  missing-family direct row generation for trec-covid/cqadupstack/
  climate-fever/scidocs/nq as training data.

Allowed but low priority:
  regenerate TREC-DL explicit-negative roots if we need to reproduce previous
  no-movement evidence; do not use as main Qa improvement path without a new
  objective.
```

Selection persistence repair：

```text
code:
  scripts/research_sae_m130_bm25sae_stage_a_pretrain.py

change:
  Keep the legacy best checkpoint behavior unchanged:
    bm25sae_stagea_best.pt
    selection = neighbor_overlap - loss - 0.1 * fanout + candidate_mrr@10

  Additionally persist explicit candidate-eval best checkpoints when candidate
  eval is enabled:
    bm25sae_stagea_best_candidate_mrr20.pt
    bm25sae_stagea_best_candidate_mrr10.pt
    bm25sae_stagea_best_candidate_hit10.pt
    bm25sae_stagea_best_candidate_hit20.pt

  Summary/checkpoint payload now records:
    best_candidate_scores
    best_candidate_events
    best_candidate_paths

Reason:
  Previous Qa1 runs repeatedly showed that legacy best.pt can select a
  lower-MRR checkpoint. Future experiments must not require a rerun merely to
  materialize the dev-MRR peak.

Validation:
  local py_compile passed.
  remote py_compile passed.
  git diff --check passed.
```

---

## 1. 背景与旧路线教训

### 1.1 项目目标

项目目标是把 1024 维 dense embedding 中可用于检索的语义结构压缩成可倒排索引的 sparse latent atoms，使其在低成本、可解释、可索引的条件下接近或超过既有 strong sparse / BM25+dense / old M310B SAE-only 表现。

旧 Q2 的路线将多条经验合并：

```text
Q2 = simple clean CE
   + H160 clean 数据基础
   + q64/d96 active profile
   + m310-style latent scorer
   + latent-BM25 的 latent-term scoring 解释
   + full-corpus / noharm / cost / stress gate 纪律
```

但 Q2 的主推结果主要来自 M311/fusion 体系，而不是 SAE-only。当前 Q2 应冻结，作为对照组、负证据和 deployment frontier，不再继续 B5 longer continuation、soup、high-DF 正则、pseudo-pair repair、oldpos positive-only repair 或 mined-hard overlay。

### 1.2 旧 Q2 的关键问题

旧路线过早把 SAE atom 解释成 latent term vocabulary，并将 latent-BM25 / BM25 fusion 放进主训练和主评估路径。结果是：

```text
fusion / M311 能动；
SAE-only channel 接近 collapse；
FIQA SAE-only 仍为 0；
SciFact 有 recall 但 top-rank 很弱；
NFCorpus 仍需 noharm / fallback 管理。
```

这意味着不能继续做 Q2 continuation。Qa 应从 0 重启，并把训练目标改回 canonical sparse-coordinate SAE：

```text
q_z = TopKSAE(query_embedding)
d_z = TopKSAE(doc_embedding)
score = sparse_dot(q_z, d_z)
```

---

## 2. 论文迁移结论：OpenAI SAE 给 Qa 的约束

OpenAI 的《Scaling and evaluating sparse autoencoders》给本项目的可迁移结论如下。

### 2.1 TopK 是 SAE 本体路线，不是 latent-BM25 路线

论文中的 TopK SAE 形式是：

```text
z = TopK(W_enc(x - b_pre))
x_hat = W_dec z + b_pre
loss = ||x - x_hat||^2
```

这说明它关注的是 sparse latent basis 的学习与重构，而不是 IR scoring。对本项目的迁移应是：

```text
先验证 SAE dictionary 是否健康；
再验证 query/doc 在 sparse coordinates 上是否对齐；
最后再考虑 latent-BM25 或 BM25/fusion 作为 retrieval-specific compatibility。
```

### 2.2 必须增加 SAE health 指标

Qa1 不能只看 candidate MRR 或 full-corpus R@100。必须监控：

```text
alive / dead latent ratio
query/doc active count
query/doc active overlap
positive atom overlap
positive posting inclusion
first positive rank
normalized reconstruction MSE
dense score recovery correlation
decoder norm / decoder coherence
atom density distribution
DF Gini / top1% live share
progressive active-k curve
atom ablation sparsity
```

### 2.3 必须考虑 AuxK、Multi-active 与 capacity probe

论文强调 dead latents、TopK fixed-k behavior 和 scaling。Qa1 因此要加入：

```text
AuxK / dead latent auxiliary loss
q96/d192 -> q64/d96 active annealing
Multi-active sparse_dot CE
16k baseline + 32k capacity probe
```

---

## 3. Scorer 分层

Qa 必须把 scorer 明确分成四层。

### 3.1 Level 0：SAE 本体健康

不做 q-d ranking，检查 sparse dictionary 是否健康。

```text
reconstruction_MSE
normalized_reconstruction_MSE
dense_score_recovery_corr = corr(q · d, q_hat · d_hat)
alive_latent_ratio
dead_latent_ratio
query_active_count
doc_active_count
query_doc_active_overlap
atom_density_distribution
DF_Gini
top1_percent_live_share
atom_ablation_delta_metrics
```

### 3.2 Level 1：Qa primary scorer

Qa1/Qa2/Qa3 的主 scorer：

```text
score_sparse_dot(q, d) = dot(q_z, d_z)
```

训练 CE 使用固定归一化版本，避免 row scale 不稳定：

```text
score_for_CE = row_zscore(sparse_dot)
# 或 row_minmax(sparse_dot)，二选一，写入 manifest，不能中途切换。
```

建议默认：

```text
row_zscore
```

原因：row_zscore 对 candidate set 内分数 scale 更稳；如果旧代码只支持 row_minmax，则先使用 row_minmax，但必须在 manifest 中记录。

### 3.3 Level 1.5：decoder-aware reconstruction dot

新增 diagnostic scorer：

```text
q_hat = W_dec q_z
d_hat = W_dec d_z
score_recon_dot = dot(q_hat, d_hat)
```

用途：

```text
sparse_dot 好、recon_dot 差：coordinate overlap 有，但 decoder geometry 弱。
recon_dot 好、sparse_dot 差：latent basis 存在 correlated atoms，简单 coordinate dot 不够。
两者都差：Stage-A representation 未学好。
```

此 scorer 先离线 eval；只有证明明显有效后，再考虑进入训练。

### 3.4 Level 2：latent-BM25 / m310-compatible scorer

降级为 secondary：

```text
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
```

用途：

```text
M310B-compatible final comparison
secondary eval
compatibility ablation
Qa4 final table
```

禁止用于：

```text
Qa1 primary training
Qa2 primary CE
early checkpoint promotion
```

### 3.5 Level 3：fusion / deployment scorer

只用于 Qa4 final compatibility：

```text
BM25 + sparse_dot fusion
BM25 + latent_bm25 fusion
M311 fusion
official sparse
TREC
stress
runtime/cost
```

---

## 4. Qa0：基础设施、数据重做、eval manifest

Qa0 不训练。Qa0 的目标是消除 Q2 中 train/eval scorer 混淆、unsafe data root、qrels leakage、candidate gate overfit 等问题。

### 4.1 冻结 baseline

冻结：

```text
old M310B SAE-only reference
old Q1 / Q1-DATA references
old Q2 A1-anneal best
old Q2 B5 step1500
old Q2 B2 step6000
old Q2 B5 step2500
```

Q2 checkpoint roles：

```yaml
q2_stageb_current:
  role: M311-main quality profile
  checkpoint: /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt

q2_stageb_safe:
  role: strict fallback / lower-concentration / safe-cost
  checkpoint: /home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt

q2_stageb_official_diag:
  role: official / TREC / oldpos diagnostic
  checkpoint: /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt
```

冻结配置：

```text
embedding model
corpus snapshot
doc bank snapshot
scorer config
active_k config
DF / IDF snapshot
doc length snapshot
M311 result pack
official sparse result pack
TREC result pack
oldpos result pack
B10-B12 high-DF audit pack
B16 plumbing smoke pack
```

### 4.2 必须补代码：strict semantic primary loss

当前 Stage-B 代码存在风险：即使设置 `--sae-score-mode`，主 CE 仍可能走：

```text
final_scores = final_bm25_sae_scores(sae_scores, bm25_scores, ...)
loss = CE(final_scores)
```

Qa 必须新增或确认：

```text
--primary-loss-score final|semantic
```

Qa 默认：

```text
--primary-loss-score semantic
--sae-score-mode sparse_dot
```

语义：

```text
semantic:
  loss_single / loss_multi / row_pairwise 使用 sae_scores

final:
  使用 final_bm25_sae_scores，保留旧 Q2 行为，仅作 ablation
```

Qa 禁止：

```text
Qa1/Qa2 primary CE 使用 BM25 + SAE fusion
Qa1/Qa2 checkpoint selection 使用 candidate fusion metric
```

### 4.3 必须补 eval：sparse-dot cached gate

Qa0 需要固定四套 eval：

```text
primary:
  sparse_dot cached-gate

diagnostic:
  reconstruction_dot cached-gate / offline eval

secondary:
  latent_bm25 binary/raw/l0/b0
  m310_latent_plus_sparse_dot

deployment:
  BM25 + SAE fusion
```

每套至少覆盖：

```text
scifact
nfcorpus
fiqa
q64/d96
q96/d192 probe
```

指标：

```text
R@100
MRR@20
NDCG@10
MAP@100
first_positive_top20
first_positive_top100
positive_atom_overlap
positive_posting_inclusion@100
positive_posting_inclusion@1000
postings_touched
candidate_docs_opened_proxy
```

### 4.4 数据 root 物理隔离

Qa 数据必须拆成：

```text
qa_train_root
qa_pair_root
qa_diagnostic_root
qa_eval_root
```

#### qa_train_root

只放可以进入 CE denominator 的 rows。

允许：

```text
H160 clean rebuilt safe rows
official train/dev qrels
query-disjoint qrels-derived rows
FIQA coverage safe rows
SciFact qrels-backed rows
NFCorpus qrels-backed rows
graded high-relevance positives
```

禁止：

```text
unjudged blocker
LLM pseudo negative
oldpos diagnostic-only row
M310B high-rank unjudged candidate
candidate_k=2 pseudo-pair placeholder
old-only CE denominator
```

#### qa_pair_root

只放 explicit safe pair。

```text
positive:
  qrel positive
  graded high relevance

negative:
  judged nonrelevant
  graded lower relevance
  adjudicated hard negative
```

如果没有 safe negative：

```text
pair_root = empty
pair_loss = 0
```

#### qa_diagnostic_root

只用于 audit / eval，不进 CE，不进 pair loss。

```text
oldpos gap
M310B coverage candidates
Q2 sparse-dot false positives
Q2 sparse-dot misses
unjudged blockers
LLM pseudo candidates
high-DF suspicious rows
entity-confusion stress
broad-topic stress
CN-T0 stress
```

#### qa_eval_root

```text
qa_dev_proxy_v1:
  query-disjoint
  domain-balanced
  可用于 recipe selection

qa_heldout_fullcorpus_proxy_v1:
  query-disjoint
  domain-balanced
  用于 gate reporting，不用于反复调参

qa_final_cached_gate_v1:
  只在 recipe / hyperparam / checkpoint selection 冻结后运行
```

### 4.5 qrels leakage 规则

硬规则：

```text
train:
  official train/dev qrels where available
  query-disjoint qrels-derived rows
  adjudicated pairs from non-final benchmark queries

dev:
  query-disjoint, domain-balanced, 可用于 recipe selection

heldout:
  query-disjoint, domain-balanced, 用于 gate reporting

final:
  old M310B comparable cached-gate
  仅在所有训练与选择策略冻结后运行
```

如果某个 BEIR 数据集只有 test qrels：

```text
test qrels 只能 final/audit
不能进入 train CE
不能进入 pair root
不能参与 hyperparam selection
```

### 4.6 Qa0 输出物

```text
qa0_frozen_baseline_manifest_v1.yaml
qa0_eval_manifest_v1.yaml
qa0_scorer_manifest_v1.yaml
qa0_active_profile_manifest_v1.yaml
qa0_data_split_manifest_v1.yaml
qa0_train_root_manifest_v1.yaml
qa0_pair_root_manifest_v1.yaml
qa0_diagnostic_root_manifest_v1.yaml
qa0_dev_proxy_manifest_v1.yaml
qa0_heldout_proxy_manifest_v1.yaml
qa0_final_cached_gate_manifest_v1.yaml
qa0_sparse_dot_autopsy_v1.tsv
```

### 4.7 Qa0 gate

```text
G0.1 old M310B baseline 可复现
G0.2 Q2 B5/B2/B5-2500 baseline 可复现
G0.3 sparse_dot / latent_bm25 / m310_plus_sparse eval launcher 可复现
G0.4 --primary-loss-score semantic 已实现并单测通过
G0.5 train/pair/diagnostic/eval roots 物理隔离
G0.6 train_root final_test_overlap_count = 0
G0.7 diagnostic_only_count in train_root = 0
G0.8 pair_loss 默认关闭，直到 safe_pair_root 审计通过
```

---

## 5. Qa0.5：Q2 sparse-dot autopsy

虽然 Qa 从 0 训练，但必须先对 Q2 做 sparse-dot autopsy，用于确定 Qa1 的重点。

输入：

```text
B5 step1500
B2 step6000
B5 step2500
old M310B reference, if available
```

active profiles：

```text
q32/d48
q64/d96
q96/d192
q128/d256
```

scorers：

```text
sparse_dot
reconstruction_dot
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
```

输出字段：

```text
query_active_count
doc_active_count
alive_latent_ratio
dead_latent_ratio
qrel_positive_atom_overlap
positive_overlap_zero_rate
positive_posting_inclusion@100
positive_posting_inclusion@1000
first_positive_rank
first_positive_top20
first_positive_top100
sparse_dot_score_positive_rank
latent_bm25_score_positive_rank
recon_dot_score_positive_rank
top_atom_DF
DF_Gini
top1_percent_live_share
postings_touched
candidate_docs_opened_proxy
```

判读：

```text
Case A: q64/q96/q128 都没有 FIQA positive overlap
  -> Qa1 必须优先 representation recovery、AuxK、Multi-active、32k capacity。

Case B: q96/q128 有 overlap，q64 没有
  -> fixed active budget 是主要问题；Qa1 Multi-active 是主线。

Case C: sparse_dot 有 overlap 但 top-rank 差
  -> Qa2 sparse-dot CE 可以解决 ranking。

Case D: reconstruction_dot 好、sparse_dot 差
  -> decoder geometry / latent correlation 是问题。

Case E: latent_bm25 好、sparse_dot 差
  -> 旧路线只是 latent-term scorer effect，不是 canonical SAE 成功。
```

---

## 6. Qa1：from-zero sparse-dot Stage-A

Qa1 目标不是冲分，而是从 0 训练健康的 shared sparse dictionary。

执行更新（2026-06-24）：上一轮 Qa1-A0/A1/A2 只使用 BEIR
`fiqa/nfcorpus/scifact` 小 root，定位为 smoke / plumbing / 机制诊断，不作为
Qa1-3 的硬 gate 结论。正式 Qa1 representation learning 必须切换到
Q1-Data / H160 clean safe 大数据 root。BEIR root 继续保留为 quick smoke 和
dev proxy，不再单独用于判断 Qa1 是否可以进入 Qa2。

### 6.1 Qa1 模型配置

```yaml
embedding_model: perplexity-ai/pplx-embed-v1-0.6B
d_model: 1024
n_features_primary: 16384
n_features_capacity_probe: 32768
query_doc_dictionary: shared
activation: TopK positive activation
latent_nonnegative: true
```

active：

```text
representation primary:
  q96/d192

wide probe:
  q128/d256

compression / deployment probe:
  q64/d96

progressive probes:
  q32/d48
  q64/d96
  q96/d192
  q128/d256
```

### 6.2 Qa1 primary scorer

```text
score_A_primary = sparse_dot(q_z, d_z)
score_for_CE = row_zscore(score_A_primary)
```

如果当前实现只支持 row_minmax：

```text
score_for_CE = row_minmax(score_A_primary)
```

但必须写入 manifest。

### 6.3 Qa1 diagnostic scorer

```text
score_recon_dot = dot(W_dec q_z, W_dec d_z)
score_latent_bm25 = latent_bm25(q_z, d_z)
score_m310_plus = m310_latent_plus_sparse_dot(q_z, d_z)
```

diagnostic scorer 不进入 Qa1 primary CE。

### 6.4 Qa1 loss 组

#### Qa1-A0：pure SAE health baseline

目的：学习健康 dictionary，不直接 promotion。

```text
L = 1.00 * reconstruction_MSE
  + gamma * AuxK_dead_latent_loss
```

sweep：

```text
gamma = 1/64, 1/32
k_aux = 512
```

#### Qa1-A1：sparse-dot retrieval SAE 主线

```text
L = 1.00 * CE(row_norm(sparse_dot))
  + beta  * reconstruction_MSE
  + gamma * AuxK_dead_latent_loss
```

默认：

```text
active = q96/d192
beta = 0.03
gamma = 1/32
```

sweep：

```text
active = q96/d192 / q128/d256
beta = 0.01 / 0.03 / 0.10
gamma = 0 / 1/64 / 1/32
```

说明：

```text
q64/d96 不再作为 from-zero Qa1 的唯一 primary active budget。
它更接近最终部署/压缩 operating point。
Qa1 早期必须先确认较大 active-k 下 query/doc 正例有 shared atoms、
positive posting inclusion 和 sparse_dot ranking signal，再评估能否压回 q64/d96。
```

#### Qa1-A2：multi-active sparse-dot

```text
L = 1.00  * CE_sparse_dot(q96/d192)
  + 0.125 * CE_sparse_dot(q128/d256)
  + 0.05  * CE_sparse_dot(q64/d96)
  + beta  * reconstruction_MSE
  + gamma * AuxK
```

#### Qa1-A3：decoder-aware retrieval diagnostic

```text
L = 1.00 * CE(row_norm(dot(W_dec q_z, W_dec d_z)))
  + beta  * reconstruction_MSE
  + gamma * AuxK
```

A3 先作为 diagnostic。如果 A3 明显优于 sparse_dot，Qa2 再考虑加 reconstruction_dot scorer。

#### Qa1-A4：32k capacity probe

触发条件：

```text
16k q128/d256 有 coverage，但 q96/d192 weak；
或 16k q96/d192 有 coverage，但 q64/d96 compression weak；
或 dead/dense/overlap 指标显示容量不足。
```

配置：

```text
n_features = 32768
recipe = best(A1, A2)
active = q96/d192 primary, q128/d256 probe, q64/d96 compression probe
```

### 6.5 Qa1 第一轮矩阵

```text
Qa1-A0:
  16k, reconstruction + AuxK on Q1-Data/H160 clean safe root

Qa1-A1:
  16k, sparse_dot CE + reconstruction + AuxK
  primary active = q96/d192
  first real run = 1000 / 1500 steps

Qa1-A1-wide:
  16k, sparse_dot CE + reconstruction + AuxK
  wide active = q128/d256
  first probe = 500 / 1000 steps

Qa1-A2:
  16k, multi-active sparse_dot CE
  primary = q96/d192
  auxiliary wide = q128/d256
  compression = q64/d96

Qa1-A3:
  16k, decoder-dot CE diagnostic
  first run only after A1/A1-wide produce usable sparse_dot or recon_dot signal

steps:
  smoke: 500
  first real run: 1000 / 1500
  second round: 3000

lr:
  1e-4 / 5e-5 / 2e-5
  # 以当前代码实际 scale 校正
```

第二轮只扩 top 2：

```text
steps:
  3000 / 6000 / 9000

capacity:
  16k
  32k if A4 triggered
```

### 6.6 Qa1 health eval

每个 checkpoint 必跑：

```text
alive_latent_ratio
dead_latent_ratio
query_active_count
doc_active_count
query_doc_active_overlap
doc_density_histogram
query_density_histogram
top1_percent_live_share
DF_Gini
domain_entropy_per_atom
normalized_reconstruction_MSE
q_reconstruction_MSE
d_reconstruction_MSE
dense_score_recovery_corr
qrel_positive_atom_overlap
positive_overlap_zero_rate
positive_posting_inclusion@100
positive_posting_inclusion@1000
first_positive_top20
first_positive_top100
progressive_k_curve
high_DF_contribution
atom_ablation_delta_R/MRR/NDCG/MAP
```

### 6.7 Qa1 gate

```text
Gate Qa1-0 basic health:
  active count 接近 configured active budget
  dead latent ratio 不异常
  decoder norm 不漂移
  top1% atom live share 不极端
  DF Gini 不极端恶化

Gate Qa1-1 reconstruction / geometry:
  normalized reconstruction_MSE improves vs random/A0 baseline
  dense_score_recovery_corr improves
  reconstruction_dot 不显著劣于 sparse_dot smoke

Gate Qa1-2 posting coverage:
  FIQA positive atom overlap > 0 on dev proxy
  SciFact positive atom overlap > old Q2 A1
  NFCorpus positive atom overlap not worse than old Q2 A1
  positive_posting_inclusion@1000 improves
  first_positive_top100 improves

Gate Qa1-3 Stage-B readiness:
  q96/d192 sparse_dot candidate smoke improves
  q96/d192 sparse_dot cached-gate smoke方向一致
  q128/d256 gives interpretable coverage gain or confirms capacity bottleneck
  q64/d96 compression does not erase the whole sparse_dot signal
  no single-domain collapse
```

如果 q96/d192 和 q128/d256 都没有 FIQA positive overlap：

```text
不进入 Qa2。
回到 Qa1：beta/gamma sweep、Multi-active、32k capacity、init/decoder audit。
```

---

## 7. Qa2：strict sparse-dot Stage-B

Qa2 对应旧 Q2 Stage-B，但主 scorer 改为 sparse_dot。

### 7.1 Qa2 目标

```text
1. 将 Qa1 sparse dictionary 转成 full-corpus SAE-only retrieval ability。
2. 主 CE 只用 sparse_dot-based sae_scores。
3. BM25/fusion 不进主 CE。
4. latent-BM25 只做 secondary eval。
5. 在 scifact/nfcorpus/fiqa 上脱离 Q2 SAE-only collapse。
```

### 7.2 Qa2 启动条件

```text
Qa0 gate 全过
Qa1-3 pass
qa_train_root_v2 可用
qa_dev_proxy_v2 可用
qa_heldout_fullcorpus_proxy_v2 可用
--primary-loss-score semantic 单测通过
```

### 7.3 Qa2 默认配置

```bash
--primary-loss-score semantic \
--sae-score-mode sparse_dot \
--query-feature-k 96 \
--doc-feature-k 192 \
--selection-score semantic
```

必须保证：

```text
loss_single/loss_multi/row_pairwise 使用 sae_scores
periodic smoke eval 与 cached-gate promotion eval 分开
candidate smoke 不作为 promotion
```

### 7.4 Qa2 data mix

```text
qa2_stageb_train_root_v1:
  50% B0_base_h160_clean_rebuilt
  20% B1_official_train_dev_qrels
  10% B2_fiqa_coverage_safe
  10% B3_scifact_toprank_safe_rows
   5% B4_nfcorpus_noharm
   5% domain-balanced misc safe rows
```

pair：

```text
if qa_pair_root audited:
  enable pair loss
else:
  pair_loss = 0
```

### 7.5 Qa2 loss

默认：

```text
L = 1.00 * CE_multi(row_norm(sparse_dot), qrel positives)
```

可选 safe pair：

```text
L = 1.00 * CE_multi(row_norm(sparse_dot))
  + 0.01~0.05 * NDCG_aware_pair_loss(safe judged/adjudicated pairs)
```

禁止：

```text
latent_bm25 CE as primary
m310_plus_sparse CE as primary
teacher-KL
dense-KL
M310B rank distillation
old-only CE root
oldpos positive-only CE
pseudo-pair training
unjudged blocker negative
learned global fusion scale
```

### 7.6 Qa2 training schedule

#### Qa2-B0：strict sparse-dot smoke

```text
init:
  best Qa1 checkpoint

loss:
  CE(sparse_dot)

active:
  first smoke q96/d192
  q128/d256 only as high-recall/high-cost follow-up if q96/d192 moves

lr:
  5e-7 / 1e-6 / 2e-6

steps:
  250 / 500 / 750
```

第一轮只跑：

```text
q128 saved-best init x lr=1e-6 x 500 steps
save/eval at step250 and step500
train_root=qa_train_root_v2
eval_root=qa_dev_proxy_v2
primary_loss_score=semantic
selection_score=semantic
sae_score_mode=sparse_dot
```

如果不过 Gate Qa2-1，不扩展。

执行记录，2026-06-24：

```text
Qa2-B0 strict sparse-dot smoke:
  output=/home/huoju/leask/runs/ii42-qa2-stageb-b0-strict-sparsedot-q128init-q96d192-lr1e6-b500-v1
  init=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt
  train_root=qa_train_root_v2
  eval_root=qa_dev_proxy_v2
  steps=500
  lr=1e-6
  active=q96/d192
  primary_loss_score=semantic
  selection_score=semantic
  sae_score_mode=sparse_dot
  saved checkpoints:
    step250, step500
  best checkpoint:
    step250 by semantic selection metric

dev proxy candidate eval, all rows:
  BM25 baseline:
    MRR@10=0.738918
    hit@10=0.860714
    hit@20=0.898020

  step250 sparse_dot / sae_model:
    MRR@10=0.820830
    MRR@20=0.822437
    hit@10=0.935632
    hit@20=0.958413
    selection_metric=1.780850
    loss=1.412761

  step500 sparse_dot / sae_model:
    MRR@10=0.820394
    MRR@20=0.821872
    hit@10=0.937543
    hit@20=0.958489
    selection_metric=1.780362
    loss=1.634296

Interpretation:
  B0 is a valid strict sparse-dot smoke and beats BM25 strongly on dev-proxy
  candidate eval, but 500 steps does not improve MRR over step250. It again
  shows the familiar hit@10-for-MRR tradeoff. Do not extend directly to B1
  until B0 best gets heldout posting/full-corpus proxy gate eval.
```

Heldout posting autopsy for B0 best：

```text
output:
  /home/huoju/leask/runs/ii42-qa2-stageb-b0-posting-autopsy-heldout-q96d192-v1/q3_sae_channel_autopsy_v1.tsv

Qa2-B0 best step250, heldout, sparse_dot, q96/d192:
  positive_overlap_mean=16.437121
  positive_overlap_zero_rate=0.005087
  positive_candidate_inclusion_rate=0.998267
  first_positive_top20=0.808459
  first_positive_top100=0.883169
  recall@100_proxy=0.803558
  mrr@20_proxy=0.635470
  postings_touched_mean=22530.049
  candidate_docs_opened_proxy_mean=11572.981
  high_df_contribution_mean=0.003479

Delta vs Qa1 q128 saved-best q96/d192:
  positive_candidate_inclusion_rate=+0.000000
  first_positive_top20=+0.000867
  first_positive_top100=+0.000347
  recall@100_proxy=+0.000347
  mrr@20_proxy=+0.000384
  postings_touched_mean=-3.556

Gate read:
  Qa2-B0 does not damage the sparse-dot posting surface and gives a tiny
  heldout q96/d192 proxy improvement over the Qa1 init. The improvement is
  too small to justify a long B1 run by itself. Before B1, first run
  q128/d256 high-recall B0 smoke, then verify the best candidate on heldout
  posting/full-corpus proxy.
```

q128/d256 high-recall follow-up, 2026-06-24:

```text
Qa2-B0 strict sparse-dot smoke:
  output=/home/huoju/leask/runs/ii42-qa2-stageb-b0-strict-sparsedot-q128init-q128d256-lr1e6-b500-v1
  init=/home/huoju/leask/runs/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt
  train_root=qa_train_root_v2
  eval_root=qa_dev_proxy_v2
  steps=500
  lr=1e-6
  active=q128/d256
  primary_loss_score=semantic
  selection_score=semantic
  sae_score_mode=sparse_dot
  saved checkpoints:
    step250, step500
  best checkpoint:
    step500 by semantic selection metric

dev proxy candidate eval, all rows:
  BM25 baseline:
    MRR@10=0.738918
    MRR@20=0.741433
    hit@10=0.860714
    hit@20=0.898020

  step250 sparse_dot / sae_model:
    MRR@10=0.815665
    MRR@20=0.816982
    hit@10=0.938843
    hit@20=0.957266
    selection_metric=1.774248
    loss=1.361393

  step500 sparse_dot / sae_model:
    MRR@10=0.821316
    MRR@20=0.822680
    hit@10=0.938919
    hit@20=0.958107
    selection_metric=1.780788
    loss=1.448911

Delta vs q96/d192 B0 best:
  MRR@20=+0.000244
  hit@10=+0.003287
  hit@20=-0.000306

Gate read:
  q128/d256 step500 is the best dev-candidate point so far, but the margin
  over q96/d192 is very small and hit@20 regresses slightly. Do not promote
  to B1 from this alone. Next gate is q128/d256 heldout posting autopsy on
  the step500/best checkpoint, compared against Qa1 q128 saved-best q128/d256.
```

q128/d256 heldout posting autopsy, 2026-06-24:

```text
Correct QA heldout output:
  /home/huoju/leask/runs/ii42-qa2-stageb-b0-posting-autopsy-qaheldout-q128d256-v1/q3_sae_channel_autopsy_v1.tsv

Correct QA heldout corpus:
  CORPUS_BASE=/home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data
  DATASETS=qa_heldout_fullcorpus_proxy_v2

Qa2-B0 q128/d256 best step500, heldout, sparse_dot:
  positive_overlap_mean=24.148377
  positive_overlap_zero_rate=0.000974
  positive_candidate_inclusion_rate=0.999480
  first_positive_top20=0.833940
  first_positive_top100=0.903969
  recall@100_proxy=0.823633
  mrr@20_proxy=0.662818
  postings_touched_mean=39210.665
  candidate_docs_opened_proxy_mean=14264.817
  high_df_contribution_mean=0.008893

Delta vs Qa1 q128 saved-best q128/d256:
  positive_overlap_mean=-0.013095
  positive_candidate_inclusion_rate=+0.000000
  first_positive_top20=-0.000867
  first_positive_top100=+0.000520
  recall@100_proxy=+0.000607
  mrr@20_proxy=-0.000640
  postings_touched_mean=-12.622
  candidate_docs_opened_proxy_mean=-1.099
  high_df_contribution_mean=-0.000047

Gate read:
  q128/d256 is not a promotion signal. It slightly improves recall/top100 and
  touches marginally fewer postings, but loses top20/MRR versus the Qa1 init.
  Combined with the tiny dev-candidate margin over q96/d192, this is not
  enough to justify a long B1 run.

Auxiliary note:
  /home/huoju/leask/runs/ii42-qa2-stageb-b0-posting-autopsy-heldout-q128d256-v1
  used the default BEIR datasets scifact/nfcorpus/fiqa, so it is retained only
  as auxiliary diagnostics and must not be compared against QA heldout gates.

q96/d192 low-LR follow-up, 2026-06-24:

Qa2-B0 strict sparse-dot smoke:
  output=/home/huoju/leask/runs/ii42-qa2-stageb-b0-strict-sparsedot-q128init-q96d192-lr5e7-b500-v1
  active=q96/d192
  lr=5e-7
  steps=500
  best checkpoint:
    step500 by semantic selection metric

dev proxy candidate eval, all rows:
  step250 sparse_dot / sae_model:
    MRR@10=0.818631
    MRR@20=0.820217
    hit@10=0.935632
    hit@20=0.958184
    selection_metric=1.778401
    loss=1.456879

  step500 sparse_dot / sae_model:
    MRR@10=0.820861
    MRR@20=0.822338
    hit@10=0.937161
    hit@20=0.958031
    selection_metric=1.780369
    loss=1.677194

Delta vs q96/d192 lr=1e-6 B0 best:
  MRR@20=-0.000099
  hit@10=+0.001529
  hit@20=-0.000382

Gate read:
  low LR does not give a clear improvement. It improves hit@10 but loses
  MRR@20 and hit@20 versus lr=1e-6 best, so no heldout autopsy is needed for
  this checkpoint unless later evidence makes hit@10 the primary target.

q96/d192 high-LR follow-up, 2026-06-24:

Qa2-B0 strict sparse-dot smoke:
  output=/home/huoju/leask/runs/ii42-qa2-stageb-b0-strict-sparsedot-q128init-q96d192-lr2e6-b500-v1
  active=q96/d192
  lr=2e-6
  steps=500
  best checkpoint:
    step250 by semantic selection metric

dev proxy candidate eval, all rows:
  step250 sparse_dot / sae_model:
    MRR@10=0.820703
    MRR@20=0.822352
    hit@10=0.934562
    hit@20=0.958413
    selection_metric=1.780765
    loss=1.359364

  step500 sparse_dot / sae_model:
    MRR@10=0.817863
    MRR@20=0.819570
    hit@10=0.934485
    hit@20=0.958031
    selection_metric=1.777600
    loss=1.490827

Delta vs q96/d192 lr=1e-6 B0 best:
  MRR@20=-0.000085
  hit@10=-0.001070
  hit@20=+0.000000

Gate read:
  high LR also does not improve over lr=1e-6. Step500 regresses, so the
  learning-rate bracket 5e-7 / 1e-6 / 2e-6 points back to the original
  lr=1e-6 step250 as the best q96/d192 B0 candidate.

Qa2-B0 bracket conclusion:
  B0 confirms the strict sparse-dot Stage-B code path works and can beat BM25
  inside dev-proxy candidate eval, but all gains over the Qa1 init are tiny on
  heldout posting/full-corpus proxy. q128/d256 does not promote; q96/d192
  low/high LR do not promote. Stop B0 expansion here and do not run B1 until a
  new objective/data change is proposed.

Next options, not automatic:
  A. inspect per-query wins/losses for q96 lr=1e-6 step250 to identify whether
     CE is only reshuffling already-covered positives;
  B. try an objective change that optimizes sparse-dot posting/rank directly,
     not another plain semantic CE continuation;
  C. return to Qa1 representation changes if the blocker is posting geometry.
```

#### Qa2-B1：clean sparse-dot main

当前状态：暂停。Qa2-B0 bracket 没有给出足够 promotion 信号；只有在新的
objective/data 改动先通过 B0 smoke + heldout posting gate 后，才允许启动 B1。

```text
init:
  best Qa2-B0

steps:
  1500 / 3000 / 6000 / 9000

eval:
  every 250 until 1500
  every 500 after 1500
```

#### Qa2-B2：multi-active sparse-dot continuation

只在 B1 有明确提升后跑：

```text
L = CE_sparse_dot(q64/d96)
  + 0.125 * CE_sparse_dot(q96/d192)
  + optional 0.05 * CE_sparse_dot(q32/d48)
```

#### Qa2-B3：decoder-dot ablation

```text
--sae-score-mode reconstruction_dot
```

如果当前代码没有该 scorer，先做离线 eval，不进训练。

#### Qa2-B4：latent-BM25 compatibility eval

只 eval，不作为 Qa2 promotion：

```text
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
```

### 7.7 Qa2 gate

```text
Gate Qa2-1 sparse-dot channel coverage:
  FIQA positive atom overlap > 0
  FIQA sparse-dot posting candidate includes at least one qrel-positive
  macro R@100 > old Q2 sparse-dot baseline by >= 2x

Gate Qa2-2 sparse-dot ranking escape:
  macro NDCG@10 >= 0.02
  macro MAP@100 >= 0.01
  first_positive_top100 improves in every domain
  FIQA R@100 > 0

Gate Qa2-3 escape Q2 collapse:
  macro R@100   >= 0.20
  macro MRR@20  >= 0.05
  macro NDCG@10 >= 0.05
  macro MAP@100 >= 0.02

Gate Qa2-4 usable sparse-dot SAE:
  macro R@100   >= 0.45
  macro MRR@20  >= 0.20
  macro NDCG@10 >= 0.20
  macro MAP@100 >= 0.10

Gate Qa2-5 compatibility readiness:
  latent_bm25 secondary eval not catastrophic
  m310_plus_sparse secondary eval not catastrophic
  official sparse smoke not catastrophic
  cost/concentration not extreme
```

---

## 8. Qa3：sparse-dot focused repair + base recovery

Qa3 只在 Qa2 sparse-dot channel 已经恢复后启动。

### 8.1 触发条件

```text
Qa2-1 pass
Qa2-2 pass
cached-gate sparse-dot improves
candidate smoke and cached-gate direction consistent
FIQA no longer all-zero
```

如果 FIQA 仍为 0：

```text
不要进入 Qa3。
回到 Qa1 representation / Multi-active / 32k capacity / decoder geometry。
```

### 8.2 Qa3-R1：FIQA coverage repair

```text
data mix:
  50% base H160 clean rebuilt
  30% FIQA coverage safe rows
  10% official train/dev qrels mix
  10% safe pair root if audited, otherwise base rows

loss:
  CE(sparse_dot)
  + optional 0.01~0.03 safe pair loss

steps:
  250 / 500 / 750 / 1000
```

Gate：

```text
FIQA R@100 > 0
FIQA MAP@100 > 0
FIQA positive posting inclusion improves
macro R@100 improves
NFCorpus not down > 20%
SciFact not down > 20%
```

### 8.3 Qa3-R2：SciFact top-rank repair

```text
data mix:
  50% base H160 clean rebuilt
  20% SciFact judged/adjudicated top-rank pairs
  15% FIQA retained coverage rows
  10% NFCorpus noharm rows
   5% TREC/stress safe judged rows if available

loss:
  CE(sparse_dot)
  + 0.03~0.05 NDCG-aware safe pair loss

steps:
  250 / 500 / 750 / 1000
```

Gate：

```text
SciFact MRR@20 improves
SciFact NDCG@10 improves
SciFact R@100 not lower
FIQA remains nonzero
NFCorpus not down > 20%
```

### 8.4 Qa3-R3：NFCorpus / base recovery

```text
data mix:
  70% base H160 clean rebuilt
  15% NFCorpus noharm rows
  10% FIQA retained rows
   5% SciFact retained rows

loss:
  CE(sparse_dot)
  pair loss <= 0.01 or disabled

steps:
  500 / 1000 / 1500
```

Gate：

```text
macro does not regress
NFCorpus noharm pass
FIQA not back to 0
SciFact top-rank retained
high-DF / cost not extreme
```

### 8.5 Qa3-over sparse-dot run

只有 R1/R2/R3 有效后，才做长训。

```text
data mix:
  45% base H160 clean rebuilt
  25% official train/dev qrels
  10% FIQA coverage
  10% SciFact top-rank
   5% NFCorpus noharm
   5% safe TREC/stress/oldpos-qrel-valid rows

steps:
  2000 / 4000 / 6000 / 9000

primary selection:
  sparse-dot macro NDCG@10
  then sparse-dot MAP@100
  then sparse-dot MRR@20
  then sparse-dot R@100

hard filters:
  FIQA nonzero
  no domain collapse
  no benchmark leakage
  official sparse not catastrophic
  cost/concentration not extreme
```

---

## 9. Qa4：final benchmark 与 compatibility

Qa4 不再调 recipe，只做最终评估。

### 9.1 Primary final：canonical sparse-dot SAE-only

覆盖：

```text
scifact
nfcorpus
fiqa
full available benchmark
TREC g0/g01
oldpos
stress
```

指标：

```text
R@100
MRR@20
NDCG@10
MAP@100
first_positive_top20/top100
positive posting inclusion
per-domain breakdown
per-bucket breakdown
```

### 9.2 Secondary final：M310B-compatible latent-BM25

必须报告，但不倒推改变 Qa1/Qa2 选择：

```text
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
old M310B comparable cached-gate
```

结论解释规则：

```text
sparse-dot 过，latent-BM25 不过：
  Qa 学到 canonical sparse-coordinate surface，但不一定适配 latent-term BM25 scorer。

latent-BM25 过，sparse-dot 不过：
  不 promotion。这是 latent-term scorer effect，不是 SAE 本体成功。

两者都过：
  strong candidate，可进入 full benchmark / deployment gate。
```

### 9.3 Deployment compatibility

最后才看：

```text
BM25 + sparse_dot fusion
BM25 + latent_bm25 fusion
M311
official sparse
TREC
oldpos
CN-T0 stress
entity-confusion stress
broad-topic stress
runtime p50/p95/p99
serialized index size
true candidate docs opened
postings touched
per-query active atom distribution
high-DF mass tail
head-atom contribution tail
```

---

## 10. Target 与 promotion policy

### 10.1 Sparse-dot primary target

先建立 Qa 自己的 sparse-dot baseline：

```text
old Q2 sparse-dot baseline
old M310B sparse-dot baseline, if reproducible
Qa1 sparse-dot smoke
Qa2 sparse-dot cached-gate
```

primary target：

```text
Qa sparse-dot >> old Q2 sparse-dot
Qa sparse-dot reaches or exceeds old M310B sparse-dot, if old M310B sparse-dot run exists
```

### 10.2 M310B-compatible target

如果仍以 old M310B SAE-only 三域 macro 为 replacement target：

```text
old M310B target:
  R@100    = 0.668318
  MRR@20   = 0.593842
  NDCG@10  = 0.504637
  MAP@100  = 0.413769

Qa over-M310B target:
  R@100    >= 0.675000
  MRR@20   >= 0.600000
  NDCG@10  >= 0.510000
  MAP@100  >= 0.420000
```

注意：这个 target 在 Qa4 的 M310B-compatible table 中判断，不驱动 Qa1/Qa2 的 early scorer 选择。

### 10.3 Promotion policy

Qa promotion 必须同时满足：

```text
1. sparse-dot primary gate pass
2. no domain collapse
3. no leakage
4. latent-BM25 compatibility not catastrophic
5. full available benchmark acceptable
6. stress/runtime/cost acceptable
```

candidate gate 只能 smoke/debug，不能 promotion。

---

## 11. Stop / escalation 条件

```text
Stop 1: Qa1 representation failure
  q64/d96 和 q96/d192 都没有 FIQA positive atom overlap。
  -> 不进 Qa2；回到 Qa1 beta/gamma/Multi-active/32k/decoder audit。

Stop 2: Qa2 sparse-dot does not move
  Qa2 750 steps 后 sparse-dot cached-gate macro 没有超过 old Q2 sparse-dot baseline 的 2x。
  -> 不长训；检查 primary-loss-score、scorer parity、root labels、positive posting inclusion。

Stop 3: latent-BM25 improves but sparse-dot does not
  -> 不 promotion；标记为 latent-term scorer effect。

Stop 4: candidate smoke improves but cached-gate does not
  -> 不 promotion；audit candidate overfit / root mismatch。

Stop 5: safe pair root empty
  safe judged/adjudicated negatives = 0。
  -> pair loss disabled；不使用 pseudo-pair 替代。

Stop 6: focused repair causes domain collapse
  FIQA recovers but SciFact or NFCorpus drops > 20% relative。
  -> 停止 focused repair；进入 base recovery。

Stop 7: high-DF / cost abnormal
  sparse-dot 指标上升，但 top1% live share、DF Gini、postings/cost 极端恶化。
  -> 不直接加 weak high-DF proxy；先做 atom ablation / dynamic mask / DF-aware TopK bias probe。
```

---

## 12. 最小执行顺序

不要一开始铺大矩阵。按以下顺序执行。

```text
Qa0.1
  freeze old M310B / Q2 baselines / eval manifest

Qa0.2
  implement strict primary loss:
    --primary-loss-score semantic
    --sae-score-mode sparse_dot

Qa0.3
  build roots:
    qa_train_root
    qa_pair_root
    qa_diagnostic_root
    qa_dev_proxy
    qa_heldout_proxy
    qa_final_cached_gate

Qa0.4
  run Q2 sparse-dot autopsy:
    B5 step1500
    B2 step6000
    B5 step2500
    old M310B reference if available

Qa1.1
  build qa_train_root_v2 from Q1-Data/H160 clean safe rows:
    exclude oldpos / pseudo / unjudged / blocker / llm / old_only
    keep BEIR small root only as smoke/dev proxy

Qa1.2
  from-zero A0:
    reconstruction + AuxK on qa_train_root_v2

Qa1.3
  from-zero A1:
    sparse_dot CE + reconstruction + AuxK
    active = q96/d192
    first real run = 1000 / 1500 steps

Qa1.4
  from-zero A1-wide:
    sparse_dot CE + reconstruction + AuxK
    active = q128/d256
    first probe = 500 / 1000 steps

Qa1.5
  from-zero A2:
    multi-active sparse_dot
    primary = q96/d192
    wide = q128/d256
    compression = q64/d96

Qa1.6
  choose best Qa1 by:
    health + sparse-dot coverage + positive posting inclusion

Qa2.1
  strict sparse-dot smoke:
    250 / 500 / 750 steps

Qa2.2
  sparse-dot clean Stage-B:
    1500 / 3000 / 6000 / 9000

Qa3.1
  FIQA coverage repair

Qa3.2
  SciFact top-rank repair

Qa3.3
  NFCorpus/base recovery

Qa3.4
  sparse-dot over run

Qa4.1
  primary sparse-dot final benchmark

Qa4.2
  latent-BM25 / m310-compatible final benchmark

Qa4.3
  fusion / stress / runtime / cost compatibility
```

---

## 13. 立即可执行任务清单

### Engineering tasks

```text
E1. Add --primary-loss-score final|semantic.
E2. Ensure loss_single/loss_multi/row_pairwise can use sae_scores directly.
E3. Add --sae-score-mode sparse_dot to Qa wrappers as default.
E4. Separate smoke eval from cached-gate promotion eval.
E5. Add reconstruction_dot offline scorer.
E6. Add sparse-dot cached-gate launcher.
E7. Add Qa root builder with physical train/pair/diagnostic/eval isolation.
E8. Add Qa manifest writer with leakage counters.
E9. Add sparse-dot autopsy script.
E10. Add SAE health eval script.
```

### Data tasks

```text
D1. Rebuild H160 clean safe base root as qa_train_root_v2.
D2. Build official train/dev qrels rows where available.
D3. Build query-disjoint FIQA coverage rows.
D4. Build SciFact top-rank rows with safe labels only.
D5. Build NFCorpus noharm rows.
D6. Build safe pair root; if no safe negative, keep empty.
D7. Build diagnostic root for oldpos/M310B coverage/Q2 misses/unjudged blockers.
D8. Build dev proxy and heldout proxy.
D9. Verify final test qrels do not leak into train/pair roots.
```

### Experiment tasks

```text
X1. Run Qa0.5 sparse-dot autopsy.
X2. Run Qa1-A1 q96/d192 first real run on qa_train_root_v2.
X3. Run Qa1-A1-wide q128/d256 probe if q96/d192 coverage is weak or ambiguous.
X4. Run Qa1-A2 multi-active q96/d192 + q128/d256 + q64/d96.
X5. Evaluate Qa1 health + posting coverage.
X6. Select best Qa1 init.
X7. Run Qa2-B0 sparse-dot smoke only after Qa1-3 passes on large root.
X8. If Gate Qa2-1 fails, stop and return to Qa1.
X9. If Gate Qa2-1 passes, run Qa2-B1 main.
X10. Run Qa3 only after FIQA nonzero and cached-gate sparse-dot improves.
X11. Run Qa4 only after recipe and checkpoint selection freeze.
```

---

## 14. Final decision statement

Qa 的执行原则：

```text
Qa is sparse-dot-first.

Qa1:
  learn a healthy shared sparse dictionary from zero.

Qa2:
  train full-corpus retrieval with CE(sparse_dot), not CE(latent_bm25), not CE(fusion).

Qa3:
  repair FIQA coverage, SciFact top-rank, and NFCorpus noharm using sparse_dot first.

Qa4:
  report sparse-dot primary results first; then report latent-BM25 / m310-compatible and fusion compatibility.
```

latent-BM25 不是删除，而是降级：

```text
latent-BM25 = secondary compatibility scorer
sparse_dot = primary SAE route
BM25/fusion = deployment compatibility route
```

如果 sparse-dot 不恢复，Qa 不 promotion；如果只有 latent-BM25 恢复，也不 promotion。Qa 的核心问题是：

```text
q_z 和 d_z 是否在同一个 sparse feature space 中形成可检索的 posting surface？
```

只有这个问题先解决，后续的 latent-BM25、m310-compatible scorer 和 fusion 才有继续优化的意义。
