# QA M2 Large Merged Hit-Oriented Plan

## 目标

在保留 `M1b step3000` 作为 recall-stage baseline 的前提下，构建更大的
merged dataset，并把训练目标从单纯 sparse-dot CE 推向 hit/admission-oriented。

核心目标：

```text
主优化：hit@100 / hit@50
排序 guardrail：mrr@20 / hit@20 / hit@1
固定 recall baseline：
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_step3000.pt
```

## 角色分工

```text
主 agent：
  - 规划、验收、关键技术判断；
  - 判断是否进入下一阶段；
  - 分析异常和训练退化原因。

执行 subagent：
  - 数据盘点；
  - 构建脚本/运行 wrapper；
  - tmux 长任务启动与日志收集；
  - 初步故障定位。
```

## Step 1：数据盘点

检查并记录：

```text
old Qa train:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2

old Qa dev:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_dev_proxy_v2

M1/M1b medium source-doc:
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/combined/data/qa_train_medium_source_doc
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1-v1/combined/data/qa_dev_medium_source_doc

BEIR/PPLX materialized root:
  /home/huoju/leask/runs/m150-beir-full-pplx
```

2026-06-26 盘点结果：

```text
GPU:
  GPU0/GPU1 当前空闲；P2 legacy 任务已按要求停止。

old Qa train:
  candidate_rows = 87,219
  documents = 97,611
  queries = 46,366
  qrels = 46,366 queries / 138,034 pairs

old Qa dev:
  candidate_rows = 13,081
  documents = 273,701
  queries = 7,303
  qrels = 7,303 queries / 16,505 pairs

M1/M1b medium source-doc train:
  candidate_rows = 11,233
  documents = 14,040
  queries = 11,233
  qrels = 11,233 / 11,233

M1/M1b medium source-doc dev:
  candidate_rows = 2,807
  documents = 14,040
  queries = 2,807
  qrels = 2,807 / 2,807

M1b existing full-old + new train:
  candidate_rows = 98,452
  documents = 111,651
  queries = 57,599
  qrels = 57,599 / 149,267

M1b existing full-old + new dev:
  candidate_rows = 15,888
  documents = 287,741
  queries = 10,110
  qrels = 10,110 / 19,312
```

当前可用的 M150 BEIR/PPLX materialized datasets：

```text
arguana:
  documents = 8,674
  queries = 87
  test qrels lines = 1,407

climate-fever:
  documents = 5,416,593
  queries = 50,000
  test qrels lines = 4,682

cqadupstack:
  documents = 457,199
  queries = 4,572
  test qrels lines = 23,704

nq:
  documents = 2,681,468
  queries = 26,815
  test qrels lines = 4,202

scidocs:
  documents = 25,657
  queries = 257
  test qrels lines = 29,929

trec-covid:
  documents = 171,331
  queries = 1,714
  test qrels lines = 66,337
```

暂不纳入本轮 M2 build 的未物化 datasets：

```text
dbpedia-entity
fever
fiqa
hotpotqa
msmarco
nfcorpus
quora
scifact
webis-touche2020
```

注意：

```text
/home/huoju/leask/runs/m150-beir-full-pplx/beir_pplx_materialized_manifest.json
当前只记录了 climate-fever，和目录中的 6 个已完成 dataset 不一致。
本轮 build 不依赖该 manifest，改用显式 dataset list 和文件存在性检查。
```

验收：

```text
- 每个候选 source root 必须有 candidate_rows/documents/queries/qrels 或 materialized_summary；
- materialized BEIR dataset 必须 documents == documents_input，queries == queries_input；
- 记录 family/dataset 行数，后续用于 cap/采样；
- GPU0 必须空闲后才启动训练。
```

## Step 2：构建 M2 Large Merged 数据

原则：

```text
1. full-old Qa 完整 replay，不能采样掉；
2. M1/M1b source-doc new data 完整加入；
3. 当前已物化的 6 个 BEIR/PPLX 数据按 family cap 加入；
4. climate-fever 等超大 dataset 必须 cap，不能按原始规模压倒其他分布；
5. 每条 row 保留 source_family / mix_component / mix_source_root；
6. 输出 TRAINING_DATA_DO_NOT_DELETE.md。
```

本轮 M2 build dataset list：

```text
arguana climate-fever cqadupstack nq scidocs trec-covid
```

实现注意：

```text
source-doc candidate rows 固定 candidate_k = 160，训练/eval loader 会丢弃
短于 candidate_k 的 row。

arguana 只有 69 train / 17 dev synthetic source-doc positives，单靠
same-family positive-doc negative pool 无法构建 160-candidate rows。

本轮 builder 对这种小数据集启用 fallback-document-negatives：
  - 仅当 positive-doc negative pool < candidate_k 时触发；
  - 从同 dataset 的 documents.jsonl 补充随机 negatives；
  - 不使用 test qrels；
  - 大数据集不会触发该 fallback。

2026-06-26 第一次 build 失败与修正：
  - 失败点：arguana/train negative pool 不足，69 rows 全部 short_negative_pool；
  - 修正：启用 fallback-document-negatives 后，arguana 可生成 160-candidate rows；
  - 第二次 build 在 climate-fever/train 进入大 documents.jsonl 扫描，耗时过长；
  - 主 agent 主动停止该 build，改为 multi builder：
      scripts/research_sae_qa_build_source_doc_candidate_rows_multi.py
  - multi builder 每个 dataset 只扫描一次 documents.jsonl，同时写 train/dev，
    并输出 scanned_docs 进度，避免 climate-fever/nq 重复扫描。

2026-06-26 build 完成：
  - summary:
      /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1/m2_large_build_summary.json
  - new_train_rows = 17,302
  - new_dev_rows = 3,324
  - final train rows = 104,521
  - final dev rows = 16,405
  - final train doc_embeddings = 124,391
  - final dev doc_embeddings = 296,607
  - final train query_embeddings = 63,668
  - final dev query_embeddings = 10,627
  - TRAINING_DATA_DO_NOT_DELETE.md 已存在于 run root / train root / dev root。

新增 source-doc train rows：
  - arguana = 69
  - climate-fever = 6,000
  - cqadupstack = 3,657
  - nq = 6,000
  - scidocs = 205
  - trec-covid = 1,371

新增 source-doc dev rows：
  - arguana = 17
  - climate-fever = 1,000
  - cqadupstack = 914
  - nq = 1,000
  - scidocs = 51
  - trec-covid = 342
```

拟定输出：

```text
run_root =
  /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1

train_root =
  /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train

dev_root =
  /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/dev
```

初始规模建议：

```text
smoke:
  old full replay + new/source-doc capped small + BEIR capped very small

medium:
  old full replay + full M1 source-doc + BEIR capped per dataset/family

full:
  仅在 medium probe 有正向 hit@100 信号后执行
```

## Step 3：训练方法

先使用最小可控改法，避免一次性改太多代码：

```text
base script:
  scripts/research_sae_m130_bm25sae_stage_a_pretrain.py

主要变化：
  - coverage_train_root 指向 M2 train；
  - candidate_eval_root 先指向 M2 dev / qa_dev proxy；
  - weight_coverage_recall > 0，直接优化 differentiable top-k admission；
  - weight_first_positive 降低，不再让排序 CE 主导；
  - coverage_row_weight / family-balanced sampling 控制大数据集占比；
  - M1b step3000 作为 eval baseline，不作为继续训练起点的默认方案。
```

第一版训练参数候选：

```text
q_active = 128
d_active = 256
batch = 384
lr = 1e-4
weight_coverage_recall = 0.5
weight_first_positive = 0.25
weight_coverage_old_pairwise = 0.05
coverage_score_norm = row_zscore
coverage_candidate_k = 160
candidate_eval_k = 160
```

说明：

```text
M1b 训练后期的退化说明继续 CE 会重排 margin。
M2 第一版要优先保 admission，不追求 top1/top5 立刻变好。
```

## Step 4：Smoke

目的：

```text
验证数据格式、hit-oriented loss、eval summary 全链路可跑。
```

执行标准：

```text
max_steps = 200~500
save_steps = 100,200,500
GPU = 0 only
tmux detached
```

验收：

```text
- 训练不崩；
- loss_coverage_recall 被记录且非 NaN；
- eval 输出包含 hit@100/hit@50/mrr@20/hit@20/hit@1；
- 不要求超过 M1b step3000，只看机制是否成立。
```

2026-06-26 smoke 结果：

```text
run:
  /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-q128d256-smoke-b500-v1

log:
  /home/huoju/leask/logs/ii42_qa_m2_large_hit_oriented_smoke_gpu0_b500_v1.log

status:
  500 steps completed
  GPU0 only
  GPU released after completion

loss_coverage_recall:
  step1   = 2.399515151977539
  step100 = 2.3389711380004883
  step200 = 3.0071136951446533
  step300 = 2.1955223083496094
  step400 = 1.3935353755950928
  step500 = 5.769632816314697

M2 dev candidate eval, model/all:
  step1:
    hit@100 = 0.992919921875
    hit@50  = 0.98046875
    mrr@20  = 0.8372000455856323
  step100:
    hit@100 = 0.993896484375
    hit@50  = 0.9814453125
    mrr@20  = 0.8457107543945312
  step200:
    hit@100 = 0.992431640625
    hit@50  = 0.98291015625
    mrr@20  = 0.8363767862319946
  step300:
    hit@100 = 0.993408203125
    hit@50  = 0.984619140625
    mrr@20  = 0.8390744924545288
  step400:
    hit@100 = 0.994140625
    hit@50  = 0.984130859375
    mrr@20  = 0.8365090489387512
  step500:
    hit@100 = 0.99365234375
    hit@50  = 0.98046875
    mrr@20  = 0.8314495086669922

checkpoint:
  bm25sae_stagea_best_candidate_hit100.pt saved
  bm25sae_stagea_best_candidate_hit50.pt saved
  bm25sae_stagea_step100.pt / step200.pt / step500.pt saved
```

验收结论：

```text
PASS:
  - 训练链路完成；
  - loss_coverage_recall 非 NaN；
  - eval 包含 hit@100 / hit@50 / mrr@20 / hit@20 / hit@1；
  - best_candidate_hit50/hit100 checkpoint 已保存。

限制：
  - smoke 只证明机制可跑；
  - step400 hit@100 最好，step500 排序和 recall 均略回落；
  - 不用 smoke 直接判断优于 M1b。
```

## Step 5：Medium Probe

目的：

```text
判断 M2 large + hit-oriented 是否有真实正向信号。
```

执行标准：

```text
max_steps = 1000~2000
save_steps = 500,1000,1500,2000
```

eval surfaces：

```text
qa_dev
qa_heldout
medium_dev
mix_dev_fullold
m2_large_dev
```

进入 full training 的门槛：

```text
avg hit@100 > M1b step3000
且 qa_dev / qa_heldout / medium_dev / mix_dev_fullold 无显著 hit@100 伤害。
```

2026-06-26 medium probe 结果：

```text
run:
  /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-q128d256-medium-b2000-v1

log:
  /home/huoju/leask/logs/ii42_qa_m2_large_hit_oriented_medium_gpu0_b2000_v1.log

status:
  2000 steps completed
  GPU0 only
  GPU released after completion

M2 dev candidate eval, model/all:
  step500:
    loss_coverage_recall = 2.2980222702026367
    hit@100 = 0.99462890625
    hit@50  = 0.981689453125
    mrr@20  = 0.8400092720985413
    hit@20  = 0.964599609375
    hit@1   = 0.781494140625

  step1000:
    loss_coverage_recall = 1.9826886653900146
    hit@100 = 0.99609375
    hit@50  = 0.98583984375
    mrr@20  = 0.845876932144165
    hit@20  = 0.970458984375
    hit@1   = 0.786376953125

  step1500:
    loss_coverage_recall = 1.8566737174987793
    hit@100 = 0.9931640625
    hit@50  = 0.987060546875
    mrr@20  = 0.8405100107192993
    hit@20  = 0.9677734375
    hit@1   = 0.78271484375

  step2000:
    loss_coverage_recall = 1.7548317909240723
    hit@100 = 0.995361328125
    hit@50  = 0.985595703125
    mrr@20  = 0.848171591758728
    hit@20  = 0.966552734375
    hit@1   = 0.797607421875

checkpoint interpretation:
  - best hit@100: step1000 / bm25sae_stagea_best_candidate_hit100.pt
  - best hit@50: step1500 / bm25sae_stagea_best_candidate_hit50.pt
  - best mrr@20 and hit@1: step2000 / bm25sae_stagea_best_candidate_mrr20.pt
```

主判断：

```text
M2-dev 上有正向信号，但不能直接进入 full training。
原因是 medium probe 目前只证明 merged M2 dev surface 变好；
还必须对 qa_dev / qa_heldout / medium_dev / mix_dev_fullold 做 no-harm eval。

下一步 eval wrapper:
  scripts/run_qa_m2_large_hit_oriented_medium_eval_gpu0_remote.sh

对比 checkpoints:
  qa1_savedbest
  m1b_step3000
  m2_step1000
  m2_step1500
  m2_step2000
```

2026-06-26 cross-surface no-harm eval 结果：

```text
summary:
  /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-medium-eval-v1/eval_summary.json

status:
  25/25 eval JSON completed
  GPU0 released after completion

primary comparison:
  metric = sae_model.hit@100
  baseline = m1b_step3000

M2 step1000 delta vs M1b step3000:
  qa_dev        +0.0000764132
  qa_heldout    -0.0015960336
  medium_dev    +0.0010687709
  mix_dev_fullold -0.0001258850
  m2_large_dev  +0.0000609756
  average       -0.0001031512

M2 step1500 delta vs M1b step3000:
  qa_dev        -0.0013760328
  qa_heldout    -0.0015162230
  medium_dev    +0.0000000000
  mix_dev_fullold -0.0014476776
  m2_large_dev  -0.0010972023
  average       -0.0010874271

M2 step2000 delta vs M1b step3000:
  qa_dev        -0.0008409619
  qa_heldout    -0.0011969805
  medium_dev    +0.0014250278
  mix_dev_fullold -0.0003776550
  m2_large_dev  -0.0004876256
  average       -0.0002956390
```

no-harm gate 结论：

```text
NOT PASSED.

step1000 是本轮 M2 medium 里最接近可接受的 recall checkpoint：
  - qa_dev / medium_dev / m2_large_dev 有正向 hit@100；
  - mix_dev_fullold 只有极小回退；
  - 但 qa_heldout hit@100 回退约 0.0016，超过本轮 no-harm 标准。

step1500 / step2000 虽然部分排序指标或 medium_dev 更好，但 hit@100
在多个 surface 上回退更明显，不适合作为 full training 起点。

因此当前不启动 M2 full training。下一轮应先降低 heldout 伤害，
例如降低 hit-oriented loss 压力、提高 old replay/family balance、或专门做
qa_heldout/mix_dev guardrail probe。
```

## Step 6：Full Training

仅在 medium probe 通过后执行。

保存：

```text
save_steps = 500,1000,1500,2000,2500,3000
如果 3000 后 hit@100 仍上涨，再按 250/500 step 做 fine-probe。
```

最终验收：

```text
必须：
  avg hit@100 超过 M1b step3000。

不能：
  qa_dev / qa_heldout / medium_dev / mix_dev_fullold 出现系统性 hit@100 伤害。

允许：
  mrr@20 / hit@20 小幅波动。

不接受：
  recall 增益很小但排序指标系统性下降。
```

## Step 7：M2a No-Harm Repair Probe

触发原因：

```text
M2 medium step1000 在 medium_dev / m2_large_dev / qa_dev 有正向 hit@100，
但 qa_heldout hit@100 相比 M1b step3000 回退约 0.0016。

同时检查 M2 train rows 后发现：
  - old_teacher_pairwise_preferences = 0 rows
  - old_only_positive_flag = 0 rows
  - bridge_heavy_slice = 0 rows

因此 M2 中 weight_coverage_old_pairwise 实际没有形成保护约束。
下一轮不能只调高 old_pairwise，需要从 row_weight 和 loss pressure 入手。
```

M2a 目标：

```text
不是 full training。
先验证更保守的 old/new 权重和更低 hit-oriented loss 压力，
能否保住 qa_heldout / mix_dev_fullold，同时保留部分 M2 新数据收益。
```

M2a 数据：

```text
input train root:
  /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train

weighted train root:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted

build wrapper:
  scripts/run_qa_m2a_noharm_repair_build_remote.sh

row_weight scales:
  old mix_component = 1.10
  new mix_component = 0.75

说明：
  - 保留所有 candidate rows；
  - 只改变 row_weight；
  - documents/queries/qrels sidecars 通过 symlink 指向 M2 train root；
  - 输出 TRAINING_DATA_DO_NOT_DELETE.md。
```

M2a 训练：

```text
train wrapper:
  scripts/run_qa_m2a_noharm_repair_q128d256_gpu0_remote.sh

run:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-q128d256-b1000-v1

GPU:
  GPU0 only

steps:
  max_steps = 1000
  save_steps = 250,500,750,1000

main params:
  q_active = 128
  d_active = 256
  batch = 384
  lr = 5e-5
  coverage_max_rows = 8192

loss weights:
  weight_coverage_recall = 0.20
  weight_first_positive = 0.25
  weight_coverage_old_pairwise = 0.0
```

M2a eval：

```text
eval wrapper:
  scripts/run_qa_m2a_noharm_repair_eval_gpu0_remote.sh

eval output:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-eval-v1/eval_summary.json

checkpoints:
  qa1_savedbest
  m1b_step3000
  m2_step1000
  m2a_step250
  m2a_step500
  m2a_step750
  m2a_step1000

eval surfaces:
  qa_dev
  qa_heldout
  medium_dev
  mix_dev_fullold
  m2_large_dev
```

验收标准：

```text
硬门槛：
  - qa_heldout hit@100 不得低于 M1b step3000；
  - mix_dev_fullold hit@100 不得系统性低于 M1b step3000。

晋级条件：
  - 在满足硬门槛下，m2_large_dev 或 medium_dev hit@100 至少一个超过 M1b；
  - avg hit@100 不低于 M1b step3000。

如果 M2a 仍伤 qa_heldout：
  - 暂停 M2 full route；
  - 优先做 heldout query/family delta 定位，而不是继续加步数。
```

2026-06-26 M2a 执行结果：

```text
weighted root:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted

weighted root summary:
  rows = 104,521
  changed_rows = 104,521
  total_weight_before = 94,445.95000000758
  total_weight_after = 97,834.84500000693
  component scales:
    old = 1.10
    new = 0.75

train run:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-q128d256-b1000-v1

train log:
  /home/huoju/leask/logs/ii42_qa_m2a_noharm_repair_gpu0_b1000_v1.log

train status:
  1000 steps completed
  checkpoints saved: step250, step500, step750, step1000
  GPU0 only

eval summary:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-eval-v1/eval_summary.json

eval status:
  35/35 eval JSON completed
  GPU0 released after completion
```

M2a `sae_model.hit@100` delta vs `m1b_step3000`：

```text
surface          m2_step1000   m2a_step250   m2a_step500   m2a_step750   m2a_step1000
qa_dev           +0.0000764    -0.0016054    -0.0000765    -0.0008410    +0.0003058
qa_heldout       -0.0015960    -0.0006384    -0.0015960    -0.0025536    -0.0019950
medium_dev       +0.0010688    -0.0007125    +0.0003563    +0.0003563    +0.0007125
mix_dev_fullold  -0.0001259    -0.0015106    -0.0008812    -0.0009441    +0.0000000
m2_large_dev     +0.0000610    -0.0012191    -0.0001829    -0.0007315    +0.0003657
avg              -0.0001032    -0.0011372    -0.0004761    -0.0009428    -0.0001222
```

M2a gate 结论：

```text
NOT PASSED.

最接近的 checkpoint 有两个：
  - m2a_step250：qa_heldout 伤害最小，但其他 surface 全部回退；
  - m2a_step1000：qa_dev / medium_dev / m2_large_dev 正向，mix_dev_fullold 回到 baseline，
    但 qa_heldout 回退扩大到 -0.001995。

这说明：
  - 单纯 old/new row_weight 修复可以保护 mix_dev_fullold；
  - 但不能保护 qa_heldout；
  - heldout 伤害不是简单的新数据占比过高问题；
  - 继续加步数或直接 full training 没有依据。

下一步：
  - 暂停 M2 full route；
  - 做 qa_heldout per-query / family delta 诊断；
  - 对比 m1b_step3000、m2_step1000、m2a_step250、m2a_step1000；
  - 区分 hit@100 召回损失、hit@50 收缩、hit@20/排序变化。
```

2026-06-26 qa_heldout row-level delta 诊断：

```text
diagnostic:
  /home/huoju/leask/runs/ii42-qa-m2a-heldout-delta-diagnostic-v1/candidate_delta_summary.json

log:
  /home/huoju/leask/logs/ii42_qa_m2a_heldout_delta_diag_gpu0_v1.log

candidate root:
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_heldout_fullcorpus_proxy_v2

row-level scope:
  rows = 12,531
  unique_queries = 5,769

important correction:
  The first diagnostic run collapsed duplicate query_id rows and was not aligned
  with eval metric averaging. The accepted diagnostic is row-level, keyed by
  row_id / row_key, matching the candidate-root eval surface.
```

`sae_model` overall row-level delta vs `m1b_step3000`：

```text
checkpoint     hit100 gain/loss/net  hit50 gain/loss/net  hit20 gain/loss/net  hit1 gain/loss/net  mrr20_delta_mean
m2_step1000    74 / 94 / -20         166 / 193 / -27      398 / 349 / +49      956 / 1447 / -491   -0.029502
m2a_step250    80 / 88 / -8          189 / 220 / -31      386 / 342 / +44      1001 / 1789 / -788  -0.039373
m2a_step1000   80 / 105 / -25        181 / 219 / -38      404 / 392 / +12      1020 / 1485 / -465  -0.025675
```

hit@100 loss top families：

```text
m2_step1000:
  scidocs        rows=329   gain=5   loss=29  net=-24
  climate-fever  rows=703   gain=32  loss=28  net=+4
  cqadupstack    rows=2519  gain=20  loss=20  net=0
  hotpotqa       rows=2504  gain=8   loss=15  net=-7

m2a_step250:
  climate-fever  rows=703   gain=29  loss=31  net=-2
  cqadupstack    rows=2519  gain=23  loss=23  net=0
  scidocs        rows=329   gain=8   loss=17  net=-9
  hotpotqa       rows=2504  gain=10  loss=14  net=-4

m2a_step1000:
  climate-fever  rows=703   gain=29  loss=31  net=-2
  scidocs        rows=329   gain=9   loss=28  net=-19
  cqadupstack    rows=2519  gain=24  loss=23  net=+1
  hotpotqa       rows=2504  gain=9   loss=17  net=-8
```

诊断结论：

```text
1. M2/M2a 的 heldout 损伤不是单一 family 崩溃，而是几个大/关键 family 的
   小量 row-level admission 换位累积：
     - scidocs 是最明显的净损失来源；
     - hotpotqa 持续净负；
     - climate-fever / cqadupstack gain/loss 都多，但净值接近 0。

2. hit@20 是正向或接近正向，但 hit@50/hit@100 是负向，说明一部分正例被推入
   top20，同时另一部分正例从 top50/top100 边界被挤出。这是边界重排问题，
   不是单纯“召回整体失效”。

3. hit@1 和 mrr@20 明显下降，说明排序头部也被扰动。即使当前阶段主要看 recall，
   这个扰动会污染后续 rank 阶段，所以不能忽略。

4. M2a step250 在 hit@100 上最接近 no-harm（net -8），但 hit@1/MRR 最差；
   M2a step1000 恢复了 mix_dev_fullold 和部分 dev surface，但 heldout hit@100
   与排序仍不过关。

5. 结论：暂停 M2 full route。下一步若继续实验，应做 targeted no-harm repair，
   不是增加步数：
     - 对 scidocs/hotpotqa 做 family-targeted replay/weight；
     - 降低会造成 top50/top100 边界挤出的训练压力；
     - 使用 qa_heldout row-level hit@100 + hit@50 + hit@1/MRR 作为硬 gate。
```

## 当前状态

```text
2026-06-26:
  - M1b step3000 已标记为 best-recall sample；
  - climate-fever materialization 已完成；
  - P2 legacy build 已停止；
  - M2 large build 已完成；
  - M2 smoke 已完成并通过机制验收；
  - M2 medium 2000-step probe 已完成；
  - cross-surface no-harm eval 已完成；
  - no-harm gate 未通过，当前不启动 M2 full training；
  - M2a no-harm repair 计划和 wrapper 已准备；
  - M2a build -> 1000-step probe -> cross-surface eval 已完成；
  - M2a no-harm gate 未通过；
  - qa_heldout row-level delta 诊断已完成；
  - 当前暂停 M2 full route；
  - GPU0 当前应为空闲。
```

## M3 多策略 from-zero probes

2026-06-26 决策：M2/M2a 的主要问题不是“整体 recall 完全失效”，而是
top50/top100 admission 边界与 hit@1/MRR 同时被扰动。因此不继续 M2 full route，
改做低成本 M3 probes，全部从 0 训练，统一 q128/d256、batch 384、1000 steps，
每 250 steps 保存并进入 gate eval。

固定 baseline：

```text
m1b_step3000:
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_step3000.pt
```

M3 实验矩阵：

```text
M3a targeted replay:
  train root:
    /home/huoju/leask/runs/ii42-qa-m3-multistrategy-v1/data/m3a_targeted_replay/train_weighted
  data:
    old=1.10, new=0.70, scidocs=4.0, scifact=1.5, hotpotqa=1.30
  loss:
    retrieval_k=10, coverage_recall=0.20, first_positive=0.25
  intent:
    isolate whether targeted family replay can repair qa_heldout without changing the loss target.

M3b top100 boundary hit:
  train root:
    /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted
  loss:
    retrieval_k=100, coverage_recall=0.25, first_positive=0.05
  intent:
    test whether previous top100 loss came from training loss only seeing top10 retrieval.

M3c rank-neutral top100:
  train root:
    /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted
  loss:
    retrieval_k=100, coverage_recall=0.25, first_positive=0.0
  intent:
    test whether first-positive/rank pressure is causing hit@1/MRR damage and boundary churn.

M3d family-balanced top100:
  train root:
    /home/huoju/leask/runs/ii42-qa-m3-multistrategy-v1/data/m3d_familybalanced/train_weighted
  data:
    old=1.00, new=0.85,
    scidocs=4.0, scifact=1.50, hotpotqa=1.15,
    climate-fever=0.60, cqadupstack=0.80, nq=0.80,
    fiqa=0.75, nfcorpus=0.85, trec-covid=0.70
  loss:
    retrieval_k=100, coverage_recall=0.20, first_positive=0.05
  intent:
    test family-balanced sampling plus top100 objective as a no-harm route.
```

Gate eval phase 1：

```text
script:
  scripts/run_qa_m3_multistrategy_gate_eval_gpu0_remote.sh

surfaces:
  qa_heldout
  mix_dev_fullold

checkpoints:
  m1b_step3000
  m2_step1000
  m2a_step250
  m2a_step1000
  m3a/m3b/m3c/m3d step250/500/750/1000

hard gate:
  sae_model.hit@100 and sae_model.hit@50 must be >= m1b_step3000 on both
  gate surfaces.

rank metrics:
  hit@1 and mrr@20 are reported, but not used as the first-pass hard gate.
```

执行脚本：

```text
build:
  scripts/run_qa_m3_multistrategy_build_remote.sh

train:
  scripts/run_qa_m3a_targeted_replay_q128d256_gpu0_remote.sh
  scripts/run_qa_m3b_top100_boundary_q128d256_gpu0_remote.sh
  scripts/run_qa_m3c_rankneutral_top100_q128d256_gpu0_remote.sh
  scripts/run_qa_m3d_familybalanced_top100_q128d256_gpu0_remote.sh

gate eval:
  scripts/run_qa_m3_multistrategy_gate_eval_gpu0_remote.sh
```

验收标准：

```text
1. 四个 M3 run 都必须从 0 开始，不 resume。
2. 每个 run 必须产出 step250/500/750/1000 checkpoint。
3. gate eval 必须生成：
   /home/huoju/leask/runs/ii42-qa-m3-multistrategy-gate-eval-v1/eval_summary.json
4. 若没有任何 M3 checkpoint 通过 hit@100+hit@50 no-harm gate，则不进入 full
   cross-surface eval，也不启动更长训练。
5. 若有 candidate 通过 gate，再对 top 1-2 candidate 做 qa_dev / medium_dev /
   m2_large_dev 的补充 eval，并与 m1b_step3000 对比。
```

## M3 执行结果

2026-06-26 执行完成：

```text
data:
  /home/huoju/leask/runs/ii42-qa-m3-multistrategy-v1

train outputs:
  /home/huoju/leask/runs/ii42-qa-m3a-targeted-replay-q128d256-b1000-v1
  /home/huoju/leask/runs/ii42-qa-m3b-top100-boundary-q128d256-b1000-v1
  /home/huoju/leask/runs/ii42-qa-m3c-rankneutral-top100-q128d256-b1000-v1
  /home/huoju/leask/runs/ii42-qa-m3d-familybalanced-top100-q128d256-b1000-v1

gate eval:
  /home/huoju/leask/runs/ii42-qa-m3-multistrategy-gate-eval-v1/eval_summary.json

logs:
  /home/huoju/leask/logs/ii42_qa_m3a_targeted_replay_gpu0_b1000_v1.log
  /home/huoju/leask/logs/ii42_qa_m3b_top100_boundary_gpu0_b1000_v1.log
  /home/huoju/leask/logs/ii42_qa_m3c_rankneutral_top100_gpu0_b1000_v1.log
  /home/huoju/leask/logs/ii42_qa_m3d_familybalanced_top100_gpu0_b1000_v1.log
  /home/huoju/leask/logs/ii42_qa_m3_multistrategy_gate_eval_gpu0_v1.log
```

四个 M3 run 均从 0 开始，均产出 step250/500/750/1000 checkpoint。Gate eval
共 40 个 eval item，baseline 为 `m1b_step3000`。

硬 gate 结果：

```text
m3_passed = []

结论：
  没有任何 M3 checkpoint 在 qa_heldout 与 mix_dev_fullold 两个 gate surface 上
  同时满足 sae_model.hit@100 >= m1b_step3000 且
  sae_model.hit@50 >= m1b_step3000。
```

最接近 gate 的候选 delta vs `m1b_step3000`：

```text
checkpoint     qa_heldout d100/d50/d20/d1/mrr20              mix_dev_fullold d100/d50/d20/d1/mrr20
m3c_step750    -0.000878 +0.000080 -0.001117 -0.032878 -0.020646   -0.000441 -0.002014 -0.003902 -0.005602 -0.001741
m3c_step1000   -0.000878 -0.001835 +0.001596 -0.033677 -0.017587   -0.000378 -0.001259 -0.000252 -0.010322 -0.003769
m3a_step1000   -0.002793 -0.002633 +0.000000 -0.040220 -0.022629   +0.000189 -0.000881 -0.003399 +0.015232 +0.010766
m3b_step750    -0.002953 -0.001117 +0.005028 -0.014843 -0.008932   -0.000755 -0.001133 -0.001888 +0.001888 +0.002217
m3d_step500    -0.002155 -0.000479 +0.001756 -0.006145 -0.004407   -0.000881 -0.002769 +0.001322 -0.009945 -0.005894
m3d_step750    -0.003352 -0.001277 +0.001117 -0.006943 -0.003919   -0.001322 -0.001448 -0.000818 +0.004909 +0.004290
```

Baseline 绝对值：

```text
qa_heldout m1b_step3000:
  hit@100=0.991381 hit@50=0.971910 hit@20=0.933844 hit@1=0.636900 mrr@20=0.724601

mix_dev_fullold m1b_step3000:
  hit@100=0.994650 hit@50=0.983824 hit@20=0.961480 hit@1=0.775239 mrr@20=0.832119
```

M3 结论：

```text
1. M3c step750 是硬 gate 维度上最接近的 checkpoint，但仍然：
     - qa_heldout hit@100 = -0.000878；
     - mix_dev_fullold hit@100 = -0.000441；
     - mix_dev_fullold hit@50 = -0.002014。
   因此不能作为可提升 checkpoint。

2. retrieval_k=100 的 M3b/M3c 验证了“top10 loss 视野太窄”这个问题确实相关：
   它们能改善部分 hit@20/top100 边界行为，尤其 M3b step750 的 qa_heldout
   hit@20 +0.005028；但不足以通过 hit@100/hit@50 no-harm gate。

3. rank-neutral 的 M3c 没有解决头部排序退化。M3c step750/1000 的 qa_heldout
   hit@1 仍分别为 -0.032878 / -0.033677，说明去掉 first-positive 压力后，
   recall objective 自身仍会扰动 top rank。

4. targeted replay 的 M3a step1000 对 mix_dev_fullold 的 rank 有正向信号：
   hit@1 +0.015232，mrr@20 +0.010766；但 qa_heldout hit@100/hit@50 与 rank
   同时回退，不能推广。

5. family-balanced 的 M3d 降低了一些 qa_heldout rank 伤害，但仍损伤 hit@100
   与 mix_dev_fullold hit@50，不满足 no-harm。

当前决策：
  不启动 M3 更长训练，也不进入 full cross-surface eval。下一步如果继续 Qa 系列，
  应先做更窄的 row-level 机制诊断，重点定位 m1b_step3000 与 m3c_step750 在
  top50/top100 边界上的具体丢失 row/family，而不是继续扩大数据或增加步数。
```

## M3c Full From-Zero

2026-06-26 追加决策：做且只做一个完整训练量的 M3c full run。目的不是扩大
数据，而是把最接近 gate 的 M3c 策略从 0 跑到与 M1b 完整流程可比的训练量。

配置：

```text
run:
  /home/huoju/leask/runs/ii42-qa-m3c-rankneutral-top100-full-q128d256-b6000-v1

script:
  scripts/run_qa_m3c_rankneutral_top100_full_q128d256_gpu0_remote.sh

train root:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted

recipe:
  from zero
  q128/d256
  batch = 384
  max_steps = 6000
  lr = 5e-5
  retrieval_k = 100
  coverage_recall = 0.25
  first_positive = 0.0

save steps:
  500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000
```

可比性口径：

```text
M1b step3000:
  3000 * 384 ~= 1.15M training examples
  current promotion baseline / best recall sample

M1b full step6000:
  6000 * 384 ~= 2.30M training examples
  full training process reference

M3c full:
  6000 * 384 ~= 2.30M training examples
  same full-length budget as M1b full, but with M3c objective
```

Gate eval：

```text
script:
  scripts/run_qa_m3c_full_gate_eval_gpu0_remote.sh

output:
  /home/huoju/leask/runs/ii42-qa-m3c-full-gate-eval-v1/eval_summary.json

surfaces:
  qa_heldout
  mix_dev_fullold

baselines:
  m1b_step3000
  m1b_step6000

hard gate:
  against m1b_step3000:
    sae_model.hit@100 >= baseline on both surfaces
    sae_model.hit@50  >= baseline on both surfaces
```

执行策略：

```text
1. 先完成 6000-step full training。
2. 做 gate eval。
3. 如果没有 checkpoint 通过 gate，不启动更长训练，也不做 full cross-surface eval。
4. 如果有 checkpoint 通过 gate，再追加 qa_dev / medium_dev / m2_large_dev 的
   cross-surface eval。
```

执行结果：

```text
training:
  status: completed
  started: 2026-06-26T14:07:11+00:00
  finished: 2026-06-26T14:33:24+00:00
  wall time: 26m13s
  log:
    /home/huoju/leask/logs/ii42_qa_m3c_rankneutral_top100_full_gpu0_b6000_v1.log
  summary:
    /home/huoju/leask/runs/ii42-qa-m3c-rankneutral-top100-full-q128d256-b6000-v1/training_summary.json
  steps: 6000
  examples: 2,302,407
  source_counts:
    document: 1,131,906
    query: 1,170,501

eval:
  status: completed
  started: 2026-06-26T14:33:57+00:00
  finished: 2026-06-26T15:09:45+00:00
  wall time: 35m48s
  log:
    /home/huoju/leask/logs/ii42_qa_m3c_full_gate_eval_gpu0_v1.log
  summary:
    /home/huoju/leask/runs/ii42-qa-m3c-full-gate-eval-v1/eval_summary.json
  eval files: 28 / 28
```

Gate 结果：

```text
hard gate baseline:
  m1b_step3000

hard gate dimensions:
  sae_model.hit@100 on qa_heldout and mix_dev_fullold
  sae_model.hit@50  on qa_heldout and mix_dev_fullold

passed M3c full checkpoints:
  none
```

关键 checkpoint delta，相对 `m1b_step3000`：

```text
surface = qa_heldout

checkpoint          hit@100    hit@50     hit@20     hit@1      mrr@20
m3c_full_step1500  -0.001436  +0.000239  +0.000399  -0.009018  -0.003008
m3c_full_step3000  -0.002075  -0.000239  +0.004469  -0.024739  -0.019420
m3c_full_step6000  -0.000319  -0.001915  +0.004948  -0.021786  -0.017258

surface = mix_dev_fullold

checkpoint          hit@100    hit@50     hit@20     hit@1      mrr@20
m3c_full_step1500  -0.000063  -0.000629  -0.000755  +0.007679  +0.005212
m3c_full_step3000  +0.000000  +0.000818  +0.000944  -0.008749  -0.003023
m3c_full_step6000  -0.000566  +0.001259  -0.000504  -0.001574  -0.000487
```

补充对照：相对 `m1b_step6000`，`m3c_full_step6000` 在两个 gate surface
上的上述主要指标都更好；`m3c_full_step1500` 的平均 `mrr@20` 也明显优于
`m1b_step6000`。因此 M3c full 不是没有学习到有效信号，而是没有超过当前真正
promotion baseline `m1b_step3000`。

结论：

```text
1. M3c full 已经完成从 0 到 6000 steps 的完整可比训练量。
2. 结果否定了“M3c smoke 失败只是因为训练不充分”这个解释。
3. M3c full 能改善部分 hit@20 / mrr 相对较弱 checkpoint，但相对 m1b_step3000
   仍存在很小但稳定的 hit@100 / hit@50 no-harm 失败。
4. 在当时口径下不启动 M3c 更长训练，也不进入 full cross-surface eval。
   后续因明确了“完整流程可比对象应为 m1b_step6000”，追加了下一节的
   controlled continuation。
5. 如果继续 Qa 系列，下一步应做 row-level diagnostic：
   对比 m1b_step3000 与 m3c_full_step1500 / step5000 / step6000 在
   qa_heldout 和 mix_dev_fullold 的 top50/top100 边界丢失样本，定位是
   family 配比、query/document source、还是 objective 造成的边界覆盖损失。
```

## M3c Controlled Continuation

2026-06-26 追加更正：如果只看完整训练流程可比性，`m3c_full_step6000`
应该首先对比 `m1b_step6000`，而不是直接用 `m1b_step3000` 作为同训练量
baseline。上一节的 hard gate 仍然有效，但它是 promotion / saved-best gate，
不是完整流程可比性 gate。

基于这个更正，做一个且只做一个受控 continuation，目的如下：

```text
primary question:
  M3c 在完整 0-6000 已经优于 M1b step6000 后，继续训练是否能出现超过
  当前 saved-best m1b_step3000 的 checkpoint？

not doing:
  不开放式长跑；
  不同时启动多个 LR/目标函数分支；
  不在 gate 通过前跑 full cross-surface eval。
```

配置：

```text
run:
  /home/huoju/leask/runs/ii42-qa-m3c-rankneutral-top100-continue-q128d256-s6000-b10000-lr2e5-v1

script:
  scripts/run_qa_m3c_rankneutral_top100_continue_q128d256_gpu0_remote.sh

resume checkpoint:
  /home/huoju/leask/runs/ii42-qa-m3c-rankneutral-top100-full-q128d256-b6000-v1/bm25sae_stagea_step6000.pt

continuation:
  start global step = 6000
  stop global step = 10000
  additional train steps = 4000
  batch = 384
  LR = 2e-5
  optimizer/scaler state = loaded from step6000
  optimizer LR = overridden to 2e-5 after loading state

save steps:
  6500,7000,7500,8000,8500,9000,9500,10000
```

Gate eval：

```text
script:
  scripts/run_qa_m3c_continue_gate_eval_gpu0_remote.sh

output:
  /home/huoju/leask/runs/ii42-qa-m3c-continue-gate-eval-v1/eval_summary.json

eval checkpoints:
  m1b_step3000
  m1b_step6000
  m3c_full_step6000
  m3c_cont_step6500..10000

surfaces:
  qa_heldout
  mix_dev_fullold

hard gate:
  against m1b_step3000:
    sae_model.hit@100 >= baseline on both surfaces
    sae_model.hit@50  >= baseline on both surfaces
```

停止规则：

```text
1. 如果 6500-10000 没有 checkpoint 通过 promotion gate，不再继续同一
   objective 堆步数。
2. 如果有 checkpoint 通过 promotion gate，再做 qa_dev / medium_dev /
   m2_large_dev 的 full cross-surface eval。
3. 如果只优于 m1b_step6000 但仍不过 m1b_step3000，则结论是 M3c continuation
   改善完整流程但未突破 saved-best，需要转 row-level diagnostic。
```

执行结果：

```text
training:
  status: completed
  started: 2026-06-26T15:37:12+00:00
  finished: 2026-06-26T16:05:53+00:00
  wall time: 28m41s
  log:
    /home/huoju/leask/logs/ii42_qa_m3c_rankneutral_top100_continue_gpu0_b10000_lr2e5_v1.log
  summary:
    /home/huoju/leask/runs/ii42-qa-m3c-rankneutral-top100-continue-q128d256-s6000-b10000-lr2e5-v1/bm25sae_stagea_summary.json
  steps: 10000
  examples: 3,837,345
  source_counts:
    document: 1,886,482
    query: 1,950,863
  saved checkpoints:
    6500,7000,7500,8000,8500,9000,9500,10000

eval:
  status: completed
  started: 2026-06-26T16:09:56+00:00
  finished: 2026-06-26T16:38:13+00:00
  wall time: 28m17s
  log:
    /home/huoju/leask/logs/ii42_qa_m3c_continue_gate_eval_gpu0_v1.log
  summary:
    /home/huoju/leask/runs/ii42-qa-m3c-continue-gate-eval-v1/eval_summary.json
  eval files: 22 / 22
```

Gate 结果：

```text
passed M3c continuation checkpoints:
  none

closest checkpoint:
  m3c_cont_step9500

failure mode:
  step9500 has positive hit@100 on both gate surfaces vs m1b_step3000,
  but still has small hit@50 regressions:
    qa_heldout:     -0.000160
    mix_dev_fullold:-0.000566
```

关键 checkpoint delta，相对 `m1b_step3000`：

```text
surface = qa_heldout

checkpoint          hit@100    hit@50     hit@20     hit@1      mrr@20
m3c_cont_step6500  -0.001037  -0.001756  +0.005506  -0.023063  -0.019138
m3c_cont_step8000  -0.000399  -0.001197  +0.004708  -0.012290  -0.012450
m3c_cont_step9500  +0.000080  -0.000160  +0.005506  -0.006703  -0.005984
m3c_cont_step10000 -0.000479  -0.001037  +0.004708  -0.010853  -0.008913

surface = mix_dev_fullold

checkpoint          hit@100    hit@50     hit@20     hit@1      mrr@20
m3c_cont_step6500  +0.000315  +0.000881  -0.001133  +0.006986  +0.005073
m3c_cont_step8000  +0.000063  +0.000252  -0.000315  +0.007490  +0.007126
m3c_cont_step9500  +0.000566  -0.000566  +0.000126  +0.005791  +0.005116
m3c_cont_step10000 +0.000441  +0.000000  +0.000252  -0.004783  -0.001441
```

关键 checkpoint delta，相对 `m1b_step6000`：

```text
surface = qa_heldout

checkpoint          hit@100    hit@50     hit@20     hit@1      mrr@20
m3c_cont_step6500  +0.000798  +0.000239  +0.007023  +0.015881  +0.002581
m3c_cont_step8000  +0.001436  +0.000798  +0.006225  +0.026654  +0.009269
m3c_cont_step9500  +0.001915  +0.001835  +0.007023  +0.032240  +0.015734
m3c_cont_step10000 +0.001357  +0.000958  +0.006225  +0.028090  +0.012806

surface = mix_dev_fullold

checkpoint          hit@100    hit@50     hit@20     hit@1      mrr@20
m3c_cont_step6500  +0.001574  +0.001070  +0.001636  +0.010448  +0.007053
m3c_cont_step8000  +0.001322  +0.000441  +0.002455  +0.010952  +0.009106
m3c_cont_step9500  +0.001825  -0.000378  +0.002895  +0.009252  +0.007096
m3c_cont_step10000 +0.001699  +0.000189  +0.003021  -0.001322  +0.000539
```

结论：

```text
1. Controlled continuation 证明 M3c 在完整流程口径下继续强于 m1b_step6000，
   尤其 step9500 在 qa_heldout 上明显优于 m1b_step6000。
2. 但它仍未通过 promotion gate：没有任何 checkpoint 同时不损伤
   m1b_step3000 的 hit@100 和 hit@50。
3. step9500 是最接近 saved-best 的点：hit@100 已经追平/超过，但 hit@50
   仍有极小负差。这说明继续训练主要在 top50 边界附近振荡，而不是形成
   稳定的新 Pareto 改善。
4. 按停止规则，不再继续同一 M3c objective 堆步数，也不启动 full
   cross-surface eval。
5. 下一步应转 row-level diagnostic：比较 m1b_step3000 与
   m3c_cont_step9500 的 top50 边界丢失/新增样本，判断 hit@50 负差来自
   哪些 family、query/document source 或候选边界形态。
```

## M3c Fixed Coverage From-Zero 0-10k

2026-06-26 追加问题：M3c 训练的基础 embedding stream 没有用完，但
hit-oriented coverage loss 历史上只加载 `coverage_max_rows=8192` 个
candidate rows，并且 loader 实际是 prefix 截断。这意味着 M3c 的 hit-oriented
信号长期只在一个小的静态 candidate bank 上反复采样，可能造成 top50 边界振荡。

修复内容：

```text
code:
  scripts/research_sae_m109_diffsae_aligned_train.py
  scripts/research_sae_m130_bm25sae_stage_a_pretrain.py
  scripts/run_qa1_stagea_a1_sparse_dot_ce_gpu0_remote.sh

changes:
  1. load_candidate_bank 增加 row_sampling:
       prefix      # historical behavior
       reservoir   # deterministic reservoir sample
       stratified  # source_family + row_category stratified sample
  2. load_candidate_bank 增加 stable hash shard 参数：
       sample_shard_index
       sample_shard_count
  3. Stage-A coverage train 增加 indexed doc bank：
       --coverage-indexed-doc-bank
     避免 materialize [rows, candidate_k, dim] 的巨大重复 doc tensor。
  4. Stage-A coverage train 增加 rotating shard：
       --coverage-rotate-shards
       --coverage-rotate-every
     训练过程中只保留一个 coverage shard 在内存中，按 step 切换。
```

新的并列实验：

```text
run:
  /home/huoju/leask/runs/ii42-qa-m3c-fixedcov-fromzero-q128d256-b10000-v1

script:
  scripts/run_qa_m3c_fixedcov_fromzero_q128d256_b10000_gpu0_remote.sh

important:
  from zero
  not resume / not continuation
  independent run for comparison with previous M3c full + continuation track

recipe:
  q128/d256
  batch = 384
  max_steps = 10000
  lr = 5e-5
  retrieval_k = 100
  coverage_recall = 0.25
  first_positive = 0.0

coverage:
  coverage_max_rows = 32768
  coverage_row_sampling = stratified
  coverage_indexed_doc_bank = true
  coverage_rotate_shards = 4
  coverage_rotate_every = 2500

save steps:
  500,1000,1500,2000,2500,3000,3500,4000,4500,5000,
  5500,6000,6500,7000,7500,8000,8500,9000,9500,10000
```

Gate eval：

```text
script:
  scripts/run_qa_m3c_fixedcov_gate_eval_gpu0_remote.sh

output:
  /home/huoju/leask/runs/ii42-qa-m3c-fixedcov-gate-eval-v1/eval_summary.json

eval checkpoints:
  m1b_step3000
  m1b_step6000
  m3c_cont_step9500
  m3c_fixed_step500..10000

surfaces:
  qa_heldout
  mix_dev_fullold

hard gate:
  against m1b_step3000:
    sae_model.hit@100 >= baseline on both surfaces
    sae_model.hit@50  >= baseline on both surfaces

comparison anchor:
  m3c_cont_step9500, the closest previous M3c checkpoint
```

验收标准：

```text
1. 训练必须从 0 开始，不能 resume。
2. coverage 日志必须显示：
     coverage_row_sampling=stratified
     coverage_indexed_doc_bank=1
     coverage_rotate_shards=4
     coverage_rotate_every=2500
3. 训练完成 10000 steps，并保存所有 500-step checkpoints。
4. gate eval 生成完整 summary。
5. 判断三件事：
     a. 是否超过 m1b_step6000；
     b. 是否通过 m1b_step3000 promotion gate；
     c. 是否超过上一轮最近点 m3c_cont_step9500。
```

执行结果：

```text
status:
  completed

train command:
  bash scripts/run_qa_m3c_fixedcov_fromzero_q128d256_b10000_gpu0_remote.sh

eval command:
  bash scripts/run_qa_m3c_fixedcov_gate_eval_gpu0_remote.sh

train session:
  ii42_qa_m3c_fixedcov_fromzero_gpu0_b10000_v1

eval session:
  ii42_qa_m3c_fixedcov_gate_eval_gpu0_v1

train output:
  /home/huoju/leask/runs/ii42-qa-m3c-fixedcov-fromzero-q128d256-b10000-v1

train log:
  /home/huoju/leask/logs/ii42_qa_m3c_fixedcov_fromzero_gpu0_b10000_v1.log

eval output:
  /home/huoju/leask/runs/ii42-qa-m3c-fixedcov-gate-eval-v1

eval summary:
  /home/huoju/leask/runs/ii42-qa-m3c-fixedcov-gate-eval-v1/eval_summary.json
```

训练确认：

```text
from zero:
  resume_checkpoint 为空；不是 continuation。

coverage:
  coverage_row_sampling = stratified
  coverage_indexed_doc_bank = 1
  coverage_rotate_shards = 4
  coverage_rotate_every = 2500

coverage shard rotation observed:
  step 2500: shard 0, rows 26183
  step 3000: shard 1, rows 26216
  step 5500: shard 2, rows 26140
  step 8000: shard 3, rows 25982

training:
  steps = 10000
  examples = 3,837,345
  source_counts = document 1,886,482 / query 1,950,863
  elapsed_seconds = 2680.10

checkpoints:
  500,1000,1500,2000,2500,3000,3500,4000,4500,5000,
  5500,6000,6500,7000,7500,8000,8500,9000,9500,10000

eval:
  46 / 46 eval JSON generated
```

Gate 结果：

```text
passed hard gate vs m1b_step3000:
  m3c_fixed_step3000
  m3c_fixed_step3500
  m3c_fixed_step4000
  m3c_fixed_step4500
  m3c_fixed_step5000
  m3c_fixed_step5500
  m3c_fixed_step6000
  m3c_fixed_step6500
  m3c_fixed_step7000
  m3c_fixed_step7500
  m3c_fixed_step8000
  m3c_fixed_step8500
  m3c_fixed_step9000
  m3c_fixed_step9500
  m3c_fixed_step10000

best among passed checkpoints by avg sae_model.mrr@20 on the two gate surfaces:
  m3c_fixed_step7000
  avg_mrr@20 = 0.770401
```

关键对比：

| checkpoint | gate vs m1b3000 | min d_hit@100 | min d_hit@50 | avg mrr@20 | avg d_mrr@20 vs m1b3000 | avg d_mrr@20 vs m1b6000 | avg d_mrr@20 vs m3c_cont9500 | avg d_hit@1 vs m1b3000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| m3c_fixed_step3000 | true | +0.000063 | +0.001636 | 0.769771 | -0.008589 | +0.003261 | -0.008154 | -0.010832 |
| m3c_fixed_step6000 | true | +0.000881 | +0.003588 | 0.764682 | -0.013678 | -0.001829 | -0.013244 | -0.023254 |
| m3c_fixed_step7000 best | true | +0.000944 | +0.002644 | 0.770401 | -0.007960 | +0.003890 | -0.007525 | -0.019706 |
| m3c_fixed_step8000 | true | +0.000755 | +0.002706 | 0.761070 | -0.017290 | -0.005441 | -0.016856 | -0.030049 |
| m3c_fixed_step9500 | true | +0.000378 | +0.001574 | 0.766851 | -0.011509 | +0.000340 | -0.011075 | -0.019835 |
| m3c_fixed_step10000 | true | +0.000479 | +0.001385 | 0.755457 | -0.022903 | -0.011054 | -0.022469 | -0.034709 |

Surface 绝对值：

| checkpoint | surface | hit@100 | hit@50 | mrr@20 | hit@1 |
|---|---|---:|---:|---:|---:|
| m1b_step3000 | qa_heldout | 0.991381 | 0.971910 | 0.724601 | 0.636900 |
| m1b_step3000 | mix_dev_fullold | 0.994650 | 0.983824 | 0.832119 | 0.775239 |
| m1b_step6000 | qa_heldout | 0.989546 | 0.969915 | 0.702883 | 0.597957 |
| m1b_step6000 | mix_dev_fullold | 0.993391 | 0.983635 | 0.830139 | 0.771777 |
| m3c_cont_step9500 | qa_heldout | 0.991461 | 0.971750 | 0.718617 | 0.630197 |
| m3c_cont_step9500 | mix_dev_fullold | 0.995216 | 0.983258 | 0.837235 | 0.781030 |
| m3c_fixed_step3000 | qa_heldout | 0.991780 | 0.973825 | 0.704720 | 0.614795 |
| m3c_fixed_step3000 | mix_dev_fullold | 0.994713 | 0.985461 | 0.834823 | 0.775680 |
| m3c_fixed_step7000 | qa_heldout | 0.993616 | 0.976538 | 0.710913 | 0.607055 |
| m3c_fixed_step7000 | mix_dev_fullold | 0.995594 | 0.986468 | 0.829889 | 0.765672 |
| m3c_fixed_step10000 | qa_heldout | 0.991860 | 0.975501 | 0.687140 | 0.578246 |
| m3c_fixed_step10000 | mix_dev_fullold | 0.995154 | 0.985209 | 0.823774 | 0.764476 |

结论：

```text
1. coverage bank 修复是有效的：从静态 prefix 小 bank 改成 stratified + rotating
   shard 后，M3c from-zero 训练在 hit@100 / hit@50 hard gate 上通过
   m1b_step3000。
2. 这解释了上一轮 M3c continuation 为什么卡在极小 hit@50 regressions：不是
   M3c objective 完全无效，而是旧 coverage sampling 只反复训练固定小 bank，
   对整体 gate surface 的 recall 边界覆盖不足。
3. fixedcov 的 recall 表现明显强于 m1b_step6000，也优于上一轮
   m3c_cont_step9500 的 hard-gate 结果；但它仍没有在排序上超过
   m1b_step3000，尤其 qa_heldout hit@1 / mrr@20 下降明显。
4. 因此 m3c_fixed_step7000 可以作为 recall-stage candidate checkpoint；
   是否提升为 canonical best，需要下一步在更完整 surface 上确认排序退化是否可接受，
   或进入单独 rank-stage 修复。
```

### M3c Fixed Coverage Recall Regression Diagnostic

2026-06-26 追加问题：只看 recall，`m3c_fixed_step10000` 相对
`m3c_fixed_step7000` 是否已经衰减？如果衰减，是否有固定 family / dataset
规律？

整体 7k -> 10k：

```text
avg hit@100: 0.994605 -> 0.993507  (-0.001098)
avg hit@50 : 0.981503 -> 0.980355  (-0.001148)
```

分 surface：

| surface | hit@100 7k | hit@100 10k | delta | hit@50 7k | hit@50 10k | delta |
|---|---:|---:|---:|---:|---:|---:|
| qa_heldout | 0.993616 | 0.991860 | -0.001756 | 0.976538 | 0.975501 | -0.001037 |
| mix_dev_fullold | 0.995594 | 0.995154 | -0.000441 | 0.986468 | 0.985209 | -0.001259 |

Group-level weighted contributors:

```text
qa_heldout hit@100 negative contributors:
  scidocs              rows=329   d=-0.021277  weighted=-0.000559
  hotpotqa             rows=2504  d=-0.002396  weighted=-0.000479
  cqadupstack          rows=2519  d=-0.001985  weighted=-0.000399
  climate-fever        rows=703   d=-0.007112  weighted=-0.000399

qa_heldout hit@50 negative contributors:
  scidocs              rows=329   d=-0.057751  weighted=-0.001516
  climate-fever        rows=703   d=-0.015647  weighted=-0.000878
  nfcorpus scientific  rows=142   d=-0.014085  weighted=-0.000160
  cqadupstack          rows=2519  d=-0.000794  weighted=-0.000160

mix_dev_fullold hit@100 negative contributors:
  nfcorpus scientific  rows=2990  d=-0.001672  weighted=-0.000315
  quora c6             rows=2546  d=-0.001178  weighted=-0.000189
  fiqa c6              rows=284   d=-0.010563  weighted=-0.000189
  fiqa entity          rows=811   d=-0.003699  weighted=-0.000189

mix_dev_fullold hit@50 negative contributors:
  nfcorpus scientific  rows=2990  d=-0.004013  weighted=-0.000755
  fiqa c6              rows=284   d=-0.028169  weighted=-0.000504
  fiqa entity          rows=811   d=-0.007398  weighted=-0.000378
  hotpotqa             rows=3160  d=-0.000317  weighted=-0.000063
```

Per-query candidate delta:

```text
command:
  scripts/research_sae_qa_candidate_delta_report.py

output:
  /home/huoju/leask/runs/ii42-qa-m3c-fixedcov-recall-regression-diagnostic-v1

log:
  /home/huoju/leask/logs/ii42_qa_m3c_fixedcov_recall_regression_delta_gpu0_v1.log

session:
  ii42_qa_m3c_fixedcov_recall_regression_delta_gpu0_v1

baseline:
  m3c_fixed_step7000

candidate:
  m3c_fixed_step10000

scorer:
  bm25_sae_model
```

Per-query result:

| surface | rows | top100 gain | top100 loss | top100 net | top50 gain | top50 loss | top50 net |
|---|---:|---:|---:|---:|---:|---:|---:|
| qa_heldout | 12,531 | 33 | 57 | -24 | 80 | 92 | -12 |
| mix_dev_fullold | 15,888 | 30 | 33 | -3 | 76 | 90 | -14 |

Family loss-gain：

| surface | family | top100 g/l/net | top100 loss-gain | top50 g/l/net | top50 loss-gain |
|---|---|---:|---:|---:|---:|
| qa_heldout | scidocs | 9/19/-10 | 10 | 10/26/-16 | 16 |
| qa_heldout | cqadupstack | 8/16/-8 | 8 | 13/21/-8 | 8 |
| qa_heldout | hotpotqa | 1/6/-5 | 5 | 13/6/+7 | -7 |
| qa_heldout | climate-fever | 12/15/-3 | 3 | 33/30/+3 | -3 |
| qa_heldout | nfcorpus scientific | 0/1/-1 | 1 | 1/2/-1 | 1 |
| mix_dev_fullold | quora c6 | 1/4/-3 | 3 | 2/1/+1 | -1 |
| mix_dev_fullold | fiqa c6 | 6/8/-2 | 2 | 13/19/-6 | 6 |
| mix_dev_fullold | nfcorpus scientific | 0/2/-2 | 2 | 0/11/-11 | 11 |
| mix_dev_fullold | nfcorpus c6 | 3/4/-1 | 1 | 5/1/+4 | -4 |
| mix_dev_fullold | hotpotqa | 2/2/0 | 0 | 17/21/-4 | 4 |
| mix_dev_fullold | fiqa entity | 13/11/+2 | -2 | 23/27/-4 | 4 |

Shard distribution check:

```text
coverage root:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted

rotation:
  steps 1-2500:     shard 0
  steps 2501-5000:  shard 1
  steps 5001-7500:  shard 2
  steps 7501-10000: shard 3

shard rows:
  shard0 = 26183
  shard1 = 26216
  shard2 = 26140
  shard3 = 25982

selected family shard counts:
  hotpotqa old       = [3364, 3297, 3447, 3406]
  nfcorpus scientific= [2874, 2952, 2898, 2847]
  fiqa c6            = [2690, 2604, 2594, 2688]
  fiqa entity        = [2586, 2402, 2364, 2407]
  climate-fever new  = [1520, 1539, 1483, 1458]
  cqadupstack new    = [922, 898, 893, 944]
  scidocs new        = [43, 58, 57, 47]
  quora              = not present in current train_weighted source_family labels
```

诊断结论：

```text
1. 10k 的 recall 回退是真实的，但幅度小；不是整体崩盘。
2. 回退不是均匀扩散，而是集中在固定 family/query 子集。
   qa_heldout top100 的 57 个 loss 只落在 5 个 family；
   top3 family 覆盖 87.7% loss。
3. qa_heldout 的稳定回退核心是 scidocs / cqadupstack；
   climate-fever / hotpotqa 主要是 top100 边界回退，top50 不一定净退。
4. mix_dev_fullold 的 top100 回退较弱，net 只有 -3；top50 回退主要来自
   nfcorpus / fiqa，另有少量 hotpotqa。
5. shard3 本身没有明显 family 分布塌陷。更可能的原因是：
     a. 后段继续优化 hit-oriented objective 时，边界容量被更强/更多的
        family 占用；
     b. scidocs 训练覆盖极小，只有 205 train rows，容易被挤出；
     c. quora 在当前 train_weighted 中缺少同名 replay rows，缺少保护；
     d. nfcorpus / fiqa 虽然训练量不小，但与其他 family 共享相似 sparse
        atoms，继续训练产生 cross-family interference。
6. 因此当前不应继续同一 M3c fixedcov 训练到更长步数；recall-stage 选择
   应停在 step7000。
```

可行解决方案：

```text
1. checkpoint selection:
   把 recall-stage best 从“最终 step”改为“global hit@100/hit@50 + family
   no-harm”的 early stopping。当前 best 是 m3c_fixed_step7000。

2. family guardrail:
   后续训练增加 family-level gate：
     - global hit@100 / hit@50 不低于 baseline；
     - scidocs / cqadupstack / nfcorpus / fiqa 等高风险 family 的 top50/top100
       loss-gain 不能超过阈值。

3. replay repair:
   在继续训练或下一轮 from-zero 中，对这几个回退 family 增加 replay：
     - scidocs: 扩充训练 rows，不只 205；
     - quora: 补回 c6_continuity/quora replay；
     - nfcorpus/fiqa: 增加 hard negative 边界 replay，而不是只增加普通 rows。

4. objective repair:
   coverage loss 保持 hit-oriented，但增加 per-family balanced coverage batch
   或 loss reweight，让每个 coverage update 中稳定包含高风险 family，避免
   后段被多数 family 梯度挤掉。

5. stop rule:
   若继续探索，应从 step7000 checkpoint 出发做短 probe，不再无约束跑到 10k；
   但为了保持可比性，新的正式实验仍应从 0 开始，并在 step6000-8000 区间
   做更密集 eval。
```

## M4a Family Guard Replay Probe

2026-06-26 追加决策：先做低成本方案 2，不增加 atom 容量，不改 q128/d256
active budget，只修训练数据 replay / row_weight / family guard。

目标：

```text
1. 验证 M3c fixedcov 的 7k -> 10k recall 回退是否可以通过 family replay
   和 row_weight 修复。
2. 保持 q128/d256、retrieval_k=100、coverage_recall=0.25、first_positive=0.0，
   使实验只检验训练数据/目标保护，不混入容量变化。
3. 训练必须 from zero 0-10k，不是 continuation。
```

新增脚本：

```text
build:
  scripts/research_sae_qa_build_family_guard_replay_root.py
  scripts/run_qa_m4a_familyguard_replay_build_remote.sh

train:
  scripts/run_qa_m4a_familyguard_fromzero_q128d256_b10000_gpu0_remote.sh

eval:
  scripts/run_qa_m4a_familyguard_gate_eval_gpu0_remote.sh

shared eval wrapper update:
  scripts/run_qa_m3c_fixedcov_gate_eval_gpu0_remote.sh
  added CHECKPOINT_PREFIX, default remains m3c_fixed
```

Build input/output：

```text
base_root:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted

output_root:
  /home/huoju/leask/runs/ii42-qa-m4a-familyguard-replay-v1/data/train_weighted
```

Replay/weight policy：

```text
row_weight boosts:
  scidocs       = 4.0
  cqadupstack   = 2.0
  climate-fever = 1.5
  nfcorpus      = 1.5
  fiqa          = 1.4
  hotpotqa      = 1.15

duplicate replay rows:
  scidocs       = 7 copies, min positive rank 0
  cqadupstack   = 1 copy,  min positive rank 20
  climate-fever = 1 copy,  min positive rank 20, max 2000 rows
  nfcorpus      = 1 copy,  min positive rank 20, max 1500 rows
  fiqa          = 1 copy,  min positive rank 20, max 2500 rows

notes:
  - quora is not present in current train_weighted source_family labels, so this
    build cannot directly repair quora without introducing new data.
  - Duplicate rows receive unique ids, so deterministic hash sharding can place
    them across coverage shards.
  - This changes row sampling probability for undercovered families, not only
    loss weight after sampling.
```

Training config：

```text
run:
  /home/huoju/leask/runs/ii42-qa-m4a-familyguard-fromzero-q128d256-b10000-v1

same as M3c fixedcov:
  q128/d256
  batch = 384
  max_steps = 10000
  lr = 5e-5
  retrieval_k = 100
  coverage_recall = 0.25
  first_positive = 0.0
  coverage_max_rows = 32768
  coverage_row_sampling = stratified
  coverage_indexed_doc_bank = true
  coverage_rotate_shards = 4
  coverage_rotate_every = 2500
```

Eval：

```text
output:
  /home/huoju/leask/runs/ii42-qa-m4a-familyguard-gate-eval-v1

checkpoint prefix:
  m4a_familyguard

surfaces:
  qa_heldout
  mix_dev_fullold

baselines:
  m1b_step3000
  m1b_step6000
  m3c_cont_step9500
```

验收判断：

```text
1. 先看 hard gate:
     hit@100 / hit@50 >= m1b_step3000 on both surfaces
2. 再看 M3c fixedcov 对照：
     - m4a step7000 是否不低于 m3c_fixed step7000 recall；
     - m4a step10000 是否减少或消除 7k -> 10k recall 回退；
     - 高风险 family 是否不再集中 loss。
3. 若 global recall 提升但 family loss 仍集中，则说明 replay 方向有效但
   guardrail 仍不够，需要下一轮 family-balanced coverage batch。
```

2026-06-26 执行结果：

```text
build session:
  ii42_qa_m4a_familyguard_replay_build_v1
build log:
  /home/huoju/leask/logs/ii42_qa_m4a_familyguard_replay_build_v1.log
build output:
  /home/huoju/leask/runs/ii42-qa-m4a-familyguard-replay-v1/data/train_weighted

build rows:
  base rows       = 104,521
  duplicated rows = 10,669
  final rows      = 115,190

duplicated rows by family:
  climate-fever = 2,000
  cqadupstack   = 3,234
  fiqa          = 2,500
  nfcorpus      = 1,500
  scidocs       = 1,435

training session:
  ii42_qa_m4a_familyguard_fromzero_gpu0_b10000_v1
training log:
  /home/huoju/leask/logs/ii42_qa_m4a_familyguard_fromzero_gpu0_b10000_v1.log
training output:
  /home/huoju/leask/runs/ii42-qa-m4a-familyguard-fromzero-q128d256-b10000-v1

training completed:
  from zero confirmed: init checkpoint empty
  max step = 10,000
  elapsed = 2704.93s
  pretrain samples = 3,837,345
  source counts = document 1,886,482 / query 1,950,863
  coverage shards = 4
  coverage rows per shard = 28,798 / 28,892 / 28,880 / 28,620
  no coverage shard hit coverage_max_rows=32768

eval session:
  ii42_qa_m4a_familyguard_gate_eval_gpu0_v1
eval log:
  /home/huoju/leask/logs/ii42_qa_m4a_familyguard_gate_eval_gpu0_v1.log
eval output:
  /home/huoju/leask/runs/ii42-qa-m4a-familyguard-gate-eval-v1
eval summary:
  /home/huoju/leask/runs/ii42-qa-m4a-familyguard-gate-eval-v1/eval_summary.json
evals:
  46 json files
```

Hard gate 结果：

```text
gate:
  sae_model.hit@100 and hit@50 must be >= m1b_step3000 on both gate surfaces

passed checkpoints:
  m4a_familyguard_step2500
  m4a_familyguard_step3500
  m4a_familyguard_step4000
  m4a_familyguard_step4500
  m4a_familyguard_step5000
  m4a_familyguard_step6000
  m4a_familyguard_step6500
  m4a_familyguard_step7000
  m4a_familyguard_step7500
  m4a_familyguard_step8000
  m4a_familyguard_step9000
  m4a_familyguard_step9500

notable failure:
  m4a_familyguard_step10000 does not pass because qa_heldout hit@100
  is below m1b_step3000 by -0.000878.
```

M4a vs M3c fixedcov overall recall/rank：

| checkpoint | avg hit@100 | avg hit@50 | avg hit@20 | avg hit@1 | avg mrr@20 |
|---|---:|---:|---:|---:|---:|
| m3c_fixed step7000 | 0.994605 | 0.981503 | 0.954121 | 0.686363 | 0.770401 |
| m3c_fixed step10000 | 0.993507 | 0.980355 | 0.954969 | 0.671361 | 0.755457 |
| m4a_familyguard step7000 | 0.994164 | 0.979985 | 0.955613 | 0.691474 | 0.770609 |
| m4a_familyguard step10000 | 0.992829 | 0.981173 | 0.951682 | 0.672242 | 0.760198 |

7k -> 10k delta：

| run | avg hit@100 delta | avg hit@50 delta | avg mrr@20 delta | avg hit@1 delta |
|---|---:|---:|---:|---:|
| m3c_fixed | -0.001098 | -0.001148 | -0.014944 | -0.015002 |
| m4a_familyguard | -0.001335 | +0.001188 | -0.010412 | -0.019232 |

Surface-level 7k -> 10k delta：

| run | surface | hit@100 delta | hit@50 delta | mrr@20 delta |
|---|---|---:|---:|---:|
| m3c_fixed | qa_heldout | -0.001756 | -0.001037 | -0.023773 |
| m3c_fixed | mix_dev_fullold | -0.000441 | -0.001259 | -0.006114 |
| m4a_familyguard | qa_heldout | -0.001915 | +0.001117 | -0.025371 |
| m4a_familyguard | mix_dev_fullold | -0.000755 | +0.001259 | +0.004547 |

Family-level finding：

```text
M4a did not remove top100 recall regression.

Compared with M3c fixedcov:
  - some previously weak/guarded families improved, e.g. qa_heldout
    climate-fever 7k->10k hit@100 changed from M3c -0.007112 to
    M4a +0.004267, and qa_heldout scientific_biomedical_technical/nfcorpus
    changed from M3c -0.007042 to M4a +0.007042.
  - losses shifted to other families, e.g. qa_heldout scidocs still lost
    -0.018237 hit@100, qa_heldout cqadupstack lost -0.002382 hit@100,
    mix_dev_fullold c6_continuity/fiqa lost -0.021127 hit@100, and
    mix_dev_fullold entity_finance/fiqa lost -0.004932 hit@100.
  - hit@50 improved while hit@100 regressed, which means some positives moved
    upward inside the admitted set, but other positives fell out of top100.
```

当前判断：

```text
1. 低成本 family replay / row_weight 不是 sufficient fix。
   它能改变损益分布，但没有把 7k -> 10k 的 top100 recall 回退消除。

2. 这更像训练目标和采样 proxy 的问题，而不是已经证明的 atom 容量不足。
   证据是 M4a 的 final coverage_recall loss 更低、neighbor_overlap 更高，
   但 gate recall 没有更好，说明训练 proxy 和真实 gate recall 脱钩。

3. 容量不足仍然可能存在，但本实验没有直接证明。若是纯容量不足，family
   replay 不应只把损失从 climate-fever/nfcorpus 转移到 scidocs/cqadupstack/fiqa；
   当前更强的解释是固定 q128/d256 active budget 下，coverage_recall 的 listwise
   proxy 在多 family 分布上存在竞争，过训练后会重分配 admission margin。

4. 因此下一步不应继续堆同一 objective 的步数。若要继续提升 recall，优先实验：
   - family-balanced coverage mini-batch / per-family quota；
   - explicit no-harm/admission preservation loss for top100；
   - group-aware checkpoint selection by hit@100/hit@50, not final train loss；
   - 之后再单独测试 atom capacity increase，作为容量假设的 controlled ablation。
```

## M4b/M4c Training-Method Fix Probes

2026-06-26 追加决策：先做两个训练方式实验，不增加 atom 容量，继续保持
q128/d256、M3c fixedcov 0-10k from-zero 可比口径。

共同基线：

```text
base recipe:
  M3c fixedcov from-zero

train root:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted

shared config:
  q128/d256
  batch = 384
  max_steps = 10000
  lr = 5e-5
  retrieval_k = 100
  coverage_recall = 0.25
  first_positive = 0.0
  coverage_max_rows = 32768
  coverage_row_sampling = stratified
  coverage_indexed_doc_bank = true
  coverage_rotate_shards = 4
  coverage_rotate_every = 2500
  save checkpoints every 500 steps
```

M4b：family-balanced coverage batch

```text
intent:
  Make each coverage loss batch sample source_family uniformly, then sample
  rows uniformly within that family. This tests whether the 7k->10k recall
  loss is caused by per-step family imbalance, even after stratified coverage
  shard loading.

new train option:
  --coverage-batch-sampling family_balanced

train wrapper:
  scripts/run_qa_m4b_familybalanced_fromzero_q128d256_b10000_gpu0_remote.sh

train output:
  /home/huoju/leask/runs/ii42-qa-m4b-familybalanced-fromzero-q128d256-b10000-v1

eval wrapper:
  scripts/run_qa_m4b_familybalanced_gate_eval_gpu0_remote.sh

eval output:
  /home/huoju/leask/runs/ii42-qa-m4b-familybalanced-gate-eval-v1

checkpoint prefix:
  m4b_familybalanced
```

M4c：top100 admission no-harm

```text
intent:
  Add a direct admission preservation loss. For rows whose source positive
  is already within top100 candidate rank, require the positive score to beat
  the current model's top100 negative boundary.

loss:
  relu(score_boundary_negative_top100 + margin - max_positive_score)

default probe weight:
  weight_coverage_admission_noharm = 0.10

new train options:
  --weight-coverage-admission-noharm
  --coverage-admission-k 100
  --coverage-admission-margin 0.0
  --coverage-admission-source-rank-k 100

train wrapper:
  scripts/run_qa_m4c_admission_noharm_fromzero_q128d256_b10000_gpu0_remote.sh

train output:
  /home/huoju/leask/runs/ii42-qa-m4c-admission-noharm-fromzero-q128d256-b10000-v1

eval wrapper:
  scripts/run_qa_m4c_admission_noharm_gate_eval_gpu0_remote.sh

eval output:
  /home/huoju/leask/runs/ii42-qa-m4c-admission-noharm-gate-eval-v1

checkpoint prefix:
  m4c_admission
```

验收标准：

```text
1. 必须 from-zero，不接受 continuation 对照。
2. hard gate:
     hit@100 / hit@50 >= m1b_step3000 on qa_heldout and mix_dev_fullold
3. 主比较：
     - 7k -> 10k avg hit@100 是否不再回退；
     - best avg hit@100 是否 >= m3c_fixed step7000；
     - family hit@100 loss 是否减少，而不是从一个 family 转移到另一个。
4. 辅助比较：
     hit@50、hit@20、mrr@20、hit@1 只作为排序/头部退化 guardrail；
     当前阶段优先 recall admission，不因轻微 rank 退化否决 recall 改进。
```

### M4b 执行结果

2026-06-27 UTC 完成。

```text
train session:
  ii42_qa_m4b_familybalanced_fromzero_gpu0_b10000_v1

train log:
  /home/huoju/leask/logs/ii42_qa_m4b_familybalanced_fromzero_gpu0_b10000_v1.log

train output:
  /home/huoju/leask/runs/ii42-qa-m4b-familybalanced-fromzero-q128d256-b10000-v1

eval session:
  ii42_qa_m4b_familybalanced_gate_eval_gpu0_v1

eval log:
  /home/huoju/leask/logs/ii42_qa_m4b_familybalanced_gate_eval_gpu0_v1.log

eval output:
  /home/huoju/leask/runs/ii42-qa-m4b-familybalanced-gate-eval-v1

eval summary:
  /home/huoju/leask/runs/ii42-qa-m4b-familybalanced-gate-eval-v1/eval_summary.json
```

M4b 训练和 eval 均已完成：

```text
train checkpoints = 20 / 20
train summary = bm25sae_stagea_summary.json
eval json files = 46 / 46
```

M4b hard gate：

```text
gate:
  sae_model.hit@100 and hit@50 must be >= m1b_step3000 on both gate surfaces

passed checkpoints:
  m4b_familybalanced_step6500
  m4b_familybalanced_step7000
  m4b_familybalanced_step7500
  m4b_familybalanced_step8000
  m4b_familybalanced_step8500
  m4b_familybalanced_step9000
  m4b_familybalanced_step9500
  m4b_familybalanced_step10000
```

M4b vs M3c/M4a overall recall/rank：

| checkpoint | avg hit@100 | avg hit@50 | avg hit@20 | avg mrr@20 | avg hit@1 |
|---|---:|---:|---:|---:|---:|
| m3c_fixed step7000 | 0.994605 | 0.981503 | 0.954121 | 0.770401 | 0.686363 |
| m4a_familyguard step7000 | 0.994164 | 0.979985 | 0.955613 | 0.770609 | 0.691474 |
| m4b_familybalanced step7000 | 0.994708 | 0.981002 | 0.954607 | 0.767375 | 0.681938 |
| m3c_fixed step10000 | 0.993507 | 0.980355 | 0.954969 | 0.755457 | 0.671361 |
| m4a_familyguard step10000 | 0.992829 | 0.981173 | 0.951682 | 0.760198 | 0.672242 |
| m4b_familybalanced step10000 | 0.993643 | 0.980455 | 0.953591 | 0.779147 | 0.696900 |

M4b 10k - 7k：

| surface | hit@100 | hit@50 | hit@20 | mrr@20 | hit@1 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | -0.000692 | +0.001699 | -0.000755 | +0.004684 | +0.005665 |
| qa_heldout | -0.001436 | -0.002793 | -0.001277 | +0.018860 | +0.024260 |

M4b best by avg hit@100：

| checkpoint | avg hit@100 | avg hit@50 | avg hit@20 | avg mrr@20 | avg hit@1 |
|---|---:|---:|---:|---:|---:|
| m4b_familybalanced step7000 | 0.994708 | 0.981002 | 0.954607 | 0.767375 | 0.681938 |
| m4b_familybalanced step9500 | 0.994057 | 0.980903 | 0.954101 | 0.772262 | 0.693871 |
| m4b_familybalanced step8000 | 0.994009 | 0.981429 | 0.954426 | 0.771776 | 0.689134 |
| m4b_familybalanced step7500 | 0.993849 | 0.980882 | 0.955201 | 0.778015 | 0.699397 |
| m4b_familybalanced step5500 | 0.993831 | 0.980354 | 0.955019 | 0.773834 | 0.695741 |

M4b 判断：

```text
1. family-balanced coverage batch 没有消除 7k -> 10k top100 recall 回退。
   avg hit@100 从 0.994708 降到 0.993643，qa_heldout hit@100 单独下降
   0.001436。
2. M4b step7000 的 avg hit@100 略高于 M3c step7000，但 avg hit@50、
   mrr@20、hit@1 不优于 M3c step7000。
3. M4b step10000 的 mrr@20 / hit@1 明显高于 M3c/M4a step10000，
   说明后段训练不是纯粹失效，而是把一部分 top100 recall margin
   转移到了头部排序。
4. 因此 M4b 支持“训练方式造成 recall/rank 取舍”的解释，但不是足够修复。
   下一步继续看 M4c admission no-harm 是否能更直接保护 top100 admission。
```

### M4c 执行结果

2026-06-27 UTC 完成。

```text
train session:
  ii42_qa_m4c_admission_noharm_fromzero_gpu0_b10000_v1

train log:
  /home/huoju/leask/logs/ii42_qa_m4c_admission_noharm_fromzero_gpu0_b10000_v1.log

train output:
  /home/huoju/leask/runs/ii42-qa-m4c-admission-noharm-fromzero-q128d256-b10000-v1

eval session:
  ii42_qa_m4c_admission_noharm_gate_eval_gpu0_v1

eval log:
  /home/huoju/leask/logs/ii42_qa_m4c_admission_noharm_gate_eval_gpu0_v1.log

eval output:
  /home/huoju/leask/runs/ii42-qa-m4c-admission-noharm-gate-eval-v1

eval summary:
  /home/huoju/leask/runs/ii42-qa-m4c-admission-noharm-gate-eval-v1/eval_summary.json
```

M4c 训练和 eval 均已完成：

```text
train checkpoints = 20 / 20
train summary = bm25sae_stagea_summary.json
eval json files = 46 / 46
GPU0 = free after completion
```

M4c hard gate：

```text
gate:
  sae_model.hit@100 and hit@50 must be >= m1b_step3000 on both gate surfaces

passed checkpoints:
  m4c_admission_step3500
  m4c_admission_step4000
  m4c_admission_step5000
  m4c_admission_step5500
  m4c_admission_step6500
  m4c_admission_step7500
  m4c_admission_step8000
  m4c_admission_step10000
```

M4c vs M3c/M4a/M4b overall recall/rank：

| checkpoint | avg hit@100 | avg hit@50 | avg hit@20 | avg mrr@20 | avg hit@1 |
|---|---:|---:|---:|---:|---:|
| m3c_fixed step7000 | 0.994605 | 0.981503 | 0.954121 | 0.770401 | 0.686363 |
| m4b_familybalanced step7000 | 0.994708 | 0.981002 | 0.954607 | 0.767375 | 0.681938 |
| m4c_admission step7000 | 0.993520 | 0.982542 | 0.955069 | 0.757136 | 0.673648 |
| m3c_fixed step10000 | 0.993507 | 0.980355 | 0.954969 | 0.755457 | 0.671361 |
| m4a_familyguard step10000 | 0.992829 | 0.981173 | 0.951682 | 0.760198 | 0.672242 |
| m4b_familybalanced step10000 | 0.993643 | 0.980455 | 0.953591 | 0.779147 | 0.696900 |
| m4c_admission step10000 | 0.993860 | 0.980468 | 0.954924 | 0.766803 | 0.688535 |

M4c 10k - 7k：

| surface | hit@100 | hit@50 | hit@20 | mrr@20 | hit@1 |
|---|---:|---:|---:|---:|---:|
| mix_dev_fullold | +0.000441 | -0.001196 | +0.000189 | +0.003105 | +0.005035 |
| qa_heldout | +0.000239 | -0.002953 | -0.000479 | +0.016228 | +0.024739 |

M4c best by avg hit@100：

| checkpoint | avg hit@100 | avg hit@50 | avg hit@20 | avg mrr@20 | avg hit@1 |
|---|---:|---:|---:|---:|---:|
| m4c_admission step10000 | 0.993860 | 0.980468 | 0.954924 | 0.766803 | 0.688535 |
| m4c_admission step3500 | 0.993860 | 0.980463 | 0.951163 | 0.767271 | 0.689116 |
| m4c_admission step6000 | 0.993822 | 0.980829 | 0.953503 | 0.766988 | 0.682757 |
| m4c_admission step8000 | 0.993803 | 0.981270 | 0.953579 | 0.767779 | 0.686139 |
| m4c_admission step4000 | 0.993801 | 0.978950 | 0.953017 | 0.769736 | 0.693713 |

M4c training loss diagnostic：

```text
train events = 21
admission_noharm nonzero events = 0

late sample examples:
  step7000  admission_loss=0.000000 margin=-5.085089 eligible=0.875
  step8000  admission_loss=0.000000 margin=-3.550054 eligible=1.000
  step10000 admission_loss=0.000000 margin=-5.804739 eligible=0.875
```

M4c 判断：

```text
1. M4c 没有出现 M3c/M4a/M4b 那种 7k -> 10k avg hit@100 回退。
   avg hit@100 从 0.993520 升到 0.993860，两个 gate surface 都是正向。
2. 但 M4c 的绝对 top100 peak 低于 M3c step7000 和 M4b step7000：
      M3c step7000 = 0.994605
      M4b step7000 = 0.994708
      M4c best      = 0.993860
3. 当前 admission no-harm loss 没有真正施力。21 个训练事件里该 loss
   从未大于 0，说明“已经在 top100 内的 positive 必须压过 top100 boundary”
   这个 hinge 对当前 sampled rows 太容易满足。
4. 因此 M4c 不能证明 admission no-harm 方向无效；只能证明当前这个
   inactive hinge 版本不足以提升 peak recall。它更像是轻微改变训练轨迹，
   让 10k 稳定一些，但没有把 top100 上限推高。
```

### M4b/M4c 小结

```text
1. M4b 说明单纯 family-balanced coverage batch 不是充分修复。
   它能拿到当前 M4 系列最高 avg hit@100 step7000，但 10k 仍回退。
2. M4c 说明当前 top100 no-harm hinge 太弱或触发条件太窄。
   它让 10k 不再回退，但没有超过 M3c/M4b 的 7k recall peak。
3. 这两组结果共同支持：
     - 问题更像 objective / gradient allocation 的取舍；
     - 不是简单数据配比或 batch family balance 能完全解决；
     - 若继续优化 hit@100，应设计会实际触发的 admission/boundary loss。
4. 下一轮如果继续做 training-method fix，应优先改 admission loss：
     - 覆盖 positive 当前不在 top100 的 rows；
     - 对 near-boundary rows 加正 margin；
     - 或直接优化 positive 与 top100/top50 boundary hard negatives 的 pairwise
       margin，而不是只保护 already admitted rows。
```

## M5 Recall-First Training-Method Experiments

2026-06-27 追加决策：基于 M4b/M4c 结果，继续做 4 个训练方式实验。
目标不是先追求 rank，而是尽量解决 top100 / top50 recall 的后段取舍。

共同基线：

```text
base recipe:
  M3c fixedcov from-zero

train root:
  /home/huoju/leask/runs/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted

shared config:
  q128/d256
  batch = 384
  max_steps = 10000
  lr = 5e-5 unless explicitly changed
  retrieval_k = 100
  coverage_recall = 0.25
  first_positive = 0.0
  coverage_max_rows = 32768
  coverage_row_sampling = stratified
  coverage_indexed_doc_bank = true
  coverage_rotate_shards = 4
  coverage_rotate_every = 2500
  save checkpoints every 500 steps
```

共同验收：

```text
1. 必须 from-zero，除 M5.3 staged phase-2 明确从 phase-1 recall checkpoint
   继续外，其余不接受 continuation 对照。
2. hard gate:
     hit@100 / hit@50 >= m1b_step3000 on qa_heldout and mix_dev_fullold
3. 主比较：
     - best avg hit@100 是否超过 M4b step7000 = 0.994708；
     - 7k -> 10k avg hit@100 是否不再回退；
     - qa_heldout hit@100 是否不再集中回退。
4. 辅助比较：
     hit@50、hit@20、mrr@20、hit@1 作为 guardrail；
     当前阶段轻微 rank 退化不否决 recall 改进。
```

### M5.1 Active Boundary Loss

目的：

```text
M4c 的 no-harm hinge 没有触发，因为它只保护 already admitted rows，
且 margin=0。M5.1 改成会实际施力的 boundary loss：

  positive score >= top100 negative boundary + positive margin

覆盖 rows:
  source_rank_k = 0  # all rows, not only positive_index < 100

初始参数：
  weight_coverage_admission_noharm = 0.05
  coverage_admission_k = 100
  coverage_admission_margin = 4.0
  coverage_admission_source_rank_k = 0

预期：
  admission loss 在训练事件中必须非零；
  若仍不触发，则 margin 继续加大或切换到 top50 boundary。
```

输出：

```text
train wrapper:
  scripts/run_qa_m5a_active_boundary_fromzero_q128d256_b10000_gpu0_remote.sh

train output:
  /home/huoju/leask/runs/ii42-qa-m5a-active-boundary-fromzero-q128d256-b10000-v1

eval wrapper:
  scripts/run_qa_m5a_active_boundary_gate_eval_gpu0_remote.sh

eval output:
  /home/huoju/leask/runs/ii42-qa-m5a-active-boundary-gate-eval-v1

checkpoint prefix:
  m5a_active_boundary
```

2026-06-27 启动状态：

```text
train session:
  ii42_qa_m5a_active_boundary_fromzero_gpu0_b10000_v1

train log:
  /home/huoju/leask/logs/ii42_qa_m5a_active_boundary_fromzero_gpu0_b10000_v1.log

initial mechanism check:
  step1    admission_loss = 0.151502
  step1000 admission_loss = 0.012751

interpretation:
  active boundary loss is actually firing, unlike M4c where
  admission_noharm stayed zero for all train events.
```

2026-06-27 完成状态：

```text
train output:
  /home/huoju/leask/runs/ii42-qa-m5a-active-boundary-fromzero-q128d256-b10000-v1

train summary:
  /home/huoju/leask/runs/ii42-qa-m5a-active-boundary-fromzero-q128d256-b10000-v1/bm25sae_stagea_summary.json

gate eval output:
  /home/huoju/leask/runs/ii42-qa-m5a-active-boundary-gate-eval-v1

gate eval summary:
  /home/huoju/leask/runs/ii42-qa-m5a-active-boundary-gate-eval-v1/eval_summary.json

eval json files:
  46
```

训练内 dev-proxy 观察：

```text
step6000:
  hit@100 = 0.994873
  hit@50  = 0.985352
  hit@1   = 0.786377
  mrr@20  = 0.847433
  admission_loss = 0.356950

step9500:
  hit@100 = 0.995361
  hit@50  = 0.987061
  hit@1   = 0.786621
  mrr@20  = 0.844507
  admission_loss = 0.244531

step10000:
  hit@100 = 0.994873
  hit@50  = 0.986816
  hit@1   = 0.777100
  mrr@20  = 0.838121
  admission_loss = 0.584679
```

gate eval 关键结果：

```text
baseline m1b_step3000:
  mix_dev_fullold hit@100 = 0.994650, hit@50 = 0.983824, mrr@20 = 0.832119
  qa_heldout      hit@100 = 0.991381, hit@50 = 0.971910, mrr@20 = 0.724601

anchor m3c_cont_step9500:
  mix_dev_fullold hit@100 = 0.995216, hit@50 = 0.983258, mrr@20 = 0.837235
  qa_heldout      hit@100 = 0.991461, hit@50 = 0.971750, mrr@20 = 0.718617

M5a step10000:
  hard gate vs m1b_step3000 = pass
  mix_dev_fullold hit@100 = 0.995028, hit@50 = 0.986468, mrr@20 = 0.833065
  qa_heldout      hit@100 = 0.992499, hit@50 = 0.974623, mrr@20 = 0.717709

M5a best avg hit@100:
  step6000 avg hit@100 = 0.993948
    mix_dev_fullold hit@100 = 0.994839
    qa_heldout      hit@100 = 0.993057

M5a best min-delta hit@100 vs m3c_cont_step9500:
  step5500 min delta = +0.000126
    mix_dev_fullold hit@100 = 0.995342
    qa_heldout      hit@100 = 0.992419
```

解释：

```text
1. active-boundary 机制有效，admission loss 在训练中持续触发；
2. 多数 3000 步后的 checkpoint 通过 hit@100/hit@50 no-harm gate vs
   m1b_step3000；
3. M5a step10000 的 qa_heldout hit@100 / hit@50 明显高于
   m1b_step3000，但 mrr@20 低于 m1b_step3000；
4. 与更强的 m3c_cont_step9500 相比，M5a 只有很小的 hit@100 优势，
   且 rank/mrr 不稳；
5. 结论：M5.1 是有效的 recall-first 候选，但不是整体最佳 checkpoint。
   M5.3 若使用 M5.1，应优先把 step5500 / step6000 / step10000 作为
   phase-1 recall checkpoint 候选，而不是直接使用训练末尾。
```

### M5.2 Recall Memory / Anti-Forgetting

目的：

```text
把 M3c/M4b 的 best-recall checkpoint 当作 recall memory teacher。
训练中加入能保护 historical-hit rows 的约束，避免后段训练把这些 positive
推出 top100。

teacher candidates:
  M4b step7000 as primary recall-memory teacher
  M3c step7000 as secondary reference if needed

机制：
  先构建 memory replay root：
    - 只从 train candidate rows 中选 teacher hit@100 的 rows，避免 eval 泄漏；
    - 优先 near-boundary rows，而不是 trivial hit rows；
    - 对这些 rows 生成 teacher pairwise preferences：
        positive_index vs teacher top100/top50 boundary hard negatives
  再用现有 coverage_old_pairwise loss 或新增 memory pairwise loss 训练。
```

输出：

```text
memory build wrapper:
  scripts/run_qa_m5b_recall_memory_build_remote.sh

memory root:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-v1/data/train_weighted

train wrapper:
  scripts/run_qa_m5b_recall_memory_fromzero_q128d256_b10000_gpu0_remote.sh

train output:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1

eval wrapper:
  scripts/run_qa_m5b_recall_memory_gate_eval_gpu0_remote.sh

eval output:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-gate-eval-v1

checkpoint prefix:
  m5b_recall_memory
```

2026-06-27 build 完成状态：

```text
build session:
  ii42_qa_m5b_recall_memory_build_gpu0_v1

build log:
  /home/huoju/leask/logs/ii42_qa_m5b_recall_memory_build_gpu0_v1.log

memory root:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-v1/data/train_weighted

memory summary:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-v1/data/train_weighted/recall_memory_summary.json

training-data marker:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-v1/data/train_weighted/TRAINING_DATA_DO_NOT_DELETE.md

base rows    = 104,521
memory rows  = 12,000
total rows   = 116,521
teacher      = M4b family-balanced step7000
teacher ckpt = /home/huoju/leask/runs/ii42-qa-m4b-familybalanced-fromzero-q128d256-b10000-v1/bm25sae_stagea_step7000.pt
include teacher misses = false
max pairs per row = 4
memory row weight = 3.0
```

执行修正：

```text
第一次 build wrapper 在远端 host script 中依赖 tmux 继承
TEACHER_CHECKPOINT，触发 set -u unbound variable。

已修正：
  scripts/run_qa_m5b_recall_memory_build_remote.sh
  scripts/run_qa_m5d_dynamic_hardneg_mine_remote.sh

修正方式：
  host script 生成时显式写入 REMOTE_ROOT / REPO_ROOT /
  TEACHER_CHECKPOINT / OUTPUT_ROOT 等变量，避免 tmux 环境继承不完整。
```

2026-06-27 train 启动状态：

```text
train session:
  ii42_qa_m5b_recall_memory_fromzero_gpu0_b10000_v1

train output:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1

initial event:
  step1 hit@100 = 0.993652
  step1 hit@50  = 0.981934
  step1 mrr@20  = 0.838577
  step1 loss_coverage_old_pairwise = 0.0

note:
  step1 未采到 memory pairwise rows 仍可能为 0；需要看 500/1000
  之后 old_pairwise 是否触发。
```

2026-06-27 train 完成状态：

```text
train output:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1

train summary:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_summary.json

step500:
  hit@100 = 0.992676
  hit@50  = 0.980957
  mrr@20  = 0.838996
  loss_coverage_old_pairwise = 1.283527

step1000:
  hit@100 = 0.995117
  hit@50  = 0.985352
  mrr@20  = 0.837573
  loss_coverage_old_pairwise = 0.189141

step6000:
  hit@100 = 0.996094
  hit@50  = 0.988281
  mrr@20  = 0.842245
  loss_coverage_old_pairwise = 0.010403

step9000:
  hit@100 = 0.996582
  hit@50  = 0.986572
  mrr@20  = 0.837537
  loss_coverage_old_pairwise = 0.015859

step10000:
  hit@100 = 0.995117
  hit@50  = 0.987793
  mrr@20  = 0.833119
  loss_coverage_old_pairwise = 0.085697
```

训练内解释：

```text
1. memory pairwise loss 已实际触发，不是空转；
2. dev-proxy hit@100 峰值出现在 step9000 = 0.996582；
3. step10000 相比 step9000 回退，但仍高于 M5.1 step10000 的训练内
   hit@100；
4. 是否真的改善 qa_heldout / mix_dev_fullold，需要 gate eval 判断。
```

2026-06-27 gate eval 完成状态：

```text
gate eval output:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-gate-eval-v1

gate eval summary:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-gate-eval-v1/eval_summary.json

eval json files:
  46
```

gate eval 关键结果：

```text
baseline m1b_step3000:
  mix_dev_fullold hit@100 = 0.994650, hit@50 = 0.983824, mrr@20 = 0.832119
  qa_heldout      hit@100 = 0.991381, hit@50 = 0.971910, mrr@20 = 0.724601

anchor m3c_cont_step9500:
  mix_dev_fullold hit@100 = 0.995216, hit@50 = 0.983258, mrr@20 = 0.837235
  qa_heldout      hit@100 = 0.991461, hit@50 = 0.971750, mrr@20 = 0.718617

M5b step9000:
  hard gate vs m1b_step3000 = pass
  mix_dev_fullold hit@100 = 0.995468, hit@50 = 0.987349, mrr@20 = 0.831735
  qa_heldout      hit@100 = 0.993536, hit@50 = 0.973905, mrr@20 = 0.707996

M5b step10000:
  hard gate vs m1b_step3000 = pass
  mix_dev_fullold hit@100 = 0.995091, hit@50 = 0.986531, mrr@20 = 0.830863
  qa_heldout      hit@100 = 0.992259, hit@50 = 0.976299, mrr@20 = 0.708483

M5b best avg hit@100:
  step9000 avg hit@100 = 0.994502
    min delta vs m1b_step3000 = +0.000818
    min delta vs m3c_cont_step9500 = +0.000252
```

解释：

```text
1. M5b recall-memory 比 M5a active-boundary 更适合作为 recall-first
   phase-1 起点；
2. M5b step9000 在 qa_heldout / mix_dev_fullold 两个 surface 上都超过
   m1b_step3000 和 m3c_cont_step9500 的 hit@100；
3. 代价是 rank/mrr 明显降低，尤其 qa_heldout mrr@20 = 0.707996；
4. 结论：M5.3 staged phase-2 应优先从 M5b step9000 继续，
   目标是小步 rank refinement，同时用 recall guardrail 保住
   step9000 的 hit@100/hit@50。
```

### M5.3 Staged Recall Then Rank

目的：

```text
把 recall 和 rank 分离：
  phase 1: from-zero recall-first 训练到 best hit@100 checkpoint；
  phase 2: 从 phase-1 best checkpoint 做低 LR rank/ordering refinement，
           同时加 recall guardrail loss。

phase 1:
  复用 M5.1 或 M4b 中 best recall 的设置，优先选择实际 eval 结果最好的
  recall checkpoint。

phase 2 初始参数：
  resume checkpoint = M5b step9000
  lr = 1e-5
  global max_steps = 12000  # 9000 -> 12000, 3000 continuation steps
  coverage_recall 保持开启
  active boundary / memory loss 保持开启
  rank-oriented loss 只小权重加入，避免再次牺牲 hit@100
```

输出：

```text
phase-2 train wrapper:
  scripts/run_qa_m5c_staged_rank_guarded_continue_q128d256_gpu0_remote.sh

phase-2 output:
  /home/huoju/leask/runs/ii42-qa-m5c-staged-rank-guarded-continue-q128d256-v1

eval wrapper:
  scripts/run_qa_m5c_staged_rank_guarded_gate_eval_gpu0_remote.sh

eval output:
  /home/huoju/leask/runs/ii42-qa-m5c-staged-rank-guarded-gate-eval-v1

checkpoint prefix:
  m5c_staged
```

2026-06-27 启动配置：

```text
phase-1 selected checkpoint:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt

reason:
  M5b step9000 is current best recall checkpoint on gate eval:
    avg hit@100 = 0.994502
    min delta hit@100 vs m1b_step3000 = +0.000818
    min delta hit@100 vs m3c_cont_step9500 = +0.000252

train wrapper:
  scripts/run_qa_m5c_staged_rank_guarded_continue_q128d256_gpu0_remote.sh

train session:
  ii42_qa_m5c_staged_rank_guarded_continue_gpu0_v1

train output:
  /home/huoju/leask/runs/ii42-qa-m5c-staged-rank-guarded-continue-q128d256-v1

train log:
  /home/huoju/leask/logs/ii42_qa_m5c_staged_rank_guarded_continue_gpu0_v1.log

phase-2 settings:
  lr = 1e-5
  max_steps = 12000
  no_resume_skip_batches = true
  save steps = 9500,10000,10500,11000,11500,12000
  weight_coverage_recall = 0.20
  weight_coverage_old_pairwise = 0.05
  weight_coverage_admission_noharm = 0.03
  coverage_admission_margin = 4.0
  coverage_admission_source_rank_k = 0
  weight_first_positive = 0.03
  weight_coverage_complement_ce = 0.0
  weight_coverage_dense_kl = 0.0

eval wrapper:
  scripts/run_qa_m5c_staged_rank_guarded_gate_eval_gpu0_remote.sh
```

执行修正：

```text
第一次 M5c continuation 使用默认 resume skip，会为保持历史 batch
顺序跳过 checkpoint global_step=9000 个 batch。由于 memory root 很大，
这个 skip 需要逐条读取大量 JSON embedding，成本过高，且未产生
checkpoint。

已修正：
  scripts/research_sae_m130_bm25sae_stage_a_pretrain.py
    新增 --no-resume-skip-batches
  scripts/run_qa1_stagea_a1_sparse_dot_ce_gpu0_remote.sh
    新增 RESUME_SKIP_BATCHES 控制，默认保持旧行为
  scripts/run_qa_m5c_staged_rank_guarded_continue_q128d256_gpu0_remote.sh
    设置 RESUME_SKIP_BATCHES=0

旧 session:
  ii42_qa_m5c_staged_rank_guarded_continue_gpu0_v1
  无 checkpoint 产出后停止。

有效 session:
  同名 session 重新启动，日志显示 resume_skip_batches=0。
```

2026-06-27 训练进度：

```text
step9500:
  hit@100 = 0.995117
  hit@50  = 0.987793
  hit@1   = 0.763184
  mrr@20  = 0.827648
  loss_first_positive = 1.524558
  loss_coverage_old_pairwise = 0.050103
  loss_coverage_admission_noharm = 0.164315

step10000:
  hit@100 = 0.994873
  hit@50  = 0.986572
  hit@1   = 0.772705
  mrr@20  = 0.835095

step10500:
  hit@100 = 0.995361
  hit@50  = 0.987793
  hit@1   = 0.767334
  mrr@20  = 0.830227

step11000:
  hit@100 = 0.996094
  hit@50  = 0.986328
  hit@1   = 0.770508
  mrr@20  = 0.833929

step11500:
  hit@100 = 0.995361
  hit@50  = 0.987061
  hit@1   = 0.776367
  mrr@20  = 0.838090

step12000:
  hit@100 = 0.994385
  hit@50  = 0.988037
  hit@1   = 0.778320
  mrr@20  = 0.840987
  loss_first_positive = 1.347150
  loss_coverage_old_pairwise = 0.044097
  loss_coverage_admission_noharm = 0.381968
```

训练内解释：

```text
1. rank-oriented 小步训练有效提高了 dev-proxy mrr@20：
   9500 = 0.827648 -> 12000 = 0.840987；
2. 但 hit@100 在 step12000 降到 0.994385，低于 M5b step9000
   训练内峰值；
3. 是否可接受必须看 gate eval，尤其 qa_heldout hit@100 是否仍保持
   M5b step9000 的 recall 优势。
```

2026-06-27 gate eval 完成状态：

```text
gate eval output:
  /home/huoju/leask/runs/ii42-qa-m5c-staged-rank-guarded-gate-eval-v1

gate eval summary:
  /home/huoju/leask/runs/ii42-qa-m5c-staged-rank-guarded-gate-eval-v1/eval_summary.json

eval json files:
  20
```

gate eval 关键结果：

```text
phase-1 anchor M5b step9000:
  mix_dev_fullold hit@100 = 0.995468, hit@50 = 0.987349, mrr@20 = 0.831735
  qa_heldout      hit@100 = 0.993536, hit@50 = 0.973905, mrr@20 = 0.707996

M5c step11000:
  hard gate vs m1b_step3000 = pass
  phase1 hit@100 no-harm vs M5b step9000 = fail
  mix_dev_fullold hit@100 = 0.994713, hit@50 = 0.984454, mrr@20 = 0.830506
  qa_heldout      hit@100 = 0.992578, hit@50 = 0.974304, mrr@20 = 0.701410

M5c step12000:
  hard gate vs m1b_step3000 = fail
  phase1 hit@100 no-harm vs M5b step9000 = fail
  mix_dev_fullold hit@100 = 0.993769, hit@50 = 0.985020, mrr@20 = 0.836549
  qa_heldout      hit@100 = 0.992818, hit@50 = 0.974224, mrr@20 = 0.708105

best avg hit@100 among M5c:
  step10000 avg hit@100 = 0.993751
  min delta hit@100 vs M5b step9000 = -0.000944

best avg mrr@20 among M5c:
  step12000 avg mrr@20 = 0.772327
  avg delta mrr@20 vs M5b step9000 = +0.002461
  min delta hit@100 vs M5b step9000 = -0.001699
```

解释：

```text
1. M5c 达到了阶段目标的一半：rank/mrr 可以被小步 first-positive
   refinement 推高；
2. 但没有守住 phase-1 recall，所有 M5c checkpoint 的 hit@100 都低于
   M5b step9000；
3. step11000 虽通过 m1b_step3000 hard gate，但相对 M5b step9000
   已经损失 recall；
4. 结论：M5c 不能作为 recall-first best checkpoint。排序阶段应独立
   留到下一阶段，当前继续以 M5b step9000 作为 recall 最强样本。
```

### M5.4 Dynamic Hard-Negative Mining

目的：

```text
固定 candidate rows 只能看到静态 hard negatives。M5.4 周期性用当前或
teacher checkpoint 重新挖：
  - 把 positive 挤出 top100 的 negatives；
  - top100/top50 boundary false competitors；
  - 高风险 family 的 near-boundary rows。

第一版先不做在线 mining，避免训练脚本复杂化。采用 offline dynamic mining：
  1. 使用当前 recall 最强 teacher 对 train candidate rows 打分；
  2. 生成 mined candidate root，保留 hard negatives 和 boundary metadata；
  3. from-zero 训练时混合 base root + mined root。
```

输出：

```text
mining wrapper:
  scripts/run_qa_m5d_dynamic_hardneg_mine_remote.sh

mined root:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-v1/data/train_weighted

train wrapper:
  scripts/run_qa_m5d_dynamic_hardneg_fromzero_q128d256_b10000_gpu0_remote.sh

train output:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-fromzero-q128d256-b10000-v1

eval wrapper:
  scripts/run_qa_m5d_dynamic_hardneg_gate_eval_gpu0_remote.sh

eval output:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-gate-eval-v1

checkpoint prefix:
  m5d_dynamic_hardneg
```

2026-06-27 启动决策：

```text
teacher checkpoint:
  /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt

reason:
  M5b step9000 is current strongest recall checkpoint after M5.1/M5.2/M5.3:
    avg hit@100 = 0.994502 on gate surfaces
    phase1 hit@100 no-harm target for later rank stage

note:
  M5d mining 只使用 train candidate rows，不使用 dev/heldout rows，避免
  eval leakage。
```

2026-06-27 mining 完成状态：

```text
mining session:
  ii42_qa_m5d_dynamic_hardneg_mine_gpu0_v1

mining log:
  /home/huoju/leask/logs/ii42_qa_m5d_dynamic_hardneg_mine_gpu0_v1.log

mined root:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-v1/data/train_weighted

summary:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-v1/data/train_weighted/recall_memory_summary.json

training-data marker:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-v1/data/train_weighted/TRAINING_DATA_DO_NOT_DELETE.md

base rows = 104,521
mined/memory rows = 16,000
total rows = 120,521
include_teacher_misses = true
max_pairs_per_row = 6
teacher = M5b step9000
```

2026-06-27 M5D 训练完成状态：

```text
train session:
  ii42_qa_m5d_dynamic_hardneg_fromzero_gpu0_b10000_v1

train log:
  /home/huoju/leask/logs/ii42_qa_m5d_dynamic_hardneg_fromzero_gpu0_b10000_v1.log

train output:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-fromzero-q128d256-b10000-v1

summary:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-fromzero-q128d256-b10000-v1/bm25sae_stagea_summary.json

completed checkpoint:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-fromzero-q128d256-b10000-v1/bm25sae_stagea_step10000.pt
```

训练内 dev-proxy 观察：

```text
step7500:
  hit@100 = 0.995361
  hit@50  = 0.989014
  mrr@20  = 0.838878

step8000:
  hit@100 = 0.996338
  hit@50  = 0.987793
  mrr@20  = 0.845591

step9000:
  hit@100 = 0.994385
  hit@50  = 0.987793
  mrr@20  = 0.844722

step10000:
  hit@100 = 0.995605
  hit@50  = 0.987061
  mrr@20  = 0.849054
```

训练内曲线显示 step8000 是 hit@100 峰值，step10000 的 rank/mrr
更高但 hit@100 已低于 step8000。这和前面观察到的后段 recall
回退/波动一致，因此最终判断必须依赖 gate eval。

2026-06-27 M5D gate eval 完成状态：

```text
eval session:
  ii42_qa_m5d_dynamic_hardneg_gate_eval_gpu0_v1

eval log:
  /home/huoju/leask/logs/ii42_qa_m5d_dynamic_hardneg_gate_eval_gpu0_v1.log

eval output:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-gate-eval-v1

summary:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-gate-eval-v1/eval_summary.json

json count:
  46 single eval json + 1 eval_summary.json
```

相对旧 hard gate `m1b_step3000`：

```text
pass checkpoint:
  m5d_step7500
  m5d_step8000
  m5d_step10000

fail checkpoint:
  m5d_step500..7000
  m5d_step8500
  m5d_step9000
  m5d_step9500
```

关键 checkpoint gate metrics（sae_model）：

```text
M5b step9000 current recall anchor:
  qa_heldout:
    hit@100 = 0.993536
    hit@50  = 0.973905
    mrr@20  = 0.707996
  mix_dev_fullold:
    hit@100 = 0.995468
    hit@50  = 0.987349
    mrr@20  = 0.831735
  avg hit@100 = 0.994502

M5D step8000:
  qa_heldout:
    hit@100 = 0.992738  delta vs M5b step9000 = -0.000798
    hit@50  = 0.975820  delta vs M5b step9000 = +0.001915
    mrr@20  = 0.714481  delta vs M5b step9000 = +0.006485
  mix_dev_fullold:
    hit@100 = 0.995594  delta vs M5b step9000 = +0.000126
    hit@50  = 0.986090  delta vs M5b step9000 = -0.001259
    mrr@20  = 0.836997  delta vs M5b step9000 = +0.005261
  avg hit@100 = 0.994166

M5D step10000:
  qa_heldout:
    hit@100 = 0.992738  delta vs M5b step9000 = -0.000798
    hit@50  = 0.976059  delta vs M5b step9000 = +0.002155
    mrr@20  = 0.709810  delta vs M5b step9000 = +0.001813
  mix_dev_fullold:
    hit@100 = 0.994965  delta vs M5b step9000 = -0.000503
    hit@50  = 0.985335  delta vs M5b step9000 = -0.002014
    mrr@20  = 0.839974  delta vs M5b step9000 = +0.008239
  avg hit@100 = 0.993851
```

M5.4 验收结论：

```text
1. Dynamic hard-negative 机制有效：训练和 gate eval 都有非空信号，
   且 step7500 / step8000 / step10000 能通过旧 hard gate
   m1b_step3000。

2. 但 M5D 没有超过当前 recall best M5b step9000：
   - M5D 最强 avg hit@100 是 step8000 = 0.994166；
   - M5b step9000 avg hit@100 = 0.994502；
   - M5D step8000 的 qa_heldout hit@100 低于 M5b；
   - M5D step8000 的 mix_dev_fullold hit@50 低于 M5b；
   - M5D step10000 的两个 surface hit@100 都低于 M5b。

3. M5D 的主要收益偏向排序/rank：
   - step8000 两个 surface 的 mrr@20 都高于 M5b step9000；
   - step10000 的 mix_dev_fullold mrr@20 明显高于 M5b step9000；
   - 但这些 MRR 收益伴随 hit@100 / hit@50 的 surface-level 取舍。

4. 当前 recall-first best 不更新：
   keep M5b step9000 as current recall-best checkpoint.

5. M5D 可作为后续 rank-stage 候选参考，但不能作为 recall-first
   promotion checkpoint。
```

执行顺序：

```text
1. M5.1 active boundary:
     no build step; lowest-cost; immediately tests whether active boundary
     objective can remove 7k->10k recall regression.

2. M5.2 recall memory:
     only after M5.1 starts/runs; build memory root, then from-zero train.

3. M5.3 staged:
     depends on M5.1/M5.2 best recall checkpoint; do not start before those
     eval summaries exist.

4. M5.4 dynamic hard-negative:
     depends on at least one strong teacher checkpoint from M4b/M5.1/M5.2.
```

### M5.5 Recall-First Followups After M5D

2026-06-27 decision:

```text
User priority:
  keep focusing on recall, not rank.

Skip:
  M5B + M5D-lite mixture.
  Reason: mixing a small amount of M5D rows into M5B is less diagnostic than
  directly fixing what made M5D close-but-not-better.

Run, in order:
  M5E: recall-only dynamic hard-negative mining
  M5F: per-family balanced dynamic hard-negative mining
  M5G: recall-gate selection report
  M5H: lower rank component / old-pairwise-off training
```

Rationale from M5D:

```text
M5D was the closest post-M5b candidate:
  best avg hit@100 = M5D step8000 = 0.994166
  M5b step9000 avg hit@100 = 0.994502

M5D failure pattern:
  - MRR improved on several checkpoints;
  - hit@100 / hit@50 did not beat M5b step9000 on both surfaces;
  - mined rows were heavily skewed toward FIQA-related families;
  - only 206 of 16,000 mined rows were teacher miss@100 rows.

Inference:
  M5D touched the right boundary cases, but the data/loss recipe still
  contains too much rank-oriented pressure and too much family skew.
```

M5E recall-only:

```text
mine wrapper:
  scripts/run_qa_m5e_recall_only_hardneg_mine_remote.sh

train wrapper:
  scripts/run_qa_m5e_recall_only_hardneg_fromzero_q128d256_b10000_gpu0_remote.sh

eval wrapper:
  scripts/run_qa_m5e_recall_only_hardneg_gate_eval_gpu0_remote.sh

data root:
  /home/huoju/leask/runs/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted

train output:
  /home/huoju/leask/runs/ii42-qa-m5e-recall-only-hardneg-fromzero-q128d256-b10000-v1

eval output:
  /home/huoju/leask/runs/ii42-qa-m5e-recall-only-hardneg-gate-eval-v1

mining filter:
  teacher positive rank >= 51

purpose:
  remove mostly top20/top10 rank-only rows and keep rows that can affect
  hit@50 / hit@100.
```

M5F family-balanced:

```text
mine wrapper:
  scripts/run_qa_m5f_familybalanced_hardneg_mine_remote.sh

train wrapper:
  scripts/run_qa_m5f_familybalanced_hardneg_fromzero_q128d256_b10000_gpu0_remote.sh

eval wrapper:
  scripts/run_qa_m5f_familybalanced_hardneg_gate_eval_gpu0_remote.sh

data root:
  /home/huoju/leask/runs/ii42-qa-m5f-familybalanced-hardneg-v1/data/train_weighted

train output:
  /home/huoju/leask/runs/ii42-qa-m5f-familybalanced-hardneg-fromzero-q128d256-b10000-v1

eval output:
  /home/huoju/leask/runs/ii42-qa-m5f-familybalanced-hardneg-gate-eval-v1

mining cap:
  max_memory_rows_per_family = 1200

purpose:
  test whether M5D recall gap came from mined-row family skew rather than
  hard-negative mining itself.
```

M5G recall-gate selection:

```text
report script:
  scripts/research_sae_qa_recall_gate_report.py

anchor:
  M5b step9000

purpose:
  rank candidate checkpoints by recall-first criteria:
    - avg hit@100
    - min hit@100 delta vs M5b step9000
    - min hit@50 delta vs M5b step9000
  not by MRR and not only by old m1b_step3000 gate.
```

M5H old-pairwise-off:

```text
train wrapper:
  scripts/run_qa_m5h_rankloss_off_fromzero_q128d256_b10000_gpu0_remote.sh

eval wrapper:
  scripts/run_qa_m5h_rankloss_off_gate_eval_gpu0_remote.sh

data root:
  /home/huoju/leask/runs/ii42-qa-m5d-dynamic-hardneg-v1/data/train_weighted

train output:
  /home/huoju/leask/runs/ii42-qa-m5h-rankloss-off-fromzero-q128d256-b10000-v1

eval output:
  /home/huoju/leask/runs/ii42-qa-m5h-rankloss-off-gate-eval-v1

loss change:
  weight_coverage_old_pairwise = 0.0

purpose:
  test whether M5D's close-but-not-better recall came from the old-teacher
  pairwise rank component pulling capacity into top-k ordering.
```

2026-06-27 execution completed:

```text
All M5.5 followups completed:
  M5E mining + train + gate eval
  M5F mining + train + gate eval
  M5H train + gate eval
  M5G combined recall-gate report

Final report:
  /home/huoju/leask/runs/ii42-qa-m5-recall-followups-v1/recall_gate_report.json
  /home/huoju/leask/runs/ii42-qa-m5-recall-followups-v1/recall_gate_report.md

All tmux sessions exited.
GPU0 idle after completion.
```

M5E mining result:

```text
data root:
  /home/huoju/leask/runs/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted

base_rows = 104,521
memory_rows = 631
total rows = 105,152

rank_bucket_memory_rows:
  51-100 = 425
  >100   = 206

top memory families:
  c6_continuity:fiqa = 149
  hotpotqa = 131
  c6_continuity:nfcorpus = 79
  fever = 68
```

M5E 结论：

```text
Recall-only filter 确实移除了大部分 rank-only rows，但可用样本太少：
  only 631 memory rows out of 104,521 base rows

Gate eval:
  only m5e_recall_only_step5500 passed old m1b_step3000 gate

Best vs M5b step9000:
  checkpoint = m5e_recall_only_step5500
  avg hit@100 = 0.993568
  min delta hit@100 vs M5b = -0.001995
  min delta hit@50  vs M5b = -0.002895
  recall_noharm_vs_M5b = false

Interpretation:
  The direct hit@50/hit@100 failure set is too small to train a stronger
  global recall model by itself.
```

M5F mining result:

```text
data root:
  /home/huoju/leask/runs/ii42-qa-m5f-familybalanced-hardneg-v1/data/train_weighted

base_rows = 104,521
memory_rows = 16,000
total rows = 120,521
max_memory_rows_per_family = 1,200

rank_bucket_memory_rows:
  <=20   = 14,500
  21-50  = 869
  51-100 = 425
  >100   = 206

top families were capped at 1,200 rows, which removed M5D's extreme FIQA
dominance but still left most mined rows in <=20 rank-oriented buckets.
```

M5F 结论：

```text
Gate eval:
  old m1b_step3000 gate passed by:
    step6500
    step7500
    step8000
    step8500
    step9000
    step9500

Best vs M5b step9000:
  checkpoint = m5f_familybalanced_step9500
  avg hit@100 = 0.994028
  min delta hit@100 vs M5b = -0.000629
  min delta hit@50  vs M5b = +0.000080
  recall_noharm_vs_M5b = false

Surface details:
  qa_heldout:
    hit@100 = 0.993217  delta = -0.000319
    hit@50  = 0.973985  delta = +0.000080
    mrr@20  = 0.709784  delta = +0.001787
  mix_dev_fullold:
    hit@100 = 0.994839  delta = -0.000629
    hit@50  = 0.988104  delta = +0.000755
    mrr@20  = 0.833439  delta = +0.001704

Interpretation:
  Family balancing is the strongest new followup. It fixes hit@50 and improves
  mrr slightly, but still misses M5b on hit@100.
```

M5H result:

```text
train output:
  /home/huoju/leask/runs/ii42-qa-m5h-rankloss-off-fromzero-q128d256-b10000-v1

eval output:
  /home/huoju/leask/runs/ii42-qa-m5h-rankloss-off-gate-eval-v1

Gate eval:
  old m1b_step3000 gate passed by:
    step5000
    step6500
    step7500
    step8500
    step9500

Best vs M5b step9000:
  checkpoint = m5h_rankloss_off_step8500
  avg hit@100 = 0.993956
  min delta hit@100 vs M5b = -0.000692
  min delta hit@50  vs M5b = -0.001259
  recall_noharm_vs_M5b = false

Interpretation:
  Turning off old-pairwise does not solve the recall gap. The issue is not
  mainly the explicit old-teacher pairwise term; it is the mined data mixture
  and the limited number of true recall-error rows.
```

Combined M5.5 recall-gate ranking:

```text
Anchor:
  M5b step9000
  avg hit@100 = 0.994502

Top candidates by avg hit@100:
  1. M5D step8000:
       avg hit@100 = 0.994166
       min delta hit@100 vs M5b = -0.000798
       min delta hit@50  vs M5b = -0.001259
       recall_noharm_vs_M5b = false

  2. M5F step9500:
       avg hit@100 = 0.994028
       min delta hit@100 vs M5b = -0.000629
       min delta hit@50  vs M5b = +0.000080
       recall_noharm_vs_M5b = false

  3. M5H step8500:
       avg hit@100 = 0.993956
       min delta hit@100 vs M5b = -0.000692
       min delta hit@50  vs M5b = -0.001259
       recall_noharm_vs_M5b = false

  4. M5E step5500:
       avg hit@100 = 0.993568
       min delta hit@100 vs M5b = -0.001995
       min delta hit@50  vs M5b = -0.002895
       recall_noharm_vs_M5b = false
```

M5.5 overall conclusion:

```text
1. No followup exceeded M5b step9000 under recall-first gate.

2. M5E proves true recall-error rows are scarce:
     only 631 rows have teacher positive rank >= 51.
   This is too little signal to move the full model globally.

3. M5F is the most useful new signal:
     family balancing narrows the gap and fixes hit@50,
     but does not recover hit@100.

4. M5H rejects the hypothesis that old-pairwise alone caused the M5D recall
   ceiling. Removing it did not beat M5b.

5. Current best remains:
     /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt

6. If continuing recall-first, the next plausible direction is not another
   global hard-negative loss tweak. It should either:
     - create more true recall-error rows from additional data/eval families;
     - oversample/weight the 51-100 and >100 buckets much more aggressively;
     - use family-specific routing/checkpoint selection instead of forcing one
       global checkpoint to dominate every surface.
```

### M6 Recall-First Followups

2026-06-27 decision:

```text
Goal:
  Continue improving recall-first behavior after M5.5, with M5b step9000 as
  the hard anchor. The primary metrics remain hit@100 and hit@50 on the two
  gate surfaces:
    - qa_heldout
    - mix_dev_fullold

Current recall-best anchor:
  checkpoint:
    /home/huoju/leask/runs/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt
  qa_heldout:
    hit@100 = 0.993536
    hit@50  = 0.973905
    mrr@20  = 0.707996
  mix_dev_fullold:
    hit@100 = 0.995468
    hit@50  = 0.987349
    mrr@20  = 0.831735
  avg hit@100 = 0.994502

Hard acceptance:
  A checkpoint can replace M5b step9000 only if it improves or ties both
  surfaces on hit@100 and hit@50, with avg hit@100 above 0.994502.

Soft acceptance:
  A run is useful if it gives a clear diagnostic direction even without
  replacing M5b, especially:
    - stable hit@100 gain on one surface without large loss on the other;
    - family-specific gains that support routing;
    - evidence that larger active capacity changes the recall ceiling.
```

M6 execution order:

```text
M6A: recall-bucket oversampling
  Question:
    Were the M5E true recall-error rows too diluted to affect training?
  Change:
    Use M5E recall-only mined root, keep base rows, duplicate the 631
    recall-memory rows to 16,000 rows, and set memory row_weight >= 6.0.
  Data build:
    script:
      scripts/run_qa_m6a_recall_bucket_oversample_build_remote.sh
    input:
      /home/huoju/leask/runs/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted
    output:
      /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted
  Training:
    script:
      scripts/run_qa_m6a_recall_bucket_oversample_fromzero_q128d256_b10000_gpu0_remote.sh
    output:
      /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-fromzero-q128d256-b10000-v1
  Gate eval:
    script:
      scripts/run_qa_m6a_recall_bucket_oversample_gate_eval_gpu0_remote.sh
    output:
      /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-gate-eval-v1

M6C: routing diagnostic
  Question:
    Are gains/losses concentrated enough by family/query that checkpoint
    routing could improve recall without forcing one global checkpoint?
  Change:
    No training. Compare candidate checkpoints against M5b step9000 with
    per-query and per-family hit/rank deltas.
  Initial candidates:
    - M5D step8000
    - M5F step9500
    - M5H step8500
  Later rerun:
    Add M6A/M6D/M6E best checkpoints after their gate evals finish.
  Script:
    scripts/run_qa_m6c_routing_diagnostic_gpu0_remote.sh
  Output:
    /home/huoju/leask/runs/ii42-qa-m6c-routing-diagnostic-v1

M6D: threshold-focused objective
  Question:
    Does the recall regression come from optimizing teacher ordering instead
    of top-100 admission?
  Change:
    Use M6A oversampled data, turn old-pairwise off, and increase
    admission-noharm weight.
  Training:
    script:
      scripts/run_qa_m6d_threshold_focused_fromzero_q128d256_b10000_gpu0_remote.sh
    output:
      /home/huoju/leask/runs/ii42-qa-m6d-threshold-focused-fromzero-q128d256-b10000-v1
  Gate eval:
    script:
      scripts/run_qa_m6d_threshold_focused_gate_eval_gpu0_remote.sh
    output:
      /home/huoju/leask/runs/ii42-qa-m6d-threshold-focused-gate-eval-v1

M6E: active-capacity probe
  Question:
    Is the remaining recall ceiling partly caused by insufficient active
    sparse capacity rather than only data/loss balance?
  Change:
    Use M6A oversampled data, FEATURE_K=192, coverage q192/d384.
  Training:
    script:
      scripts/run_qa_m6e_capacity_q192d384_fromzero_b10000_gpu0_remote.sh
    output:
      /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1
  Gate eval:
    script:
      scripts/run_qa_m6e_capacity_q192d384_gate_eval_gpu0_remote.sh
    output:
      /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-gate-eval-v1

M6B: more true recall-error rows from additional leakage-safe sources
  Question:
    Is 631 true recall-error rows simply too small, even after oversampling?
  Constraint:
    Inventory sources first. Do not mine from BEIR/MTEB test qrels or any
    diagnostic-only split. Only use leakage-safe train/development roots whose
    provenance can be verified.
  Action:
    Start with inventory only while M6A/M6C/M6D/M6E run. If the inventory finds
    safe sources, create a larger recall-memory root and train it as a later M6B
    run.

Execution policy:
  - GPU0 only.
  - Long data/training/eval tasks run in detached tmux sessions.
  - Keep all derived training/eval directories with DO_NOT_DELETE marker files.
  - Do not delete checkpoints.
```

M6A build status:

```text
Completed:
  2026-06-27 17:33 UTC

Command:
  bash scripts/run_qa_m6a_recall_bucket_oversample_build_remote.sh

Log:
  /home/huoju/leask/logs/ii42_qa_m6a_recall_bucket_oversample_build_v1.log

Output root:
  /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted

Summary:
  base rows            = 104,521
  input memory rows    = 631
  oversampled memory   = 16,000
  total rows           = 120,521
  row_weight floor     = 6.0 for oversampled memory rows

Oversampled recall buckets:
  51-100 = 10,770
  >100   = 5,230

Marker:
  TRAINING_DATA_DO_NOT_DELETE.md exists in the output root.
```

M6A training status:

```text
Started:
  2026-06-27 17:34 UTC

Command:
  bash scripts/run_qa_m6a_recall_bucket_oversample_fromzero_q128d256_b10000_gpu0_remote.sh

Tmux:
  ii42_qa_m6a_recall_bucket_oversample_fromzero_gpu0_b10000_v1

Log:
  /home/huoju/leask/logs/ii42_qa_m6a_recall_bucket_oversample_fromzero_gpu0_b10000_v1.log

Output:
  /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-fromzero-q128d256-b10000-v1

Config check:
  from-zero = true
  max_steps = 10,000
  batch_size = 384
  lr = 5.0e-5
  feature_k = 96
  retrieval_k = 100
  coverage_active = q128/d256
  weight_coverage_recall = 0.25
  weight_coverage_old_pairwise = 0.05
  weight_coverage_admission_noharm = 0.03
  coverage_admission_margin = 4.0
```

M6A completed status:

```text
Completed:
  2026-06-27

Train output:
  /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-fromzero-q128d256-b10000-v1

Gate eval output:
  /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-gate-eval-v1

Gate eval summary:
  /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-gate-eval-v1/eval_summary.json

Health:
  step10000 checkpoint exists.
  training summary exists.
  gate eval generated 46 eval JSON files.
  no Traceback / ERROR / RuntimeError / CUDA OOM found in train or eval logs.

Script hard gate vs m1b_step3000 passed by:
  step4000
  step4500
  step5000
  step5500
  step6000
  step6500
  step7000
  step9500

M5b step9000 anchor:
  qa_heldout:
    hit@100 = 0.993536055
    hit@50  = 0.973904729
  mix_dev_fullold:
    hit@100 = 0.995468259
    hit@50  = 0.987348914
  avg hit@100 = 0.994502

M6A best by avg hit@100:
  checkpoint = m6a_recall_bucket_oversample_step5500
  avg hit@100 = 0.993986
  avg hit@50  = 0.980810
  min delta hit@100 vs M5b = -0.000718
  min delta hit@50  vs M5b = -0.001070
  recall_noharm_vs_M5b = false

M6A best by avg hit@50:
  checkpoint = m6a_recall_bucket_oversample_step7000
  avg hit@100 = 0.993664
  avg hit@50  = 0.981045
  min delta hit@100 vs M5b = -0.001676
  min delta hit@50  vs M5b = -0.000441
  recall_noharm_vs_M5b = false

M6A conclusion:
  Oversampling the 631 true recall-error rows gives a positive shift versus
  M5E and remains useful diagnostically, but it does not beat M5b step9000.
  The result supports the dilution hypothesis only partially: stronger replay
  helps, but duplicate rows alone do not create enough new recall information.
```

M6B inventory status:

```text
Completed:
  2026-06-27

Output:
  /home/huoju/leask/runs/ii42-qa-m6b-source-inventory-v1/inventory_summary.md
  /home/huoju/leask/runs/ii42-qa-m6b-source-inventory-v1/inventory_summary.json

Recommended usable candidates:
  - M2 large leakage-safe source-doc train roots
  - M5F family-balanced hardneg train_weighted
  - P2/P2A leakage-safe missing-family train roots

Excluded candidates:
  - M310B official-test roots
  - all-test eval smoke roots
  - heldout/autopsy/gate-eval/per-query diagnostic roots

Main risks:
  - Some derived train_weighted roots have candidate_rows only and lack
    docs/queries/qrels sidecars.
  - M6A is an M5E oversample and provides no additional unique true rows.

Decision:
  Inventory is sufficient to start later M6B mining after M6C/M6D/M6E, using
  M5F pre-cap / source-doc leakage-safe train roots first.
```

M6C routing diagnostic status:

```text
Completed:
  2026-06-27 20:21 UTC

Command:
  CANDIDATE_SPECS='m5d_step8000=...,m5f_step9500=...,m5h_step8500=...,m6a_step5500=...,m6a_step7000=...' \
    FORCE=1 bash scripts/run_qa_m6c_routing_diagnostic_gpu0_remote.sh

Log:
  /home/huoju/leask/logs/ii42_qa_m6c_routing_diagnostic_gpu0_v1.log

Output:
  /home/huoju/leask/runs/ii42-qa-m6c-routing-diagnostic-v1

Surfaces:
  qa_heldout rows = 12,531
  mix_dev_fullold rows = 15,888

Overall per-query delta vs M5b step9000, scorer=sae_model:
  qa_heldout:
    M5D step8000: hit@100 gain/loss/net = 48/58/-10, hit@50 net = +24
    M5F step9500: hit@100 gain/loss/net = 46/50/-4,  hit@50 net = +1
    M5H step8500: hit@100 gain/loss/net = 54/59/-5,  hit@50 net = +15
    M6A step5500: hit@100 gain/loss/net = 42/51/-9,  hit@50 net = +18
    M6A step7000: hit@100 gain/loss/net = 45/66/-21, hit@50 net = +16

  mix_dev_fullold:
    M5D step8000: hit@100 gain/loss/net = 32/30/+2,  hit@50 net = -20
    M5F step9500: hit@100 gain/loss/net = 32/42/-10, hit@50 net = +12
    M5H step8500: hit@100 gain/loss/net = 27/38/-11, hit@50 net = -20
    M6A step5500: hit@100 gain/loss/net = 33/38/-5,  hit@50 net = -17
    M6A step7000: hit@100 gain/loss/net = 39/39/0,   hit@50 net = -7

Family routing upper bound:
  qa_heldout:
    recall-first family oracle net = +11 hit@100, +17 hit@50
    strict switch only if hit@100 > 0 and hit@50 >= 0:
      +10 hit@100, +13 hit@50
      only strong switch = M5F on long_tail_stackexchange:cqadupstack

  mix_dev_fullold:
    recall-first family oracle net = +18 hit@100, +21 hit@50
    strict switch only if hit@100 > 0 and hit@50 >= 0:
      +8 hit@100, +28 hit@50 across 6 families

Interpretation:
  M6C confirms the tradeoff is family-specific, not random noise. However,
  routing is not yet a clean replacement for global training:
    - the useful switches differ by surface;
    - some max-hit@100 switches harm hit@50;
    - a real route would need reliable family/query classification.
  Use M6C as diagnostic evidence and continue with M6D before considering a
  routing layer.
```

M6D threshold-focused status:

```text
Completed:
  2026-06-27

Train output:
  /home/huoju/leask/runs/ii42-qa-m6d-threshold-focused-fromzero-q128d256-b10000-v1

Train log:
  /home/huoju/leask/logs/ii42_qa_m6d_threshold_focused_fromzero_gpu0_b10000_v1.log

Gate eval output:
  /home/huoju/leask/runs/ii42-qa-m6d-threshold-focused-gate-eval-v1

Gate eval log:
  /home/huoju/leask/logs/ii42_qa_m6d_threshold_focused_gate_eval_gpu0_v1.log

Gate eval summary:
  /home/huoju/leask/runs/ii42-qa-m6d-threshold-focused-gate-eval-v1/eval_summary.json

Config:
  data root = M6A oversampled recall-memory root
  from-zero = true
  max_steps = 10,000
  feature_k = 96
  coverage_active = q128/d256
  weight_coverage_recall = 0.25
  weight_coverage_old_pairwise = 0.0
  weight_coverage_admission_noharm = 0.08
  coverage_admission_margin = 4.0

Health:
  step500 through step10000 checkpoints exist.
  training summary exists.
  gate eval generated 46 eval JSON files.
  no Traceback / ERROR / RuntimeError / CUDA OOM found in train or eval logs.

Training-internal best candidate:
  best candidate hit@100 = step5500
    hit@100 = 0.995849609375
    hit@50  = 0.986572265625
  best candidate hit@50 = step8500
    hit@100 = 0.995361328125
    hit@50  = 0.989501953125

Script hard gate vs m1b_step3000 passed by:
  step6500
  step7500
  step8000
  step8500
  step9000

M6D best by avg hit@100:
  checkpoint = m6d_threshold_focused_step7500
  avg hit@100 = 0.993649602
  avg hit@50  = 0.979613602
  min delta hit@100 vs M5b = -0.001516283
  min delta hit@50  vs M5b = -0.002265811
  recall_noharm_vs_M5b = false

M6D best by avg hit@50:
  checkpoint = m6d_threshold_focused_step9000
  avg hit@100 = 0.993349552
  avg hit@50  = 0.980388582
  min delta hit@100 vs M5b = -0.001675844
  min delta hit@50  vs M5b = -0.002391696
  recall_noharm_vs_M5b = false

M6D conclusion:
  Threshold-focused loss did not solve the M5b gap. Removing old-pairwise and
  increasing admission-noharm made the training-internal dev metrics look
  strong, but gate eval still falls short of M5b on both recall no-harm checks.
  This weakens the hypothesis that the main problem is pairwise ordering
  pressure; capacity or additional unique recall-error data remain more likely
  levers.
```

M6E capacity q192/d384 status:

```text
Completed:
  2026-06-28

Train output:
  /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1

Train log:
  /home/huoju/leask/logs/ii42_qa_m6e_capacity_q192d384_fromzero_gpu0_b10000_v1.log

Gate eval output:
  /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-gate-eval-v1

Gate eval log:
  /home/huoju/leask/logs/ii42_qa_m6e_capacity_q192d384_gate_eval_gpu0_v1.log

Gate eval summary:
  /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-gate-eval-v1/eval_summary.json

Config:
  data root = M6A oversampled recall-memory root
  from-zero = true
  max_steps = 10,000
  feature_k = 192
  coverage_active = q192/d384
  weight_coverage_recall = 0.25
  weight_coverage_old_pairwise = 0.05
  weight_coverage_admission_noharm = 0.03
  coverage_admission_margin = 4.0

Health:
  step10000 checkpoint exists.
  training summary exists.
  gate eval generated 46 eval JSON files.
  no OOM / Traceback / RuntimeError / CUDA error / killed found in train or
  eval logs.

M5b step9000 anchor from original M5b gate eval:
  qa_heldout:
    hit@100 = 0.993536055
    hit@50  = 0.973904729
    mrr@20  = 0.707996428
  mix_dev_fullold:
    hit@100 = 0.995468259
    hit@50  = 0.987348914
    mrr@20  = 0.831735194
  avg hit@100 = 0.994502157
  avg hit@50  = 0.980626822
  avg mrr@20  = 0.769865811

Promotable M6E checkpoints vs M5b step9000:
  A checkpoint is promotable if the same checkpoint is >= M5b on both
  gate surfaces for hit@100 and hit@50.

  step3000:
    avg hit@100 = 0.994976461
    avg hit@50  = 0.983774513
    avg mrr@20  = 0.801083118
    min delta hit@100 = +0.000319183
    min delta hit@50  = +0.000629425

  step3500:
    avg hit@100 = 0.995320946
    avg hit@50  = 0.983936340
    avg mrr@20  = 0.799958467
    min delta hit@100 = +0.000440598
    min delta hit@50  = +0.000314713

  step4000:
    avg hit@100 = 0.995337814
    avg hit@50  = 0.983757645
    avg mrr@20  = 0.795947701
    min delta hit@100 = +0.000314713
    min delta hit@50  = +0.000755310

  step7500:
    avg hit@100 = 0.994613409
    avg hit@50  = 0.984548926
    avg mrr@20  = 0.801752597
    min delta hit@100 = +0.000062943
    min delta hit@50  = +0.001699448

  step8500:
    avg hit@100 = 0.995291740
    avg hit@50  = 0.984081358
    avg mrr@20  = 0.799852997
    min delta hit@100 = +0.000062943
    min delta hit@50  = +0.000125885

  step9500:
    avg hit@100 = 0.994875878
    avg hit@50  = 0.984538794
    avg mrr@20  = 0.803984225
    min delta hit@100 = +0.000188828
    min delta hit@50  = +0.000881195

  step10000:
    avg hit@100 = 0.994701654
    avg hit@50  = 0.984127432
    avg mrr@20  = 0.808060080
    min delta hit@100 = +0.000000000
    min delta hit@50  = +0.000377655

Recommended new Qa recall-best:
  checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
  label = m6e_capacity_q192d384_step4000
  reason:
    highest avg hit@100 among checkpoints that pass the M5b no-harm gate.

M6E conclusion:
  Capacity was the missing lever in the M6 family. Keeping the same M6A data
  and M5D-like loss recipe, increasing active sparse capacity to q192/d384
  produces multiple checkpoints that pass the strict two-surface hit@100/hit@50
  no-harm gate vs M5b step9000. M6E step4000 should replace M5b step9000 as
  the current Qa recall-best checkpoint, while step10000 is a useful
  rank/MRR-oriented checkpoint for later analysis.
```

### M7 Next-Round Experiment Plan

2026-06-28 decision basis:

```text
M6E was trained from zero, not continued from M5b or M6A checkpoints.

M6E training basis:
  data:
    /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted
  data lineage:
    M5E recall-only mined root
      -> keep 104,521 non-memory/base rows
      -> duplicate 631 true recall-memory rows to 16,000 rows
      -> row_weight floor = 6.0 on duplicated memory rows
      -> total rows = 120,521
  mining teacher inherited from M5E/M6A:
    M5b step9000, with recall-only filter teacher positive rank >= 51.
  optimization recipe:
    M5D-like recall recipe
      weight_coverage_recall = 0.25
      weight_coverage_old_pairwise = 0.05
      weight_coverage_admission_noharm = 0.03
      coverage_admission_margin = 4.0
  capacity change:
    feature_k = 192
    coverage_active = q192/d384
  training:
    from-zero
    max_steps = 10,000
    batch_size = 384
    lr = 5.0e-5

Main inference:
  The decisive difference between failed M6A/M6D and successful M6E is active
  sparse capacity. Data oversampling alone helped but did not pass; loss
  thresholding alone did not pass; q192/d384 passed with multiple checkpoints.
```

M7 anchor and acceptance criteria:

```text
New primary anchor:
  label = m6e_capacity_q192d384_step4000
  checkpoint =
    /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt

Anchor gate metrics:
  qa_heldout:
    hit@100 = 0.994892657
    hit@50  = 0.979411066
    mrr@20  = 0.744073689
  mix_dev_fullold:
    hit@100 = 0.995782971
    hit@50  = 0.988104224
    mrr@20  = 0.847821712
  avg hit@100 = 0.995337814
  avg hit@50  = 0.983757645
  avg mrr@20  = 0.795947701

Hard promotion gate:
  A future checkpoint replaces M6E step4000 only if the same checkpoint:
    - has avg hit@100 > 0.995337814 on the two gate surfaces;
    - is >= M6E step4000 on hit@100 for both gate surfaces;
    - is >= M6E step4000 on hit@50 for both gate surfaces.

Soft useful result:
  A run is useful even without promotion if it clearly improves one dimension:
    - broader eval no-harm;
    - higher hit@50/MRR while keeping hit@100 no-harm;
    - evidence that larger capacity saturates or regresses;
    - evidence that additional unique recall-error rows improve recall.
```

M7 execution order:

```text
M7-0: freeze and broaden M6E step4000 validation
  Purpose:
    Confirm that the new Qa recall-best does not only win on the two current
    gate surfaces.
  Action:
    Eval M6E step4000 and M6E step10000 on broader leakage-safe validation
    surfaces before any new training:
      - existing Qa gate surfaces
      - M2/M2A source-doc dev roots
      - P2/P2A leakage-safe missing-family dev roots if sidecars are complete
      - available BEIR train/dev-style roots, excluding test roots
  Output:
    A validation report that separates hit@100/hit@50 from MRR/rank.
  Decision:
    If broad validation shows large family regressions, M7 training must first
    add those families as guard/eval surfaces.

  2026-06-28 execution:
    script:
      scripts/run_qa_m7_0_broad_validation_gpu0_remote.sh
    remote tmux:
      ii42_qa_m7_0_broad_validation_gpu0_v1
    log:
      /home/huoju/leask/logs/ii42_qa_m7_0_broad_validation_gpu0_v1.log
    output:
      /home/huoju/leask/runs/ii42-qa-m7-0-broad-validation-v1
    compare checkpoints:
      m5b_step9000
      m6e_step4000
      m6e_step10000
    eval roots:
      qa_gate_heldout
      qa_gate_mix_dev_fullold
      m2_large_dev
      m2_source_doc_dev
      m2_arguana_dev
      m2_climate_fever_dev
      m2_cqadupstack_dev
      m2_nq_dev
      m2_scidocs_dev
      m2_trec_covid_dev
      p2a_r1_1_dev
      p2a_cqadupstack_dev
      p2a_scidocs_dev
      p2a_trec_covid_dev
    status:
      Completed eval-only on GPU0.
    note:
      The last three P2A per-dataset tiny roots only contain 100 candidates per
      row, so they were evaluated with candidate_k=100. All other roots used
      candidate_k=160.
    results:
      output:
        /home/huoju/leask/runs/ii42-qa-m7-0-broad-validation-v1/broad_validation_summary.json
      report:
        /home/huoju/leask/runs/ii42-qa-m7-0-broad-validation-v1/broad_validation_summary.md
      m6e_step4000:
        roots = 14
        avg hit@100 = 0.998962398
        avg hit@50  = 0.992232748
        avg mrr@20  = 0.931409802
        min delta hit@100 vs m5b_step9000 = 0.000000000
        min delta hit@50  vs m5b_step9000 = 0.000000000
        negative hit@100 roots vs m5b_step9000 = 0
        negative hit@50 roots vs m5b_step9000 = 0
        broad no-harm vs m5b_step9000 = yes
      m6e_step10000:
        roots = 14
        avg hit@100 = 0.998933954
        avg hit@50  = 0.995196457
        avg mrr@20  = 0.936236756
        min delta hit@100 vs m5b_step9000 = 0.000000000
        min delta hit@50  vs m5b_step9000 = 0.000000000
        negative hit@100 roots vs m5b_step9000 = 0
        negative hit@50 roots vs m5b_step9000 = 0
        broad no-harm vs m5b_step9000 = yes
        no-harm vs m6e_step4000 = no
    decision:
      M6E step4000 remains the recall anchor. M6E step10000 is useful as a
      rank/MRR-oriented comparison, but it should not replace step4000 because
      it regresses hit@100/hit@50 relative to step4000 on three broad roots.

M7A: M6E reproducibility seed check
  Purpose:
    Check whether the M6E gain is stable or a favorable seed/checkpoint.
  Action:
    Repeat M6E q192/d384 on the same M6A data with one different seed.
  Training:
    from-zero, 10,000 steps, batch 384, lr 5.0e-5.
  Gate:
    Same as M7 hard gate, compared to M6E step4000.
  Decision:
    If another seed also passes M5b and approaches M6E step4000, the capacity
    conclusion is robust. If not, keep M6E step4000 frozen and avoid stacking
    risky changes until M7B/M7C isolate causes.

  Prepared entrypoints:
    train:
      scripts/run_qa_m7a_m6e_seed_repeat_q192d384_fromzero_b10000_gpu0_remote.sh
    gate eval:
      scripts/run_qa_m7a_m6e_seed_repeat_gate_eval_gpu0_remote.sh
    run name:
      ii42-qa-m7a-m6e-seed-repeat-q192d384-fromzero-b10000-v1
    output:
      /home/huoju/leask/runs/ii42-qa-m7a-m6e-seed-repeat-q192d384-fromzero-b10000-v1
    seed:
      42626
    status:
      Completed training and gate eval.
    execution:
      tmux:
        ii42_qa_m7a_m6e_seed_repeat_q192d384_fromzero_gpu0_b10000_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7a_m6e_seed_repeat_q192d384_fromzero_gpu0_b10000_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7a-m6e-seed-repeat-q192d384-fromzero-b10000-v1
      started_at:
        2026-06-28T01:45:28Z
      gpu:
        GPU0 only
      leakage_gate:
        passed
    completed_at:
      2026-06-28T02:32:29Z
    gate_eval:
      output:
        /home/huoju/leask/runs/ii42-qa-m7a-m6e-seed-repeat-gate-eval-v1/eval_summary.json
      log:
        /home/huoju/leask/logs/ii42_qa_m7a_m6e_seed_repeat_gate_eval_gpu0_v1.log
      completed_at:
        2026-06-28T04:50:12Z
      eval_count:
        46
    results:
      best_avg_hit100_checkpoint:
        m7a_m6e_seed_repeat_q192d384_step8500
      best_avg_hit100_metrics:
        avg hit@100 = 0.995003998
        avg hit@50  = 0.983736843
        avg mrr@20  = 0.795803994
        qa_heldout hit@100 = 0.994413853
        qa_heldout hit@50  = 0.979810059
        qa_heldout mrr@20  = 0.734864652
        mix_dev_fullold hit@100 = 0.995594144
        mix_dev_fullold hit@50  = 0.987663627
        mix_dev_fullold mrr@20  = 0.856743336
      comparison_to_m6e_step4000:
        m6e_step4000 avg hit@100 = 0.995337814
        m6e_step4000 avg hit@50  = 0.983757645
        m6e_step4000 avg mrr@20  = 0.795947701
        m7a checkpoints no-harm vs m6e_step4000 = none
      old_gate:
        Several M7A checkpoints pass the older M1B-oriented gate, so q192/d384
        remains a reproducible improvement over older baselines.
    decision:
      M7A confirms that q192/d384 capacity is a real lever, but the exact M6E
      step4000 result was not fully reproduced by seed 42626. Keep M6E step4000
      frozen as the recall anchor. The next useful test is M7B capacity sweep
      rather than promoting the M7A seed-repeat checkpoint.

M7B: capacity sweep above q192/d384
  Purpose:
    Locate whether q192/d384 is near optimum or still capacity-limited.
  Variants:
    M7B-1: q224/d448 from-zero, same M6A data and M6E loss recipe.
    M7B-2: q256/d512 short probe only if q224/d448 memory/runtime is safe.
  Safety:
    Start each larger-capacity run with a short 1,000-step smoke and check:
      - no OOM;
      - candidate hit@100/hit@50 trajectory is not clearly worse than M6E;
      - step time remains acceptable on GPU0.
  Promotion:
    Full 10,000-step run only if the smoke is viable.

  2026-06-28 prepared smoke:
    train script:
      scripts/run_qa_m7b_q224d448_smoke_fromzero_b1000_gpu0_remote.sh
    gate eval script:
      scripts/run_qa_m7b_q224d448_smoke_gate_eval_gpu0_remote.sh
    run name:
      ii42-qa-m7b-q224d448-smoke-fromzero-b1000-v1
    output:
      /home/huoju/leask/runs/ii42-qa-m7b-q224d448-smoke-fromzero-b1000-v1
    gate eval output:
      /home/huoju/leask/runs/ii42-qa-m7b-q224d448-smoke-gate-eval-v1
    settings:
      from-zero, 1,000 steps, batch 384, lr 5.0e-5, seed 42625
      feature_k = 224
      coverage_active = q224/d448
      loss = M6E/M7A recipe
    decision rule:
      Do not start the full 10,000-step q224/d448 run until smoke training
      completes without OOM and gate eval shows that step500/step1000 are not
      clearly worse than M6E step4000 on hit@100/hit@50.
    status:
      Completed training and gate eval.
    execution:
      train tmux:
        ii42_qa_m7b_q224d448_smoke_fromzero_gpu0_b1000_v1
      train log:
        /home/huoju/leask/logs/ii42_qa_m7b_q224d448_smoke_fromzero_gpu0_b1000_v1.log
      gate eval tmux:
        ii42_qa_m7b_q224d448_smoke_gate_eval_gpu0_v1
      gate eval log:
        /home/huoju/leask/logs/ii42_qa_m7b_q224d448_smoke_gate_eval_gpu0_v1.log
      gate eval summary:
        /home/huoju/leask/runs/ii42-qa-m7b-q224d448-smoke-gate-eval-v1/eval_summary.json
      completed_at:
        2026-06-28T05:34:04Z
      gpu:
        GPU0 only
      peak_observed_memory:
        about 7.1 GiB during training
    internal_training_eval:
      step500:
        m2_large sampled dev hit@100 = 0.994628906
        m2_large sampled dev hit@50  = 0.988525391
        m2_large sampled dev mrr@20  = 0.853731751
      step1000:
        m2_large sampled dev hit@100 = 0.996337891
        m2_large sampled dev hit@50  = 0.988037109
        m2_large sampled dev mrr@20  = 0.863247991
    gate_results:
      m6e_step4000_anchor:
        avg hit@100 = 0.995337814
        avg hit@50  = 0.983757645
        avg mrr@20  = 0.795947701
      m7b_q224d448_step500:
        avg hit@100 = 0.993994713
        avg hit@50  = 0.983143419
        avg mrr@20  = 0.801344335
        qa_heldout hit@100 = 0.994094670
        qa_heldout hit@50  = 0.980448484
        mix_dev_fullold hit@100 = 0.993894756
        mix_dev_fullold hit@50  = 0.985838354
      m7b_q224d448_step1000:
        avg hit@100 = 0.994956255
        avg hit@50  = 0.983775079
        avg mrr@20  = 0.798394889
        qa_heldout hit@100 = 0.995451272
        qa_heldout hit@50  = 0.980767667
        qa_heldout mrr@20  = 0.745310307
        mix_dev_fullold hit@100 = 0.994461238
        mix_dev_fullold hit@50  = 0.986782491
        mix_dev_fullold mrr@20  = 0.851479471
      comparison_to_m6e_step4000:
        m7b_step1000 qa_heldout delta hit@100 = +0.000558615
        m7b_step1000 qa_heldout delta hit@50  = +0.001356602
        m7b_step1000 mix_dev_fullold delta hit@100 = -0.001321733
        m7b_step1000 mix_dev_fullold delta hit@50  = -0.001321733
        m7b checkpoints no-harm vs m6e_step4000 = none
    decision:
      M7B q224/d448 smoke is memory/runtime safe but not promotable. The
      step1000 checkpoint improves qa_heldout and avg hit@50/MRR, but regresses
      mix_dev_fullold hit@100 and hit@50. Do not start full q224/d448 10k from
      this result alone. Treat q224/d448 as a possible rank/head-strength lever,
      not as a confirmed recall-anchor improvement.

  2026-06-28 next smoke:
    variant:
      M7B-2 q256/d512 from-zero 1,000-step smoke
    train script:
      scripts/run_qa_m7b_q256d512_smoke_fromzero_b1000_gpu0_remote.sh
    gate eval script:
      scripts/run_qa_m7b_q256d512_smoke_gate_eval_gpu0_remote.sh
    run name:
      ii42-qa-m7b-q256d512-smoke-fromzero-b1000-v1
    output:
      /home/huoju/leask/runs/ii42-qa-m7b-q256d512-smoke-fromzero-b1000-v1
    purpose:
      Check whether increasing active capacity beyond q224/d448 worsens the
      mix_dev_fullold recall regression or recovers it. This is a diagnostic
      smoke only; no full q256/d512 run should start before gate eval.
    status:
      Completed training and gate eval.
    execution:
      train tmux:
        ii42_qa_m7b_q256d512_smoke_fromzero_gpu0_b1000_v1
      train log:
        /home/huoju/leask/logs/ii42_qa_m7b_q256d512_smoke_fromzero_gpu0_b1000_v1.log
      gate eval tmux:
        ii42_qa_m7b_q256d512_smoke_gate_eval_gpu0_v1
      gate eval log:
        /home/huoju/leask/logs/ii42_qa_m7b_q256d512_smoke_gate_eval_gpu0_v1.log
      gate eval summary:
        /home/huoju/leask/runs/ii42-qa-m7b-q256d512-smoke-gate-eval-v1/eval_summary.json
      completed_at:
        2026-06-28T05:57:58Z
      gpu:
        GPU0 only
      peak_observed_memory:
        about 7.1 GiB during training
    internal_training_eval:
      step500:
        m2_large sampled dev hit@100 = 0.995361328
        m2_large sampled dev hit@50  = 0.987792969
        m2_large sampled dev mrr@20  = 0.860561848
      step1000:
        m2_large sampled dev hit@100 = 0.995117188
        m2_large sampled dev hit@50  = 0.989013672
        m2_large sampled dev mrr@20  = 0.858377099
    gate_results:
      m7b_q256d512_step500:
        avg hit@100 = 0.994523525
        avg hit@50  = 0.983651459
        avg mrr@20  = 0.802315146
      m7b_q256d512_step1000:
        avg hit@100 = 0.994851172
        avg hit@50  = 0.984858006
        avg mrr@20  = 0.801797152
        qa_heldout hit@100 = 0.995052278
        qa_heldout hit@50  = 0.981485903
        qa_heldout mrr@20  = 0.749802232
        mix_dev_fullold hit@100 = 0.994650066
        mix_dev_fullold hit@50  = 0.988230109
        mix_dev_fullold mrr@20  = 0.853792071
      comparison_to_m6e_step4000:
        m7b_q256_step1000 qa_heldout delta hit@100 = +0.000159621
        m7b_q256_step1000 qa_heldout delta hit@50  = +0.002074838
        m7b_q256_step1000 mix_dev_fullold delta hit@100 = -0.001132905
        m7b_q256_step1000 mix_dev_fullold delta hit@50  = +0.000125885
        m7b_q256 checkpoints no-harm vs m6e_step4000 = none
    family_delta_diagnosis:
      q224/q256 both improve or preserve many source-doc/new families, but
      lose hit@100 on a small set of old Qa gate families inside
      mix_dev_fullold.
      q256 step1000 largest mix_dev_fullold hit@100 regressions:
        long_tail_stackexchange/stackexchange-accepted-answer:
          rows = 37
          delta hit@100 = -0.027027011
        c6_continuity/nfcorpus:
          rows = 163
          delta hit@100 = -0.024539888
        c6_continuity/fiqa:
          rows = 284
          delta hit@100 = -0.021126747
        entity_finance/fiqa:
          rows = 811
          delta hit@100 = -0.004932165
        argument_failure/nfcorpus:
          rows = 1174
          delta hit@100 = -0.002555370
      q256 step1000 qa_heldout largest hit@100 regressions:
        scientific_biomedical_technical/scidocs:
          rows = 329
          delta hit@100 = -0.012158036
        argument_failure/nfcorpus:
          rows = 428
          delta hit@100 = -0.002336442
        beir_qa_fact/fever:
          rows = 627
          delta hit@100 = -0.001594901
    decision:
      q256/d512 confirms the larger-capacity trend: hit@50 and MRR improve,
      especially on qa_heldout, but hit@100 no-harm still fails due to a small
      old-Qa-family tail in mix_dev_fullold. Do not start full q224/d448 or
      q256/d512 10k as the next recall-anchor attempt. If using larger active
      capacity later, add an explicit old-Qa tail recall guard or targeted
      replay for the regressing families.

M7C: M6B unique recall-error data with q192/d384
  Purpose:
    Test whether additional unique recall-error rows improve beyond duplicate
    replay once capacity is sufficient.
  Data sources from inventory:
    - M2 large leakage-safe source-doc train roots
    - M5F family-balanced hardneg train_weighted / pre-cap pool
    - P2/P2A leakage-safe missing-family train roots
  Mining teacher:
    M6E step4000, not M5b.
  Mining target:
    rows where M6E positive rank is >= 51, especially >100.
  Data policy:
    Prefer unique rows over duplicate rows.
    Use family caps before duplication.
    Preserve DO_NOT_DELETE markers and source provenance.
  Training:
    from-zero, q192/d384, same M6E loss recipe, 10,000 steps.
  Decision:
    If M7C beats M6E step4000, unique data is the next lever.
    If M7C hurts, keep M6E data mixture and focus on capacity/routing.

  2026-06-28 execution plan after M7B:
    Rationale:
      M7B q224/q256 smokes show that larger active capacity improves hit@50
      and MRR, but still loses hit@100 on a small old-Qa-family tail. Do not
      start a larger-capacity full run yet. First mine unique recall-error rows
      using the current M6E recall anchor, then inspect whether enough true
      recall misses remain.
    mining script:
      scripts/run_qa_m7c_m6e_recall_only_hardneg_mine_remote.sh
    base root:
      /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train
    teacher checkpoint:
      /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
    output root:
      /home/huoju/leask/runs/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted
    mining filter:
      min_teacher_positive_rank = 51
      max_memory_rows = 16000
      max_teacher_margin = 6.0
      memory_row_weight = 3.0
      score_family = sae
    status:
      Mining completed on remote GPU0 via detached tmux.
    execution:
      tmux:
        ii42_qa_m7c_m6e_recall_only_hardneg_mine_gpu0_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7c_m6e_recall_only_hardneg_mine_gpu0_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted
      completed_at:
        2026-06-28T06:14:35Z
    mining_results:
      base_rows = 104,521
      memory_rows = 1,465
      total_rows = 105,986
      rank_bucket_memory_rows:
        51-100 = 911
        >100 = 554
      direct memory keys:
        unique = 1,465
      semantic keys:
        unique (query_id + positive docs + source_family) = 1,166
        overlap with M5E semantic memory keys = 0
      top families:
        c6_continuity:fiqa = 416
        c6_continuity:nfcorpus = 297
        entity_finance:fiqa = 196
        beir_qa_fact:hotpotqa = 157
        beir_qa_fact:fever = 88
        noharm_retention:fiqa = 81
        noharm_retention:nfcorpus = 64
        long_tail_stackexchange:stackexchange-accepted-answer = 62
    interpretation:
      M7C mining found a real new error set under the stronger M6E teacher.
      The rows are not a direct replay of M5E/M6A memory. The family
      distribution also aligns with the old-Qa tail families that caused
      M7B q224/q256 hit@100 no-harm failure, so this is a better next lever
      than increasing capacity further.
    accepted_train_root_policy:
      Build a comparable replay root:
        base 104,521 rows + M7C memory oversampled to 16,000 rows
      Use memory_row_weight = 6.0, matching M6A/M6E replay mass.
      This isolates the change to the memory row content: M5E/M5b-teacher
      memory is replaced by M6E-teacher unique recall-error memory while
      capacity, batch, steps, and loss recipe remain M6E-compatible.
    prepared entrypoints:
      oversample build:
        scripts/run_qa_m7c_m6e_recall_only_oversample_build_remote.sh
      train:
        scripts/run_qa_m7c_m6e_unique_q192d384_fromzero_b10000_gpu0_remote.sh
      gate eval:
        scripts/run_qa_m7c_m6e_unique_gate_eval_gpu0_remote.sh
    oversample_build:
      status:
        Completed.
      tmux:
        ii42_qa_m7c_m6e_recall_only_oversample_build_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7c_m6e_recall_only_oversample_build_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7c-m6e-recall-only-oversample-v1/data/train_weighted
      completed_at:
        2026-06-28T06:20:01Z
      rows:
        base_rows = 104,521
        input_memory_rows = 1,465
        oversampled_memory_rows = 16,000
        total_rows = 120,521
      oversampled_bucket_counts:
        51-100 = 9,951
        >100 = 6,049
      largest_oversampled_families:
        c6_continuity:fiqa = 4,542
        c6_continuity:nfcorpus = 3,240
        entity_finance:fiqa = 2,139
        beir_qa_fact:hotpotqa = 1,709
        beir_qa_fact:fever = 963
        noharm_retention:fiqa = 888
        noharm_retention:nfcorpus = 702
        long_tail_stackexchange:stackexchange-accepted-answer = 681
    training:
      status:
        Completed.
      tmux:
        ii42_qa_m7c_m6e_unique_q192d384_fromzero_gpu0_b10000_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7c_m6e_unique_q192d384_fromzero_gpu0_b10000_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7c-m6e-unique-q192d384-fromzero-b10000-v1
      started_at:
        2026-06-28T06:20:39Z
      gpu:
        GPU0 only
      leakage_gate:
        passed
      settings:
        from-zero, 10,000 steps, batch 384, lr 5.0e-5, seed 42625
        feature_k = 192
        coverage_active = q192/d384
        coverage_max_rows = 32768
        data_root =
          /home/huoju/leask/runs/ii42-qa-m7c-m6e-recall-only-oversample-v1/data/train_weighted
      progress:
        step500:
          elapsed_seconds = 203.05
          sampled_m2_large_dev_hit@100 = 0.994628906
          sampled_m2_large_dev_hit@50 = 0.984619141
          sampled_m2_large_dev_mrr@20 = 0.854671359
        step1000:
          elapsed_seconds = 321.25
          sampled_m2_large_dev_hit@100 = 0.994873047
          sampled_m2_large_dev_hit@50 = 0.985839844
          sampled_m2_large_dev_mrr@20 = 0.860657513
        step1500:
          elapsed_seconds = 440.03
          sampled_m2_large_dev_hit@100 = 0.995361328
          sampled_m2_large_dev_hit@50 = 0.988281250
          sampled_m2_large_dev_mrr@20 = 0.851588368
        step2000:
          elapsed_seconds = 556.96
          sampled_m2_large_dev_hit@100 = 0.995117188
          sampled_m2_large_dev_hit@50 = 0.987792969
          sampled_m2_large_dev_mrr@20 = 0.858641326
        step2500:
          elapsed_seconds = 674.09
          sampled_m2_large_dev_hit@100 = 0.994384766
          sampled_m2_large_dev_hit@50 = 0.988281250
          sampled_m2_large_dev_mrr@20 = 0.854901016
        step3000:
          elapsed_seconds = 875.02
          sampled_m2_large_dev_hit@100 = 0.995361328
          sampled_m2_large_dev_hit@50 = 0.987548828
          sampled_m2_large_dev_mrr@20 = 0.853117406
        step3500:
          elapsed_seconds = 992.48
          sampled_m2_large_dev_hit@100 = 0.995361328
          sampled_m2_large_dev_hit@50 = 0.989257812
          sampled_m2_large_dev_mrr@20 = 0.853532434
        step4000:
          elapsed_seconds = 1110.90
          sampled_m2_large_dev_hit@100 = 0.994140625
          sampled_m2_large_dev_hit@50 = 0.987792969
          sampled_m2_large_dev_mrr@20 = 0.855226099
          note:
            Internal sampled hit@100 dips at step4000; do not judge from this
            sampled root alone. Keep step3000/3500/4000 as gate-eval
            candidates after training finishes.
        step4500:
          elapsed_seconds = 1229.00
          sampled_m2_large_dev_hit@100 = 0.994384766
          sampled_m2_large_dev_hit@50 = 0.988769531
          sampled_m2_large_dev_mrr@20 = 0.856807828
        step5000:
          elapsed_seconds = 1347.33
          sampled_m2_large_dev_hit@100 = 0.995605469
          sampled_m2_large_dev_hit@50 = 0.988281250
          sampled_m2_large_dev_mrr@20 = 0.855997741
        step5500:
          elapsed_seconds = 1550.33
          sampled_m2_large_dev_hit@100 = 0.995849609
          sampled_m2_large_dev_hit@50 = 0.989990234
          sampled_m2_large_dev_mrr@20 = 0.863241553
          note:
            Best internal sampled point so far across hit@100/hit@50/mrr@20.
        step6000:
          elapsed_seconds = 1669.25
          sampled_m2_large_dev_hit@100 = 0.995361328
          sampled_m2_large_dev_hit@50 = 0.988769531
          sampled_m2_large_dev_mrr@20 = 0.856681108
        step6500:
          elapsed_seconds = 1785.95
          sampled_m2_large_dev_hit@100 = 0.994384766
          sampled_m2_large_dev_hit@50 = 0.989746094
          sampled_m2_large_dev_mrr@20 = 0.853429019
        step7000:
          elapsed_seconds = 1903.72
          sampled_m2_large_dev_hit@100 = 0.995117188
          sampled_m2_large_dev_hit@50 = 0.988281250
          sampled_m2_large_dev_mrr@20 = 0.865265071
          note:
            Best internal sampled mrr@20 so far.
        step7500:
          elapsed_seconds = 2023.08
          sampled_m2_large_dev_hit@100 = 0.995605469
          sampled_m2_large_dev_hit@50 = 0.989746094
          sampled_m2_large_dev_mrr@20 = 0.856898904
        step8000:
          elapsed_seconds = 2225.87
          sampled_m2_large_dev_hit@100 = 0.995605469
          sampled_m2_large_dev_hit@50 = 0.988769531
          sampled_m2_large_dev_mrr@20 = 0.855855703
        step8500:
          elapsed_seconds = 2355.04
          sampled_m2_large_dev_hit@100 = 0.996337891
          sampled_m2_large_dev_hit@50 = 0.989501953
          sampled_m2_large_dev_mrr@20 = 0.855442166
        step9000:
          elapsed_seconds = 2473.31
          sampled_m2_large_dev_hit@100 = 0.996826172
          sampled_m2_large_dev_hit@50 = 0.989990234
          sampled_m2_large_dev_mrr@20 = 0.857779264
        step9500:
          elapsed_seconds = 2591.64
          sampled_m2_large_dev_hit@100 = 0.996337891
          sampled_m2_large_dev_hit@50 = 0.987548828
          sampled_m2_large_dev_mrr@20 = 0.858049631
        step10000:
          elapsed_seconds = 2709.59
          sampled_m2_large_dev_hit@100 = 0.996826172
          sampled_m2_large_dev_hit@50 = 0.989746094
          sampled_m2_large_dev_mrr@20 = 0.862733603
      completed_at:
        2026-06-28T07:07:xxZ
      internal_sampled_summary:
        best_hit@100_steps = 9000, 10000
        best_hit@50_step = 5500, 9000
        best_mrr@20_step = 7000
        note:
          Internal sampled dev improved strongly after step8500, but promotion
          still depends on the two-surface hard gate against M6E step4000.
    gate_eval:
      status:
        Superseded by focused M6E-anchor gate eval.
      tmux:
        ii42_qa_m7c_m6e_unique_gate_eval_gpu0_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7c_m6e_unique_gate_eval_gpu0_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7c-m6e-unique-gate-eval-v1
      started_at:
        2026-06-28T07:08:30Z
      checkpoint_prefix:
        m7c_m6e_unique_q192d384
      note:
        This inherited wrapper uses the old M1B hard gate. It was stopped after
        partial evals once the focused M6E-anchor wrapper was prepared. Partial
        outputs remain for reference but are not the promotion decision.
    m6e_anchor_focused_gate_eval:
      status:
        Completed.
      tmux:
        ii42_qa_m7c_m6e_unique_m6e_anchor_focused_gate_eval_gpu0_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7c_m6e_unique_m6e_anchor_focused_gate_eval_gpu0_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7c-m6e-unique-m6e-anchor-focused-gate-eval-v1
      started_at:
        2026-06-28T07:22:19Z
      completed_at:
        2026-06-28T07:47:55Z
      summary:
        /home/huoju/leask/runs/ii42-qa-m7c-m6e-unique-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
      eval_checkpoints:
        m6e_step4000
        m7c_step3000
        m7c_step4000
        m7c_step5000
        m7c_step5500
        m7c_step7000
        m7c_step7500
        m7c_step8500
        m7c_step9000
        m7c_step10000
      hard_gate:
        avg hit@100 > M6E step4000 and per-surface hit@100/hit@50 >= M6E step4000.
      results:
        m6e_step4000_anchor:
          avg hit@100 = 0.995337814
          avg hit@50  = 0.983757645
          avg mrr@20  = 0.795947701
        passed_m6e_promotion_gate:
          none
        best_avg_hit@100:
          checkpoint = m7c_step7500
          avg hit@100 = 0.995016962
          avg hit@50  = 0.983510405
          avg mrr@20  = 0.795010269
          avg delta hit@100 = -0.000320852
          avg delta hit@50  = -0.000247240
          avg delta mrr@20  = -0.000937432
          qa_heldout delta hit@100 = +0.000239432
          qa_heldout delta hit@50  = +0.000638425
          mix_dev_fullold delta hit@100 = -0.000881135
          mix_dev_fullold delta hit@50  = -0.001132905
        best_avg_hit@50:
          checkpoint = m7c_step10000
          avg hit@100 = 0.994878113
          avg hit@50  = 0.984685481
          avg mrr@20  = 0.801260144
          avg delta hit@100 = -0.000459701
          avg delta hit@50  = +0.000927836
          avg delta mrr@20  = +0.005312443
          qa_heldout delta hit@100 = -0.000478804
          qa_heldout delta hit@50  = +0.001037419
          mix_dev_fullold delta hit@100 = -0.000440598
          mix_dev_fullold delta hit@50  = +0.000818253
        best_avg_mrr@20:
          checkpoint = m7c_step5500
          avg hit@100 = 0.994523525
          avg hit@50  = 0.983826756
          avg mrr@20  = 0.808531046
          avg delta hit@100 = -0.000814289
          avg delta hit@50  = +0.000069112
          avg delta mrr@20  = +0.012583345
        all_checkpoint_hit@100_delta:
          step3000  = -0.000751346
          step4000  = -0.000640064
          step5000  = -0.000831157
          step5500  = -0.000814289
          step7000  = -0.000957042
          step7500  = -0.000320852
          step8500  = -0.000417531
          step9000  = -0.000425965
          step10000 = -0.000459701
      per_family_diagnosis:
        M7C is not a recall-anchor improvement. The failure is structured, not
        random: hit@100 loss still concentrates in old-Qa tail families.
        Representative regressions vs M6E step4000:
          m7c_step7500 / mix_dev_fullold:
            c6_continuity:fiqa rows=284 d_hit@100=-0.014084518
            c6_continuity:nfcorpus rows=163 d_hit@100=-0.012269914
            argument_failure:nfcorpus rows=1174 d_hit@100=-0.001703560
            beir_qa_fact:hotpotqa rows=3160 d_hit@100=-0.001582325
          m7c_step10000 / mix_dev_fullold:
            c6_continuity:nfcorpus rows=163 d_hit@100=-0.030674815
            c6_continuity:fiqa rows=284 d_hit@100=-0.014084518
          m7c_step10000 / qa_heldout:
            scientific_biomedical_technical:scidocs rows=329 d_hit@100=-0.015197575
            argument_failure:nfcorpus rows=428 d_hit@100=-0.004672885
        Positive signal:
          M7C improves hit@50/MRR at later checkpoints, especially step10000,
          so the M6E-teacher unique rows are useful for admission/ranking
          pressure, but replacing the original M6A/M5E recall memory is not
          safe for recall.
      decision:
        Do not promote M7C. Do not start M7D capacity+unique-data as the next
        recall-anchor attempt yet, because both larger capacity and M7C unique
        replacement show the same old-Qa-tail hit@100 no-harm failure.
        The next clean test is anchor-preserving memory union.

M7F: anchor-preserving union of old and new recall-memory
  Purpose:
    Test whether M7C's new M6E-teacher recall-error rows help when added as an
    increment to the proven M6E/M6A memory instead of replacing it.
  Rationale:
    M6E succeeded with q192/d384 and M5E/M6A recall-memory replay. M7C found
    1,465 new M6E-teacher recall misses, but replacing the old memory caused
    old-Qa-tail hit@100 regressions. A fixed-mass union isolates whether the
    issue is replacement/removal of anchor memory or the new rows themselves.
  Data policy:
    base rows:
      /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train
    old anchor memory source:
      /home/huoju/leask/runs/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted
      target replay rows = 12,000
    new M7C memory source:
      /home/huoju/leask/runs/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted
      target replay rows = 4,000
    total:
      base 104,521 rows + 16,000 union replay rows = 120,521 rows
    row_weight:
      6.0 on union replay rows
  Training:
    from-zero, q192/d384, same M6E loss recipe, 10,000 steps, batch 384,
    lr = 5.0e-5, GPU0 only.
  Gate:
    Same M6E-anchor focused gate as M7C.
  Decision:
    Promote only if one checkpoint beats M6E step4000 on avg hit@100 and has
    per-surface hit@100/hit@50 no-harm.
    If hit@100 recovers but does not beat M6E, keep as evidence that M7C rows
    need smaller incremental weight.
    If hit@100 still regresses in the same families, the next lever is not data
    union; it is a more explicit old-Qa-tail admission guard or objective change.
  2026-06-28 execution:
    build script:
      scripts/run_qa_m7f_anchor_union_recall_memory_build_remote.sh
    build tmux:
      ii42_qa_m7f_anchor_union_recall_memory_build_v1
    build log:
      /home/huoju/leask/logs/ii42_qa_m7f_anchor_union_recall_memory_build_v1.log
    build output:
      /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-recall-memory-v1/data/train_weighted
    build summary:
      /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-recall-memory-v1/data/train_weighted/union_recall_memory_summary.json
    build completed_at:
      2026-06-28T07:59:xxZ
    build results:
      base_rows = 104,521
      memory_rows = 16,000
      rows = 120,521
      replay_source_label_counts:
        old_m6a_m5e = 12,000
        m7c_new = 4,000
      top replay families:
        c6_continuity:fiqa = 3,972
        beir_qa_fact:hotpotqa = 2,919
        c6_continuity:nfcorpus = 2,302
        beir_qa_fact:fever = 1,544
        entity_finance:fiqa = 1,340
        long_tail_stackexchange:stackexchange-accepted-answer = 990
      do_not_delete:
        TRAINING_DATA_DO_NOT_DELETE.md present.
    train script:
      scripts/run_qa_m7f_anchor_union_q192d384_fromzero_b10000_gpu0_remote.sh
    train tmux:
      ii42_qa_m7f_anchor_union_q192d384_fromzero_gpu0_b10000_v1
    train log:
      /home/huoju/leask/logs/ii42_qa_m7f_anchor_union_q192d384_fromzero_gpu0_b10000_v1.log
    train output:
      /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1
    train started_at:
      2026-06-28T07:59:56Z
    leakage_gate:
      passed:
        diagnostic_only_count_in_train_root = 0
        train_dev_query_overlap_count = 0
        train_final_test_overlap_count = 0
        train_heldout_query_overlap_count = 0
    settings:
      from-zero, 10,000 steps, batch 384, lr 5.0e-5, seed 42625
      feature_k = 192
      coverage_active = q192/d384
      coverage_max_rows = 32768
      data_root =
        /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-recall-memory-v1/data/train_weighted
    early_progress:
      step1:
        elapsed_seconds = 84.67
        sampled_m2_large_dev_hit@100 = 0.993652344
        sampled_m2_large_dev_hit@50 = 0.985839844
        sampled_m2_large_dev_mrr@20 = 0.860154808
      step500:
        elapsed_seconds = 201.10
        sampled_m2_large_dev_hit@100 = 0.994873047
        sampled_m2_large_dev_hit@50 = 0.984863281
        sampled_m2_large_dev_mrr@20 = 0.861968040
    training_completed_at:
      2026-06-28T08:46:xxZ
    training_final:
      step10000:
        sampled_m2_large_dev_hit@100 = 0.995605469
        sampled_m2_large_dev_hit@50 = 0.989257812
        sampled_m2_large_dev_mrr@20 = 0.859631121
      best_internal_sampled_hit@100:
        step9500 = 0.996582031
      best_internal_sampled_hit@50:
        step5000 = 0.989501953
      best_internal_sampled_mrr@20:
        step2500 = 0.861953676
      checkpoint:
        /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt
      summary:
        /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_summary.json
    gate eval script:
      scripts/run_qa_m7f_anchor_union_m6e_anchor_focused_gate_eval_gpu0_remote.sh
    gate eval:
      status:
        Completed.
      tmux:
        ii42_qa_m7f_anchor_union_m6e_anchor_focused_gate_eval_gpu0_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7f_anchor_union_m6e_anchor_focused_gate_eval_gpu0_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-m6e-anchor-focused-gate-eval-v1
      summary:
        /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
      eval_count:
        20
      completed_at:
        2026-06-28T09:0x:xxZ
      passed_m6e_promotion_gate:
        none
      m6e_step4000_anchor:
        avg hit@100 = 0.995337814
        avg hit@50  = 0.983757645
        avg mrr@20  = 0.795947701
      best_avg_hit@100:
        checkpoint = m7f_step5000
        avg hit@100 = 0.995331645
        avg hit@50  = 0.983317643
        avg mrr@20  = 0.795609504
        avg delta hit@100 = -0.000006169
        avg delta hit@50  = -0.000440001
        avg delta mrr@20  = -0.000338197
        qa_heldout delta hit@100 = +0.000239432
        qa_heldout delta hit@50  = +0.001197040
        mix_dev_fullold delta hit@100 = -0.000251770
        mix_dev_fullold delta hit@50  = -0.002077043
      best_avg_hit@50:
        checkpoint = m7f_step9000
        avg hit@100 = 0.994666278
        avg hit@50  = 0.984973788
        avg mrr@20  = 0.799150348
        avg delta hit@100 = -0.000671536
        avg delta hit@50  = +0.001216143
        avg delta mrr@20  = +0.003202647
      best_avg_mrr@20:
        checkpoint = m7f_step7500
        avg hit@100 = 0.994183540
        avg hit@50  = 0.983453631
        avg mrr@20  = 0.806271344
        avg delta hit@100 = -0.001154274
        avg delta hit@50  = -0.000304013
        avg delta mrr@20  = +0.010323644
      all_checkpoint_avg_hit@100_delta:
        step3000  = -0.000701368
        step4000  = -0.000673831
        step5000  = -0.000006169
        step5500  = -0.000583321
        step7000  = -0.000511944
        step7500  = -0.001154274
        step8500  = -0.000272542
        step9000  = -0.000671536
        step10000 = -0.000713706
      per_family_diagnosis:
        step5000 almost matches the M6E recall anchor and improves qa_heldout,
        but still loses mix_dev_fullold mainly in old-Qa tail families:
          c6_continuity:nfcorpus rows=163 d_hit@100=-0.024539888
          c6_continuity:fiqa rows=284 d_hit@100=-0.014084518
          argument_failure:nfcorpus rows=1174 d_hit@100=-0.001703560
        Compared with M7C replacement, M7F greatly reduces average hit@100
        regression:
          M7C best avg hit@100 delta = -0.000320852
          M7F best avg hit@100 delta = -0.000006169
        Interpretation:
          The new M7C memory is not intrinsically harmful. The recall loss is
          mostly caused by reducing the proven old M5E/M6A memory mass from
          16k to 12k. The next test should preserve old 16k replay and add a
          small amount of new memory, preferably at lower row_weight.
      decision:
        Do not promote M7F. It is the strongest non-promoted result so far and
        validates anchor-preserving union as the right direction, but a fixed
        16k memory budget still under-replays old c6/nfcorpus/fiqa tails.

M7G: full old memory plus small low-weight new memory
  Purpose:
    Test additive M7C memory without reducing the proven M6E/M6A old memory.
  Rationale:
    M7F nearly ties M6E on avg hit@100, but its remaining loss is concentrated
    in old-Qa tail families, consistent with reducing old memory mass from
    16k to 12k. The next clean test is not another replacement ratio; it is
    old 16k unchanged plus a small low-weight new-memory supplement.
  Data policy:
    base rows:
      /home/huoju/leask/runs/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train
    old anchor memory:
      old_m6a_m5e target replay rows = 16,000
    new M7C memory:
      m7c_new target replay rows = 2,000
      row_weight = 3.0 for new rows.
  Training:
    from-zero, q192/d384, same M6E loss recipe, 10,000 steps.
  Decision:
    If M7G passes hard gate, it becomes the new recall anchor candidate and
    should get broad validation.
    If M7G still fails only in mix old tail, stop data-ratio experiments and
    move to explicit old-tail admission guard or per-family constrained loss.
  Execution:
    2026-06-28 build completed:
      script: scripts/run_qa_m7g_additive_recall_memory_build_remote.sh
      output:
        /home/huoju/leask/runs/ii42-qa-m7g-additive-recall-memory-v1/data/train_weighted
      log:
        /home/huoju/leask/logs/ii42_qa_m7g_additive_recall_memory_build_v1.log
      summary:
        base_rows = 104,521
        memory_rows = 18,000
        total rows = 122,521
        old_m6a_m5e replay rows = 16,000, row_weight = 6.0
        m7c_new replay rows = 2,000, row_weight = 3.0
        TRAINING_DATA_DO_NOT_DELETE.md present.
    2026-06-28 training started:
      script: scripts/run_qa_m7g_additive_q192d384_fromzero_b10000_gpu0_remote.sh
      tmux: ii42_qa_m7g_additive_q192d384_fromzero_gpu0_b10000_v1
      log:
        /home/huoju/leask/logs/ii42_qa_m7g_additive_q192d384_fromzero_gpu0_b10000_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7g-additive-q192d384-fromzero-b10000-v1
      leakage gate: passed.
    2026-06-28 training completed:
      done: 2026-06-28T10:11:03Z
      summary:
        /home/huoju/leask/runs/ii42-qa-m7g-additive-q192d384-fromzero-b10000-v1/bm25sae_stagea_summary.json
      saved checkpoints:
        500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500,
        5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000,
        9500, 10000.
      training split:dev metrics:
        step      hit@100       hit@50        mrr@20
        1         0.994140625   0.985351562   0.860176563
        500       0.994873047   0.985595703   0.849385858
        1000      0.994873047   0.987060547   0.847947657
        1500      0.995361328   0.987792969   0.852660894
        2000      0.995361328   0.988037109   0.857867241
        2500      0.993896484   0.988281250   0.855122507
        3000      0.994873047   0.987792969   0.856570244
        3500      0.995117188   0.989013672   0.862373173
        4000      0.994873047   0.989990234   0.857451081
        4500      0.995117188   0.990966797   0.860320508
        5000      0.995117188   0.991210938   0.858316064
        5500      0.995117188   0.989746094   0.860654712
        6000      0.995117188   0.988769531   0.854658782
        6500      0.995361328   0.990234375   0.849851727
        7000      0.994873047   0.991699219   0.853999317
        7500      0.995605469   0.991699219   0.852178276
        8000      0.995361328   0.991455078   0.859282911
        8500      0.994873047   0.991699219   0.857023358
        9000      0.994628906   0.991943359   0.860342920
        9500      0.995361328   0.991699219   0.859419703
        10000     0.995361328   0.991455078   0.855041206
      training split observation:
        Internal dev best hit@100 is step7500, but focused gate is the
        promotion source of truth.
    2026-06-28 focused M6E-anchor gate completed:
      script: scripts/run_qa_m7g_additive_m6e_anchor_focused_gate_eval_gpu0_remote.sh
      log:
        /home/huoju/leask/logs/ii42_qa_m7g_additive_m6e_anchor_focused_gate_eval_gpu0_v1.log
      output:
        /home/huoju/leask/runs/ii42-qa-m7g-additive-m6e-anchor-focused-gate-eval-v1
      summary:
        /home/huoju/leask/runs/ii42-qa-m7g-additive-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
      anchor:
        M6E step4000 avg hit@100 = 0.995337814
        M6E step4000 avg hit@50  = 0.983757645
        M6E step4000 avg mrr@20  = 0.795947701
      passed_m6e_promotion_gate:
        []
      best avg hit@100:
        checkpoint: m7g_step5000
        avg hit@100 = 0.994997829, delta = -0.000339985
        avg hit@50  = 0.984775960, delta = +0.001018316
        avg mrr@20  = 0.795313478, delta = -0.000634223
        qa_heldout hit@100 delta = -0.000239372
        mix_dev_fullold hit@100 delta = -0.000440598
      best avg hit@50:
        checkpoint: m7g_step8500
        avg hit@100 = 0.994838208, delta = -0.000499606
        avg hit@50  = 0.985844254, delta = +0.002086610
        avg mrr@20  = 0.800346643, delta = +0.004398942
      best avg mrr@20:
        checkpoint: m7g_step9000
        avg hit@100 = 0.994957924, delta = -0.000379890
        avg hit@50  = 0.985067040, delta = +0.001309395
        avg mrr@20  = 0.803784579, delta = +0.007836878
      family diagnosis:
        m7g_step5000 is the closest recall checkpoint but still loses both
        gate surfaces. Largest mix_dev_fullold hit@100 losses:
          c6_continuity:fiqa rows=284 d_hit@100=-0.021126747
          c6_continuity:nfcorpus rows=163 d_hit@100=-0.012269914
          entity_finance:fiqa rows=811 d_hit@100=-0.004932165
          argument_failure:nfcorpus rows=1174 d_hit@100=-0.001703560
        Largest qa_heldout hit@100 losses:
          scientific_biomedical_technical:scidocs rows=329 d_hit@100=-0.018237114
          argument_failure:nfcorpus rows=428 d_hit@100=-0.002336442
          beir_qa_fact:fever rows=627 d_hit@100=-0.001594901
          long_tail_stackexchange:cqadupstack rows=2519 d_hit@100=-0.000793934
      decision:
        Do not promote M7G. It improves hit@50/MRR on some later checkpoints
        but remains below M6E on the hard recall gate. Additive low-weight new
        memory is therefore not enough to make new-data supplementation
        recall-safe. The remaining losses are split across old c6/fiqa/nfcorpus
        tails and qa_heldout scientific/argument/fact families, so this is not
        just the M7F old-memory-budget issue.

M7H: old-tail guarded objective on M7G data
  Purpose:
    Test whether the remaining M7G recall loss is primarily an objective /
    optimization issue rather than a data-mixture issue.
  Rationale:
    M7G preserved full old memory and added only low-weight new memory, but
    still failed the hard hit@100 gate. Since M7G improves hit@50/MRR while
    slightly losing hit@100, the next clean recall-first test is to constrain
    training harder around old-tail rows instead of adding more data.
  Data:
    Reuse M7G additive training root:
      /home/huoju/leask/runs/ii42-qa-m7g-additive-recall-memory-v1/data/train_weighted
    No new embeddings or candidate mining.
  Training:
    from-zero q192/d384, 10,000 steps, same M6E/M7G base recipe with:
      coverage_batch_sampling = family_balanced
      weight_coverage_recall = 0.25
      weight_coverage_admission_noharm = 0.05
      coverage_admission_margin = 4.0
      weight_coverage_old_pairwise = 0.10
      coverage_pairwise_old_only_only = 1
      coverage_old_only_multiplier = 2.0
  Scripts:
    train:
      scripts/run_qa_m7h_oldtail_guard_q192d384_fromzero_b10000_gpu0_remote.sh
    focused gate:
      scripts/run_qa_m7h_oldtail_guard_m6e_anchor_focused_gate_eval_gpu0_remote.sh
  Gate:
    Same M6E step4000 two-surface hard gate. Promote only if avg hit@100 is
    higher and per-surface hit@100/hit@50 are no worse than M6E.
  Decision rule:
    If M7H passes, run broad validation and consider it the next recall anchor.
    If M7H improves hit@100 but does not pass, tune guard strength around
    old_pairwise/admission weights.
    If M7H still shows the same family losses, move to M7I family-guard replay.
  2026-06-28 training completed:
    done: 2026-06-28T11:30:36Z
    log:
      /home/huoju/leask/logs/ii42_qa_m7h_oldtail_guard_q192d384_fromzero_gpu0_b10000_v1.log
    output:
      /home/huoju/leask/runs/ii42-qa-m7h-oldtail-guard-q192d384-fromzero-b10000-v1
    summary:
      /home/huoju/leask/runs/ii42-qa-m7h-oldtail-guard-q192d384-fromzero-b10000-v1/bm25sae_stagea_summary.json
    saved checkpoints:
      500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500,
      5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000,
      9500, 10000.
    training split:dev metrics:
      step      hit@100       hit@50        mrr@20
      1         0.994140625   0.985595703   0.859354854
      500       0.995117188   0.986328125   0.857903659
      1000      0.995605469   0.987304688   0.853236377
      1500      0.994873047   0.987060547   0.849598050
      2000      0.995361328   0.988769531   0.854546130
      2500      0.995605469   0.988769531   0.860585749
      3000      0.994873047   0.989257812   0.860513628
      3500      0.994628906   0.988769531   0.858500600
      4000      0.995605469   0.989501953   0.858241618
      4500      0.995117188   0.989990234   0.856916010
      5000      0.995605469   0.991455078   0.853961349
      5500      0.995117188   0.989990234   0.855911911
      6000      0.995605469   0.990722656   0.856464326
      6500      0.996093750   0.990722656   0.857876062
      7000      0.994873047   0.990478516   0.851336896
      7500      0.995605469   0.989257812   0.853450537
      8000      0.995361328   0.988769531   0.858077109
      8500      0.996093750   0.989013672   0.852945328
      9000      0.995605469   0.989013672   0.859060168
      9500      0.994873047   0.989990234   0.854859769
      10000     0.996093750   0.989990234   0.862907171
    training split observation:
      Internal dev recall is stable through late training and reaches 0.99609
      at 6500/8500/10000, but focused gate remains the promotion source of
      truth.
  2026-06-28 focused M6E-anchor gate completed:
    script: scripts/run_qa_m7h_oldtail_guard_m6e_anchor_focused_gate_eval_gpu0_remote.sh
    log:
      /home/huoju/leask/logs/ii42_qa_m7h_oldtail_guard_m6e_anchor_focused_gate_eval_gpu0_v1.log
    output:
      /home/huoju/leask/runs/ii42-qa-m7h-oldtail-guard-m6e-anchor-focused-gate-eval-v1
    summary:
      /home/huoju/leask/runs/ii42-qa-m7h-oldtail-guard-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
    anchor:
      M6E step4000 avg hit@100 = 0.995337814
      M6E step4000 avg hit@50  = 0.983757645
      M6E step4000 avg mrr@20  = 0.795947701
    passed_m6e_promotion_gate:
      []
    best avg hit@100:
      checkpoint: m7h_step5000
      avg hit@100 = 0.995035470, delta = -0.000302345
      avg hit@50  = 0.983847558, delta = +0.000089914
      avg mrr@20  = 0.799534827, delta = +0.003587127
      qa_heldout hit@100 delta = -0.000478804
      mix_dev_fullold hit@100 delta = -0.000125885
    best avg hit@50:
      checkpoint: m7h_step4000
      avg hit@100 = 0.994890481, delta = -0.000447333
      avg hit@50  = 0.985090673, delta = +0.001333028
      avg mrr@20  = 0.794797987, delta = -0.001149714
    best avg mrr@20:
      checkpoint: m7h_step10000
      avg hit@100 = 0.995003998, delta = -0.000333816
      avg hit@50  = 0.984536558, delta = +0.000778913
      avg mrr@20  = 0.800190389, delta = +0.004242688
    family diagnosis:
      m7h_step5000 is the closest recall checkpoint. Largest qa_heldout
      hit@100 losses vs M6E:
        scientific_biomedical_technical:scidocs rows=329 d_hit@100=-0.024316132
        beir_qa_fact:fever rows=627 d_hit@100=-0.001594901
        beir_qa_fact:climate-fever rows=703 d_hit@100=-0.001422524
      Largest mix_dev_fullold hit@100 losses vs M6E:
        c6_continuity:nfcorpus rows=163 d_hit@100=-0.018404901
        entity_finance:fiqa rows=811 d_hit@100=-0.003699124
        c6_continuity:fiqa rows=284 d_hit@100=-0.003521144
      At m7h_step10000, the same families remain the main recall losses:
        qa_heldout scidocs d_hit@100=-0.030395150
        mix c6_continuity:nfcorpus d_hit@100=-0.012269914
        mix c6_continuity:fiqa d_hit@100=-0.010563374
        mix entity_finance:fiqa d_hit@100=-0.009864390
    decision:
      Do not promote M7H. It is slightly closer than M7G on avg hit@100
      (-0.000302 vs -0.000340), and it improves average MRR, but the hard
      recall gate still fails. The old-tail objective reduced the gap only
      marginally; the remaining failures are family-specific and recurring.
      Move to M7I family-guard replay instead of further global loss tuning.

M7I: M7G data plus family-guard replay
  Dependency:
    Run after M7H unless M7H passes.
  Purpose:
    Test whether explicit replay of failing families is needed, beyond loss
    weighting.
  Candidate data transform:
    Apply family_guard_replay to the M7G train root, prioritizing families
    that repeatedly cause hit@100 regression:
      old mix: c6_continuity:fiqa, c6_continuity:nfcorpus,
        entity_finance:fiqa, argument_failure:nfcorpus
      heldout-corresponding train families: scidocs, argument_failure,
        fever, cqadupstack, nfcorpus/fiqa
  Build recipe:
    base root:
      /home/huoju/leask/runs/ii42-qa-m7g-additive-recall-memory-v1/data/train_weighted
    output root:
      /home/huoju/leask/runs/ii42-qa-m7i-familyguard-replay-v1/data/train_weighted
    row_weight_cap = 8.0
    boosts:
      scidocs=8.0
      c6_continuity:nfcorpus=3.0
      c6_continuity:fiqa=2.5
      entity_finance:fiqa=2.0
      climate-fever=1.8
      cqadupstack=1.8
      beir_qa_fact:fever=1.2
      argument_failure:nfcorpus=1.2
    duplicate hard rows:
      scidocs=16 copies, min_positive_rank=20
      c6_continuity:nfcorpus=2 copies, min_positive_rank=20, max_rows=1200
      c6_continuity:fiqa=1 copy, min_positive_rank=20, max_rows=2000
      entity_finance:fiqa=1 copy, min_positive_rank=20, max_rows=1500
      climate-fever=1 copy, min_positive_rank=20, max_rows=1500
      cqadupstack=1 copy, min_positive_rank=20, max_rows=1500
    Rationale:
      M7G/M7H root has only 205 scidocs rows, 180 with positive rank >=20,
      while the recurring old-tail losses have many rows but many hard/late
      positives. M7I therefore duplicates hard rows instead of only scaling
      all rows in those families.
  Scripts:
    build:
      scripts/run_qa_m7i_familyguard_replay_build_remote.sh
    train:
      scripts/run_qa_m7i_familyguard_q192d384_fromzero_b10000_gpu0_remote.sh
    focused gate:
      scripts/run_qa_m7i_familyguard_m6e_anchor_focused_gate_eval_gpu0_remote.sh
  Training:
    Use the M7H old-tail guarded q192/d384 10k recipe on the M7I data root.
    This isolates explicit family replay as the main variable relative to M7H.
  Gate:
    Same M6E step4000 focused hard gate.
  2026-06-28 status:
    Activated because M7H did not pass and showed recurring family-specific
    hit@100 losses. Next implementation should build an explicit replay root
    from the M7G train root, then run the same from-zero q192/d384 10k recipe.
  2026-06-28 build completed:
    done: 2026-06-28T12:10:21Z
    log:
      /home/huoju/leask/logs/ii42_qa_m7i_familyguard_replay_build_v1.log
    output:
      /home/huoju/leask/runs/ii42-qa-m7i-familyguard-replay-v1/data/train_weighted
    summary:
      /home/huoju/leask/runs/ii42-qa-m7i-familyguard-replay-v1/data/train_weighted/family_guard_replay_summary.json
    rows:
      base_rows = 122,521
      duplicated_rows = 11,780
      total rows = 134,301
    copied embeddings/qrels:
      query_embeddings = 63,668
      doc_embeddings = 124,391
      qrels = 155,336
    duplicate_term_counts:
      scidocs = 2,880
      c6_continuity:nfcorpus = 2,400
      c6_continuity:fiqa = 2,000
      entity_finance:fiqa = 1,500
      climate-fever = 1,500
      cqadupstack = 1,500
    weighted_term_counts after build:
      scidocs = 3,085
      c6_continuity:nfcorpus = 9,812
      c6_continuity:fiqa = 16,922
      entity_finance:fiqa = 12,595
      climate-fever = 7,500
      cqadupstack = 5,207
      beir_qa_fact:fever = 12,011
      argument_failure:nfcorpus = 5,562
    implementation note:
      Initial build attempts inherited stale BASE_ROOT/OUTPUT_ROOT from the
      tmux server environment and were stopped immediately. The M7I build
      wrapper was fixed to pass explicit env values into tmux, then rerun with
      verified M7G base and M7I output paths.
  2026-06-28 training completed:
    done: 2026-06-28T12:59:13Z
    log:
      /home/huoju/leask/logs/ii42_qa_m7i_familyguard_q192d384_fromzero_gpu0_b10000_v1.log
    output:
      /home/huoju/leask/runs/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1
    summary:
      /home/huoju/leask/runs/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_summary.json
    saved checkpoints:
      500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500,
      5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000,
      9500, 10000.
    training split:dev metrics:
      step      hit@100       hit@50        mrr@20
      1         0.994140625   0.986328125   0.859035671
      500       0.993652344   0.986083984   0.864707708
      1000      0.994628906   0.988525391   0.847704172
      1500      0.994384766   0.986328125   0.858289540
      2000      0.994140625   0.989013672   0.857072413
      2500      0.995361328   0.987060547   0.855947793
      3000      0.995117188   0.986816406   0.856129587
      3500      0.995117188   0.986816406   0.853894949
      4000      0.993896484   0.988769531   0.861966848
      4500      0.994140625   0.988281250   0.858360291
      5000      0.994873047   0.989013672   0.856736779
      5500      0.994873047   0.988525391   0.852255225
      6000      0.995117188   0.989990234   0.850175321
      6500      0.996093750   0.989257812   0.849537253
      7000      0.994140625   0.988281250   0.852372885
      7500      0.995605469   0.990234375   0.852157652
      8000      0.995117188   0.989990234   0.850829840
      8500      0.995117188   0.989501953   0.846443057
      9000      0.995117188   0.989990234   0.850377381
      9500      0.996337891   0.989257812   0.851150513
      10000     0.995605469   0.989257812   0.847168505
    training split observation:
      Internal dev best hit@100 is step9500, but MRR is lower than M7H/M7G.
      Family replay changes the distribution enough that focused gate remains
      the only promotion source of truth.
  2026-06-28 focused M6E-anchor gate completed:
    script: scripts/run_qa_m7i_familyguard_m6e_anchor_focused_gate_eval_gpu0_remote.sh
    log:
      /home/huoju/leask/logs/ii42_qa_m7i_familyguard_m6e_anchor_focused_gate_eval_gpu0_v1.log
    output:
      /home/huoju/leask/runs/ii42-qa-m7i-familyguard-m6e-anchor-focused-gate-eval-v1
    summary:
      /home/huoju/leask/runs/ii42-qa-m7i-familyguard-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
    anchor:
      M6E step4000 avg hit@100 = 0.995337814
      M6E step4000 avg hit@50  = 0.983757645
      M6E step4000 avg mrr@20  = 0.795947701
    passed_m6e_promotion_gate:
      []
    best avg hit@100:
      checkpoint: m7i_step10000
      avg hit@100 = 0.995063007, delta = -0.000274807
      avg hit@50  = 0.984834969, delta = +0.001077324
      avg mrr@20  = 0.799077451, delta = +0.003129750
      qa_heldout hit@100 delta = +0.000079811
      mix_dev_fullold hit@100 delta = -0.000629425
    best avg hit@50:
      checkpoint: m7i_step8500
      avg hit@100 = 0.994903415, delta = -0.000434399
      avg hit@50  = 0.985206455, delta = +0.001448810
      avg mrr@20  = 0.796537995, delta = +0.000590295
    best avg mrr@20:
      checkpoint: m7i_step4000
      avg hit@100 = 0.993944108, delta = -0.001393706
      avg hit@50  = 0.983414292, delta = -0.000343353
      avg mrr@20  = 0.808223069, delta = +0.012275368
    family diagnosis:
      m7i_step10000 is the closest recall checkpoint. It flips qa_heldout
      overall hit@100 slightly positive, but fails mix_dev_fullold:
        qa_heldout avg d_hit@100 = +0.000079811
        mix_dev_fullold avg d_hit@100 = -0.000629425
      Largest qa_heldout hit@100 losses at step10000:
        scientific_biomedical_technical:scidocs rows=329 d_hit@100=-0.015197575
        argument_failure:nfcorpus rows=428 d_hit@100=-0.002336442
        beir_qa_fact:fever rows=627 d_hit@100=-0.001594901
        long_tail_stackexchange:cqadupstack rows=2519 d_hit@100=-0.000793934
      Largest qa_heldout hit@100 gains at step10000:
        scientific_biomedical_technical:nfcorpus rows=142 d_hit@100=+0.007042289
        beir_qa_fact:climate-fever rows=703 d_hit@100=+0.001422465
        beir_qa_fact:hotpotqa rows=2504 d_hit@100=+0.000399351
      Largest mix_dev_fullold hit@100 losses at step10000:
        c6_continuity:fiqa rows=284 d_hit@100=-0.028169036
        long_tail_stackexchange:stackexchange-accepted-answer rows=37 d_hit@100=-0.027027011
        entity_finance:fiqa rows=811 d_hit@100=-0.004932165
        beir_qa_fact:hotpotqa rows=3160 d_hit@100=-0.000949383
      Largest mix_dev_fullold hit@100 gains at step10000:
        argument_failure:nfcorpus rows=1174 d_hit@100=+0.000851810
        scientific_biomedical_technical:nfcorpus rows=2990 d_hit@100=+0.000668883
        c6_continuity:nfcorpus rows=163 d_hit@100=+0.000000000
    decision:
      Do not promote M7I. It is the closest of M7G/M7H/M7I on average
      hit@100 and proves explicit family replay can repair qa_heldout overall,
      but the gain is paid for by old mix regressions, especially c6/fiqa and
      entity/fiqa. This supports the current working model: global replay and
      family replay move recall mass between small hard families rather than
      creating a uniformly better recall frontier under the current objective.
      Further replay-only escalation is not recommended without changing the
      training/evaluation mechanism.

M7D: capacity plus unique-data combination
  Dependency:
    Only start if M7H/M7I or another later recall-safe experiment gives a
    positive hit@100 signal. M7B/M7C/M7G have rank/hit@50 signals but not
    recall-safe hit@100 signals.
  Purpose:
    Combine the best larger capacity with the best M7C data root.
  Gate:
    Must beat M6E step4000 on the hard promotion gate.

M7E: rank-stage exploration from frozen recall-best
  Priority:
    Lower than M7A/M7B/M7C because the current phase is recall-first.
  Purpose:
    Use M6E step4000 as recall-best and investigate whether a separate
    rank/MRR-oriented stage can improve MRR without reducing hit@100/hit@50.
  Candidate anchor:
    M6E step10000 has higher avg MRR but should not replace step4000 for
    recall unless it passes the exact same no-harm gate.
```

Recommended immediate next action:

```text
M7-0 broad validation, M7A seed-repeat, and M7B q224/q256 capacity smokes are
complete. M7C unique-memory replacement is also complete and did not pass the
M6E-anchor recall promotion gate. M7F nearly tied M6E but still failed due to
old-tail recall loss. M7G preserved full old memory and added low-weight new
memory, but still failed the M6E-anchor promotion gate. M7H old-tail guarded
objective was slightly closer on avg hit@100 but still failed the hard gate
with the same recurring family losses. M7I family replay is the closest on
avg hit@100 and repairs qa_heldout overall, but it regresses mix_dev_fullold,
especially c6/fiqa and entity/fiqa.

Run next:
  1. Do not promote M7G/M7H/M7I.
  2. Stop replay-only and global loss-weight variants for now.
  3. Diagnose why M7I repairs qa_heldout but moves loss into mix c6/fiqa and
     entity/fiqa:
       - compare positive-rank distributions and candidate overlap for these
         families between M6E and M7I;
       - inspect whether c6/fiqa/entity/fiqa positives are being displaced
         by replay-heavy scidocs/climate/cqadupstack rows;
       - test a smaller M7I-lite replay only if the diagnostic suggests replay
         strength, not objective capacity, is the direct cause.
  4. Otherwise move to mechanism changes: per-family constrained selection,
     checkpoint ensembling/union recall, or a recall-only selector before a
     separate ranker.

Rationale:
  Capacity above q192/d384 is not the next clean recall lever because q224/q256
  still regress hit@100 on old-Qa tail families. Data-ratio tests M7F/M7G
  show useful hit@50/MRR signal but not hard recall safety. M7H shows global
  training-method guards are not enough. M7I shows explicit replay can repair
  one surface while harming another, so the next clean question is no longer
  "which family should get more replay" but "how to prevent family-specific
  recall mass from being exchanged under one global checkpoint."
```
