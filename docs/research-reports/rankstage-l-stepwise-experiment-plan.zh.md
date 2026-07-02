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
hit@50/hit@100 no-harm
RRF-hit control and boundary loss below cap
no major family hotspot regression
```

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
  m6e_rank, m7f_rank, m7i_rank
  sparse_dot, bm25_score, dense_score if available
  qrel_label: positive | judged_negative | unjudged
  teacher_scores
  teacher_rank
  source_family
  candidate_bucket: top20 | 21-50 | 51-100 | 101-200 | 201-800
```

数据规则：

1. 每个 query 默认保留 top200；top100/top200 两档都要可评估。
2. qrel positive 可以用于 CE / LambdaNDCG label。
3. judged/adjudicated negative 可作为强 negative。
4. unjudged 不允许当强 negative，只能用于 teacher KL 或弱排序约束。
5. 训练 split 不可从 val/test 的 qrel 或 oracle gate 派生 label。

验收：

```text
slate count by surface/split/cohort reported
positive rank bucket histogram reported
unjudged ratio reported
teacher coverage by model reported
no duplicate query_id crosses train/val/test
```

## Step 5：Student S1/S2 训练

优先顺序：

```text
S1 = Qwen3-Reranker-0.6B LoRA
S2 = bge-reranker-v2-m3 continued fine-tune or LoRA
S3 = ModernBERT/GTE-style cross-encoder, only if S1/S2 expose truncation/capacity blocker
S4 = listwise LiT5/FiD/candidate-token transformer, research track only
```

目标函数：

```text
L =
  1.0 * L_qrel_ce
+ 1.0 * L_teacher_kl_over_slate
+ 1.5 * L_lambda_ndcg@20
+ 1.0 * L_pair_boundary
+ 0.5 * L_noharm_rrf_positive
+ 0.2 * L_permutation_consistency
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
hit@50/hit@100 no-harm
RRF-hit control loss <= teacher loss cap
boundary loss <= teacher loss cap
student-teacher rank correlation by bucket reported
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
