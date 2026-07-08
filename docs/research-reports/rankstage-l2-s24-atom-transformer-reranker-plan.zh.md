# RankStage-L2 S24 Atom Transformer Reranker Plan

更新时间：2026-07-07

## 结论先行

下一阶段目标不是继续训练 Qwen text student，也不是继续扩大 10 参数 linear head。

真正目标是：

```text
Qwen4 text teacher rerank result
  -> distill into frozen M6E atom representation
  -> train a listwise atom reranker head
  -> deploy without text/Qwen, only using SAE atoms and lightweight runtime features
```

S23a 已证明 frozen M6E atoms 上存在可学习 rerank 信号：

```text
ID test:
  M6E atom_score NDCG@20 = 0.888878
  S23a linear head NDCG@20 = 0.900672
```

但 S23b/S23c 也证明 10 参数 linear head 不能作为 always-on OOD reranker：

```text
Q1 OOD package test:
  original = 0.662403
  M6E atom = 0.629416
  S23a head = 0.617564

Q1 raw H160 gate_dev:
  original = 0.737240
  M6E atom = 0.716349
  S23a head = 0.700873
```

因此 S24 应该实现真正的 **listwise atom transformer reranker**，并且从第一版开始保留
fallback/no-harm 评测，不再把 linear head 当成可推广结构。

---

## 当前已确认状态

### Frozen retriever 基座

S24 固定使用 M6E step4000：

```text
alias = qa_recall_gate_best_m6e_step4000
checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
role = QA recall gate best, q192/d384
```

训练中必须保持：

```text
SAE encoder / atom dictionary frozen
retriever trainable parameters = 0
only rerank head trainable
```

### S20-S23 的教训

1. S20a full SAE fine-tune 路径不应继续。
   它证明 pipeline 能跑通，但 full retriever fine-tune 伤害排序。

2. S21/S23 linear head 是 sanity probe。
   它证明 atom rerank 有训练信号，但模型容量太小，不能学习 Qwen teacher 的 listwise
   rerank 规律。

3. OOD always-rerank 不成立。
   S23b/S23c 显示 linear head 在 OOD 上低于 M6E atom-only，必须引入更强结构和
   no-harm/fallback。

---

## Qwen4 数据构建配方

S24 继续使用已经验证过的 Qwen4 teacher / paired candidate 数据策略。关键点是：
Qwen4 只作为训练监督和评测对照，不进入最终部署。

### Teacher 口径

当前最可靠的小 teacher 口径：

```text
teacher = Qwen4 base no-finetune / Qwen3-Reranker-4B current teacher
calibration = negative_log_rank alpha=0.5
primary local rerank = local20 / depth20
depth expansion = depth100 for later S25+
```

历史确认：

```text
Qwen4 local20 alpha=0.5:
  stable positive NDCG
  lost_hit@20/50/100 = 0 in accepted local20 package

Qwen4 depth100 alpha=0.5:
  higher ceiling
  requires gate/fallback to avoid top20/top50 losses

P14 accepted behavior:
  depth100 when gate allows
  local20 fallback
  B800 fallback for missing scores
```

### S20/S23 local20 candidate root 构建

现有 S23 使用的 candidate roots 来自 S20：

```text
source_run_root =
  /home/huoju/leask/runs/rankstage-l2-s20-atom-v1/
  ii42-rankstage-l2-s20a-atom-local20-qwen4-b2recall020-smoke_20260707T002859Z

train_root      = ${source_run_root}/candidate_roots/train_local20
validation_root = ${source_run_root}/candidate_roots/validation_local20
test_root       = ${source_run_root}/candidate_roots/test_local20
```

构建脚本：

```text
scripts/build_rankstage_l_atom_candidate_root.py
```

核心输入：

```text
manifest =
  /home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json

train local20 score =
  /home/huoju/leask/runs/rankstage-l-p15b-train-audit-v1/
  qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z/
  calibrated/depth20/
  qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z_train_top100_depth20_negative_log_rank_a0p5.scores.jsonl

validation local20 score =
  /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/
  qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/
  calibrated/depth20/
  qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth20_negative_log_rank_a0p5.scores.jsonl

test local20 score =
  /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/
  qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/
  calibrated/depth20/
  qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth20_negative_log_rank_a0p5.scores.jsonl
```

Embedding roots：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_train_pplx_candidate_root_h160_clean
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_gate_dev_pplx_candidate_root_h160_clean
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_heldout_pplx_candidate_root_h160_clean
/home/huoju/leask/runs/m130-pplx-corpus
```

S20 的局部训练集只选这些 dataset：

```text
fever fiqa hotpotqa msmarco nfcorpus quora
```

构建参数：

```text
candidate_k = 20
source_family = rankstage_l2_s20a_qwen4_local20
row_weight_mode = source
missing_score_action = skip
missing_embedding_action = skip
```

生成 row 的语义：

```text
candidate_doc_ids = B800 top candidates truncated to candidate_k
labels / qrel_grades = qrel supervision
bm25_scores = source BM25 scores
dense_scores = calibrated Qwen4 teacher scores aligned to candidate_doc_ids
query/document embeddings = PPLX embedding used by frozen M6E encoder
```

### Depth100 数据扩展

S24 首版先做 local20。S25 起扩展 depth100，因为真正超过 local20 ceiling 需要学习
rank 21-100 的 headroom rescue。

已存在 depth100 score 文件：

```text
train depth100 =
  /home/huoju/leask/runs/rankstage-l-p15b-train-audit-v1/
  qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z/
  calibrated/depth100/
  qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z_train_top100_depth100_negative_log_rank_a0p5.scores.jsonl

validation depth100 =
  /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/
  qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/
  calibrated/depth100/
  qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth100_negative_log_rank_a0p5.scores.jsonl

test depth100 =
  /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/
  qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/
  calibrated/depth100/
  qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth100_negative_log_rank_a0p5.scores.jsonl
```

Depth100 数据不能直接 always-rerank；必须带 P14-style gate/fallback/no-harm 训练目标。

---

## 新 rerank 网络结构

### 设计目标

S24 reranker 要学习的是：

```text
Qwen4 text teacher 的 listwise 排序模式
在 frozen M6E atom 空间中的可解释投影
```

部署时输入不包含文本：

```text
query active atoms
candidate document active atoms
M6E atom_score
BM25/original rank/runtime scalar features
```

### 输入

每个 query slate 包含 K 个候选，S24 默认 K=20。

对 query 和每个 document，从 frozen M6E retriever 得到：

```text
query_z: active atom ids + weights
doc_z_i: active atom ids + weights
atom_score_i: normalized sparse dot / M6E score
```

每个 candidate token 的特征：

```text
doc atom pooled embedding
query-doc overlap atom pooled embedding
query-doc product atom pooled embedding
scalar features:
  M6E atom_score
  BM25 score / normalized BM25
  original rank / reciprocal rank / log rank
  overlap_count / overlap_frac
  overlap_mass
  product_mass
  doc_l0 / doc_l1 / doc_max
```

Atom id embedding：

```text
atom_id_embedding: trainable table inside rerank head
size: n_features x d_atom, e.g. 16384 x 64
```

这不违反 frozen atom 约束：SAE encoder、dictionary、atom activations 都不更新；
训练的是 head 对 fixed atom ids 的解释方式。

### S24a 结构：Atom Slate Transformer

首版结构保持小而真正 listwise：

```text
AtomPooler:
  weighted mean / max pool over doc atoms
  weighted mean / max pool over query-doc overlap atoms
  weighted mean / max pool over query-doc product atoms

CandidateEncoder:
  concat(atom pooled vectors, scalar features)
  MLP -> d_model

SlateTransformer:
  2 layers
  d_model = 128
  heads = 4
  FFN = 256
  dropout = 0.1
  input tokens = K candidate tokens
  no causal mask

ScoreHead:
  LayerNorm
  Linear(d_model -> 1)
  output rerank score per candidate
```

推荐 residual 输出：

```text
final_score_i = base_score_i + delta_i
base_score_i = row_minmax(M6E atom_score_i) + beta * row_minmax(BM25_i)
```

其中 `delta_i` 初始为 0。这样初始行为接近 M6E/BM25 baseline，减少训练初期破坏。

### S24b 结构：Gated Residual Reranker

如果 S24a OOD 仍不稳，第二版加入 query-level gate：

```text
gate = sigmoid(QueryGate(query/slate features))
final_score = base_score + gate * delta
```

训练时给 gate 加 no-harm 目标：

```text
enable rerank if teacher beats base and does not lose top20/top50 positives
fallback if teacher/local head would hurt existing positives
```

S24b 的目标不是让 head always-on，而是让模型学 P14 的 fallback 行为。

---

## Loss 设计

保留当前有效的 teacher/student 配对策略，但把打分网络换成 listwise transformer。

### Listwise teacher distillation

```text
KL(softmax(student_scores / T), softmax(qwen4_scores / T))
```

默认：

```text
T = 1.0
weight = 0.15 - 0.30
```

### Qrel positive CE

```text
positive_weighted_multi_ce(student_scores, qrel_labels)
```

保持 qrel 正例优先，避免纯 teacher imitation 复制 teacher 的局部错误。

### Teacher pairwise rank loss

从 Qwen4 score 中抽：

```text
teacher top positives / high-score docs
teacher low-score negatives
```

训练：

```text
student(pos) > student(neg) + margin
```

### No-harm pairwise loss

必须新增/加强对 M6E/BM25/original positives 的保护：

```text
if M6E/BM25/original has qrel positive in top20/top50:
  student must not push it below boundary competitors
```

S24a 可先复用当前 `bm25_noharm_pairwise_loss`，但应扩展成：

```text
m6e_noharm_pairwise_loss
original_rank_noharm_loss
boundary_top20_top50_loss
```

### Delta regularization

为了避免 OOD 上大幅扰动：

```text
L_delta = mean(abs(delta))
L_order = pairwise penalty when student changes top positives without teacher/qrel support
```

---

## 实验计划

### S24.0 数据审计

目标：确认 S24 训练数据是否足以训练 atom transformer。

输出：

```text
rankstage_l2_s24_data_ledger.json
```

检查项：

```text
rows by split/dataset/category
candidate_k
positive_at_zero_rate
teacher vs M6E atom delta by query
teacher beats M6E atom count
teacher worse than M6E atom count
OOD family overlap
```

Go / no-go：

```text
必须有足够 teacher-beats-M6E 和 teacher-worse-than-M6E 样本
否则无法同时学 rerank 和 fallback
```

### S24a local20 atom transformer smoke

训练：

```text
frozen checkpoint = M6E step4000
candidate_k = 20
train/eval/test roots = S20 local20 roots
network = Atom Slate Transformer
steps = 1000 initially
batch_size = 64 or 128
selection = validation head_model.ndcg@20
```

验收：

```text
ID test:
  head NDCG@20 > M6E atom_score NDCG@20
  head MRR@20 >= M6E atom_score MRR@20
  hit@20 / recall@20 no regression

also compare:
  BM25
  dense/Qwen teacher
  row_order
```

最低通过线：

```text
test ΔNDCG@20 vs M6E atom >= +0.010
test ΔMRR@20 vs M6E atom >= 0
retriever trainable = 0
```

### S24b OOD eval

不重新训练，直接评估 S24a best：

```text
Q1 OOD gated package:
  validation/candidate_roots/q1_pplx_gate_dev
  test/candidate_roots/q1_pplx_gate_dev

Q1 raw H160:
  q1_gate_dev_pplx_candidate_root_h160_clean
  q1_heldout_pplx_candidate_root_h160_clean
```

验收分两档：

Hard promotion gate：

```text
overall OOD head >= M6E atom_score on NDCG@20
no major category regression
bootstrap lower CI >= 0 vs M6E atom
```

Diagnostic gate：

```text
if overall negative but specific categories positive:
  proceed to gated reranker
else:
  revise architecture/loss before more training
```

### S24c gated residual reranker

如果 S24a OOD 不稳，加入 gate：

```text
base = M6E atom / original order
rerank = transformer head
gate = query/slate no-harm classifier
final = if gate then rerank else base
```

训练 gate labels：

```text
positive gate:
  Qwen teacher improves NDCG@20 vs base
  no lost hit@20/50

negative gate:
  teacher or student would hurt top20/top50 positives
  weak/ceiling rows where base already perfect
```

验收：

```text
OOD gated final >= base on NDCG@20
lost_hit@20/50/100 = 0
coverage reported
```

### S25 depth100 extension

只有 S24 local20 OOD gate 有正结果后再做。

目标：

```text
learn headroom rescue from B800 rank 21-100
preserve top20/top50 no-harm
approximate P14 depth100/local20 fallback policy
```

数据：

```text
candidate_k = 100
teacher = Qwen4 depth100 alpha=0.5
fallback target = Qwen4 local20 alpha=0.5 / M6E base
```

训练必须显式包含：

```text
accepted_gate_ndcg20_win
depth_worse_than_local20
guard_depth_loses_top20
guard_depth_loses_top50
rrf_hit_control
headroom_21_50
```

### S26 BEIR/MTEB-like representative eval

当 S24/S25 通过 Q1 OOD gate 后，跑更完整的 BEIR/MTEB-style eval：

```text
MTEB eng v2 10-task local matrix
BEIR selected official roots
Q1 raw/gated roots
```

主指标：

```text
NDCG@10 / NDCG@20
MRR@20
Recall@20/100
lost_hit@20/50/100
per-family deltas
```

---

## 实现清单

### 新脚本

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
scripts/run_rankstage_l2_s24a_m6e_atom_transformer_gpu0.sh
scripts/run_rankstage_l2_s24b_m6e_atom_transformer_ood_eval_gpu0.sh
scripts/audit_rankstage_l2_atom_transformer_categories.py
```

### 复用脚本

```text
scripts/build_rankstage_l_atom_candidate_root.py
scripts/eval_rankstage_l2_frozen_atom_head.py
scripts/train_rankstage_l2_frozen_atom_head.py  # only as baseline/reference
```

### 运行约束

```text
host = homeai
gpu = GPU0 only
docker = nvcr.io/nvidia/pytorch:26.03-py3
long jobs = tmux detached session
must log:
  command
  output_root
  log_path
  tmux session
  checkpoint path
```

禁止：

```text
do not use GPU1
do not unfreeze M6E retriever
do not delete checkpoints
do not promote always-rerank from ID-only evidence
```

---

## 判断标准

### 成功

```text
ID:
  improves M6E atom_score NDCG@20 and MRR@20

OOD:
  at least no worse than M6E atom_score overall
  no large category regression
  no hit@20/50/100 regression

Deployment shape:
  no text
  no Qwen
  frozen M6E atoms + trainable rerank/gate head only
```

### 部分成功

```text
ID positive, OOD negative, but some OOD categories positive
```

这种情况不算 architecture 失败，但说明必须进入 gated reranker；不能扩大 always-on head。

### 失败

```text
ID cannot beat M6E atom_score
or OOD categories broadly negative even with gate/no-harm
or improvements rely on unfreezing retriever
```

---

## 下一步执行建议

1. 先实现 S24a Atom Slate Transformer，保持 local20 和 M6E frozen。
2. 跑 1000-step smoke，不追长训。
3. 立即跑 S24b OOD eval；如果 OOD 仍负，先做 gate/no-harm，不扩大参数。
4. 只有 local20 OOD gate 通过后，再进入 depth100/S25。

S24 的核心问题不是“能不能在训练集上拟合 Qwen4”，而是：

```text
能不能把 Qwen4 text rerank 的可泛化部分投影到 M6E atom 空间，
并且知道什么时候不要 rerank。
```
