Stage-A 计划，这个版本把 Stage-A 当作一个独立阶段：目标不是直接 promotion，而是训练出一个从零初始化、可进入后续 Stage-B 的强 init。Stage-B 训练方式先不定，只规定 Stage-A 需要交付哪些 checkpoint、统计和判断结果。

---

# Stage-A 计划：Q2-StageA-SimpleA13-LT

## 0. 核心原则

Stage-A 不再使用“大杂烩 loss”。本轮只遵守三个原则：

```text
1. 一个主目标：
   retrieval-native multi-positive CE。

2. 一个小辅助：
   A13-lite old-only pairwise gate，只在指定 old-only rows 上启用。

3. 其余全部先作为 monitor / gate：
   reconstruction、teacher-KL、complement、noharm、usage balance、DF budget、
   dead atom revival 都不作为默认主 loss。
```

这样做的理由很直接：`simple_c6` 的有效性来自极简训练目标，只保留 multi-positive CE、固定 fusion、不保护 dense teacher、不用 reconstruction/complement、不学习 scale；同时它在 MRR/MAP、SAE-only R@100、SAE@1000、postings 和 concentration 上优于复杂 C6。  A13 分支的有效信号也不是 broad teacher imitation，而是 **old-only pairwise gate** 这种窄约束；RLT-Q1 报告明确要求 old-only pairwise 只能 gate 到 old-only flag，不能放大 broad old-teacher pairwise。

---

# 1. Stage-A 的目标

Stage-A 只回答一个问题：

```text
能否从零训练出一个比当前失败 new_init 明显更好的 SAE init，
并在 q64/d96 + m310-style latent scorer 下具备可进入 Stage-B 的 retrieval geometry？
```

它不是最终检索模型，不要求直接超过 H160 step7000、M438a 或 simple-c6，但必须满足：

```text
1. 不重复 Q1 new_init 的失败。
2. q64/d96 下 retrieval smoke 明显好于旧 new_init。
3. q96/d192 高容量视图能提供更强 coverage / bridge signal。
4. atom usage / postings concentration 没有塌陷。
5. old-only bucket 确实被 A13-lite 辅助项改善。
```

Q1-DATA 四格 ablation 已经说明，旧 `new_init` 在 old_data 和 Q1-DATA 上都弱于 old_init，并且 D1 全程领先 D3；所以不能再假设“new_init 只是训练步数不足”。

---

# 2. 模型结构

## 2.1 基本配置

```text
Model:
  d_model = 1024
  n_features = 16384
  shared query/doc atom dictionary
  no query/doc side adapter in first version
  positive TopK activation
  dynamic active_k override enabled in encoder forward
```

第一轮不改成 32768 atoms，也不加 side adapter。现在最大问题不是容量绝对不足，而是从零 init、active profile、scorer alignment 和 evaluation proxy。先保持 `n_features=16384`，保证和 simple-c6、Q1-DATA、RLT-Q1 结果可比。

## 2.2 active-k profile

主部署目标：

```text
query_active_k = 64
doc_active_k   = 96
```

高容量训练起点：

```text
query_active_k = 96
doc_active_k   = 192
```

active-k schedule：

```text
0% - 10%:
  q_k = 96
  d_k = 192

10% - 70%:
  linear anneal:
    q_k: 96 -> 64
    d_k: 192 -> 96

70% - 100%:
  q_k = 64
  d_k = 96
```

这里有一个硬性实现要求：**active-k 必须在 encoder forward 阶段生效**，不能只在 eval 或 scorer 阶段截断。RLT-Q1 已经明确记录：只在 eval 改 active-k 无效；q64/d96 是当前较优成本点，q96/d192 可作为容量/teacher profile。

---

# 3. Stage-A scorer

## 3.1 主 scorer：m310-style latent score

Stage-A 从第一步就用 m310-style latent scorer，不再用早期 RLT 的 sqrt/sqrt/sum/b=0.75。

```text
latent_score_m310(q, d) =
  Σ_{a ∈ active(q) ∩ active(d)}
    query_raw_activation(q, a)
  * idf(a)
  * binary_doc_tf(d, a)
```

配置：

```text
doc tf: binary
query transform: raw
length mode: l0
b = 0.0
no hard DF cap in primary training
```

RLT-Q1 报告显示，m310-style 设计是主要正贡献：binary doc tf、raw query、l0 length、`b=0.0`、不依赖 hard DF cap，并且从 init 阶段把这个 scorer 前置到训练后，FIQA/NFCorpus 有明显收益。

## 3.2 辅助 scorer：sparse dot

保留 sparse dot 作为几何辅助，但不让它主导。

```text
sparse_dot_score(q, d) =
  normalized sparse dot(q_z, d_z)
```

Stage-A training score：

```text
score_A =
  1.0 * normalize(latent_score_m310)
+ 0.5 * normalize(sparse_dot_score)
```

不把 BM25 放进 Stage-A training score。原因是 Stage-A 的目标是训练 SAE atom geometry；如果 BM25 进入 loss，它可能承担过多排序信号，使随机/弱 SAE 也能借 BM25 得到低 loss。BM25 只在 Stage-A eval 中作为 diagnostic fusion view，不参与 Stage-A 梯度。

## 3.3 IDF / DF 统计

因为模型从零训练，atom DF 会随训练变化，所以不能只用一次 frozen IDF。

建议实现：

```text
Training:
  idf_train 用 rolling EMA doc-DF snapshot。
  每 250 或 500 steps 从 indexed doc sample / candidate doc bank 更新一次。

Evaluation:
  每个 saved checkpoint 都重算 exact doc DF / IDF / doc length。
  所有 frozen-score eval 使用 checkpoint-specific IDF。
```

需要输出：

```text
idf_snapshot_path
df_snapshot_path
doc_length_snapshot_path
head_atom_list
atoms_crossing_df_threshold
```

Stage-A 不能让 train/eval 使用不同含义的 IDF，否则 full-corpus smoke 会被误读。

---

# 4. Loss 设计

## 4.1 主 loss：multi-positive CE

```text
L_main =
  CE_multi(score_A, qrels)
```

具体形式：

```text
L_main(q) =
  - log
      Σ_{d ∈ positives(q)} exp(score_A(q,d) / τ)
    / Σ_{d ∈ candidates(q)} exp(score_A(q,d) / τ)
```

这是 Stage-A 的唯一主目标。它延续 simple-c6 的教训：先让 qrel positives 在 candidate set 中排上去，不用 teacher-KL、complement、reconstruction、noharm、learned scale 等复杂项。

## 4.2 小辅助：A13-lite old-only pairwise

只在 old-only rows 上启用：

```text
L_old_only_pair =
  max(0, margin - score_A(q, d_pos_old) + score_A(q, d_neg))
```

默认参数：

```text
weight_old_only_pairwise = 0.01
margin = 0.05
old_only_multiplier = 8.0
```

硬约束：

```text
coverage_pairwise_old_only_only = true
only judged/qrel positives as positives
negative 优先 judged nonrelevant 或明确低标签 doc
unjudged high-score FP 不直接作为 negative
```

默认总 loss：

```text
L_A =
  1.00 * CE_multi(score_A, qrels)
+ 0.01 * old_only_pairwise_gated
```

这里的 `0.01` 是上限级别。第一轮 ablation 会单独验证它是否有收益。不要把 old-only pairwise 放大到 0.05 / 0.10，也不要加 broad old KL。A13 的记录是 old-only signal 有效，但 naive KL / broad bridge-heavy 不适合作主线。

---

# 5. 明确不加入的 loss

默认 Stage-A 不加入：

```text
reconstruction
cosine reconstruction
teacher-KL
dense_scores KL
complement CE
BM25 noharm pairwise
final hard pairwise
SAE hard pairwise
row_weight v1/v2
TREC explicit negative loss
NDCG-aware row-pair loss
usage balance loss
DF/fanout budget loss
dead atom revival loss
learned global fusion scale
```

其中 reconstruction、teacher-KL、complement、unfreeze scale 等在历史 probe 中都有边界：dense preservation 更好不等于 ranking 更好；reconstruction 会让表示更像 dense，但增加 fanout/DF pressure 并伤 final ranking；complement 虽可局部降低 dense-hit miss，但整体 ranking 负向。

usage balance、DF/fanout、dead atom revival 这轮先不做 loss。它们进入 monitor 和 checkpoint gate。如果 Stage-A 出现明显 atom collapse，再开一个独立 ablation，而不是在第一版混入。

---

# 6. 数据计划

## 6.1 主数据 root

Stage-A 使用 Q1-DATA/H160 clean 体系作为主数据基底，但不是直接混所有来源。

优先使用：

```text
Q1-DATA H160 clean train root
C6 continuity rows
A13 old-only rows
FIQA/NFCorpus bridge rows
SciFact evidence/top-rank diagnostic rows，但不加 pairwise repair loss
MS MARCO / TREC / BRIGHT 只低权重或只做 heldout/gate
```

Q1-DATA 的有效设计包括 source-balanced data bank、typed hard-negative bank、noharm/failure-domain bank、frozen split/lineage tracking、candidate source 与 hard-negative source 分离；同时报告明确要求 human qrels 优先，TREC/BRIGHT 做 heldout/gate，MS MARCO 低权重使用，不覆盖多域 human qrels。

## 6.2 采样比例

第一版建议：

```text
50% Q1-DATA H160 clean human-qrel rows
20% C6 continuity rows
15% A13 old-only / old-reference bridge rows
10% FIQA/NFCorpus bridge rows
5%  SciFact evidence/top-rank diagnostic rows
```

先不要加入 mined-hard overlay 作为训练负例。Q1 mined-hard 结果显示，`high_score_false_positive` 虽有 candidate-surface 信号，但 unjudged FP 作为训练负例风险高，尤其会伤 SciFact；多个 mined-hard overlay 在 M311 上低于 H160 clean。

## 6.3 old-only rows 的定义

如果复用 A13 现有 flags，直接沿用。

如果需要重建，建议定义为：

```text
old_only_positive:
  qrel positive 被 old reference / old m310b / A13 q96 teacher 高排名覆盖，
  但在 BM25 或当前 weak latent score 中覆盖不足。

old_only_pair:
  positive = judged qrel positive
  negative = judged nonrelevant 或在 candidate set 中高分但低标签 doc
  unjudged doc 不直接作为 negative
```

每条 row 必须保留：

```text
old_only_flag
old_reference_source
positive_doc_id
negative_doc_id
negative_judgement_type
candidate_source_flags
dataset_id
query_split
```

---

# 7. 训练轨迹

## 7.1 Stage-A Smoke：配方筛选

先跑 4 个短实验，不直接长训。

```text
steps = 2000
save = 250, 500, 1000, 1500, 2000
candidate_k = 160
batch_size = 现有 H160 可承受配置
optimizer = AdamW
bf16 = on
torch.compile = SAE scope only, optional
```

四个实验：

| Run           | 配方                                   | 目的                   |
| ------------- | ------------------------------------ | -------------------- |
| A0-direct     | CE(score_A) only，无 warmup，无 old pair | 检查纯简单目标是否已足够         |
| A1-anneal     | CE(score_A) + active-k anneal        | 验证 k schedule 本身     |
| A2-A13lite    | A1 + 0.01 old-only pairwise          | 验证 A13-lite 是否有独立收益  |
| A3-usage-soft | A2 + 0.003 usage/DF soft reg         | 只在 A2 geometry 不稳时运行 |

第一轮优先跑 A0/A1/A2。A3 不是默认主线，只是防 collapse 对照。

## 7.2 Stage-A Main：长训

从 smoke 中选最简单有效配方。

```text
steps = 8000 或 9000
save = 500,1000,1500,2000,3000,4000,5000,6000,7000,8000,9000
active-k schedule:
  0-10%   q96/d192
  10-70%  q96/d192 -> q64/d96
  70-100% q64/d96
```

选择 checkpoint 时不要默认最后一步。Q1-DATA H160 clean 9k 的 full-corpus 最优是 step7000，不是训练末尾 step9000；candidate-surface best 也不是 M311 best。

---

# 8. Stage-A 评估

Stage-A 评估只做 frozen-checkpoint scoring，不做 Stage-B 训练。

## 8.1 每个 checkpoint 必跑

```text
1. M311 full-corpus smoke:
   datasets = scifact, nfcorpus, fiqa
   profiles:
     q64/d96
     q96/d192
     q48/d96 cost view

2. Official M310-style surface smoke:
   q64/d96
   m310-style scorer
   single main policy only

3. Geometry audit:
   dead_atom_ratio_q64
   dead_atom_ratio_d96
   live_atom_count
   activation_entropy
   top1% postings share
   doc DF Gini
   query high-DF mass
   atom usage histogram
   atom DF p50/p90/p99
   atoms crossing high-DF threshold

4. Retrieval geometry:
   latent-only R@100
   latent-only R@1000
   sparse-dot-only R@100/R@1000
   latent+dot R@100/R@1000
   first_positive_top20
   first_positive_top100
   old-only bucket recall/MRR
   dataset-level deltas

5. Cost:
   postings touched
   candidate docs opened
   top atom posting mass
```

Probe 指标有诊断价值，但不能单独 promotion；最终仍要 full-corpus quality、noharm、domain robustness、pseudo/CN-T0、postings/cost gate。

## 8.2 需要比较的 reference pack

每个 Stage-A checkpoint 必须和以下对象同面比较：

```text
old_init / M160A Stage-A reference
failed Q1 new_init
A13 Stage-A init
simple_c6 Stage-B checkpoint as geometry upper reference
RLT-Q1 M428a/M438a as downstream target reference
```

注意：simple-c6 是 Stage-B 后 checkpoint，不能要求 Stage-A 直接达到它的 ranking 指标；但它的 geometry frontier 很重要。simple-c6 的 SAE@1000、atom margin、top1% postings share、doc DF Gini 是非常有价值的参考。

---

# 9. Stage-A 通过标准

## 9.1 硬失败条件

任一出现，停止该配方：

```text
1. q64/d96 dead_atom_ratio 明显高于 failed new_init。
2. live_atom_count 明显低于 failed new_init。
3. top1% postings share 或 doc DF Gini 大幅恶化。
4. query high-DF mass 上升，且 latent-only R@1000 下降。
5. q96/d192 视图不优于 q64/d96，说明高容量 path 没释放 signal。
6. old-only bucket 没改善，A13-lite 无效。
7. SciFact smoke 明显 collapse。
```

## 9.2 最低通过条件

Stage-A 进入后续讨论，至少要满足：

```text
1. 明确超过 failed Q1 new_init。
2. q64/d96 frozen score 不低于 A13 init 的同面 smoke，或接近但 geometry 更健康。
3. q96/d192 frozen score 明显高于 q64/d96，证明 capacity path 有用。
4. top1% postings share / doc DF Gini 不比 failed new_init 更差。
5. old-only rows 的 positive rank 明显改善。
6. candidate gate 与 full-corpus smoke 不冲突，或者冲突被明确记录。
```

## 9.3 强通过条件

```text
1. q64/d96 M311 smoke 接近 old_init。
2. q96/d192 smoke 超过 old q32 reference。
3. old-only bucket、FIQA/NFCorpus bridge bucket 同时提升。
4. SciFact 不下降。
5. latent-only R@1000 不下降。
6. top1% postings share / doc DF Gini 朝 simple-c6 方向改善。
```

---

# 10. 输出物

Stage-A 完成后必须产出：

```text
1. best_stagea_q64d96.pt
   主 deploy-profile init。

2. best_stagea_q96d192.pt
   高容量 teacher/source-profile init，不直接部署。

3. df_idf_snapshots/
   每个候选 checkpoint 的 doc DF、IDF、doc length、head atom list。

4. stagea_geometry_report.md
   dead atoms、usage、entropy、DF/Gini、postings、old-only bucket。

5. stagea_full_corpus_smoke_report.md
   M311 / M310-style smoke，按 q64/d96、q96/d192、q48/d96 分开。

6. stagea_ablation_table.csv
   A0/A1/A2/A3 每个 checkpoint 的统一指标。

7. stagea_decision.md
   明确写：
     pass / fail
     使用哪个 checkpoint 进入 Stage-B 讨论
     哪些 loss 仍然禁用
     是否需要重新做 Stage-A
```

---

# 11. 实现 checklist

必须改或确认的代码点：

```text
1. SAE forward 支持 active_k_override：
   query_active_k 和 doc_active_k 可分别调度。

2. active-k schedule 在 training forward 生效：
   不能只 eval 截断。

3. 增加 m310-style latent scorer：
   doc_binary_tf
   query_raw
   l0 length
   b=0.0
   no hard DF cap in primary training

4. score_A 固定权重：
   latent_weight = 1.0
   sparse_dot_weight = 0.5
   BM25_weight = 0.0 for Stage-A loss

5. fusion weights frozen：
   不训练全局 latent/dot scale。

6. old-only pairwise gate：
   only if old_only_flag == true
   loss weight = 0.01
   negatives must be judged or explicitly safe

7. IDF snapshot：
   train rolling EMA
   eval exact recompute

8. logging:
   loss_main
   loss_old_only_pair
   old_only row count
   active_k current
   dead atom ratio
   top1% postings share
   doc DF Gini
   q/d high-DF mass
```

---

# 12. 推荐运行顺序

```text
Step 0:
  固定 reference pack。
  统一 failed new_init、old_init、A13 init 的 Stage-A smoke eval。

Step 1:
  跑 A0-direct 2000 steps。

Step 2:
  跑 A1-anneal 2000 steps。
  如果 A1 不优于 A0，说明 k-anneal 未提供收益，需要检查 active_k override 是否真的生效。

Step 3:
  跑 A2-A13lite 2000 steps。
  只看 old-only bucket、FIQA/NFCorpus bridge、整体 geometry 是否改善。

Step 4:
  只有 A2 geometry 不稳时跑 A3-usage-soft。
  否则不跑。

Step 5:
  选最简单有效配方，跑 Stage-A main 8000/9000 steps。

Step 6:
  对所有 saved checkpoints 跑 M311/M310-style frozen eval 和 geometry audit。

Step 7:
  写 Stage-A decision report。
```

---

# 13. 当前默认配方

如果现在要直接开主线，我建议默认从 A2 开始，但仍保留 A0/A1 对照：

```text
Run name:
  q2-stagea-simplea13-lt-a2-main

Init:
  from scratch

Architecture:
  d_model = 1024
  n_features = 16384
  shared dictionary
  active_k schedule q96/d192 -> q64/d96

Score:
  score_A =
    1.0 * norm(latent_m310_binary_raw_l0_b0)
  + 0.5 * norm(sparse_dot)

Loss:
  1.00 * CE_multi(score_A, qrels)
+ 0.01 * old_only_pairwise_gated

No:
  reconstruction
  teacher KL
  complement
  noharm
  NDCG pair
  TREC negative
  mined-hard unjudged FP negatives
  learned fusion scale

Save:
  500,1000,1500,2000,3000,4000,5000,6000,7000,8000,9000

Select:
  M311 full-corpus smoke
  official M310-style smoke
  geometry/cost audit
  old-only bucket
```

---

## 最终版本一句话

Stage-A 这次不再做复杂预训练。它的主线是：

```text
from-scratch SAE
+ q96/d192 -> q64/d96 active-k annealing
+ m310-style latent scorer
+ sparse-dot auxiliary
+ clean multi-positive CE
+ tiny gated A13 old-only pairwise
+ full-corpus smoke / geometry gate 选 checkpoint
```

通过 Stage-A 后，再根据 `best_stagea_q64d96.pt` 和 `best_stagea_q96d192.pt` 的结果决定 Stage-B 是否走 clean CE、q96 teacher source、focused repair 或其他路径。

---

# 14. Stage-B 后置消融补充：IDF-weighted sparse_dot / high-DF regularization

## 14.1 排期约束

这组实验不进入当前 Stage-B 主线，不插队当前已列出的实验矩阵。

执行顺序必须保持：

```text
1. 完成当前 B2 main clean CE。
2. 完成 B2 saved checkpoints 的 B4 full-corpus / official / geometry sweep。
3. 若 B2 合格，完成 B5 low-LR continuation、soup 和 fusion calibration。
4. 若触发条件成立，完成 B6 SciFact top-rank repair + clean recovery。
5. 若触发条件成立，完成 B7 oldpos safe-pair repair + clean recovery。
6. 只有以上计划内实验完成并产出决策后，才补做本节消融。
```

本节实验只作为 ablation / diagnosis，不得作为跳过 B2/B4/B5/B6/B7 的理由。

## 14.2 动机

B2 使用：

```text
score_B =
  1.0 * norm(latent_m310_binary_raw_l0_b0)
+ 1.0 * norm(sparse_dot)
+ 0.75 * norm(BM25)
```

其中 `latent_m310` 分支有 latent IDF / BM25-style weighting，但 `sparse_dot` 分支是 normalized sparse dot，没有 IDF。若 clean CE 发现某些 broad atom 能在 H160 candidate surface 上稳定提高 positive 排序，这些 atom 可能同时在 query/doc 侧被强化，进入更多 doc 的 top-k，从而推高 high-DF atom count。

因此本节消融要验证：

```text
是否可以通过 sparse_dot IDF 降权，
在不明显损失 B2 full-corpus quality 的前提下，
降低 high-DF 扩散并恢复 latent-only / SAE-only geometry。
```

## 14.3 B8：IDF-weighted sparse_dot smoke

第一优先消融：

```text
Run:
  q2-stageb-b8-idf-weighted-sparsedot-smoke-v1

Init:
  A1-anneal best

Data:
  H160 clean root

Profile:
  q64/d96
  B-m310 base profile

Change:
  sparse_dot branch uses detached latent IDF.

Preferred first variant:
  query-side IDF:
    sparse_dot_idf = dot(query_z * idf^gamma, doc_z)
  gamma = 0.5

Alternative second variant:
  symmetric IDF:
    sparse_dot_idf = dot(query_z * idf^(gamma/2), doc_z * idf^(gamma/2))
  gamma = 0.5

Loss:
  CE_multi only

Steps:
  2000 or 3000 smoke

No:
  high-DF penalty
  noharm
  teacher KL
  reconstruction
  complement
  oldpos / old-only
  pairwise
```

IDF 必须是 detached diagnostic/scoring weight，不允许通过 IDF 统计路径反传。

训练、candidate eval、M311/official eval 必须使用同一 sparse_dot-IDF scorer 语义，避免 train/eval mismatch。

## 14.4 B9：high-DF regularizer smoke

只有当 B8 不能有效降低 high-DF 扩散，且 B2/B5 full-corpus checkpoint 的主要 blocker 明确是 high-DF / latent-only geometry 退化时，才做 B9。

候选正则：

```text
df_ratio = mean((doc_z > 0), over=batch_docs)
loss_high_df = mean(relu(df_ratio - 0.12)^2)
```

第一版限制：

```text
Run:
  q2-stageb-b9-highdf-reg-smoke-v1

Init:
  A1-anneal best

Data:
  H160 clean root

Profile:
  B-m310

Loss:
  CE_multi(score_B, qrels)
+ lambda_high_df * loss_high_df

lambda_high_df:
  1e-4 first
  1e-3 only if 1e-4 has no effect and full-corpus quality does not drop

Steps:
  <= 2000 smoke first
```

风险：

```text
1. 直接压 high-DF 可能只是让模型换一批 broad atom 扩散。
2. 某些 high-DF atom 可能是真实 domain anchor，硬压会伤 recall。
3. 如果只压 doc_z，不约束 query high-DF mass，可能不能解决 query-doc broad match。
```

因此 B9 必须弱权重、短训、完整记录 geometry，并且不能作为主线替代。

## 14.5 消融通过标准

B8/B9 只有满足以下条件才保留：

```text
1. high-DF atom count 明显低于 B2 同 step。
2. SAE-only / latent-only R@1000 或 H160 sae_hit20 不下降，最好恢复。
3. bm25_sae_mrr20 / hit20 不明显低于 B2 同 step。
4. M311 + official sparse / M310-style smoke 不退化。
5. SciFact 不出现 top-rank collapse。
6. full-corpus cost / postings concentration 不恶化。
```

若只降低 high-DF，但 full-corpus macro 或 SciFact 下降，则记录为 geometry regularization negative，不进入主线。
