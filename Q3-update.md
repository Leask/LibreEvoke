# 修正版 Q3 计划

## 0. 新总结构

```text
Q3.0  SAE channel autopsy
Q3.1  strict SAE-only train/eval implementation
Q3.2  Q3 data root construction
Q3.3  tri-seed short continuation
Q3.4  focused repair + base recovery
Q3.5  long continuation to over-M310B
Q3.6  full benchmark / compatibility validation
```


---

# 1. Q3.0：SAE channel autopsy

这是现在最优先的阶段。

目的不是训练，而是回答：

```text
Q2 的 SAE-only 为什么接近 0？
FIQA 为什么完全为 0？
```

必须对三个 Q2 seed 都跑：

```text
B5 step1500
B2 step6000
B5 step2500
```

同时保留 old M310B 作为 reference benchmark，但不作为 teacher。

## 1.1 autopsy 输出项

每个 seed、每个 domain、每个 scorer 输出：

```text
query active atom count
doc active atom count
qrel-positive q/d atom overlap
positive overlap zero-rate
first positive rank
first positive top20 / top100
positive candidate inclusion under SAE-only posting heap
sparse_dot score distribution
latent_bm25 score distribution
m310_plus_sparse score distribution
FIQA positive coverage
top atom DF
high-DF contribution
postings touched
candidate docs opened proxy
```

Phase -1 检查 query/doc active count、qrel-positive atom overlap、FIQA zero root cause、scorer parity、q64/d96 vs q96/d192 probe、positive inclusion 和 first-positive rank；只有至少一个 Q2 seed 有非平凡 positive overlap、q96/d192 能改善 coverage、且 scorer parity 没坏，才继续 Stage-B continuation。

## 1.2 必跑 scorer

```text
sparse_dot
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
```

active profile：

```text
q64/d96 primary
q96/d192 coverage probe
```

## 1.3 autopsy 判读

### Case A：没有 positive posting overlap

```text
FIQA q64/d96 overlap = 0
FIQA q96/d192 overlap = 0
SciFact/NFCorpus overlap 也很低
```

判断：

```text
Stage-B continuation 不成立。
问题不是 loss 小修，而是 representation / init / active overlap 没形成。
```

动作：

```text
停止 Q3.3 continuation
转入 Q3-StageA / representation recovery branch
```

这不违反“Q2 体系继续训练”的目标，因为它仍然是 Q2 体系，只是从 Stage-B 小修切换到 Q2 representation recovery。

### Case B：overlap 有，但 rank 很差

```text
positive overlap > 0
first positive 多在 top100 之后
latent_bm25 / m310_plus_sparse 能打到但排不上去
```

判断：

```text
可以进入 SAE-only CE continuation。
优先修 ranking / top-rank。
```

动作：

```text
Q3.1 + Q3.2 后进入 tri-seed short continuation
```

### Case C：q64/d96 不行，q96/d192 明显改善

```text
q64/d96 FIQA zero
q96/d192 FIQA positive overlap > 0
```

判断：

```text
active capacity 是主要瓶颈之一。
```

动作：

```text
保留 q64/d96 为主目标
但增加 q96/d192 smoke branch
必要时做 q96/d192 -> q64/d96 annealed recovery
```

### Case D：candidate 有 positive，但训练/eval scorer 不一致

```text
candidate surface 上能看到 positive
cached-gate SAE-only 不动
或者 sparse_dot / latent_bm25 / emitted score 不一致
```

判断：

```text
train/eval parity 是根因之一。
```

动作：

```text
先修 scorer path，不训练。
```

---

# 2. Q3.1：strict SAE-only train/eval implementation

这个阶段是 review 里最关键的工程修正。

原 Q3 写的是：

```text
CE(latent_m310 SAE-only)
```

但当前代码主 CE 实际是：

```text
final_scores = final_bm25_sae_scores(sae_scores, bm25_scores, ...)
loss_single  = CE(final_scores, positive)
loss_multi   = CE(final_scores, labels)
```

这意味着只设置 `--sae-score-mode latent_bm25` 还不等于 BM25 不进主训练面。review 建议补 `--primary-loss-score semantic`，让 `loss_single/loss_multi/row_pairwise` 明确使用 `sae_scores` 而不是 `final_scores`。

## 2.1 新增训练参数

建议实现：

```text
--primary-loss-score final|semantic
```

语义：

```text
final:
  loss 使用 final_scores
  即当前 Q2 Stage-B 旧行为

semantic:
  loss 使用 sae_scores
  即 Q3 SAE-only 主训练行为
```

Q3 默认：

```text
--primary-loss-score semantic
```

## 2.2 Q3 默认 scorer

主版本：

```text
--primary-loss-score semantic
--sae-score-mode latent_bm25
--latent-bm25-tf-transform binary
--latent-bm25-query-transform raw
--latent-bm25-length-mode l0
--latent-bm25-b 0.0
```

备选版本：

```text
--primary-loss-score semantic
--sae-score-mode m310_latent_plus_sparse_dot
--m310-latent-score-weight 1.0
--m310-sparse-dot-weight 0.1
```

sweep 只允许：

```text
m310_sparse_dot_weight = 0.1 / 0.25
```

BM25 只用于：

```text
candidate discovery
diagnostic
secondary eval
deployment compatibility
```

不能进入 primary CE。

## 2.3 checkpoint selection 也要拆开

当前 periodic eval / best checkpoint selection 仍偏 candidate-surface / fusion，不等于 SAE-only full-corpus gate。review 建议把短训选择和 promotion 选择分开。

修正为：

```text
short-train selection:
  local SAE-only candidate-surface smoke

promotion selection:
  scifact/nfcorpus/fiqa cached-gate SAE-only macro

final selection:
  full available benchmark SAE-only
  + M311 / official / TREC / noharm / stress / cost compatibility
```

任何 candidate-surface 指标只能 smoke/debug，不能 promotion。Q2 报告也强调 candidate gate 不能作为 promotion，因为 candidate surface 和 official/full-corpus ranking 会失配。

---

# 3. Q3.2：data root construction

review 对数据部分的约束要完全采纳。

核心原则：

```text
train_root、pair_root、diagnostic_root 物理隔离。
```

因为当前 loader 只要 row 进入 train root，`labels` 就会进入 CE；它没有可靠的 `diagnostic_only=true` 或 `exclude_from_ce=true` 过滤语义。review 明确指出，不能把 oldpos / stress / pseudo / unjudged blocker 混进普通 train root。

## 3.1 三类 root

### A. train_root

只放允许进入 CE denominator 的 rows：

```text
q3_q2_sae_train_root_v0
```

允许：

```text
H160 clean subset
train/dev qrels-backed positives
FIQA coverage rows with safe labels
SciFact qrels-backed rows
NFCorpus qrels-backed rows
```

禁止：

```text
unjudged blocker
LLM pseudo negative
oldpos diagnostic-only row
M310B high-rank unjudged candidate
candidate_k=2 pseudo pair placeholder
```

### B. pair_root

只放 safe judged/adjudicated pairs：

```text
q3_q2_sae_safe_pair_root_v0
```

允许 negative：

```text
judged nonrelevant
graded lower relevance
adjudicated hard negative
```

如果没有安全 negative：

```text
pair_root = empty
pair loss = 0
```

review 明确说当前 Q2 roots 中 blocker 多为 unjudged，safe judged/adjudicated pair root 尚未存在，所以 safe pair root 通过审计前，Phase 2 pair loss 必须默认为 0。

### C. diagnostic_root

只用于 eval/audit：

```text
q3_q2_sae_diagnostic_root_v0
```

包含：

```text
oldpos gap
unjudged blockers
LLM pseudo candidates
stress rows
high-DF suspicious candidates
M310B coverage candidates
```

不进入 CE，不进入 pair loss。

## 3.2 qrels leakage 处理

review 对 official qrels 的提醒也要采纳。

如果最终还用 scifact/nfcorpus/fiqa cached-gate 和 old M310B 对比，那么同一批 final test qrels 不能直接进入 train。review 建议区分 train/dev/test，train 只用 official train/dev qrels 或 query-disjoint qrels-derived rows，heldout 用 query-disjoint proxy，final cached-gate 只在所有 tuning 决策冻结后使用。

修正为：

```text
train:
  official train/dev qrels where available
  query-disjoint qrels-derived rows
  adjudicated pairs from non-final benchmark queries

dev:
  q3_q2_sae_dev_proxy_v0
  query-disjoint
  domain-balanced

heldout:
  q3_q2_sae_heldout_proxy_v0
  never used for training decisions except gate reporting

final:
  old M310B comparable cached-gate
  only after recipe/search decisions are frozen
```

如果某个 BEIR 数据集只有 test qrels：

```text
test qrels 只能 final/audit
不能作为 train CE root
```

---

# 4. Q3.3：tri-seed short continuation

只有 Q3.0–Q3.2 通过后，才进入 continuation。

## 4.1 seed

```text
S1 = B5 step1500
S2 = B2 step6000
S3 = B5 step2500
```

保留 tri-seed 是必要的。B5 step1500 是 M311-main quality profile，B2 step6000 是 safe/cost fallback，B5 step2500 是 official/TREC/oldpos diagnostic；Q2 报告也明确三者定位不同，不能假设 B5 step1500 一定是 SAE-only 最佳 seed。

## 4.2 第一轮不要跑满 27 组

review 建议不要一开始跑完整：

```text
3 seeds × 3 lr × 3 checkpoints
```

先跑：

```text
3 seeds
× 1 lr
× 250 / 500 steps
```

建议第一轮：

```text
lr = 1e-6
steps = 250 / 500
active = q64/d96
loss = SAE-only CE
pair loss = 0 unless safe_pair_root passes audit
```

只有至少一个 seed 过 Gate 1a，再扩展：

```text
lr = 5e-7 / 1e-6 / 2e-6
steps = 250 / 500 / 750
```

review 的推荐执行顺序也是：先冻结 eval manifest、跑 autopsy、补 strict SAE-only train path、构建 roots，然后才进入 tri-seed short continuation；第一轮只跑 `3 seeds x 1 lr x 250/500`，如果没有 seed 达到 Gate 1a，不扩展矩阵。

## 4.3 Phase 2 loss 修正

原计划：

```text
SAE CE + small pair loss
```

修正为：

```text
SAE CE only
pair loss = 0
```

只有 safe pair manifest 通过以下审计，才允许 pair sweep：

```text
safe_judged_negative_pairs > 0
all negative labels are judged/adjudicated
query split is train/dev only
no final benchmark leakage
```

通过后再试：

```text
pair loss weight = 0.01 / 0.03 / 0.05
```

---

# 5. Gate 重写

review 对 Gate 1 的拆分是对的。原来的 Gate 1 把 coverage 和 ranking 混在一起，如果 FIQA coverage 没恢复，NDCG/MAP 没有解释性。

## Gate 0：eval/train parity

```text
Q2 baseline reproduced
old M310B target locked
scorer config locked
DF/IDF snapshot locked
active profile locked
cached-gate launcher locked
```

## Gate 1a：channel coverage

```text
FIQA positive atom overlap > 0 on heldout
FIQA SAE posting candidate includes at least one qrel-positive
macro R@100 > Q2 baseline by >= 2x
q96/d192 probe improves coverage or q64/d96 already has nontrivial overlap
```

## Gate 1b：ranking escape

```text
macro NDCG@10 >= 0.02
macro MAP@100 >= 0.01
first_positive_top100 improves in every domain
FIQA R@100 > 0
```

review 建议 Gate 1a 用 coverage 指标，Gate 1b 再看 ranking escape，包括 macro NDCG/MAP 和 first_positive_top100。

## Gate 2：Q2 collapse escape

```text
macro R@100   >= 0.20
macro MRR@20  >= 0.05
macro NDCG@10 >= 0.05
macro MAP@100 >= 0.02
```

## Gate 3：usable SAE

```text
macro R@100   >= 0.45
macro MRR@20  >= 0.20
macro NDCG@10 >= 0.20
macro MAP@100 >= 0.10
```

## Gate 4：M310B-80%

```text
R@100    >= 0.534654
MRR@20   >= 0.475074
NDCG@10  >= 0.403710
MAP@100  >= 0.331015
```

## Gate 5：over-M310B primary target

```text
R@100    >= 0.675000
MRR@20   >= 0.600000
NDCG@10  >= 0.510000
MAP@100  >= 0.420000
```

## Gate 6：full benchmark / compatibility

```text
full available benchmark SAE-only table
M311 fusion
official sparse
TREC g0/g01
oldpos
stress
runtime/cost
noharm
```

review 也建议明确：三域 macro 是 primary research target，最终 promotion 还需要 full available benchmark SAE-only table，以及 M311/official/TREC/noharm/cost compatibility。

---

# 6. Stop / escalation 条件

这部分必须写进 Q3，否则很容易“继续长训但没有可解释失败”。

## Stop A：channel 不可训

```text
Phase -1 shows no positive posting overlap for FIQA
at both q64/d96 and q96/d192.
```

动作：

```text
stop Stage-B continuation
open Q3-StageA / representation recovery branch
```

## Stop B：短训无效

```text
After 750 steps,
SAE-only macro does not exceed Q2 baseline by >= 2x.
```

动作：

```text
do not long-train
audit loss / data / scorer / active profile
```

## Stop C：单域修复导致其他域 collapse

```text
FIQA recovers but NFCorpus or SciFact drops > 20% relative.
```

动作：

```text
run base recovery
do not continue focused repair
```

## Stop D：safe pair root 为空

```text
safe judged pair root has zero safe negatives.
```

动作：

```text
pair loss disabled
no pseudo-pair promotion
```

## Stop E：只在 candidate smoke 上提升

```text
candidate-surface improves
cached-gate SAE-only does not improve
```

动作：

```text
do not promote
audit train/eval mismatch
```

review 明确建议加入这些停止条件，尤其是如果 Q2 init 的 positive posting overlap 极低，就不要在 B5/B2/B5-2500 上长训，而要转 representation/init branch。

---

# 7. 修正版执行顺序

最终 Q3 应该按这个顺序执行。

## Step 1：冻结 Q3 eval manifest

```text
q3_eval_manifest_v1:
  checkpoints:
    B5 step1500
    B2 step6000
    B5 step2500
    old M310B reference

  datasets:
    scifact
    nfcorpus
    fiqa

  active:
    q64/d96
    q96/d192 probe

  scorers:
    sparse_dot
    latent_bm25 binary/raw/l0/b0
    m310_latent_plus_sparse_dot

  metrics:
    R@100
    MRR@20
    NDCG@10
    MAP@100
    first_positive_top20/top100
    positive atom overlap
    postings/cost
```

## Step 2：实现并运行 SAE channel autopsy

输出一个 `q3_sae_channel_autopsy_v1.tsv/json`，回答：

```text
FIQA zero 是因为：
  candidate generation 没碰到 positive？
  q/d active atom 没 overlap？
  overlap 有但 score 排不动？
  active capacity 不够？
  scorer train/eval 不一致？
```

## Step 3：补 strict SAE-only train path

实现：

```text
--primary-loss-score final|semantic
```

Q3 默认：

```text
--primary-loss-score semantic
```

并把 periodic smoke eval 和 cached-gate promotion eval 分开。

## Step 4：构建 Q3 roots v0

```text
q3_q2_sae_train_root_v0:
  H160 clean subset
  FIQA coverage rows
  SciFact/NFCorpus qrels-backed rows
  no diagnostic-only rows

q3_q2_sae_safe_pair_root_v0:
  only judged/adjudicated negative pairs
  if none, keep empty and disable pair loss

q3_q2_sae_diagnostic_root_v0:
  oldpos / stress / pseudo / unjudged blocker
  eval/audit only

q3_q2_sae_heldout_proxy_v0:
  query-disjoint
  never used for train
```

## Step 5：tri-seed short continuation

```text
seeds:
  B5 step1500
  B2 step6000
  B5 step2500

first sweep:
  lr = 1e-6
  steps = 250 / 500
  active = q64/d96
  loss = SAE-only CE
  pair loss = 0 unless safe pair root audited
```

只有过 Gate 1a，再扩展：

```text
lr = 5e-7 / 1e-6 / 2e-6
steps = 250 / 500 / 750
```

## Step 6：focused repair

顺序仍保留原计划，但加前置条件：

```text
FIQA coverage repair
  only if autopsy shows coverage is recoverable

SciFact top-rank repair
  only if safe pairs or graded evidence exist

NFCorpus/base recovery
  mandatory after any focused repair
```

## Step 7：long continuation

只有满足：

```text
Gate 1a pass
Gate 1b pass
after 750 steps macro >= 2x Q2 baseline
cached-gate improves, not only candidate smoke
```

才进入：

```text
2k / 4k / 6k / 9k continuation
```

---

# 8. 对原 Q3 计划的具体修改清单

## 保留

```text
Q2 体系继续训练
不使用 M310B teacher
不做 M310B distillation
SAE-only primary target
tri-seed screening
FIQA -> SciFact -> NFCorpus recovery
最终目标超过 old M310B SAE-only
```

## 修改

```text
Phase 0 前增加 Phase -1 SAE channel autopsy
训练主 loss 必须从 final_scores 切到 sae_scores
pair loss 默认关闭，直到 safe pair root 审计通过
official/test qrels 不直接进 train
diagnostic-only root 与 train root 物理隔离
Gate 1 拆成 coverage gate 和 ranking gate
加入 stop/escalation 条件
第一轮 tri-seed 不跑满 27 组
```

## 删除或降级

```text
直接从 Phase 2 开训：删除
默认 10% safe pair root：降级为 conditional
oldpos / pseudo / unjudged blocker 混入 train：删除
candidate-surface selection promotion：删除
```

---

# 9. 更新后的 Q3 一页版

可以把 Q3.md 的开头改成下面这段：

```text
Q3 的目标是让 Q2 体系通过继续训练，在 SAE-only benchmark 上超过 old M310B。
Q3 不使用 M310B checkpoint，不做 M310B teacher distillation，也不把 M310B rank 当 label。
M310B 只作为 benchmark target、scorer/data coverage 经验来源和 final reference。

但由于当前 Q2 SAE-only 与 old M310B 存在数量级差距，且 FIQA SAE-only 为 0，
Q3 不直接从 Stage-B continuation 开始。

Q3 首先执行：
  Q3.0 SAE channel autopsy
  Q3.1 strict SAE-only train/eval implementation
  Q3.2 safe data/root construction

只有当至少一个 Q2 seed 在 q64/d96 或 q96/d192 下显示非平凡 positive posting overlap，
strict SAE-only loss path 实现完成，且 train/pair/diagnostic roots 物理隔离后，
才进入 Q3.3 tri-seed short continuation。

Q3 promotion 以 scifact/nfcorpus/fiqa SAE-only cached-gate macro 为 primary research target；
最终 promotion 需要 full available benchmark SAE-only table 和 M311/official/TREC/noharm/stress/cost compatibility。
```

---

# 最终判断

这份 review 应该基本采纳。

修正后的策略是：

```text
不要放弃 Q2 continuation。
但也不要现在直接 continuation。
```

准确执行顺序是：

```text
1. 先证明 Q2 SAE channel 仍有可训练信号；
2. 再确保训练代码真的用 SAE-only CE；
3. 再确保数据 root 不把 unjudged/pseudo/diagnostic rows 当 negative；
4. 再做小矩阵 tri-seed continuation；
5. 只有 cached-gate SAE-only 真提升，才进入 focused repair 和 long continuation。
```

