# Q3 Plan Feasibility Review

日期：2026-06-23

审查对象：`Q3.md`

对照对象：

- 当前 Q2 Stage-B 代码与 wrapper。
- 当前 Q2 vs old M310B SAE-only benchmark 结果。
- M310B / RLT-Q1 可复现训练轨迹。

## 总结判断

`Q3.md` 的方向是对的：如果目标是超过 old M310B 的 SAE-only 表现，下一阶段必须从
M311/fusion-first 切到 SAE-only-first，不能继续用 BM25/fusion 分数替 SAE channel
承担排序信号。

但按当前代码和已有数据，`Q3.md` 还不是一个可以直接启动训练的执行计划。它更像研究方向草案。
主要漏洞有四个：

1. 当前 Q2 SAE-only 与 M310B 的差距是数量级级别，不是小幅 continuation 可自然追回的差距。
2. 训练脚本现有主 CE 仍使用 `final_bm25_sae_scores`，并非严格 SAE-only CE。
3. safe judged/adjudicated pair root 尚未存在，Q2 B16 审计已证明当前 blocker 多为 unjudged。
4. official qrels / M310B official roots 若直接进 train，存在 benchmark leakage 风险，必须先区分 train/dev/test 或另建 heldout proxy。

因此建议把 Q3 改成：

```text
Q3.0 = SAE channel autopsy + eval/train parity implementation
Q3.1 = Q2-SAE train/eval infrastructure
Q3.2 = data root and safe pair root construction
Q3.3 = tri-seed short continuation
Q3.4+ = focused repair / recovery / long continuation
```

不要直接从 `Q3.md` 的 Phase 2 开始训练。

## 关键证据

### 1. 当前差距太大，必须先诊断 channel 是否可训

old M310B SAE-only 三域 macro：

```text
R@100    = 0.668318
MRR@20   = 0.593842
NDCG@10  = 0.504637
MAP@100  = 0.413769
```

当前 Q2 最强 SAE-only：

```text
R@100    = 0.041183  # B5 step2500
MRR@20   = 0.013499  # B2 step6000
NDCG@10  = 0.007206  # B5 step2500
MAP@100  = 0.003035  # B5 step2500
```

相对 old M310B，Q2 最好点只有：

```text
R@100    ~= 6.16%
MRR@20   ~= 2.27%
NDCG@10  ~= 1.43%
MAP@100  ~= 0.73%
```

并且 FIQA 在 Q2 SAE-only 下仍是全 0。

这说明 Q3 不能先假设“Q2 架构只缺 Stage-B 数据面”。更稳妥的假设应是：

```text
Q2 SAE channel 可能同时缺：
  scorer parity
  query/doc active overlap
  positive posting coverage
  full-corpus candidate generation signal
  train/eval score consistency
  possibly also init/Stage-A representation
```

在这些诊断跑完之前，250/500/750 step short continuation 的结果即使失败，也无法判断是数据不够、
loss 不对、score 不对、active profile 不对，还是 Q2 init 本身不适合 SAE-only。

### 2. 当前训练代码不等于 Q3 写的 SAE-only CE

`Q3.md` 要求主训练：

```text
CE(latent_m310 SAE-only)
```

或：

```text
CE(normalized(latent_m310) + 0.1~0.25 * normalized(sparse_dot))
```

当前 `scripts/research_sae_m130_bm25sae_stage_b_train.py` 支持这些 semantic scorer：

```text
--sae-score-mode sparse_dot
--sae-score-mode latent_bm25
--sae-score-mode m310_latent_plus_sparse_dot
```

其中 `m310_latent_plus_sparse_dot` 确实会返回：

```text
m310_latent_score_weight * row_minmax(latent_scores)
+ m310_sparse_dot_weight * row_minmax(sparse_scores)
```

但主 CE 现在不是直接用 `sae_scores`，而是：

```text
final_scores = final_bm25_sae_scores(sae_scores, bm25_scores, ...)
loss_single  = CE(final_scores, positive)
loss_multi   = CE(final_scores, labels)
```

也就是说，只靠设置 `--sae-score-mode latent_bm25` 还不能保证 BM25 不进主梯度/主排序面。
可以通过 `--initial-bm25-scale` 很小并 freeze scale 来近似，但这不是 Q3 所描述的严格 SAE-only
训练。Q3 应该补一个明确实现项：

```text
--primary-loss-score semantic
```

或等价开关，使 `loss_single/loss_multi/row_pairwise` 明确使用 `sae_scores` 而不是
`final_scores`。

同时 periodic eval / best checkpoint selection 当前也走 `evaluate_all_groups -> bm25_sae_model`
和 `selection_metric`，仍不是 SAE-only full-corpus gate。Q3 需要把训练时 smoke eval 和最终
cached-gate eval 分开。

### 3. pair loss 能力存在，但 safe pair 数据不存在

代码侧已经支持 row-local pair loss：

```text
old_teacher_pairwise_preferences:
  positive_index
  negative_index

--loss-row-pairwise-preference
--row-pairwise-rank-weight-mode ndcg_gap
```

也支持 graded pairwise：

```text
--loss-sae-graded-pairwise
--graded-pairwise-positive-min-grade
--graded-pairwise-negative-max-grade
```

但 loader 只读取 `candidate_rows.jsonl` 里的既有字段。它不会知道某个 row 是
diagnostic-only，也不会判断 pair negative 是否 safe judged/adjudicated。当前 Q2 审计结论是：

```text
Current M311 FIQA/NFCorpus/SciFact roots do not contain explicit nonpositive qrels.
Regression blockers are therefore unjudged, not safe judged negatives.
Do not train repair pairs from these blockers without external adjudication or a
different qrels source with explicit nonrelevant judgments.
```

所以 `Q3.md` 里的 `10% q3_q2_sae_safe_pair_root` 是必要项，但当前还不是已满足项。
在 safe pair root 真实生成并通过审计前，Phase 2 的 pair loss 应默认为 0。

### 4. diagnostic-only 数据不能直接混进 train root

`Q3.md` 多处写到：

```text
diagnostic-only unjudged / LLM / oldpos 不进 CE denominator
```

但当前 loader 行为是：

- 必须有至少一个 positive label。
- 只要 row 进入 train root，`labels` 就进入 CE。
- 没有 `trainable=false`、`diagnostic_only=true` 或 `exclude_from_ce=true` 过滤机制。
- `row_weight=0` 可以近似排除 CE，但 row 仍会加载、采样、进入 pair/noharm/diagnostics，容易造成误解。

因此 Q3 的 root 构建必须采用物理隔离：

```text
train_root:
  只放允许进 CE 的 rows

pair_root:
  只放 safe judged/adjudicated pair rows

diagnostic_root:
  oldpos / stress / pseudo / unjudged blocker 只用于 eval/audit
```

如果希望一个 root 内混合，需要先补 loader/filter 语义。

### 5. M310B 轨迹里有效的不是“长训”，而是 init + repair + recovery + pair supervision

M310B/RLT-Q1 可复现轨迹的关键路径是：

```text
A13 old-only pairwise Stage-A init
-> q96/d192 teacher probe
-> M427a FIQA focused repair
-> M428a base recovery
-> M436a SciFact wide policy pair rows
-> M438a NDCG-aware row-pair training
-> M310-style cached gate validation
```

这里有三个对 Q3 很重要的含义：

1. M310B 的强项不是单纯由 H160 clean CE 产生。
2. focused repair 后必须做 base recovery，否则容易变成单域专项模型。
3. top-rank 提升依赖 explicit pair preferences / graded evidence；无安全 negative 时不能用 pseudo pair 代替。

`Q3.md` 已经吸收了 focused repair + recovery + pair loss 的思想，这是正确的。
但它同时禁止 M310B teacher、teacher-KL、dense-KL、old-only ordinary CE，这会显著增加追上 M310B
的难度。计划中必须加一个 stop/escalation 条件：

```text
如果 Q3.0/Q3.1 证明 Q2 init 的 positive posting overlap 极低，
Stage-B continuation 不应长训；
应切到 Q3-StageA / representation recovery 分支，
而不是继续在 B5/B2/B5-2500 上小修。
```

### 6. qrels 使用必须避免 benchmark leakage

`Q3.md` 写：

```text
official scifact/nfcorpus/fiqa rows
official qrels mix
M310B official roots as coverage map
```

这一步有风险。如果最终 benchmark 仍用同一批 scifact/nfcorpus/fiqa qrels/test queries，
则把这些 qrels 直接进 train 会污染“超过 M310B”的结论。

建议改成：

```text
train:
  official train/dev qrels where available
  query-disjoint qrels-derived rows
  adjudicated pairs from non-final benchmark queries

heldout:
  q3_q2_sae_heldout_proxy_v1
  query-disjoint
  domain-balanced

final:
  old M310B comparable test/cached gate
  only after all tuning decisions are frozen
```

如果某个 BEIR 数据集只有 test qrels，则 test qrels 只能用于 final/audit，不能作为 train CE root。

## 当前代码支持度

### 已支持

- active profile：支持 query/doc feature k，且有 training-time active-k schedule。
- semantic scorer：支持 `latent_bm25` 和 `m310_latent_plus_sparse_dot`。
- M310-style scorer参数：支持 binary/raw/l0/b=0 这一路线所需参数。
- row pair：支持显式 `old_teacher_pairwise_preferences` 和 `ndcg_gap` rank weighting。
- graded pair：支持 `loss_sae_graded_pairwise`。
- noharm/pairwise smoke：支持 SAE-side bm25 noharm loss，但 Q3 早期不建议开启。
- indexed doc bank：适合 H160 clean 大 root。
- cached-gate eval：`run_ii42_m310b_cached_gate_dataset.sh` 和 `research_sae_m310_latent_bm25_canary.py`
  已能复现 scifact/nfcorpus/fiqa cached-gate 评测。

### 需要补

1. 严格 SAE-only primary loss。

```text
loss_single/loss_multi/row_pairwise:
  可选择 final_scores 或 sae_scores
```

Q3 默认应为 `sae_scores`。

2. SAE-only checkpoint selection。

当前 candidate-surface selection 不是 M310B cached-gate，也不是 full-corpus SAE-only。
Q3 至少需要固定：

```text
short train selection = local SAE-only candidate-surface smoke
promotion selection = cached-gate SAE-only macro
```

3. Q3 root builder。

当前有 BEIR qrels surface、M130 rows、M347 FIQA gap root、M383 gap root、pseudo pair root 等脚本，
但没有一个脚本直接生成：

```text
q3_q2_sae_surface_root_v1
q3_q2_sae_safe_pair_root_v1
q3_q2_sae_heldout_proxy_v1
```

需要新增或组合现有脚本，并写 manifest。

4. diagnostic root 隔离或 loader filter。

避免 unjudged/oldpos/pseudo row 被 CE 当 negative denominator。

5. SAE channel autopsy 脚本。

至少输出：

```text
query active atom count
doc active atom count
positive q/d atom overlap
positive score rank under sparse_dot / latent_bm25 / m310_plus_sparse
FIQA positive overlap zero-rate
top atom DF / high-DF contribution
candidate source contribution
Q2 vs M310B same-query positive coverage diff
```

## 建议修改 Q3.md

### A. 在 Phase 0 前插入 Phase -1

```text
Phase -1: SAE channel autopsy

inputs:
  B5 step1500
  B2 step6000
  B5 step2500
  old M310B reference

checks:
  1. query/doc active atom count
  2. qrel-positive q/d atom overlap
  3. FIQA zero root cause
  4. sparse_dot vs latent_bm25 vs emitted latent score parity
  5. active q64/d96 vs q96/d192 probe
  6. positive candidate inclusion under SAE-only posting heap
  7. score distribution and rank of first positive

continue only if:
  at least one Q2 seed has nontrivial positive overlap
  q96/d192 probe improves coverage
  scorer parity is not broken
```

如果 Phase -1 失败，不要进入 Phase 2，改开 representation/init branch。

### B. 把 Phase 2 的 pair loss 默认降为 0

当前安全做法：

```text
Phase 2:
  loss = SAE-only CE
  pair loss = 0 unless safe pair root passes audit
```

只有当 root manifest 明确：

```text
safe_judged_negative_pairs > 0
all negative labels are judged/adjudicated
query split is train/dev only
```

才允许启用 `0.01 / 0.03 / 0.05` pair sweep。

### C. Gate 1 应拆成 coverage gate 和 quality gate

当前 Gate 1：

```text
FIQA R@100 > 0
macro R@100 >= 0.10
macro NDCG@10 >= 0.02
macro MAP@100 >= 0.01
```

建议拆成：

```text
Gate 1a: channel coverage
  FIQA positive atom overlap > 0 on heldout
  FIQA SAE posting candidate includes at least one qrel-positive
  macro R@100 > Q2 baseline by >= 2x

Gate 1b: ranking escape
  macro NDCG@10 >= 0.02
  macro MAP@100 >= 0.01
  first_positive_top100 improves in every domain
```

原因：如果 coverage 没恢复，NDCG/MAP gate 没有可解释性。

### D. 明确三域目标还是 full benchmark 目标

`Q3.md` 的数值目标是 scifact/nfcorpus/fiqa 三域 macro，但用户目标里提到 benchmark 总体表现。

建议写清：

```text
primary research target:
  scifact/nfcorpus/fiqa SAE-only macro over old M310B

final promotion target:
  full available benchmark SAE-only table
  plus M311/official/TREC/noharm/cost compatibility
```

否则会出现三域过线但 full benchmark 仍不稳的解释风险。

### E. 增加停止条件

建议加入：

```text
Stop A:
  Phase -1 shows no positive posting overlap for FIQA at q64/d96 and q96/d192.
  -> stop Stage-B continuation; open representation/init branch.

Stop B:
  After 750 steps, SAE-only macro does not exceed Q2 baseline by >= 2x.
  -> do not long-train.

Stop C:
  FIQA recovers but NFCorpus/SciFact collapse > 20% relative.
  -> run base recovery; do not continue focused repair.

Stop D:
  safe judged pair root has zero safe negatives.
  -> pair loss disabled; no pseudo-pair promotion.

Stop E:
  training improvement appears only in candidate-surface smoke, not cached gate.
  -> do not promote; audit train/eval mismatch.
```

## 推荐的下一步执行顺序

### Step 1：冻结 Q3 eval manifest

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

### Step 2：实现/运行 SAE channel autopsy

输出一张表，回答：

```text
Q2 为什么 FIQA SAE-only 为 0？
是 candidate generation 没碰到 positive？
是 q/d active atom 无 overlap？
是 overlap 有但 latent scorer 排不动？
是 q64/d96 capacity 不够？
是 scorer/train/eval 不一致？
```

### Step 3：补严格 SAE-only train path

在开始训练前补一个小改动：

```text
--primary-loss-score final|semantic
```

Q3 wrapper 默认：

```text
--primary-loss-score semantic
--sae-score-mode latent_bm25
--latent-bm25-tf-transform binary
--latent-bm25-query-transform raw
--latent-bm25-length-mode l0
--latent-bm25-b 0.0
```

如果要加 sparse dot：

```text
--sae-score-mode m310_latent_plus_sparse_dot
--m310-sparse-dot-weight 0.1/0.25
```

BM25 不进主 CE。

### Step 4：构建 Q3 roots

先只构建可审计小版本：

```text
q3_q2_sae_surface_root_v0:
  H160 clean subset
  FIQA coverage rows
  SciFact/NFCorpus qrels-backed rows
  no diagnostic-only rows

q3_q2_sae_safe_pair_root_v0:
  only if judged/adjudicated negatives exist

q3_q2_sae_heldout_proxy_v0:
  query-disjoint
  never used for train
```

### Step 5：再进入 tri-seed short continuation

只有前四步通过，才运行：

```text
B5 step1500 / B2 step6000 / B5 step2500
x
250 / 500 / 750 steps
x
lr 5e-7 / 1e-6 / 2e-6
```

第一轮先不要 27 个全量组合全部跑满。建议先：

```text
3 seeds x 1 lr x 250/500
```

如果没有任何 seed 达到 Gate 1a，就不要扩展矩阵。

## 最终结论

`Q3.md` 可以作为 Q3 的方向性计划，但必须补齐执行前置项。最关键的改动是：

1. 加 Phase -1 SAE channel autopsy。
2. 补严格 SAE-only primary loss 和 SAE-only selection。
3. safe pair root 未审计前禁用 pair loss。
4. official/test qrels 不得直接进 train。
5. diagnostic-only 数据必须和 CE train root 物理隔离。
6. 加停止条件：如果 Q2 init 没有 positive posting overlap，不要长训 B5/B2，而要改开 representation/init branch。

只要这些补完，Q3 方向是可行的；但当前版本直接开训，最大的风险是再次得到一个“fusion/M311 可解释、SAE-only 仍接近 0”的 checkpoint。
