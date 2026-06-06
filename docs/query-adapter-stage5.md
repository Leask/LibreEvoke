## 结论

下一步先不要继续 Q0/Q0.5，也不要直接进入 Q1。现在最应该做的是 **Q-Oracle-Full：量化 full-eval oracle ceiling**。

Stage-4 已经把问题推进了一步：

```text
Q0.5 r4 add-only:
  add rank 能动，best/final add_rank_improved = 73/150
  add_enter_top96 = 5/150
  paired_success = 0

Q0.5 r4 delayed-drop:
  add_rank_improved = 80/150
  add_enter_top96 = 5/150
  paired_success = 0

Q0.5 r8 delayed-drop:
  add_rank_improved = 106/150
  add_enter_top96 = 32/150
  paired_success = 0
```

这说明：

```text
1. add-focused loss 和更高 rank 确实能移动 add atoms；
2. 但 static query-only adapter 还不能形成稳定 add+drop replacement；
3. 是否继续 query/doc split，不能再只看 150 条 p1_gap hard rows；
4. 必须先知道 full-eval oracle ceiling 是否足够大。
```

因此当前最小下一步是：

```text
Q-Oracle-Full:
  在完整 eval / held-out train query 分布上跑 O0/O1/O2/O3/O4 oracle，
  直接量化如果 oracle replacement 全部成功，全局 BM25+SAE 指标能涨多少。
```

---

## 1. 为什么现在要暂停 Q0

150 条 hard-dev 上的 O3 selected replacement hit@20=1.0 只说明：

```text
p1_gap hard rows 局部可修。
```

它不能说明：

```text
这些可修 rows 在完整 eval 中占多少；
修掉这些 rows 对 global MRR/MAP/NDCG/R@100 贡献多大；
query-side correction 是否值得继续占主线训练预算；
static query-only adapter 学不会时，是否应该换成 two-pass。
```

Stage-4 的 r8 结果尤其重要：

```text
add_enter_top96 从 r4 的 5/150 提高到 32/150；
但 paired_success 仍然是 0；
hit@20 仍只有 0.0867；
ratio_trimmed_mean_90 仍在 2.61 附近。
```

这意味着继续做 r16/r32 或 Q1 soft-rank 之前，必须先回答一个更上层问题：

```text
即使 oracle replacement 全部成功，全局收益是否足够大？
```

---

## 2. Q-Oracle-Full 的核心问题

Q-Oracle-Full 要回答四个问题：

```text
1. query-side correction 的理论天花板有多大？
2. O3 budget replacement 在完整分布上能带来多少 global metric delta？
3. full-eval 中真正需要 query rewrite 的 query 占比是多少？
4. 如果 ceiling 很大，static query-only adapter 是否信息不足，是否应该转 two-pass？
```

这里的判断对象不是 150 hard rows，而是完整分布：

```text
full eval queries
held-out train queries
per-dataset split: fiqa / nfcorpus / quora
per-bucket split: p1_gap / near-miss / false-positive / already-good
```

---

## 3. 实验输入

### 3.1 Primary checkpoint

Q-Oracle-Full 应优先基于当前主线 checkpoint，而不是 Stage-1 诊断 checkpoint。

Primary:

```text
b2-recall020-broad-step12000
```

原因：

```text
1. 它是当前 clean broad-init / recall020 方向的主线最强证据；
2. full-corpus 固定 profile 上已经有全局指标收益；
3. query adapter 是否值得继续，应该和当前主线比较，而不是只和 stage1 诊断 checkpoint 比较。
```

Secondary / ablation:

```text
stage1 qasym checkpoint
```

用途：

```text
只用于复现 Stage-2/Stage-3 局部 oracle 行为；
不作为是否继续主线 query adapter 的最终判断依据。
```

### 3.2 Query sets

至少包含：

```text
full eval queries:
  fiqa
  nfcorpus
  quora

held-out train queries:
  从 train candidates 中按 dataset/bucket 分层采样
```

推荐优先级：

```text
P0:
  full eval fiqa/nfcorpus/quora

P1:
  held-out train stratified sample

P2:
  full train sample，用于估计 target construction 的覆盖率和泛化差异
```

### 3.3 Buckets

每条 query 需要打 bucket：

```text
p1_gap:
  当前 BM25+SAE miss，且属于已定义 p1_gap hard categories

near-miss:
  relevant doc rank 在 21~100 或 SAE/BM25+SAE margin 接近

false-positive:
  hard negative score 高，positive contribution 被压制

already-good:
  O0 已经 hit@20 或 hit@100
```

bucket 的目标不是绝对精确分类，而是支撑决策：

```text
oracle 收益到底来自少数 p1_gap hard rows，
还是能覆盖 near-miss / false-positive 的大分布。
```

---

## 4. Oracle variants

### 4.1 O0 current

当前 frozen checkpoint + fixed profile。

输出：

```text
SAE scores
BM25+SAE scores
query active atoms
doc active atoms
postings touched
rank metrics
bucket labels
```

O0 是所有 delta 的基线。

---

### 4.2 O1 positive-doc self oracle

构造：

```text
query atoms = positive doc top active atoms
```

用途：

```text
给 query/doc atom vocabulary mismatch 一个最高上界；
不要求 serving 可实现；
用来判断 doc atom space 本身是否能支撑 positive retrieval。
```

注意：

```text
O1 不是候选方案，只是 ceiling diagnostic。
```

---

### 4.3 O2 IDF + hard-neg-aware top16 oracle

构造：

```text
positive doc atoms
minus hard negative heavy atoms
weighted by:
  positive weight
  IDF / DF
  hard-negative contrast
  postings cap

select top16 add candidates
```

输出：

```text
O2 top16 hit / rank metrics
target coverage
add atom df / postings / neg_mass
```

O2 回答：

```text
如果 query 能只发出 discriminative positive atoms，全局上界是多少？
```

---

### 4.4 O3 budget replacement oracle

构造：

```text
base query top96
  - drop_atoms
  + add_atoms

m in {4, 8, 16, 32}
drop strategies:
  bottom
  high_neg
  utility
```

主 variant：

```text
O3_utility_m4
O3_utility_m8
O3_utility_m16
O3_utility_m32
```

每条 query 记录：

```text
minimal_m_hit20
minimal_m_hit100
best_m_by_rank
best_m_by_metric_delta
selected_drop_strategy
paired add/drop atoms
postings touched
```

O3 是最重要的 oracle：

```text
它保持 query active budget；
最接近可服务的 query rewrite；
也是是否继续 query-side correction 的主决策信号。
```

---

### 4.5 O4 suppression-only oracle

构造：

```text
base query top96
  - drop_atoms
不添加 positive atoms
```

用途：

```text
区分收益来自 replacement 还是 suppression；
如果 O4 接近 O3，说明继续学 add 没必要；
如果 O3 远高于 O4，说明 add half 仍关键。
```

---

## 5. 输出指标

Q-Oracle-Full 必须输出 global 和分组指标。

### 5.1 Global metrics

对 O0/O1/O2/O3/O4 输出：

```text
BM25+SAE MRR@20
BM25+SAE MAP@100
BM25+SAE NDCG@10
BM25+SAE R@100
SAE R@100
hit@20
hit@100
```

并输出相对 O0 的 delta：

```text
delta_mrr@20
delta_map@100
delta_ndcg@10
delta_recall@100
delta_sae_recall@100
```

### 5.2 Per-dataset metrics

至少：

```text
fiqa
nfcorpus
quora
```

每个 dataset 输出：

```text
O0 metrics
O3 best metrics
O3 m4/m8/m16/m32 metrics
O4 metrics
delta metrics
query count
oracle-effective query count
```

### 5.3 Per-bucket metrics

至少：

```text
p1_gap
near-miss
false-positive
already-good
```

每个 bucket 输出：

```text
query_count
O0 hit@20 / rank summary
O3 hit@20 / rank summary
hit20_gain_rows
hit20_loss_rows
rank_improved_rows
rank_worse_rows
minimal_m distribution
postings touched summary
```

### 5.4 Minimal m distribution

对 O3 输出：

```text
m=4 success count
m=8 success count
m=16 success count
m=32 success count
no_success count
```

并按 dataset/bucket 拆分。

这会回答：

```text
如果继续做 static/conservative query router，
是否只需要 m4/m8，
还是 oracle ceiling 主要依赖 m16/m32。
```

### 5.5 Oracle postings touched

每个 oracle variant 输出：

```text
postings_touched mean / median / p75 / p90 / p95
accumulator_entries mean / median / p90
query_active_count
```

必须同时输出：

```text
quality delta
cost delta
```

因为 O3 如果提升指标但 postings 爆炸，不能直接作为 serving direction。

---

## 6. 成功标准和决策门槛

主决策看 full-eval O3 oracle，不看 150 hard rows。

### 6.1 Ceiling 小

如果：

```text
full-eval O3 oracle:
  MRR@20 delta < 0.003
  MAP@100 delta < 0.002
```

决策：

```text
暂停 static query adapter 主线。
```

停止：

```text
Q0.6
r8/r16/r32 static adapter
Q1 soft-rank static query adapter
```

保留：

```text
query-side probe
hard row taxonomy
future optional query rerouting
```

主力回到：

```text
1. b2-recall020-broad-step12000 主线复评与稳定化
2. dense-error / SAE-false-positive mining
3. low-weight recall020 附近窄 sweep
4. selective REPA 作为中间 regularizer，而不是 teacher-KL 主目标
5. 必要时再做 atom relation graph
```

### 6.2 Ceiling 中等

如果：

```text
full-eval O3 oracle:
  MRR@20 delta in [0.005, 0.010]
```

决策：

```text
query adapter 保留为辅助线；
只做轻量 conservative version。
```

允许：

```text
low-rank r4/r8
大量 no-op rows
m4/m8 near-threshold rows
strong base distill
small replacement target
```

不允许：

```text
r16/r32 大容量 static adapter
只用 p1_gap hard rows 训练
把它作为主线训练预算
```

### 6.3 Ceiling 大

如果：

```text
full-eval O3 oracle:
  MRR@20 delta > 0.010
```

决策：

```text
query-side correction 仍值得继续；
但不默认继续 static query-only adapter。
```

原因：

```text
O2/O3 target 使用 positive doc atoms、hard negative atoms、IDF/postings；
static query-only inference 看不到这些信息；
训练 target 和推理 input 存在信息不对称。
```

下一步应优先设计：

```text
two-pass / candidate-conditioned query action model
```

而不是直接升 r16/r32 static query SAE。

---

## 7. 如果 ceiling 小：降级 query/doc split

如果 Q-Oracle-Full 证明 full-eval ceiling 小，应明确降级 query/doc split：

```text
不再把 static query adapter 作为主线；
不再继续 Q0.6 / Q1；
不再做 r16/r32。
```

保留价值：

```text
1. hard row taxonomy 可以继续指导 false-positive mining；
2. query-side oracle 可以作为诊断工具；
3. 后续如果出现 query rerouting / two-pass 需求，可以复用 target generator。
```

主线资源回到：

```text
b2-recall020-broad-step12000
selective REPA
SAE false-positive mining
low-weight recall020 sweep
atom relation graph only if needed
```

---

## 8. 如果 ceiling 大：转 two-pass / candidate-conditioned

如果 full-eval oracle ceiling 大，但 static adapter 仍学不会，优先假设：

```text
static query-only 输入信息不足。
```

更合理的 serving form：

```text
Pass 1:
  current BM25+SAE retrieve top1000

Feature:
  query embedding
  base query atoms
  BM25 top docs atom aggregate
  SAE top docs atom aggregate
  high-score hard-negative atom aggregate
  DF / postings features

Model:
  predict add_atoms / drop_atoms

Pass 2:
  use modified query atoms
  retrieve again with same frozen doc index
```

这个方向仍保持：

```text
doc index 不变
doc atoms 不变
query atoms 改写
second-pass 仍查 atom postings
```

但它比 static query adapter 多了 corpus feedback，更接近 O2/O3 oracle 的信息条件。

---

## 9. 如果保留 static 版本，只能做保守 router

如果 Q-Oracle-Full 处于中等收益区间，static 版本可以保留，但要收窄目标：

不要做：

```text
完整 separate query SAE
大 LoRA r16/r32
只用 p1_gap hard rows
强行最大化 hard-row hit@20
```

应该做：

```text
query-side low-rank adapter
doc SAE frozen
same atom vocabulary
大量 no-op rows
m4/m8 near-threshold rows
small replacement target
strong base distill
```

目标不是 aggressive rewrite，而是 conservative router：

```text
大多数 query:
  no-op

少数 query:
  replace 4~8 atoms

极少数 query:
  replace 16 atoms
```

必要训练数据：

```text
大量 no-op rows:
  防止 hard-row over-correction

near-threshold rows:
  学到泛化 action，而不是只记住 p1_gap

hard false-positive rows:
  学 suppression 和 replacement 的边界
```

如果没有这些数据，static adapter 很可能继续重复 Stage-4 的失败模式：

```text
pre-topk add rank 能动；
drop/suppression 也能动；
但 paired replacement 不稳定；
full-eval ratio/hit 变差。
```

---

## 10. 实现计划

### 10.1 新增脚本

建议新增：

```text
scripts/research_sae_query_adapter_q_oracle_full.py
```

职责：

```text
1. 读取 full eval / held-out train query rows；
2. 构造 O0/O1/O2/O3/O4 query sparse vectors；
3. 在 frozen doc index 上跑 full-index retrieval；
4. 计算 global / dataset / bucket metrics；
5. 输出 JSONL row diagnostics 和 JSON summary。
```

### 10.2 输出目录

建议：

```text
/home/huoju/leask/runs/ii42-m160a-next-q-oracle-full-v1
```

输出文件：

```text
q_oracle_full_rows.jsonl
q_oracle_full_summary.json
q_oracle_full_decision.md
```

### 10.3 Row-level JSONL schema

每条 query 输出：

```text
{
  "query_id": "...",
  "dataset": "fiqa",
  "bucket": "p1_gap",
  "o0": {
    "rank": 69,
    "hit20": false,
    "hit100": true,
    "postings_touched": 960026
  },
  "o1": {...},
  "o2": {...},
  "o3": {
    "m4": {...},
    "m8": {...},
    "m16": {...},
    "m32": {...},
    "best": {...},
    "minimal_m_hit20": 8,
    "minimal_m_hit100": 4
  },
  "o4": {...},
  "selected_add_atoms": [...],
  "selected_drop_atoms": [...],
  "target_stats": {
    "add_df_p50": ...,
    "add_neg_mass_p50": ...,
    "postings_cap_hit": ...
  }
}
```

### 10.4 Summary schema

```text
{
  "global": {
    "o0": {...},
    "o3_best": {...},
    "delta": {...}
  },
  "by_dataset": {
    "fiqa": {...},
    "nfcorpus": {...},
    "quora": {...}
  },
  "by_bucket": {
    "p1_gap": {...},
    "near_miss": {...},
    "false_positive": {...},
    "already_good": {...}
  },
  "minimal_m": {...},
  "postings": {...},
  "decision": {
    "ceiling_class": "small|medium|large",
    "recommended_next_step": "..."
  }
}
```

---

## 11. Validation

Q-Oracle-Full 完成后必须检查：

```text
1. O0 metrics 与当前 fixed-profile eval 结果一致或差异可解释；
2. O3 在 150 hard-dev subset 上能复现 selected replacement 强 oracle；
3. global metrics 按 query count 加权，不被 hard subset 重采样污染；
4. per-dataset / per-bucket row count 加总等于 global row count；
5. postings touched 统计使用同一 retrieval backend；
6. oracle target construction 不读取 eval labels 以外的非法信息；
7. already-good rows 的 hit loss 被单独统计，不能只看 gain rows。
```

---

## 12. 暂停项

在 Q-Oracle-Full 完成前，暂停：

```text
Q0.6
Q1 soft-rank
r16 / r32 static query adapter
two-pass implementation
atom relation graph implementation
```

允许继续的只有：

```text
Q-Oracle-Full 计划实现
必要的数据/metric plumbing
只读 diagnostics
```

---

## 13. 当前最终决策

现在的决策是：

```text
先做 full-eval oracle ceiling；
不要继续 static Q0/Q1；
不要因为 hard-dev oracle=1.0 就继续投入主线训练预算；
用 full-eval O3 delta 决定 query/doc split 的级别。
```

一句话：

**先证明 query-side oracle 在完整分布上有足够大收益，再决定是停止 static adapter、保留轻量 conservative router，还是转 two-pass candidate-conditioned query action model。**
