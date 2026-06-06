## 主要风险

### 1. 只学会“当前 SAE 的错误分布”

如果 hard rows 全部来自当前 checkpoint 的 miss，那么训练分布会强烈依赖这个 checkpoint 的具体盲点。下一代模型修正了这些 miss 后，原来的 hard rows 可能不再代表真实难点。

这会造成一种循环：

```text
model_A miss rows -> train model_B
model_B 修复 A 的 miss
但 model_B 产生新的 miss 类型
```

所以 hard rows 应该是一个 **rolling mining buffer**，而不是一次性固定集合。

建议每轮训练后重新 mine：

```text
round_0: 用 b2-recall020-broad-step12000 mine hard rows
round_1: 用 query-adapter-v1 mine residual hard rows
round_2: 合并 residual + replay，再训练
```

不要每轮完全替换数据，应该保留历史 hard rows 的一部分。

---

### 2. 只用 miss rows 会破坏 already-good geometry

当前 simple / recall020 的优势不是单纯扩大正例得分，而是降低 false-positive shared-atom contribution、保持 fanout 和 atom 分布稳定。报告里也指出 simple 的收益不是靠更高 fanout，而是 sparse score geometry 本身变好；同时 fixed fusion scale 排除了 calibrator 混杂。

如果只喂当前 SAE 无法命中的 rows，模型会一直收到“扩大覆盖”的梯度，容易导致：

```text
query atoms 变宽
高 DF atoms 被激活
postings touched 上升
false positives 增加
MRR/MAP 下降
```

`b2-recall100` 就是警告：更强 recall 权重让 dense preservation、SAE top-rank 和 R@1000 变好，但 full-corpus BM25+SAE MRR/MAP/R@100 低于 `b2-recall020`，说明“更像 dense / 更深覆盖”不等于最终 fused ranking 更好。

所以 hard rows 要和 easy/replay rows 混合。

推荐比例：

```text
50% current SAE miss hard rows
20% near-miss rows：SAE 能 hit，但 rank 太低
20% replay rows：当前模型已经做对的普通训练 rows
10% false-positive rows：当前 SAE/fusion top-k 错误召回
```

如果训练 query SAE / query adapter，hard rows 可以更高一些：

```text
60% hard miss
20% near miss
10% replay
10% false positive
```

但我不建议 100% hard miss。

---

### 3. 有些 SAE miss 不是 query 侧能修的

你现在讨论 query SAE。如果 doc SAE / doc index frozen，那么 query SAE 只能改变：

```text
query 激活哪些 atoms
query atom 权重多少
query-side score 分布
```

它不能改变：

```text
positive doc 是否有合适 atoms
positive doc atoms 是否被 max_df_ratio 过滤
doc atom 权重是否太低
doc index 是否缺失表达
```

所以 SAE 无法命中的 hard rows 要先分成两类。

#### A. query-fixable hard rows

这类最适合 query SAE：

```text
positive doc 已经有明确 active atoms
这些 atoms 没有被 DF cap 过滤
如果 query 激活 positive doc atoms，positive doc 能进 top100/top1000
```

这种 row 的问题主要是：

```text
query 没有打到正确 doc atoms
或 query atom 权重太低
```

#### B. doc-side / geometry-infeasible hard rows

这类不适合只用 query SAE 修：

```text
positive doc 的 active atoms 太泛
positive doc atoms 被高 DF cap 过滤
positive doc 与 hard negatives 共享 atoms 过多
即使用 oracle query atoms 也很难召回
```

这种 row 需要 doc SAE 继续训练、atom graph、doc reindex，或者 dense-error 数据增强，不应该强行让 query adapter 学。

建议给每个 hard row 做一个 oracle feasibility test：

```text
oracle_query_atoms = union / logsumexp(pos_doc_atoms)
score positive doc vs candidate negatives
看 positive 是否能进 top100 / top1000
```

如果 oracle 都 hit 不了，这个 row 对 query SAE 是低价值甚至有害的。

---

## 应该怎么定义 hard rows

不要只用一个条件：

```text
SAE top100 miss
```

最好分层：

```text
H1: SAE@100 miss，但 SAE@1000 hit
H2: SAE@1000 miss，但 dense/BM25/fusion 能找到
H3: SAE hit，但 fused rank 低
H4: SAE/fusion top20 false positive
H5: dense top-k false positive
H6: BM25 top-k false positive
```

对 query SAE，优先级应是：

```text
H1 > H3 > H4 > H2 > H5/H6
```

原因：

* `H1` 是最典型的 query activation 问题：已经接近了，但没进 top100。
* `H3` 是 score calibration / atom weighting 问题。
* `H4` 能训练 query 不要激活错误 atoms。
* `H2` 可能包含大量 doc-side infeasible case，需要过滤。
* `H5/H6` 适合作为 hard negatives，不适合作为主 positives mining 依据。

---

## 推荐的数据构造

对每个 query：

```text
positives:
  all qrel positives from train split
  + 当前 SAE/fusion miss 的 qrel positives 强制插入

negatives:
  BM25 top-k non-positive
  dense top-k non-positive
  current SAE top-k non-positive
  current BM25+SAE top-k non-positive

doc features:
  frozen doc SAE top-96 atoms
  doc atom weights
  BM25 score
  dense score optional
  current SAE/fusion rank optional
```

然后给 hard rows 加类型标签：

```json
{
  "query_id": "...",
  "positive_doc_id": "...",
  "hard_type": "sae_top100_miss|sae_top1000_miss|fused_low_rank|sae_false_positive",
  "query_fixable": true,
  "oracle_pos_rank": 37,
  "source_checkpoint": "b2-recall020-broad-step12000",
  "mining_round": 0
}
```

训练时可以按 hard_type 设权重：

```text
sae_top100_miss + oracle_fixable: 1.5
fused_low_rank: 1.2
near_miss: 1.0
easy_replay: 0.5
oracle_infeasible: 0.0~0.2，或排除
```

---

## 对 query SAE 的最合适 loss

如果 doc frozen，query SAE 不应该只学 ranking CE，还应该学 positive doc atom target。

推荐：

```text
L = L_fused_qrel_ce
  + 0.16~0.24 * L_recall
  + λ_pos * L_positive_doc_atom_target
  + μ_neg * L_hard_negative_atom_suppression
  + ρ_replay * L_base_query_distill
```

解释：

```text
L_fused_qrel_ce:
  让 positive docs 在 BM25+SAE fused score 下排前

L_recall:
  小剂量扩大可命中面，不要走到 recall100 那种过宽状态

L_positive_doc_atom_target:
  让 query 激活 positive docs 实际使用的 doc atoms

L_hard_negative_atom_suppression:
  避免 query 激活只服务 hard negatives 的 atoms

L_base_query_distill:
  在 replay/easy rows 上保持原 query geometry，不让 adapter 偏移过大
```

`b2-recall020` 的结果说明低权重 recall 是目前最可靠的正方向；而 `b2-recall100`、teacher-KL 和 reconstruction 的结果都说明，过度追 coverage、dense-preserve 或 reconstruction 会损害最终 full-corpus fused ranking。 

---

## 采样策略建议

不要用普通 uniform over hard rows。建议用分桶采样：

```text
batch = {
  40~50% SAE@100 miss, oracle-fixable
  15~20% SAE@1000 miss, oracle-fixable
  15~20% fused low-rank positives
  10~15% current false positives
  10~20% replay/easy rows
}
```

如果 query SAE 是 adapter 而不是完整 SAE，可以更激进：

```text
hard rows 70%
replay rows 30%
```

如果你训练的是完整 query SAE 或共享 SAE，则更保守：

```text
hard rows 40~50%
replay rows 50~60%
```

因为完整 SAE 更容易破坏已有 doc/query shared geometry。

---

## 验证方式

这个策略是否成功，不能只看 mined hard rows 上的 validation。之前已有信号表明 candidate-row selection metric 可能无法稳定外推到 full-corpus；例如 `b2-teacherkl005` 的候选集 selection metric 很高，但 full-corpus BM25+SAE MRR@20 明显低于 `simple_c6` 和 recall runs。

所以每个版本必须看：

```text
1. held-out train-hard rows
2. normal train-distribution held-out rows
3. fixed eval rows
4. full-corpus fixed-profile eval
5. query bootstrap CI
```

关键指标：

```text
BM25+SAE MRR@20
BM25+SAE MAP@100
BM25+SAE NDCG@10
BM25+SAE R@100
SAE R@100
SAE R@1000
query_hit@100 / query_hit@1000
postings touched
top1% postings share
doc DF Gini
dead_query_atom_ratio
query_live_atoms
```

尤其要看：

```text
hard rows recall 提升
但 normal rows MRR/MAP 不下降
postings 不明显上升
query_live_atoms 上升
false positives 不增加
```

如果只提升 hard rows，不提升 full-corpus，就是 over-mining。

---

## 最小可行实验

我建议你把当前策略做成一个明确的 ablation：

```text
base:
  b2-recall020-broad-step12000

doc:
  frozen

query:
  query_bias + temperature
  或 query LoRA r16

data variants:
  D0: 原 C6 train rows
  D1: only current SAE-miss hard rows
  D2: hard rows 60% + replay 40%
  D3: hard rows 50% + near-miss 20% + false-positive 10% + replay 20%
  D4: D3 + oracle feasibility filter

loss:
  simple_fused_qrel_ce
  + 0.20 recall
  + small positive-doc-atom target
```

我预计：

```text
D1 会在 hard validation 上最好，但 full-corpus 风险最大。
D2/D3 更可能外推。
D4 最适合 query SAE，因为它过滤掉 query-side 修不了的样本。
```

如果 D1 也能 full-corpus 提升，那说明当前瓶颈非常集中在这批 SAE miss 上；但这需要 full-corpus 证明，不能仅凭 train-hard validation 判断。

---

## 当前 P1 执行状态和下一步 gate

当前 `P1-hardrows-v2` 是一个保守版 D2/D3，对应目标是先验证“扩 hard rows + replay 保形”是否让低容量 query adapter 有训练信号，而不是一步到位实现最终 D4。

当前数据构造：

```text
train:
  fiqa:train
  nfcorpus:train
  scifact:train

validation:
  fiqa:dev
  nfcorpus:dev
  quora:dev

excluded:
  qrels/test.tsv
  trec-covid
```

当前合并后规模：

```text
train rows: 17762
train hard rows: 1272
validation rows: 11646
validation hard rows: 150
preflight: ok
short candidate rows: 0
```

它符合本计划里的几个关键原则：

```text
不是 100% hard miss
保留 replay/easy rows
包含 near-miss / low-rank rows
包含 false-positive-ish rows
selection 用 p1_gap
guardrail 用 all 和 bm25_sae_hit
不使用 test split
```

它还没有实现：

```text
oracle feasibility filter
显式 bucket sampler
严格的 hard/near-miss/false-positive/replay 比例控制
positive-doc-atom target loss
hard-negative atom suppression loss
```

因此当前决策是：

```text
1. 先跑 bias_temp_scalar-v2。
2. 只用它判断“扩 hard rows 后低容量 adapter 是否开始有信号”。
3. 如果 p1_gap selection metric 没有改善，不直接跳到 LoRA。
4. 如果 p1_gap 有改善且 all / bm25_sae_hit guardrail 不下降，再进入：
   D3 bucket sampler
   oracle feasibility filter
   small atom-target loss
   LoRA r16 对照
5. 如果只有 candidate-row 指标改善，仍必须补 full-corpus fixed-profile eval。
```

当前 v2 信号判定标准：

```text
最低要求:
  p1_gap selection_metric 明显高于 step 1 baseline
  all mrr@20 不低于 baseline - 0.001
  category:bm25_sae_hit mrr@20 不低于 baseline - 0.001

接受进入下一阶段:
  p1_gap hit@20 / mrr@20 有稳定提升
  normal rows 不下降
  checkpoint 间趋势不是单点噪声

不接受:
  p1_gap 不动
  或只靠 replay/easy 指标变好
  或 guardrail 失败
```

### bias_temp_scalar-v2 诊断结果

`bias_temp_scalar-v2` 已完成 3000 step，结果不满足进入 LoRA 的 gate。

关键结果：

```text
best checkpoint: step 1
eval group: p1_gap
rows: 150

step1   hit@20=0.1066667  mrr@20=0.0172615
step500 hit@20=0.1066667  mrr@20=0.0172615
step1000 hit@20=0.1066667 mrr@20=0.0172615
step2000 hit@20=0.1066667 mrr@20=0.0172615
step3000 hit@20=0.1066667 mrr@20=0.0172615
```

诊断文件：

```text
/home/huoju/leask/runs/ii42-m160a-next-p1-qasym-bias-temp-scalar-v2/p1_qasym_v2_diagnostics.json
/home/huoju/leask/runs/ii42-m160a-next-p1-qasym-bias-temp-scalar-v2/p1_qasym_v2_diagnostics_all_steps.json
```

结论不是“训练完全没动”：

```text
adapter bias step1 -> step3000:
  norm diff: 0.6746556
  mean abs diff: 0.0037423
  max abs diff: 0.0343115

adapter scalar log_tau step1 -> step3000:
  abs diff: 0.0276031

train p1_gap gradient probe:
  bias grad norm: ~0.0016
  log_tau grad: ~0.00044
```

但这些更新没有转化成有效 query-side retrieval 改变：

```text
eval p1_gap final score diff step3000 vs step1:
  mean abs diff: 0.0001603
  rows with score change > 1e-4: 3 / 150
  positive margin mean delta: +0.0002095
  rank changed rows: 1 / 150
  hit@20 gained rows: 0
  hit@20 lost rows: 0

query active atoms:
  changed rows: 3 / 150
  max symdiff: 2 atoms

positive doc query-overlap:
  mean overlap step1: 10.76 atoms
  mean overlap step3000: 10.76 atoms
  increased rows: 0 / 150
  decreased rows: 0 / 150
```

当前解释：

```text
bias_temp_scalar 有梯度，参数也在更新；
但 hard eval 下 query top-k atom set 几乎不变；
即使参数变化，也没有把 query active atoms 换到 positive doc atoms 上；
positive-vs-hard-negative margin 的平均改善只有 2e-4 量级，远小于当前 gap；
所以 p1_gap selection metric 不动。
```

因此下一步不应直接升到 `lora-r16`。优先处理数据/目标问题：

```text
1. 做 oracle feasibility，先区分 query-fixable 和 doc-side infeasible rows。
2. 做 bucket sampler，保证 H1/H3/H4/replay/false-positive 的比例可控。
3. 增加 positive-doc-atom target loss，让 query adapter 有直接打到正例 doc atoms 的梯度。
4. 再用 bias_temp_scalar 重跑，先验证 active atom overlap / p1_gap 是否移动。
5. 只有低容量 adapter 在 overlap 或 p1_gap 上出现信号后，再跑 LoRA r16。
```

---

## 最终判断

```text
可以用“训练集中当前 SAE 无法命中的 hard rows”作为 query SAE 的核心训练数据；
不能只用这类数据；
必须加入 replay/easy rows、near-miss rows、false-positive rows；
必须过滤 query-side infeasible rows；
必须用 full-corpus fixed-profile eval 判断，而不是 hard-row validation。
```

一句话：**hard rows 是正确的梯度来源，但不是完整训练分布。**
最好的版本不是“只训练 miss”，而是“以 miss 为主、以 replay 保形、以 false positives 控制判别性、以 oracle feasibility 过滤无效梯度”。
