## 结论

这轮 Stage-B 可以先收敛成三件事：

```text
1. B5 step1500 = 当前主推 checkpoint。
2. B2 step6000 = strict noharm / low-cost / lower-concentration fallback。
3. B5 step2500 = official-oriented diagnostic，不作为默认主推。
```

B8/B9 不进入主线，也不需要继续扩训。它们的负结果不是“high-DF 不需要处理”，而是证明：

```text
score-side sparse_dot IDF weighting 不足以改变 encoder 的 atom selection；
当前 high-DF soft regularization proxy 几乎没有有效梯度，也没有对齐 hard DF 指标。
```

下一步不应该马上再训练一个新 checkpoint。应该先做 **high-DF causal audit**：判断 high-DF atom 到底是质量收益来源、成本风险、还是 false-positive 根因。只有这个结论清楚后，才决定是否做新的 cost-aware training。

---

# 1. 当前 checkpoint 决策

## 1.1 主推：B5 step1500

```text
/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt
```

我同意把它作为当前主候选。

理由：

```text
M311 macro 上 MRR/MAP 最好；
SciFact 没有 collapse；
geometry 比 B2 step8000 更稳；
oldpos bucket 有提升；
B5 step3000 已经出现更重 concentration，不适合继续追晚期 checkpoint。
```

当前 M311 macro：

```text
MRR@20   0.165708
NDCG@10  0.180414
R@100    0.504613
MAP@100  0.109107
```

这符合 Q1-DATA 的历史经验：full-corpus 最优点经常不是训练末尾，也不是 candidate-surface best；Q1-H160 clean 的 full-corpus 最优是 step7000 而非 step9000，soup/continuation 也只是小幅邻域稳定化。

## 1.2 保守 fallback：B2 step6000

```text
/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt
```

这个 checkpoint 很重要，不应该被 B5 step1500 完全替代。

适用场景：

```text
strict noharm
strict cost
lower concentration
lower high-DF risk
official/sparse NDCG 优先
```

如果后续 high-DF audit 发现 B5 的 head atoms 是明显成本/false-positive 根因，那么 B2 step6000 可能会重新变成主推，或者成为 candidate-generation checkpoint。

## 1.3 Diagnostic：B5 step2500

```text
/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt
```

它适合作 official-oriented diagnostic，因为 official/sparse macro MRR/NDCG/MAP 和 oldpos-all 强。但它的缺点也明确：

```text
M311 不如 B5 step1500；
geometry concentration 更重；
更像 late continuation tradeoff 点。
```

所以不要把它作为默认 deploy candidate。

## 1.4 停止项

```text
B2 step8000:
  作为参考保留，但主线被 B5 step1500 替代。

B5 step3000:
  late online / oldpos / TREC 某些点强，但 concentration 更差，不选。

soup-b625:
  没超过 B5 step1500 / B2 step8000，停止 soup grid。

B8:
  negative score-side ablation。

B9:
  negative weak-proxy regularization ablation。
```

这也符合 simple-c6 的教训：继续堆复杂 loss 或 posthoc trick 不一定带来更好 retrieval；简单 CE + fixed score + full-corpus 选点往往更稳。

---

# 2. high-DF 是否需要处理

答案是：**需要被审计和管理，但现在不能直接判定为必须压制。**

high-DF atom 不是自动坏信号。它可能有三种角色：

```text
A. 有用 broad/domain anchor：
   帮助 MRR/MAP、oldpos、official top-rank。

B. 成本风险：
   带来 postings touched、candidate docs opened、top1% postings share 上升。

C. false-positive shortcut：
   在某些域或 query bucket 里把 broad-topic / entity-confusion doc 推上来。
```

你现在的结果更像：

```text
high-DF 与质量提升相关；
但 concentration 也确实随部分更强 checkpoint 加重。
```

所以它不是“纯坏”。B5 step1500 的 M311 MRR/MAP 最好，说明至少有一部分 high-DF atom 正在被 CE 奖励。BM25 latent 路线本身也已经证明，head atom 控制很重要，但 fixed global replacement / hard suppression 不可靠；不同域对 latent/head atoms 的需求不同，nfcorpus、webis 这类域甚至需要 fallback。

因此下一步不是直接压 high-DF，而是回答：

```text
这些 high-DF atoms 对质量贡献大于它们带来的 cost / safety 风险吗？
```

---

# 3. B8/B9 的正确解读

## 3.1 B8 失败说明什么

B8 改的是：

```text
sparse_dot score branch
```

但 high-DF 统计看的是：

```text
doc encoder hard presence: doc_z > 0
```

所以 B8 没压住 high-DF 是合理的。它只改变 score 读出，不改变 atom selection。

另外，`row_minmax(sparse_scores)` 会削弱 IDF score scale 的惩罚效果；最终 score 还有 latent_m310 + sparse_dot + BM25，CE 只关心最终排序。如果 broad atom 仍然帮助 latent_m310 或 BM25 fusion，它还是会被 encoder 保留。

结论：

```text
B8 negative = score-side sparse_dot IDF weighting 不够。
不是 high-DF control 被否定。
```

## 3.2 B9 失败说明什么

B9 的 raw regularization：

```text
1e-9 ~ 1e-7
```

乘上：

```text
lambda = 1e-4
```

实际贡献：

```text
1e-13 ~ 1e-11
```

而 CE 是几的量级。这个 loss 基本等于没加。

更关键的是 proxy 不对齐：

```text
hard high-DF = doc_z > 0 的 EMA DF
B9 proxy = tanh(relu(doc_z)) 的 soft presence
```

你已经观察到：

```text
step750 raw reg = 0.0
但 hard high-DF 已经有 [3271, 11760, 13090]
```

说明这个 proxy 对真正要控制的 crossing 没有灵敏度。

结论：

```text
B9 negative = 当前 proxy 与 scale 失败。
不是 train-time DF control 被否定。
```

---

# 4. 下一步总体计划

我建议分四步。

```text
Phase 1:
  冻结 B5 step1500 / B2 step6000 / B5 step2500 三个 checkpoint，
  完成同面 promotion pack。

Phase 2:
  做 no-update high-DF causal audit。
  不训练，只 mask / prune / rerank-only / atom-level ablation。

Phase 3:
  根据 causal audit 决定：
    a. 不处理 high-DF；
    b. 用 score/index-time head control；
    c. 做真正对齐 hard DF 的 train-time control。

Phase 4:
  只有当 B5 step1500 通过 high-DF/cost/noharm gate 后，
  再考虑 SciFact top-rank repair 或 oldpos repair。
```

---

# 5. Phase 1：冻结主候选并做 promotion pack

先把这三个 checkpoint 固化成一个对照包：

```text
C_main:
  B5 step1500

C_safe:
  B2 step6000

C_official_diag:
  B5 step2500
```

同面评估必须包含：

```text
M311:
  scifact / nfcorpus / fiqa
  MRR@20 / NDCG@10 / R@100 / MAP@100

official M310-style:
  scifact / nfcorpus / fiqa
  NDCG@10 / MRR@20 / MAP@100 / Recall@100

TREC gate:
  g0 / g01
  especially R@100 / MAP

oldpos:
  oldpos_all
  oldpos_injected
  hit20 / mrr20 / first_positive_top20 / top100

geometry:
  high_df_atoms
  top1% postings share
  doc DF Gini
  query high-DF mass
  latent-only R@100 / R@1000
  sparse-only R@100 / R@1000

cost:
  postings touched
  candidate docs opened
  top atom posting mass
```

这一步的目标不是再选新 checkpoint，而是明确：

```text
B5 step1500 到底在哪些 gate 上赢；
B2 step6000 到底在哪些 gate 上更安全；
B5 step2500 的 official gain 是否值得后续 repair 参考。
```

Probe/eval 指标很有诊断价值，但不能替代 full-corpus quality、noharm、domain robustness 和 cost gate。

---

# 6. Phase 2：high-DF causal audit，不训练

这是下一步最重要的实验。它比继续 B8/B9 更有信息量。

## B10：head atom no-update causal mask sweep

目标：判断 high-DF atoms 是否真正伤质量、伤 cost、或帮助排序。

对三个 checkpoint 都跑：

```text
B5 step1500
B2 step6000
B5 step2500
```

先定义 atom sets：

```text
H2:
  [3271, 13090]

H4:
  [3271, 10410, 11760, 13090]

H_dynamic:
  exact DF snapshot 中 df_ratio > threshold 的 atoms

thresholds:
  0.10, 0.12, 0.15
```

对每个 atom set 跑以下 mask mode：

```text
none:
  原始 score。

query_mask:
  query active atoms 中移除这些 high-DF atoms。

doc_mask:
  doc active atoms 中移除这些 high-DF atoms。

both_mask:
  query/doc 都移除。

latent_only_mask:
  只在 latent_m310 branch mask。

sparse_only_mask:
  只在 sparse_dot branch mask。

final_all_mask:
  latent + sparse 都 mask。
```

必须输出：

```text
ΔM311 MRR/NDCG/R/MAP
Δofficial MRR/NDCG/MAP/Recall
Δoldpos bucket
ΔSciFact top-rank
ΔTREC R/MAP
Δpostings touched
Δcandidate docs opened
Δlatent-only R@1000
```

判定规则：

```text
如果 both_mask 显著降低 MRR/MAP:
  high-DF 是质量贡献来源，不能硬压。

如果 query_mask 改善 cost/noharm 且 quality 持平:
  query-side high-DF selection 是问题。

如果 doc_mask 改善 false-positive/top-rank:
  doc-side broad atom presence 是问题。

如果 sparse_only_mask 无效但 latent_only_mask 有效:
  问题来自 latent_m310，不是 sparse_dot。

如果 mask 降成本但伤 MRR/MAP:
  需要 candidate-generation-only mask，而不是 scoring mask。
```

这一步可以直接解释 B8 为什么没用：B8 只改 sparse_dot score，而 B10 能拆开 latent branch、sparse branch、query selection、doc selection。

---

## B11：candidate-generation mask vs rerank-full

这是最值得做的 index-side ablation。

很多 high-DF atom 可能是：

```text
candidate generation 时很贵；
rerank scoring 时有用。
```

所以要拆成：

```text
candidate generation:
  排除 high-DF atoms

rerank scoring:
  保留完整 B5 score
```

实验模式：

```text
candidate_gen_nonhead_rerank_full:
  retrieval/postings 只用非 high-DF atoms 生成 candidates；
  rerank 阶段用完整 latent_m310 + sparse_dot + BM25 score。

candidate_gen_full_rerank_nonhead:
  反向对照，检查 head atoms 是否主要影响 rerank。

candidate_gen_nonhead_rerank_nonhead:
  完全移除 head atoms。
```

如果结果是：

```text
candidate_gen_nonhead_rerank_full
  cost 明显下降，
  quality 持平或小幅下降，
```

那么 high-DF 不需要训练期压制，只需要 index/runtime policy：

```text
head atoms rerank-only
non-head atoms candidate-generation
```

这比强行训练 encoder 把 high-DF atom 消掉更安全。

BM25 latent 路线报告已经说明：head atom 控制必要，但全局 latent replacement 不可行；正确方向是 score/index policy，而不是无差别压制。

---

## B12：per-atom one-at-a-time ablation

对这些 atoms 单独跑：

```text
3271
10410
11760
13090
```

每次只 mask 一个 atom，输出：

```text
per-domain ΔMRR/NDCG/R/MAP
oldpos Δ
SciFact Δ
postings Δ
false-positive promotion Δ
positive promotion Δ
```

这一步会告诉你：

```text
13090 是坏 head atom，还是 useful domain anchor？
3271 是 cost-heavy 但质量有用，还是纯 broad shortcut？
10410/11760 是 late checkpoint 扩散出来的坏 atom，还是 step2500 official gain 的来源？
```

不要把所有 high-DF atom 合并处理。它们可能功能不同。

---

# 7. Phase 3：如果需要训练期 high-DF control，应该怎么做

只有 B10/B11/B12 证明 high-DF 需要处理，才进入训练期 ablation。否则不要训练。

B8/B9 已经说明，后置 score 改动和弱 proxy 不够。真正有效的设计应直接作用在：

```text
encoder feature selection
hard presence
expected postings cost
```

---

## B13：DF-aware TopK selection bias

这是我最推荐的 train-time high-DF ablation。

思路：

```text
在 TopK 之前，对 high-DF atoms 的 encoder logits 加 cost bias。
```

定义：

```text
head_cost[a] =
  relu(df_ratio_ema[a] - rho) / (1 - rho)
```

然后：

```text
doc_logits'[a] =
  doc_logits[a] - beta_doc * head_cost[a]

query_logits'[a] =
  query_logits[a] - beta_query * head_cost[a]
```

关键点：

```text
这个 bias 在 feature selection 前生效；
因此它真的能改变 doc_z > 0 的 hard presence；
比 B8 score-side weighting 更对准 high-DF 指标。
```

先做 no-update eval：

```text
beta ∈ {0.02, 0.05, 0.10} * median_topk_logit_gap
rho ∈ {0.10, 0.12, 0.15}
```

如果 no-update 有正向，再做短程训练：

```text
Init:
  B5 step1500 或 B2 step6000

Steps:
  500 / 1000 / 1500

Loss:
  clean CE only

Bias:
  enabled during train and eval
```

如果 no-update 就负向，不要训练。

---

## B14：straight-through hard-presence penalty

B9 的问题是 proxy 太软、太小、和 hard DF 不一致。新版本要用 hard top-k mask 的 straight-through surrogate。

形式：

```text
hard_mask = topk_mask(logits)

soft_mask = sigmoid((logits - kth_logit) / temperature)

mask_st =
  hard_mask.detach()
+ soft_mask
- soft_mask.detach()
```

loss：

```text
L_df =
  mean_doc Σ_a mask_st_doc[a] * head_cost[a] / d_k
+ mean_query Σ_a mask_st_query[a] * head_cost[a] / q_k
```

总 loss：

```text
L =
  CE_multi(score_B)
+ λ_df * L_df
```

不要手动固定 `lambda=1e-4`。要按 CE 比例自动校准：

```text
λ_df =
  target_fraction * EMA(CE) / EMA(L_df_raw)

target_fraction ∈ {0.005, 0.01, 0.03}
```

也就是说，让 DF penalty 的实际贡献达到：

```text
CE 的 0.5% / 1% / 3%
```

而不是 B9 那种 `1e-13` 量级。

停止规则：

```text
M311 MRR/MAP 下降 > epsilon；
latent-only R@1000 明显下降；
oldpos bucket 下降；
SciFact top-rank 下降。
```

---

## B15：high-DF dropout robustness

这不是最终方案，但适合作诊断。

训练时对 selected high-DF atoms 做轻量 dropout：

```text
p_head_dropout ∈ {0.05, 0.10, 0.20}
branch:
  query-only
  doc-only
  both
```

目的：

```text
如果 high-DF 是 brittle shortcut，dropout 应该提升 robustness；
如果 high-DF 是真实质量来源，dropout 会伤 ranking。
```

这可以作为 B13/B14 的低成本补充。

---

# 8. Phase 4：targeted repair 是否要做

现在不要立刻做 SciFact / oldpos repair。先完成 high-DF causal audit。

如果 B5 step1500 通过 high-DF/cost/noharm gate，再考虑 targeted repair。

## 8.1 SciFact repair

触发条件：

```text
B5 step1500 在 FIQA/NFCorpus/M311 上强；
SciFact Recall@100 不差；
但 SciFact NDCG/MRR/MAP 仍明显落后 reference。
```

这与 RLT-Q1 的历史 blocker 一致：M438a 的 SciFact Recall@100 已经很高，但 NDCG/MRR/MAP 仍然不够，说明问题是 top-rank precision，而不是 recall。

修复方式：

```text
Init:
  B5 step1500

Loss:
  0.70 * CE_multi(score_B)
+ 0.30 * NDCG-aware explicit pair loss

Rows:
  只用 judged nonrelevant / graded lower negatives；
  不用 unjudged high-score FP。

Steps:
  250 / 500 / 750

Then:
  clean CE recovery 250 / 500 / 1000
```

这个方向有历史正证据：M438a 的 `ndcg_gap` row-pair loss 能把 top-rank/NDCG 信号推入主策略，但必须用 official/full-corpus surface 验收，candidate gate 会误杀。

## 8.2 oldpos repair

目前不要做 positive-only injection。

Stage-A A2-PI 已经证明：

```text
oldpos injection 能短程修 bucket；
但会 high-DF 扩散；
clean recovery 不保留收益。
```

所以 Stage-B oldpos repair 只有在有 safe negatives 时才做：

```text
positive:
  oldpos qrel positive

negative:
  judged nonrelevant / graded lower / adjudicated negative
```

如果没有 safe negative：

```text
oldpos 只作为 eval bucket 和 candidate source；
不作为 repair loss。
```

---

# 9. 具体下一轮运行建议

## 立即执行

```text
B10-head-causal-mask-sweep
  checkpoints:
    B5 step1500
    B2 step6000
    B5 step2500

  atom sets:
    H2 = [3271,13090]
    H4 = [3271,10410,11760,13090]
    dynamic df_ratio > {0.10,0.12,0.15}

  modes:
    query_mask
    doc_mask
    both_mask
    latent_only_mask
    sparse_only_mask
    final_all_mask
```

然后：

```text
B11-candidate-gen-nonhead-rerank-full
  checkpoint:
    B5 step1500 first
  compare:
    candidate_gen_full/rerank_full
    candidate_gen_nonhead/rerank_full
    candidate_gen_nonhead/rerank_nonhead
```

再做：

```text
B12-per-atom-ablation
  atoms:
    3271,10410,11760,13090
```

这三步都是 no-update，成本比重新训练低，信息量更高。

## 根据结果分支

### 分支 A：mask high-DF 伤质量

结论：

```text
high-DF 是当前质量来源。
```

动作：

```text
不训练 high-DF regularizer。
B5 step1500 继续作为主推。
B2 step6000 保留 strict fallback。
只考虑 index-side candidate-generation mask，如果能降成本不伤质量。
```

### 分支 B：candidate-gen nonhead / rerank-full 成功

结论：

```text
high-DF 对 rerank 有用，但 candidate generation 太贵。
```

动作：

```text
采用 runtime/index policy：
  non-head atoms generate candidates；
  full head+nonhead score rerank。

不需要改 checkpoint。
```

### 分支 C：mask high-DF 提升 noharm/cost 且质量不掉

结论：

```text
high-DF 是可控负担。
```

动作：

```text
先用 no-update mask/profile；
如果稳定，再做 B13 DF-aware TopK bias 短训。
```

### 分支 D：high-DF 中有好 atom 和坏 atom

结论：

```text
不能按统一阈值处理。
```

动作：

```text
建立 atom allow/block list：
  useful head atoms: rerank-only / keep
  harmful head atoms: mask / bias down

后续训练只针对 harmful subset。
```

---

# 10. 我不建议做的事

```text
1. 不继续 B5 到更长 step。
2. 不继续 soup grid。
3. 不继续 B8 的 sparse_dot IDF score-side方向。
4. 不继续 B9 当前 soft proxy。
5. 不直接上更大 lambda 的 B9，除非先改 proxy 和 scale calibration。
6. 不把 B5 step2500 作为主推。
7. 不做 domain router promotion。
8. 不做 mined-hard / unjudged FP overlay。
9. 不做 oldpos positive injection 长训。
```

Q1-DATA 已经证明 mined-hard overlay、TREC objective、BM25 noharm 等方向不能稳定超过 H160 clean；RLT-Q1 也证明 candidate gate 与 official surface 失配，targeted repair 必须用 full-corpus/official 验收。 

---

# 11. 最终下一步计划

我会这样推进：

```text
Step 1:
  冻结 B5 step1500 为 main。
  冻结 B2 step6000 为 fallback。
  冻结 B5 step2500 为 official diagnostic。

Step 2:
  产出 Stage-B closure report：
    B5/B2/B5-2500 同面质量、official、TREC、oldpos、geometry、cost。

Step 3:
  跑 B10/B11/B12 no-update high-DF causal audit。

Step 4:
  如果 high-DF 不伤质量：
    进入 promotion/noharm/cost gate；
    只做 index-side candidate-generation policy。

Step 5:
  如果 high-DF 明确伤 cost/noharm：
    跑 B13 DF-aware TopK bias；
    或 B14 straight-through hard-presence penalty；
    每个只跑 500/1000/1500 step。

Step 6:
  high-DF 决策清楚后，
    再考虑 SciFact NDCG pair repair。
```

一句话判断：

```text
B5 step1500 是当前主候选；
B2 step6000 是安全 fallback；
high-DF 现在是“需要因果审计的风险特征”，不是立即要压掉的错误特征。
下一步优先做 no-update high-DF causal sweep，而不是继续训练或扩大正则。
```

