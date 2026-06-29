结论先给出：

如果目标仍然是“单 checkpoint 的 hit@100 hard no-harm”，
继续提高空间很小，M6E step4000 基本已经是当前训练范式下的 recall frontier。

如果目标改成“给后续 atom-only reranker 提供更高覆盖的候选池”，
还有明显实验空间，尤其是 checkpoint union、profile selector、query/doc profile 交叉诊断、budgeted atom expansion。

你现在这轮 M7 数据更像是在说明：单模型训练已经进入 family-specific recall mass exchange，而不是简单容量不足。


---

1. M7 的核心信号

M7 没有产生可替换 M6E step4000 的 checkpoint。当前 anchor 是：

M6E step4000:
  qa_heldout hit@100 = 0.994892657
  mix_dev_fullold hit@100 = 0.995782971
  avg hit@100 = 0.995337814
  avg hit@50  = 0.983757645
  avg mrr@20  = 0.795947701

M6E 配方汇总：

  checkpoint:
    /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt

  structure:
    input embedding dim = 1024
    SAE atoms / n_features = 16384
    shared query/doc SAE dictionary
    feature_k = 192
    coverage/eval active budget = q192/d384
    retrieval objective k = 100

  training:
    from-zero Stage-A
    max_steps = 10,000
    selected checkpoint = step4000
    batch_size = 384
    lr = 5.0e-5

  train data lineage:
    M2 large train
      -> M2A noharm repair weighted train
      -> M5E recall-only hard-negative mining
      -> M6A recall-bucket oversample
      -> M6E q192/d384 training

  raw row mix:
    total rows = 120,521
    old QA base = 87,219
    new leakage-safe source-doc base = 17,302
    oversampled recall-memory replay = 16,000

  effective weight mix:
    old QA base ~= 43.78%
    new source-doc base ~= 6.69%
    recall-memory replay ~= 49.53%

  base data distribution:
    old QA top families:
      hotpotqa = 13,514
      scientific_biomedical_technical:nfcorpus = 11,571
      c6_continuity:fiqa = 10,576
      fever = 10,162
      entity_finance:fiqa = 9,759
      StackExchange accepted-answer = 7,302
      argument_failure:nfcorpus = 5,464
      c6_continuity:nfcorpus = 5,003
      msmarco weak web search = 4,826
    new source-doc:
      climate-fever = 6,000
      nq = 6,000
      cqadupstack = 3,657
      trec-covid = 1,371
      scidocs = 205
      arguana = 69

  recall-memory replay:
    teacher = M5B step9000
    filter = teacher positive rank >= 51
    raw recall-memory rows = 631
    oversampled recall-memory rows = 16,000
    memory row_weight = 6.0
    rank buckets = 51-100: 10,770; >100: 5,230
    top replay families:
      c6_continuity:fiqa = 3,765
      hotpotqa = 3,329
      c6_continuity:nfcorpus = 1,999
      fever = 1,729
      StackExchange accepted-answer = 1,089
      entity_finance:fiqa = 1,065

  loss:
    weight_coverage_recall = 0.25
    weight_coverage_old_pairwise = 0.05
    weight_coverage_admission_noharm = 0.03
    coverage_admission_margin = 4.0

  why q192/d384:
    q128/d256 + oversample did not pass M5B no-harm;
    q128/d256 + threshold-focused objective also failed;
    q192/d384 produced multiple no-harm checkpoints and step4000 had the
    highest avg hit@100;
    q224/d448 and q256/d512 later improved hit@50/MRR but hurt old-tail
    hit@100, so q192/d384 remains the empirical sweet spot.

Canonical details:
  docs/research-reports/sae-best-checkpoints.zh.md -> M6E Recipe Snapshot

promotion gate 要求同一个 checkpoint 同时超过 avg hit@100，并且 qa_heldout / mix_dev_fullold 的 hit@100、hit@50 都不低于 M6E；没有任何 M7 checkpoint 通过这个 hard gate。

这说明两件事：

1. q192/d384 是有效 recall capacity；
2. 但在当前数据/loss/replay 方式下，M6E step4000 的平衡点很难被一个新全局 checkpoint 超过。

M7 报告也明确指出：继续加 capacity、加 teacher unique rows、做 memory union、加强 old-tail loss、做 family replay，都能改善某些面向，尤其 hit@50 和 MRR，但没有通过 hit@100 hard no-harm gate；当前问题更像 family-specific recall mass exchange，而不是数据量、replay 比例、loss 权重或 active capacity 单项不足。


---

2. “先召回、后排序”这个方向是对的，但指标要改

你说“先着重召回，放弃对 ranking 的严格要求”，这个判断是对的。但要注意：

hit@100 仍然不是纯 recall。

它仍然依赖当前 scorer 把相关文档排进前 100。真正为后续 Stage-C atom-only rerank 服务的 recall，应该更接近：

positive ∈ candidate_pool@K

例如：

hit@200
hit@500
hit@1000
first_positive_rank bucket

如果一个 positive 从 rank 60 掉到 rank 130，hit@100 会显示为 recall 退化；但对 top1000 reranker 来说，它仍然是可恢复的候选。反过来，如果 positive 从 top1000 彻底消失，那才是真正的能力 B 退化。

所以，M7 现在的结论应该拆成两层：

单 checkpoint top100 recall:
  M6E step4000 很强，继续提高很难。

candidate-pool recall for rerank:
  目前数据还不够，需要补 hit@200/500/1000 和 rank bucket audit。

这和 M7 报告自己的建议一致：下一阶段要看 M6E vs M7I 的 per-query 诊断，包括哪些 query 从 M6E hit 变成 M7I miss、哪些从 miss 变成 hit，以及正例是从 top100 外进入 top100，还是只在 top100 内排序移动。


---

3. 单 checkpoint 继续提高的空间：很小

3.1 Seed repeat 没超过 M6E

M7A 是 M6E seed repeat，best avg hit@100 = 0.995003998，低于 M6E 的 0.995337814。这个结果说明 M6E step4000 不是随便换 seed 就能复现并超越的点。

3.2 更大 active capacity 没解决 hit@100

M7B q224/d448 和 q256/d512 都显示：

hit@50 / MRR 有正信号；
qa_heldout hit@100 局部提升；
但 mix_dev_fullold hit@100 明显退化。

q224/d448 在 step1000 的 qa_heldout hit@100 delta 是 +0.000558615，但 mix_dev_fullold hit@100 delta 是 -0.001321733；q256/d512 的 hit@50/MRR 更高，但 mix_dev_fullold hit@100 delta 仍为 -0.001132905。

这说明问题不是简单的：

active K 不够大。

更大 q/d capacity 可能让模型覆盖更多新 surface，也可能让 old-tail 的精细平衡被破坏。

3.3 Replay / data union 也主要是重分配

M7C 的 teacher unique rows 对 hit@50/MRR 有正信号，但替换旧 memory 后伤 old tail；M7F 用 anchor-preserving fixed-budget union 几乎追平 M6E，avg hit@100 delta 只有 -0.000006169，但 qa_heldout 提升、mix_dev_fullold 下降；M7G 保留 full old 16k 再加 low-weight new 2k，仍然 hard recall 失败。

M7F 很关键。它说明：

新 rows 不是天然有害；
但只要把它们放进同一个全局 checkpoint，
模型就会在 qa_heldout 和 old mix 之间重新分配 recall mass。

3.4 Family replay 证明“可修一边，但会伤另一边”

M7I 是最有信息量的实验。它的 avg hit@100 仍比 M6E 低 -0.000274807，但 hit@50 +0.001077324，MRR +0.003129750；qa_heldout hit@100 delta 是 +0.000079811，mix_dev_fullold hit@100 delta 是 -0.000629425。

family 诊断更清楚：

M7I gains:
  qa_heldout scientific_biomedical_technical:nfcorpus +0.007042289
  qa_heldout climate-fever +0.001422465
  mix argument_failure:nfcorpus +0.000851810
  mix scientific_biomedical_technical:nfcorpus +0.000668883

M7I losses:
  mix c6_continuity:fiqa -0.028169036
  stackexchange-accepted-answer -0.027027011
  entity_finance:fiqa -0.004932165
  hotpotqa -0.000949383

这不是无效实验。它证明 family replay 能把某些区域修起来，但不是净增能力，而是把损失转移到其他 family。


---

4. 当前最重要的解释：不是没法提高，而是不能再用“一个全局 checkpoint”吸收所有目标

M6E 的成功组合很窄：

data:
  104,521 base rows
  + 16,000 duplicated recall-memory rows
  duplicated memory row_weight floor = 6.0

objective:
  coverage_recall = 0.25
  old_pairwise = 0.05
  admission_noharm = 0.03
  admission_margin = 4.0

capacity:
  q192/d384

checkpoint:
  step4000, not later step

报告判断它不是“训练得更多”赢，而是在 step4000 形成了一个很窄的 recall 平衡点；后续训练、更大 capacity、数据替换、数据补充、replay 加强，都容易把这个平衡推向某一组 family。

这基本说明：继续做单 checkpoint 的全局训练，收益会越来越小。

但这并不说明 recall 不能继续提高。它说明下一步应该从：

train one better checkpoint

改成：

select / union / route multiple recall profiles


---

5. 我认为还可以继续提高的地方

5.1 最高概率方向：checkpoint union / recall-only selector

M7F 和 M7I 都有局部正信号：

M7F:
  qa_heldout hit@100 +0.000239432
  mix_dev_fullold hit@100 -0.000251770
  avg 几乎追平 M6E

M7I:
  qa_heldout overall 小幅为正；
  biomedical/nfcorpus、climate-fever 等 family 明显为正；
  但 c6/fiqa、entity/fiqa、StackExchange tail 退化。

这意味着一个简单 selector 的 oracle 很可能超过单 checkpoint：

old mix / c6 / entity_finance / StackExchange:
  use M6E step4000

biomedical_nfq / climate-fever / specific qa_heldout new surface:
  use M7I or M7F

uncertain:
  default M6E

先不要训练 selector。先做 oracle：

oracle_best(M6E, M7F, M7I) @100
oracle_best(M6E, M7F, M7I) @200
oracle_best(M6E, M7F, M7I) @500
oracle_best(M6E, M7F, M7I) @1000

如果 oracle 提升明显，再训练 router。M7 报告也建议测试 recall-only selector / checkpoint union，先看 union top100 是否提高 oracle hit@100，再决定是否训练 selector。


---

5.2 第二高概率方向：candidate-pool union，而不是 top100 单输出

如果后面有 Stage-C atom-only reranker，那么当前最有价值的不是直接输出 top100，而是构建更好的候选池。

可以做：

candidate_pool =
  M6E top1000
  ∪ M7F top1000
  ∪ M7I top1000

然后去重，保留：

top200 / top500 / top1000 / top2000

接着用 atom-only Stage-C reranker 排序。

这条路线和“放弃 ranking 严格要求”一致。它把 M7I 的局部新 family recall 和 M6E 的 old-tail 稳定性一起保留下来。

关键评估不是 MRR，而是：

pool_hit@200
pool_hit@500
pool_hit@1000
pool_positive_coverage
per-family miss count
candidate_count / postings cost

如果 union@1000 显著超过 M6E@1000，而 cost 可控，那么 recall 目标还有提升空间。


---

5.3 第三高概率方向：query/doc profile 交叉实验

现在还不知道 M7 的 recall mass 交换主要来自哪一侧：

query atoms 变了？
doc atoms 变了？
还是 query/doc 同时变，导致 overlap geometry 变？

建议做 2×2 cross-profile eval：

Q=M6E, D=M6E
Q=M6E, D=M7I
Q=M7I, D=M6E
Q=M7I, D=M7I

同样对 M7F 做：

Q=M6E, D=M7F
Q=M7F, D=M6E

如果 Q=M7I, D=M6E 能修一部分 qa_heldout，而不伤 mix 太多，说明主要收益来自 query-side atom selection。那后续可以只做：

query profile router

而不是多套 doc index。

如果必须 D=M7I 才有收益，那就需要：

multi-index / doc-atom union / profile-specific postings

这一步非常关键，因为你前面已经倾向于 doc/rerank 只依赖 atoms。cross-profile 能直接告诉你是否需要多套 doc atoms。


---

5.4 第四方向：budgeted atom union，而不是 checkpoint retrain

可以不训练新 checkpoint，直接合并 query atoms 或 doc atoms。

Query atom union

对同一个 query：

q_atoms = M6E_q_atoms ∪ M7I_q_atoms

然后加预算：

keep all M6E atoms
add M7I atoms only if:
  not already in M6E
  DF not too high
  contribution above threshold
  family/router says useful

例如：

q192 baseline
+ up to 32 M7I tail/mid atoms

这会打开更多 postings，用于 candidate expansion。因为排序交给 Stage-C，这个实验只看：

candidate coverage gain
postings cost increase
old-tail noharm

Doc atom union

对文档侧：

d_atoms = M6E_d_atoms ∪ M7I_d_atoms

然后 cap：

d384 -> d448 / d512

如果 q256/d512 capacity 本身会伤 old-tail，那么直接全量大 capacity 不稳；但 budgeted union with M6E-preserving priority 可能更稳：

先保留 M6E d384；
只添加 M7I 中低 DF、family-useful、非重叠 atoms；
cap high-DF additions。

这比重新训练 q256/d512 更符合当前诊断。


---

5.5 第五方向：M7F local sweep / paired significance check

M7F 的 avg hit@100 delta 是：

-0.000006169

这已经接近数值平局。

这类差异很可能对应极少数 query 的变化，甚至可能小于某些分组平均的一个 query unit。因此值得做一个非常小的检查：

1. M7F step4500/4750/5000/5250/5500 dense sweep
2. exact hit count，不只看 rate
3. paired query win/loss count
4. bootstrap confidence interval
5. hit@50 per-surface noharm

但这只能作为低成本 sweep，不应升级成新一轮大训练。如果只是靠随机穿过 gate，未必是真 frontier 扩大。


---

6. 不建议继续投入的方向

基于 M7 数据，不建议继续做：

1. q224/q256 full run
2. old/new replay 比例网格
3. 继续 duplicate family rows
4. 继续加 old-tail loss 权重
5. 同一 checkpoint 里同时追 hit@100、hit@50、MRR

报告本身也得出类似结论：不建议继续加大 q224/q256 full run、继续调 replay 比例、继续只加 family row_weight 或 duplicate rows、继续用同一目标同时追 hit@100 和 MRR。

这里的原因不是这些方向完全无效，而是它们已经显示出模式：

能提高某个面；
但会伤另一个面；
最后不能扩大 global hit@100 no-harm frontier。


---

7. 需要补的诊断

我建议先做一个 M7-Recall-Mechanism-Audit，包含这些表。

7.1 Query transition table

比较 M6E 与 M7I / M7F：

M6E hit, M7I hit
M6E hit, M7I miss
M6E miss, M7I hit
M6E miss, M7I miss

每个 family 单独统计：

qa_heldout scidocs
climate-fever
scientific_biomedical_technical:nfcorpus
c6_continuity:fiqa
entity_finance:fiqa
stackexchange-accepted-answer
hotpotqa
cqadupstack

7.2 Rank bucket transition

对 positive rank 分桶：

1-20
21-50
51-100
101-200
201-500
501-1000
>1000 / missing

核心问题：

M7I 的 old-tail loss 是 top100 -> 101-200？
还是 top100 -> >1000？

M7I 的 new-family gain 是 >1000 -> top100？
还是 101-200 -> top100？

如果主要是 top100 周边移动，那么 Stage-C rerank/candidate union 足够。
如果是 >1000 的真实进出，才需要继续改 recall geometry。

7.3 Atom overlap failure attribution

对 M6E hit / M7I miss 的 query-positive pair，看：

positive doc 是否仍在 candidate@1000
query active atoms 是否变化
doc active atoms 是否变化
shared atom count 是否下降
tail/mid/head atom mass 是否变化
high-DF atom mass 是否变化
top contributing atoms 是否被替换

目标是判断：

loss 来自 query-side atom selection？
doc-side posting membership？
还是 scorer threshold？

7.4 Family conflict graph

构建 family × atom 的 usage / contribution matrix：

family -> top query atoms
family -> top doc atoms
family -> top shared atoms
family -> atoms whose activation predicts win/loss

然后看：

scidocs / climate-fever 的 gain atoms
是否和 c6/fiqa / entity_finance 的 guard atoms 冲突。

如果冲突集中在少数 atoms，可以考虑 atom splitting 或 family-specific query bias；如果冲突分散，则更适合 selector / multi-profile。


---

8. 如果必须继续单 checkpoint，应该怎么做？

单 checkpoint 不是优先方向。但如果必须做，我只建议两类受约束实验。

8.1 M7I-lite，而不是 M7I-plus

M7I 已经说明 replay 能修新面，但过量会伤 old mix。下一步不是继续加 replay，而是反向减量：

start from M7G data
reduce:
  scidocs duplicate strength
  cqadupstack duplicate strength
  climate duplicate strength

add:
  c6/fiqa no-regression validation stop
  entity/fiqa no-regression validation stop
  stackexchange no-regression validation stop

目标不是提高 MRR，而是找一个更接近 M7F/M7I 之间的 point。

8.2 M6E-support-preserving loss

不要继续用普通 row_weight。改成约束 M6E 的 support 不漂移：

on old-critical rows:
  penalize divergence from M6E q_atoms / d_atoms
  penalize loss of M6E top contributing overlap atoms
  penalize positive rank crossing from <=100 to >100

on new rows:
  allow recall expansion

可以做近似：

L = CE_new
  + λ1 * support_Jaccard_loss(old_guard, current, M6E)
  + λ2 * atom_logit_distill(old_guard, current, M6E)
  + λ3 * no_regression_hinge(old_guard)

这比继续 duplicate rows 更直接，因为当前问题不是“old rows 不够多”，而是新目标会改变 old family 的 atom support。


---

9. 和 Stage-C atom-only rerank 的关系

如果你接受后续有 atom-only Stage-C reranker，那么 M7 阶段的目标应该从：

same checkpoint must maximize hit@100 / hit@50 / MRR

改成：

recall profile must maximize candidate coverage under cost budget

也就是：

M6E:
  stable anchor

M7F/M7I:
  candidate expansion profiles

Stage-C:
  final ordering

这会改变实验判断。比如 M7I 虽然不能 promote 为 top100 checkpoint，但它可能是很好的：

candidate expansion profile

尤其是在 biomedical/nfcorpus、climate-fever、argument/nfcorpus 这些它明确增益的区域。


---

10. 我建议的下一轮实验顺序

第一组：不训练，先算上限

R0. M6E/M7F/M7I rank bucket audit
R1. M6E ∪ M7F ∪ M7I candidate union @200/@500/@1000
R2. oracle family selector @100/@200/@1000
R3. exact hit count + paired win/loss + bootstrap

判断标准：

如果 union@1000 明显提升：
  继续走 multi-profile candidate pool + Stage-C rerank。

如果 oracle selector 明显提升：
  训练 query/family router。

如果 union 没提升：
  说明 M7 没有提供额外 candidate coverage，单靠这些 profiles 不够。

第二组：定位 query/doc 责任

R4. Cross-profile eval:
    Q=M6E/D=M6E
    Q=M6E/D=M7I
    Q=M7I/D=M6E
    Q=M7I/D=M7I

R5. 对 M7F 同样做 cross-profile。

判断标准：

query-side explains gain:
  做 query profile router / query atom union。

doc-side explains gain:
  做 multi-index / doc atom union。

both required:
  做 profile-specific index，Stage-C 输入 profile_id。

第三组：受约束 candidate expansion

R6. q-atom union:
    M6E q192 + M7I low/mid-DF extra atoms, cap +16/+32/+64

R7. doc-atom union:
    M6E d384 + M7I selected d atoms, cap d448/d512

R8. checkpoint topK union:
    M6E top1000 + M7I top1000 -> Stage-C candidate pool

判断标准：

pool_hit@1000 gain / postings cost increase
old-tail noharm
family gain/loss

第四组：只有在前面失败时才训练

R9. M7I-lite
R10. M6E-support-preserving constrained training
R11. PCGrad / family-gradient conflict training

这些是后置项，不应先做。


---

11. 最终判断

这个目标还可以继续提高，但要换定义：

单 checkpoint hit@100 hard no-harm:
  继续提高空间很小。
  M6E step4000 应继续作为 recall anchor。

候选池 recall / top1000 coverage:
  还有空间。
  M7F/M7I 已经暴露出互补信号，值得做 union 和 selector。

最终可部署质量:
  应该由 M6E anchor + expansion profile + atom-only Stage-C rerank 组成，
  而不是强行找一个全局 checkpoint 同时解决所有 family。

最值得立刻做的不是新训练，而是：

1. M6E vs M7F/M7I per-query rank bucket audit；
2. checkpoint union @200/@500/@1000；
3. oracle family selector；
4. query/doc cross-profile eval；
5. budgeted q/doc atom union。

如果这些上限实验显示 candidate-pool recall 明显提升，那么 M7 系列并没有失败；它只是说明“单 checkpoint promotion”不是正确承载形式。
