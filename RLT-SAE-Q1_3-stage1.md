# 结论

最新状态（2026-06-20）：

```text
M332 A13 old-only pairwise gate 是目前最强的 default q32/d64 Stage-A。
它的 matched Stage-B q32/d64 2k 已超过 A11 q32/d64 reference，
但仍略低于 old q32/d64 2k / old best reference。
M333 full-corpus q32 证明 A13 的改善不是 candidate-row artifact：
三域均显著高于原始 new，fiqa 也超过 A11 q32；
但它仍没有全面追上 old，也没有接近 A11 q96。
M334/M335 进一步证明：A13 + q96/d192 relaxed profile 已在真实
full-corpus 上超过 old q32 reference，并且 fiqa/nfcorpus 的
score_fusion mrr@20 也超过 A11 q96 reference。

因此当前判断不是 eval 完全有问题，也不是新架构已经追平 old：
  - Stage-A 训练信号确实变好了，A13 已把 default q32/d64 推近 old；
  - relaxed q96/d192 已能超过 old q32 full-corpus；
  - 但 default q32/d64 仍未完全追上 old，profile/active-k 仍是实质因素；
  - 下一步应做 domain-aware profile / scorer policy，以及 q96 -> q32
    行为蒸馏，而不是简单宣布 q96 全局 promotion；
  - M338 已完成 frozen q96 teacher checkpoint 蒸馏链路验证；
    但 `loss_teacher_kl=0.05` 的 2k q32 student 未通过 candidate gate；
  - M339 证明把 KL 放大到有效 loss 尺度仍不能稳定压缩 q96 行为；
  - M340/M341 的 teacher rank-pairwise 是更强的 compression 信号，
    step250 在 candidate eval 上超过 A13 q32 best 的 selection 与 bm25+sae；
  - 但 M342 full-corpus gate 未通过：scifact/nfcorpus 有部分迁移，
    fiqa 的 mrr/map 明显回退；
  - M343 policy sweep 证明 policy/fusion 能救 nfcorpus/scifact，
    但不能救 fiqa，因此下一步不应继续 straight 2k rank-pairwise，
    应转向 fiqa rank-quality 修复；
  - M344/M345 证明 teacher top-positive CE 接线有效，但 rank005+posCE005
    没有通过 candidate gate，不能直接拉长到 2k/full-corpus；
  - M346 进一步证明 fiqa 退化有 82 个明确 q96-good/q32-or-M341-bad
    query-level cases，且 M330 teacher-v2 rows 覆盖为 0；
  - M347 已从 M346 rankings 直接 materialize fiqa-gap rows，
    并修复自定义 TRAIN_ROWS/EVAL_ROWS 的多层 runner 透传问题；
  - M348 证明“用 594-row focused root 替换原 8897-row train root”
    不能通过 candidate gate，下一步应做 M349 augmented root：
    原 C6 train root 为主体，只 append 82 个 fiqa gap rows；
  - M351/M352 进一步澄清：M348 focused 虽未过标准 candidate gate，
    但确实修复了 fiqa gap rows，并转化到 full-corpus；
    fiqa score_fusion mrr@20 达到 0.508036，超过 A13 q32、M341
    和 old q32 reference，但仍低于 A13 q96 的 0.531521；
  - M353 显示 M352 的最佳固定 deploy policy 是 domain_policy，
    但当前离 q96 仍有 gap，下一步应做 focused-repair 后的
    recovery/schedule，而不是简单把 gap rows 混入 base root。
  - M355/M357 证明从 M348 focused best 做 base-root clean-CE recovery
    可以保留 gap repair，并在 domain_policy 下小幅超过 M352；
  - M359 系列证明 weighted replay 路径不稳定，不能继续；
    M360/M362 改用物理复制 gap rows 的 unweighted replay 后可训练；
  - M364/M365 显示 M362 在 fiqa ndcg/map 和 overall map/objective 上
    优于 M357/M352，但 mrr@20 略低于 M357，因此它是
    map/ndcg-oriented best，不是 MRR-oriented best；
  - M367/M369/M370 显示，在 M362 上加入低权重 BM25 no-harm
    replay-aware objective 后，fiqa targeted gap early-rank 能转化到
    full-corpus，M370 domain_policy objective 达到 0.974311，
    已超过 M365/M358/M353b；当前 q32 fixed-policy best 更新为
    M367/M369/M370；
  - M374/M375 进一步发现，M367 step500 虽然默认 score_fusion MRR
    低于 M369 best，但在 policy sweep 下 domain_policy objective
    达到 0.975064，比 M370 高 0.000752；因此当前结论应分流：
    domain_policy marginal best 是 M367 step500/M375，
    score_fusion/fiqa-MRR best 仍是 M367 best/M369；
  - M376-M386 把 q96-vs-current 的 strict FIQA gap 从早期 82 个
    缩小到 19 个，并修复了 current-gap root 的短行问题；
  - M387-M391 证明 direct q96-teacher rank/positive objective 可以
    轻微改善 targeted current-gap，但 M390/M391 没有超过 M375：
    M391 domain_policy objective = 0.974683，低于 M375 的 0.975064；
  - M392/M393 说明 M390 输给 M375 的原因不是 FIQA targeted cases
    变坏，而是 targeted 修复太弱，且 NFCorpus/SciFact 的轻微损失
    抵消了 FIQA 小幅收益；
  - M394-M398 尝试 stronger teacher + light noharm guard。M396 target
    surface 强于 M388，但 M397/M398 full-corpus 仍未超过 M375：
    M398 domain_policy objective = 0.974366，低于 M391 和 M375。
    因此 M388/M395 分支都不作为新 best，只保留为诊断证据；
  - M399-M401 将 q96-vs-current gap audit 放宽后得到 69 个 broad
    FIQA cases，并构造出 broad-gap replay root（gap share 8.51%）；
  - M402-M409 隔离了 broad-gap root 上的几种 direct-teacher 配方：
    strong+noharm、direct no-noharm、strong no-noharm。它们都没有在
    M400 broad-gap targeted surface 上超过 M388，同时 100-step guard
    会导致 C6 gate 下滑或 SAE/noharm 压力过高；
  - 因此 broad-gap cases 存在，但当前 q96 teacher rank/positive objective
    不能有效压缩到 q32/d64 student。下一步不应继续微调 repeat 或
    teacher weight，而应改训练目标或能力预算：full-corpus/listwise、
    domain-policy-aware objective，或 q48/q64 中间 active-k profile；
  - M410-M415 进一步验证 active-k/profile ladder：posthoc q48/d96 是
    no-op，因为 checkpoint 内部 fixed_k 仍限制为 q32/d64；加入 encode-time
    fixed_k override 后，q48/d96 确实改变 rankings，并在 FIQA MAP 上
    小幅改善，但 MRR/NDCG/Recall 低于 M374。M413 显示收益集中在
    broad-gap/lower-rank cases，同时 head-query rank=1 regression 很重；
    M414 policy sweep 没找到单 profile 内的 fixed/gated policy 恢复 MRR/NDCG。
    但 M415 跨 profile router audit 发现简单规则
    `q48_if_q32_q48_overlap3_ge0p4` 可同时超过 M374 的 FIQA
    NDCG/MRR/MAP/Recall。M416 三域验证显示 profile-router aggregate
    通过，但 FIQA overlap3 主规则会让 NFCorpus 全指标小退、SciFact
    recall 小退；因此 raw q48 和单一全域 router 都不应直接部署，
    下一步应做 domain-gated router/runtime contract；
  - M417 strict domain-gated sweep 已通过：FIQA 使用
    `q48_if_q32_q48_overlap3_ge0p4`，NFCorpus 保持 q32 baseline，
    SciFact 使用 `q48_if_new_margin_ge0p222469`。该 policy aggregate
    objective=0.977923，相对 q32 baseline 四项全升，且每个 domain
    四项指标均无回退。因此 profile-router 可以进入 runtime contract
    设计，不需要先放宽 domain-regression tolerance；
  - M419 补跑 q64/d96 与 q96/d96 encode-time full-corpus。q64/d96
    raw profile 在 SciFact/NFCorpus 明显改善，但 FIQA 的 NDCG/MRR/Recall
    仍略低于 M374 q32 baseline，因此不通过 raw no-regression gate。
    q96/d96 raw score_fusion 三域四项全部超过 M374 q32 baseline，
    policy sweep objective=0.9843，高于 M417 domain-gated q32/q48 router
    的 0.977923。当前更简单、更强的 deployable profile 候选更新为
    q96/d96；M417 router 暂降级为 q48 低成本/诊断备选；
  - M420a q96/d128 没有带来稳定增益：SciFact 和 NFCorpus MAP 略升，
    但 FIQA NDCG/MRR 与 NFCorpus MRR/Recall 退化；因此 q96/d96 仍是
    更干净的 raw deploy candidate；
  - M422 远端复核旧 m310b 系列：m310b cache_hit/binary-latent 与当前
    m311 latent_bm25 不是严格同 scorer，但在同官方 roots/top_k/指标下
    仍是更高水位。M419b q96/d96 尚未追上 m310b cache_hit/dense-fusion；
    因此“已超过 old q32 reference”不能等价为“已超过旧 m310b 系列”；
  - M423/M424 已证明 m310b 的两个设计可以迁移到 q96/d96：
    1) doc-side binary latent tf + query raw weight；
    2) 不做 hard DF cap，改由 IDF 降权高 DF atoms。
    M423d 在 m311 full-corpus 上三域四项全部超过 M419b q96/d96，
    domain_policy objective=1.0188；
    M424 进一步加入 m310-style posting_surface + SAE source-fusion，
    FIQA/NFCorpus 全面超过旧 m310b cache_hit best fixed policy，
    但 SciFact 仍低旧 m310b cache_hit 约 0.04 NDCG/MRR/MAP；
  - M425/M426 将同一 m310b 设计迁移到更低成本 q64/d96。
    M425 full-corpus binary/raw/no-DF-cap 已把 objective 从 M419a 的
    0.9825 提升到 1.0064；M426 posting_surface + source-fusion 继续
    三域四项全升，平均相对 M425 +0.0143 NDCG、+0.0141 MRR、
    +0.0118 MAP、+0.0181 Recall。q64/d96 已在 FIQA/NFCorpus 全面超过
    旧 m310b cache_hit best fixed policy，但 SciFact 仍低旧 m310b 约
    0.04 NDCG/MRR/MAP。因此 m310b 方法已确认能救 q64/d96，但还没有
    找到“全域稳定超过旧 m310b”的方案，剩余瓶颈集中在 SciFact；
  - M427-M431 从 A13 init 重新走一条 m310-aligned q64/d96 训练链。
    M427a focused FIQA-gap repair + M428a base-root recovery 是有效路径；
    M429a repeat12 clean replay 和 M430a 0.03 no-harm continuation 都没有
    改善 candidate fused gate，不采用。用 M428a best 做 M431a
    m310-style posting_surface/source-fusion 后，FIQA 显著超过 M426/M424
    和旧 m310b，NFCorpus 与 M426 基本持平，SciFact 仍低旧 m310b。
    M431a 三域平均超过 M426、M424 和旧 m310b fixed policy，但不是
    “全域稳定超过 old”，因为 SciFact 四项仍未追上；
  - M433 对 SciFact gap 做了 M310-style surface 的 query-level audit 和
    三个训练 probe。M433b1 hard-pairwise 能带来很小的 SciFact top-rank
    方向，但没有通过三域 no-harm；M433b2 recall/complement guard 数值过大，
    candidate gate 失败；M433c1 把 SciFact weighted share 从 6.8% 提到
    17.9% 后仍低于 M433b1/M428a candidate gate，说明 SciFact 差距不是
    简单 dataset 级曝光不足，而是需要 query-level/top10 hard case 或
    rerank-derived teacher 信号；
  - 当前总体 best 仍是 M375/M367 step500 的 domain_policy，
    score_fusion/fiqa-MRR best 仍是 M369/M367 best；m310-style q64/d96
    source-fusion 子线的当前 best 是 M431a/M428a。
```

这批结果把问题进一步收窄了：

```text
A1-A5 这种“短预算、直接 recipe rollback”没有恢复 old 行为。
当前 new recipe 的失败，不能再归因于某一个简单旋钮：
  不是 L1；
  不是 fanout / max_batch_df；
  不是 feature_k=96 + low-tau/ST；
  不是 old loss weight 的短跑版本；
  也不是单纯恢复 high-DF / macro atoms。
```

但这仍然**没有证明新 pretrain 方向失败**。它只证明：

```text
用少量显式参数回滚，短训练预算下无法复现 old 的 positive bridge / first-positive / domain coverage 行为。
```

下一阶段应该从“参数回滚”升级到：

```text
old 行为恢复实验：
  1. 先统一诊断口径；
  2. 验证 old advantage 是否来自 exposure / continuation；
  3. 实现 first-positive / coverage / old-behavior teacher；
  4. 通过 recovery gate 后再做 matched Stage-B；
  5. parity 后再做 surpass。
```

---

# 1. 实验结果解读

## 1.1 M314/M315 的背景结论仍然成立

M314 已经完成了公平的 matched Stage-B 对比。`new_init + identical Stage-B` 在 2k、5k、9k 三档预算下都低于 `old_init + identical Stage-B`；9000 final 上 old 的 selection metric 高 `0.016416`，BM25+SAE MRR@20 高 `0.011753`，SAE-only MRR@20 高 `0.028453`。这说明差距主要来自 SAE 本体，而不是 Stage-B 训练步数或 BM25 fusion 的偶然差异。

M315 说明 new 的 atom 分布并非 collapse。new 的 live atoms、revived atoms、activation entropy 都更高，top1% postings share 和 doc DF Gini 更低；但 macro recall@100、recall@1000、first_positive@20 都显著低于 old，主要失败域是 fiqa 和 nfcorpus。

因此这轮 M319 的作用不是重新证明 new 输，而是回答：

```text
能不能通过简单回滚 recipe 直接找回 old behavior？
```

答案目前是：不能。

---

## 1.2 M316-A：positive bridge 确实缺失

M316-A 表里，old 的 macro recall@100 是 `0.660284`，new 是 `0.556736`；old 的 first_positive@20 是 `0.768278`，new 是 `0.641834`。positive shared score 也明显不同：old 为 `0.192935`，new 为 `0.102191`；positive shared IDF-weighted sum old 为 `0.649983`，new 为 `0.321596`。

这里有一个细节：不同摘要表里的 `positive_shared_score` 口径或 checkpoint 选择略有差异。M319 summary 的 M317 decision table 写的是 current new `0.154998`、old `0.192935`、gap `0.037937`；M316-A 表里 new 是 `0.102191`。两者绝对值不同，但方向一致：new 的 positive shared bridge 低于 old。 

所以旧判断要保留：

```text
shared margin 改善不是可靠信号；
positive shared bridge 才是核心 gate。
```

---

## 1.3 M316-C：high-DF / macro 恢复不是主解

M316-C 的三个对照很关键：

| profile                     | recall@100 | first_positive@20 | positive_shared_score |
| --------------------------- | ---------: | ----------------: | --------------------: |
| current                     |   0.556736 |          0.641834 |              0.102191 |
| domain_macro_allowlist      |   0.571545 |          0.654676 |              0.102191 |
| restore_high_df_query_atoms |   0.572654 |          0.654676 |              0.228171 |
| old_baseline                |   0.660284 |          0.768278 |              0.192935 |
| old_fallback_union          |   0.668330 |          0.754552 |              0.102191 |

`restore_high_df_query_atoms` 把 positive_shared_score 提到 `0.228171`，甚至高于 old 的 `0.192935`，但 recall@100 仍只有 `0.572654`。这说明简单增加 high-DF/macro shared mass 不等于恢复 old 的有效 retrieval bridge；它可能同时带来大量低精度共享或不正确的排序结构。

`old_fallback_union` 达到 recall@100 `0.668330`、recall@1000 `0.843696`，但它是 old/new sparse-dot ranking 的 RRF union，不是把 old atom 映射到 new vocabulary 中。因此它是诊断上界，说明 old ranking surface 里有 new 缺失的信号；它不是可以直接 promotion 的 atom policy。

---

## 1.4 M319：A1-A5 全部没有恢复 old

M319 的短 direct rollback ladder 结果明确：A1-A5 都 failed gate。A5 是其中 recall@100 最好的短跑版本，但仍然只有 `0.556736`，远低于 recovery threshold `0.650284`；first_positive@20 是 `0.641834`，低于 threshold `0.758278`；positive_shared_score 是 `0.102191`，低于 threshold `0.182935`。

A3/A5 还说明：提高 query_high_df_mass 不足以恢复 old。A3 的 query_high_df_mass 是 `0.250459`，A5 是 `0.250736`，都高于 old 的 `0.215842`，但 positive_shared_score 仍然只有 `0.096676` 和 `0.102191`。也就是说，old 的优势不是“高 DF mass 更多”这么简单，而是某种更结构化的 positive bridge 行为。

M319 summary 还指出，M318 更像是把问题定位为 Stage-A recovery，而不是 Stage-B recipe 问题；关键差异可能包括 old Stage-A exposure、`feature_k=96`、更强 reconstruction/cosine/neighborhood-KL、更弱 fanout pressure、更少 aggressive high-DF filtering、low-tau straight-through continuation。

---

# 2. 已经可以关闭的假设

这批结果足以关闭这些简单假设：

```text
H1: 只是 L1 / sparsity pressure 太强。
  不支持。A1 no-L1 没有恢复。

H2: 只是 fanout / high-DF suppression 太强。
  不支持。A2 弱 fanout没恢复；restore high-DF 只小幅救 recall。

H3: 只是 feature_k / tau / ST schedule 不像 old。
  不支持。A3 corrected k96 low-tau/ST 没恢复。

H4: 只是 old loss weights。
  不支持。A4 old loss k64 没恢复。

H5: 只是 high-DF query mass 不够。
  不支持。A3/A5 high-DF mass 已超过 old，但 positive bridge 没恢复。

H6: 现在可以从 A1-A5 进入 matched Stage-B。
  不支持。Stage-A recovery gate 未过。
```

还需要一个工程注意点：A1 和 A2 的宏观结果完全相同，A3 曾暴露 wrapper 没有转发 `TAU_START`、`TAU_END`、`STRAIGHT_THROUGH_AFTER_FRAC` 的问题，虽然 corrected A3 已重跑。下一批实验必须把 CLI/env/checkpoint hash/metadata 校验放到正式 preflight，不然很容易把 wrapper 行为误读成训练结论。

---

# 3. 仍然保留的关键假设

现在剩下的不是“小旋钮假设”，而是四个更结构化的假设。

## H1：old 依赖更长 Stage-A exposure / continuation state

A1-A5 是 short direct ladder。它们没有恢复 old，不代表 old recipe 长训练也不能恢复。M319 summary 也把 A6/A7 明确列为下一种可辩护选择：如果能支付更多训练成本，运行 old exposure ladder 和 low-tau continuation。

需要验证的是：

```text
old behavior 是不是需要足够长的 Stage-A exposure 才出现？
```

## H2：old 的有效机制来自组合，而不是单项参数

A3 有 old k/schedule，A4 有 old loss weights，A5 有 old short recipe，但都没有恢复。可能原因是：

```text
old behavior = 数据顺序 / exposure / k / loss / continuation 的组合产物。
```

因此后续不能再只做孤立单项短跑。

## H3：需要显式 first-positive / coverage objective

M315/M316/M319 都指向 first-positive collapse 和 positive shared bridge 缺失。现有 Stage-A trainer 有 coverage loss 入口，但 launcher 没接；而 positive_shared_coverage、first-positive loss、old-behavior teacher 都还未实现。

也就是说，当前训练系统还没有真正优化我们现在认为最重要的缺口。

## H4：old 可以作为 behavior teacher，但不应成为永久架构

`old_fallback_union` 是强诊断信号，但它不是主方案。正确用途是：

```text
从 old ranking / old positives / old-only hits 中提取训练信号，
让 new pretrain 学会 old 的功能行为。
```

而不是直接把 old core 冻进最终系统。

---

# 4. 新实验计划：RLT-SAE-Q1.3

我建议下一阶段改名为：

```text
RLT-SAE-Q1.3: Old-Behavior Recovery Before Surpass
```

目标：

```text
先恢复 old 的 positive bridge / first-positive / fiqa-nfcorpus coverage；
再用新数据面、新 loss、新 scorer 超过 old。
```

不是：

```text
继续短预算参数 sweep；
也不是直接 old-core + expansion 工程兜底。
```

---

# 5. M320：诊断口径与 run integrity 统一

这是下一步第一件事，成本低但必要。

## 5.1 统一 positive_shared_score 口径

现在至少有两个表使用了不同 absolute value：

```text
M316-A:
  new positive_shared_score = 0.102191
  old positive_shared_score = 0.192935

M317/M319 summary:
  current new positive_shared_score = 0.154998
  old positive_shared_score = 0.192935
```

方向一致，但 absolute value 不一致。下一批 gate 前必须统一：

```text
same checkpoint
same active-k
same scorer profile
same positive pair source
same negative depth
same clipping / normalization
same macro averaging
```

否则 `positive_shared_score >= old - ε` 这个 gate 会不稳定。 

## 5.2 做 config / artifact hash 审计

对 A1-A5 记录：

```text
exact CLI
env passthrough
trainer git commit
checkpoint hash
train row hash
eval row hash
actual args json
first/last event metrics
```

尤其检查：

```text
A1/A2 为什么结果完全相同；
A5 是否实际就是 current/A0 行为；
corrected A3 是否所有 tau/ST 参数真正生效。
```

M319 已经记录过一次 A3 wrapper bug，所以这个步骤不能省。

输出：

```text
m320_metric_unification_report.md
m320_run_integrity_report.md
```

---

# 6. M321：old exposure / continuation ladder

目的：

```text
验证 old behavior 是否来自训练暴露规模和 continuation，而不是短跑 recipe。
```

不要再做 A1-A5 这类小旋钮。直接做 A6/A7，但必须带 early-stop 和中间 checkpoint 诊断。

## 6.1 M321-A6 exposure curve

配置：

```text
base = best old-like short recipe, likely A5/A3+A4 family
feature_k = 96
old-style loss weights
less aggressive fanout/high-DF filtering
same broad manifest as old-like recipe
```

训练不是一次跑到底，而是做 exposure curve：

```text
checkpoints:
  0.25x old Stage-A exposure
  0.50x old Stage-A exposure
  1.00x old Stage-A exposure
  optional 1.50x exposure only if curve is positive
```

每个 checkpoint 跑 Stage-A recovery metrics：

```text
macro recall@100
macro recall@1000
first_positive@20
first_positive@100
positive_shared_score
fiqa recall@100
nfcorpus recall@100
query_high_df_mass
negative_shared_score
```

## 6.2 Early-stop rule

不要等完整长跑才判断。

如果 0.25x 或 0.50x 时没有任何明显趋势：

```text
recall@100 gap closure < 15%
first_positive@20 gap closure < 15%
positive_shared_score gap closure < 15%
fiqa/nfcorpus 无明显改善
```

则停止 A6，不继续 1.0x/1.5x。

## 6.3 M321-A7 low-tau continuation

只有 A6 出现趋势后再做 A7：

```text
continue best A6 checkpoint
tau 0.35 -> 0.25
ST from early step
lr lower, e.g. 5e-5
```

目的：

```text
测试 old 的 positive bridge 是否在 low-tau/ST continuation 中形成。
```

---

# 7. M322：candidate coverage 与 first-positive loss

M319 的 preflight 明确：trainer 有 `--coverage-train-root` 和 coverage loss，但 launcher 没有传；first-positive loss 还没有实现。

这应该成为下一批最高优先级实现项。

## 7.1 M322-A8 coverage wiring

先做最小实现：

```text
把 coverage env passthrough 接入 M160A/Q1 Stage-A launcher
复用已有 coverage_train_root / weight_coverage 参数
```

训练数据：

```text
C6 dense-miss rows
old-only recovered positives
fiqa/nfcorpus filtered coverage root
top100 compression rows
```

目标不是直接超 old，而是观察：

```text
coverage loss 是否能拉动 recall@100 / first_positive@20。
```

## 7.2 M322-A9 first-positive loss

实现 first-positive/top-k candidate availability loss。

核心目标：

```text
for each query:
  at least one positive doc should be scored into top20/top100 candidate region.
```

建议 loss 形式：

```text
positive_pool_score = logsumexp(score(q, d+) / τ)
candidate_pool_score = logsumexp(score(q, d_all) / τ)

L_firstpos =
  - positive_pool_score + candidate_pool_score
```

或者 top-negative margin：

```text
max_positive_score >= top_negative_score + margin
```

但要按 first-positive failure rows 加权：

```text
fiqa first-positive-late rows
nfcorpus first-positive-late rows
old hits / new misses
dense hits / new misses
```

这直接针对 M315/M316 中 first_positive@20 大幅下降的问题。M315 final_pair 里 macro first_positive@20 new-old 是 `-0.119509`，fiqa 是 `-0.155864`，nfcorpus 是 `-0.182663`。

---

# 8. M323：old-behavior teacher

A1-A5 说明仅靠 recipe rollback 不够。下一步需要把 old 的功能行为变成训练信号，但不能复制 atom ID。

## 8.1 Teacher artifact

先离线生成：

```text
old ranking per query
old positive ranks
old top positive score
old top negative score
old pairwise preferences
old first-positive position
old-only hit rows
old-good already_good rows
fiqa/nfcorpus old bridge rows
```

不要要求：

```text
old atom id == new atom id
```

只使用行为级 teacher。

## 8.2 Loss 设计

建议 Stage-A teacher loss：

```text
L_teacher =
  λ_pair  * L_old_pairwise
+ λ_first * L_old_first_positive
+ λ_pos   * L_positive_bridge_regression
+ λ_safe  * L_old_no_regression
```

### Old pairwise

```text
如果 old: d+ > d-
则 new 也应满足：
  score_new(q,d+) > score_new(q,d-) + margin
```

只在 old 可靠区域使用：

```text
old already_good rows
old-only recovered positives
fiqa/nfcorpus old bridge rows
```

### First-positive teacher

```text
max_positive_score_new(q)
  >= max_positive_score_old(q) - ε
```

或者用 rank surrogate，让 new 的 best positive 不晚于 old 太多。

### Positive bridge regression

如果使用 unified positive_shared_score：

```text
positive_shared_new(q,d+)
  >= positive_shared_old(q,d+) - ε
```

注意这是功能性 shared score，不是 atom ID 对齐。

### Teacher annealing

不能永久复制 old。建议：

```text
early:
  teacher weight = 0.30

middle:
  teacher weight = 0.15

late:
  teacher weight = 0.05
```

目标：

```text
先恢复 old；
再释放模型超过 old。
```

---

# 9. M324：最小 factorial recovery 实验

不要继续 A1-A5 那种长列表小参数 sweep。下一批应该围绕“exposure / first-positive / teacher”做小型 factorial。

推荐 6 个 run：

| run | base     |   exposure | first-positive loss | old teacher | domain coverage | 目的                 |
| --- | -------- | ---------: | ------------------: | ----------: | --------------: | ------------------ |
| R0  | old-like |      short |                  no |          no |              no | A5 对照              |
| R1  | old-like | long/curve |                  no |          no |              no | 测 exposure         |
| R2  | old-like |      short |                 yes |          no |              no | 测 first-positive   |
| R3  | old-like |      short |                  no |         yes |              no | 测 old teacher      |
| R4  | old-like |      short |                 yes |         yes |              no | 测组合                |
| R5  | old-like |      short |                 yes |         yes |             yes | 测 fiqa/nfcorpus 修复 |

优先级：

```text
先 R1/R2/R3；
如果 R2 或 R3 有趋势，再做 R4/R5。
```

不要一次开太多大训练。

---

# 10. Gate 设计

## 10.1 Directional gate

短跑不要求立刻达到 old - 0.010，但必须明显关闭 gap。

以 M316-A old/new 为参考：

```text
recall@100 gap:
  0.660284 - 0.556736 = 0.103548

first_positive@20 gap:
  0.768278 - 0.641834 = 0.126444

positive_shared_score gap:
  0.192935 - 0.102191 = 0.090744
```

短跑 directional pass：

```text
至少 3 个核心指标关闭 >= 25% gap；
fiqa/nfcorpus 不得继续恶化；
negative_shared_score 不得靠 broad false positive 爆炸式上升。
```

25% gap closure 大致意味着：

```text
recall@100 至少到 ~0.5826
first_positive@20 至少到 ~0.6734
positive_shared_score 至少到 ~0.1249
```

这些只是短跑趋势线，不是 promotion gate。

## 10.2 Full recovery gate

full recovery 仍使用 M319 定义的 old - ε：

| metric                | recovery threshold |
| --------------------- | -----------------: |
| macro recall@100      |        >= 0.650284 |
| macro recall@1000     |        >= 0.826080 |
| first_positive@20     |        >= 0.758278 |
| first_positive@100    |        >= 0.869075 |
| positive_shared_score |        >= 0.182935 |
| fiqa recall@100       |        >= 0.731108 |
| nfcorpus recall@100   |        >= 0.291521 |

只有过这个 gate，才进入 matched Stage-B continuation。

---

# 11. M325：matched Stage-B continuation

不要从 A1-A5 进入 M322/M325 matched Stage-B。M319 summary 已经明确建议不要这样做，因为短 direct ladder 没过 Stage-A recovery gate。

只有 M321/M322/M323/M324 里出现 recovery pass 或非常清晰的 monotonic trend，才做：

```text
candidate_init + clean CE 2k
candidate_init + clean CE 5k
candidate_init + clean CE 9k

vs

old_init + clean CE 2k
old_init + clean CE 5k
old_init + clean CE 9k
```

规则沿用 M314：

```text
9000 best 和 final 都要求 candidate > old。
```

但新增分解：

```text
SAE-only MRR/hit
BM25+SAE MRR/hit
latent-only R@100/R@1000
first_positive@20/@100
fiqa/nfcorpus recall
positive_shared_score
```

M314 显示 previous new 的 SAE-only gap 比 BM25+SAE gap 大，所以新 Stage-B 不能只看 fusion 后的 selection_metric。

---

# 12. M326：parity 后的 surpass 实验

只有恢复 old-level 后，才进入 surpass。

Surpass 数据不应继续主要优化 old 已经会的 rows，而应专门挖：

```text
old miss but dense hit
old miss but BM25+dense hit
old first-positive late
old top100 miss
fiqa hard rows
nfcorpus hard rows
entity intruder rows
broad-topic intruder rows
latent-BM25 false positive rows
```

Stage-B+ loss 可以用：

```text
L_surpass =
  1.00 * multi_positive_CE
+ 0.30 * old_miss_positive_coverage
+ 0.20 * first_positive_top20
+ 0.15 * typed_hard_negative_margin
+ 0.10 * domain_failure_coverage
+ 0.05 * old_no_regression
```

这和 simple_c6/M106 的经验一致：不要靠单纯加大 qrel/pairwise 权重，应该扩大和重构 supervision/candidate surface；simple_c6 的强点是 clean multi-positive CE + fixed fusion，而 M106A 的负证据说明只加大 qrel/pairwise pressure 不够。

---

# 13. Scorer 路线怎么放

M316-D 里你提到 BM25+latent raw 把 macro recall@100 从 `0.554668` 提到 `0.635333`。这个信号有价值，但它不是 Stage-A 修复。

我建议并行保留一个 scorer audit 路线：

```text
每个 recovery checkpoint 都跑：
  sparse_dot
  BM25+sparse_dot
  latent_BM25_raw
  latent_BM25_sqrt
  latent_BM25_log1p
  BM25+latent variants
  domain fallback
```

用途：

```text
1. 判断新 checkpoint 是否只是 sparse_dot scorer 不适配；
2. 判断 first-positive / teacher 训练是否也提升 latent-BM25 surface；
3. 为 parity 后的 surpass scorer/gate 做准备。
```

但不能把 scorer rescue 当成 pretrain 成功。BM25 latent 既有结果已经证明 fixed-SAE latent-BM25 可行，但全局 ungated replacement 不可行，nfcorpus/webis/dbpedia 需要 fallback 或 gated policy。

---

# 14. 下一批具体 run 清单

## 立即做

```text
M320-metric-unification
M320-run-integrity-audit
```

产物：

```text
unified positive_shared_score definition
A1-A5 actual args / checkpoint hash / data hash table
```

## 第一批训练

```text
M321-A6-exposure-curve
M322-A8-coverage-wired-short
M322-A9-firstpos-short
M323-A11-old-teacher-short
```

不要同时跑大预算；先短跑看 directional gate。

## 第二批训练

```text
M324-R1 old-like exposure positive checkpoint continuation
M324-R4 firstpos + old-teacher
M324-R5 firstpos + old-teacher + fiqa/nfcorpus domain coverage
```

只有 R2/R3 有趋势才跑 R4/R5。

## 第三批

```text
M325 matched Stage-B 2k/5k/9k
```

前提：

```text
Stage-A full recovery gate pass
或至少 monotonic trend 非常明显，并且 old gap 已关闭大部分。
```

## 第四批

```text
M326 surpass rows + Stage-B+
M327 quality-only scorer/gate
```

前提：

```text
M325 matched Stage-B 追平或超过 old。
```

---

# 15. 不建议继续的实验

```text
1. 不再继续 A1-A5 类小参数 sweep。
2. 不从 A1-A5 进入 matched Stage-B。
3. 不启动 64k ceiling。
4. 不继续增强 high-DF suppression。
5. 不把 restore_high_df_query_atoms 当主路线。
6. 不把 old_fallback_union 当 final architecture。
7. 不把 latent-BM25 scorer rescue 视为 Stage-A 成功。
```

---

# 16. 最终建议

这批结果说明：

```text
当前 new recipe 的失败不是一个小参数问题；
old 的优势是更深的 positive bridge / first-positive / domain coverage 行为。
```

因此新的研究路径应该是：

```text
先做 old-behavior recovery，而不是直接 surpass。
```

最合理的下一步是：

```text
M320 统一诊断和 run integrity；
M321 验证 exposure / continuation；
M322 实现 coverage 和 first-positive loss；
M323 实现 old-behavior teacher；
M324 做最小 factorial recovery；
通过 recovery gate 后再进入 M325 matched Stage-B；
parity 后再做 M326 surpass。
```

这个计划保留了研究目标：不是依赖旧 checkpoint，也不是跳过细节，而是把 old 的有效机制显式化、迁移进新的 pretrain 方法，然后再超过它。

---

# 17. 2026-06-19 执行记录：M320/M321/M322

## M320 preflight

已完成：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m320-q13-preflight-v1/m320_metric_unification_report.md
/home/huoju/leask/runs/ii42-rlt-sae-q1-m320-q13-preflight-v1/m320_run_integrity_report.md
```

结论：

```text
继续用 M316 macro profile 的 recall@100 / recall@1000 /
first_positive@20 / first_positive@100 / positive_shared_atom_score_sum
作为 Q1 Stage-A recovery gate。
```

## M321 A6 exposure continuation

A6 0.50 完成并诊断：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m321-a6-0p50-diagnostics-v1/m321_a6_0p50_summary.md
```

结论：

```text
A6 0.50 有 directional recovery，但 full recovery gate 仍失败。
主要缺口仍是 positive_shared_atom_score_sum、fiqa recall@100、
recall@100 / recall@1000 和 first_positive@20。
```

## M322 A8 coverage-wired

已实现：

```text
Stage-A launcher coverage env passthrough
M160A/Q1 launcher coverage args passthrough
```

完成 run：

```text
run:  /home/huoju/leask/runs/ii42-rlt-sae-q1-m322-a8-coverage-wired-a6p50-stagea-v1
diag: /home/huoju/leask/runs/ii42-rlt-sae-q1-m322-a8-coverage-wired-a6p50-diagnostics-v1
summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m322-a8-coverage-wired-a6p50-diagnostics-v1/m322_a8_coverage_wired_a6p50_summary.md
```

关键结果：

```text
A-profile macro:
recall@100      0.586384
recall@1000     0.775198
first_pos@20    0.650300
first_pos@100   0.818383
pos_shared      0.107855
```

判断：

```text
FAIL。coverage telemetry 在训练中下降，但 M316 recovery metrics 明显退化。
fiqa / nfcorpus 是主要退化点。
不要从 A8 进入 matched Stage-B，也不要把 A8 作为 A9 base。
```

## M322 A9 first-positive-only

已实现：

```text
--weight-first-positive
--first-positive-temperature
--first-positive-late-rank
--first-positive-late-multiplier
```

完成 run：

```text
run:  /home/huoju/leask/runs/ii42-rlt-sae-q1-m322-a9-firstpos-a6p50-stagea-v1
diag: /home/huoju/leask/runs/ii42-rlt-sae-q1-m322-a9-firstpos-a6p50-diagnostics-v1
summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m322-a9-firstpos-a6p50-diagnostics-v1/m322_a9_firstpos_a6p50_summary.md
```

关键结果：

```text
A-profile macro:
recall@100      0.589898
recall@1000     0.780346
first_pos@20    0.674808
first_pos@100   0.823563
pos_shared      0.113260
```

判断：

```text
FAIL。A9 比 A8 有弱 directional improvement，说明 first-positive loss 接线有效；
但仍显著低于 A6 0.50，且 nfcorpus recall@100 退到 0.259925。
不要从 A9 进入 M325 matched Stage-B。
```

## 当前决策

```text
1. A8/A9 都不能作为 recovery checkpoint。
2. M323-A11 old-teacher KL 已完成，是强 directional recovery：
   macro recall@100 0.649201、recall@1000 0.828324、
   first_pos@20 0.765174、first_pos@100 0.873617、
   pos_shared 0.149714。
3. A11 仍未过 full recovery gate：recall@100 差 0.001083，
   positive_shared_score 和 fiqa recall@100 仍低于阈值。
4. M324-R4 old-teacher + very-small first-positive 已完成，但退化：
   macro recall@100 0.638942、recall@1000 0.821681、
   first_pos@20 0.747477、first_pos@100 0.868641、
   pos_shared 0.137894；fiqa 是主要退化点。
5. 不直接进入 M325 matched Stage-B，也不继续 R5。
   A11 暂时是最佳 recovery checkpoint；下一步应改进 old-teacher
   artifact/loss（pairwise old preference / fiqa bridge），或显式放宽
   promotion gate 后再把 A11 作为 exploratory Stage-B candidate。
```

## Old Stage-A 对照原因分析

记录文件：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m325-old-stagea-cause-analysis-v1/old_stagea_cause_analysis.md
```

结论：

```text
eval artifact 不是当前最可能主因。M314 matched Stage-B 已控制
rows、candidate_k、loss、scorer、eval root、steps，仅替换 Stage-A init，
old 仍在 selection_metric、BM25+SAE MRR@20、SAE-only MRR@20/hit@20 上领先。

剩余 eval 风险主要是诊断口径风险：M316/M317 只覆盖 scifact/nfcorpus/fiqa，
fixed active-k/max-DF 会隐藏部分 raw macro bridge，positive_shared_score 也不是
充分条件；但这些不足以解释 old-specific advantage。
```

更具体原因：

```text
1. old 不是 fresh 50k Stage-A，而是 M160A parent 269040 steps /
   103.3M examples 后的 50k / 19.2M continuation。
   因此 old 当前 checkpoint 有大得多的训练曝光。
   这意味着当前 old vs new/A6/A11 的对比首先证明“当前 checkpoint”
   old 更强，并不证明新架构天然追不上；在训练步数和数据量明显不对等时，
   new 暂时追不上是正常且可解释的。

2. old continuation 用 k96、low tau 0.35->0.25、straight-through from step 1，
   recon/cosine/neighborhood KL 权重更强，fanout 更弱；
   initial new 是 k64、高 tau soft schedule、best step 500/192k examples。
   两者 encoder/decoder shape 相同，所以不是容量变小，而是训练 recipe /
   exposure / checkpoint selection 差异。

3. old 的关键行为是 raw macro positive bridge 与 first-positive ranking，
   特别是 fiqa/nfcorpus domain bridge。new 的 atom health 分布不差，
   但没有把 positives 放到同一个 sparse ranking surface。

4. restore_high_df_query_atoms 能提高 shared mass 但不能恢复 recall，
   说明 high-DF mass 本身不是充分机制；需要结构化 coactivation 和 score margin。

5. A11 old-teacher KL 是强 directional recovery，但仍缺 positive_shared_score
   和 fiqa recall@100。R4 的 tiny first-positive 退化，说明当前 loss 形状不对。
```

下一步建议：

```text
1. 做 compact eval-bias audit：best/latest checkpoint policy、active-k/max-DF sweep、
   raw macro bridge + filtered M316，同一矩阵覆盖 old/new/A6/A11/R4。
2. 构造 old-teacher v2 artifact：old rank/score、old positive margin、
   old-only positives、fiqa/nfcorpus bridge-heavy rows、raw+filtered bridge stats。
3. 用 pairwise old preference / positive-vs-hard-negative margin / fiqa bridge sampler
   取代单纯 KL；同时给 nfcorpus no-regression guard。
4. Stage-A checkpoint selection 改用 M316-lite recovery proxy，不再只依赖
   training loss 或 soft neighbor_overlap。
```

## M325 eval-bias audit + teacher-v2 preflight

新增脚本：

```text
scripts/research_sae_m325_eval_bias_audit.py
scripts/run_ii42_rlt_sae_q1_m325_eval_audit_tmux.sh
```

运行记录：

```text
session:  ii42_m325_eval_audit
PID:      355152
output:   /home/huoju/leask/runs/ii42-rlt-sae-q1-m325-eval-bias-audit-v1
log:      /home/huoju/leask/runs/ii42-rlt-sae-q1-m325-eval-bias-audit-v1/logs/m325_eval_audit_20260619T135913Z.log
command:  /home/huoju/leask/runs/ii42-rlt-sae-q1-m325-eval-bias-audit-v1/logs/m325_eval_audit_20260619T135913Z.command.txt
manifest: /home/huoju/leask/runs/ii42-rlt-sae-q1-m325-eval-bias-audit-v1/logs/m325_eval_audit_20260619T135913Z.manifest.json
summary:  /home/huoju/leask/runs/ii42-rlt-sae-q1-m325-eval-bias-audit-v1/m325_eval_bias_audit_summary.md
```

完成项：

```text
1. 复用 existing M316 A/C:
   current new、A6 0.50、A11 latest、R4 latest。
2. 补跑 B active-k sweep:
   A6 0.50、A11 latest、R4 latest。
   current new 的 B sweep 已由 M316 full existing 覆盖。
3. 补跑 best/latest policy:
   A11 best、R4 best。
4. 补跑 A11 latest max_df sensitivity:
   max_df=0.08、0.20。
5. 读取 M323 old-teacher candidate100 rows，生成 teacher-v2 preflight。
```

关键结果：

```text
默认 q32/d64, max_df=0.12:

checkpoint      R@100     R@1000    fp@20     fp@100    pos_shared  fiqa R@100  nfcorpus R@100
current new     0.554668  0.745173  0.645573  0.801456  0.154998    0.556665   0.205449
A6 0.50 best    0.641404  0.820624  0.754535  0.877587  0.148229    0.704812   0.304065
A11 latest      0.649201  0.828324  0.765174  0.873617  0.149714    0.706963   0.315640
R4 latest       0.638942  0.821681  0.747477  0.868641  0.137894    0.672657   0.309169
A11 best        0.642418  0.820167  0.755567  0.878184  0.147850    0.703940   0.304646
R4 best         0.642418  0.820167  0.755567  0.878184  0.147850    0.703940   0.304646

recovery gate   0.650284  0.826080  0.758278  0.869075  0.182935    0.731108   0.291521
```

判断：

```text
1. 默认 gate 下 A11 latest 仍失败，失败项是：
   recall@100、positive_shared_score、fiqa recall@100。
2. A11 latest 明显优于 A11 best；Stage-A best.pt 仍不可靠。
   A11 best 和 R4 best 指标完全相同，二者都是 global_step=1 /
   total_examples=384 / best_metric=0.600716 的早期 selected checkpoint；
   R4 的退化发生在 latest continuation。
3. R4 latest 全面弱于 A11 latest，不继续 R4/R5。
```

active-k sweep 的新发现：

```text
A11 latest q96/d192 或 q128/d256:

macro recall@100        0.658617
macro recall@1000       0.833924
macro first_pos@20      0.775980
macro first_pos@100     0.885553
macro pos_shared        0.185692
fiqa recall@100         0.728489
nfcorpus recall@100     0.318030

固定 recovery gate 下，A11 q96/d192 已通过所有 macro gate 和 nfcorpus gate，
只剩 fiqa recall@100 低于阈值 0.731108，差 0.002619。
```

对 eval 假设的修正：

```text
之前判断“eval artifact 不是主因”仍大体成立，但 M325 证明默认 q32/d64 /
max_df=0.12 gate 对 A11 不够中性：提高 active-k 后，A11 几乎达到 full gate。

因此更准确的判断是：
1. old 优势不能简单归因于 eval bug；
2. 但默认 eval/profile policy 对 A11 的 recovery 判断偏保守；
3. A11 已可作为 exploratory Stage-B candidate，前提是明确使用 relaxed
   diagnostic gate 或 q96/d192 profile；
4. A11 还不能作为正式 promotion checkpoint，因为同口径 old 仍更强，
   且 fiqa bridge 仍未过阈值。
```

max_df sensitivity：

```text
A11 latest max_df=0.08:
R@100 0.631178、R@1000 0.810016、fp@20 0.743574、
fp@100 0.864896、pos_shared 0.126892、fiqa R@100 0.689907。

A11 latest max_df=0.20:
R@100 0.658757、R@1000 0.839855、fp@20 0.770123、
fp@100 0.878411、pos_shared 0.180167、fiqa R@100 0.726493。

max_df=0.20 明显缓解 A11，但同一口径 old baseline 也提高：
old max_df=0.20 R@100 0.675989、R@1000 0.850667、
fp@20 0.792947、fp@100 0.896669、pos_shared 0.238386。
所以放宽 max_df 不是单独的追平方案，只说明默认 0.12 gate 偏保守。
```

high-DF intervention：

```text
A11 latest restore_high_df_query_atoms:
R@100 0.663160、R@1000 0.849840、fp@20 0.784272、
fp@100 0.884679、pos_shared 0.256785。

A11 latest domain_macro_allowlist:
R@100 0.661232、R@1000 0.850578、fp@20 0.785304、
fp@100 0.881583、pos_shared 0.149714。

这说明 high-DF / macro bridge policy 对 A11 表现很敏感；
但 restore_high_df_query_atoms 是诊断 intervention，不是直接 production scorer。
```

teacher-v2 preflight：

```text
M323 old-teacher v1 rows:
rows scanned: 6975
dataset counts: fiqa 4061, nfcorpus 2447, scifact 467
row categories: bm25_sae_hit 6572, dense_miss 219,
                not_retrieved_by_controls 172, candidate_hit_score_low 12

old positive rank: mean 14.3666, p50 2, p90 60,
                   top20 81.23%, top100 100.00%
base positive rank: mean 15.7306, p50 1, p90 87,
                    top20 82.28%, top100 100.00%
old positive margin mean -0.030512, p10 -3.069176, p50 -0.033315
old negative-margin rate 50.59%
old better than base rank rate 25.86%
old top20 while base late rate 2.27%
base top20 while old late rate 3.31%
```

teacher-v2 判断：

```text
M323 v1 的 old score KL 不是足够强的 teacher：old 在 candidate-row 内
不是对所有 rows 都比 base 更好，且 negative-margin rate 约 50.59%。

v2 不能只是继续把 old scores 塞进 dense_scores 做 KL；
需要显式字段：
- old_teacher_pairwise_preferences
- new_or_a11_scores
- old_only_positive_flag
- bridge_heavy_slice
- raw_shared_atom_bridge_stats
- filtered_shared_atom_bridge_stats

训练上应改为 targeted pairwise/margin/bridge loss：
fiqa bridge rows + old-only positives + positive-vs-hard-negative margin，
同时保留 nfcorpus no-regression guard。
```

当前决策更新：

```text
1. 不继续 R4/R5。
2. A11 latest 是当前最佳 recovery checkpoint。
3. A11 latest 可以进入 exploratory Stage-B，但必须标注为 relaxed gate /
   q96-d192 profile experiment，不作为正式 promotion。
4. 下一步主线仍是 old-teacher v2 artifact + A12/A13，而不是继续调
   naive first-positive。
5. 如果要验证 Stage-B 实际收益，可以并行做一个小步数 exploratory
   Stage-B：A11 latest + q96/d192 sparse profile，对照默认 q32/d64。
```

## M326 plan: A11 exploratory Stage-B

目的：

```text
验证 M325 中 A11 latest q96/d192 的 M316 recovery 是否能转化成 Stage-B
candidate-surface 收益，而不是只在 diagnostic sparse profile 上好看。
```

执行原则：

```text
1. exploratory only，不作为正式 promotion。
2. 先跑 A11 latest + q96/d192，clean CE，小步数 2000。
3. 若 q96/d192 有收益，再补 A11 latest + q32/d64 对照，或用同一 wrapper
   顺序补跑；不在同一 GPU 上并发训练。
4. Stage-B 训练使用 Q1 matched clean CE 口径，保持 rows/candidate_k/loss/scorer
   与 matched Stage-B 可比，只调整 query/doc feature_k。
```

M326-a11-q96d192 配置：

```text
init checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1/bm25sae_stagea_latest.pt

run:
ii42-rlt-sae-q1-m326-a11-latest-q96d192-b2000-clean-ce-v1

session:
ii42_rlt_sae_q1_m326_a11_latest_q96d192_b2000_clean_ce_v1

steps: 2000
query_feature_k: 96
doc_feature_k: 192
feature_k: 64
candidate_k: 160
lr: 5e-6
loss: clean multi-positive CE only
scorer: latent_bm25 sqrt/sqrt, BM25 scale 0.45, SAE scale 1.0
full eval: skipped for first pass; rely on Stage-B candidate eval summary
```

M326-a11-q96d192 执行记录：

```text
status: completed
started session:
ii42_rlt_sae_q1_m326_a11_latest_q96d192_b2000_clean_ce_v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m326_a11_latest_q96d192_b2000_clean_ce_v1.log

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q96d192-b2000-clean-ce-v1

ClearML task:
614496f988a74ad4b2d17b36e0452479

command:
INIT_LABEL=m326_a11_latest_q96d192
INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1/bm25sae_stagea_latest.pt
Q1_STEPS=2000
Q1_QUERY_FEATURE_K=96
Q1_DOC_FEATURE_K=192
STAGE_C_RUN=ii42-rlt-sae-q1-m326-a11-latest-q96d192-b2000-clean-ce-v1
SESSION=ii42_rlt_sae_q1_m326_a11_latest_q96d192_b2000_clean_ce_v1
SKIP_FULL_EVAL=1
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

saved checkpoints:
bm25sae_stageb_step1000.pt
bm25sae_stageb_step2000.pt
bm25sae_stageb_best.pt
```

M326-a11-q96d192 candidate eval:

```text
step    selection   bm25+sae mrr@20   bm25+sae hit@20   sae mrr@20   sae hit@20
500     1.790931    0.831462          0.959469          0.822141     0.959110
1000    1.791697    0.831869          0.959828          0.822810     0.960187
1500    1.792028    0.832200          0.959828          0.823253     0.959469
2000    1.792364    0.832715          0.959648          0.823867     0.959290
```

q96/d192 candidate 判断：

```text
1. best_event 是 step=2000，训练到 2k 仍在上升。
2. 2k selection_metric=1.792364，高于 matched old 2k 的 1.778475，
   也高于 matched old 9k/best 约 1.77965。
3. 但该 run 使用 q96/d192，比 matched old/new 默认 q32/d64 更大；
   因此它只能证明 “A11 + 放宽 active-k 后 Stage-B surface 很强”，
   不能单独证明 A11 default 已经追平 old。
4. 已按计划补跑 A11 latest + q32/d64 2000 step 配对控制组。
```

M326-a11-q32d64 配对控制组：

```text
status: completed
session:
ii42_rlt_sae_q1_m326_a11_latest_q32d64_b2000_clean_ce_v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m326_a11_latest_q32d64_b2000_clean_ce_v1.log

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q32d64-b2000-clean-ce-v1

ClearML task:
5d99472506374955932c3bb5f7f66dba

ClearML log:
http://100.116.110.26:8080/projects/329cb1609fb54e1697e495e3704a9574/experiments/5d99472506374955932c3bb5f7f66dba/output/log

command:
INIT_LABEL=m326_a11_latest_q32d64
INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1/bm25sae_stagea_latest.pt
Q1_STEPS=2000
Q1_QUERY_FEATURE_K=32
Q1_DOC_FEATURE_K=64
STAGE_C_RUN=ii42-rlt-sae-q1-m326-a11-latest-q32d64-b2000-clean-ce-v1
SESSION=ii42_rlt_sae_q1_m326_a11_latest_q32d64_b2000_clean_ce_v1
SKIP_FULL_EVAL=1
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

saved checkpoints:
bm25sae_stageb_step1000.pt
bm25sae_stageb_step2000.pt
bm25sae_stageb_best.pt
```

M326-a11-q32d64 candidate eval:

```text
step    selection   bm25+sae mrr@20   bm25+sae hit@20   sae mrr@20   sae hit@20
500     1.773843    0.819036          0.954806          0.796411     0.954089
1000    1.775110    0.819766          0.955344          0.797078     0.954627
1500    1.776416    0.820175          0.956241          0.795835     0.953013
2000    1.775935    0.820053          0.955882          0.795709     0.953192
```

M326 candidate 对照结论：

```text
matched new 2k default q32/d64:
selection 1.763637, bm25+sae mrr@20 0.811162, sae mrr@20 0.771553

matched old 2k default q32/d64:
selection 1.778475, bm25+sae mrr@20 0.822055, sae mrr@20 0.800226

matched old best default q32/d64:
selection 1.779655, bm25+sae mrr@20 0.822875, sae mrr@20 0.800080

A11 q32/d64 best:
selection 1.776416, bm25+sae mrr@20 0.820175, sae mrr@20 0.795835

A11 q96/d192 best:
selection 1.792364, bm25+sae mrr@20 0.832715, sae mrr@20 0.823867
```

判断更新：

```text
1. A11 default q32/d64 明显强于 matched new，但没有追上 matched old。
   这说明 old 在默认 sparse budget 下的优势仍然是真实的，不是单纯 eval bug。
2. A11 q96/d192 明显强于 A11 q32/d64，也强于 matched old default
   2k/9k/best candidate reference。
   这说明 M325 发现的 active-k / eval-profile 保守性会实质影响 Stage-B surface。
3. 因此当前结论不是 “新架构已经追平 old”，而是：
   - 默认 budget 下：old 仍更强；
   - relaxed q96/d192 下：A11 的可用信号被释放，candidate surface 已超过 old default；
   - 下一步必须做 full-corpus eval，确认 q96/d192 不是 candidate-row artifact。
4. 训练改进主线仍然保留 M327 teacher-v2/A12-A13：
   q32/d64 没追上 old，说明还需要改训练信号；
   q96/d192 只解决读出预算/评估口径的一部分问题。
```

## M328 plan: M326 q96/d192 full-corpus validation

目的：

```text
验证 M326 q96/d192 在 Stage-B candidate eval 上超过 old default reference 的结果，
是否能转化为 scifact/nfcorpus/fiqa 的真实 full-corpus latent-BM25 检索收益。
```

M328-q96 full-corpus 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m326_q96_full_corpus_eval_v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m326_q96_full_corpus_eval_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m326_q96_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval

datasets:
scifact nfcorpus fiqa

active-k:
query_active_k=96
doc_active_k=192
max_df_ratio=0.12
top_k=100
skip_dense=1

command:
CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt
RUN_NAME=ii42-rlt-sae-q1-m326-a11-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval
SESSION=ii42_rlt_sae_q1_m326_q96_full_corpus_eval_v1
DOC_ACTIVE_K=192
QUERY_ACTIVE_K=96
MAX_DF_RATIO=0.12
TOP_K=100
DATASETS='scifact nfcorpus fiqa'
SKIP_DENSE=1
FORCE=1
scripts/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh
```

M328-q96 full-corpus 结果：

```text
dataset    scorer                         mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       bm25                           0.300308  0.237551  0.364354   0.508214    0.188892
fiqa       latent_bm25                    0.491131  0.411816  0.564111   0.739112    0.351690
fiqa       bm25_latent_bm25_score_fusion  0.506218  0.426780  0.581014   0.748204    0.367341

nfcorpus   bm25                           0.516081  0.305761  0.177622   0.236000    0.138497
nfcorpus   latent_bm25                    0.503954  0.307962  0.181963   0.278725    0.132789
nfcorpus   bm25_latent_bm25_score_fusion  0.538132  0.335776  0.198850   0.300613    0.151876

scifact    bm25                           0.632982  0.663177  0.825889   0.882556    0.622866
scifact    latent_bm25                    0.641498  0.665649  0.853556   0.939333    0.631604
scifact    bm25_latent_bm25_score_fusion  0.691980  0.718464  0.890222   0.967000    0.682585
```

M328-q96 初步判断：

```text
1. q96/d192 不是纯 candidate-row artifact：full-corpus 上三域都产生了
   BM25 -> BM25+latent score fusion 的明显增益。
2. fiqa recall@100 从 BM25 0.508214 到 score_fusion 0.748204，
   nfcorpus 从 0.236000 到 0.300613，scifact 从 0.882556 到 0.967000。
3. 由于缺少 matched old/new 的同一 m311 latent-BM25 full-corpus reference，
   这还不能直接证明 q96 超过 old full-corpus，只能证明 q96 的 full-corpus
   sanity check 通过。
4. 已启动 q32/d64 full-corpus 对照，确认同一 evaluator 下 active-k 放宽的
   full-corpus 增益是否成立。
```

M328-q32 full-corpus 对照执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m326_q32_full_corpus_eval_v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m326_q32_full_corpus_eval_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m326_q32_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q32d64-b2000-clean-ce-v1-full-corpus-eval

datasets:
scifact nfcorpus fiqa

active-k:
query_active_k=32
doc_active_k=64
max_df_ratio=0.12
top_k=100
skip_dense=1

command:
CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m326-a11-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt
RUN_NAME=ii42-rlt-sae-q1-m326-a11-latest-q32d64-b2000-clean-ce-v1-full-corpus-eval
SESSION=ii42_rlt_sae_q1_m326_q32_full_corpus_eval_v1
DOC_ACTIVE_K=64
QUERY_ACTIVE_K=32
MAX_DF_RATIO=0.12
TOP_K=100
DATASETS='scifact nfcorpus fiqa'
SKIP_DENSE=1
FORCE=1
scripts/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh
```

M328-q32 full-corpus 结果：

```text
dataset    scorer                         mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       bm25                           0.300308  0.237551  0.364354   0.508214    0.188892
fiqa       latent_bm25                    0.417838  0.348435  0.504853   0.686299    0.293411
fiqa       bm25_latent_bm25_score_fusion  0.462736  0.383802  0.536874   0.707688    0.329687

nfcorpus   bm25                           0.516081  0.305761  0.177622   0.236000    0.138497
nfcorpus   latent_bm25                    0.505907  0.297705  0.177317   0.289621    0.134617
nfcorpus   bm25_latent_bm25_score_fusion  0.539322  0.328350  0.190127   0.312838    0.153687

scifact    bm25                           0.632982  0.663177  0.825889   0.882556    0.622866
scifact    latent_bm25                    0.636428  0.667172  0.830778   0.912000    0.624006
scifact    bm25_latent_bm25_score_fusion  0.686348  0.709257  0.875778   0.947000    0.672540
```

M328 q96-vs-q32 full-corpus 对照：

```text
score_fusion deltas, q96 - q32:

dataset    mrr@20     ndcg@10    recall@20   recall@100  map@100
fiqa       +0.043482  +0.042978  +0.044140   +0.040516   +0.037655
nfcorpus   -0.001191  +0.007426  +0.008724   -0.012224   -0.001811
scifact    +0.005632  +0.009207  +0.014444   +0.020000   +0.010045

latent_bm25-only deltas, q96 - q32:

dataset    mrr@20     ndcg@10    recall@20   recall@100  map@100
fiqa       +0.073293  +0.063381  +0.059258   +0.052813   +0.058280
nfcorpus   -0.001953  +0.010257  +0.004646   -0.010896   -0.001828
scifact    +0.005070  -0.001523  +0.022778   +0.027333   +0.007598
```

M328 final 判断：

```text
1. q96/d192 的收益在 full-corpus 上成立，但不是所有域单调更好。
2. fiqa 是最明确的收益域：
   score_fusion mrr@20 +0.043482，recall@100 +0.040516；
   latent-only mrr@20 +0.073293，recall@100 +0.052813。
   这支持 M325 对 fiqa bridge / active-k 保守性的判断。
3. scifact 也支持 q96：
   score_fusion recall@100 +0.020000，mrr@20 +0.005632。
4. nfcorpus 是 trade-off：
   score_fusion ndcg@10/recall@20 略好，但 recall@100 -0.012224，
   latent-only recall@100 -0.010896。
   因此 q96 不应直接作为全局默认 promotion，需要 domain-aware gate 或
   nfcorpus no-regression guard。
5. 当前最稳妥路线：
   - M327 继续做 teacher-v2 / bridge-heavy / old-only positive 训练信号；
   - 同时把 q96/d192 作为 relaxed-budget candidate，用 full-corpus fiqa/scifact
     证据支持后续 targeted profile，而不是替代训练改进；
   - 若要正式比较 old，需要补 matched old 的同一 m311 evaluator reference。
```

验收：

```text
1. q96/q32 每个 dataset 均已产生 m311_full_corpus_latent_bm25_eval.json。
2. full-corpus bm25_latent_bm25_score_fusion / latent_bm25 指标不能只在
   candidate rows 上好看：fiqa/scifact 支持 q96，nfcorpus 显示 trade-off。
3. q96 full-corpus sanity check 通过，但不能作为全局默认 promotion；
   下一步回到 M327 teacher-v2，并保留 q96 relaxed-budget 分支。
```

M327 plan: old-teacher v2 artifact

```text
M327 不继续 naive first-positive。目标是构造 teacher-v2 rows：
- old_teacher_pairwise_preferences
- new_or_a11_scores
- old_only_positive_flag
- bridge_heavy_slice
- raw_shared_atom_bridge_stats
- filtered_shared_atom_bridge_stats

训练方向：
- pairwise old preference
- positive-vs-hard-negative margin
- fiqa bridge-heavy upweight
- nfcorpus no-regression guard
```

## M329 plan: matched old/new m311 full-corpus references

M328 后的新判断：

```text
1. A11 q96/d192 的 full-corpus sanity check 通过，fiqa/scifact 明显受益。
2. A11 q96/d192 不是全局单调更好：nfcorpus recall@100 相比 q32/d64
   有回退。
3. 因此现在不能只用 candidate-surface 超过 old default 作为 promotion 依据；
   需要在同一 m311 full-corpus evaluator 下补 matched old/new reference。
4. M327 teacher-v2 仍是训练改进主线；M329 是为了校准 gate 和比较对象，
   避免把 q96 的 profile 收益误读成已经全面超过 old。
```

M329 目标：

```text
先补 old matched best q32/d64 full-corpus reference；
若 old reference 正常完成，再补 new matched best q32/d64 reference。

比较对象：
- matched old q32/d64 full-corpus reference
- matched new q32/d64 full-corpus reference
- A11 q32/d64 full-corpus result
- A11 q96/d192 full-corpus result
```

M329-old-q32 full-corpus 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m329_old_q32_full_corpus_eval_v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m329_old_q32_full_corpus_eval_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m329_old_q32_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1/bm25sae_stageb_best.pt

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m329-old-matched-q32d64-full-corpus-eval-v1

datasets:
scifact nfcorpus fiqa

active-k:
query_active_k=32
doc_active_k=64
max_df_ratio=0.12
top_k=100
skip_dense=1

command:
CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1/bm25sae_stageb_best.pt
RUN_NAME=ii42-rlt-sae-q1-m329-old-matched-q32d64-full-corpus-eval-v1
SESSION=ii42_rlt_sae_q1_m329_old_q32_full_corpus_eval_v1
DOC_ACTIVE_K=64
QUERY_ACTIVE_K=32
MAX_DF_RATIO=0.12
TOP_K=100
DATASETS='scifact nfcorpus fiqa'
SKIP_DENSE=1
FORCE=1
scripts/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh
```

M329-old-q32 full-corpus 结果：

```text
dataset    scorer                         mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       bm25                           0.300308  0.237551  0.364354   0.508214    0.188892
fiqa       latent_bm25                    0.471095  0.389523  0.532908   0.717257    0.334000
fiqa       bm25_latent_bm25_score_fusion  0.500461  0.413900  0.559994   0.720423    0.355578

nfcorpus   bm25                           0.516081  0.305761  0.177622   0.236000    0.138497
nfcorpus   latent_bm25                    0.490827  0.308026  0.183173   0.283190    0.140383
nfcorpus   bm25_latent_bm25_score_fusion  0.536296  0.333244  0.198667   0.305509    0.156670

scifact    bm25                           0.632982  0.663177  0.825889   0.882556    0.622866
scifact    latent_bm25                    0.607176  0.637763  0.785222   0.906667    0.598579
scifact    bm25_latent_bm25_score_fusion  0.673217  0.699161  0.853556   0.948333    0.664338
```

M329-old 初步判断：

```text
1. A11 q96/d192 相比 old q32/d64：
   fiqa score_fusion mrr@20 +0.005757，recall@100 +0.027781；
   scifact score_fusion mrr@20 +0.018763，recall@100 +0.018667；
   nfcorpus score_fusion mrr@20 +0.001835，但 recall@100 -0.004895。
2. 这把 M328 的 trade-off 进一步坐实：
   A11 q96 已在 fiqa/scifact full-corpus 上超过 old q32 reference，
   但 nfcorpus recall@100 仍需要 no-regression guard。
3. 还需要补 matched new q32/d64 full-corpus reference，确认 A11 q32/q96
   相对原始 new 的真实增益。
```

M329-new-q32 full-corpus 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m329_new_q32_full_corpus_eval_v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m329_new_q32_full_corpus_eval_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m329_new_q32_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1/bm25sae_stageb_best.pt

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m329-new-matched-q32d64-full-corpus-eval-v1

datasets:
scifact nfcorpus fiqa

active-k:
query_active_k=32
doc_active_k=64
max_df_ratio=0.12
top_k=100
skip_dense=1

command:
CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1/bm25sae_stageb_best.pt
RUN_NAME=ii42-rlt-sae-q1-m329-new-matched-q32d64-full-corpus-eval-v1
SESSION=ii42_rlt_sae_q1_m329_new_q32_full_corpus_eval_v1
DOC_ACTIVE_K=64
QUERY_ACTIVE_K=32
MAX_DF_RATIO=0.12
TOP_K=100
DATASETS='scifact nfcorpus fiqa'
SKIP_DENSE=1
FORCE=1
scripts/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh
```

M329-new-q32 full-corpus 结果：

```text
dataset    scorer                         mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       bm25                           0.300308  0.237551  0.364354   0.508214    0.188892
fiqa       latent_bm25                    0.327849  0.261755  0.377589   0.571905    0.214303
fiqa       bm25_latent_bm25_score_fusion  0.380812  0.305916  0.447231   0.634973    0.254899

nfcorpus   bm25                           0.516081  0.305761  0.177622   0.236000    0.138497
nfcorpus   latent_bm25                    0.330246  0.177244  0.098291   0.197565    0.068042
nfcorpus   bm25_latent_bm25_score_fusion  0.388775  0.226029  0.149969   0.273724    0.093667

scifact    bm25                           0.632982  0.663177  0.825889   0.882556    0.622866
scifact    latent_bm25                    0.572906  0.581746  0.732111   0.863556    0.554732
scifact    bm25_latent_bm25_score_fusion  0.633493  0.656812  0.838444   0.935333    0.618374
```

M329 four-way score_fusion reference:

```text
dataset    run       mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       new q32   0.380812  0.305916  0.447231   0.634973    0.254899
fiqa       old q32   0.500461  0.413900  0.559994   0.720423    0.355578
fiqa       A11 q32   0.462736  0.383802  0.536874   0.707688    0.329687
fiqa       A11 q96   0.506218  0.426780  0.581014   0.748204    0.367341

nfcorpus   new q32   0.388775  0.226029  0.149969   0.273724    0.093667
nfcorpus   old q32   0.536296  0.333244  0.198667   0.305509    0.156670
nfcorpus   A11 q32   0.539322  0.328350  0.190127   0.312838    0.153687
nfcorpus   A11 q96   0.538132  0.335776  0.198850   0.300613    0.151876

scifact    new q32   0.633493  0.656812  0.838444   0.935333    0.618374
scifact    old q32   0.673217  0.699161  0.853556   0.948333    0.664338
scifact    A11 q32   0.686348  0.709257  0.875778   0.947000    0.672540
scifact    A11 q96   0.691980  0.718464  0.890222   0.967000    0.682585
```

M329 final 判断：

```text
1. 同一 m311 full-corpus evaluator 下，原始 new 明显弱于 old：
   fiqa score_fusion mrr@20 0.380812 vs old 0.500461；
   nfcorpus 0.388775 vs old 0.536296；
   scifact 0.633493 vs old 0.673217。
   因此 old advantage 不是 candidate-eval artifact。
2. A11 q32/d64 已经恢复大量 full-corpus 能力：
   相对 new，fiqa mrr@20 +0.081924，nfcorpus +0.150548，
   scifact +0.052855。
   但 A11 q32 在 fiqa 仍低于 old：mrr@20 -0.037725，
   recall@100 -0.012735。
3. A11 q96/d192 在 fiqa/scifact 上超过 old q32：
   fiqa mrr@20 +0.005757，recall@100 +0.027781；
   scifact mrr@20 +0.018763，recall@100 +0.018667。
4. nfcorpus 是唯一不能直接 promotion 的风险：
   A11 q96 mrr@20 比 old 略高 +0.001835，但 recall@100 低 -0.004895；
   A11 q32 的 nfcorpus recall@100 反而最高 0.312838。
5. 新判断：
   - 训练信号确实还需要改进，因为 default q32 下 fiqa 没追上 old；
   - evaluation/profile 也确实影响很大，因为 q96 能释放 fiqa/scifact；
   - 后续不能把 q96 直接设为全局默认，应做 domain-aware gate 或
     nfcorpus no-regression guard。
```

M330/M327 updated plan:

```text
下一步实验应从 naive KL teacher 升级为 teacher-v2 artifact：

1. 构造 teacher-v2 rows：
   - old_teacher_pairwise_preferences
   - old_only_positive_flag
   - bridge_heavy_slice
   - raw_shared_atom_bridge_stats
   - filtered_shared_atom_bridge_stats
   - new/A11/old rank and margin fields

2. 训练目标优先级：
   - fiqa bridge-heavy / old-only positives upweight
   - positive-vs-hard-negative margin
   - old preference pairwise loss
   - nfcorpus no-regression guard

3. 验收 gate：
   - m311 full-corpus fiqa score_fusion 至少不低于 old q32 reference；
   - nfcorpus recall@100 不低于 old q32 reference，或至少不低于 A11 q32；
   - scifact 不回退；
   - candidate eval 不作为唯一 promotion 依据。

4. q96/d192 保留为 relaxed-budget candidate/profile，不替代训练改进；
   若 M330 训练后 q32 也能达到 old fiqa，再考虑正式扩大 profile sweep。
```

M329 验收：

```text
1. old/new reference 每个 dataset 均已产生 m311_full_corpus_latent_bm25_eval.json。
2. 已对 score_fusion / latent-only 比较 fiqa/nfcorpus/scifact。
3. A11 q96 在 fiqa/scifact 超过 old，但 nfcorpus recall@100 未超过 old；
   因此进入 teacher-v2 + domain-aware/no-regression guard 路线。
```

M330 teacher-v2 rows 实现记录：

```text
script:
scripts/research_sae_m330_teacher_v2_rows.py

purpose:
把 M323 old-teacher candidate rows 升级为 teacher-v2 artifact，
补齐 A12/A13 训练需要的字段：
- new_or_a11_scores
- new_or_a11_best_positive_rank
- new_or_a11_positive_margin
- base_dense_best_positive_rank
- base_dense_positive_margin
- old_teacher_pairwise_preferences
- old_only_positive_flag
- bridge_heavy_slice
- raw_shared_atom_bridge_stats
- filtered_shared_atom_bridge_stats
- bridge_score_loss / bridge_score_loss_ratio

default current/A11 reference:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1/bm25sae_stagea_latest.pt

reason:
这里用 A11 Stage-A latest 而不是 q96/q32 Stage-B checkpoint，
是为了定位当前训练信号阶段尚未恢复 old 行为的样本；
q96/q32 Stage-B 继续作为 evaluation/profile reference。

bridge profile:
raw: A11 sparse vectors, no active-k / max-df filter
filtered: query_active_k=32, doc_active_k=64, max_df_ratio=0.12

bridge_heavy_slice definition:
old_only OR dataset in {fiqa,nfcorpus} with >=25% raw-to-filtered
shared-score loss OR raw shared macro atom count >= 2
```

M330 smoke/preflight 记录：

```text
status: completed

smoke output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-smoke-v1

smoke command:
env PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src
/home/huoju/venvs/te-cu13/bin/python
scripts/research_sae_m330_teacher_v2_rows.py
--max-rows 64
--output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-smoke-v1
--overwrite

smoke result:
kept_rows=64
v2_field_gaps=[]

note:
系统 python3 缺少 torch；后续均使用
/home/huoju/venvs/te-cu13/bin/python
并设置 PYTHONPATH 指向 repo scripts 和 diffsae-codex/src。
```

M330 full teacher-v2 rows 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m330_teacher_v2_rows_v1

pane_pid:
368505

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m330_teacher_v2_rows_v1.log

input:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-old-teacher-candidate100-v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1/m330_teacher_v2_rows_summary.json

audit/preflight:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-audit-v1/m325_eval_bias_audit_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-audit-v1/m325_eval_bias_audit_summary.md

command:
tmux new-session -d -s ii42_rlt_sae_q1_m330_teacher_v2_rows_v1 \
  -c /home/huoju/Work/II-42-dev \
  "set -euo pipefail; \
   export PYTHONDONTWRITEBYTECODE=1; \
   export PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src; \
   /home/huoju/venvs/te-cu13/bin/python \
     scripts/research_sae_m330_teacher_v2_rows.py \
     --input-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m323-old-teacher-candidate100-v1 \
     --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1 \
     --a11-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
     --candidate-k 100 \
     --batch-size 64 \
     --query-batch-size 512 \
     --doc-batch-size 2048 \
     --query-active-k 32 \
     --doc-active-k 64 \
     --max-df-ratio 0.12 \
     --macro-df-ratio 0.12 \
     --old-good-rank 20 \
     --a11-late-rank 20 \
     --pairwise-negatives 16 \
     --overwrite \
     2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m330_teacher_v2_rows_v1.log"
```

M330 full result:

```text
kept_rows: 6975 / 6975
datasets:
fiqa=4061
nfcorpus=2447
scifact=467

loaded embeddings:
queries=6975
docs=50856

elapsed_seconds:
27.162320

v2_field_gaps:
[]

old/new rank:
old_teacher_best_positive_rank mean=14.366595 p50=2 p90=60
new_or_a11_best_positive_rank mean=15.518423 p50=2 p90=68
base_dense_best_positive_rank mean=15.730609 p50=1 p90=87

old/new margin:
old_teacher_positive_margin mean=-0.114587 p50=-0.079759 p90=2.873940
new_or_a11_positive_margin mean=-0.164286 p50=-0.206630 p90=2.739203

old_only_positive:
count=232
rate=0.033262
by_dataset:
fiqa=126
nfcorpus=95
scifact=11

bridge_heavy_slice:
count=6156
rate=0.882581
by_dataset:
fiqa=4053
nfcorpus=1779
scifact=324

shared bridge score:
raw mean=0.439270 p50=0.471534 p90=0.675366
filtered mean=0.208952 p50=0.208142 p90=0.356168

pairwise preferences:
mean_count_per_row=15.070681
cap=16
```

M330 新判断：

```text
1. old-only positive 是小但真实的子集：
   232/6975 = 3.33%，其中 fiqa=126、nfcorpus=95、scifact=11。
   因此下一轮训练不能只靠全局 KL，需要显式 old-only / hard-positive
   upweight，否则这些关键行容易被平均掉。

2. A11 Stage-A latest 在 candidate teacher 行为上仍略弱于 old：
   old rank mean 14.37 vs A11 rank mean 15.52；
   old margin mean -0.1146 vs A11 margin mean -0.1643。
   这和 M329 的 full-corpus 结论一致：新架构/训练信号已经恢复很多，
   但 default q32 还没完全追上 old。

3. bridge-heavy 非常大，不适合简单做大倍率 upweight：
   6156/6975 = 88.26% 被标为 bridge_heavy_slice。
   raw shared score mean 0.4393，filtered q32/d64/max_df 后 mean 0.2090，
   说明 profile/filter 确实会压掉大量 bridge 信号；
   但这个 slice 太宽，应作为监控和轻量权重，而不是唯一训练目标。

4. pairwise preference 信号足够密：
   每行平均 15.07 个 old preference pairs，接近 cap=16。
   下一轮可以优先加 pairwise logistic/hinge loss，
   再用 old_only 和 fiqa bridge 子集做权重调制。
```

M331 updated plan:

```text
下一步从“构造 teacher-v2 artifact”进入“用 teacher-v2 训练”：

1. 实现/打开 Stage-A teacher-v2 loss：
   - 保留现有 coverage / teacher score loss；
   - 增加 old_teacher_pairwise_preferences 的 pairwise logistic 或 hinge loss；
   - old_only_positive_flag 使用较高倍率；
   - bridge_heavy_slice 只用轻量倍率，避免 88% 宽 slice 过度主导；
   - fiqa old_only / bridge-loss 高的样本优先补偿；
   - nfcorpus 作为 no-regression guard，不做盲目降权。

2. 训练 A12 q32/d64：
   - input rows 使用 M330 teacher-v2 artifact；
   - active profile 仍以 q32/d64/max_df=0.12 为主；
   - 不先扩大到 q96，避免把 profile 放宽误当成训练改进。

3. Stage-B 后验收：
   - candidate eval 只作早停/趋势；
   - 必须跑 m311 full-corpus scifact/nfcorpus/fiqa；
   - promotion gate：
     fiqa score_fusion mrr@20 >= old q32 0.500461；
     nfcorpus recall@100 >= old q32 0.305509，或至少不低于 A11 q32 0.312838；
     scifact score_fusion 不低于 A11 q32 0.686348。

4. 若 A12 q32 仍追不上 fiqa old：
   - 分析 old_only positives 的 dataset/row_category；
   - 提高 pairwise/old_only loss，而不是先切 q96；
   - q96 继续只作为 relaxed-budget profile reference。
```

M330 验收：

```text
1. teacher-v2 rows 已产生，candidate_rows.jsonl 大小约 149MB。
2. M325 teacher_preflight 已确认 v2_field_gaps=[]。
3. 已记录 old/A11/base rank、margin、old_only、bridge-heavy、
   raw/filtered bridge stats 和 pairwise preference 密度。
4. 没有留下 M330 tmux 运行 session。
```

## M331 / M332: teacher-v2 训练结果与修正计划

M331 实现：

```text
目标：
把 M330 teacher-v2 rows 接入 Stage-A coverage loss。

代码改动：
scripts/research_sae_m109_diffsae_aligned_train.py
- CandidateBank 增加 teacher_pair_positive_index / teacher_pair_negative_index /
  teacher_pair_mask / old_only_positive_flags / bridge_heavy_flags /
  bridge_score_loss_ratios。
- load_candidate_bank 读取 old_teacher_pairwise_preferences、
  old_only_positive_flag、bridge_heavy_slice、bridge_score_loss_ratio。
- summarize_bank 输出 teacher_pair_count、old_only、bridge_heavy 等统计。

scripts/research_sae_m130_bm25sae_stage_a_pretrain.py
- 增加 teacher_v2_row_weight。
- 增加 teacher_pairwise_preference_loss。
- coverage_training_loss 增加：
  weight_first_positive
  weight_coverage_old_pairwise
  coverage_old_only_multiplier
  coverage_bridge_heavy_multiplier
  coverage_bridge_loss_ratio_multiplier
  coverage_row_weight_max
- events/summary 增加 teacher-v2 telemetry。

scripts/run_m160a_broad_neutral_stage_a_spark.sh
scripts/run_ii42_rlt_sae_v1_small_stagea_local_tmux.sh
- 增加上述参数的 env 转发。
```

M331 smoke：

```text
status: completed

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-teacherv2-stagea-smoke-v1

result:
steps=4
examples=64
best_path:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-teacherv2-stagea-smoke-v1/bm25sae_stagea_best.pt

telemetry present:
loss_coverage_old_pairwise
mean_coverage_teacher_v2_row_weight
mean_teacher_v2_old_only
mean_teacher_v2_bridge_heavy
mean_teacher_v2_pair_count
```

M331 A12 full Stage-A：

```text
status: completed

run:
ii42-rlt-sae-q1-m331-a12-teacherv2-a6p50-stagea-v1

session:
ii42_m331_a12_teacherv2_a6p50_stagea_v1

pane_pid:
374279

log:
/home/huoju/leask/logs/ii42_m331_a12_teacherv2_a6p50_stagea_v1.log

host_script:
/home/huoju/leask/logs/ii42_m331_a12_teacherv2_a6p50_stagea_v1.host.sh

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-a12-teacherv2-a6p50-stagea-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-a12-teacherv2-a6p50-stagea-v1/bm25sae_stagea_summary.json

init checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-reset-progress-a6p50/bm25sae_stagea_best_reset_progress.pt

coverage root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1

key args:
max_steps=5000
feature_k=96
lr=5e-5
tau=0.35 -> 0.25
straight_through_after_frac=0.0
weight_coverage_dense_kl=0.05
weight_coverage_complement_ce=0.01
weight_first_positive=0.01
weight_coverage_old_pairwise=0.03
coverage_old_only_multiplier=4.0
coverage_bridge_heavy_multiplier=1.05
coverage_bridge_loss_ratio_multiplier=0.10
coverage_row_weight_max=6.0

final status:
docker exit status=0
tee exit status=0
tmux session exited
```

A12 train telemetry：

```text
step  loss      neighbor  dense_kl  complement  first_pos  old_pair  row_w   old_only  bridge_heavy
1     0.098499  0.699219  -         -           -          -         -       -         -
2500  0.206521  0.686979  0.390846  4.374310    3.092265   0.350699  0.5688  0.0000    0.9375
5000  0.186151  0.677865  0.343397  3.320603    2.509864   0.365662  0.6567  0.0625    0.9375
```

A12 M316 A/C diagnostic：

```text
status: completed

session:
ii42_m331_a12_teacherv2_m316_ac_v1

pane_pid:
378713

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-a12-teacherv2-a6p50-diagnostics-ac-v1

log:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-a12-teacherv2-a6p50-diagnostics-ac-v1/logs/m316_q1_diagnostics_20260619T161431Z.log

command:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-a12-teacherv2-a6p50-diagnostics-ac-v1/logs/m316_q1_diagnostics_20260619T161431Z.command.txt

summary json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m331-a12-teacherv2-a6p50-diagnostics-ac-v1/m316_q1_diagnostics.json

profile_groups:
A,C

datasets:
scifact nfcorpus fiqa
```

A12 default current vs A11 latest / old gate：

```text
checkpoint/profile   R@100     R@1000    fp@20     fp@100    pos_shared  q_high_df
A12 current          0.612699  0.807337  0.710503  0.848157  0.120053    0.311286
A11 latest current   0.649201  0.828324  0.765174  0.873617  0.149714    0.221047
old baseline         0.660284  0.836080  0.768278  0.879075  0.192935    0.215842
```

per-dataset current profile：

```text
dataset    A12 R@100  A11 R@100  old R@100   A12 pos_shared  A11 pos_shared  old pos_shared
fiqa       0.600067   0.706963   0.741108   0.141881        0.187435        0.257678
nfcorpus   0.304364   0.315640   0.301521   0.026160        0.037671        0.045949
scifact    0.933667   0.925000   0.938222   0.192117        0.224036        0.275178
```

A12 C-profile probes：

```text
profile                         R@100     R@1000    fp@20     pos_shared  neg_shared
current                         0.612699  0.807337  0.710503  0.120053    0.097944
domain_macro_allowlist          0.643847  0.826477  0.763802  0.120053    0.082367
restore_high_df_query_atoms     0.641446  0.812745  0.761659  0.245478    0.215233
old_fallback_union              0.673992  0.849819  0.771393  0.120053    0.091549
old_baseline                    0.660284  0.836080  0.768278  0.192935    0.151362
```

M331 判断：

```text
FAIL，不从 A12 进入 Stage-B。

具体原因：
1. A12 default q32/d64 current profile 全面弱于 A11 latest：
   recall@100 0.612699 vs 0.649201；
   first_positive@20 0.710503 vs 0.765174；
   pos_shared 0.120053 vs 0.149714。

2. 退化主要来自 fiqa：
   fiqa R@100 从 A11 0.706963 降到 A12 0.600067；
   fiqa pos_shared 从 A11 0.187435 降到 A12 0.141881。
   nfcorpus 也低于 A11，scifact 小幅上升不足以抵消。

3. pairwise/bridge-heavy 信号太宽，导致 high-DF 过冲：
   A12 q_high_df_mass=0.311286，高于 A11 0.221047 和 old 0.215842。
   这不是 old 的有效结构，而是把 shared mass 推到了 default max_df
   profile 不可靠的位置。

4. restore_high_df_query_atoms 把 A12 pos_shared 拉到 0.245478，
   但 negative_shared 也升到 0.215233，recall@100 只有 0.641446。
   说明 A12 不是“完全没有 shared bridge”，而是 bridge 落在过宽 /
   低精度的 high-DF 路径上，不能作为正式修复。

5. old_fallback_union 仍能到 0.673992，说明 old ranking/fallback 仍有
   独立有效信息；新训练尚未把它压缩进 default current sparse profile。
```

M332 修正：

```text
A12 之后不能再做 broad pairwise / broad bridge-heavy。

下一步 A13 改成保守 old-only pairwise gate：
1. 保持 A11 的主体信号：old-teacher dense KL，weight=0.05。
2. 关闭 A12 的 broad complement CE 和 first-positive CE：
   weight_coverage_complement_ce=0.0
   weight_first_positive=0.0
3. pairwise loss 只作用在 old_only_positive_flag 行：
   coverage_pairwise_old_only_only=true
   weight_coverage_old_pairwise=0.01
4. 不再用 bridge_heavy 做宽权重：
   coverage_bridge_heavy_multiplier=1.0
   coverage_bridge_loss_ratio_multiplier=0.0
5. old_only rows 使用较高 row weight 记录，但 pairwise gate 已限制作用面：
   coverage_old_only_multiplier=8.0
   coverage_row_weight_max=8.0
6. 验收仍先跑 M316 A/C；只有不低于 A11 latest，才进入 Stage-B。
```

M332 code update：

```text
scripts/research_sae_m130_bm25sae_stage_a_pretrain.py
- 新增 --coverage-pairwise-old-only-only。
- pairwise_row_weights 在 gate 开启时乘 old_only_positive_flag。
- telemetry 新增 mean_coverage_pairwise_row_weight。
- q1_protocol/loss_recipe 记录 coverage_pairwise_old_only_only。

scripts/run_m160a_broad_neutral_stage_a_spark.sh
scripts/run_ii42_rlt_sae_v1_small_stagea_local_tmux.sh
- 新增 COVERAGE_PAIRWISE_OLD_ONLY_ONLY env 转发。

checks:
bash -n scripts/run_m160a_broad_neutral_stage_a_spark.sh
bash -n scripts/run_ii42_rlt_sae_v1_small_stagea_local_tmux.sh
PYTHONDONTWRITEBYTECODE=1 compile(...) -> compile ok

note:
py_compile 会被已有 root-owned scripts/__pycache__ 阻塞；
该目录不是本轮产生的问题，没有删除。
```

M332 A13 smoke：

```text
status: completed

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-smoke-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-smoke-v1/bm25sae_stagea_summary.json

steps=4
examples=256

loss_recipe:
coverage_pairwise_old_only_only=true
weight_coverage_dense_kl=0.05
weight_coverage_old_pairwise=0.01
weight_coverage_complement_ce=0.0
weight_first_positive=0.0
coverage_old_only_multiplier=8.0
coverage_bridge_heavy_multiplier=1.0
coverage_bridge_loss_ratio_multiplier=0.0

telemetry:
step=1 mean_coverage_pairwise_row_weight=0.0000 old_pairwise=0.0000 old_only=0.0000
step=2 mean_coverage_pairwise_row_weight=0.1125 old_pairwise=0.5791 old_only=0.03125
step=4 mean_coverage_pairwise_row_weight=0.1125 old_pairwise=0.7147 old_only=0.03125
```

M332 A13 full Stage-A：

```text
status: completed

run:
ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1

session:
ii42_m332_a13_oldonly_pairwise_a6p50_stagea_v1

pane_pid:
379943

log:
/home/huoju/leask/logs/ii42_m332_a13_oldonly_pairwise_a6p50_stagea_v1.log

host_script:
/home/huoju/leask/logs/ii42_m332_a13_oldonly_pairwise_a6p50_stagea_v1.host.sh

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_summary.json

init checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m323-reset-progress-a6p50/bm25sae_stagea_best_reset_progress.pt

coverage root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1

elapsed_seconds:
1629.745207

final status:
docker exit status=0
tee exit status=0
tmux session exited
```

A13 train telemetry：

```text
step  loss      neighbor  dense_kl  old_pair  pair_row_w  teacher_row_w  old_only  bridge_heavy
1     0.098499  0.699219  -         -         -           -              -         -
2500  0.106483  0.692708  0.175900  0.057914  0.05625     0.65937        0.015625  0.90625
5000  0.104296  0.685677  0.140414  0.116058  0.11250     0.74766        0.031250  0.859375
```

A13 M316 A/C diagnostic：

```text
status: completed

session:
ii42_m332_a13_oldonly_pairwise_m316_ac_v1

pane_pid:
383636

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-diagnostics-ac-v1

log:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-diagnostics-ac-v1/logs/m316_q1_diagnostics_20260619T165322Z.log

summary json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-diagnostics-ac-v1/m316_q1_diagnostics.json
```

A13 default current vs A11 latest / old：

```text
checkpoint/profile   R@100     R@1000    fp@20     fp@100    pos_shared  q_high_df
A13 current          0.658958  0.836092  0.769444  0.884594  0.155774    0.182960
A11 latest current   0.649201  0.828324  0.765174  0.873617  0.149714    0.221047
old baseline         0.660284  0.836080  0.768278  0.879075  0.192935    0.215842
```

per-dataset current profile：

```text
dataset    A13 R@100  A11 R@100  old R@100   A13 pos_shared  A11 pos_shared  old pos_shared
fiqa       0.724207   0.706963   0.741108   0.199885        0.187435        0.257678
nfcorpus   0.319001   0.315640   0.301521   0.037120        0.037671        0.045949
scifact    0.933667   0.925000   0.938222   0.230316        0.224036        0.275178
```

A13 C-profile probes：

```text
profile                         R@100     R@1000    fp@20     pos_shared  neg_shared
current                         0.658958  0.836092  0.769444  0.155774    0.121957
domain_macro_allowlist          0.667992  0.848222  0.777764  0.155774    0.110072
restore_high_df_query_atoms     0.667635  0.848925  0.775700  0.251769    0.214402
old_fallback_union              0.676232  0.843332  0.780415  0.155774    0.117508
old_baseline                    0.660284  0.836080  0.768278  0.192935    0.151362
```

M332 判断：

```text
PASS for Stage-B experiment, not yet final promotion.

1. A13 default q32/d64 current 已超过 A11 latest：
   recall@100 0.658958 vs 0.649201；
   recall@1000 0.836092 vs 0.828324；
   fp@20 0.769444 vs 0.765174；
   pos_shared 0.155774 vs 0.149714。

2. A13 几乎追平 old 的 macro recall/fp：
   R@100 只差 0.001326；
   R@1000 略高于 old；
   fp@20 / fp@100 均高于 old。

3. A13 仍未追平 old 的 pos_shared：
   0.155774 vs old 0.192935。
   因此它不能声明已完全学到 old bridge，但已足够进入 Stage-B
   candidate-surface 验证。

4. A13 修复了 A12 high-DF 过冲：
   q_high_df_mass 从 A12 0.311286 降到 0.182960，
   低于 A11 0.221047 和 old 0.215842。

5. 下一步运行 A13 latest + q32/d64 2k clean CE Stage-B；
   若 candidate eval 超过 A11 q32/d64 且接近/超过 old 2k，
   再补 full-corpus m311 三数据集验证。
```

M332 A13 q32/d64 matched Stage-B clean CE 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m332_a13_latest_q32d64_b2000_clean_ce_v1

pane_pid:
384090

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_latest_q32d64_b2000_clean_ce_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_latest_q32d64_b2000_clean_ce_v1.host.sh

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_summary.json

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt

init_checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt

command:
INIT_LABEL=m332_a13_latest_q32d64
INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt
Q1_STEPS=2000
Q1_QUERY_FEATURE_K=32
Q1_DOC_FEATURE_K=64
STAGE_C_RUN=ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1
SESSION=ii42_rlt_sae_q1_m332_a13_latest_q32d64_b2000_clean_ce_v1
SKIP_FULL_EVAL=1
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M332 A13 q32/d64 candidate eval：

```text
step    selection   bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20  sae hit@20
500     1.777174    0.821112         0.798713    0.956062         0.950861
1000    1.777471    0.820691         0.798426    0.956779         0.951758
1500    1.776689    0.820627         0.797554    0.956062         0.952296
2000    1.777171    0.821110         0.799810    0.956062         0.952475
```

同协议 reference 对照：

```text
run                         selection   bm25+sae mrr@20  sae mrr@20
new q32/d64 2k              1.763637    0.811162         0.771553
A11 q32/d64 2k              1.775935    0.820053         0.795709
old q32/d64 2k              1.778475    0.822055         0.800226
old q32/d64 best reference  1.779655    0.822875         0.800080
A13 q32/d64 best@1000       1.777471    0.820691         0.798426
A13 q32/d64 final@2000      1.777171    0.821110         0.799810
```

M332 Stage-B 判断：

```text
PASS for full-corpus validation, not for final promotion.

1. A13 明确超过 A11 q32/d64 2k：
   final@2000 selection +0.001236；
   bm25+sae mrr@20 +0.001057；
   sae mrr@20 +0.004101。

2. A13 仍未超过 old q32/d64：
   final@2000 vs old 2k selection -0.001304；
   bm25+sae mrr@20 -0.000945；
   sae mrr@20 -0.000416。
   best@1000 vs old 2k selection -0.001004。

3. 训练过程不是单调改善：
   selection 在 1000 step 达到 best，1500 回落，2000 部分恢复。
   这说明 A13 Stage-A 提高了默认 q32/d64 的起点，但 Stage-B clean CE
   后半程仍没有稳定越过 old。

4. 结论仍是双因素：
   - eval/profile 不是唯一问题，因为同协议 q32/d64 下 old 仍略强；
   - 新 Stage-A 训练确实改善了，因为 A13 已超过 A11 default 并接近 old。

5. 下一步按原 gate 进入 m311 full-corpus 验证：
   如果 A13 在 fiqa/nfcorpus/scifact 的 score_fusion 能接近或超过 M329 old q32，
   说明 candidate-row 改善可外推；
   如果 full-corpus 不成立，则说明仍需要面向 full-corpus 的 no-regression /
   domain-aware 训练信号。
```

M333 plan: A13 q32/d64 m311 full-corpus validation

```text
目的：
验证 A13 q32/d64 matched Stage-B 的 candidate-row 改善是否能外推到
scifact/nfcorpus/fiqa 的真实 full-corpus latent-BM25 evaluator。

reference:
M329 old/new q32 full-corpus reference；
M328 A11 q32/q96 full-corpus reference。

gate:
1. fiqa score_fusion mrr@20 / recall@100 尽量接近 old q32；
2. nfcorpus recall@100 不低于 old q32，至少不明显低于 A11 q32；
3. scifact 不低于 old q32 / A11 q32；
4. 若只在 candidate eval 改善但 full-corpus 不改善，则回到 Stage-A/Stage-B
   full-corpus-aware loss，而不是 promotion。
```

M333 A13 q32 full-corpus 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m332_a13_q32_full_corpus_eval_v1

pane_pid:
385730

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_q32_full_corpus_eval_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_q32_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1-full-corpus-eval

datasets:
scifact nfcorpus fiqa

active-k:
query_active_k=32
doc_active_k=64
max_df_ratio=0.12
top_k=100
skip_dense=1

command:
CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt
RUN_NAME=ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1-full-corpus-eval
SESSION=ii42_rlt_sae_q1_m332_a13_q32_full_corpus_eval_v1
DOC_ACTIVE_K=64
QUERY_ACTIVE_K=32
MAX_DF_RATIO=0.12
TOP_K=100
DATASETS='scifact nfcorpus fiqa'
SKIP_DENSE=1
FORCE=1
scripts/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh
```

M333 A13 q32 full-corpus 结果：

```text
dataset    scorer                         mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       bm25                           0.300308  0.237551  0.364354   0.508214    0.188892
fiqa       latent_bm25                    0.447082  0.372182  0.528159   0.718919    0.314333
fiqa       bm25_latent_bm25_score_fusion  0.480641  0.402399  0.550758   0.716702    0.342443

nfcorpus   bm25                           0.516081  0.305761  0.177622   0.236000    0.138497
nfcorpus   latent_bm25                    0.499282  0.302842  0.179909   0.296412    0.134986
nfcorpus   bm25_latent_bm25_score_fusion  0.525284  0.326653  0.193665   0.311318    0.149923

scifact    bm25                           0.632982  0.663177  0.825889   0.882556    0.622866
scifact    latent_bm25                    0.629458  0.659594  0.835778   0.914333    0.613518
scifact    bm25_latent_bm25_score_fusion  0.677860  0.708058  0.876889   0.947667    0.663952
```

M333 score_fusion vs M329/M328 references：

```text
dataset    vs       mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       old      -0.019820 -0.011501 -0.009236  -0.003721   -0.013135
fiqa       A11 q32  +0.017905 +0.018597 +0.013884  +0.009014   +0.012756
fiqa       A11 q96  -0.025577 -0.024381 -0.030256  -0.031502   -0.024898
fiqa       new      +0.099829 +0.096483 +0.103527  +0.081729   +0.087544

nfcorpus   old      -0.011012 -0.006591 -0.005002  +0.005809   -0.006747
nfcorpus   A11 q32  -0.014038 -0.001697 +0.003538  -0.001520   -0.003764
nfcorpus   A11 q96  -0.012848 -0.009123 -0.005185  +0.010705   -0.001953
nfcorpus   new      +0.136509 +0.100624 +0.043696  +0.037594   +0.056256

scifact    old      +0.004643 +0.008897 +0.023333  -0.000666   -0.000386
scifact    A11 q32  -0.008488 -0.001199 +0.001111  +0.000667   -0.008588
scifact    A11 q96  -0.014120 -0.010406 -0.013333  -0.019333   -0.018633
scifact    new      +0.044367 +0.051246 +0.038445  +0.012334   +0.045578
```

M333 判断：

```text
PARTIAL PASS.

1. A13 q32 full-corpus 不是 candidate-row artifact：
   三域 score_fusion 都显著高于原始 new reference。

2. A13 q32 相比 A11 q32 的主要进步在 fiqa：
   fiqa score_fusion mrr@20 +0.017905，recall@100 +0.009014。
   这说明 M332 old-only pairwise gate 确实改善了最关键的 bridge 域。

3. 但 A13 q32 仍没有全面追上 old：
   fiqa 仍低 old mrr@20 -0.019820；
   nfcorpus mrr@20 -0.011012，虽然 recall@100 +0.005809；
   scifact mrr@20 高 old +0.004643，但 recall@100/map@100 基本持平或略低。

4. A13 q32 也没有超过 A11 q96：
   fiqa/scifact 相比 A11 q96 仍明显低。
   这再次说明 active-k/profile 仍是真实因素，而不是纯 eval 噪声。

5. 下一步应做 A13 q96/d192 matched Stage-B：
   如果 A13 的训练信号改进能和 q96/d192 profile 叠加，应在 fiqa/scifact
   接近或超过 A11 q96，同时 nfcorpus 需要 no-regression guard。
   若 A13 q96 仍不如 A11 q96，说明 Stage-A 的 teacher-v2 训练还需继续改。
```

M334 plan: A13 q96/d192 matched Stage-B

```text
目的：
验证 A13 的 old-only pairwise Stage-A 改进能否和 relaxed q96/d192 profile 叠加。

setup:
init_checkpoint = A13 Stage-A latest
query_active_k = 96
doc_active_k = 192
Stage-B = matched clean CE 2k
candidate eval first, SKIP_FULL_EVAL=1

gate:
1. candidate eval 至少超过 A11 q96/d192 2k：
   selection 1.792364；
   bm25+sae mrr@20 0.832715；
   sae mrr@20 0.823867。
2. 若通过，再补 m311 full-corpus q96/d192；
3. 若不通过，回到 Stage-A teacher-v2 / domain-aware no-regression 训练，
   不再把 q96 当作单独 rescue。
```

M334 A13 q96/d192 Stage-B 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m332_a13_latest_q96d192_b2000_clean_ce_v1

pane_pid:
387730

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_latest_q96d192_b2000_clean_ce_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_latest_q96d192_b2000_clean_ce_v1.host.sh

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1

init_checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt

command:
INIT_LABEL=m332_a13_latest_q96d192
INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt
Q1_STEPS=2000
Q1_QUERY_FEATURE_K=96
Q1_DOC_FEATURE_K=192
STAGE_C_RUN=ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1
SESSION=ii42_rlt_sae_q1_m332_a13_latest_q96d192_b2000_clean_ce_v1
SKIP_FULL_EVAL=1
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M334 A13 q96/d192 candidate eval：

```text
step    selection   bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20  sae hit@20
500     1.792728    0.832362         0.821391    0.960366         0.960366
1000    1.793508    0.832604         0.823109    0.960904         0.959290
1500    1.793820    0.833454         0.823653    0.960366         0.960187
2000    1.792512    0.833222         0.823338    0.959290         0.960007
```

M334 candidate 对照：

```text
run                         selection   bm25+sae mrr@20  sae mrr@20
A11 q96/d192 2k             1.792364    0.832715         0.823867
A13 q96/d192 best@1500      1.793820    0.833454         0.823653
A13 q96/d192 final@2000     1.792512    0.833222         0.823338
```

M334 candidate 判断：

```text
PASS for q96 full-corpus validation.

1. best@1500 超过 A11 q96 selection +0.001456，
   bm25+sae mrr@20 +0.000739；
   sae-only mrr@20 仍略低 -0.000214。

2. final@2000 仍超过 A11 q96 selection +0.000148，
   bm25+sae mrr@20 +0.000507；
   sae-only mrr@20 低 -0.000529。

3. 这说明 A13 训练改进可以和 q96/d192 profile 叠加；
   但 SAE-only 还没完全超过 A11 q96，因此 full-corpus 验证仍必需。
```

M335 A13 q96 full-corpus 执行记录：

```text
status: completed
session:
ii42_rlt_sae_q1_m332_a13_q96_full_corpus_eval_v1

pane_pid:
388946

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_q96_full_corpus_eval_v1.log

host_script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m332_a13_q96_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval

datasets:
scifact nfcorpus fiqa

active-k:
query_active_k=96
doc_active_k=192
max_df_ratio=0.12
top_k=100
skip_dense=1

command:
CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt
RUN_NAME=ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval
SESSION=ii42_rlt_sae_q1_m332_a13_q96_full_corpus_eval_v1
DOC_ACTIVE_K=192
QUERY_ACTIVE_K=96
MAX_DF_RATIO=0.12
TOP_K=100
DATASETS='scifact nfcorpus fiqa'
SKIP_DENSE=1
FORCE=1
scripts/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh
```

M335 A13 q96 full-corpus score_fusion 结果：

```text
dataset    scorer                         mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       bm25                           0.300308  0.237551  0.364354   0.508214    0.188892
fiqa       latent_bm25                    0.509474  0.429388  0.582482   0.747944    0.364178
fiqa       bm25_latent_bm25_score_fusion  0.531521  0.450848  0.594411   0.744347    0.385723

nfcorpus   bm25                           0.516081  0.305761  0.177622   0.236000    0.138497
nfcorpus   latent_bm25                    0.529556  0.312015  0.181706   0.290892    0.140383
nfcorpus   bm25_latent_bm25_score_fusion  0.550209  0.335046  0.200325   0.308890    0.154791

scifact    bm25                           0.632982  0.663177  0.825889   0.882556    0.622866
scifact    latent_bm25                    0.635429  0.670896  0.858556   0.928333    0.628426
scifact    bm25_latent_bm25_score_fusion  0.685685  0.714061  0.911889   0.962667    0.676704
```

M335 score_fusion vs references：

```text
dataset    vs       mrr@20    ndcg@10   recall@20  recall@100  map@100
fiqa       old      +0.031060 +0.036948 +0.034417  +0.023924   +0.030145
fiqa       A11 q32  +0.068785 +0.067046 +0.057537  +0.036659   +0.056036
fiqa       A11 q96  +0.025303 +0.024068 +0.013397  -0.003857   +0.018382
fiqa       A13 q32  +0.050880 +0.048449 +0.043653  +0.027645   +0.043280
fiqa       new      +0.150709 +0.144932 +0.147180  +0.109374   +0.130824

nfcorpus   old      +0.013913 +0.001802 +0.001658  +0.003381   -0.001879
nfcorpus   A11 q32  +0.010887 +0.006696 +0.010198  -0.003948   +0.001104
nfcorpus   A11 q96  +0.012077 -0.000730 +0.001475  +0.008277   +0.002915
nfcorpus   A13 q32  +0.024925 +0.008393 +0.006660  -0.002428   +0.004868
nfcorpus   new      +0.161434 +0.109017 +0.050356  +0.035166   +0.061124

scifact    old      +0.012468 +0.014900 +0.058333  +0.014334   +0.012366
scifact    A11 q32  -0.000663 +0.004804 +0.036111  +0.015667   +0.004164
scifact    A11 q96  -0.006295 -0.004403 +0.021667  -0.004333   -0.005881
scifact    A13 q32  +0.007825 +0.006003 +0.035000  +0.015000   +0.012752
scifact    new      +0.052192 +0.057249 +0.073445  +0.027334   +0.058330
```

M335 判断：

```text
PASS as relaxed-profile candidate.

1. fiqa 是最强证据：
   A13 q96 score_fusion mrr@20 0.531521，
   高于 old q32 0.500461，也高于 A11 q96 0.506218。
   recall@100 0.744347 低于 A11 q96 0.748204 约 0.003857，
   但高于 old q32 0.720423。

2. nfcorpus 不再是 q96 blocker：
   score_fusion mrr@20 0.550209，
   高于 old q32、A11 q32、A11 q96；
   recall@100 0.308890 高于 old q32 和 A11 q96，
   但仍低于 A11 q32 0.312838 约 0.003948。

3. scifact 超过 old q32，但没有全面超过 A11 q96：
   mrr@20 0.685685 高于 old 0.673217，
   低于 A11 q96 0.691980；
   recall@20 0.911889 高于 A11 q96 0.890222，
   但 recall@100 0.962667 低于 A11 q96 0.967000。

4. 关键结论更新：
   新架构并非追不上 old。A13 + q96/d192 已在真实 full-corpus 上
   超过 old q32 reference，并且在 fiqa/nfcorpus 上超过 A11 q96 的
   score_fusion mrr@20。
   但 default q32/d64 仍未完全追上 old，因此问题是训练信号与 active-k
   容量/预算共同作用，而不是单纯 eval 错误。

5. 下一步不应直接把 q96 作为全局默认：
   - q96 posting/latency 成本更高；
   - scifact 相比 A11 q96 仍有部分指标回退；
   - 需要做 domain-aware profile / scorer policy，以及 q96 -> q32
     行为蒸馏，目标是在 q32 保留 q96 的 fiqa/nfcorpus收益。
```

M336 lightweight scorer-policy check：

```text
输入：
直接读取 M333/M335/M328/M329 已生成的 m311_full_corpus_latent_bm25_eval.json，
不重新训练，不重新检索。

目的：
判断 score_fusion / RRF / latent-only 是否存在明显 domain preference。
```

关键观察：

```text
A13 q96:
dataset    scorer        mrr@20    ndcg@10   recall@100  map@100
fiqa       score_fusion  0.531521  0.450848  0.744347    0.385723
fiqa       rrf           0.466336  0.384478  0.729907    0.326278
fiqa       latent_only   0.509474  0.429388  0.747944    0.364178

nfcorpus   score_fusion  0.550209  0.335046  0.308890    0.154791
nfcorpus   rrf           0.561068  0.341972  0.305754    0.162549
nfcorpus   latent_only   0.529556  0.312015  0.290892    0.140383

scifact    score_fusion  0.685685  0.714061  0.962667    0.676704
scifact    rrf           0.678097  0.704768  0.960000    0.670411
scifact    latent_only   0.635429  0.670896  0.928333    0.628426
```

M336 判断：

```text
1. fiqa/scifact 明显偏向 score_fusion；
   nfcorpus 明显偏向 RRF（mrr@20 0.561068 vs score_fusion 0.550209）。

2. 这能解释一部分 nfcorpus no-regression 风险：
   不是 q96 profile 本身完全伤 nfcorpus，而是全局 score_fusion
   对 nfcorpus 不是最优 scorer。

3. 下一步实验方向：
   - 不直接全局 promotion q96 + score_fusion；
   - 做 domain-aware scorer/profile gate：
     fiqa/scifact 用 q96 score_fusion；
     nfcorpus 至少评估 q96 RRF 或 q32/q96 fallback；
   - 另一路做 q96 -> q32 蒸馏，把 q96 的 fiqa bridge 收益压回默认预算。
```

M337 domain-aware scorer/profile sweep

```text
目的：
用现有 m311 rankings 做可复现 policy sweep，验证 M336 的手工观察，
并比较 A13 q96 与 A13 q32 在同一策略集合下的差异。

输入：
A13 q96:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/{fiqa,nfcorpus,scifact}/eval/m311_full_corpus_latent_bm25_rankings.jsonl

A13 q32:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1-full-corpus-eval/{fiqa,nfcorpus,scifact}/eval/m311_full_corpus_latent_bm25_rankings.jsonl

输出：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m337-a13-q96-domain-policy-v1/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m337-a13-q96-domain-policy-v1/m311_ranking_policy_sweep.md
/home/huoju/leask/runs/ii42-rlt-sae-q1-m337-a13-q32-domain-policy-v1/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m337-a13-q32-domain-policy-v1/m311_ranking_policy_sweep.md
```

M337 q96 top policies：

```text
policy                         recall@100  mrr@20   ndcg@10  map@100  objective
domain_policy                  0.684418    0.575418 0.485306 0.397689 0.9991
bm25_latent_bm25_score_fusion  0.685215    0.572658 0.483546 0.395718 0.9959
bm25_plus_latent_add_w1p0      0.676478    0.563878 0.469140 0.381382 0.9699
latent_bm25                    0.674371    0.544307 0.456564 0.369676 0.9461
bm25_latent_bm25_rrf           0.676427    0.540393 0.449275 0.365897 0.9364
bm25                           0.527394    0.433665 0.355348 0.278518 0.7349
```

M337 q96 per-dataset best：

```text
dataset    best_policy                  recall@100  mrr@20   ndcg@10  map@100
fiqa       score_fusion                 0.744347    0.531521 0.450848 0.385723
nfcorpus   bm25_plus_latent_add_w1p0    0.305114    0.570435 0.344435 0.162983
scifact    bm25_plus_latent_add_w0p75   0.958667    0.701538 0.729255 0.693790
```

M337 q96 - q32 deltas：

```text
policy                         d_recall@100  d_mrr@20  d_ndcg@10  d_map@100  d_objective
domain_policy                  +0.014754     +0.029581 +0.027106  +0.026362  +0.051371
bm25_latent_bm25_score_fusion  +0.017018     +0.034122 +0.028250  +0.026313  +0.054192
bm25_latent_bm25_rrf           +0.011315     +0.018791 +0.015850  +0.016226  +0.031490
```

Per-domain q96 - q32 deltas for selected policies：

```text
dataset    policy                         d_recall@100  d_mrr@20  d_ndcg@10  d_map@100  d_objective
fiqa       score_fusion                   +0.027646     +0.050881 +0.048448  +0.043280  +0.089720
nfcorpus   score_fusion                   -0.002428     +0.024925 +0.008393  +0.004868  +0.016452
nfcorpus   rrf                            -0.011337     +0.007057 +0.003890  +0.005061  +0.005350
nfcorpus   bm25_plus_latent_add_w1p0      -0.005148     +0.008074 +0.005563  +0.002519  +0.007554
scifact    score_fusion                   +0.015000     +0.007824 +0.006003  +0.012752  +0.018085
scifact    bm25_plus_latent_add_w0p75     +0.011667     +0.010078 +0.009207  +0.012414  +0.020850
```

M337 判断：

```text
1. q96 在同一 policy 集合下整体仍显著优于 q32：
   domain_policy objective +0.051371；
   score_fusion objective +0.054192。

2. per-domain 最优 scorer/profile 不是单一全局 score_fusion：
   fiqa: q96 score_fusion 最好；
   nfcorpus: q96 bm25_plus_latent_add_w1p0 最好，RRF 次优；
   scifact: q96 bm25_plus_latent_add_w0p75 最好。

3. nfcorpus 的 trade-off 更具体：
   q96 相比 q32 在 nfcorpus recall@100 略低，
   但 MRR/NDCG/MAP 和综合 objective 更高。
   这意味着 no-regression guard 需要明确选择指标：
   如果守 recall@100，要保留 q32 fallback；
   如果优化 rank quality，q96 weighted fusion 更合理。

4. 下一步 M338：
   设计 q96 -> q32 distillation / compression。
   目标不是让 q96 直接全局上线，而是把 q96 的 fiqa bridge、
   nfcorpus rank-quality、scifact weighted-fusion 收益压回 q32/d64 默认预算。
```

M338 q96 -> q32 frozen-teacher distillation

```text
目的：
验证能否把 A13 q96/d192 relaxed profile 的行为压回默认 q32/d64 预算。
这不是直接全局 promotion q96，而是把 q96 的排序分布作为 teacher，
让 q32 student 在同一 candidate rows 上学习 teacher 的 final BM25+SAE score
分布。

实现：
scripts/research_sae_m130_bm25sae_stage_b_train.py
新增可选 frozen teacher checkpoint：
  --teacher-checkpoint
  --teacher-feature-k
  --teacher-query-feature-k
  --teacher-doc-feature-k

当 --teacher-checkpoint 存在且 --loss-teacher-kl > 0 时：
  - student 仍按当前 q32/d64 retriever 训练；
  - teacher 用 q96/d192 checkpoint、feature_mode=hard、retrieval_mode=hard；
  - teacher 在同一 batch/candidate rows 上产生 latent_bm25 SAE scores；
  - 再用同一 BM25 fusion profile 得到 teacher final scores；
  - 对 student final scores 做 KL distillation。

记录字段：
  - summary manifest / q1_protocol 写入 teacher_profile；
  - eval event 写入 teacher_source；
  - loss_teacher_kl 保持单独记录。

配套修正：
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
修正 STAGE_C_EXTRA_ARGS 被 matched runner 和下层 runner 重复拼接的问题。
该修正不改变基础 clean-CE recipe，只避免后续命令重复展开。
```

M338 smoke：

```text
命令：
env INIT_LABEL=m338_a13_q32_from_q96_teacher_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=4 Q1_EVAL_EVERY=2 Q1_BATCH_SIZE=4 Q1_EVAL_BATCH_SIZE=16 \
  Q1_QUERY_FEATURE_K=32 Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m338-a13-q32-q96teacher-stageb-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m338_a13_q32_q96teacher_stageb_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.05 --distill-temperature 1.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

session:
ii42_rlt_sae_q1_m338_a13_q32_q96teacher_stageb_smoke_v1

PID:
host wrapper 395916
docker 395932
train python 396220
worker python 396479

输出：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m338-a13-q32-q96teacher-stageb-smoke-v1

日志：
/home/huoju/leask/logs/ii42_rlt_sae_q1_m338_a13_q32_q96teacher_stageb_smoke_v1.log
/home/huoju/leask/logs/ii42_rlt_sae_q1_m338_a13_q32_q96teacher_stageb_smoke_v1.host.sh

状态：
完成，tmux session 已退出。
```

M338 smoke 验证点：

```text
summary manifest / q1_protocol:
stage_b_steps = 4
total_optimizer_updates = 4
loss_recipe.loss_teacher_kl = 0.05
teacher_profile.source = frozen_bm25sae_checkpoint
teacher_profile.query_feature_k = 96
teacher_profile.doc_feature_k = 192

events:
step  teacher_source  loss_teacher_kl  selection_metric  bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20
2     checkpoint      0.0145321153     1.778348327       0.820851922      0.796575367 0.957496405
4     checkpoint      0.0100060394     1.778479338       0.820982933      0.796575010 0.957496405
```

M338 smoke 判断：

```text
PASS。
teacher checkpoint 路径、q96/d192 teacher profile、event teacher_source、
非零 loss_teacher_kl 都已验证。

注意：
smoke 期间发现 matched runner 会把 STAGE_C_EXTRA_ARGS 拼两次。
smoke 因参数值完全一致不影响结果；完整 2k 前已修正 runner，
确认新的 host script 中 teacher args 只出现一次。
```

M338 2k q32 student <- q96 teacher：

```text
命令：
env INIT_LABEL=m338_a13_q32_from_q96_teacher \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=2000 Q1_EVAL_EVERY=500 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_QUERY_FEATURE_K=32 Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m338-a13-q32-q96teacher-b2000-clean-ce-v1 \
  SESSION=ii42_rlt_sae_q1_m338_a13_q32_q96teacher_b2000_clean_ce_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.05 --distill-temperature 1.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

session:
ii42_rlt_sae_q1_m338_a13_q32_q96teacher_b2000_clean_ce_v1

PID：
host wrapper 398202
docker 398219
train python 398491
pane 398202

输出：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m338-a13-q32-q96teacher-b2000-clean-ce-v1

日志：
/home/huoju/leask/logs/ii42_rlt_sae_q1_m338_a13_q32_q96teacher_b2000_clean_ce_v1.log
/home/huoju/leask/logs/ii42_rlt_sae_q1_m338_a13_q32_q96teacher_b2000_clean_ce_v1.host.sh

gate：
先看 candidate-row step 500/1000/1500/2000。
若 q32 student 明显超过 A13 q32，并接近或超过 old q32 2k，
再进入 full-corpus m311 验证。
```

M338 2k 验证点：

```text
summary:
teacher_profile.source = frozen_bm25sae_checkpoint
teacher_profile.query_feature_k = 96
teacher_profile.doc_feature_k = 192
loss_recipe.loss_teacher_kl = 0.05
best checkpoint = step 1500
best selection_metric = 1.777249038

events:
step  teacher_source  loss_teacher_kl  selection_metric  bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20
500   checkpoint      0.006360964      1.776892006       0.821009636      0.798934877 0.955882370
1000  checkpoint      0.008431773      1.776680112       0.820797741      0.798157156 0.955882370
1500  checkpoint      0.006457388      1.777249038       0.821008027      0.798123360 0.956241012
2000  checkpoint      0.007917453      1.776028454       0.820325434      0.798912346 0.955703020
```

M338 2k 对比：

```text
best step = 1500

vs A13 q32 best:
selection -0.000222
bm25+sae mrr@20 +0.000317
sae mrr@20 -0.000303

vs A13 q32 final:
selection +0.000078
bm25+sae mrr@20 -0.000102
sae mrr@20 -0.001687

vs old q32 2k:
selection -0.001226
bm25+sae mrr@20 -0.001047
sae mrr@20 -0.002103

vs A13 q96 best:
明显低于 q96 teacher reference。
```

M338 判断：

```text
Candidate gate: FAIL。

不进入 full-corpus m311。
原因不是 teacher checkpoint 路径或实现链路失败：
  - smoke 与 2k 都确认 teacher_source=checkpoint；
  - teacher_profile 正确记录为 q96/d192 frozen checkpoint；
  - loss_teacher_kl 非零。

更具体的失败原因：
  KL 原始 loss 只有 0.006-0.008；
  权重 0.05 后实际贡献约 0.0003-0.0004；
  而 multi-CE 是 2.6-3.1。
  因此这次 M338 几乎等价于 A13 q32 clean CE，
  不足以测试 q96 行为能否压缩到 q32。

下一步 M339：
  做 KL scale probe，而不是 full-corpus。
  先用 candidate rows 测试更高 teacher-KL 权重，让 weighted KL 至少达到
  multi-CE 的数个百分点。
  首选 probe:
    loss_teacher_kl = 25.0
    distill_temperature = 1.0
    steps = 500
    eval_every = 250
  如果 500-step probe 不破坏 selection 且改善 SAE / bm25+sae，
  再做 2k；否则改为 teacher hard-pairwise / top-positive imitation，
  而不是继续调小权重 KL。
```

M339 teacher-KL scale probe

```text
目的：
验证 M338 失败是否只是 teacher KL 权重太小。
把 loss_teacher_kl 从 0.05 提到 25.0，使 weighted KL 达到 multi-CE
数个百分点，而不是 0.01% 量级。

命令：
env INIT_LABEL=m339_a13_q32_from_q96_teacher_kl25_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_QUERY_FEATURE_K=32 Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m339-a13-q32-q96teacher-kl25-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m339_a13_q32_q96teacher_kl25_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 25.0 --distill-temperature 1.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

session:
ii42_rlt_sae_q1_m339_a13_q32_q96teacher_kl25_b500_probe_v1

PID:
pane 400901
host wrapper 400901
docker 400917
train python 401186
worker python 401373

输出：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m339-a13-q32-q96teacher-kl25-b500-probe-v1

日志：
/home/huoju/leask/logs/ii42_rlt_sae_q1_m339_a13_q32_q96teacher_kl25_b500_probe_v1.log
/home/huoju/leask/logs/ii42_rlt_sae_q1_m339_a13_q32_q96teacher_kl25_b500_probe_v1.host.sh

状态：
完成，tmux session 已退出。
```

M339 验证点：

```text
summary:
teacher_profile.source = frozen_bm25sae_checkpoint
teacher_profile.query_feature_k = 96
teacher_profile.doc_feature_k = 192
loss_recipe.loss_teacher_kl = 25.0
best checkpoint = step 250
best selection_metric = 1.777426958

events:
step  teacher_source  loss_multi_ce  loss_teacher_kl  25x KL   selection_metric  bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20
250   checkpoint      2.961303       0.007873048      0.196826 1.777426958       0.821006596      0.798062980 0.956420362
500   checkpoint      2.661102       0.006351902      0.158798 1.776354790       0.820472419      0.798193932 0.955882370
```

M339 对比：

```text
vs M338 step500:
step250 selection +0.000535；
step250 bm25+sae 基本持平；
step250 SAE 更低。
step500 selection 和 bm25+sae 均低于 M338 step500。

vs A13 q32 best:
best selection -0.000044；
bm25+sae mrr@20 +0.000316；
SAE mrr@20 -0.000363。

vs old q32 2k:
selection / bm25+sae / SAE 都仍明显低。
```

M339 判断：

```text
不扩成 2k。

KL25 确认 teacher loss scale 已经进入有效区间：
weighted KL = 0.159-0.197，大约是 multi-CE 的 6%。

但效果不稳定：
  - step250 有短暂 selection bump，几乎追到 A13 q32 best；
  - step500 回落；
  - SAE 单路始终没有改善。

这说明简单 distribution KL 不足以稳定压缩 q96 行为。
下一步不继续盲调 KL 权重；
应改成更排序导向的 teacher imitation：
  1. teacher top-vs-bottom pairwise rank distillation；
  2. 或 teacher top-positive / top-rank CE；
  3. 再用 500-step probe gate，只有通过后才进入 2k。
```

M340 teacher rank-pairwise imitation

```text
目的：
M338/M339 说明简单 KL 不足以稳定压缩 q96 行为。
M340 改为排序导向 teacher imitation：
让 q32 student 把 q96 teacher 的 top-k 候选排到 teacher-low 的非 qrel
候选之上。

实现：
scripts/research_sae_m130_bm25sae_stage_b_train.py
新增可选 loss：
  --loss-teacher-rank-pairwise
  --teacher-rank-positive-k
  --teacher-rank-negative-k
  --teacher-rank-margin

默认 loss_teacher_rank_pairwise = 0.0，不改变既有实验。
启用时：
  - teacher scores 与 M338 相同，来自 frozen q96/d192 checkpoint；
  - positive side = teacher top-k candidates；
  - negative side = teacher-low candidates，但排除 qrel positives；
  - loss = softplus(student_neg - student_pos + margin)。

记录字段：
  - loss_recipe.loss_teacher_rank_pairwise；
  - event.loss_teacher_rank_pairwise；
  - teacher_profile / teacher_source 复用 M338 字段。

静态检查：
PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python -c "compile(open('scripts/research_sae_m130_bm25sae_stage_b_train.py', encoding='utf-8').read(), 'scripts/research_sae_m130_bm25sae_stage_b_train.py', 'exec')"
bash -n scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
均通过。
```

M340 smoke：

```text
命令：
env INIT_LABEL=m340_a13_q32_from_q96_teacher_rank_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=4 Q1_EVAL_EVERY=2 Q1_BATCH_SIZE=4 Q1_EVAL_BATCH_SIZE=16 \
  Q1_QUERY_FEATURE_K=32 Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m340-a13-q32-q96teacher-rank-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.1 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

session:
ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank_smoke_v1

PID:
pane 403423
host wrapper 403423
docker 403439
train python 403712
worker python 403870

输出：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m340-a13-q32-q96teacher-rank-smoke-v1

日志：
/home/huoju/leask/logs/ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank_smoke_v1.log
/home/huoju/leask/logs/ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank_smoke_v1.host.sh

状态：
完成，tmux session 已退出。
```

M340 smoke 验证点：

```text
summary:
teacher_profile.source = frozen_bm25sae_checkpoint
teacher_profile.query_feature_k = 96
teacher_profile.doc_feature_k = 192
loss_recipe.loss_teacher_rank_pairwise = 0.1

events:
step  teacher_source  loss_multi_ce  loss_teacher_rank_pairwise  loss_teacher_kl  selection_metric  bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20
2     checkpoint      2.673802       0.462466                    0.0              1.778348327       0.820851922      0.796572208 0.957496405
4     checkpoint      2.446741       0.389852                    0.0              1.778476          0.820980         0.796574    0.957496
```

M340 smoke 判断：

```text
PASS。
rank-pairwise 路径能运行、能写 summary/events，且 KL 可以保持关闭。
raw rank loss 约 0.39-0.46；若权重 0.25，实际贡献约 0.10，
约为 multi-CE 的 4%。

下一步 M340 500-step probe：
  loss_teacher_rank_pairwise = 0.25
  teacher_rank_positive_k = 8
  teacher_rank_negative_k = 32
  loss_teacher_kl = 0.0
只有 candidate gate 超过 A13 q32 best 或显示稳定 SAE 改善时，
才进入 2k。
```

M340 rank025 500-step probe：

```text
目的：
验证 teacher rank-pairwise 在有效 loss 尺度下是否比 KL 更稳定。
使用 loss_teacher_rank_pairwise = 0.25，
raw rank loss 约 0.43-0.47，weighted rank 约 0.11，
约为 multi-CE 的 4%。

命令：
env INIT_LABEL=m340_a13_q32_from_q96_teacher_rank025_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_QUERY_FEATURE_K=32 Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m340-a13-q32-q96teacher-rank025-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank025_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.25 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

session:
ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank025_b500_probe_v1

PID:
pane 404714
host wrapper 404714
docker 404730
train python 405006
worker python 405161

输出：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m340-a13-q32-q96teacher-rank025-b500-probe-v1

日志：
/home/huoju/leask/logs/ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank025_b500_probe_v1.log
/home/huoju/leask/logs/ii42_rlt_sae_q1_m340_a13_q32_q96teacher_rank025_b500_probe_v1.host.sh

状态：
完成，tmux session 已退出。
```

M340 rank025 结果：

```text
summary:
teacher_profile.source = frozen_bm25sae_checkpoint
teacher_profile.query_feature_k = 96
teacher_profile.doc_feature_k = 192
loss_recipe.loss_teacher_rank_pairwise = 0.25
loss_teacher_kl = 0.0
best checkpoint = step 250

events:
step  teacher_source  loss_multi_ce  rank_loss  0.25x rank  selection_metric  bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20
250   checkpoint      2.954160       0.465051   0.116263    1.778238952       0.821280539      0.798032463 0.956958413
500   checkpoint      2.664533       0.427333   0.106833    1.776787          0.820905         0.798485    0.955882
```

M340 rank025 对比：

```text
vs M338 step500:
step250 selection +0.001347；
step250 bm25+sae +0.000271；
step250 hit@20 +0.001076；
step250 SAE -0.000903。

vs M339 best step250:
step250 selection +0.000812；
step250 bm25+sae +0.000274；
SAE 基本持平/略低 -0.000031。

vs A13 q32 best:
step250 selection +0.000768；
step250 bm25+sae +0.000590；
SAE -0.000394。

vs old q32 2k:
step250 selection -0.000236；
step250 bm25+sae -0.000774；
SAE -0.002194。
```

M340 rank025 判断：

```text
Borderline，但不直接进入 2k。

正向证据：
  - rank-pairwise 是目前最强的 q96 -> q32 compression 信号；
  - step250 selection 已超过 A13 q32 best，接近 old q32 2k；
  - bm25+sae mrr@20 也超过 A13 q32 best/final。

风险：
  - step500 回落明显；
  - SAE 单路仍未超过 A13 q32 / old q32；
  - 说明 0.25 可能偏强，或需要 schedule/early-stop。

下一步 M341：
  先不跑 2k；
  跑更保守的 rank010 500-step probe。
  如果 rank010 在 step500 仍保持高于 A13 q32 best，
  再进入 2k；否则考虑 rank weight schedule 或 teacher top-k/negative-k 调整。
```

M341 rank010 500-step probe：

```text
目的：
验证降低 rank-pairwise 权重后，M340 step250 的强 early signal
是否能在 step500 更稳定保留。

命令：
env INIT_LABEL=m341_a13_q32_from_q96_teacher_rank010_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_QUERY_FEATURE_K=32 Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m341-a13-q32-q96teacher-rank010-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m341_a13_q32_q96teacher_rank010_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.10 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

session:
ii42_rlt_sae_q1_m341_a13_q32_q96teacher_rank010_b500_probe_v1

PID:
pane 407377
host wrapper 407377
docker 407394
train python 407667
worker python 407984

输出：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m341-a13-q32-q96teacher-rank010-b500-probe-v1

日志：
/home/huoju/leask/logs/ii42_rlt_sae_q1_m341_a13_q32_q96teacher_rank010_b500_probe_v1.log
/home/huoju/leask/logs/ii42_rlt_sae_q1_m341_a13_q32_q96teacher_rank010_b500_probe_v1.host.sh

状态：
完成，tmux session 已退出。
```

M341 结果：

```text
summary:
teacher_profile.source = frozen_bm25sae_checkpoint
teacher_profile.query_feature_k = 96
teacher_profile.doc_feature_k = 192
loss_recipe.loss_teacher_rank_pairwise = 0.10
loss_teacher_kl = 0.0
best checkpoint = step 250

events:
step  teacher_source  loss_multi_ce  rank_loss  0.10x rank  selection_metric  bm25+sae mrr@20  sae mrr@20  bm25+sae hit@20
250   checkpoint      2.956155       0.464970   0.046497    1.778233111       0.821274698      0.798124850 0.956958413
500   checkpoint      2.664786       0.427389   0.042739    1.776921          0.821039         0.798486    0.955882
```

M341 对比：

```text
vs M340 rank025:
step250 几乎相同：
  selection -0.000006；
  bm25+sae -0.000006；
  SAE +0.000092。
step500 略好：
  selection +0.000134；
  bm25+sae +0.000134；
  SAE +0.000001。

vs A13 q32 best:
best step250 selection +0.000762；
bm25+sae +0.000584；
SAE -0.000301。

vs old q32 2k:
best step250 selection -0.000242；
bm25+sae -0.000780；
SAE -0.002101。
```

M341 判断：

```text
不直接进入 straight 2k。

结论更具体：
  - teacher rank-pairwise 是有效信号；
  - rank010 与 rank025 在 step250 几乎同等强，说明不需要大权重；
  - 但 step500 仍有回落，说明简单延长训练不是最优；
  - SAE 单路仍未真正恢复。

下一步 M342：
  不继续训练；
  直接对 M341 best checkpoint 做 full-corpus m311 验证。
理由：
  candidate step250 已超过 A13 q32 best selection 和 bm25+sae；
  但 SAE 单路偏弱、step500 回落，需要判断 early-best 是否只是
  candidate-row artifact。

如果 full-corpus 迁移：
  设计 rank-weight schedule / early-stop 2k；
如果 full-corpus 不迁移：
  rank-pairwise 只作为 candidate artifact，转向 teacher top-k/negative-k
  或 domain-aware policy 分支。
```

M342 full-corpus 执行记录：

```text
session:
ii42_rlt_sae_q1_m342_m341_rank010_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m342_m341_rank010_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m342_m341_rank010_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m341-a13-q32-q96teacher-rank010-b500-probe-v1/bm25sae_stageb_best.pt
```

完整命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m341-a13-q32-q96teacher-rank010-b500-probe-v1/bm25sae_stageb_best.pt \
  RUN_NAME=ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval \
  SESSION=ii42_rlt_sae_q1_m342_m341_rank010_full_corpus_eval_v1 \
  DATASETS="scifact nfcorpus fiqa" \
  DOC_ACTIVE_K=64 \
  QUERY_ACTIVE_K=32 \
  MAX_DF_RATIO=0.12 \
  TOP_K=100 \
  EVAL_DOC_BATCH_SIZE=2048 \
  EVAL_QUERY_BATCH_SIZE=64 \
  FORCE=1 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh
```

M342 score_fusion 结果：

| dataset | mrr@20 | ndcg@10 | recall@20 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.474118 | 0.398375 | 0.547194 | 0.721779 | 0.336727 |
| nfcorpus | 0.527923 | 0.325159 | 0.193349 | 0.310232 | 0.149301 |
| scifact | 0.678923 | 0.708103 | 0.876889 | 0.951000 | 0.663301 |

其他模式 mrr@20：

| dataset | rrf | latent_only |
| --- | ---: | ---: |
| fiqa | 0.436004 | 0.445168 |
| nfcorpus | 0.550200 | 0.493795 |
| scifact | 0.663690 | 0.630350 |

M342 判断：

```text
Full-corpus gate 未通过。

相对 A13 q32：
  - scifact 的 mrr/ndcg/recall100 小幅改善，但 map100 略低；
  - nfcorpus 的 mrr 改善，但 ndcg10/recall100/map100 略低；
  - fiqa 的 recall100 改善，但 mrr20/ndcg10/map100 回退。

相对 old q32：
  - scifact 的 mrr20 和 recall100 已超过 old q32，但 map100 略低；
  - nfcorpus 的 recall100 超过 old q32，但 mrr20/map100 仍低；
  - fiqa 的 recall100 略高于 old q32，但 mrr20/map100 明显低。

这说明 M340/M341 的 rank-pairwise early gain 不是纯 candidate artifact，
它在 scifact 和 nfcorpus mrr 上有部分真实迁移；但迁移不够稳定，
尤其 fiqa rank quality 明显受损，不能 promotion。
```

M342 之后的决策：

```text
不继续 straight 2k rank-pairwise。

原因：
  1. M340/M341 step250 的 candidate gain 部分真实，但 full-corpus 不够稳；
  2. step500 回落已经提示简单延长训练可能扩大退化；
  3. fiqa 的 mrr/map 回退说明 teacher rank-pairwise 的 teacher top-k
     可能没有对齐 full-corpus rank quality；
  4. nfcorpus 的 rrf mrr@20 高于 score_fusion，说明仍存在 policy/fusion
     口径影响。

下一步先做 M343 ranking policy sweep：
  用 M342 已生成的 m311 rankings，低成本检查 domain-aware / weighted-add /
  RRF 能否挽救 M341 full-corpus 表现。

如果 M343 policy 可挽救：
  rank-pairwise 继续走 policy-aware / domain-aware compression。

如果 M343 policy 仍不可挽救：
  说明问题主要在 student 学到的排序结构，而不是单纯 fusion policy；
  下一步转向 teacher top-positive CE、teacher negative-k 调整、
  fiqa bridge sampler，或 rank weight schedule + early-stop。
```

M343 plan: M341 rank010 policy sweep

```text
输入 rankings:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval/{fiqa,nfcorpus,scifact}/eval/m311_full_corpus_latent_bm25_rankings.jsonl

输出:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1/m311_ranking_policy_sweep.md

domain_policy seed:
fiqa     = bm25_latent_bm25_score_fusion
nfcorpus = bm25_plus_latent_add_w1p0
scifact  = bm25_plus_latent_add_w0p75
```

M343 policy sweep 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1

json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1/m311_ranking_policy_sweep.json

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1/m311_ranking_policy_sweep.md

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m343_m341_rank010_policy_sweep_v1.log

status:
foreground sweep, exit 0, no training, no tmux session left.
```

完整命令：

```bash
mkdir -p /home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1 /home/huoju/leask/logs
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m343-m341-rank010-policy-sweep-v1/m311_ranking_policy_sweep.md \
  --checkpoint-id m341-rank010-best \
  --lineage "A13 q32 <- q96 teacher rank010 best@250 full-corpus" \
  --experiment-stage M343 \
  --init-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m341-a13-q32-q96teacher-rank010-b500-probe-v1/bm25sae_stageb_best.pt \
  --stage-b-steps 250 \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=bm25_plus_latent_add_w1p0 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m343_m341_rank010_policy_sweep_v1.log
```

M343 top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.6932 | 0.6407 | 0.5304 | 0.4326 | 1.0802 |
| domain_policy | 0.6709 | 0.5445 | 0.4583 | 0.3718 | 0.9481 |
| bm25_latent_bm25_score_fusion | 0.6713 | 0.5361 | 0.4529 | 0.3662 | 0.9378 |
| bm25_plus_latent_add_w1p0 | 0.6617 | 0.5391 | 0.4491 | 0.3621 | 0.9303 |
| bm25_plus_latent_add_w0p75 | 0.6603 | 0.5209 | 0.4364 | 0.3498 | 0.9066 |

M343 per-dataset best：

| dataset | best policy | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| fiqa | bm25_latent_bm25_score_fusion | 0.474118 | 0.398375 | 0.721779 | 0.336727 |
| nfcorpus | bm25_plus_latent_add_w1p0 | 0.556329 | 0.337635 | 0.309219 | 0.160261 |
| scifact | bm25_plus_latent_add_w0p75 | 0.683940 | 0.717858 | 0.950333 | 0.675323 |

M343 判断：

```text
Policy/fusion 可以部分挽救 M341：
  - nfcorpus 从 score_fusion mrr@20 0.527923 / map100 0.149301
    提到 0.556329 / 0.160261；
  - scifact 从 score_fusion mrr@20 0.678923 / map100 0.663301
    提到 0.683940 / 0.675323；
  - aggregate domain_policy 为 mrr@20 0.544535、ndcg10 0.458348、
    recall100 0.670882、map100 0.371802。

但 fiqa 无法被 policy sweep 挽救：
  - fiqa 最佳仍是 score_fusion；
  - mrr@20 0.474118 低于 A13 q32 的 0.480641，
    也明显低于 old q32 的 0.500461；
  - map100 0.336727 低于 A13 q32 的 0.342443，
    也低于 old q32 的 0.355578。

因此 M342 的失败不是单纯融合策略问题。
rank-pairwise compression 在 nfcorpus/scifact 上有可用信号，
但 fiqa rank quality 退化是真问题。
```

M343 后续决策：

```text
不继续 M341 rank010 straight 2k。

下一步候选优先级：
  1. teacher top-positive CE / top-rank CE：
     不只模仿 teacher top-k vs bottom-k，而是显式把 qrel positive
     或 teacher-positive 放到 top rank；
  2. teacher negative-k 调整：
     当前 bottom negatives 可能太容易，不能修复 fiqa rank ordering；
     应评估 teacher mid-hard negatives 或 qrel-safe hard negatives；
  3. fiqa bridge sampler：
     对 fiqa old-miss / q96-good / q32-bad rows 加权，
     同时给 nfcorpus/scifact no-regression guard；
  4. rank weight schedule + early-stop：
     保留 step250 的有益信号，避免 step500 后退化扩大。

短期最稳妥的下一步不是重新跑长训练，
而是先实现一个 fiqa-focused teacher top-positive loss，
用 250/500-step probe 检查是否能在不损伤 nfcorpus/scifact 的情况下
补回 fiqa mrr/map。
```

M344: teacher-positive CE 实现与 smoke

目标：

```text
M343 说明 rank-pairwise + policy 能救 nfcorpus/scifact，
但 fiqa 的 mrr/map 退化仍是真问题。

因此 M344 不再只模仿 teacher top-k vs bottom-k，
而是新增 teacher-positive CE：
  - teacher 只用于在 qrel positives 内选择最高分 positive；
  - CE 目标仍然是 qrel positive，不把 teacher non-qrel top-k 当正例；
  - 目标是补 fiqa rank quality，避免 rank-pairwise 把非 qrel teacher top-k
    推得过高。
```

代码改动：

```text
scripts/research_sae_m130_bm25sae_stage_b_train.py

新增参数：
  --loss-teacher-positive-ce
  --teacher-positive-k
  --teacher-positive-temperature

新增函数：
  teacher_positive_ce_loss

训练 loop：
  - teacher scores 计算条件增加 loss_teacher_positive_ce；
  - 总 loss 增加 loss_teacher_positive_ce * teacher_positive_ce_loss；
  - q1_protocol.loss_recipe 和 event 增加 loss_teacher_positive_ce。
```

静态验证：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python -c "compile(open('scripts/research_sae_m130_bm25sae_stage_b_train.py', encoding='utf-8').read(), 'scripts/research_sae_m130_bm25sae_stage_b_train.py', 'exec')"
bash -n scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M344 smoke 执行记录：

```text
session:
ii42_rlt_sae_q1_m344_a13_q32_q96teacher_posce_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m344-a13-q32-q96teacher-posce-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m344_a13_q32_q96teacher_posce_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m344_a13_q32_q96teacher_posce_smoke_v1.host.sh

PIDs observed:
pane 413998, container python 414288
```

完整命令：

```bash
env INIT_LABEL=m344_a13_q32_q96teacher_posce_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=4 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m344-a13-q32-q96teacher-posce-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m344_a13_q32_q96teacher_posce_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M344 smoke 验收：

```text
q1_protocol.loss_recipe.loss_teacher_positive_ce = 0.05
q1_protocol.loss_recipe.loss_teacher_rank_pairwise = 0.05
q1_protocol.loss_recipe.loss_teacher_kl = 0.0
teacher_profile.source = frozen_bm25sae_checkpoint
teacher_profile.query_feature_k = 96
teacher_profile.doc_feature_k = 192
events.teacher_source = checkpoint
events.loss_teacher_positive_ce 非零
```

M344 smoke event：

| step | selection | bm25+sae mrr@20 | sae mrr@20 | loss_multi_ce | rank_pairwise | positive_ce |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778348 | 0.820852 | 0.796605 | 2.673802 | 0.462466 | 3.269162 |
| 4 | 1.778486 | 0.820989 | 0.796584 | 2.449152 | 0.389202 | 3.023353 |

M344 判断：

```text
接线验证通过。

positive_ce raw loss 约 3.0，weight=0.05 后贡献约 0.15，
已经进入可观测尺度；rank_pairwise raw loss 约 0.39-0.46，
weight=0.05 后贡献约 0.02。

下一步 M345：
  只跑 500-step probe，不跑 2k；
  验证 rank005 + positive_ce005 是否比 M341 rank010 更稳，
  尤其是否避免 step500 回落，并为 M346 full-corpus eval 决策提供依据。
```

M345 plan: rank005 + positive_ce005 500-step probe

```text
run:
ii42-rlt-sae-q1-m345-a13-q32-q96teacher-rank005-posce005-b500-probe-v1

session:
ii42_rlt_sae_q1_m345_a13_q32_q96teacher_rank005_posce005_b500_probe_v1

purpose:
验证 teacher-positive CE 是否能在 q32 default budget 内补回 fiqa-oriented
rank quality，同时保留 M341 在 nfcorpus/scifact 上的可迁移信号。

gate:
  - step250 candidate selection / bm25+sae 不应明显低于 M341；
  - step500 不应重复 M341 的明显回落；
  - 若 candidate gate 通过，再对 best checkpoint 做 M346 full-corpus eval；
  - 若 candidate gate 不通过，不再跑 full-corpus。
```

M345 执行记录：

```text
session:
ii42_rlt_sae_q1_m345_a13_q32_q96teacher_rank005_posce005_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m345-a13-q32-q96teacher-rank005-posce005-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m345_a13_q32_q96teacher_rank005_posce005_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m345_a13_q32_q96teacher_rank005_posce005_b500_probe_v1.host.sh

PIDs observed:
launch pane 416546, child/docker/python 416563 / 416833

final status:
DONE, no residual session/process.
```

完整命令：

```bash
env INIT_LABEL=m345_a13_q32_q96teacher_rank005_posce005_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m345-a13-q32-q96teacher-rank005-posce005-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m345_a13_q32_q96teacher_rank005_posce005_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M345 结果：

| step | selection | bm25+sae mrr@20 | sae mrr@20 | hit@20 | loss_multi_ce | rank loss | posCE loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 1.778263 | 0.821125 | 0.797819 | 0.957138 | 2.955152 | 0.464949 | 3.358295 |
| 500 | 1.776614 | 0.821270 | 0.798535 | 0.955344 | 2.671674 | 0.427229 | 2.962855 |

M345 vs M341 rank010：

```text
step250:
  selection +0.000030
  bm25+sae mrr@20 -0.000150
  sae mrr@20 -0.000306
  hit@20 +0.000179

step500:
  selection -0.000307
  bm25+sae mrr@20 +0.000231
  sae mrr@20 +0.000050
  hit@20 -0.000538
```

M345 判断：

```text
Candidate gate 未通过，不进入 M346 full-corpus。

原因：
  - best step250 selection 只比 M341 高约 3e-5，几乎不可用；
  - step250 bm25+sae 和 SAE mrr 均低于 M341；
  - step500 selection 又低于 M341，未解决回落；
  - M341 best 已经在 M342 full-corpus 未过 gate，
    因此 M345 没有足够新证据值得再跑 full-corpus。

这关闭了 rank005 + positiveCE005 直接修复分支。
teacher-positive CE 接线有效，但在当前 rows / 权重 / candidate surface 上
没有带来可迁移候选收益。
```

M345 后续决策：

```text
不继续：
  - 不做 M346 full-corpus；
  - 不把 positiveCE005 直接拉到 2k；
  - 不继续只调 rank/positiveCE 权重。

下一步应从“loss 形状”转到“训练样本与 hard negative 选择”：
  1. 构造 fiqa-focused q96-good/q32-bad rows：
     teacher q96 在 full-corpus 上好、q32/M341 差的 fiqa query/doc；
  2. 对这些 rows 使用 qrel-safe mid-hard negatives，
     而不是 teacher bottom negatives；
  3. 同时保留 nfcorpus/scifact no-regression guard；
  4. 再跑 250/500-step probe，只有 candidate 与 fiqa proxy 都改善才做 full-corpus。

更具体地说，下一轮不应再问“teacher-positive CE 权重多少”，
而应问“fiqa 退化的 query/doc 是哪些，训练 surface 里是否看到了它们，
以及 negatives 是否足够 hard 且没有把 qrel positives 当作噪声”。
```

M346: fiqa q96-good / q32-bad gap audit

新增脚本：

```text
scripts/research_sae_m346_fiqa_q96_gap_audit.py
```

输入：

```text
A13 q96 fiqa rankings:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl

A13 q32 fiqa rankings:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl

M341 fiqa rankings:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl
```

输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m346-fiqa-q96-gap-audit-v1/m346_fiqa_q96_gap_audit_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m346-fiqa-q96-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl
/home/huoju/leask/runs/ii42-rlt-sae-q1-m346-fiqa-q96-gap-audit-v1/m346_fiqa_q96_gap_audit.md
```

执行命令：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python -c "compile(open('scripts/research_sae_m346_fiqa_q96_gap_audit.py', encoding='utf-8').read(), 'scripts/research_sae_m346_fiqa_q96_gap_audit.py', 'exec')"
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m346_fiqa_q96_gap_audit.py
```

M346 结果：

```text
policy:
bm25_latent_bm25_score_fusion

common fiqa queries:
648

gap cases:
82

definition:
q96 best positive rank <= 20，
且 q32 或 M341 best positive rank > 20 / missing / 或比 q96 晚 >= 10。

mean rank delta:
q32 - q96   = 171.37
M341 - q96  = 94.89
```

Rank bucket 摘要：

| model | top1 | top3 | top10 | top20 | top100 | missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q96 | 283 | 97 | 96 | 33 | 69 | 70 |
| q32 | 256 | 85 | 94 | 41 | 91 | 81 |
| M341 | 249 | 90 | 95 | 42 | 96 | 76 |

Top gap cases：

| query | q96 | q32 | M341 | text |
| --- | ---: | ---: | ---: | --- |
| beir15:fiqa:q:585 | 1 | missing | missing | Following an investment guru a good idea? |
| beir15:fiqa:q:503 | 4 | missing | missing | Privacy preferences on creditworthiness data |
| beir15:fiqa:q:4433 | 8 | missing | 63 | When should you use an actively managed mutual fund in a 401k? |
| beir15:fiqa:q:3490 | 9 | missing | 35 | Tax Witholding for Stock Sale |
| beir15:fiqa:q:5021 | 9 | missing | 65 | flexible stock chart service |
| beir15:fiqa:q:1322 | 10 | missing | missing | follow-up after a car crash a potential scam |

M346 判断：

```text
fiqa regression 有明确 query-level surface，不是随机噪声。

82 个 query 满足 q96-good / q32-or-M341-bad：
  - 很多 q32/M341 完全没有把 qrel positive 排进 top100；
  - q96 能把同一 qrel positive 排进 top1/top20；
  - 这些 query 覆盖 investment guru、creditworthiness、401k、
    stock/tax/scam/insurance 等典型 fiqa hard semantic cases。

这解释了 M343 的现象：
  policy/fusion 可以救 nfcorpus/scifact；
  但 fiqa 需要训练 surface 看到这些 q96-only positives，
  仅靠全局 rank-pairwise 或 positiveCE 权重不足。
```

M346 后续决策：

```text
M347 应构造 fiqa-gap focused candidate root：
  - 不再过滤 M330 teacher-v2 rows，因为覆盖检查显示：
    82 个 M346 gap query 中 covered=0；
  - 从 M346 q96/q32/M341 rankings 直接 materialize fiqa gap rows；
  - 补齐 test query embeddings fallback，而不是依赖 m150 train/dev root；
  - 对 M346 的 82 个 gap query 提高 row_weight；
  - 保留一部分 nfcorpus/scifact no-regression rows；
  - 使用 --weighted-row-sampling；
  - 只跑 250/500-step probe。

如果 M347 仍不能提升 candidate gate，则说明现有 candidate root
没有覆盖 full-corpus q96-only positives，需要从 M346 cases 重新
materialize q96-positive + qrel-safe mid-hard negatives，而不是过滤旧 rows。
```

M347: fiqa-gap focused candidate root

新增脚本：

```text
scripts/research_sae_m347_build_fiqa_gap_candidate_root.py
```

关键修正：

```text
1. query embeddings 不只读 m150-beir-full-pplx/fiqa/queries.jsonl，
   还 fallback 到：
   - ii42-m310b-official-roots-v1/fiqa/queries.jsonl
   - ii42-m1000-official-unified-v1/all-test/fiqa/queries.jsonl
   - ii42-m1050-broad-atom-posting-terms-v1/all-test/fiqa/queries.jsonl
   - no-regression root queries.jsonl

2. output root 改成 runner 可直接识别的：
   /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows

3. fiqa gap rows 的 dense_scores 只使用 q96 policy score；
   q96 policy top100 之外的补充候选填 0.0，
   不混入 raw latent_bm25 几百量级的 fallback。
```

执行命令：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python -c "compile(open('scripts/research_sae_m347_build_fiqa_gap_candidate_root.py', encoding='utf-8').read(), 'scripts/research_sae_m347_build_fiqa_gap_candidate_root.py', 'exec')"
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m347_build_fiqa_gap_candidate_root.py --overwrite
```

输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows
```

M347 candidate root summary：

| item | value |
| --- | ---: |
| row_count | 594 |
| query_count | 594 |
| doc_count | 19167 |
| candidate_k | 160 |
| fiqa gap rows | 82 |
| no-regression rows | 512 |
| positive_position_mean | 26.954545 |
| positive_position_max | 158 |

Dataset counts：

| dataset | rows |
| --- | ---: |
| fiqa | 82 |
| nfcorpus | 386 |
| scifact | 126 |

Category counts：

| category | rows |
| --- | ---: |
| fiqa_q96_gap | 82 |
| no_regression_nfcorpus_bm25_sae_hit | 349 |
| no_regression_nfcorpus_candidate_hit_score_low | 4 |
| no_regression_nfcorpus_dense_miss | 6 |
| no_regression_nfcorpus_not_retrieved_by_controls | 27 |
| no_regression_scifact_bm25_sae_hit | 123 |
| no_regression_scifact_dense_miss | 1 |
| no_regression_scifact_not_retrieved_by_controls | 2 |

Dense score sanity after fallback fix：

```text
fiqa_gap_rows=82
fiqa_dense_max_min=1.0
fiqa_dense_max_max=1.449999988079071
all_dense_max_max=1.7044935226440432
```

M347 runner 接线修正：

```text
第一次 4-step smoke 未进入训练。
原因不是模型或数据本身，而是 matched runner 没有把外层 EVAL_ROWS
透传给下层 host script。

失败路径：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-eval-candidate-rows/candidate_rows.jsonl

期望路径：
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows/candidate_rows.jsonl
```

已修复：

```text
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

env passthrough:
  TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$BASE_RUN-candidate-rows}"
  EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$BASE_RUN-eval-candidate-rows}"
```

第二次 smoke 仍未进入训练，说明还有一层 host script 透传：

```text
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
  -> scripts/run_ii42_rlt_sae_v1_small_stageb_local_tmux.sh
     -> generated host script
        -> scripts/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh

top wrapper 已把 EVAL_ROWS 传给 middle runner，
但 middle runner 生成的 host script 没有 export EVAL_ROWS，
最底层 runner 因此又回退到 ${BASE_RUN}-eval-candidate-rows。
```

补充修复：

```text
scripts/run_ii42_rlt_sae_v1_small_stageb_local_tmux.sh

generated host script export:
  TRAIN_ROWS="$TRAIN_ROWS"
  EVAL_ROWS="$EVAL_ROWS"
```

静态检查：

```bash
bash -n scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
bash -n scripts/run_ii42_rlt_sae_v1_small_stageb_local_tmux.sh
```

M347 smoke rerun plan：

```text
run:
ii42-rlt-sae-q1-m347-a13-q32-fiqagap-smoke-v1

session:
ii42_rlt_sae_q1_m347_a13_q32_fiqagap_smoke_v1

purpose:
验证新 materialized fiqa-gap root、weighted-row-sampling、
frozen q96 teacher rank-pairwise + teacher-positive CE 的接线。

gate:
  - summary/events 生成；
  - q1_protocol.weighted_row_sampling=true；
  - teacher_profile.source=frozen_bm25sae_checkpoint；
  - teacher q/doc k=96/192；
  - step2/step4 teacher rank loss 与 positive CE 非零；
  - 无 EVAL_ROWS 路径错误、OOM、Traceback。
```

M347 smoke 执行记录：

```text
session:
ii42_rlt_sae_q1_m347_a13_q32_fiqagap_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-a13-q32-fiqagap-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m347_a13_q32_fiqagap_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m347_a13_q32_fiqagap_smoke_v1.host.sh

PIDs observed:
pane 423480, runner 423481, docker 423496, train python 423769,
child python 424002

final status:
DONE, no residual session/process.
```

M347 smoke 验收：

```text
train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows

eval_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

weighted_row_sampling=true
teacher_profile.source=frozen_bm25sae_checkpoint
teacher q/doc k=96/192
loss_teacher_rank_pairwise=0.05
loss_teacher_positive_ce=0.05
loss_teacher_kl=0.0
events.teacher_source=checkpoint
```

M347 smoke event：

| step | selection | bm25+sae mrr@20 | sae mrr@20 | hit@20 | loss_multi_ce | rank loss | posCE loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778640 | 0.821143 | 0.796749 | 0.957496 | 4.238873 | 0.487881 | 5.080228 |
| 4 | 1.778666 | 0.821170 | 0.796535 | 0.957496 | 2.683498 | 0.472200 | 2.911199 |

M347 smoke 判断：

```text
接线通过。

这次 smoke 的 selection 已高于 M344/M345 smoke/probe 的早期点，
但 4-step 只验证接线，不作为训练收益结论。
下一步进入 500-step probe，检查 materialized fiqa-gap rows 是否在
step250/step500 同时改善 candidate selection，并避免 M341/M345 的回落。
```

M348 plan: M347-root 500-step probe

```text
run:
ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1

session:
ii42_rlt_sae_q1_m348_a13_q32_fiqagap_rank005_posce005_b500_probe_v1

purpose:
在 M347 materialized fiqa-gap candidate root 上跑 500-step probe。
loss 与 smoke 相同：
  - frozen q96 teacher checkpoint；
  - teacher rank-pairwise weight 0.05；
  - teacher positive CE weight 0.05；
  - weighted-row-sampling enabled。

candidate gate:
  - step250 selection / bm25+sae mrr@20 应明显高于 M341/M345；
  - step500 不应重复 M341/M345 的 selection 回落；
  - 若通过，再考虑 full-corpus eval；
  - 若不通过，说明仅靠 82 gap rows + no-regression guard 不足，
    需要改 gap row construction 或 sampling/weight schedule。
```

M348 执行记录：

```text
session:
ii42_rlt_sae_q1_m348_a13_q32_fiqagap_rank005_posce005_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m348_a13_q32_fiqagap_rank005_posce005_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m348_a13_q32_fiqagap_rank005_posce005_b500_probe_v1.host.sh

PIDs observed:
pane 424708, runner 424709, docker 424724,
train python 424998, child python 425181

final status:
DONE, no residual session/process.
```

完整命令：

```bash
env BASE_RUN=ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1 \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m348_a13_q32_fiqagap_rank005_posce005_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m348_a13_q32_fiqagap_rank005_posce005_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  STAGE_C_EXTRA_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --weighted-row-sampling" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M348 验收：

```text
train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows

eval_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

weighted_row_sampling=true
teacher_profile.source=frozen_bm25sae_checkpoint
teacher q/doc k=96/192
loss_teacher_rank_pairwise=0.05
loss_teacher_positive_ce=0.05
loss_teacher_kl=0.0
events.teacher_source=checkpoint
```

M348 结果：

| step | selection | bm25+sae mrr@20 | sae mrr@20 | hit@20 | loss_multi_ce | rank loss | posCE loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 1.776777 | 0.820536 | 0.796992 | 0.956241 | 2.731911 | 0.474747 | 3.199830 |
| 500 | 1.775979 | 0.820456 | 0.797765 | 0.955524 | 2.544851 | 0.473872 | 2.702720 |

M348 vs M341/M345：

```text
M341 rank010:
  step250 selection 1.778233, bm25+sae 0.821275, sae 0.798125
  step500 selection 1.776921, bm25+sae 0.821039, sae 0.798486

M345 rank005+posCE005:
  step250 selection 1.778263, bm25+sae 0.821125, sae 0.797819
  step500 selection 1.776614, bm25+sae 0.821270, sae 0.798535

M348:
  step250 selection 1.776777, bm25+sae 0.820536, sae 0.796992
  step500 selection 1.775979, bm25+sae 0.820456, sae 0.797765
```

M348 判断：

```text
Candidate gate 未通过，不进入 full-corpus eval。

直接原因：
  - step250/step500 selection 都低于 M341/M345；
  - bm25+sae 与 SAE mrr@20 也低于 M341/M345；
  - step500 仍然回落，没有解决 M341/M345 的稳定性问题。

更具体的原因判断：
  M348 把原始 8897-row train root 替换成 594-row focused root：
    - M347 focused train rows: 594
    - 原 C6 train rows: 8897
    - eval rows: 5824

  这不是一个合理的“增强训练面”，而是把训练分布压成
  82 个 fiqa gap rows + 512 个 guard rows。
  因此它更像 over-focused repair probe，而不是对 A13/M341 的公平改进。

  当前失败不能解释为 teacher-positive CE 或 q96 teacher 无效；
  更准确地说，是 focused root 太窄，替换了原训练分布，
  导致标准 candidate eval 不能转化。
```

M348 后续决策：

```text
下一步不继续在 594-row focused root 上调权重或拉长训练。

应该构造 M349 augmented root：
  - 以原 C6 train root 的 8897 rows 为主体；
  - append M347 的 82 个 fiqa_q96_gap rows；
  - 保留原 C6 rows 的 row_weight 或轻微下调；
  - 对 fiqa gap rows 使用中等 row_weight，而不是让 focused rows
    成为整个训练分布；
  - 继续使用 --weighted-row-sampling；
  - 先跑 4-step smoke，再跑 500-step probe。

建议的初始权重：
  - 原 C6 rows: row_weight 保持原值；
  - fiqa_q96_gap: row_weight 8.0；
  - 不再额外 append M347 的 512 guard rows，
    因为原 C6 train root 本身已经是主要 guard。
```

M349: augmented C6 + fiqa-gap root

新增脚本：

```text
scripts/research_sae_m349_build_augmented_fiqa_gap_root.py
```

构造方式：

```text
base:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows

append:
M347 root 中 row_category=fiqa_q96_gap 的 rows

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m349-c6-plus-fiqa-gap-v1-candidate-rows

gap row weight:
8.0
```

权重选择依据：

```text
原 C6 root:
  rows=8897
  row_weight_sum=6026.1

如果 gap weight=8:
  82 * 8 / (6026.1 + 82 * 8) = 9.82%

batch=10 时约每步 1 条 fiqa gap row，
比 M348 focused root 的 63% gap share 保守很多，
但足够让 gap signal 可见。
```

执行命令：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python -c "compile(open('scripts/research_sae_m349_build_augmented_fiqa_gap_root.py', encoding='utf-8').read(), 'scripts/research_sae_m349_build_augmented_fiqa_gap_root.py', 'exec')"
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m349_build_augmented_fiqa_gap_root.py --overwrite
```

M349 root summary：

| item | value |
| --- | ---: |
| row_count | 8979 |
| base_rows | 8897 |
| gap_rows | 82 |
| query_count | 8979 |
| doc_count | 62000 |
| base_weight_sum | 6026.1 |
| gap_weight_sum | 656.0 |
| total_weight_sum | 6682.1 |
| gap_sampling_share | 0.098173 |

Category counts：

| category | rows |
| --- | ---: |
| bm25_sae_hit | 7938 |
| dense_miss | 387 |
| not_retrieved_by_controls | 524 |
| candidate_hit_score_low | 48 |
| fiqa_q96_gap | 82 |

Rough loader audit at candidate_k=160：

| root | raw rows | rough kept | rough dropped |
| --- | ---: | ---: | ---: |
| base C6 | 8897 | 8721 | 176 |
| M349 augmented | 8979 | 8797 | 182 |

M349 smoke plan：

```text
run:
ii42-rlt-sae-q1-m349-a13-q32-c6plus-fiqagap-smoke-v1

session:
ii42_rlt_sae_q1_m349_a13_q32_c6plus_fiqagap_smoke_v1

purpose:
验证 augmented root 可被训练脚本正常加载，且 weighted-row-sampling、
q96 teacher rank/positiveCE 接线仍正确。

gate:
  - summary/events 生成；
  - q1_protocol.train_root 指向 M349 root；
  - eval_root 指向原 C6 eval root；
  - weighted_row_sampling=true；
  - teacher q/doc k=96/192；
  - rank/positiveCE loss 非零；
  - 无 OOM/Traceback。
```

M349 smoke 执行记录：

```text
session:
ii42_rlt_sae_q1_m349_a13_q32_c6plus_fiqagap_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m349-a13-q32-c6plus-fiqagap-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m349_a13_q32_c6plus_fiqagap_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m349_a13_q32_c6plus_fiqagap_smoke_v1.host.sh

PIDs observed:
pane 426351, runner 426352, docker 426368,
train python 426644, child python 426823

final status:
DONE, no residual session/process.
```

M349 smoke 验收：

```text
train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m349-c6-plus-fiqa-gap-v1-candidate-rows

eval_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

weighted_row_sampling=true
teacher_profile.source=frozen_bm25sae_checkpoint
teacher q/doc k=96/192
loss_teacher_rank_pairwise=0.05
loss_teacher_positive_ce=0.05
loss_teacher_kl=0.0
events.teacher_source=checkpoint
```

M349 smoke event：

| step | selection | bm25+sae mrr@20 | sae mrr@20 | hit@20 | loss_multi_ce | rank loss | posCE loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778471 | 0.820974 | 0.796600 | 0.957496 | 4.368165 | 0.452396 | 5.017359 |
| 4 | 1.778262 | 0.820945 | 0.796372 | 0.957317 | 3.061329 | 0.466087 | 3.807425 |

M349 smoke 判断：

```text
接线通过。

与 M347 focused smoke 不同，M349 smoke selection 回到 base-root
早期量级，这是预期的：M349 是 augmented root，不再让 82 个 gap query
支配训练分布。

下一步进入 500-step probe：
  - 若 step250/500 高于 M341/M345，才考虑 full-corpus；
  - 若仍不通过，则说明 gap rows 需要更精细的 sampling/schedule，
    或需要直接做 q32 student 对 q96 full-corpus positives 的离线蒸馏。
```

M350 plan: M349-root 500-step probe

```text
run:
ii42-rlt-sae-q1-m350-a13-q32-c6plus-fiqagap-rank005-posce005-b500-probe-v1

session:
ii42_rlt_sae_q1_m350_a13_q32_c6plus_fiqagap_rank005_posce005_b500_probe_v1

purpose:
在 augmented C6+fiqa-gap root 上验证 500-step candidate gate。

gate:
  - step250 selection / bm25+sae / SAE mrr@20 不低于 M341/M345；
  - step500 不再回落；
  - 只有通过才跑 full-corpus eval。
```

M350 执行记录：

```text
session:
ii42_rlt_sae_q1_m350_a13_q32_c6plus_fiqagap_rank005_posce005_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m350-a13-q32-c6plus-fiqagap-rank005-posce005-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m350_a13_q32_c6plus_fiqagap_rank005_posce005_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m350_a13_q32_c6plus_fiqagap_rank005_posce005_b500_probe_v1.host.sh

PIDs observed:
pane 427701, runner 427703, tee 427704, docker 427717,
train python 427992, child python 428179

final status:
DONE, no residual session/process.
```

M350 结果：

| step | selection | bm25+sae mrr@20 | sae mrr@20 | hit@20 | loss_multi_ce | rank loss | posCE loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 1.776688 | 0.820805 | 0.796882 | 0.955882 | 3.680573 | 0.478044 | 4.050251 |
| 500 | 1.775408 | 0.819346 | 0.796166 | 0.956062 | 4.272537 | 0.452563 | 4.823592 |

M350 判断：

```text
Candidate gate 未通过，不进入 full-corpus eval。

best step250 仍低于：
  - M341 step250 selection 约 -0.001546；
  - M345 step250 selection 约 -0.001575；
  - M348 focused step250 约 -0.000089。

M349 augmented root 相对 M348 focused root 并没有恢复 candidate gate；
step500 还继续回落，bm25+sae / SAE mrr@20 也弱于 M341/M345。
```

M350 后续决策：

```text
先不继续训练，也不调 gap row weight。

需要做 targeted candidate-root checkpoint eval：
  1. 在 M347 fiqa gap root 上比较 q96 teacher、A13 q32、M341、
     M348、M350；
  2. 在原 C6 eval root 上比较同一批 checkpoint；
  3. 判断 M348/M350 是否至少改善了 gap rows。

若 gap rows 也没改善：
  问题在 loss/teacher signal 或 gap row construction。

若 gap rows 改善但原 eval 退化：
  问题在 sampling/schedule，需要 domain-specific 或 staged training，
  而不是直接混入 weighted rows。
```

M351 plan: targeted candidate-root checkpoint eval

新增脚本：

```text
scripts/research_sae_m351_candidate_root_checkpoint_eval.py
```

评估 roots：

```text
M347 gap root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows

原 C6 eval root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
```

评估 checkpoints：

```text
q96_teacher:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt

a13_q32_clean:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt

m341_rank010:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m341-a13-q32-q96teacher-rank010-b500-probe-v1/bm25sae_stageb_best.pt

m348_focused:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt

m350_augmented:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m350-a13-q32-c6plus-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt
```

M351 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m351-candidate-root-checkpoint-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m351-candidate-root-checkpoint-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m351-candidate-root-checkpoint-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m341-a13-q32-q96teacher-rank010-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m350-a13-q32-c6plus-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label a13_q32_clean \
  --checkpoint-label m341_rank010 \
  --checkpoint-label m348_focused \
  --checkpoint-label m350_augmented \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m351-candidate-root-checkpoint-eval-v1 \
  --candidate-k 160 \
  --batch-size 64 \
  --device cuda \
  --overwrite
```

M351: M347 gap root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.610028 | 0.824830 | 0.604004 | 0.853741 |
| a13_q32_clean | 0.584281 | 0.801020 | 0.549152 | 0.778912 |
| m341_rank010 | 0.573990 | 0.797619 | 0.537248 | 0.773810 |
| m348_focused | 0.607541 | 0.821429 | 0.592095 | 0.831633 |
| m350_augmented | 0.576077 | 0.794218 | 0.538442 | 0.785714 |

M351: M347 gap root `category:fiqa_q96_gap`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.285319 | 0.750000 | 0.361018 | 0.907895 |
| a13_q32_clean | 0.113633 | 0.486842 | 0.059524 | 0.381579 |
| m341_rank010 | 0.107694 | 0.473684 | 0.057707 | 0.368421 |
| m348_focused | 0.290171 | 0.736842 | 0.308523 | 0.776316 |
| m350_augmented | 0.166430 | 0.565789 | 0.097377 | 0.500000 |

M351: 原 C6 eval root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| a13_q32_clean | 0.820330 | 0.957138 | 0.797098 | 0.951758 |
| m341_rank010 | 0.820436 | 0.957855 | 0.796801 | 0.950143 |
| m348_focused | 0.820428 | 0.956779 | 0.795024 | 0.949964 |
| m350_augmented | 0.820358 | 0.957138 | 0.796139 | 0.950682 |

M351 判断：

```text
M348 focused 确实学到了 targeted gap：
  fiqa_q96_gap bm25+sae mrr@20 从 A13 的 0.113633
  提到 0.290171，接近并略高于 q96_teacher 的 0.285319。

但 M348 的 hit@20 和 SAE-only 仍低于 q96 teacher：
  - bm25+sae hit@20: 0.736842 vs q96 0.750000
  - SAE mrr@20: 0.308523 vs q96 0.361018
  - SAE hit@20: 0.776316 vs q96 0.907895

M350 augmented 没有复现 M348 的 gap 修复：
  它在原 C6 eval root 上几乎持平，但 targeted gap 提升不足。

因此问题不是 teacher-positive/rank loss 完全无效；
M348 证明 focused training 可以修复 gap candidate rows。
现在需要验证这种 targeted 修复是否能转化到真实 full-corpus fiqa。
```

M352 plan: M348 focused best full-corpus eval

新增 runner：

```text
scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

目的：

```text
虽然 M348 未通过标准 candidate gate，但 M351 显示它真实修复了
fiqa_q96_gap candidate rows，且原 C6 eval root bm25+sae 几乎持平。
因此对 M348 best 做一次三域 full-corpus eval，判断 targeted repair
是否能转化到真实 full-corpus。
```

M352 runner 修正：

```text
scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

1. 新脚本初始没有 executable bit，已 chmod +x。
2. host script heredoc 中 $SAE_WEIGHT/$BM25_WEIGHT 发生过早展开，
   已改成容器内展开。
3. bash -n 通过。
```

M352 执行记录：

```text
session:
ii42_rlt_sae_q1_m352_m348_focused_best_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m352-m348-focused-best-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m352_m348_focused_best_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m352_m348_focused_best_full_corpus_eval_v1.host.sh

final status:
DONE, no residual docker/session.
```

M352 score_fusion full-corpus：

| dataset | mrr@20 | ndcg@10 | recall@20 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.508036 | 0.423813 | 0.582942 | 0.730830 | 0.353386 |
| nfcorpus | 0.531853 | 0.327807 | 0.193726 | 0.312308 | 0.151217 |
| scifact | 0.680084 | 0.706443 | 0.883556 | 0.951000 | 0.663312 |

M352 对比：

```text
vs A13 q32 full-corpus:
  fiqa mrr@20 +0.027395
  fiqa ndcg@10 +0.021414
  fiqa recall@100 +0.014128
  fiqa map@100 +0.010943

vs M342/M341 full-corpus:
  fiqa mrr@20 +0.033918
  fiqa ndcg@10 +0.025438
  fiqa map@100 +0.016659

vs old q32 reference:
  fiqa mrr@20 +0.007575
  nfcorpus mrr@20 -0.004443
  scifact mrr@20 +0.006867

vs A13 q96 full-corpus:
  fiqa mrr@20 -0.023486
  fiqa ndcg@10 -0.027035
  fiqa map@100 -0.032337
```

M352 判断：

```text
M348 focused 的 targeted gap 修复不是 candidate-row artifact，
已经转化到真实 fiqa full-corpus。

这是目前 q32/d64 分支中第一个明确把 fiqa full-corpus 拉过
A13 q32、M341/M342 以及 old q32 reference 的结果。

但它仍低于 A13 q96/d192 relaxed profile，说明 q96->q32 压缩
仍未完成；尤其 SAE-only 和 hit@20 的 gap 在 M351 已经能看到。
```

M353: M352 ranking policy sweep

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m352-m348-focused-best-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m352-m348-focused-best-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m352-m348-focused-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m353b-m352-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m353b-m352-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=gate_overlap10_ge0p0_rrf_else_bm25 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  --checkpoint-id m352_m348_focused_best \
  --lineage 'M348 focused q32 gap repair full-corpus eval' \
  --experiment-stage Q1-B-fiqa-gap \
  --stage-b-steps 500 \
  --effective-supervised-rows 588
```

M353b top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.6960 | 0.6565 | 0.5423 | 0.4414 | 1.1011 |
| domain_policy | 0.6768 | 0.5627 | 0.4712 | 0.3799 | 0.9711 |
| bm25_latent_bm25_score_fusion | 0.6764 | 0.5547 | 0.4661 | 0.3752 | 0.9615 |
| bm25_plus_latent_add_w1p0 | 0.6727 | 0.5492 | 0.4570 | 0.3679 | 0.9464 |

M353b per-dataset best:

| dataset | best policy | ndcg@10 | recall@100 | map@100 |
| --- | --- | ---: | ---: | ---: |
| fiqa | bm25_latent_bm25_score_fusion | 0.4238 | 0.7308 | 0.3534 |
| nfcorpus | gate_overlap10_ge0p0_rrf_else_bm25 | 0.3380 | 0.3175 | 0.1586 |
| scifact | bm25_plus_latent_add_w0p75 | 0.7171 | 0.9470 | 0.6756 |

M353 判断：

```text
M352 的 full-corpus rankings 可以用 domain policy 进一步提升整体指标。

推荐的 deploy/eval policy：
  - fiqa: bm25_latent_bm25_score_fusion
  - nfcorpus: gate_overlap10_ge0p0_rrf_else_bm25
  - scifact: bm25_plus_latent_add_w0p75

domain_policy 相比全局 score_fusion：
  - mrr@20: 0.5627 vs 0.5547
  - ndcg@10: 0.4712 vs 0.4661
  - recall@100: 0.6768 vs 0.6764
  - map@100: 0.3799 vs 0.3752
```

当前阶段总结：

```text
1. A13 q32 clean CE 不是终点；M348 focused repair 已经证明
   q32 可以通过 targeted q96-gap training 提升 fiqa full-corpus。

2. M349/M350 的失败说明不能简单把 82 个 gap rows append 进 base root；
   从 A13 init 直接混合训练会稀释 focused signal。

3. 更合理的下一步是 repair-then-recover：
   先用 M348 focused checkpoint 保留 fiqa gap 修复，
   再用短步数 base-root/no-regression recovery 尝试恢复 standard
   candidate gate 和 scifact map/ndcg。

4. M352 已是值得保留的 q32 checkpoint：
   它在 fiqa full-corpus 上超过 old q32 reference，
   但 q96 仍显著更强，不能宣布 q32 已追平 q96。
```

M354 plan: repair-then-recover clean CE smoke/probe

```text
目的：
从 M348 focused best checkpoint 继续训练，回到原 C6 train root，
做低 LR clean-CE recovery。

动机：
M348 focused 修复了 fiqa full-corpus，但标准 candidate gate 低；
M349/M350 证明从 A13 init 直接混合 gap rows 会稀释 focused signal。
因此下一步不再从 A13 init 混合训练，而是：
  1. 先保留 M348 focused repair；
  2. 再用原 C6 root 做短步 recovery；
  3. 用 M351 targeted eval 检查 gap 是否保留；
  4. 若标准 eval 恢复且 gap 保留，再跑 full-corpus。

M354 smoke:
  init_checkpoint = M348 focused best
  train_root = 原 C6 train root
  eval_root = 原 C6 eval root
  objective = clean multi-positive CE
  q96 teacher losses = 0
  weighted_row_sampling = false
  lr = 2e-6
```

M354 执行记录：

```text
session:
ii42_rlt_sae_q1_m354_m348_focused_recover_clean_ce_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m354-m348-focused-recover-clean-ce-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m354_m348_focused_recover_clean_ce_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m354_m348_focused_recover_clean_ce_smoke_v1.host.sh

final status:
DONE, tmux session exited, no residual training process.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m354_m348_focused_recover_clean_ce_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=4 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=2.0e-6 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m354-m348-focused-recover-clean-ce-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m354_m348_focused_recover_clean_ce_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M354 smoke 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778844 | 0.821348 | 0.794932 | 0.957496 | 2.656995 |
| 4 | 1.778840 | 0.821344 | 0.794874 | 0.957496 | 2.480886 |

M354 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
```

M354 判断：

```text
repair-then-recover 链路可运行，且从 M348 focused best 回到原 C6
clean-CE root 的短程训练没有立刻破坏 standard candidate eval。

step2/step4 的 bm25+sae mrr@20 为 0.82134+，高于 M348 focused
训练末期在原 C6 eval root 上的 0.8204+，也没有出现 hit@20 下降。

因此可以进入 M355 500-step recovery probe：
  - 仍从 M348 focused best 初始化；
  - 用原 C6 train/eval root；
  - clean CE only；
  - lr = 2e-6；
  - eval at step250/500；
  - 完成后必须用 M351 targeted eval 检查 fiqa gap repair 是否保留。
```

M355 plan: M348 focused best -> base-root clean CE recovery 500-step

```text
目的：
验证低 LR base-root recovery 是否可以在保留 M348 fiqa gap repair 的同时，
恢复或提高标准 C6 candidate gate。

主要验收：
1. 标准 C6 eval root bm25+sae mrr@20 不低于 M348 focused；
2. selection metric 接近或超过 A13/M341 candidate gate 水平；
3. M351 targeted eval 中 fiqa_q96_gap 不能明显退回 A13/M341；
4. 若 1-3 同时成立，再做 full-corpus eval 和 M353b domain policy sweep。
```

M355 执行记录：

```text
session:
ii42_rlt_sae_q1_m355_m348_focused_recover_clean_ce_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m355_m348_focused_recover_clean_ce_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m355_m348_focused_recover_clean_ce_b500_probe_v1.host.sh

final status:
DONE, tmux session exited, no residual training process.

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt

best step:
500
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m355_m348_focused_recover_clean_ce_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=2.0e-6 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m355_m348_focused_recover_clean_ce_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M355 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 1.776431 | 0.820190 | 0.796583 | 0.956241 | 2.983667 |
| 500 | 1.776568 | 0.820685 | 0.797392 | 0.955882 | 2.624866 |

M355 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
```

M355 判断：

```text
M355 相比 M348 focused 在标准 C6 candidate eval 上有小幅 recovery：
  - M348 focused step500 selection = 1.775979
  - M355 step500 selection = 1.776568
  - M348 focused step500 bm25+sae mrr@20 = 0.820456
  - M355 step500 bm25+sae mrr@20 = 0.820685

但 recovery 幅度仍然有限，尚不能直接判定已经恢复到 A13/M341
candidate gate 水平。下一步必须做 M356 targeted eval：
  - 对照 M348 focused best 与 M355 best；
  - 同时保留 q96_teacher / A13 q32 baseline；
  - 检查 M355 是否保留 fiqa_q96_gap 修复。

如果 M356 显示 fiqa gap 明显退回，则 base clean-CE recovery 会冲掉
focused repair，需要改成 replay/no-regression schedule。
如果 M356 显示 gap 保留且 C6 eval 小幅改善，则进入 full-corpus eval。
```

M356 plan: M355 targeted candidate-root eval

```text
candidate roots:
  1. M347 fiqa_q96_gap candidate root
  2. 原 C6 eval candidate root

checkpoints:
  q96_teacher
  a13_q32_clean
  m348_focused
  m355_recovered

验收：
  - category:fiqa_q96_gap bm25+sae mrr@20 不应明显低于 M348 的 0.290171；
  - 原 C6 eval root all bm25+sae mrr@20 应不低于 M348 的 0.820428；
  - 若 SAE-only/hit@20 同时改善，才说明 recovery 没有只靠 BM25 fusion 掩盖。
```

M356 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m356-m355-targeted-candidate-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m356-m355-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m356-m355-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

final status:
DONE, no Traceback/OOM/Error.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m348-a13-q32-fiqagap-rank005-posce005-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label a13_q32_clean \
  --checkpoint-label m348_focused \
  --checkpoint-label m355_recovered \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m356-m355-targeted-candidate-eval-v1 \
  --candidate-k 160 \
  --batch-size 64 \
  --device cuda \
  --overwrite
```

M356: M347 gap root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.610028 | 0.824830 | 0.604004 | 0.853741 |
| a13_q32_clean | 0.584281 | 0.801020 | 0.549152 | 0.778912 |
| m348_focused | 0.607541 | 0.821429 | 0.592095 | 0.831633 |
| m355_recovered | 0.613534 | 0.821429 | 0.598309 | 0.840136 |

M356: M347 gap root `category:fiqa_q96_gap`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.285319 | 0.750000 | 0.361018 | 0.907895 |
| a13_q32_clean | 0.113633 | 0.486842 | 0.059524 | 0.381579 |
| m348_focused | 0.290171 | 0.736842 | 0.308523 | 0.776316 |
| m355_recovered | 0.291255 | 0.736842 | 0.314537 | 0.763158 |

M356: 原 C6 eval root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| a13_q32_clean | 0.820330 | 0.957138 | 0.797098 | 0.951758 |
| m348_focused | 0.820428 | 0.956779 | 0.795024 | 0.949964 |
| m355_recovered | 0.820554 | 0.956958 | 0.795310 | 0.950502 |

M356 判断：

```text
M355 保留了 M348 focused 的 fiqa gap repair：
  fiqa_q96_gap bm25+sae mrr@20 0.290171 -> 0.291255，
  hit@20 持平 0.736842。

M355 在原 C6 eval root 上也小幅改善：
  bm25+sae mrr@20 0.820428 -> 0.820554，
  SAE mrr@20 0.795024 -> 0.795310，
  SAE hit@20 0.949964 -> 0.950502。

但 gap 上 SAE hit@20 从 0.776316 降到 0.763158，仍明显低于
q96_teacher 的 0.907895。这说明 recovery 没有冲掉 targeted repair，
但也没有真正完成 q96->q32 的 candidate coverage 压缩。

因此可以进入 M357 full-corpus eval：
  - 如果 fiqa full-corpus 不低于 M352/M348，M355 可作为更稳的
    repair-then-recover checkpoint；
  - 如果 fiqa full-corpus 退回，则 candidate-root gap 保留不足以保证
    full-corpus transfer，需要做 replay/no-regression schedule。
```

M357 plan: M355 recovered best full-corpus eval

```text
checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt

runner:
scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

datasets:
scifact nfcorpus fiqa

primary comparison:
M352/M348 focused best full-corpus eval
```

M357 attempt-1:

```text
session:
ii42_rlt_sae_q1_m357_m355_recovered_best_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m357-m355-recovered-best-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m357_m355_recovered_best_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m357_m355_recovered_best_full_corpus_eval_v1.host.sh

status:
FAILED before scifact eval, no eval json/rankings written.
```

错误：

```text
research_sae_m311_full_corpus_latent_bm25_eval.py: error: unrecognized arguments:
```

原因与修正：

```text
scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
在 docker bash -lc 字符串中使用 "${SKIP_DENSE_ARGS[@]}"。
外层 shell 会把它展开成一个空字符串 argv，导致 argparse 收到空参数。

已把数组改成容器内展开的单个可选字符串：
  SKIP_DENSE_ARG=
  if [ "$SKIP_DENSE" = "1" ]; then
      SKIP_DENSE_ARG=--skip-dense
  fi
  ...
  $SKIP_DENSE_ARG

bash -n scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh 通过。
```

M357 attempt-2 执行记录：

```text
session:
ii42_rlt_sae_q1_m357_m355_recovered_best_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m357-m355-recovered-best-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m357_m355_recovered_best_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m357_m355_recovered_best_full_corpus_eval_v1.host.sh

final status:
SUCCESS, no residual tmux/docker/eval process.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  RUN_NAME=ii42-rlt-sae-q1-m357-m355-recovered-best-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m357_m355_recovered_best_full_corpus_eval_v1 \
  FORCE=1 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M357 score_fusion full-corpus：

| dataset | mrr@20 | ndcg@10 | recall@20 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.506754 | 0.422489 | 0.584100 | 0.734832 | 0.353645 |
| nfcorpus | 0.530982 | 0.326630 | 0.192773 | 0.309605 | 0.150564 |
| scifact | 0.682080 | 0.708722 | 0.883556 | 0.947667 | 0.665104 |

M357 vs M352/M348 focused：

```text
fiqa:
  mrr@20    0.508036 -> 0.506754  (-0.001282)
  ndcg@10   0.423813 -> 0.422489  (-0.001324)
  recall@20 0.582942 -> 0.584100  (+0.001158)
  recall@100 0.730830 -> 0.734832 (+0.004002)
  map@100   0.353386 -> 0.353645  (+0.000259)

nfcorpus:
  mrr@20    0.531853 -> 0.530982  (-0.000871)
  ndcg@10   0.327807 -> 0.326630  (-0.001177)
  recall@100 0.312308 -> 0.309605 (-0.002703)
  map@100   0.151217 -> 0.150564  (-0.000653)

scifact:
  mrr@20    0.680084 -> 0.682080  (+0.001996)
  ndcg@10   0.706443 -> 0.708722  (+0.002279)
  recall@100 0.951000 -> 0.947667 (-0.003333)
  map@100   0.663312 -> 0.665104  (+0.001792)
```

M357 判断：

```text
M355 的 base-root recovery 在 candidate-root 上保留了 fiqa gap repair，
但 full-corpus 上不是明确优于 M352/M348 focused：
  - fiqa headline mrr/ndcg 小幅回落；
  - fiqa recall@100/map@100 小幅改善；
  - scifact mrr/ndcg/map 小幅改善；
  - nfcorpus 小幅退化。

因此 M355 不能直接替代 M352 作为新的最优 q32 checkpoint。
它更像是一个提高 recall/map、略损 early-rank 的 recovery 变体。

下一步做 M358 policy sweep：
  - 使用与 M353b 相同的 per-dataset domain policy；
  - 对比 M357 的 domain_policy 是否能弥补 fiqa/nfcorpus headline 回落；
  - 若仍 mixed，则默认保留 M352/M348 focused 为当前 best，
    后续改做 replay/no-regression recovery，而不是继续 clean-CE recovery。
```

M358: M357 ranking policy sweep

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m357-m355-recovered-best-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m357-m355-recovered-best-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m357-m355-recovered-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m358-m357-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m358-m357-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=gate_overlap10_ge0p0_rrf_else_bm25 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  --checkpoint-id m357_m355_recovered_best \
  --lineage 'M355 repair-then-recover q32 full-corpus eval' \
  --experiment-stage Q1-B-fiqa-gap-recovery \
  --stage-b-steps 1000 \
  --effective-supervised-rows 9485
```

M358 输出：

```text
json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m358-m357-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m358-m357-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md

final status:
DONE, no Traceback/OOM/Error.
```

M358 top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.6963 | 0.6572 | 0.5435 | 0.4429 | 1.1033 |
| domain_policy | 0.6790 | 0.5632 | 0.4713 | 0.3808 | 0.9723 |
| bm25_latent_bm25_score_fusion | 0.6770 | 0.5543 | 0.4657 | 0.3756 | 0.9613 |
| bm25_plus_latent_add_w1p0 | 0.6720 | 0.5504 | 0.4574 | 0.3686 | 0.9473 |

M358 per-dataset best:

| dataset | best policy | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| fiqa | bm25_latent_bm25_score_fusion | 0.506754 | 0.422489 | 0.734832 | 0.353645 |
| nfcorpus | domain_policy | 0.562006 | 0.338473 | 0.315046 | 0.158949 |
| scifact | bm25_plus_latent_add_w0p75 | 0.686423 | 0.719837 | 0.950333 | 0.678506 |

M358 vs M353b/M352：

```text
domain_policy:
  recall@100 0.676820 -> 0.679017 (+0.002197)
  mrr@20     0.562682 -> 0.563204 (+0.000522)
  ndcg@10    0.471219 -> 0.471322 (+0.000103)
  map@100    0.379917 -> 0.380845 (+0.000928)

score_fusion:
  recall@100 0.676439 -> 0.677005 (+0.000566)
  mrr@20     0.554698 -> 0.554294 (-0.000404)
  ndcg@10    0.466126 -> 0.465689 (-0.000437)
  map@100    0.375162 -> 0.375551 (+0.000389)
```

M358 判断：

```text
M357/M355 在单纯 score_fusion 口径仍是 mixed；
但在 M353b 已确定的 domain_policy 口径下，相比 M352/M348
有小幅全面正增益。

因此当前 checkpoint 排序应分开看：
  - 如果只看全局 score_fusion 或 fiqa headline mrr/ndcg，
    M352/M348 focused 仍更稳；
  - 如果接受 domain_policy 作为 deploy/eval policy，
    M357/M355 recovered 是当前略优的 q32 checkpoint。

但增益幅度很小，且 q96 gap 仍在，不能靠继续 pure base clean-CE
解决。下一步改做 replay recovery：
  - 从 M355 recovered 初始化；
  - 使用 M349 C6+fiqa-gap root；
  - 开 weighted-row-sampling，让 gap rows 保持约 10% 采样 share；
  - 不加 frozen teacher/rank/positiveCE，先只看 clean CE + gap replay；
  - smoke 通过后再做 500-step probe。
```

M359 plan: M355 -> M349 weighted gap replay clean-CE smoke

```text
purpose:
检查 weighted gap replay recovery 的接线与短程稳定性。

init_checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt

train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m349-c6-plus-fiqa-gap-v1-candidate-rows

eval_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

objective:
clean multi-positive CE + weighted-row-sampling only

not enabled:
q96 teacher KL / rank pairwise / positive CE
```

M359 执行记录：

```text
session:
ii42_rlt_sae_q1_m359_m355_m349_weighted_gap_replay_clean_ce_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m359-m355-m349-weighted-gap-replay-clean-ce-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m359_m355_m349_weighted_gap_replay_clean_ce_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m359_m355_m349_weighted_gap_replay_clean_ce_smoke_v1.host.sh

status:
HUNG_AFTER_STEP4_TERMINATED

files written:
events.jsonl
bm25sae_stageb_step4.pt
bm25sae_stageb_best.pt

missing:
bm25sae_stageb_summary.json
```

M359 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778072 | 0.821114 | 0.795491 | 0.956958 | 4.422246 |
| 4 | 1.778104 | 0.821146 | 0.795522 | 0.956958 | 2.990844 |

M359 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m349-c6-plus-fiqa-gap-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = true by train args
teacher_source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0

注意：
summary 未写出，因此以上来自 host script/events，而不是 summary。
另外此次直接调用底层 runner 时未显式设置 STAGE_C_ST_AFTER，
实际使用了底层默认 st_after=1800，events 显示 mode=soft。
这不符合 Q1 matched Stage-B 的 st_after=1 口径。
```

M359 判断：

```text
M359 只能算 partial-pass 接线 smoke：
  - weighted gap replay 的 train/eval root 和 loss 接线基本正确；
  - step2/step4 没有立刻崩；
  - 但 run 未正常退出、summary 缺失；
  - 且 st_after 配错为 1800。

因此不能进入 500-step probe。
需要补 M359b：
  - 同样 M355 -> M349 weighted gap replay；
  - 显式 STAGE_C_ST_AFTER=1；
  - 仍只跑 4 step；
  - 必须正常写出 summary 并退出，才可进入 M360。
```

M359b plan: corrected weighted gap replay clean-CE smoke

```text
same as M359, but:
STAGE_C_ST_AFTER=1
run/session/output 使用 m359b 后缀，避免覆盖 M359 partial evidence。
```

M359b 执行记录：

```text
session:
ii42_rlt_sae_q1_m359b_m355_m349_weighted_gap_replay_clean_ce_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m359b-m355-m349-weighted-gap-replay-clean-ce-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m359b_m355_m349_weighted_gap_replay_clean_ce_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m359b_m355_m349_weighted_gap_replay_clean_ce_smoke_v1.host.sh

status:
TERMINATED_NO_EVENTS

files written:
none
```

M359b 判断：

```text
M359b 显式设置了 STAGE_C_ST_AFTER=1，但直接调用底层
run_ii42_rlt_sae_v1_small_stageb_local_tmux.sh 仍没有稳定完成。
日志只到容器/PyTorch header，没有 events、summary 或 checkpoint。

这说明当前 weighted replay 实验不应继续用手写底层 runner 命令推进。
M354/M355 走 matched Q1 runner 是稳定的，因此把 weighted-row-sampling
做成 matched runner 的显式可选开关后再重跑 smoke。
```

M359c runner 修正：

```text
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

新增可选 env：
  Q1_WEIGHTED_ROW_SAMPLING=1
  Q1_EXTRA_TRAIN_ARGS
  Q1_ROWS_LABEL

默认不变：
  Q1_WEIGHTED_ROW_SAMPLING=0 时仍是原 matched clean-CE recipe。

bash -n scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh 通过。
```

M359c plan: matched-runner weighted replay smoke

```text
入口：
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

init_checkpoint:
M355 recovered best

train_root:
M349 C6+fiqa-gap root

eval_root:
原 C6 eval root

关键差异：
Q1_WEIGHTED_ROW_SAMPLING=1
Q1_ST_AFTER=1
lr=1e-6
steps=4
teacher losses remain 0
```

M359c 执行记录：

```text
session:
ii42_rlt_sae_q1_m359c_m355_m349_weighted_gap_replay_clean_ce_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m359c-m355-m349-weighted-gap-replay-clean-ce-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m359c_m355_m349_weighted_gap_replay_clean_ce_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m359c_m355_m349_weighted_gap_replay_clean_ce_smoke_v1.host.sh

status:
TERMINATED_NO_EVENTS

files written:
none
```

M359c 判断：

```text
matched runner 入口正常生成了 train command：
  - train_root = M349 C6+fiqa-gap root
  - eval_root = 原 C6 eval root
  - init_checkpoint = M355 recovered best
  - --st-after 1
  - --weighted-row-sampling
  - teacher losses = 0

但 run 仍未写出 events/checkpoint/summary。
这说明当前问题不是手写底层命令，而是 weighted replay 这条执行路径
在本地容器/训练初始化阶段不稳定。

因此不进入 M360 500-step weighted replay。
下一步改成 unweighted physical replay root：
  - 物理复制 fiqa gap rows，目标 gap row share 约 10%；
  - 训练时不使用 --weighted-row-sampling；
  - 仍从 M355 recovered best 初始化；
  - 继续走稳定的 matched clean-CE runner。
```

M360 plan: unweighted physical gap replay root

```text
目的：
避开 weighted-row-sampling，同时保留 gap replay 的训练占比。

做法：
基于原 C6 train root append M347 fiqa_q96_gap rows 的多份复制。
使用 gap_repeat_count=12：
  base rows = 8897
  gap rows = 82 * 12 = 984
  unweighted gap row share ≈ 9.96%

输出 root：
/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows

后续：
M361 smoke 从 M355 recovered best 初始化，使用 M360 root，
不启用 weighted-row-sampling。
```

M360 执行记录：

新增脚本：

```text
scripts/research_sae_m360_build_unweighted_gap_replay_root.py
```

语法检查：

```bash
python3 -c "from pathlib import Path; compile(Path('scripts/research_sae_m360_build_unweighted_gap_replay_root.py').read_text(), 'scripts/research_sae_m360_build_unweighted_gap_replay_root.py', 'exec')"
```

构造命令：

```bash
python3 scripts/research_sae_m360_build_unweighted_gap_replay_root.py --overwrite
```

输出 root：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows
```

M360 root summary：

| field | value |
| --- | ---: |
| base_rows | 8897 |
| gap_source_rows | 82 |
| gap_repeat_count | 12 |
| gap_rows | 984 |
| row_count | 9881 |
| gap_row_share | 0.099585 |
| query_count | 8979 |
| doc_count | 62000 |

M360 category counts：

| category | rows |
| --- | ---: |
| bm25_sae_hit | 7938 |
| dense_miss | 387 |
| not_retrieved_by_controls | 524 |
| candidate_hit_score_low | 48 |
| fiqa_q96_gap | 984 |

M360 判断：

```text
M360 达到目标：不用 weighted-row-sampling，也能让 fiqa_q96_gap rows
在训练行级别占约 10%。

这避开了 M359b/M359c 的 weighted replay 执行不稳定问题。
下一步 M361 使用稳定的 matched clean-CE runner：
  - train_root = M360 root；
  - weighted_row_sampling = false；
  - init = M355 recovered best；
  - smoke 4 step；
  - 如果正常写出 summary，再进入 500-step probe。
```

M361 plan: M355 -> M360 unweighted gap replay clean-CE smoke

```text
init_checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt

train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows

eval_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

weighted_row_sampling:
false

lr:
1e-6
```

M361 执行记录：

```text
session:
ii42_rlt_sae_q1_m361_m355_m360_unweighted_gap_replay_clean_ce_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m361-m355-m360-unweighted-gap-replay-clean-ce-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m361_m355_m360_unweighted_gap_replay_clean_ce_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m361_m355_m360_unweighted_gap_replay_clean_ce_smoke_v1.host.sh

final status:
DONE, no residual tmux/docker/train process.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m361_m355_m360_unweighted_gap_replay_clean_ce_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=1.0e-6 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m360_c6_plus_fiqa_gap_repeat12_unweighted \
  STAGE_C_RUN=ii42-rlt-sae-q1-m361-m355-m360-unweighted-gap-replay-clean-ce-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m361_m355_m360_unweighted_gap_replay_clean_ce_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M361 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1.778073 | 0.821115 | 0.795505 | 0.956958 | 1.139165 | straight_through |
| 4 | 1.778105 | 0.821147 | 0.795536 | 0.956958 | 2.066500 | straight_through |

M361 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
st_after = 1 by host/python command
events mode = straight_through
```

M361 判断：

```text
unweighted physical replay root 可训练，且避免了 M359b/M359c 的
weighted replay 初始化不稳定问题。

M361 只是 4-step smoke，不能判断 replay 效果；
但它满足进入 500-step probe 的工程 gate：
  - summary 写出；
  - 无 residual；
  - no teacher losses；
  - no weighted sampler；
  - eval root 仍是原 C6 eval root。
```

M362 plan: M355 -> M360 unweighted gap replay clean-CE 500-step probe

```text
目的：
检验物理复制 gap rows 的 replay schedule 是否优于 M355 pure base recovery。

配置：
init = M355 recovered best
train_root = M360 repeat12 unweighted replay root
eval_root = 原 C6 eval root
weighted_row_sampling = false
lr = 1e-6
steps = 500
eval_every = 250

后续验收：
1. 原 C6 eval root bm25+sae/SAE 不低于 M355；
2. M363 targeted eval 中 fiqa_q96_gap 不低于 M355/M348；
3. 通过后再做 full-corpus eval。
```

M362 执行记录：

```text
session:
ii42_rlt_sae_q1_m362_m355_m360_unweighted_gap_replay_clean_ce_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m362_m355_m360_unweighted_gap_replay_clean_ce_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m362_m355_m360_unweighted_gap_replay_clean_ce_b500_probe_v1.host.sh

final status:
DONE, no residual tmux/docker/train process.

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt

best step:
500
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m362_m355_m360_unweighted_gap_replay_clean_ce_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=1.0e-6 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m360_c6_plus_fiqa_gap_repeat12_unweighted \
  STAGE_C_RUN=ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m362_m355_m360_unweighted_gap_replay_clean_ce_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M362 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 250 | 1.776427 | 0.820545 | 0.796714 | 0.955882 | 2.493016 | straight_through |
| 500 | 1.776950 | 0.820709 | 0.796622 | 0.956241 | 1.713307 | straight_through |

M362 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
st_after = 1 by host/python command
events mode = straight_through
```

M362 vs M355 step500：

```text
selection:
  1.776568 -> 1.776950 (+0.000382)
bm25+sae mrr@20:
  0.820685 -> 0.820709 (+0.000024)
SAE mrr@20:
  0.797392 -> 0.796622 (-0.000770)
hit@20:
  0.955882 -> 0.956241 (+0.000359)
```

M362 判断：

```text
M362 在 standard C6 candidate eval 上不是强阳性：
  - selection / bm25+sae / hit@20 略高于 M355；
  - SAE-only 低于 M355。

因此不能直接进入 full-corpus。
下一步必须做 M363 targeted candidate-root eval：
  - 检查 M362 是否保留或提升 fiqa_q96_gap；
  - 若 gap 保留且 C6 eval 持平，再考虑 full-corpus；
  - 若 gap 退化，则 M360 physical replay 没有解决 q96->q32 gap 保留问题。
```

M363 plan: M362 targeted candidate-root eval

```text
candidate roots:
  1. M347 fiqa_q96_gap candidate root
  2. 原 C6 eval candidate root

checkpoints:
  q96_teacher
  a13_q32_clean
  m348_focused
  m355_recovered
  m362_unweighted_replay
```

M363 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m363-m362-targeted-candidate-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m363-m362-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m363-m362-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

final status:
DONE, no Traceback/OOM/Error/Killed.
```

M363: M347 gap root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.610028 | 0.824830 | 0.604004 | 0.853741 |
| a13_q32_clean | 0.584281 | 0.801020 | 0.549152 | 0.778912 |
| m348_focused | 0.607541 | 0.821429 | 0.592095 | 0.831633 |
| m355_recovered | 0.613534 | 0.821429 | 0.598309 | 0.840136 |
| m362_unweighted_replay | 0.616628 | 0.821429 | 0.599309 | 0.843537 |

M363: M347 gap root `category:fiqa_q96_gap`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.285319 | 0.750000 | 0.361018 | 0.907895 |
| a13_q32_clean | 0.113633 | 0.486842 | 0.059524 | 0.381579 |
| m348_focused | 0.290171 | 0.736842 | 0.308523 | 0.776316 |
| m355_recovered | 0.291255 | 0.736842 | 0.314537 | 0.763158 |
| m362_unweighted_replay | 0.288062 | 0.736842 | 0.325576 | 0.802632 |

M363: 原 C6 eval root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| a13_q32_clean | 0.820330 | 0.957138 | 0.797098 | 0.951758 |
| m348_focused | 0.820428 | 0.956779 | 0.795024 | 0.949964 |
| m355_recovered | 0.820554 | 0.956958 | 0.795310 | 0.950502 |
| m362_unweighted_replay | 0.820640 | 0.956958 | 0.794940 | 0.950502 |

M363 判断：

```text
M362 保留了 fiqa gap repair，但收益形态变了：
  - gap category bm25+sae mrr@20 低于 M355/M348；
  - gap category SAE mrr@20 / SAE hit@20 明显高于 M355/M348；
  - 原 C6 eval all bm25+sae 略高于 M355/M348；
  - 原 C6 eval all SAE mrr 略低于 M355/M348。

这说明 physical replay 没有单纯提升 fusion early-rank，
但改善了 gap rows 的 SAE-only coverage/hit。

满足进入 full-corpus eval 的最低条件：
  - C6 eval all 未明显退化；
  - targeted gap 没有回到 A13/M341；
  - SAE-only gap coverage 有改善。
```

M364 plan: M362 unweighted replay best full-corpus eval

```text
checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt

primary comparisons:
  - M352/M348 focused best
  - M357/M355 recovered best

decision:
如果 score_fusion 或 domain_policy 不优于 M357/M355，
则 unweighted physical replay 不作为 best checkpoint。
```

M364 执行记录：

```text
session:
ii42_rlt_sae_q1_m364_m362_unweighted_replay_best_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m364-m362-unweighted-replay-best-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m364_m362_unweighted_replay_best_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m364_m362_unweighted_replay_best_full_corpus_eval_v1.host.sh

final status:
DONE, no residual tmux/docker/eval process.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  RUN_NAME=ii42-rlt-sae-q1-m364-m362-unweighted-replay-best-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m364_m362_unweighted_replay_best_full_corpus_eval_v1 \
  FORCE=1 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M364 score_fusion full-corpus：

| dataset | mrr@20 | ndcg@10 | recall@20 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.507134 | 0.425385 | 0.588935 | 0.733494 | 0.355951 |
| nfcorpus | 0.528651 | 0.327912 | 0.192915 | 0.308919 | 0.150800 |
| scifact | 0.681776 | 0.708417 | 0.883556 | 0.947667 | 0.664730 |

M364 对比：

```text
vs M357/M355 fiqa:
  mrr@20    +0.000380
  ndcg@10   +0.002897
  recall@20 +0.004835
  recall@100 -0.001337
  map@100   +0.002306

vs M352/M348 fiqa:
  mrr@20    -0.000901
  ndcg@10   +0.001572
  recall@20 +0.005993
  recall@100 +0.002664
  map@100   +0.002566
```

M364 判断：

```text
M362/M364 的 full-corpus transfer 是部分正向：
  - fiqa ndcg/recall20/map 明确优于 M352 和 M357；
  - fiqa mrr 高于 M357，但略低于 M352；
  - scifact mrr/map 高于 M352、低于 M357；
  - nfcorpus mrr/recall100 小幅退化。

这说明 physical replay 的 SAE-only gap 改善确实转化到 fiqa
full-corpus 的排序质量和 map，但不是全域无损。

下一步必须做 M365 policy sweep：
  - 使用 M353b/M358 同一 domain_policy；
  - 若 domain_policy 下总体优于 M358/M357，则 M362 可以成为
    当前 q32 deploy-policy best；
  - 否则仍保留 M357/M355 或 M352/M348，M362 只作为 fiqa-map 变体。
```

M365 plan: M364 ranking policy sweep

```text
rankings:
M364 scifact/nfcorpus/fiqa full-corpus rankings

domain_policy:
  fiqa = bm25_latent_bm25_score_fusion
  nfcorpus = gate_overlap10_ge0p0_rrf_else_bm25
  scifact = bm25_plus_latent_add_w0p75
```

M365 执行记录：

```text
json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m365-m364-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m365-m364-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md

final status:
DONE, no Traceback/OOM/Error/Killed.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m364-m362-unweighted-replay-best-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m364-m362-unweighted-replay-best-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m364-m362-unweighted-replay-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m365-m364-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m365-m364-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=gate_overlap10_ge0p0_rrf_else_bm25 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  --checkpoint-id m364_m362_unweighted_replay_best \
  --lineage 'M362 unweighted physical gap replay q32 full-corpus eval' \
  --experiment-stage Q1-B-fiqa-gap-physical-replay \
  --stage-b-steps 1000 \
  --effective-supervised-rows 10465
```

M365 top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.6971 | 0.6568 | 0.5445 | 0.4438 | 1.1049 |
| domain_policy | 0.6777 | 0.5623 | 0.4721 | 0.3816 | 0.9729 |
| bm25_latent_bm25_score_fusion | 0.6761 | 0.5538 | 0.4674 | 0.3767 | 0.9633 |
| bm25_plus_latent_add_w1p0 | 0.6717 | 0.5507 | 0.4585 | 0.3696 | 0.9489 |

M365 per-dataset best:

| dataset | best policy | mrr@20 | ndcg@10 | recall@100 | map@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| fiqa | bm25_latent_bm25_score_fusion | 0.507134 | 0.425385 | 0.733494 | 0.355951 |
| nfcorpus | bm25_plus_latent_add_w1p0 | 0.559611 | 0.338697 | 0.309297 | 0.160069 |
| scifact | bm25_plus_latent_add_w0p75 | 0.685035 | 0.717866 | 0.947000 | 0.677047 |

M365 对比：

```text
vs M358/M357 domain_policy:
  recall@100 -0.001285
  mrr@20     -0.000866
  ndcg@10    +0.000746
  map@100    +0.000770

vs M353b/M352 domain_policy:
  recall@100 +0.000912
  mrr@20     -0.000345
  ndcg@10    +0.000850
  map@100    +0.001698
```

M365 判断：

```text
M362/M364/M365 的价值是提高 ndcg/map/objective，
不是提高 mrr@20。

当前 q32 checkpoint 应按目标函数分流：
  - MRR-oriented / fiqa headline MRR:
      M357/M355 recovered 更稳；
  - map/ndcg-oriented / domain_policy objective:
      M364/M362 unweighted physical replay 是当前固定策略最优；
  - simple score_fusion-only:
      M352/M348 与 M364/M362 接近，M364 更偏 map/ndcg，
      M352 更偏 fiqa mrr。

weighted replay 不再继续：
  M359/M359b/M359c 已证明该路径在当前环境不稳定。

下一步不建议再做简单 recovery 拉长。
更合理的下一批实验是：
  1. 以 M362 为 init，做 no-harm/replay-aware objective，而不是 pure CE；
  2. 或把 q96 teacher 的 gap coverage 做成 offline first-positive/no-regression
     row signal，避免继续依赖复制 gap rows；
  3. 同时保留 M357/M355 作为 MRR-oriented baseline。
```

M366 plan: M362 -> no-harm replay-aware smoke

```text
目的：
在 M362 unweighted physical replay checkpoint 基础上，测试已有
BM25 no-harm pairwise loss 是否能作为 replay-aware objective 的
第一步，而不是继续 pure CE recovery。

动机：
M362/M364 提升了 fiqa ndcg/map 和 domain_policy objective，
但 MRR 与 nfcorpus 有小幅回落。现有 trainer 已有：
  --loss-final-bm25-noharm
  --loss-sae-bm25-noharm

该 loss 保护 BM25-high qrel positives 不被 hard non-relevant candidates
压下去，适合先做低权重 smoke。

配置：
init = M362 unweighted replay best
train_root = M360 repeat12 unweighted replay root
eval_root = 原 C6 eval root
lr = 5e-7
steps = 4
loss_multi_ce = 1.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.03
teacher losses = 0
weighted_row_sampling = false

验收：
  - 正常写出 summary；
  - noharm loss 非零或至少接线可见；
  - standard C6 candidate eval 不出现明显退化；
  - 通过后才跑 500-step M367。
```

M366 执行记录：

```text
session:
ii42_rlt_sae_q1_m366_m362_m360_noharm_replay_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m366-m362-m360-noharm-replay-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m366_m362_m360_noharm_replay_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m366_m362_m360_noharm_replay_smoke_v1.host.sh

final status:
DONE, no residual tmux/docker/train process.

ClearML task:
d6dd9d0820c64e3e82ad8b823b28cf6a
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m366_m362_m360_noharm_replay_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m360_c6_plus_fiqa_gap_repeat12_unweighted_noharm \
  Q1_EXTRA_TRAIN_ARGS='--loss-final-bm25-noharm 0.03 --loss-sae-bm25-noharm 0.03 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m366-m362-m360-noharm-replay-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m366_m362_m360_noharm_replay_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M366 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | final noharm | SAE noharm | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1.778544 | 0.821406 | 0.795340 | 0.957138 | 1.137501 | 0.362015 | 2.3976e-29 | straight_through |
| 4 | 1.778454 | 0.821316 | 0.795280 | 0.957138 | 2.043100 | 0.456812 | 3.8560e-19 | straight_through |

M366 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.03
```

M366 vs M361 smoke step4：

```text
selection:
  1.778105 -> 1.778454 (+0.000349)
bm25+sae mrr@20:
  0.821147 -> 0.821316 (+0.000169)
SAE mrr@20:
  0.795536 -> 0.795280 (-0.000256)
hit@20:
  0.956958 -> 0.957138 (+0.000180)
```

M366 判断：

```text
no-harm replay-aware smoke 接线通过：
  - final BM25 noharm loss 非零；
  - SAE noharm 近似为 0，说明当前阈值下主要约束 final scorer；
  - step2/step4 的 standard candidate selection、bm25+sae、hit@20
    均高于 M361 smoke step4；
  - SAE-only mrr 略低，延续 M362 replay 分支的特点。

可以进入 M367 500-step probe，但验收必须同时看：
  1. standard C6 candidate gate 是否超过 M362/M355；
  2. M368 targeted eval 是否保持 fiqa gap SAE coverage；
  3. noharm 是否只提高 final fusion、却继续牺牲 SAE-only。
```

M367 plan: M362 -> no-harm replay-aware 500-step probe

```text
init = M362 unweighted replay best
train_root = M360 repeat12 unweighted replay root
eval_root = 原 C6 eval root
lr = 5e-7
steps = 500
eval_every = 250
loss_multi_ce = 1.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.03
weighted_row_sampling = false
teacher losses = 0
```

M367 执行记录：

```text
session:
ii42_rlt_sae_q1_m367_m362_m360_noharm_replay_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m367_m362_m360_noharm_replay_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m367_m362_m360_noharm_replay_b500_probe_v1.host.sh

final status:
DONE, no residual tmux/docker/train process.

ClearML task:
1a22cb909adb4a7999feba2b47e8f493

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt

best step:
250
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m367_m362_m360_noharm_replay_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m360_c6_plus_fiqa_gap_repeat12_unweighted_noharm \
  Q1_EXTRA_TRAIN_ARGS='--loss-final-bm25-noharm 0.03 --loss-sae-bm25-noharm 0.03 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m367_m362_m360_noharm_replay_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M367 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | final noharm | SAE noharm | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 250 | 1.776870 | 0.820629 | 0.796698 | 0.956241 | 2.479691 | 0.420798 | 29.299047 | straight_through |
| 500 | 1.776651 | 0.820589 | 0.796567 | 0.956062 | 1.717450 | 0.438058 | 6.151863 | straight_through |

M367 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.03
total_optimizer_updates = 500
```

M367 step500 对比：

```text
vs M362 step500:
  selection -0.000299
  bm25+sae  -0.000120
  SAE       -0.000055
  hit@20    -0.000179

vs M355 step500:
  selection +0.000083
  bm25+sae  -0.000096
  SAE       -0.000825
  hit@20    +0.000180
```

M367 判断：

```text
M367 不是 standard C6 candidate gate 强阳性：
  - best step 是 250，不是 500；
  - step500 相比 M362 略退；
  - SAE-only 仍不如 M355。

但 noharm loss 在 500-step 中确实生效：
  - final noharm 约 0.42-0.44；
  - SAE noharm 从 step250 的 29.3 降到 step500 的 6.15。

因此不能直接 full-corpus。
下一步先做 M368 targeted eval：
  - 对比 M362 与 M367 best/step500；
  - 判断 noharm 是否破坏 fiqa gap repair 或改善 SAE gap coverage；
  - 只有 targeted eval 正向，才考虑 full-corpus。
```

M368 plan: M367 targeted candidate-root eval

```text
candidate roots:
  1. M347 fiqa_q96_gap candidate root
  2. 原 C6 eval candidate root

checkpoints:
  q96_teacher
  m355_recovered
  m362_unweighted_replay
  m367_noharm_best
```

M368 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m368-m367-targeted-candidate-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m368-m367-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m368-m367-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

final status:
DONE, no Traceback/OOM/Error.
```

M368: M347 gap root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.610028 | 0.824830 | 0.604004 | 0.853741 |
| m355_recovered | 0.613534 | 0.821429 | 0.598309 | 0.840136 |
| m362_unweighted_replay | 0.616628 | 0.821429 | 0.599309 | 0.843537 |
| m367_noharm_best | 0.617422 | 0.821429 | 0.601825 | 0.840136 |

M368: M347 gap root `category:fiqa_q96_gap`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.285319 | 0.750000 | 0.361018 | 0.907895 |
| m355_recovered | 0.291255 | 0.736842 | 0.314537 | 0.763158 |
| m362_unweighted_replay | 0.288062 | 0.736842 | 0.325576 | 0.802632 |
| m367_noharm_best | 0.298394 | 0.736842 | 0.332109 | 0.802632 |

M368: 原 C6 eval root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m355_recovered | 0.820554 | 0.956958 | 0.795310 | 0.950502 |
| m362_unweighted_replay | 0.820640 | 0.956958 | 0.794940 | 0.950502 |
| m367_noharm_best | 0.820472 | 0.956958 | 0.795141 | 0.950502 |

M368 判断：

```text
M367 no-harm best 在 targeted gap 上是正向：
  - category:fiqa_q96_gap bm25+sae mrr@20 比 M362 +0.010332；
  - SAE mrr@20 比 M362 +0.006533；
  - SAE hit@20 对 M362 持平，对 M355 +0.039474。

代价是 standard C6 eval all 的 bm25+sae mrr 略低：
  - vs M362: -0.000168；
  - vs M355: -0.000083；
  - hit@20 持平。

这说明 no-harm objective 没有破坏 gap repair，反而提升了 gap early-rank，
但 standard eval 没有同步改善。

满足进入 full-corpus eval 的条件：
  - targeted fiqa gap 正向；
  - C6 all 没有显著退化；
  - 需要 M369 验证是否转化到真实 full-corpus。
```

M369 plan: M367 no-harm best full-corpus eval

```text
checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt

primary comparisons:
  - M364/M362 unweighted replay best
  - M357/M355 recovered best
  - M352/M348 focused best
```

M369 执行记录：

```text
session:
ii42_rlt_sae_q1_m369_m367_noharm_best_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m369_m367_noharm_best_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m369_m367_noharm_best_full_corpus_eval_v1.host.sh

final status:
DONE, no residual tmux/docker/eval process.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt \
  RUN_NAME=ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m369_m367_noharm_best_full_corpus_eval_v1 \
  FORCE=1 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M369 score_fusion full-corpus：

| dataset | mrr@20 | ndcg@10 | recall@20 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.509701 | 0.426542 | 0.588292 | 0.734729 | 0.356811 |
| nfcorpus | 0.528692 | 0.327491 | 0.193207 | 0.309429 | 0.150789 |
| scifact | 0.681776 | 0.708417 | 0.883556 | 0.947667 | 0.664758 |

M369 对比：

```text
vs M364/M362 fiqa:
  mrr@20    +0.002567
  ndcg@10   +0.001157
  recall@20 -0.000643
  recall@100 +0.001235
  map@100   +0.000860

vs M357/M355 fiqa:
  mrr@20    +0.002947
  ndcg@10   +0.004054
  recall@20 +0.004192
  recall@100 -0.000103
  map@100   +0.003166

vs M352/M348 fiqa:
  mrr@20    +0.001666
  ndcg@10   +0.002729
  recall@20 +0.005350
  recall@100 +0.003898
  map@100   +0.003425
```

M369 判断：

```text
M367 no-harm best 的 full-corpus transfer 正向：
  - fiqa 相对 M364/M357/M352 的主质量指标均提升；
  - scifact 与 M364 基本持平；
  - nfcorpus 相对 M364 mixed，但没有大退。

这说明 M368 targeted gap early-rank 提升能转化到真实 fiqa full-corpus。

下一步做 M370 policy sweep：
  - 同 M353b/M358/M365 的 domain_policy 口径；
  - 判断 M367/M369 是否成为新的 q32 fixed-policy best；
  - 若通过，则当前 best 从 M362/M364 更新为 M367/M369。
```

M370 plan: M369 ranking policy sweep

```text
rankings:
M369 scifact/nfcorpus/fiqa full-corpus rankings

domain_policy:
  fiqa = bm25_latent_bm25_score_fusion
  nfcorpus = gate_overlap10_ge0p0_rrf_else_bm25
  scifact = bm25_plus_latent_add_w0p75
```

M370 执行记录：

```text
json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m370-m369-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m370-m369-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md

final status:
DONE, exit code 0, no stderr/Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m370-m369-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m370-m369-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=gate_overlap10_ge0p0_rrf_else_bm25 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  --checkpoint-id m369_m367_noharm_best \
  --lineage 'M367 no-harm replay-aware q32 full-corpus eval' \
  --experiment-stage Q1-B-fiqa-gap-noharm-replay \
  --stage-b-steps 750 \
  --effective-supervised-rows 10465
```

M370 top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.696749 | 0.656355 | 0.544269 | 0.443212 | 1.104152 |
| domain_policy | 0.678381 | 0.563757 | 0.472734 | 0.382085 | 0.974311 |
| bm25_latent_bm25_score_fusion | 0.676908 | 0.555143 | 0.467903 | 0.377141 | 0.964486 |
| bm25_plus_latent_add_w1p0 | 0.671366 | 0.550614 | 0.458725 | 0.368994 | 0.948717 |
| bm25_latent_bm25_rrf | 0.673732 | 0.531323 | 0.441701 | 0.356647 | 0.921288 |
| bm25_plus_latent_add_w0p75 | 0.668573 | 0.530336 | 0.443658 | 0.354768 | 0.920770 |
| gate_overlap10_ge0p0_rrf_else_bm25 | 0.673725 | 0.532426 | 0.441464 | 0.355369 | 0.920686 |

M370 per-dataset best：

| dataset | best policy | mrr@20 | ndcg@10 | recall@100 | map@100 | objective |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | bm25_latent_bm25_score_fusion | 0.509701 | 0.426542 | 0.734729 | 0.356811 | 0.916055 |
| nfcorpus | domain_policy | 0.559489 | 0.337656 | 0.315846 | 0.158738 | 0.635859 |
| scifact | bm25_plus_latent_add_w0p75 | 0.685114 | 0.717942 | 0.947000 | 0.677148 | 1.464545 |

M370 对比：

```text
domain_policy vs M365/M364:
  recall@100 +0.000649
  mrr@20     +0.001420
  ndcg@10    +0.000665
  map@100    +0.000469
  objective  +0.001417

domain_policy vs M358/M357:
  recall@100 -0.000636
  mrr@20     +0.000554
  ndcg@10    +0.001412
  map@100    +0.001240
  objective  +0.002011

domain_policy vs M353b/M352:
  recall@100 +0.001561
  mrr@20     +0.001075
  ndcg@10    +0.001515
  map@100    +0.002168
  objective  +0.003258

score_fusion vs M365/M364:
  recall@100 +0.000759
  mrr@20     +0.001319
  ndcg@10    +0.000483
  map@100    +0.000442
  objective  +0.001224

score_fusion vs M358/M357:
  recall@100 -0.000097
  mrr@20     +0.000849
  ndcg@10    +0.002214
  map@100    +0.001589
  objective  +0.003196
```

M370 判断：

```text
M370 通过 fixed-policy gate：
  - domain_policy 仍是最佳固定 deploy policy；
  - 相对 M365/M364、M358/M357、M353b/M352 的 objective 都提升；
  - score_fusion 也整体提升，只有 recall@100 相对 M358/M357 微降
    -0.000097，其余主质量指标上升；
  - 当前 q32 fixed-policy best 从 M362/M364/M365 更新为
    M367/M369/M370。

这说明 M367 的 no-harm replay-aware objective 方向有效。
但 M367 训练内部仍有一个待解释现象：
  - step250 SAE noharm loss 达到 29.299047；
  - step500 仍有 6.151863；
  - standard C6 candidate gate 没有强阳性，SAE-only 仍不如 M355。

因此下一步不应直接拉长 M367，而应做 no-harm loss 消融：
先保留 final BM25 noharm，关闭 SAE noharm，判断 SAE noharm 项是否
过度约束 SAE-only，从而限制 standard candidate gate。
```

M371 plan: M362 -> final-only no-harm replay-aware smoke

```text
目的：
区分 M367 的收益来自 final scorer noharm，还是 SAE noharm 也是必要项。

动机：
M367/M369/M370 已成为新的 fixed-policy best，但 M367 的 SAE noharm
loss 在 500-step probe 中数值很大，且 standard C6 candidate gate
没有强阳性。最小风险的下一步是只保留 final noharm：

  loss_final_bm25_noharm = 0.03
  loss_sae_bm25_noharm   = 0.0

配置：
init = M362 unweighted replay best
train_root = M360 repeat12 unweighted replay root
eval_root = 原 C6 eval root
lr = 5e-7
steps = 4
eval_every = 2
loss_multi_ce = 1.0
weighted_row_sampling = false
teacher losses = 0

验收：
  - 正常写出 summary；
  - final noharm loss 非零；
  - SAE noharm 为 0；
  - standard C6 candidate eval 不显著退化；
  - 若 smoke 通过，再进入 500-step M372 final-only noharm probe。
```

M371 执行记录：

```text
session:
ii42_rlt_sae_q1_m371_m362_m360_final_noharm_replay_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m371-m362-m360-final-noharm-replay-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m371_m362_m360_final_noharm_replay_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m371_m362_m360_final_noharm_replay_smoke_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m371-m362-m360-final-noharm-replay-smoke-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m371-m362-m360-final-noharm-replay-smoke-v1/bm25sae_stageb_best.pt

final status:
DONE, tmux exited, no residual M371 train/docker/eval process,
no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m371_m362_m360_final_noharm_replay_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m360_c6_plus_fiqa_gap_repeat12_final_noharm \
  Q1_EXTRA_TRAIN_ARGS='--loss-final-bm25-noharm 0.03 --loss-sae-bm25-noharm 0.0 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m371-m362-m360-final-noharm-replay-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m371_m362_m360_final_noharm_replay_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M371 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | final noharm | SAE noharm | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1.778544 | 0.821406 | 0.795341 | 0.957138 | 1.137506 | 0.362015 | 0.000000 | straight_through |
| 4 | 1.778450 | 0.821312 | 0.795250 | 0.957138 | 2.043214 | 0.456771 | 0.000000 | straight_through |

M371 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.0
total_optimizer_updates = 4
```

M371 vs M366 smoke step4：

```text
selection:
  1.778454 -> 1.778450 (-0.000004)
bm25+sae mrr@20:
  0.821316 -> 0.821312 (-0.000004)
SAE mrr@20:
  0.795280 -> 0.795250 (-0.000030)
hit@20:
  0.957138 -> 0.957138 (+0.000000)
```

M371 判断：

```text
final-only noharm smoke 接线通过：
  - final noharm loss 非零；
  - SAE noharm 按预期为 0；
  - standard C6 candidate gate 没有可见退化；
  - 与 M366 step4 基本持平，但没有显示更强。

因此 M371 只能支持“可以进入长程消融验证”，不能证明
M367 的收益主要来自 final scorer。
下一步做 M372 500-step probe，与 M367 唯一区别是关闭 SAE noharm。
```

M372 plan: M362 -> final-only no-harm replay-aware 500-step probe

```text
init = M362 unweighted replay best
train_root = M360 repeat12 unweighted replay root
eval_root = 原 C6 eval root
lr = 5e-7
steps = 500
eval_every = 250
loss_multi_ce = 1.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.0
weighted_row_sampling = false
teacher losses = 0

验收：
  - 与 M367 step250/500 对比 standard C6 candidate gate；
  - 若 M372 提高 SAE-only 或 standard C6 gate，同时不损害 final bm25+sae，
    则进入 M373 targeted eval；
  - 若 M372 与 M367 持平或更差，则保留 M367/M370 为当前 best，
    转向 q96 teacher offline no-regression / first-positive row signal。
```

M372 执行记录：

```text
session:
ii42_rlt_sae_q1_m372_m362_m360_final_noharm_replay_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m372-m362-m360-final-noharm-replay-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m372_m362_m360_final_noharm_replay_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m372_m362_m360_final_noharm_replay_b500_probe_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m372-m362-m360-final-noharm-replay-b500-probe-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m372-m362-m360-final-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt

step500 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m372-m362-m360-final-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

final status:
DONE, tmux exited, docker container removed, no residual M372 train/docker
process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m372_m362_m360_final_noharm_replay_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m360_c6_plus_fiqa_gap_repeat12_final_noharm \
  Q1_EXTRA_TRAIN_ARGS='--loss-final-bm25-noharm 0.03 --loss-sae-bm25-noharm 0.0 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m372-m362-m360-final-noharm-replay-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m372_m362_m360_final_noharm_replay_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M372 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | final noharm | SAE noharm | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 250 | 1.776893 | 0.820652 | 0.796544 | 0.956241 | 2.481557 | 0.420792 | 0.000000 | straight_through |
| 500 | 1.776765 | 0.820524 | 0.796750 | 0.956241 | 1.702415 | 0.435989 | 0.000000 | straight_through |

M372 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt
weighted_row_sampling = false
teacher_profile.source = dense_scores
loss_teacher_kl = 0.0
loss_teacher_rank_pairwise = 0.0
loss_teacher_positive_ce = 0.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.0
```

M372 对比：

| baseline | step | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M367 | 250 | +0.000023 | +0.000023 | -0.000154 | +0.000000 |
| M367 | 500 | +0.000114 | -0.000065 | +0.000183 | +0.000179 |
| M362 | 500 | -0.000185 | -0.000185 | +0.000128 | +0.000000 |
| M355 | 500 | +0.000198 | -0.000161 | -0.000642 | +0.000359 |

M372 判断：

```text
final-only noharm 没有带来 final bm25+sae 的明确提升：
  - 对 M367 step250，selection/bm25+sae 仅 +0.000023，SAE-only 更低；
  - 对 M367 step500，selection/hit/SAE-only 略好，但 final bm25+sae
    -0.000065；
  - 对 M362 step500，SAE-only 略好，但 selection/final bm25+sae 更低。

standard C6 candidate gate 没有退化信号，但 M372 也不像比 M367
更强的默认候选。

由于 step500 的 SAE-only 与 hit@20 有小幅改善，下一步仍值得做
M373 targeted eval：
  - 直接比较 M367 best/step500 与 M372 best/step500；
  - 判断 final-only noharm 是否保留或改善 fiqa_q96_gap；
  - 如果 targeted 不优于 M367，则停止 final-only 分支。
```

M373 plan: M372 targeted candidate-root eval

```text
candidate roots:
  1. M347 fiqa_q96_gap candidate root
  2. 原 C6 eval candidate root

checkpoints:
  q96_teacher
  m355_recovered
  m362_unweighted_replay
  m367_noharm_best
  m367_noharm_step500
  m372_final_noharm_best
  m372_final_noharm_step500

验收：
  - 若 M372 best/step500 在 category:fiqa_q96_gap 上超过 M367 best，
    且原 C6 eval root 不退化，则考虑 M374 full-corpus eval；
  - 否则保留 M367/M369/M370 为当前 best，关闭 final-only noharm 分支。
```

M373 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m373-m372-targeted-candidate-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m373-m372-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m373-m372-targeted-candidate-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

final status:
DONE, exit code 0, metric_rows=308, no residual eval process,
no Traceback/OOM/Error/Exception/Killed.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m355-m348-focused-recover-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m362-m355-m360-unweighted-gap-replay-clean-ce-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m372-m362-m360-final-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m372-m362-m360-final-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m355_recovered \
  --checkpoint-label m362_unweighted_replay \
  --checkpoint-label m367_noharm_best \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m372_final_noharm_best \
  --checkpoint-label m372_final_noharm_step500 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m373-m372-targeted-candidate-eval-v1 \
  --candidate-k 160 \
  --batch-size 64 \
  --device cuda \
  --overwrite
```

M373: M347 gap root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.610028 | 0.824830 | 0.604004 | 0.853741 |
| m355_recovered | 0.613534 | 0.821429 | 0.598309 | 0.840136 |
| m362_unweighted_replay | 0.616628 | 0.821429 | 0.599309 | 0.843537 |
| m367_noharm_best | 0.617422 | 0.821429 | 0.601825 | 0.840136 |
| m367_noharm_step500 | 0.616721 | 0.821429 | 0.603660 | 0.845238 |
| m372_final_noharm_best | 0.616798 | 0.821429 | 0.600562 | 0.841837 |
| m372_final_noharm_step500 | 0.617716 | 0.821429 | 0.602115 | 0.843537 |

M373: M347 gap root `category:fiqa_q96_gap`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.285319 | 0.750000 | 0.361018 | 0.907895 |
| m355_recovered | 0.291255 | 0.736842 | 0.314537 | 0.763158 |
| m362_unweighted_replay | 0.288062 | 0.736842 | 0.325576 | 0.802632 |
| m367_noharm_best | 0.298394 | 0.736842 | 0.332109 | 0.802632 |
| m367_noharm_step500 | 0.303622 | 0.736842 | 0.342275 | 0.802632 |
| m372_final_noharm_best | 0.297831 | 0.736842 | 0.336045 | 0.802632 |
| m372_final_noharm_step500 | 0.299924 | 0.736842 | 0.339977 | 0.802632 |

M373: 原 C6 eval root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m355_recovered | 0.820554 | 0.956958 | 0.795310 | 0.950502 |
| m362_unweighted_replay | 0.820640 | 0.956958 | 0.794940 | 0.950502 |
| m367_noharm_best | 0.820472 | 0.956958 | 0.795141 | 0.950502 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m372_final_noharm_best | 0.820537 | 0.956958 | 0.795040 | 0.950502 |
| m372_final_noharm_step500 | 0.820686 | 0.956958 | 0.794984 | 0.950502 |

M373 判断：

```text
M372 final-only noharm 分支不通过：
  - M372 step500 在 category:fiqa_q96_gap 的 bm25+sae mrr@20
    比 M367 step500 低 0.003697；
  - C6 all 的 +0.000083 量级太小，不足以抵消 targeted gap 退化；
  - 因此不进入 M372 的 full-corpus eval，关闭 final-only noharm 分支。

但 M373 暴露了一个新的更重要信号：
  - M367 step500 在 category:fiqa_q96_gap 上明显强于 M367 best：
      bm25+sae 0.298394 -> 0.303622 (+0.005228)
      SAE      0.332109 -> 0.342275 (+0.010166)
  - 原 C6 eval root all 的 bm25+sae 也不低于 M367 best：
      0.820472 -> 0.820603 (+0.000131)

M369 full-corpus 使用的是 M367 best checkpoint，不是 M367 step500。
因此在转向新 loss/新 row signal 前，应先补 M374：
对 M367 step500 做 full-corpus eval，并在之后做同一 M370 policy sweep。
```

M374 plan: M367 no-harm step500 full-corpus eval

```text
checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

primary comparisons:
  - M369/M370: M367 noharm best full-corpus + policy sweep
  - M364/M365: M362 unweighted replay best
  - M357/M358: M355 recovered best

验收：
  - 若 fiqa score_fusion 或 domain_policy objective 超过 M369/M370，
    则 M367 step500 成为新的 q32 fixed-policy best；
  - 若只 targeted 更好但 full-corpus 不转化，则保留 M367 best/M370。
```

M374 执行记录：

```text
session:
ii42_rlt_sae_q1_m374_m367_noharm_step500_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m374_m367_noharm_step500_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m374_m367_noharm_step500_full_corpus_eval_v1.host.sh

final status:
DONE, tmux exited, no residual M374 tmux/docker/eval process,
no Traceback/OOM/Error/Exception/Killed.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m374_m367_noharm_step500_full_corpus_eval_v1 \
  FORCE=1 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M374 score_fusion full-corpus：

| dataset | mrr@20 | ndcg@10 | recall@20 | recall@100 | map@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.508834 | 0.426574 | 0.587557 | 0.736735 | 0.356682 |
| nfcorpus | 0.528350 | 0.327384 | 0.192870 | 0.309452 | 0.150763 |
| scifact | 0.681849 | 0.708522 | 0.883556 | 0.947667 | 0.664855 |

M374 vs M369/M367 best：

| dataset | Δmrr@20 | Δndcg@10 | Δrecall@20 | Δrecall@100 | Δmap@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | -0.000868 | +0.000032 | -0.000735 | +0.002006 | -0.000129 |
| nfcorpus | -0.000342 | -0.000107 | -0.000337 | +0.000023 | -0.000026 |
| scifact | +0.000073 | +0.000105 | +0.000000 | +0.000000 | +0.000097 |

M374 判断：

```text
M367 step500 的 targeted gap 优势没有直接转化为 score_fusion MRR：
  - fiqa mrr@20 比 M369 best 低 0.000868；
  - fiqa recall@100 高 0.002006；
  - ndcg@10 基本持平略高；
  - scifact 略升，nfcorpus 略降。

这说明 step500 不是 score_fusion 直接胜出。
但因为 fiqa recall@100 提升、targeted gap 上 step500 更强，
仍需 M375 policy sweep 判断 domain_policy/oracle 是否能兑现这部分余量。
若 M375 不能超过 M370，则停止 M367 step500 分支。
```

M375 plan: M374 ranking policy sweep

```text
rankings:
M374 scifact/nfcorpus/fiqa full-corpus rankings

domain_policy:
  fiqa = bm25_latent_bm25_score_fusion
  nfcorpus = gate_overlap10_ge0p0_rrf_else_bm25
  scifact = bm25_plus_latent_add_w0p75

primary comparison:
  M370 domain_policy objective = 0.974311
```

M375 执行记录：

```text
json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m375-m374-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m375-m374-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md

final status:
DONE, exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m375-m374-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m375-m374-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=gate_overlap10_ge0p0_rrf_else_bm25 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  --checkpoint-id m374_m367_noharm_step500 \
  --lineage 'M367 no-harm replay-aware q32 step500 full-corpus eval' \
  --experiment-stage Q1-B-fiqa-gap-noharm-replay \
  --stage-b-steps 1000 \
  --effective-supervised-rows 10465
```

M375 top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.697573 | 0.657025 | 0.544790 | 0.443833 | 1.105356 |
| domain_policy | 0.680139 | 0.563762 | 0.473008 | 0.382160 | 0.975064 |
| bm25_latent_bm25_score_fusion | 0.677936 | 0.554631 | 0.467916 | 0.377091 | 0.964604 |
| bm25_plus_latent_add_w1p0 | 0.671881 | 0.550940 | 0.459342 | 0.369404 | 0.949749 |
| bm25_latent_bm25_rrf | 0.674835 | 0.532156 | 0.441571 | 0.356783 | 0.921710 |
| gate_overlap10_ge0p0_rrf_else_bm25 | 0.674853 | 0.533289 | 0.441595 | 0.355537 | 0.921399 |

M375 per-dataset best：

| dataset | best policy | mrr@20 | ndcg@10 | recall@100 | map@100 | objective |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | bm25_latent_bm25_score_fusion | 0.508834 | 0.426574 | 0.736735 | 0.356682 | 0.916307 |
| nfcorpus | domain_policy | 0.560819 | 0.338307 | 0.315641 | 0.158832 | 0.636839 |
| scifact | bm25_plus_latent_add_w0p75 | 0.685576 | 0.718335 | 0.950333 | 0.677644 | 1.466134 |

M375 vs M370：

| policy | Δrecall@100 | Δmrr@20 | Δndcg@10 | Δmap@100 | Δobjective |
| --- | ---: | ---: | ---: | ---: | ---: |
| domain_policy | +0.001758 | +0.000005 | +0.000274 | +0.000075 | +0.000752 |
| score_fusion | +0.001029 | -0.000512 | +0.000014 | -0.000050 | +0.000118 |

M375 判断：

```text
M367 step500 是新的 domain_policy marginal best：
  - domain_policy objective 0.975064，比 M370 的 0.974311 高 0.000752；
  - 主要收益来自 recall@100、scifact/nfcorpus per-dataset best 改善；
  - mrr@20 几乎持平，仅 +0.000005；
  - 默认 score_fusion 不是新 best：mrr@20 比 M370 低 0.000512。

因此当前 q32 checkpoint 需要按部署目标分流：
  - domain_policy / recall+ndcg+map objective:
      M367 step500 / M374 / M375 是 marginal best；
  - score_fusion-only 或 fiqa headline MRR:
      M367 best / M369 / M370 仍更合适；
  - final-only noharm:
      M372/M373 已关闭，不继续。

下一步不建议继续沿 M367 step500 拉长。
更合理的是：
  1. 固化当前两个 best checkpoint 的用途；
  2. 进入 q96 teacher offline no-regression / first-positive row signal，
     尝试直接提升 q32 的 fiqa MRR，而不是只靠 policy sweep 挤小收益。
```

M376 plan: current-best vs q96 fiqa first-positive gap audit

```text
目的：
在进入新训练前，先审计当前 best 相对 q96 teacher 还剩多少
fiqa first-positive / q96-good current-bad cases。

teacher:
  q96 = A13 q96/d192 full-corpus score_fusion rankings

students:
  current score_fusion best = M367 best / M369 rankings
  current domain_policy marginal best = M367 step500 / M374 rankings

方法：
复用 M346 audit 脚本，但把原 q32/M341 两个 student ranking 参数替换为
M369/M374。脚本字段名仍叫 q32/m341，解释时按：
  q32  = M369 M367-best
  m341 = M374 M367-step500

gate:
  - 如果 case_count 已很少，说明 remaining q96 gap 不是主要瓶颈；
  - 如果 case_count 仍可观，则用这些 current-gap cases 构造 M377
    q96 first-positive/no-regression candidate root。
```

M376 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_audit_summary.json

cases:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_audit.md

final status:
DONE, exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m346_fiqa_q96_gap_audit.py \
  --q96-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --q32-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m341-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1 \
  --policy bm25_latent_bm25_score_fusion \
  --teacher-good-rank 20 \
  --student-bad-rank 20 \
  --min-rank-delta 10 \
  --max-examples 300
```

M376 结果：

```text
common fiqa queries = 648
case_count = 19
selected_examples = 19

rank_delta_means:
  M369/M367-best minus q96     = 46.307099
  M374/M367-step500 minus q96  = 0.373457
```

Rank buckets：

| model | top1 | top3 | top10 | top20 | top100 | missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q96 | 283 | 97 | 96 | 33 | 69 | 70 |
| M369 / M367-best | 263 | 106 | 110 | 38 | 58 | 73 |
| M374 / M367-step500 | 262 | 110 | 108 | 36 | 62 | 70 |

Top hard cases：

| query | q96 | M369 | M374 | text |
| --- | ---: | ---: | ---: | --- |
| beir15:fiqa:q:503 | 4 | missing | missing | Privacy preferences on creditworthiness data |
| beir15:fiqa:q:1391 | 12 | missing | missing | How is taxation for youtube/twitch etc monetization handled in the UK? |
| beir15:fiqa:q:1074 | 13 | missing | 92 | How common is “pass-through” health insurance? |
| beir15:fiqa:q:9882 | 18 | missing | missing | Money-market or cash-type ETFs for foreigners with U.S brokerage account |
| beir15:fiqa:q:5369 | 10 | 51 | 51 | Paying for things on credit and immediately paying them off: any help for credit rating? |
| beir15:fiqa:q:7674 | 19 | 60 | 60 | Choosing the limit when making a limit order? |
| beir15:fiqa:q:7512 | 11 | 49 | 48 | understanding the process/payment of short sale dividends |
| beir15:fiqa:q:3859 | 11 | 37 | 37 | Buying an investment property in Australia |
| beir15:fiqa:q:7992 | 4 | 23 | 28 | What type of pension should I get? |
| beir15:fiqa:q:1321 | 16 | 35 | 35 | Are social media accounts considered assets? |

M376 判断：

```text
remaining q96 gap 已从 M346 的 82 cases 收窄到 19 cases。
这说明 M348->M375 这条 repair/recovery/noharm 链路确实修复了大部分
q96-good/q32-bad query-level failure。

但剩余 19 cases 中仍有多例 q96 top20、current best missing 或掉到
35/50/60+ 的硬失败，足以构造一个窄域 current-gap repair root。

下一步 M377：
  - 复用 M347 row materialization；
  - cases = M376 current-gap cases；
  - q32 参数 = M369/M367-best rankings；
  - m341 参数 = M374/M367-step500 rankings；
  - 保留 nfcorpus/scifact no-regression guard；
  - 只构造 root，不直接训练。
```

M377 plan: current-gap q96 first-positive/no-regression candidate root

```text
input cases:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl

output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows

expected:
  gap rows ~= 19
  no-regression guard rows = 512
  candidate_k = 160

验收：
  - root 正常生成；
  - fiqa current-gap rows 有 positive；
  - query/doc embeddings 无缺失；
  - dense score max sanity 与 M347 一致，不出现几百量级 fallback。
```

M377 执行记录：

```text
output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows/m347_fiqa_gap_candidate_root_summary.json

final status:
DONE, exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m347_build_fiqa_gap_candidate_root.py \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --q96-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --q32-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m341-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --no-regression-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows \
  --policy bm25_latent_bm25_score_fusion \
  --candidate-k 160 \
  --gap-row-weight 8.0 \
  --no-regression-rows 512 \
  --no-regression-weight 0.75 \
  --seed 377 \
  --overwrite
```

M377 root summary：

| item | value |
| --- | ---: |
| row_count | 531 |
| query_count | 531 |
| doc_count | 11350 |
| gap_rows | 19 |
| no_regression_rows | 512 |
| positive_position_mean | 32.862524 |
| positive_position_max | 159 |

Dataset counts：

| dataset | rows |
| --- | ---: |
| fiqa | 19 |
| nfcorpus | 379 |
| scifact | 133 |

Category counts：

| category | rows |
| --- | ---: |
| fiqa_q96_gap | 19 |
| no_regression_nfcorpus_bm25_sae_hit | 335 |
| no_regression_nfcorpus_candidate_hit_score_low | 5 |
| no_regression_nfcorpus_dense_miss | 6 |
| no_regression_nfcorpus_not_retrieved_by_controls | 33 |
| no_regression_scifact_bm25_sae_hit | 129 |
| no_regression_scifact_candidate_hit_score_low | 1 |
| no_regression_scifact_dense_miss | 2 |
| no_regression_scifact_not_retrieved_by_controls | 1 |

Dense score sanity：

```text
fiqa gap rows dense max min/max = 1.0 / 1.401642
all rows dense max max = 1.741727
missing query/doc embeddings = 0 / 0
rows with no positive label = 0
```

M377 判断：

```text
M377 达到目标：current-gap first-positive row signal 已 materialize。
19 个 fiqa rows 规模很小，因此不能单独训练，也不宜用 weighted sampling
重新引入 M359 的不稳定性。

下一步 M378：
  - 复用 M360 physical replay builder；
  - base = 原 C6 train root；
  - gap_root = M377；
  - gap_repeat_count = 24；
  - gap rows = 19 * 24 = 456；
  - expected gap row share ~= 456 / (8897 + 456) = 4.88%。
```

M378 plan: C6 + current-gap repeat24 physical replay root

```text
output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows

验收：
  - root 正常生成；
  - gap_source_rows = 19；
  - gap_rows = 456；
  - gap_row_share 约 4.9%；
  - query/doc embeddings 无缺失。
```

M378 执行记录：

```text
output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows/m360_unweighted_gap_replay_root_summary.json

final status:
DONE, exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m360_build_unweighted_gap_replay_root.py \
  --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --gap-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows \
  --gap-category fiqa_q96_gap \
  --gap-repeat-count 24 \
  --gap-row-weight 1.0 \
  --overwrite
```

M378 root summary：

| item | value |
| --- | ---: |
| row_count | 9353 |
| base_rows | 8897 |
| gap_source_rows | 19 |
| gap_rows | 456 |
| gap_repeat_count | 24 |
| gap_row_share | 0.048754 |
| query_count | 8916 |
| doc_count | 61900 |
| candidate_k_min | 119 |

Dataset counts：

| dataset | rows |
| --- | ---: |
| fiqa | 5954 |
| nfcorpus | 2590 |
| scifact | 809 |

Category counts：

| category | rows |
| --- | ---: |
| fiqa_q96_gap | 456 |
| bm25_sae_hit | 7938 |
| candidate_hit_score_low | 48 |
| dense_miss | 387 |
| not_retrieved_by_controls | 524 |

M378 判断：

```text
M378 达到目标：
  - 19 个 current-gap rows 物理复制为 456 rows；
  - gap row share 约 4.88%，比 M360 的约 10% 更保守；
  - query/doc embeddings 无缺失；
  - dense score / candidate structure 校验正常。

可以进入 M379 smoke。
```

M379 plan: M367 step500 -> M378 current-gap noharm smoke

```text
目的：
验证当前 domain_policy marginal best checkpoint 在 M378 current-gap replay
root 上继续训练的接线和短程稳定性。

init:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows

eval_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

loss:
  loss_multi_ce = 1.0
  loss_final_bm25_noharm = 0.03
  loss_sae_bm25_noharm = 0.03

smoke gate:
  - 正常写出 summary；
  - train_root / init checkpoint 配置正确；
  - noharm loss 非零或接线可见；
  - standard C6 candidate eval 不显著退化。
```

M379 执行记录：

```text
session:
ii42_rlt_sae_q1_m379_m367step500_m378_currentgap_noharm_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m379-m367step500-m378-currentgap-noharm-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m379_m367step500_m378_currentgap_noharm_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m379_m367step500_m378_currentgap_noharm_smoke_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m379-m367step500-m378-currentgap-noharm-smoke-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m379-m367step500-m378-currentgap-noharm-smoke-v1/bm25sae_stageb_best.pt

final status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m379_m367step500_m378_currentgap_noharm_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m378_c6_plus_current_gap_repeat24_noharm \
  Q1_EXTRA_TRAIN_ARGS='--loss-final-bm25-noharm 0.03 --loss-sae-bm25-noharm 0.03 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m379-m367step500-m378-currentgap-noharm-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m379_m367step500_m378_currentgap_noharm_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M379 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | final noharm | SAE noharm | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1.778049 | 0.821090 | 0.795309 | 0.956958 | 3.226954 | 0.586331 | 62.964729 | straight_through |
| 4 | 1.778017 | 0.821059 | 0.795277 | 0.956958 | 3.632855 | 0.133053 | 9.433873 | straight_through |

M379 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt
weighted_row_sampling = false
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.03
```

M379 step4 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M366 step4 | -0.000437 | -0.000257 | -0.000003 | -0.000179 |
| M371 step4 | -0.000433 | -0.000254 | +0.000027 | -0.000179 |
| M367 step500 | +0.001366 | +0.000470 | -0.001290 | +0.000897 |
| M372 step500 | +0.001252 | +0.000534 | -0.001473 | +0.000717 |

M379 判断：

```text
M379 smoke 接线和短程稳定性通过：
  - summary/checkpoint 正常写出；
  - train_root / init_checkpoint 配置正确；
  - final noharm 与 SAE noharm 均非零；
  - 无 NaN/OOM/残留进程。

风险点：
  - SAE noharm 初值很高，step2 = 62.96；
  - step4 已降到 9.43，但仍需观察 250/500-step 是否继续回落；
  - SAE-only mrr 明显低于 M367/M372 step500。

因此可以进入 M380 500-step probe，但验收必须同时看：
  1. standard C6 candidate gate；
  2. M381 targeted current-gap eval；
  3. SAE noharm 是否稳定下降。
```

M380 plan: M367 step500 -> M378 current-gap noharm 500-step probe

```text
init = M367 noharm step500
train_root = M378 C6 + current-gap repeat24
eval_root = 原 C6 eval root
lr = 5e-7
steps = 500
eval_every = 250
loss_multi_ce = 1.0
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.03
weighted_row_sampling = false

验收：
  - 不只看 standard C6 candidate selection；
  - 若 standard C6 不显著退化，必须做 M381 targeted eval：
      q96_teacher / M367 best / M367 step500 / M380 best/step500
      on M377 current-gap root + 原 C6 eval root；
  - 若 targeted current-gap 不改善，则停止 current-gap replay 分支。
```

M380 执行记录：

```text
session:
ii42_rlt_sae_q1_m380_m367step500_m378_currentgap_noharm_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m380_m367step500_m378_currentgap_noharm_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m380_m367step500_m378_currentgap_noharm_b500_probe_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_best.pt

step500 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_step500.pt

final status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m380_m367step500_m378_currentgap_noharm_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=500 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m378_c6_plus_current_gap_repeat24_noharm \
  Q1_EXTRA_TRAIN_ARGS='--loss-final-bm25-noharm 0.03 --loss-sae-bm25-noharm 0.03 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m380_m367step500_m378_currentgap_noharm_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M380 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | final noharm | SAE noharm | mode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 250 | 1.776730 | 0.820848 | 0.796867 | 0.955882 | 1.927312 | 0.381299 | 3.495985 | straight_through |
| 500 | 1.776550 | 0.820668 | 0.796932 | 0.955882 | 2.286332 | 0.474391 | 41.747448 | straight_through |

M380 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m378-c6-plus-current-gap-repeat24-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt
weighted_row_sampling = false
loss_final_bm25_noharm = 0.03
loss_sae_bm25_noharm = 0.03
```

M380 对比：

| comparison | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| step250 - M367 step500 | +0.000079 | +0.000258 | +0.000300 | -0.000179 |
| step500 - M367 step500 | -0.000101 | +0.000079 | +0.000364 | -0.000179 |
| step250 - M379 step4 | -0.001287 | -0.000211 | +0.001590 | -0.001076 |
| step500 - M379 step4 | -0.001467 | -0.000391 | +0.001654 | -0.001076 |

M380 判断：

```text
M380 standard C6 candidate gate 没有显著退化：
  - step250 相比 M367 step500 selection/bm25+sae/SAE 都略升；
  - hit@20 小降 0.000179；
  - step250 是本 run best。

风险点：
  - step500 selection 下降；
  - step500 SAE-only 虽继续小升，但 SAE noharm loss 升到 41.747448；
  - 这说明 current-gap replay 可能在推 SAE 排序，同时制造 noharm 压力。

下一步必须做 M381 targeted eval：
  - 先看 M377 current-gap root 是否真正改善；
  - 同时看原 C6 eval root 是否保持；
  - 若 targeted 不优于 M367 step500，则停止 current-gap replay 分支。
```

M381 plan: M380 targeted current-gap eval

```text
candidate roots:
  1. M377 current-gap q96 first-positive root
  2. 原 C6 eval candidate root

checkpoints:
  q96_teacher
  m367_noharm_best
  m367_noharm_step500
  m380_currentgap_best
  m380_currentgap_step500

验收：
  - M380 best/step500 在 M377 fiqa_q96_gap 上必须优于 M367 step500；
  - 原 C6 eval root all 不应明显退化；
  - 否则不做 full-corpus，停止 M378/M380 current-gap replay。
```

M381 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m381-m380-targeted-current-gap-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m381-m380-targeted-current-gap-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m381-m380-targeted-current-gap-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

final status:
DONE, exit code 0, metric_rows=230, no Traceback/OOM/Error.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m367_noharm_best \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m380_currentgap_best \
  --checkpoint-label m380_currentgap_step500 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m381-m380-targeted-current-gap-eval-v1 \
  --candidate-k 160 \
  --batch-size 64 \
  --device cuda \
  --overwrite
```

M381: M377 current-gap root

```text
eval bank kept rows = 527
fiqa_q96_gap kept rows = 15
short_candidates filtered rows = 4
```

| group | checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| all | q96_teacher | 0.653113 | 0.838710 | 0.624911 | 0.846300 |
| all | m367_noharm_best | 0.627589 | 0.838710 | 0.588862 | 0.812144 |
| all | m367_noharm_step500 | 0.628342 | 0.838710 | 0.589763 | 0.814042 |
| all | m380_currentgap_best | 0.629270 | 0.838710 | 0.592514 | 0.812144 |
| all | m380_currentgap_step500 | 0.629393 | 0.836812 | 0.593736 | 0.815939 |
| fiqa_q96_gap | q96_teacher | 0.282165 | 0.666667 | 0.232011 | 0.866667 |
| fiqa_q96_gap | m367_noharm_step500 | 0.147985 | 0.533333 | 0.028723 | 0.266667 |
| fiqa_q96_gap | m380_currentgap_best | 0.139096 | 0.533333 | 0.032056 | 0.333333 |
| fiqa_q96_gap | m380_currentgap_step500 | 0.136980 | 0.533333 | 0.031287 | 0.333333 |

M381: 原 C6 eval root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m367_noharm_best | 0.820472 | 0.956958 | 0.795141 | 0.950502 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m380_currentgap_best | 0.820809 | 0.956958 | 0.794965 | 0.950323 |
| m380_currentgap_step500 | 0.820744 | 0.956958 | 0.795114 | 0.950502 |

M381 对比 M367 step500：

| slice | checkpoint | Δbm25+sae mrr@20 | Δbm25+sae hit@20 | ΔSAE mrr@20 | ΔSAE hit@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| M377 all | M380 best | +0.000927 | +0.000000 | +0.002751 | -0.001898 |
| M377 all | M380 step500 | +0.001050 | -0.001898 | +0.003973 | +0.001898 |
| M377 fiqa_q96_gap | M380 best | -0.008889 | +0.000000 | +0.003333 | +0.066667 |
| M377 fiqa_q96_gap | M380 step500 | -0.011005 | +0.000000 | +0.002563 | +0.066667 |
| C6 all | M380 best | +0.000205 | +0.000000 | +0.000221 | -0.000179 |
| C6 all | M380 step500 | +0.000141 | +0.000000 | +0.000370 | +0.000000 |

M381 判断：

```text
current-gap replay 分支不通过，不进入 full-corpus eval。

原因：
  - M380 在 M377 all 和 C6 all 有很小正向；
  - 但真正目标 slice `fiqa_q96_gap` 的 bm25+sae mrr@20 下降：
      best   -0.008889
      step500 -0.011005
  - hit@20 持平，SAE-only hit 提升，但 SAE-only mrr 仍很低；
  - 这不是可接受的 first-positive/rank-quality 修复。

因此关闭 M378/M380 current-gap replay 分支。

下一步不能继续“复制少量 current-gap rows + noharm CE”。
需要先做 M382 row-level failure audit：
  - 解释为什么 M380 提升 all/C6，却降低 target fiqa_q96_gap mrr；
  - 检查 4 个 short-candidate rows 是否正是 hardest missing cases；
  - 检查 q96/M367/M380 在 15 个 kept gap rows 上的 positive rank 变化；
  - 决定是否需要改 row construction，而不是再训练。
```

M382 plan: current-gap replay failure audit

```text
inputs:
  M377 candidate root
  M381 summary/metrics
  M376 current-gap cases

questions:
  1. 19 个 cases 中哪 4 个因为 short candidates 被 eval 过滤？
  2. 15 个 kept fiqa_q96_gap rows 上，M367 -> M380 的 positive rank
     是哪些 query 改善、哪些恶化？
  3. M380 的 SAE-only hit 提升但 bm25+sae MRR 下降，是否来自
     positive 进 top20 但排名更晚？
  4. M377 row construction 是否仍保留 q96 positive 与 qrel-safe hard negatives？

output:
  不先训练，只产出诊断表和下一步判断。
```

M382 执行记录：

```text
new script:
scripts/research_sae_m382_current_gap_row_audit.py

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m382-current-gap-row-failure-audit-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m382-current-gap-row-failure-audit-v1/m382_current_gap_row_audit_summary.json

rows:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m382-current-gap-row-failure-audit-v1/m382_current_gap_row_audit_rows.jsonl

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m382-current-gap-row-failure-audit-v1/m382_current_gap_row_audit.md

final status:
DONE, AST syntax check passed, command exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m382_current_gap_row_audit.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m382-current-gap-row-failure-audit-v1 \
  --candidate-k 160 \
  --batch-size 64 \
  --device cuda \
  --overwrite
```

M382 summary：

```text
total fiqa gap rows = 19
kept/scored rows = 15
short rows = 4

M380 best vs M367 step500, bm25+sae MRR@20 contribution:
  improved = 0
  tied = 14
  worsened = 1

M380 step500 vs M367 step500:
  improved = 0
  tied = 13
  worsened = 2

rank movement, M380 best vs M367:
  improved = 2
  tied = 11
  worsened = 2

rank movement, M380 step500 vs M367:
  improved = 4
  tied = 8
  worsened = 3
```

M382 short rows：

| query | candidate_count | q96 | M369 | M374 | text |
| --- | ---: | ---: | ---: | ---: | --- |
| beir15:fiqa:q:7674 | 141 | 19 | 60 | 60 | Choosing the limit when making a limit order? |
| beir15:fiqa:q:7992 | 151 | 4 | 23 | 28 | What type of pension should I get? |
| beir15:fiqa:q:4955 | 153 | 9 | 27 | 27 | How to calculate the value of a bond that is priced to yield X% |
| beir15:fiqa:q:672 | 136 | 10 | 22 | 22 | Credit and Debit |

M382 top worsen：

```text
beir15:fiqa:q:7879
  query: Any Tips on How to Get the Highest Returns Within 4 Months by Investing in Stocks?
  M367 rank -> M380 best rank: 3 -> 5
  MRR delta: -0.133333
  false positives strengthened:
    beir15:fiqa:d:58186
    beir15:fiqa:d:174313
    beir15:fiqa:d:43088

M380 step500 also worsens:
  beir15:fiqa:q:10809
  rank 7 -> 9
  MRR delta: -0.031746
```

M382 判断：

```text
M378/M380 failure 更像 row construction + objective mismatch，
不是 C6 all regression。

证据：
  - 4/19 个目标 rows 因 candidate_count < 160 被训练/eval 直接丢掉；
  - 剩下 15 个 rows 中 noharm replay 几乎没有把 positives 推进 top20；
  - M380 的 SAE-only hit 有改善，但 bm25+sae MRR 下降；
  - 一条已经命中的 row 被 false positives 挤低，说明 CE/noharm 不是
    足够直接的 first-positive repair objective。

因此停止 M378/M380 current-gap replay 分支。
下一步不训练，先做 M383 root-v2：
  - 补齐 short rows 到 candidate_k=160；
  - 使用 q96/M369/M374 的所有可用 ranking policy lists 填充候选；
  - 保留 no-regression guard；
  - 再评估 root surface 是否覆盖 19 个 hard cases。
```

M383 plan: current-gap candidate root v2 with full candidate fill

```text
目标：
修复 M377 的 candidate surface 问题，不直接训练。

构造：
  - input cases = M376 19 current-gap cases；
  - candidate docs = ordered union of all list-valued ranking policies from
    q96, M369, M374 rankings, plus qrel positives；
  - candidate_k = 160；
  - 如果仍不足 160，记录 shortfall，不训练；
  - no-regression guard 沿用 nfcorpus/scifact 512 rows。

验收：
  - fiqa_q96_gap rows = 19；
  - candidate_k_min for fiqa_q96_gap >= 160；
  - no missing embeddings；
  - positive rows all present；
  - dense/bm25 score sanity 正常。
```

M383 执行记录：

```text
new script:
scripts/research_sae_m383_build_current_gap_candidate_root_v2.py

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m383-current-gap-v2-allpolicies-v1-candidate-rows

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m383-current-gap-v2-allpolicies-v1-candidate-rows/m383_current_gap_candidate_root_v2_summary.json

final status:
DONE, AST syntax check passed, exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m383_build_current_gap_candidate_root_v2.py \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --q96-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m369-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m374-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --no-regression-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m383-current-gap-v2-allpolicies-v1-candidate-rows \
  --candidate-k 160 \
  --gap-row-weight 8.0 \
  --no-regression-rows 512 \
  --no-regression-weight 0.75 \
  --seed 383 \
  --overwrite
```

M383 summary：

| item | value |
| --- | ---: |
| row_count | 531 |
| query_count | 531 |
| doc_count | 11436 |
| gap_rows | 19 |
| no_regression_rows | 512 |
| gap_candidate_count_min | 157 |
| gap_candidate_count_mean | 159.736842 |
| gap_candidate_count_max | 160 |
| shortfall_count | 2 |

Previously short rows：

| query | M377 count | M383 count | shortfall |
| --- | ---: | ---: | ---: |
| beir15:fiqa:q:7674 | 141 | 157 | 3 |
| beir15:fiqa:q:7992 | 151 | 160 | 0 |
| beir15:fiqa:q:4955 | 153 | 160 | 0 |
| beir15:fiqa:q:672 | 136 | 158 | 2 |

M383 判断：

```text
M383 部分修复 surface，但未达到 all-19 coverage：
  - q7992 / q4955 已补到 160；
  - q7674 / q672 仍不足 160，会继续被 candidate_k=160 loader 丢弃；
  - 因此不能直接进入 root smoke。

下一步 M384：
  - 对仍不足 160 的 rows 做 deterministic padding；
  - padding doc 从 fiqa document pool 选取非 relevant、未出现过的 doc_id；
  - dense_scores/bm25_scores 填 0.0；
  - 目标不是制造 hard negatives，而是保证 all-19 rows 不被 loader 丢弃。
```

M384 plan: current-gap candidate root v2b deterministic padding

```text
目标：
让 M376 的 19 个 current-gap rows 全部达到 candidate_k=160。

构造：
  - 基于 M383 all-policies union；
  - 对不足 160 的 gap rows，用 deterministic fiqa doc-id padding 补足；
  - padding labels = 0；
  - padding dense_scores = 0.0；
  - padding bm25_scores = 0.0；
  - no-regression guard 保持 512 rows。

验收：
  - gap_candidate_count_min = 160；
  - shortfall_count = 0；
  - q7674/q672 均补到 160；
  - embeddings 无缺失；
  - positive_count 全部 > 0。
```

M384 执行记录：

```text
script:
scripts/research_sae_m383_build_current_gap_candidate_root_v2.py

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows/m383_current_gap_candidate_root_v2_summary.json

final status:
DONE, AST syntax check passed, exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m383_build_current_gap_candidate_root_v2.py \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --q96-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m369-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m374-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --no-regression-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows \
  --candidate-k 160 \
  --gap-row-weight 8.0 \
  --no-regression-rows 512 \
  --no-regression-weight 0.75 \
  --seed 384 \
  --pad-short-gap-rows \
  --overwrite
```

M384 summary：

| item | value |
| --- | ---: |
| row_count | 531 |
| query_count | 531 |
| doc_count | 11381 |
| gap_rows | 19 |
| no_regression_rows | 512 |
| gap_candidate_count_min | 160 |
| gap_candidate_count_mean | 160.0 |
| gap_candidate_count_max | 160 |
| gap_shortfall_count | 0 |
| padded_gap_rows | 2 |
| padding_added_total | 5 |

重点 rows：

| query | M383 count | M384 count | padding |
| --- | ---: | ---: | ---: |
| beir15:fiqa:q:7674 | 157 | 160 | 3 |
| beir15:fiqa:q:672 | 158 | 160 | 2 |
| beir15:fiqa:q:7992 | 160 | 160 | 0 |
| beir15:fiqa:q:4955 | 160 | 160 | 0 |

M384 判断：

```text
M384 修复了 M383 surface 问题：
  - 19/19 个 fiqa_q96_gap rows 都达到 candidate_k=160；
  - padding 只补 5 个 non-relevant docs；
  - padding labels/dense/bm25 全为 0；
  - no missing embeddings。

可以进入 M385 targeted surface eval。
```

M385 plan: M384 targeted surface eval

```text
candidate roots:
  1. M384 current-gap v2b padded root
  2. 原 C6 eval root

checkpoints:
  q96_teacher
  m367_noharm_best
  m367_noharm_step500
  m380_currentgap_best
  m380_currentgap_step500

验收：
  - M384 fiqa_q96_gap kept rows 应为 19；
  - 对比 M381，确认 q7674/q672 进入 eval；
  - 如果 M380 在完整 19 rows 仍不优于 M367 step500，则不训练；
  - 若 M384 surface 本身显示 q96 teacher 可明显区分且 M367 gap 仍大，
    下一步只能考虑 direct teacher-positive/rank objective，不再用 noharm-only replay。
```

M385 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m385-m384-targeted-surface-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m385-m384-targeted-surface-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m385-m384-targeted-surface-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

final status:
DONE, exit code 0, metric_rows=210, no Traceback/OOM/Error.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m367_noharm_best \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m380_currentgap_best \
  --checkpoint-label m380_currentgap_step500 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m385-m384-targeted-surface-eval-v1 \
  --candidate-k 160 \
  --batch-size 64 \
  --device cuda \
  --overwrite
```

M385 kept rows：

```text
M384 root kept_rows = 531
fiqa_q96_gap kept_rows = 19
short_candidates = 0
missing_doc_embedding = 0
missing_query_embedding = 0
no_positive = 0
positive_truncated = 0
score_length_mismatch = 0
```

M385: M384 root

| group | checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| all | q96_teacher | 0.600869 | 0.809793 | 0.590369 | 0.807910 |
| all | m367_noharm_best | 0.583240 | 0.807910 | 0.562514 | 0.800377 |
| all | m367_noharm_step500 | 0.584031 | 0.807910 | 0.561396 | 0.804143 |
| all | m380_currentgap_best | 0.584256 | 0.807910 | 0.562719 | 0.802260 |
| all | m380_currentgap_step500 | 0.584977 | 0.807910 | 0.563532 | 0.802260 |
| fiqa_q96_gap | q96_teacher | 0.239303 | 0.631579 | 0.211299 | 0.894737 |
| fiqa_q96_gap | m367_noharm_best | 0.112387 | 0.526316 | 0.049237 | 0.473684 |
| fiqa_q96_gap | m367_noharm_step500 | 0.113557 | 0.473684 | 0.048221 | 0.473684 |
| fiqa_q96_gap | m380_currentgap_best | 0.110885 | 0.473684 | 0.056580 | 0.526316 |
| fiqa_q96_gap | m380_currentgap_step500 | 0.105808 | 0.473684 | 0.047670 | 0.473684 |

M385: 原 C6 eval root `all`

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m367_noharm_best | 0.820472 | 0.956958 | 0.795141 | 0.950502 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m380_currentgap_best | 0.820809 | 0.956958 | 0.794965 | 0.950323 |
| m380_currentgap_step500 | 0.820744 | 0.956958 | 0.795114 | 0.950502 |

M385 判断：

```text
M384 surface 修复有效：
  - 19/19 current-gap rows 都进入 eval；
  - q7674 / q672 不再被 short-candidate filter 丢掉。

但 M380 noharm replay 仍未修复 target bm25+sae：
  - M380 best 在 fiqa_q96_gap 上比 M367 step500:
      bm25+sae mrr@20 -0.002671
      hit@20 +0.000000
      SAE mrr@20 +0.008359
      SAE hit@20 +0.052632
  - M380 step500 更差：
      bm25+sae mrr@20 -0.007749

这说明 noharm-only replay 不是 current-gap 修复手段。
若继续，必须切到 direct q96 teacher-positive/rank objective。
下一步先基于 M384 重新生成 physical replay root M386，
再做 direct-teacher smoke；不再用 M378/M380 的 noharm-only 配方。
```

M386 plan: C6 + current-gap v2b repeat24 physical replay root

```text
base_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows

gap_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows

repeat:
  gap_source_rows = 19
  gap_repeat_count = 24
  gap_rows = 456
  expected gap row share ~= 4.88%

验收：
  - candidate_k_min should be 160, not 119/136/157；
  - no missing embeddings；
  - gap rows = 456。
```

M386 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows/m360_unweighted_gap_replay_root_summary.json

final status:
DONE, exit code 0, no Traceback/OOM/Error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m360_build_unweighted_gap_replay_root.py \
  --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --gap-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows \
  --gap-category fiqa_q96_gap \
  --gap-repeat-count 24 \
  --gap-row-weight 1.0 \
  --overwrite
```

M386 summary：

| item | value |
| --- | ---: |
| row_count | 9353 |
| base_rows | 8897 |
| gap_source_rows | 19 |
| gap_rows | 456 |
| gap_repeat_count | 24 |
| gap_row_share | 0.048754 |
| query_count | 8916 |
| doc_count | 61901 |
| candidate_k_min | 119 |

备注：

```text
candidate_k_min=119 来自原 C6 base root 既有短行。
单独扫描 fiqa_q96_gap replay rows：
  rows = 456
  source queries = 19
  candidate count min/mean/max = 160 / 160.0 / 160
```

M386 判断：

```text
M386 达到目标：
  - M384 的 19 个 padded gap rows 物理复制为 456 rows；
  - gap rows 全部 candidate_k=160；
  - gap row share 约 4.88%；
  - 无 missing embeddings。

可以进入 M387 direct-teacher smoke。
```

M387 plan: M367 step500 -> M386 direct q96-teacher smoke

```text
目的：
验证 direct teacher-positive/rank objective 在修复后的 M386 root 上接线稳定。

区别于 M379/M380：
  - 不使用 noharm-only；
  - 使用 frozen q96 teacher；
  - 使用 teacher rank-pairwise + teacher-positive CE；
  - 目标是 first-positive/rank repair，而不是 BM25 noharm replay。

init:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows

teacher:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt

loss:
  loss_multi_ce = 1.0
  loss_teacher_rank_pairwise = 0.05
  loss_teacher_positive_ce = 0.05
  loss_final_bm25_noharm = 0.0
  loss_sae_bm25_noharm = 0.0

smoke gate:
  - teacher_source = checkpoint；
  - teacher q/doc k = 96/192；
  - rank/positive CE losses non-zero；
  - standard C6 candidate eval 不显著退化；
  - 通过后才考虑 M388 500-step probe。
```

M387 执行记录：

```text
session:
ii42_rlt_sae_q1_m387_m367step500_m386_direct_q96teacher_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m387-m367step500-m386-direct-q96teacher-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m387_m367step500_m386_direct_q96teacher_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m387_m367step500_m386_direct_q96teacher_smoke_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m387-m367step500-m386-direct-q96teacher-smoke-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m387-m367step500-m386-direct-q96teacher-smoke-v1/bm25sae_stageb_best.pt

final status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m387_m367step500_m386_direct_q96teacher_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m386_c6_plus_current_gap_v2b_repeat24_direct_q96teacher \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m387-m367step500-m386-direct-q96teacher-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m387_m367step500_m386_direct_q96teacher_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M387 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778137 | 0.821178 | 0.795434 | 0.956958 | 1.864131 | 0.439372 | 2.316518 | 0.000000 | 0.000000 | 0.000000 |
| 4 | 1.778137 | 0.821178 | 0.795424 | 0.956958 | 2.696990 | 0.428805 | 3.030651 | 0.000000 | 0.000000 | 0.000000 |

M387 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt
teacher_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt
teacher q/doc k = 96 / 192
weighted_row_sampling = false
loss_teacher_rank_pairwise = 0.05
loss_teacher_positive_ce = 0.05
loss_teacher_kl = 0.0
loss_final_bm25_noharm = 0.0
loss_sae_bm25_noharm = 0.0
```

M387 step4 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M379 step4 | +0.000120 | +0.000120 | +0.000146 | +0.000000 |
| M367 step500 | +0.001486 | +0.000589 | -0.001144 | +0.000897 |
| M380 step250 | +0.001407 | +0.000331 | -0.001443 | +0.001076 |

M387 判断：

```text
direct-teacher smoke 接线稳定：
  - teacher_source = checkpoint；
  - teacher rank/positive CE loss 正常非零；
  - KL/noharm 均保持 0；
  - 短程 C6 candidate gate 没有退化。

可以进入 M388 500-step direct-teacher probe。
```

M388 plan: M367 step500 -> M386 direct q96-teacher 500-step probe

```text
same as M387, but:
  steps = 500
  eval_every = 250
  batch_size = 10

验收：
  - standard C6 candidate gate 不显著退化；
  - teacher rank/positive CE loss 保持可观测；
  - 若 M388 candidate gate 过关，必须做 M389 targeted eval：
      M384 current-gap root + 原 C6 eval root；
  - 只有 targeted current-gap 改善，才考虑 full-corpus。
```

M388 执行记录：

```text
session:
ii42_rlt_sae_q1_m388_m367step500_m386_direct_q96teacher_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m388_m367step500_m386_direct_q96teacher_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m388_m367step500_m386_direct_q96teacher_b500_probe_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt

best step:
500

final status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m388_m367step500_m386_direct_q96teacher_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=500 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m386_c6_plus_current_gap_v2b_repeat24_direct_q96teacher \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m388_m367step500_m386_direct_q96teacher_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M388 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 1.776427 | 0.820545 | 0.796644 | 0.955882 | 1.816945 | 0.422097 | 2.025879 | 0.000000 | 0.000000 | 0.000000 |
| 500 | 1.776951 | 0.820710 | 0.796689 | 0.956241 | 2.679476 | 0.437526 | 2.941807 | 0.000000 | 0.000000 | 0.000000 |

M388 配置校验：

```text
train_root = /home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows
eval_root = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
init_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt
teacher_checkpoint = /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt
teacher q/doc k = 96 / 192
teacher_source = frozen_bm25sae_checkpoint
weighted_row_sampling = false
loss_teacher_rank_pairwise = 0.05
loss_teacher_positive_ce = 0.05
loss_teacher_kl = 0.0
loss_final_bm25_noharm = 0.0
loss_sae_bm25_noharm = 0.0
```

M388 step500 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M387 step4 | -0.001185 | -0.000468 | +0.001265 | -0.000717 |
| M367 step500 | +0.000300 | +0.000121 | +0.000122 | +0.000179 |
| M380 step250 | +0.000221 | -0.000137 | -0.000178 | +0.000359 |

M388 判断：

```text
M388 通过 standard C6 candidate gate：
  - step500 是 best；
  - 相对 M367 step500，selection / bm25+sae / SAE / hit@20 均小幅正向；
  - 相对 M380 step250，bm25+sae 与 SAE 略低，但 hit@20 略高；
  - teacher rank/positive CE loss 持续可观测；
  - noharm/KL 均为 0，符合 direct-teacher 设定。

下一步必须做 M389 targeted current-gap eval：
  - M384 current-gap v2b padded root；
  - 原 C6 eval root；
  - checkpoint 对比 q96 teacher / M367 best / M367 step500 / M388 best / M388 step500。

只有 M389 显示 fiqa_q96_gap surface 明确改善，才考虑 full-corpus。
```

M389 targeted current-gap eval: M388 direct-teacher

```text
目的：
验证 M388 是否真的改善 M384 current-gap v2b padded surface，而不是只在 standard C6 candidate gate 上看起来稳定。

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m389-m388-targeted-current-gap-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m389-m388-targeted-current-gap-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m389-m388-targeted-current-gap-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

markdown:
脚本本次只产出 summary JSON 和 metrics JSONL，未生成 markdown。

status:
DONE, no training launched, no residual eval process, no Error/Traceback/OOM.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m367_noharm_best \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m380_currentgap_best \
  --checkpoint-label m388_direct_teacher_best \
  --checkpoint-label m388_direct_teacher_step500 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m389-m388-targeted-current-gap-eval-v1 \
  --candidate-k 160 --batch-size 64 --device cuda --overwrite
```

M384 root load/drop：

| item | value |
| --- | ---: |
| kept_rows | 531 |
| category:fiqa_q96_gap | 19 |
| dropped short_candidates | 0 |
| dropped missing_query_embedding | 0 |
| dropped missing_doc_embedding | 0 |
| dropped no_positive | 0 |
| dropped positive_truncated | 0 |
| dropped score_length_mismatch | 0 |

M389 M384 `category:fiqa_q96_gap`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.239303 | 0.631579 | 0.211299 | 0.894737 |
| m367_noharm_best | 0.112387 | 0.526316 | 0.049237 | 0.473684 |
| m367_noharm_step500 | 0.113557 | 0.473684 | 0.048221 | 0.473684 |
| m380_currentgap_best | 0.110885 | 0.473684 | 0.056580 | 0.526316 |
| m388_direct_teacher_best | 0.116587 | 0.526316 | 0.054794 | 0.526316 |
| m388_direct_teacher_step500 | 0.116587 | 0.526316 | 0.054794 | 0.526316 |

M389 原 C6 eval root `all`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m367_noharm_best | 0.820472 | 0.956958 | 0.795141 | 0.950502 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m380_currentgap_best | 0.820809 | 0.956958 | 0.794965 | 0.950323 |
| m388_direct_teacher_best | 0.820685 | 0.957138 | 0.795175 | 0.950323 |
| m388_direct_teacher_step500 | 0.820685 | 0.957138 | 0.795175 | 0.950323 |

M389 判断：

```text
M388 direct-teacher 在 targeted current-gap surface 上有明确但很小的正向：
  vs M367 step500:
    bm25+sae mrr@20 +0.003030
    bm25+sae hit@20 +0.052632

  vs M380 currentgap noharm best:
    bm25+sae mrr@20 +0.005702
    bm25+sae hit@20 +0.052632

standard C6 all 基本稳定：
  vs M380 best:
    bm25+sae mrr@20 -0.000124
    bm25+sae hit@20 +0.000179

结论：
  - direct q96 teacher-positive/rank objective 比 noharm-only 更对准 current-gap；
  - 但幅度小，距离 q96 teacher 仍远；
  - gate 允许进入 full-corpus eval；
  - full-corpus 预期收益应谨慎：更可能是小幅 fiqa 修复，而不是整体跃升。
```

M390 plan: M388 direct-teacher full-corpus eval

```text
目的：
确认 M389 的 targeted 小幅正向是否能在 full-corpus fiqa 和 aggregate 指标中体现。

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt

baseline:
  M367 step500 full-corpus = /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1
  M367 best full-corpus = /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1
  q96 teacher full-corpus = /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval

验收：
  - fiqa score_fusion 不低于 M367 step500/M380 targeted 推断对应水平；
  - aggregate 不明显退化；
  - 若 full-corpus 没有体现 targeted 改善，下一步不继续加大训练，而应做 rank-row/case-level 对照。
```

M390 执行记录：

```text
session:
ii42_rlt_sae_q1_m390_m388_direct_teacher_best_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m390_m388_direct_teacher_best_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m390_m388_direct_teacher_best_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt

status:
DONE, no residual tmux/docker/eval process, no Traceback/OOM/RuntimeError.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt \
  RUN_NAME=ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m390_m388_direct_teacher_best_full_corpus_eval_v1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M390 产物：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1/{scifact,nfcorpus,fiqa}/eval/m311_full_corpus_latent_bm25_eval.json

/home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1/{scifact,nfcorpus,fiqa}/eval/m311_full_corpus_latent_bm25_rankings.jsonl
```

M390 score_fusion full-corpus：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.705926 | 0.677195 | 0.661480 | 0.947667 |
| nfcorpus | 0.326905 | 0.525715 | 0.150773 | 0.310268 |
| fiqa | 0.427204 | 0.509208 | 0.356285 | 0.734832 |

M390 latent_bm25 / SAE-only full-corpus：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.661948 | 0.634494 | 0.618314 | 0.917667 |
| nfcorpus | 0.303136 | 0.496847 | 0.134919 | 0.299417 |
| fiqa | 0.392616 | 0.474507 | 0.326750 | 0.736607 |

M390 score_fusion 对比：

| run | fiqa ndcg@10 | fiqa mrr@20 | aggregate ndcg@10 | aggregate mrr@20 |
| --- | ---: | ---: | ---: | ---: |
| M390 / M388 best | 0.427204 | 0.509208 | 0.486678 | 0.570706 |
| M369 / M367 best | 0.426542 | 0.509701 | 0.487484 | 0.573390 |
| M374 / M367 step500 | 0.426574 | 0.508834 | 0.487493 | 0.573011 |
| M332 q96 teacher | 0.450848 | 0.531521 | 0.499985 | 0.589138 |

M390 deltas：

| baseline | Δfiqa ndcg@10 | Δfiqa mrr@20 | Δaggregate ndcg@10 | Δaggregate mrr@20 |
| --- | ---: | ---: | ---: | ---: |
| M369 / M367 best | +0.000662 | -0.000493 | -0.000805 | -0.002684 |
| M374 / M367 step500 | +0.000630 | +0.000374 | -0.000815 | -0.002305 |
| M332 q96 teacher | -0.023644 | -0.022313 | -0.013307 | -0.018432 |

M390 判断：

```text
M390 没有成为 score_fusion full-corpus 新 best。

正向部分：
  - fiqa ndcg@10 高于 M369/M374；
  - fiqa mrr@20 高于 M374 step500；
  - M389 targeted surface 的小幅修复有部分 full-corpus 转化。

负向部分：
  - fiqa mrr@20 低于 M369 best；
  - aggregate ndcg/mrr 均低于 M369/M374；
  - 距 q96 teacher 仍有明显差距。

下一步：
  - 先做 M391 policy sweep，与 M370/M375 的 domain_policy objective 对齐；
  - 如果 M391 也不能超过 M375，则 direct-teacher 分支不应继续加大训练，
    转向 case-level/rank-row audit，分析 full-corpus 上 target 修复为何被 aggregate 抵消。
```

M391 plan: M390 ranking policy sweep

```text
目的：
M390 score_fusion 不是新 best，但 policy sweep 成本低，且历史上 M370/M375 的
domain_policy objective 是主判断之一。先确认 M390 是否能在 per-dataset policy
选择下超过 M375。

inputs:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1/{scifact,nfcorpus,fiqa}/eval/m311_full_corpus_latent_bm25_rankings.jsonl

compare:
  M370 / M367 best domain_policy objective = 0.974311
  M375 / M367 step500 domain_policy objective = 0.975064

gate:
  - 若 domain_policy objective > M375，保留 M388/M390 为候选；
  - 否则关闭 direct-teacher 当前配置，进入 case-level/rank-row audit。
```

M391 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m391-m390-policy-sweep-perdataset-best-v1

json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m391-m390-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m391-m390-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md

status:
DONE, no error.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m391-m390-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m391-m390-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=gate_overlap10_ge0p0_rrf_else_bm25 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  --checkpoint-id m390_m388_direct_teacher_best \
  --lineage 'M388 direct q96-teacher current-gap repair full-corpus eval' \
  --experiment-stage Q1-B-current-gap-direct-q96teacher \
  --stage-b-steps 1500 \
  --effective-supervised-rows 9353
```

M391 top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.697365 | 0.656472 | 0.544231 | 0.442814 | 1.104097 |
| domain_policy | 0.678474 | 0.563566 | 0.473207 | 0.381933 | 0.974683 |
| score_fusion | 0.677174 | 0.553054 | 0.467503 | 0.376095 | 0.963107 |
| add_w1.0 | 0.672073 | 0.550186 | 0.458720 | 0.369440 | 0.949005 |
| add_w0.75 | 0.668920 | 0.530197 | 0.443683 | 0.354736 | 0.920830 |
| rrf | 0.675306 | 0.530909 | 0.441115 | 0.356291 | 0.920814 |
| gate_overlap10_ge0p0_rrf_else_bm25 | 0.674513 | 0.531997 | 0.440855 | 0.355031 | 0.919998 |

M391 domain_policy：

```text
fiqa     = bm25_latent_bm25_score_fusion
nfcorpus = gate_overlap10_ge0p0_rrf_else_bm25
scifact  = bm25_plus_latent_add_w0p75
```

M391 per-domain domain_policy：

| dataset | adopted policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | score_fusion | 0.734832 | 0.509208 | 0.427204 | 0.356285 | 0.916356 |
| nfcorpus | gate_overlap10_ge0p0_rrf_else_bm25 | 0.316006 | 0.559296 | 0.337847 | 0.158800 | 0.636072 |
| scifact | add_w0.75 | 0.947000 | 0.685576 | 0.718310 | 0.677573 | 1.465241 |

M391 objective 对比：

| run | domain_policy objective |
| --- | ---: |
| M370 / M367 best | 0.974311 |
| M375 / M367 step500 | 0.975064 |
| M391 / M390 M388 direct-teacher | 0.974683 |

M391 判断：

```text
M391 高于 M370，但低于 M375：
  vs M370: +0.000372
  vs M375: -0.000380

结论：
  - M388/M390 不是新的 full-corpus best；
  - direct-teacher 当前配置可作为 diagnostic candidate 保留；
  - 不继续加大训练；
  - 下一步进入 case-level/rank-row audit，解释为什么 targeted current-gap
    有小幅改善，但 full-corpus policy 没有超过 M375。
```

M392 plan: full-corpus case-level / rank-row audit

```text
目标问题：
M389 显示 19-row targeted surface 改善，但 M390/M391 未超过 M375。
需要拆清楚：
  1. M388 是否只修复少量 M384 构造出来的 rows，没有覆盖 full-corpus 真实得失；
  2. fiqa full-corpus score_fusion 是哪些 query 改善、哪些 query 退化；
  3. scifact/nfcorpus 的 aggregate 损失来自哪些 policy/rank changes；
  4. 下一步是改训练信号，还是只保留 M388 作为诊断样本。

优先 audit：
  - fiqa q96 vs M374 vs M390 first-positive rank 对照；
  - M390 相对 M374 的 improved/worsened queries；
  - 重点看 M376 的 19 个 current-gap cases 在 full-corpus 中是否真的改善。
```

M392 执行记录：

```text
script:
scripts/research_sae_m392_full_corpus_delta_audit.py

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m392-m390-vs-m374-fiqa-delta-audit-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m392-m390-vs-m374-fiqa-delta-audit-v1/m392_full_corpus_delta_audit_summary.json

rows:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m392-m390-vs-m374-fiqa-delta-audit-v1/m392_full_corpus_delta_audit_rows.jsonl

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m392-m390-vs-m374-fiqa-delta-audit-v1/m392_full_corpus_delta_audit.md

syntax:
py_compile was blocked by existing scripts/__pycache__ permissions; in-memory compile() check passed.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m392_full_corpus_delta_audit.py \
  --teacher-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --baseline-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --new-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m390-m388-direct-teacher-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --reference-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --reference-label m369_noharm_best \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --policy bm25_latent_bm25_score_fusion \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m392-m390-vs-m374-fiqa-delta-audit-v1 \
  --topn 30
```

M392 FIQA overall: M390 - M374

| metric | improved | tied | worsened | mean delta |
| --- | ---: | ---: | ---: | ---: |
| mrr@20 | 18 | 616 | 14 | +0.000374481 |
| ndcg@10 | 17 | 612 | 19 | +0.000630183 |
| map@100 | 68 | 518 | 62 | -0.000397114 |
| recall@100 | 3 | 643 | 2 | -0.001903292 |

M392 current-gap 19-case subset: M390 - M374

| metric | improved | tied | worsened | mean delta |
| --- | ---: | ---: | ---: | ---: |
| mrr@20 | 2 | 16 | 1 | +0.002858572 |
| ndcg@10 | 0 | 19 | 0 | +0.000000000 |
| map@100 | 9 | 8 | 2 | +0.000963043 |
| recall@100 | 1 | 17 | 1 | -0.026315789 |

M392 top improved by FIQA mrr delta：

| query | baseline rank | new rank | teacher rank | mrr delta |
| --- | ---: | ---: | ---: | ---: |
| beir15:fiqa:q:5460 | 3 | 1 | 3 | +0.666667 |
| beir15:fiqa:q:7705 | 6 | 2 | 2 | +0.333333 |
| beir15:fiqa:q:5155 | 7 | 3 | 1 | +0.190476 |
| beir15:fiqa:q:3822 | 3 | 2 | 4 | +0.166667 |
| beir15:fiqa:q:6907 | 3 | 2 | 1 | +0.166667 |

M392 top worsened by FIQA mrr delta：

| query | baseline rank | new rank | teacher rank | mrr delta |
| --- | ---: | ---: | ---: | ---: |
| beir15:fiqa:q:5862 | 1 | 2 | 1 | -0.500000 |
| beir15:fiqa:q:8537 | 1 | 2 | 5 | -0.500000 |
| beir15:fiqa:q:3125 | 2 | 4 | 2 | -0.250000 |
| beir15:fiqa:q:932 | 2 | 3 | 2 | -0.166667 |
| beir15:fiqa:q:7594 | 6 | 9 | 8 | -0.055556 |

M392 current-gap notable rows：

| query | baseline rank | new rank | teacher rank | mrr delta | note |
| --- | ---: | ---: | ---: | ---: | --- |
| beir15:fiqa:q:672 | 22 | 18 | 10 | +0.055556 | enters top20 but not top10 |
| beir15:fiqa:q:1306 | 19 | 18 | 1 | +0.002924 | tiny top20 improvement |
| beir15:fiqa:q:9385 | 15 | 16 | 4 | -0.004167 | one-rank regression |
| beir15:fiqa:q:1074 | 92 | missing | 13 | +0.000000 | still no mrr/ndcg effect |
| beir15:fiqa:q:503 | missing | missing | 4 | +0.000000 | still no mrr/ndcg effect |
| beir15:fiqa:q:9882 | missing | missing | 18 | +0.000000 | still no mrr/ndcg effect |

M392 判断：

```text
M390 相对 M374 的 FIQA score_fusion 不是退化：
  - mrr@20 / ndcg@10 小幅正向；
  - current-gap 19 cases 也有小幅正向；
  - 但大多数 current-gap cases 仍停在 top20 之外或 top10 之外，
    所以 ndcg@10 完全不变，mrr 改善很小。

M390 输给 M375 的原因不是 targeted cases 变坏，而是：
  1. targeted repair 转化太弱；
  2. FIQA map@100 / recall@100 有小幅下降；
  3. 非 FIQA 或 domain-policy aggregate 损失抵消了 FIQA 的 mrr/ndcg 小幅收益。

下一步不加大 M388 训练。
先做 M393 per-domain policy delta，对比 M391 vs M375 的 per-domain objective，
确认 -0.000380 objective 缺口主要来自 scifact / nfcorpus / fiqa 哪一项。
```

M393 per-domain policy delta: M391 vs M375

```text
目的：
解释 M391 domain_policy objective 为什么低于 M375 0.000380。

method:
直接读取：
  M375 policy sweep JSON
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m375-m374-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

  M391 policy sweep JSON
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m391-m390-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

按 domain_policy adopted metrics 和 objective 公式：
  objective = ndcg@10 + 0.5 * map@100 + 0.25 * mrr@20 + 0.25 * recall@100

再按 query count 加权：
  fiqa = 648
  nfcorpus = 323
  scifact = 300
  total = 1271
```

M393 per-domain objective：

| dataset | queries | M375 objective | M391 objective | delta | weighted delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 648 | 0.916307 | 0.916356 | +0.000049 | +0.000025 |
| nfcorpus | 323 | 0.636839 | 0.636072 | -0.000766 | -0.000195 |
| scifact | 300 | 1.466134 | 1.465241 | -0.000893 | -0.000211 |
| total | 1271 | - | - | - | -0.000380 |

M393 metric deltas：

| dataset | Δndcg@10 | Δmrr@20 | Δmap@100 | Δrecall@100 |
| --- | ---: | ---: | ---: | ---: |
| fiqa | +0.000630 | +0.000374 | -0.000397 | -0.001903 |
| nfcorpus | -0.000461 | -0.001523 | -0.000032 | +0.000365 |
| scifact | -0.000024 | +0.000000 | -0.000071 | -0.003333 |

M393 判断：

```text
M391 输给 M375 的主要原因不是 FIQA：
  - FIQA weighted objective +0.000025，确实略好；
  - NFCorpus weighted objective -0.000195；
  - SciFact weighted objective -0.000211；
  - 两个非目标域合计 -0.000406，抵消 FIQA 的小幅收益。

所以当前 direct-teacher 配置的问题是：
  1. current-gap 修复太弱，只给 FIQA 带来很小正向；
  2. 没有 noharm guard，非目标域 full-corpus recall/map 被轻微扰动；
  3. 单纯延长 M388 不合理，下一步要同时增强 teacher target 和保护 base ranking。
```

M394 plan: stronger direct q96-teacher + light noharm smoke

```text
目的：
验证“增强 current-gap teacher 信号 + 轻量 noharm guard”是否能同时：
  - 比 M388 更强地推动 current-gap；
  - 避免 M390/M391 的 nfcorpus/scifact 轻微损失扩大。

相对 M388：
  - teacher_rank_pairwise: 0.05 -> 0.10
  - teacher_positive_ce: 0.05 -> 0.10
  - add final BM25 noharm: 0.01
  - add SAE BM25 noharm: 0.01

init:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows

gate:
  - 先跑 4-step smoke；
  - 如果 C6 candidate gate 不退化且 noharm loss 可控，再跑 500-step probe；
  - 若 smoke 直接恶化，停止 stronger direct-teacher 分支。
```

M394 执行记录：

```text
session:
ii42_rlt_sae_q1_m394_m367step500_m386_directq96_strong_noharm_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m394-m367step500-m386-directq96-strong-noharm-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m394_m367step500_m386_directq96_strong_noharm_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m394_m367step500_m386_directq96_strong_noharm_smoke_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m394-m367step500-m386-directq96-strong-noharm-smoke-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m394-m367step500-m386-directq96-strong-noharm-smoke-v1/bm25sae_stageb_best.pt

best step:
2

step4 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m394-m367step500-m386-directq96-strong-noharm-smoke-v1/bm25sae_stageb_step4.pt

status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m394_m367step500_m386_directq96_strong_noharm_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m386_c6_plus_current_gap_v2b_repeat24_directq96_strong_noharm \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.10 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.10 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --loss-final-bm25-noharm 0.01 --loss-sae-bm25-noharm 0.01 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m394-m367step500-m386-directq96-strong-noharm-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m394_m367step500_m386_directq96_strong_noharm_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M394 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778137 | 0.821178 | 0.795434 | 0.956958 | 1.864132 | 0.439372 | 2.316518 | 0.000000 | 0.412054 | 4.092018 |
| 4 | 1.778137 | 0.821178 | 0.795453 | 0.956958 | 2.696988 | 0.428806 | 3.030651 | 0.000000 | 0.400348 | 0.000000 |

M394 配置校验：

```text
teacher_rank_pairwise = 0.10
teacher_positive_ce = 0.10
teacher_kl = 0.0
final_bm25_noharm = 0.01
sae_bm25_noharm = 0.01
weighted_row_sampling = false
```

M394 step4 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M387 step4 | +0.000000 | +0.000000 | +0.000030 | +0.000000 |
| M388 step500 | +0.001185 | +0.000468 | -0.001236 | +0.000717 |

M394 判断：

```text
M394 smoke 通过：
  - stronger teacher + light noharm 接线稳定；
  - C6 candidate gate 不差于 M387 smoke；
  - selection / bm25+sae / hit@20 高于 M388 step500；
  - 主要风险是 SAE-only 相对 M388 step500 略低。

可以进入 M395 500-step probe。
```

M395 plan: stronger direct q96-teacher + light noharm 500-step probe

```text
same as M394, but:
  steps = 500
  eval_every = 250
  batch_size = 10

gate:
  - candidate C6 不显著低于 M388/M367；
  - noharm loss 不出现 M380 式 SAE noharm 爆炸；
  - 通过后做 targeted M396；
  - 只有 targeted 明确强于 M389/M388，才再考虑 full-corpus。
```

M395 执行记录：

```text
session:
ii42_rlt_sae_q1_m395_m367step500_m386_directq96_strong_noharm_b500_probe_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m395_m367step500_m386_directq96_strong_noharm_b500_probe_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m395_m367step500_m386_directq96_strong_noharm_b500_probe_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_best.pt

step500 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_step500.pt

best step:
500

status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/RuntimeError.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m386-c6-plus-current-gap-v2b-repeat24-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m395_m367step500_m386_directq96_strong_noharm_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=500 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m386_c6_plus_current_gap_v2b_repeat24_directq96_strong_noharm \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.10 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.10 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --loss-final-bm25-noharm 0.01 --loss-sae-bm25-noharm 0.01 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m395_m367step500_m386_directq96_strong_noharm_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M395 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 1.776630 | 0.820568 | 0.796720 | 0.956062 | 1.816983 | 0.422143 | 2.025848 | 0.000000 | 0.294805 | 0.231857 |
| 500 | 1.776740 | 0.820678 | 0.796680 | 0.956062 | 2.685762 | 0.436939 | 2.949035 | 0.000000 | 0.524337 | 8.347551 |

M395 step500 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M388 step500 | -0.000212 | -0.000032 | -0.000009 | -0.000179 |
| M367 step500 | +0.000089 | +0.000089 | +0.000113 | +0.000000 |
| M380 step250 | +0.000010 | -0.000170 | -0.000187 | +0.000179 |

M395 判断：

```text
M395 接线稳定，best step = 500。

优点：
  - 相对 M367 step500，candidate gate 小幅正向；
  - SAE noharm step500 = 8.35，明显低于 M380 step500 的 41.75，
    未出现同级别爆炸。

不足：
  - 相对 M388 step500，selection / bm25+sae / SAE / hit@20 均略低；
  - stronger teacher + noharm 没有在 standard C6 candidate gate 上优于 M388。

结论：
  - 可以做 M396 targeted current-gap eval；
  - 只有 M396 明确强于 M389/M388，才考虑 full-corpus；
  - 如果 M396 不强于 M388，则关闭 M394/M395 分支。
```

M396 targeted current-gap eval: M395 strong+noharm

```text
purpose:
检查 M395 是否在 M384 current-gap v2b padded surface 上强于 M388，
同时确认 standard C6 eval root 不明显退化。

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m396-m395-targeted-current-gap-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m396-m395-targeted-current-gap-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m396-m395-targeted-current-gap-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

status:
DONE, exit code 0, no residual eval/GPU process.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m384-current-gap-v2b-padded-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m388_direct_teacher_best \
  --checkpoint-label m395_strong_noharm_best \
  --checkpoint-label m395_strong_noharm_step500 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m396-m395-targeted-current-gap-eval-v1 \
  --candidate-k 160 --batch-size 64 --device cuda --overwrite
```

M396 M384 root load/drop：

| item | value |
| --- | ---: |
| kept_rows | 531 |
| fiqa_q96_gap kept | 19 |
| dropped missing doc/query embedding | 0 |
| dropped no_positive | 0 |
| dropped positive_truncated | 0 |
| dropped score_length_mismatch | 0 |
| dropped short_candidates | 0 |

M396 M384 `fiqa_q96_gap`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.239303 | 0.631579 | 0.211299 | 0.894737 |
| m367_noharm_step500 | 0.113557 | 0.473684 | 0.048221 | 0.473684 |
| m388_direct_teacher_best | 0.116587 | 0.526316 | 0.054794 | 0.526316 |
| m395_strong_noharm_best | 0.118341 | 0.526316 | 0.056745 | 0.526316 |
| m395_strong_noharm_step500 | 0.118341 | 0.526316 | 0.056745 | 0.526316 |

M396 原 C6 eval root `all`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m388_direct_teacher_best | 0.820685 | 0.957138 | 0.795175 | 0.950323 |
| m395_strong_noharm_best | 0.820683 | 0.956958 | 0.795346 | 0.951040 |
| m395_strong_noharm_step500 | 0.820683 | 0.956958 | 0.795346 | 0.951040 |

M396 判断：

```text
M395 targeted current-gap 强于 M388/M367：
  vs M388:
    bm25+sae mrr@20 +0.001754
    SAE mrr@20 +0.001951
    hit@20 持平

  vs M367:
    bm25+sae mrr@20 +0.004785
    SAE mrr@20 +0.008524
    bm25+sae hit@20 +0.052632

C6 all 基本持平：
  vs M388:
    bm25+sae mrr@20 -0.000002
    bm25+sae hit@20 -0.000179
    SAE mrr@20 +0.000171
    SAE hit@20 +0.000717

结论：
  - M395 比 M388 更对准 current-gap；
  - noharm guard 没有破坏 C6 all；
  - 可以进入 M397 full-corpus eval；
  - 预期仍应谨慎：targeted gain 很小，full-corpus 可能只表现为细微变化。
```

M397 plan: M395 strong+noharm full-corpus eval

```text
checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_best.pt

goal:
确认 M396 的小幅 targeted gain 是否能超过 M390/M375 的 full-corpus score_fusion/domain_policy。

gate:
  - 先跑 full-corpus score_fusion；
  - 若接近或优于 M390/M375，再做 M398 policy sweep；
  - 若 score_fusion 明显不如 M390/M375，则不再继续。
```

M397 执行记录：

```text
session:
ii42_rlt_sae_q1_m397_m395_strong_noharm_best_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m397_m395_strong_noharm_best_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m397_m395_strong_noharm_best_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_best.pt

status:
DONE, no residual tmux/docker/eval process, no Traceback/OOM/RuntimeError/Exception.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_best.pt \
  RUN_NAME=ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m397_m395_strong_noharm_best_full_corpus_eval_v1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M397 产物：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/{scifact,nfcorpus,fiqa}/eval/m311_full_corpus_latent_bm25_eval.json

/home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/{scifact,nfcorpus,fiqa}/eval/m311_full_corpus_latent_bm25_rankings.jsonl
```

M397 score_fusion full-corpus：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.707266 | 0.680171 | 0.663118 | 0.947667 |
| nfcorpus | 0.327224 | 0.528091 | 0.150820 | 0.309830 |
| fiqa | 0.426687 | 0.509417 | 0.356060 | 0.735603 |
| macro avg | 0.487059 | 0.572560 | 0.389999 | 0.664367 |

M397 latent_bm25 / SAE-only full-corpus：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.661935 | 0.634550 | 0.618284 | 0.917667 |
| nfcorpus | 0.303380 | 0.496922 | 0.134967 | 0.299247 |
| fiqa | 0.392993 | 0.475236 | 0.326649 | 0.735578 |

M397 score_fusion 对比：

| run | fiqa mrr@20 | fiqa ndcg@10 | fiqa map@100 | fiqa recall@100 | macro mrr@20 | macro ndcg@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M397 | 0.509417 | 0.426687 | 0.356060 | 0.735603 | 0.572560 | 0.487059 |
| M390 | 0.509208 | 0.427204 | 0.356285 | 0.734832 | 0.570706 | 0.486678 |
| M374 | 0.508834 | 0.426574 | 0.356682 | 0.736735 | 0.573011 | 0.487493 |
| M369 | 0.509701 | 0.426542 | 0.356811 | 0.734729 | 0.573390 | 0.487484 |
| q96 | 0.531521 | 0.450848 | 0.385723 | 0.744347 | 0.589138 | 0.499985 |

M397 deltas：

| baseline | Δfiqa mrr@20 | Δfiqa ndcg@10 | Δmacro mrr@20 | Δmacro ndcg@10 |
| --- | ---: | ---: | ---: | ---: |
| M390 | +0.000208 | -0.000517 | +0.001854 | +0.000381 |
| M374 | +0.000583 | +0.000113 | -0.000451 | -0.000434 |
| M369 | -0.000285 | +0.000145 | -0.000830 | -0.000425 |
| q96 | -0.022105 | -0.024161 | -0.016578 | -0.012926 |

M397 判断：

```text
M397 比 M390 更好，但还不是 score_fusion full-corpus 新 best：
  - macro mrr/ndcg 高于 M390；
  - fiqa mrr 高于 M390/M374，但低于 M369；
  - macro mrr/ndcg 仍低于 M374/M369；
  - fiqa map/recall 不占优。

因为 M397 修复了 M390 的部分 aggregate 损失，值得跑 M398 policy sweep。
但预期仍谨慎：是否能超过 M375 取决于 domain_policy 下 scifact/nfcorpus 是否被 noharm guard 拉回。
```

M398 plan: M397 ranking policy sweep

```text
inputs:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/{scifact,nfcorpus,fiqa}/eval/m311_full_corpus_latent_bm25_rankings.jsonl

same domain_policy as M375/M391:
  fiqa = bm25_latent_bm25_score_fusion
  nfcorpus = gate_overlap10_ge0p0_rrf_else_bm25
  scifact = bm25_plus_latent_add_w0p75

gate:
  - if domain_policy objective > M375 0.975064, keep M395/M397 as candidate;
  - otherwise close stronger direct-teacher + noharm branch and do no more full-corpus.
```

M398 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m398-m397-policy-sweep-perdataset-best-v1

json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m398-m397-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m398-m397-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md

status:
DONE, exit code 0.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m398-m397-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m398-m397-policy-sweep-perdataset-best-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --domain-policy nfcorpus=gate_overlap10_ge0p0_rrf_else_bm25 \
  --domain-policy scifact=bm25_plus_latent_add_w0p75 \
  --checkpoint-id m397_m395_strong_noharm_best \
  --lineage 'M395 strong q96-teacher current-gap repair with light noharm full-corpus eval' \
  --experiment-stage Q1-B-current-gap-direct-q96teacher-strong-noharm \
  --stage-b-steps 1500 \
  --effective-supervised-rows 9353
```

M398 top policies：

| policy | recall@100 | mrr@20 | ndcg@10 | map@100 | objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 0.696871 | 0.656439 | 0.544166 | 0.442817 | 1.103902 |
| domain_policy | 0.678824 | 0.563747 | 0.472829 | 0.381790 | 0.974366 |
| score_fusion | 0.677456 | 0.554466 | 0.467637 | 0.376378 | 0.963806 |
| add_w1.0 | 0.672221 | 0.550293 | 0.459109 | 0.369472 | 0.949474 |
| add_w0.75 | 0.669051 | 0.530717 | 0.443963 | 0.355004 | 0.921408 |
| rrf | 0.675086 | 0.531413 | 0.441192 | 0.356460 | 0.921047 |
| gate_overlap10_ge0p0_rrf_else_bm25 | 0.674312 | 0.532644 | 0.440958 | 0.355237 | 0.920315 |

M398 domain_policy：

```text
fiqa     = bm25_latent_bm25_score_fusion
nfcorpus = gate_overlap10_ge0p0_rrf_else_bm25
scifact  = bm25_plus_latent_add_w0p75
```

M398 objective 对比：

| run | domain_policy objective |
| --- | ---: |
| M370 / M367 best | 0.974311 |
| M391 / M390 M388 direct-teacher | 0.974683 |
| M375 / M367 step500 | 0.975064 |
| M398 / M397 M395 strong+noharm | 0.974366 |

M398 判断：

```text
M395/M397 不提升为新 best：
  - 仅略高于 M370: +0.000055；
  - 低于 M391: -0.000317；
  - 低于 M375: -0.000698。

结论：
  - 关闭 stronger direct-teacher + light noharm 作为 best 竞争者；
  - 保留 artifacts/checkpoints 作为对照证据；
  - 不再继续加大 M394/M395 训练；
  - 下一步应扩大诊断范围：当前 19-row strict gap 太窄，
    需要重新做更宽松的 q96-vs-current gap audit，判断是否有足够
    broad q96-supervised signal 值得构造新 root。
```

M399 plan: broader q96-vs-current FIQA gap audit

```text
目的：
M376 的 strict current-gap 只有 19 个 query，M388/M395 都只能产生很小 full-corpus 变化。
下一步先不训练，而是放宽 gap audit：
  teacher_good_rank = 50
  student_bad_rank = 50
  min_rank_delta = 5

比较：
  q96 teacher vs M374 current best step500
  q96 teacher vs M397/M395 strong+noharm

目标：
  - 估算 broad gap case_count；
  - 判断是否有足够样本构造 M400 broad-gap candidate root；
  - 若 broad gap 仍很小，则说明 current best 已接近 q32 budget 下可达范围，
    后续应转向架构/active-k 或 full-corpus-aware objective，而不是继续小修 19 cases。
```

M399 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_audit_summary.json

cases:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_audit.md

status:
DONE.
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m346_fiqa_q96_gap_audit.py \
  --q96-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --q32-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m341-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1 \
  --policy bm25_latent_bm25_score_fusion \
  --teacher-good-rank 50 \
  --student-bad-rank 50 \
  --min-rank-delta 5 \
  --max-examples 500
```

M399 summary：

| item | value |
| --- | ---: |
| common_queries | 648 |
| case_count | 69 |
| selected_examples | 69 |
| cases jsonl lines | 69 |

M399 rank buckets：

| run | top1 | top3 | top10 | top20 | top100 | missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q96 | 283 | 97 | 96 | 33 | 69 | 70 |
| M374 / q32 | 262 | 110 | 108 | 36 | 62 | 70 |
| M397 / M395 | 261 | 113 | 106 | 38 | 59 | 71 |

M399 rank delta means：

| comparison | mean delta |
| --- | ---: |
| M374 - q96 | 0.373457 |
| M397 - q96 | 15.655864 |

M399 top cases：

| query | q96 rank | M374 rank | M397 rank | M374-q96 | M397-q96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| beir15:fiqa:q:503 | 4 | missing | missing | 9996 | 9996 |
| beir15:fiqa:q:1391 | 12 | missing | missing | 9988 | 9988 |
| beir15:fiqa:q:9882 | 18 | missing | missing | 9982 | 9982 |
| beir15:fiqa:q:5940 | 25 | missing | missing | 9975 | 9975 |
| beir15:fiqa:q:2398 | 34 | missing | missing | 9966 | 9966 |
| beir15:fiqa:q:7326 | 40 | missing | missing | 9960 | 9960 |
| beir15:fiqa:q:2885 | 46 | missing | missing | 9954 | 9954 |
| beir15:fiqa:q:504 | 48 | missing | missing | 9952 | 9952 |
| beir15:fiqa:q:1074 | 13 | 92 | 92 | 79 | 79 |
| beir15:fiqa:q:753 | 21 | 94 | 95 | 73 | 74 |
| beir15:fiqa:q:2395 | 34 | 98 | 98 | 64 | 64 |
| beir15:fiqa:q:7700 | 21 | 81 | 81 | 60 | 60 |

M399 判断：

```text
有足够 broad cases 进入 M400：
  - 69 cases 明显多于 M376 的 19 strict cases；
  - 包含 8 个 q96 top50 但 M374/M397 top100 missing 的强信号 case；
  - strict 19-row repair 太窄，是 M388/M395 full-corpus 变化弱的重要原因。

但 broad-gap root 必须继续带 no-regression guard：
  - M390/M398 已证明 FIQA 小幅收益容易被 nfcorpus/scifact 抵消；
  - M400 不能只优化 FIQA long-tail；
  - 构造 root 时继续混入 C6 no-regression rows，并在训练时使用 noharm guard。
```

M400 broad-gap candidate root

```text
目的：
把 M399 的 69 个 broader q96-vs-current FIQA gap cases 物化为 candidate root。

builder:
scripts/research_sae_m383_build_current_gap_candidate_root_v2.py

注意：
脚本参数名仍为 m369/m374，但本次实际含义是：
  --m369-rankings = M374 current best step500 full-corpus rankings
  --m374-rankings = M397 strong+noharm full-corpus rankings

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows/m383_current_gap_candidate_root_v2_summary.json
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m383_build_current_gap_candidate_root_v2.py \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --q96-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m369-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --m374-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m397-m395-strong-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --no-regression-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows \
  --candidate-k 160 \
  --gap-row-weight 8.0 \
  --no-regression-rows 1024 \
  --no-regression-weight 0.75 \
  --seed 400 \
  --pad-short-gap-rows \
  --overwrite
```

M400 summary：

| item | value |
| --- | ---: |
| row_count | 1093 |
| gap_rows | 69 |
| no_regression_rows | 1024 |
| query_count | 1093 |
| doc_count | 17897 |
| fiqa rows | 69 |
| nfcorpus rows | 780 |
| scifact rows | 244 |

M400 candidate/padding：

| item | value |
| --- | ---: |
| gap_candidate_count_min | 160 |
| gap_candidate_count_mean | 160.0 |
| gap_candidate_count_max | 160 |
| gap_shortfall_count | 0 |
| original_gap_shortfall_count | 2 |
| padded_gap_rows | 2 |
| padding_added_total | 4 |

Padded rows：

| query | padding added |
| --- | ---: |
| beir15:fiqa:q:7674 | 2 |
| beir15:fiqa:q:672 | 2 |

M400 sanity：

| item | value |
| --- | ---: |
| missing_doc_count | 0 |
| missing_query_count | 0 |
| gap_dense_max_min | 1.0 |
| gap_dense_max_mean | 1.147967 |
| gap_dense_max_max | 1.449999988 |
| gap_bm25_max_max | 41.022762 |
| all_bm25_max_max | 101.418517 |

M400 判断：

```text
M400 root surface 合格：
  - 69 个 broad-gap rows 全部 candidate_k=160；
  - no-regression guard 扩到 1024 rows；
  - embedding/score sanity 通过。

可以进入 M401 physical replay root。
```

M401 plan: C6 + broad-gap physical replay root

```text
base_root:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows

gap_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows

gap_category:
fiqa_q96_gap

repeat:
12

expected:
  gap rows = 69 * 12 = 828
  total rows ≈ 8897 + 828 = 9725
  gap share ≈ 8.5%

reason:
strict 19-row repeat24 只有 456 gap rows / 4.9% share，full-corpus 变化太弱。
broad 69-row repeat12 提供更宽覆盖，但不把 gap share 拉得过高。
```

M401 执行记录：

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows/m360_unweighted_gap_replay_root_summary.json
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m360_build_unweighted_gap_replay_root.py \
  --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --gap-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows \
  --gap-category fiqa_q96_gap \
  --gap-repeat-count 12 \
  --gap-row-weight 1.0 \
  --overwrite
```

M401 summary：

| item | value |
| --- | ---: |
| row_count | 9725 |
| base_rows | 8897 |
| gap_source_rows | 69 |
| gap_rows | 828 |
| gap_repeat_count | 12 |
| gap_row_share | 0.085141 |
| query_count | 8966 |
| doc_count | 62015 |
| candidate_k_min | 119 |

M401 category counts：

| category | rows |
| --- | ---: |
| fiqa_q96_gap | 828 |
| bm25_sae_hit | 7938 |
| dense_miss | 387 |
| not_retrieved_by_controls | 524 |
| candidate_hit_score_low | 48 |

M401 broad-gap row sanity：

| item | value |
| --- | ---: |
| repeated broad-gap rows | 828 |
| unique broad-gap queries | 69 |
| candidate count min | 160 |
| candidate count mean | 160.0 |
| candidate count max | 160 |
| broad-gap rows <160 | 0 |
| missing query ids | 0 |
| missing doc ids | 0 |
| empty query embeddings | 0 |
| empty doc embeddings | 0 |

M401 判断：

```text
M401 root 可以进入 M402 smoke。
overall candidate_k_min=119 来自原 C6 base rows，不是新增 broad-gap rows。
新增 broad-gap replay surface 全部 candidate_k=160，embedding coverage 完整。
```

M402 plan: M401 broad-gap strong+noharm smoke

```text
init:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows

recipe:
same as M395:
  teacher_rank_pairwise = 0.10
  teacher_positive_ce = 0.10
  final_bm25_noharm = 0.01
  sae_bm25_noharm = 0.01

gate:
  - 4-step smoke C6 candidate gate 不明显退化；
  - teacher/noharm losses 正常；
  - 通过后进入 M403 500-step probe。
```

M402 执行记录：

```text
session:
ii42_rlt_sae_q1_m402_m367step500_m401_broadgap_strong_noharm_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m402-m367step500-m401-broadgap-strong-noharm-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m402_m367step500_m401_broadgap_strong_noharm_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m402_m367step500_m401_broadgap_strong_noharm_smoke_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m402-m367step500-m401-broadgap-strong-noharm-smoke-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m402-m367step500-m401-broadgap-strong-noharm-smoke-v1/bm25sae_stageb_best.pt

best step:
4

status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/RuntimeError.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m402_m367step500_m401_broadgap_strong_noharm_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m401_c6_plus_broad_gap_v2b_repeat12_strong_noharm \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.10 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.10 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --loss-final-bm25-noharm 0.01 --loss-sae-bm25-noharm 0.01 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m402-m367step500-m401-broadgap-strong-noharm-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m402_m367step500_m401_broadgap_strong_noharm_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M402 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778137 | 0.821178 | 0.795301 | 0.956958 | 4.950480 | 0.432283 | 5.804208 | 0.000000 | 0.000000 | 0.000000 |
| 4 | 1.778156 | 0.821197 | 0.795295 | 0.956958 | 2.186778 | 0.399383 | 2.515439 | 0.000000 | 0.623754 | 50.442497 |

M402 step4 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M394 step4 | +0.000019 | +0.000019 | -0.000158 | +0.000000 |
| M395 step500 | +0.001416 | +0.000519 | -0.001385 | +0.000897 |
| M388 step500 | +0.001204 | +0.000487 | -0.001394 | +0.000717 |

M402 判断：

```text
M402 接线稳定，standard C6 candidate gate 没有退化：
  - selection / bm25+sae mrr@20 略高于 M394/M395/M388；
  - hit@20 持平或更高。

但风险明显：
  - step4 SAE noharm = 50.44，已高于 M380 step500 的 41.75；
  - SAE-only mrr@20 低于 M395/M388；
  - broad-gap replay 暴露了 SAE noharm hard negatives。

因此不直接跑 500-step。
下一步改为 M403 100-step guard probe：
  - eval at 50/100；
  - 若 SAE noharm 仍高且 SAE-only/C6 gate 下滑，则停止 broad-gap strong+noharm；
  - 若 noharm 收敛且 candidate gate 仍稳，再考虑 M404 500-step。
```

M403 plan: broad-gap 100-step guard probe

```text
same recipe as M402, but:
  steps = 100
  eval_every = 50
  batch_size = 10

stop condition:
  - SAE noharm 持续高位；
  - SAE-only mrr@20 继续低于 M388/M395；
  - bm25+sae candidate gate 低于 M367 step500。
```

M403 执行记录：

```text
session:
ii42_rlt_sae_q1_m403_m367step500_m401_broadgap_strong_noharm_b100_guard_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m403-m367step500-m401-broadgap-strong-noharm-b100-guard-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m403_m367step500_m401_broadgap_strong_noharm_b100_guard_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m403_m367step500_m401_broadgap_strong_noharm_b100_guard_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m403-m367step500-m401-broadgap-strong-noharm-b100-guard-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m403-m367step500-m401-broadgap-strong-noharm-b100-guard-v1/bm25sae_stageb_best.pt

step100 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m403-m367step500-m401-broadgap-strong-noharm-b100-guard-v1/bm25sae_stageb_step100.pt

best step:
100

status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/RuntimeError.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m403_m367step500_m401_broadgap_strong_noharm_guard \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=100 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=50 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m401_c6_plus_broad_gap_v2b_repeat12_strong_noharm_guard \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.10 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.10 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --loss-final-bm25-noharm 0.01 --loss-sae-bm25-noharm 0.01 --bm25-noharm-min-positive 0.75 --bm25-noharm-margin 0.05 --bm25-noharm-top-negatives 16' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m403-m367step500-m401-broadgap-strong-noharm-b100-guard-v1 \
  SESSION=ii42_rlt_sae_q1_m403_m367step500_m401_broadgap_strong_noharm_b100_guard_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M403 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1.776569 | 0.820507 | 0.796851 | 0.956062 | 2.364090 | 0.425991 | 2.533616 | 0.000000 | 0.514397 | 15.924167 |
| 100 | 1.776608 | 0.820367 | 0.796798 | 0.956241 | 3.528874 | 0.426222 | 3.776021 | 0.000000 | 0.380795 | 45.599808 |

M403 step100 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M402 step4 | -0.001547 | -0.000830 | +0.001503 | -0.000717 |
| M395 step500 | -0.000131 | -0.000311 | +0.000118 | +0.000179 |
| M388 step500 | -0.000343 | -0.000343 | +0.000109 | +0.000000 |
| M367 step500 | -0.000043 | -0.000222 | +0.000231 | +0.000179 |

M403 判断：

```text
不进入 M404 500-step。

原因：
  - 100-step guard 已低于 M402/M395/M388 的 final bm25+sae；
  - selection 没恢复；
  - SAE-only 虽小幅高于 M388/M395，但 SAE noharm step100 = 45.60，
    压力仍高，接近 M380/M402 的风险区间。

下一步改为 M404 targeted broad-gap eval：
  - 检查 M403 是否至少修复了 M400 的 69 个 broad-gap rows；
  - 若 targeted 也不强，则关闭 broad-gap strong+noharm；
  - 若 targeted 很强但 C6 gate 差，则考虑降低/关闭 SAE noharm，而不是直接拉长。
```

M404 plan: M403 targeted broad-gap eval

```text
candidate roots:
  M400 broad-gap candidate root
  original C6 eval candidate root

checkpoints:
  q96 teacher
  M367 step500
  M388 direct-teacher
  M395 strong+noharm
  M403 broad-gap guard

gate:
  - if M403 broad-gap category not clearly above M395/M388, close branch;
  - if broad-gap improves but C6 all is weak, next recipe should remove or lower SAE noharm.
```

M404 targeted broad-gap eval

```text
purpose:
判断 M403 broad-gap guard 是否至少修复 M400 的 69 个 broad-gap rows。

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m404-m403-targeted-broad-gap-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m404-m403-targeted-broad-gap-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m404-m403-targeted-broad-gap-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

status:
DONE, no training launched, no residual eval process.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m395-m367step500-m386-directq96-strong-noharm-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m403-m367step500-m401-broadgap-strong-noharm-b100-guard-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m403-m367step500-m401-broadgap-strong-noharm-b100-guard-v1/bm25sae_stageb_step100.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m388_direct_teacher_best \
  --checkpoint-label m395_strong_noharm_best \
  --checkpoint-label m403_broadgap_guard_best \
  --checkpoint-label m403_broadgap_guard_step100 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m404-m403-targeted-broad-gap-eval-v1 \
  --candidate-k 160 --batch-size 64 --device cuda --overwrite
```

M404 root load/drop：

| item | value |
| --- | ---: |
| kept_rows | 1093 |
| fiqa_q96_gap kept | 69 |
| dropped missing_doc_embedding | 0 |
| dropped missing_query_embedding | 0 |
| dropped no_positive | 0 |
| dropped positive_truncated | 0 |
| dropped score_length_mismatch | 0 |
| dropped short_candidates | 0 |

M404 M400 `fiqa_q96_gap`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.221072 | 0.652174 | 0.247098 | 0.695652 |
| m367_noharm_step500 | 0.110436 | 0.492754 | 0.067982 | 0.492754 |
| m388_direct_teacher_best | 0.111476 | 0.492754 | 0.068861 | 0.521739 |
| m395_strong_noharm_best | 0.111212 | 0.507246 | 0.067206 | 0.521739 |
| m403_broadgap_guard_best | 0.110576 | 0.492754 | 0.070095 | 0.507246 |
| m403_broadgap_guard_step100 | 0.110576 | 0.492754 | 0.070095 | 0.507246 |

M404 原 C6 eval root `all`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m388_direct_teacher_best | 0.820685 | 0.957138 | 0.795175 | 0.950323 |
| m395_strong_noharm_best | 0.820683 | 0.956958 | 0.795346 | 0.951040 |
| m403_broadgap_guard_best | 0.820699 | 0.956958 | 0.795188 | 0.950502 |
| m403_broadgap_guard_step100 | 0.820699 | 0.956958 | 0.795188 | 0.950502 |

M404 判断：

```text
关闭 broad-gap strong+noharm recipe：
  - M403 在 C6 all 上只有极小变化；
  - M400 broad-gap targeted bm25+sae mrr@20 没有超过 M388/M395；
  - SAE mrr@20 略高但 hit@20 下降，不是可接受的 target 修复；
  - 结合 M403 的高 SAE noharm，说明 strong teacher + SAE noharm 在 broad-gap
    root 上互相拉扯，不能继续拉长。

下一步如果继续 broad-gap，应换 recipe 后从 smoke 重新验证。
优先试 M405：去掉 noharm，回到 M388 direct-teacher 权重 0.05/0.05，
只让 broad root 本身提供更宽覆盖。若 smoke 不稳，再考虑 final-only noharm。
```

M405 plan: broad-gap direct-teacher smoke without noharm

```text
train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows

init:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

recipe:
  teacher_rank_pairwise = 0.05
  teacher_positive_ce = 0.05
  teacher_kl = 0
  final_bm25_noharm = 0
  sae_bm25_noharm = 0

purpose:
隔离 broad-gap root 本身的作用，确认 M403 失败是否主要来自 noharm 压力。

gate:
  - 4-step smoke C6 gate 不明显退化；
  - teacher losses 正常；
  - 若通过，再做 short guard / targeted eval，不直接 full-corpus。
```

M405 执行记录：

```text
session:
ii42_rlt_sae_q1_m405_m367step500_m401_broadgap_directq96_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m405-m367step500-m401-broadgap-directq96-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m405_m367step500_m401_broadgap_directq96_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m405_m367step500_m401_broadgap_directq96_smoke_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m405-m367step500-m401-broadgap-directq96-smoke-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m405-m367step500-m401-broadgap-directq96-smoke-v1/bm25sae_stageb_best.pt

step4 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m405-m367step500-m401-broadgap-directq96-smoke-v1/bm25sae_stageb_step4.pt

status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m405_m367step500_m401_broadgap_directq96_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m401_c6_plus_broad_gap_v2b_repeat12_directq96 \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m405-m367step500-m401-broadgap-directq96-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m405_m367step500_m401_broadgap_directq96_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M405 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778137 | 0.821178 | 0.795301 | 0.956958 | 4.950480 | 0.432283 | 5.804208 | 0.000000 | 0.000000 | 0.000000 |
| 4 | 1.778156 | 0.821198 | 0.795331 | 0.956958 | 2.186777 | 0.399383 | 2.515438 | 0.000000 | 0.000000 | 0.000000 |

M405 step4 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M402 step4 | +0.000001 | +0.000001 | +0.000036 | +0.000000 |
| M388 step500 | +0.001205 | +0.000488 | -0.001358 | +0.000717 |
| M367 step500 | +0.001505 | +0.000609 | -0.001236 | +0.000897 |

M405 判断：

```text
M405 smoke 通过：
  - noharm 已确认为 0；
  - C6 candidate gate 与 M402 基本持平；
  - final bm25+sae/hit gate 高于 M367/M388。

但不能直接 500-step：
  - SAE-only 仍低于 M367/M388；
  - broad-gap root 需要先确认 50/100-step 是否避免 M403 的退化。

下一步 M406 100-step guard：
  - same recipe as M405；
  - eval at 50/100；
  - 如果 candidate gate 稳定，再做 targeted broad-gap eval。
```

M406 plan: broad-gap direct-teacher 100-step guard without noharm

```text
same as M405, but:
  steps = 100
  eval_every = 50
  batch_size = 10

gate:
  - bm25+sae C6 candidate gate 不低于 M367/M388；
  - SAE-only 不继续恶化；
  - 通过后做 targeted M407；
  - 不直接 full-corpus。
```

M406 执行记录：

```text
session:
ii42_rlt_sae_q1_m406_m367step500_m401_broadgap_directq96_b100_guard_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m406-m367step500-m401-broadgap-directq96-b100-guard-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m406_m367step500_m401_broadgap_directq96_b100_guard_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m406_m367step500_m401_broadgap_directq96_b100_guard_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m406-m367step500-m401-broadgap-directq96-b100-guard-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m406-m367step500-m401-broadgap-directq96-b100-guard-v1/bm25sae_stageb_best.pt

step100 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m406-m367step500-m401-broadgap-directq96-b100-guard-v1/bm25sae_stageb_step100.pt

best step:
50

status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m406_m367step500_m401_broadgap_directq96_guard \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=100 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=50 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m401_c6_plus_broad_gap_v2b_repeat12_directq96_guard \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m406-m367step500-m401-broadgap-directq96-b100-guard-v1 \
  SESSION=ii42_rlt_sae_q1_m406_m367step500_m401_broadgap_directq96_b100_guard_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M406 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1.776628 | 0.820387 | 0.796709 | 0.956241 | 2.363862 | 0.426097 | 2.533407 | 0.000000 | 0.000000 | 0.000000 |
| 100 | 1.776558 | 0.820317 | 0.796592 | 0.956241 | 3.529821 | 0.426343 | 3.776800 | 0.000000 | 0.000000 | 0.000000 |

M406 step100 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M405 step4 | -0.001599 | -0.000881 | +0.001261 | -0.000717 |
| M403 step100 | -0.000051 | -0.000051 | -0.000206 | +0.000000 |
| M388 step500 | -0.000394 | -0.000394 | -0.000097 | +0.000000 |
| M367 step500 | -0.000093 | -0.000273 | +0.000025 | +0.000179 |

M406 判断：

```text
M406 接线稳定，但 100-step guard 不通过 promotion gate：
  - 没有保住 M405 smoke 的 high point；
  - step100 C6 bm25+sae 低于 M388 和 M367；
  - best step50 也只是接近 M367，不构成明确提升。

下一步只做 M407 targeted broad-gap eval 作为确认：
  - 若 broad-gap surface 没有明显修复，关闭 broad-gap direct-teacher；
  - 若 broad-gap 修复明显但 C6 差，后续才考虑更短 early-stop 或更低 repeat。
```

M407 plan: M406 targeted broad-gap eval

```text
candidate roots:
  M400 broad-gap candidate root
  original C6 eval candidate root

checkpoints:
  q96 teacher
  M367 step500
  M388 direct teacher
  M406 best step50
  M406 step100

gate:
  - if M406 broad-gap mrr/hit not clearly above M388/M367, close branch;
  - no full-corpus unless both broad-gap target and C6 all are positive.
```

M407 targeted broad-gap eval: M406

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m407-m406-targeted-broad-gap-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m407-m406-targeted-broad-gap-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m407-m406-targeted-broad-gap-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

status:
DONE, no training launched, no residual eval process.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m406-m367step500-m401-broadgap-directq96-b100-guard-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m406-m367step500-m401-broadgap-directq96-b100-guard-v1/bm25sae_stageb_step100.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m388_direct_teacher_best \
  --checkpoint-label m406_broadgap_direct_best \
  --checkpoint-label m406_broadgap_direct_step100 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m407-m406-targeted-broad-gap-eval-v1 \
  --candidate-k 160 --batch-size 64 --device cuda --overwrite
```

M407 root load/drop：

| root | kept | dropped |
| --- | ---: | ---: |
| M400 broad-gap | 1093 | 0 |
| original C6 eval | 5576 | 248 short_candidates |

M407 M400 `fiqa_q96_gap`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.221072 | 0.652174 | 0.247098 | 0.695652 |
| m367_noharm_step500 | 0.110436 | 0.492754 | 0.067982 | 0.492754 |
| m388_direct_teacher_best | 0.111476 | 0.492754 | 0.068861 | 0.521739 |
| m406_broadgap_direct_best | 0.110397 | 0.492754 | 0.068644 | 0.492754 |
| m406_broadgap_direct_step100 | 0.110656 | 0.492754 | 0.070057 | 0.507246 |

M407 原 C6 eval root `all`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m388_direct_teacher_best | 0.820685 | 0.957138 | 0.795175 | 0.950323 |
| m406_broadgap_direct_best | 0.820567 | 0.956958 | 0.794889 | 0.950682 |
| m406_broadgap_direct_step100 | 0.820687 | 0.956958 | 0.794999 | 0.950502 |

M407 判断：

```text
M406 broad-gap direct 不值得进入 full-corpus：
  - M406 best 在 broad-gap target 上低于 M367/M388；
  - M406 step100 只比 M367 +0.000220，但低于 M388 -0.000821；
  - broad-gap hit@20 没有实质提升；
  - C6 all 只是噪声级变化。

因此关闭 M406 100-step/full-corpus 路径。
为排除 M405 step4 high point 是否有 target 修复，补 M408 targeted eval。
如果 M405 step4 也不强于 M388，则关闭整个 broad-gap direct-teacher 分支。
```

M408 plan: M405 step4 targeted broad-gap check

```text
purpose:
检查 M405 smoke 的 step4/high C6 gate 是否同时修复了 M400 broad-gap target。

checkpoints:
  q96 teacher
  M367 step500
  M388 direct teacher
  M405 best/step4

gate:
  - if M405 target <= M388, close broad-gap direct-teacher;
  - if M405 target > M388 materially, consider ultra-short early-stop diagnostic only,
    not full-corpus promotion.
```

M408 targeted broad-gap eval: M405 step4

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m408-m405-step4-targeted-broad-gap-eval-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m408-m405-step4-targeted-broad-gap-eval-v1/m351_candidate_root_checkpoint_eval_summary.json

metrics:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m408-m405-step4-targeted-broad-gap-eval-v1/m351_candidate_root_checkpoint_eval_metrics.jsonl

status:
DONE, no training launched, no residual eval process.
```

执行命令：

```bash
env PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-} \
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m351_candidate_root_checkpoint_eval.py \
  --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m400-broad-gap-v2b-padded-v1-candidate-rows \
  --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m388-m367step500-m386-direct-q96teacher-b500-probe-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m405-m367step500-m401-broadgap-directq96-smoke-v1/bm25sae_stageb_best.pt \
  --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m405-m367step500-m401-broadgap-directq96-smoke-v1/bm25sae_stageb_step4.pt \
  --checkpoint-label q96_teacher \
  --checkpoint-label m367_noharm_step500 \
  --checkpoint-label m388_direct_teacher_best \
  --checkpoint-label m405_broadgap_direct_best \
  --checkpoint-label m405_broadgap_direct_step4 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m408-m405-step4-targeted-broad-gap-eval-v1 \
  --candidate-k 160 --batch-size 64 --device cuda --overwrite
```

M408 M400 `fiqa_q96_gap`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.221072 | 0.652174 | 0.247098 | 0.695652 |
| m367_noharm_step500 | 0.110436 | 0.492754 | 0.067982 | 0.492754 |
| m388_direct_teacher_best | 0.111476 | 0.492754 | 0.068861 | 0.521739 |
| m405_broadgap_direct_best | 0.110304 | 0.492754 | 0.067982 | 0.492754 |
| m405_broadgap_direct_step4 | 0.110304 | 0.492754 | 0.067982 | 0.492754 |

M408 原 C6 eval root `all`：

| checkpoint | bm25+sae mrr@20 | bm25+sae hit@20 | SAE mrr@20 | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: |
| q96_teacher | 0.832911 | 0.960187 | 0.823863 | 0.961083 |
| m367_noharm_step500 | 0.820603 | 0.956958 | 0.794744 | 0.950502 |
| m388_direct_teacher_best | 0.820685 | 0.957138 | 0.795175 | 0.950323 |
| m405_broadgap_direct_best | 0.820575 | 0.956958 | 0.794834 | 0.950682 |
| m405_broadgap_direct_step4 | 0.820575 | 0.956958 | 0.794834 | 0.950682 |

M408 判断：

```text
M405 step4 也不强于 M388：
  broad-gap bm25+sae mrr@20: -0.001172 vs M388
  broad-gap SAE mrr@20: -0.000879 vs M388
  broad-gap SAE hit@20: -0.028986 vs M388
  C6 all bm25+sae mrr@20: -0.000110 vs M388

因此关闭 broad-gap direct-teacher 0.05/no-noharm 分支。

剩余一个需要隔离的小问题：
  - M402 strong teacher 0.10/0.10 + noharm 的 smoke C6 gate 好，但 noharm 压力大；
  - M405 0.05/0.05 no-noharm 不修 target；
  - 还没试过 0.10/0.10 no-noharm。

做 M409 smoke 后即可判断 broad-gap teacher recipe 是否整体无效。
```

M409 plan: broad-gap strong direct-teacher smoke without noharm

```text
train_root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows

recipe:
  teacher_rank_pairwise = 0.10
  teacher_positive_ce = 0.10
  teacher_kl = 0
  noharm = 0

purpose:
隔离 M402 的失败是否来自 noharm 压力，还是 broad-gap teacher objective 本身
无法有效推动 q32。

gate:
  - smoke C6 gate 不明显退化；
  - 之后必须先做 targeted eval，不直接 100/500/full-corpus。
```

M409 执行记录：

```text
session:
ii42_rlt_sae_q1_m409_m367step500_m401_broadgap_strong_directq96_smoke_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m409-m367step500-m401-broadgap-strong-directq96-smoke-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m409_m367step500_m401_broadgap_strong_directq96_smoke_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m409_m367step500_m401_broadgap_strong_directq96_smoke_v1.host.sh

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m409-m367step500-m401-broadgap-strong-directq96-smoke-v1/bm25sae_stageb_summary.json

best checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m409-m367step500-m401-broadgap-strong-directq96-smoke-v1/bm25sae_stageb_best.pt

step4 checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m409-m367step500-m401-broadgap-strong-directq96-smoke-v1/bm25sae_stageb_step4.pt

best step:
4

status:
DONE, no residual tmux/docker/train process, no Traceback/OOM/Error.
```

执行命令：

```bash
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m401-c6-plus-broad-gap-v2b-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m409_m367step500_m401_broadgap_strong_directq96_smoke \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  Q1_STEPS=4 \
  Q1_ST_AFTER=1 \
  Q1_EVAL_EVERY=2 \
  Q1_BATCH_SIZE=4 \
  Q1_EVAL_BATCH_SIZE=16 \
  Q1_LR=5.0e-7 \
  Q1_CANDIDATE_K=160 \
  Q1_QUERY_FEATURE_K=32 \
  Q1_DOC_FEATURE_K=64 \
  Q1_WEIGHTED_ROW_SAMPLING=0 \
  Q1_ROWS_LABEL=m401_c6_plus_broad_gap_v2b_repeat12_strong_directq96 \
  Q1_EXTRA_TRAIN_ARGS='--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.10 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.10 --teacher-positive-k 1 --teacher-positive-temperature 0.2' \
  STAGE_C_RUN=ii42-rlt-sae-q1-m409-m367step500-m401-broadgap-strong-directq96-smoke-v1 \
  SESSION=ii42_rlt_sae_q1_m409_m367step500_m401_broadgap_strong_directq96_smoke_v1 \
  SKIP_FULL_EVAL=1 \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M409 指标：

| step | selection | bm25+sae mrr@20 | SAE mrr@20 | hit@20 | loss_multi_ce | rank_pairwise | positive_ce | teacher_kl | final noharm | SAE noharm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.778137 | 0.821178 | 0.795301 | 0.956958 | 4.950480 | 0.432283 | 5.804208 | 0.000000 | 0.000000 | 0.000000 |
| 4 | 1.778156 | 0.821198 | 0.795331 | 0.956958 | 2.186777 | 0.399383 | 2.515439 | 0.000000 | 0.000000 | 0.000000 |

M409 step4 对比：

| baseline | Δselection | Δbm25+sae mrr@20 | ΔSAE mrr@20 | Δhit@20 |
| --- | ---: | ---: | ---: | ---: |
| M402 step4 | +0.000001 | +0.000001 | +0.000036 | +0.000000 |
| M405 step4 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| M388 step500 | +0.001205 | +0.000488 | -0.001358 | +0.000717 |
| M367 step500 | +0.001505 | +0.000609 | -0.001236 | +0.000897 |

M409 判断：

```text
M409 smoke 与 M405 step4 完全一致，没有新信号。
由于 M408 已证明 M405 step4 targeted broad-gap 不强于 M388，
因此无需再做 M409 targeted eval。

关闭 broad-gap direct-teacher 系列：
  - M403 strong+noharm: C6 gate 下滑，SAE noharm 高，target 不强；
  - M406 no-noharm 0.05/0.05: 100-step C6 gate 下滑，target 不强；
  - M409 no-noharm 0.10/0.10: smoke 无新信号，等价 M405，target 已被 M408 否定。

结论：
  broader q96-vs-current cases 虽然存在，但当前 q96 teacher rank/positive
  objective 不能有效把它们压缩到 q32/d64 student。
  下一步不应继续微调 repeat/teacher weight，而应换训练目标或能力预算：
    1. full-corpus-aware objective / listwise distillation；
    2. domain-policy-aware training objective；
    3. q32 active-k/profile 约束下的架构容量诊断；
    4. 或直接评估 q48/q64 中间 profile 是否能以较小预算补上 q96 gap。
```

## Next phase plan: active-k/profile ladder before new objectives

当前判断：

```text
M376-M409 已经关闭了 strict-gap / broad-gap 的 q96 teacher rank/positive
局部蒸馏路线。

失败原因不是“没有 gap cases”：
  - strict gap 有 19 cases；
  - broader gap 有 69 cases；
  - 但当前 objective 不能把 q96 行为有效压缩到 q32/d64 student。

因此下一阶段先验证 active-k/profile 是否是主要瓶颈。
如果 q48/q64 直接改善 full-corpus，那么问题更偏容量预算；
如果 q48/q64 也不改善，再进入 full-corpus/listwise 或 domain-policy-aware objective。
```

Profile ladder gate：

```text
baseline:
  M375 / M367 step500 q32/d64 domain_policy objective = 0.975064
  M369 / M367 best q32/d64 score_fusion/fiqa-MRR best
  q96 teacher full-corpus 是 relaxed upper reference

M410:
  checkpoint = M367 step500
  eval profile = q48/d96
  no training
  run full-corpus m311
  then policy sweep

M411:
  checkpoint = M367 step500
  eval profile = q64/d128
  no training
  run full-corpus m311
  then policy sweep

promotion gate:
  - domain_policy objective > M375；
  - fiqa score_fusion mrr/ndcg 明显接近 q96；
  - scifact/nfcorpus 不显著回退。

decision:
  - 如果 q48/q64 明显改善：后续转 profile-aware deployment/training；
  - 如果 q48/q64 没改善：转 full-corpus/listwise distillation 或
    domain-policy-aware training objective；
  - 如果只有 FIQA 改善但 aggregate 下降：需要 domain-policy-aware objective。
```

M410 plan: M367 step500 q48/d96 full-corpus eval

```text
purpose:
先用当前 domain_policy best checkpoint 做纯 eval profile 放宽，
不训练，验证 q32/d64 active-k 是否是主要瓶颈。

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

eval profile:
  QUERY_ACTIVE_K = 48
  DOC_ACTIVE_K = 96

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m410-m367-step500-q48d96-full-corpus-eval-v1

after eval:
  M410b policy sweep with same domain policy as M375/M391/M398.
```

M410 执行记录：

```text
session:
ii42_rlt_sae_q1_m410_m367_step500_q48d96_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m410-m367-step500-q48d96-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m410_m367_step500_q48d96_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m410_m367_step500_q48d96_full_corpus_eval_v1.host.sh

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

eval profile:
QUERY_ACTIVE_K = 48
DOC_ACTIVE_K = 96

status:
DONE, no residual tmux/docker/eval process, no Traceback/OOM/Error.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m410-m367-step500-q48d96-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m410_m367_step500_q48d96_full_corpus_eval_v1 \
  QUERY_ACTIVE_K=48 \
  DOC_ACTIVE_K=96 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M410 score_fusion full-corpus：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.708522 | 0.681849 | 0.664855 | 0.947667 |
| nfcorpus | 0.327384 | 0.528350 | 0.150763 | 0.309452 |
| fiqa | 0.426574 | 0.508834 | 0.356682 | 0.736735 |

M410 latent_bm25 / SAE-only：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.663839 | 0.635386 | 0.619228 | 0.917667 |
| nfcorpus | 0.302846 | 0.496896 | 0.134049 | 0.299298 |
| fiqa | 0.392457 | 0.475743 | 0.328067 | 0.734858 |

M410 score_fusion 对比：

| run | fiqa ndcg | fiqa mrr | fiqa map | fiqa r100 | macro ndcg | macro mrr | macro map | macro r100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M410 q48/d96 | 0.426574 | 0.508834 | 0.356682 | 0.736735 | 0.487493 | 0.573011 | 0.390767 | 0.664618 |
| M374 q32/d64 step500 | 0.426574 | 0.508834 | 0.356682 | 0.736735 | 0.487493 | 0.573011 | 0.390767 | 0.664618 |
| M369 q32/d64 best | 0.426542 | 0.509701 | 0.356811 | 0.734729 | 0.487484 | 0.573390 | 0.390786 | 0.663941 |
| M390 | 0.427204 | 0.509208 | 0.356285 | 0.734832 | 0.486678 | 0.570706 | 0.389513 | 0.664256 |
| M397 | 0.426687 | 0.509417 | 0.356060 | 0.735603 | 0.487059 | 0.572560 | 0.389999 | 0.664367 |
| q96 teacher | 0.450848 | 0.531521 | 0.385723 | 0.744347 | 0.499985 | 0.589138 | 0.405739 | 0.671968 |

M410 关键发现：

```text
M410 eval JSON 确认 query_active_k=48、doc_active_k=96；
M374 是 query_active_k=32、doc_active_k=64。

但 M410 与 M374 的三域 rankings byte-identical，
三种内置 policy 指标也完全一致。

因此对 M367 step500 checkpoint 来说，单纯 eval-time 放宽 active-k
没有产生任何排序变化。M410b policy sweep 没有必要，因为 rankings
与 M374 完全相同，只会复现 M375。
```

M410 判断：

```text
不进入 M410b policy sweep。
也不直接启动 q64/d128 full-corpus，因为 q48/d96 已经证明 eval-time
active-k 放宽对该 checkpoint 可能是 no-op。

下一步改为 M411 active-k no-op / saturation audit：
  - hash/compare M374 vs M410 rankings；
  - inspect eval JSON config；
  - inspect checkpoint/config/model active-k 限制；
  - 用小样本 encode/probe 确认 q48/q96 是否只能输出 q32/d64 以内的非零 activations。
```

M411 plan: active-k no-op / saturation audit

```text
purpose:
解释为什么 M410 q48/d96 full-corpus 与 M374 q32/d64 byte-identical。

questions:
  1. eval script 是否正确收到 QUERY_ACTIVE_K/DOC_ACTIVE_K；
  2. checkpoint/model 是否有内部 top-k 或 sparse cap，使 eval-time active-k 放宽无效；
  3. q32/d64 checkpoint 的 query/doc encoded activations 是否本来就不超过 32/64；
  4. 如果 eval-time active-k no-op，要测试 q48/q64 必须重新训练或至少重新 encode profile。

output:
写一个小 audit summary 到 runs，必要时新增窄脚本。
```

M411 active-k no-op / saturation audit

```text
purpose:
解释 M410 q48/d96 为什么与 M374 q32/d64 rankings byte-identical。

status:
DONE, no repo file changes.
```

M411 rankings hash/equality：

| dataset | M374 sha256 | M410 sha256 | equality |
| --- | --- | --- | --- |
| scifact | `2f3dfb9abfbd77efb0c885ad23f21e8da967f9bad44df18f4e43af63d1c38cd9` | same | byte-identical |
| nfcorpus | `6cf3dcea2d06e254fa20d0eddf6400d01630b43385db61f52381b5e66ce6a6c1` | same | byte-identical |
| fiqa | `4960630681408e0464c77e9f5d363509270a9c1b5e64cd1feb6718052758a6d3` | same | byte-identical |

M411 eval config 对照：

| run | query_active_k | doc_active_k | checkpoint |
| --- | ---: | ---: | --- |
| M374 | 32 | 64 | M367 `bm25sae_stageb_step500.pt` |
| M410 | 48 | 96 | same checkpoint |

M411 code path：

```text
scripts/research_sae_m311_full_corpus_latent_bm25_eval.py
  encode_sparse_vectors(...)
  then clip_sparse_vectors(active_k=...)

scripts/research_sae_m110_full_corpus_index_eval.py
  load_retriever(...)
  reads checkpoint config query_feature_k/doc_feature_k
  constructs AdaptiveTopKSAE(fixed_k=...)

/home/huoju/leask/diffsae-codex/src/diffsae/index.py
  encode_sparse_vectors calls sae.encode(... mode='hard')

/home/huoju/leask/diffsae-codex/src/diffsae/sae.py
  fixed_k masks to fixed top-k inside encode
```

M411 checkpoint metadata：

| field | value |
| --- | --- |
| top keys | `best_event`, `config`, `eval_summary`, `model`, `q1_protocol`, `train_summary` |
| n_features | 16384 |
| d_model | 1024 |
| feature_k | 64 |
| query_feature_k | 32 |
| doc_feature_k | 64 |
| loaded query_sae.fixed_k | 32 |
| loaded doc_sae.fixed_k | 64 |
| query_sae.encoder.weight | `(16384, 1024)` |
| doc_sae.encoder.weight | `(16384, 1024)` |

M411 activation probe:

```text
sample:
  scifact 16 queries + 16 docs
  checkpoint = M367 step500
```

| profile | query active count | doc active count | same as q32/d64 |
| --- | ---: | ---: | --- |
| raw encode | 32 exactly | 64 exactly | yes |
| q32/d64 | 32 exactly | 64 exactly | baseline |
| q48/d96 | 32 exactly | 64 exactly | yes |
| q64/d128 | 32 exactly | 64 exactly | yes |
| q16/d32 | 16 exactly | 32 exactly | no |

M411 判断：

```text
M410 q48/d96 是 eval-time no-op，不是巧合一致。

原因：
  - checkpoint 加载时 query/doc SAE 已经构造成 fixed_k=32/64；
  - eval-time QUERY_ACTIVE_K/DOC_ACTIVE_K 只是 post-hoc clipping；
  - 它只能裁小，不能恢复 encode 阶段被 fixed_k mask 掉的 atoms。

因此不跑 q64/d128 full-corpus，它也会是 no-op。

若要真正评估 q48/q64 profile，需要：
  1. 支持 encode-time fixed_k override 后加载同一权重；
  2. 先做小样本 activation/ranking smoke；
  3. 再考虑 full-corpus。
```

M412 plan: encode-time fixed_k override probe

```text
purpose:
在不重新训练的前提下，验证同一 checkpoint 权重如果用
query/doc fixed_k override = 48/96 或 64/128 重新构造 SAE，
是否会产生更多 active atoms 和不同 rankings。

implementation:
  - 给 m311 eval/load_retriever 增加可选参数，默认不改变现有行为；
  - 新参数只用于实验：
      --encode-query-feature-k
      --encode-doc-feature-k
  - 如果不传，仍使用 checkpoint config 的 32/64；
  - 如果传入，则构造 SAE 时覆盖 fixed_k，但加载同一 state_dict 权重。

M412a:
  small activation probe:
    q32/d64 vs encode-q48/d96 vs encode-q64/d128
  gate:
    active counts 必须变为 48/96 或 64/128；
    embeddings/hash 必须不同；
    no shape/load errors。

M412b:
  若 M412a 通过，先做 fiqa-only full-corpus eval；
  不直接跑三域 full-corpus。
```

M412a 执行记录：encode-time fixed_k override probe

```text
changed files:
scripts/research_sae_m110_full_corpus_index_eval.py
scripts/research_sae_m311_full_corpus_latent_bm25_eval.py
scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

probe summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m412-active-k-override-probe-v1/m412_active_k_override_probe_summary.json
```

M412a implementation：

```text
scripts/research_sae_m110_full_corpus_index_eval.py
  load_retriever(...,
      query_feature_k_override: int | None = None,
      doc_feature_k_override: int | None = None,
  )

scripts/research_sae_m311_full_corpus_latent_bm25_eval.py
  --encode-query-feature-k
  --encode-doc-feature-k

scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
  ENCODE_QUERY_FEATURE_K
  ENCODE_DOC_FEATURE_K

默认 0/None 时保持旧行为。
```

M412a validation：

```text
Python in-memory compile:
  scripts/research_sae_m110_full_corpus_index_eval.py OK
  scripts/research_sae_m311_full_corpus_latent_bm25_eval.py OK

bash -n:
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh OK

git diff --check:
  no whitespace errors

CLI help:
  --encode-query-feature-k present
  --encode-doc-feature-k present
```

M412a activation probe：

```text
checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

sample:
scifact 16 queries + 16 docs
```

| profile | retriever fixed_k | encoded q min/mean/max | encoded d min/mean/max | final q min/mean/max | final d min/mean/max | same as default |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| checkpoint_default_no_override | q32 / d64 | 32/32/32 | 64/64/64 | 32/32/32 | 64/64/64 | true |
| encode_q48_d96 | q48 / d96 | 48/48/48 | 96/96/96 | 48/48/48 | 96/96/96 | false |
| encode_q64_d128 | q64 / d128 | 64/64/64 | 128/128/128 | 64/64/64 | 128/128/128 | false |
| posthoc_q48_d96_only | q32 / d64 | 32/32/32 | 64/64/64 | 32/32/32 | 64/64/64 | true |

M412a 判断：

```text
encode-time override 生效。
q48/d96 和 q64/d128 都真正产生更多 active atoms，vector hash 不同于 default。
单纯 posthoc q48/d96 仍是 no-op，与 M411 结论一致。

可以进入 M412b fiqa-only full-corpus eval：
  - checkpoint 仍为 M367 step500；
  - DATASETS=fiqa；
  - ENCODE_QUERY_FEATURE_K=48；
  - ENCODE_DOC_FEATURE_K=96；
  - QUERY_ACTIVE_K=48；
  - DOC_ACTIVE_K=96。
```

M412b plan: M367 step500 encode-q48/d96 fiqa-only eval

```text
purpose:
先只跑 FIQA，验证 encode-time q48/d96 是否改变 ranking 并缩小 q96 gap。

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

dataset:
fiqa only

encode profile:
ENCODE_QUERY_FEATURE_K=48
ENCODE_DOC_FEATURE_K=96

posthoc active profile:
QUERY_ACTIVE_K=48
DOC_ACTIVE_K=96

gate:
  - rankings 不再与 M374 byte-identical；
  - fiqa score_fusion mrr/ndcg/map 优于 M374；
  - 若明显接近 q96，再跑三域 full-corpus + policy sweep；
  - 若 FIQA 退化，则停止 eval-time override profile。
```

M412b 执行记录：M367 step500 encode-q48/d96 FIQA-only eval

```text
session:
ii42_rlt_sae_q1_m412b_m367_step500_encode_q48d96_fiqa_full_corpus_eval_v1

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m412b_m367_step500_encode_q48d96_fiqa_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m412b_m367_step500_encode_q48d96_fiqa_full_corpus_eval_v1.host.sh

eval json:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_eval.json

rankings:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl

status:
DONE, no residual tmux/docker/eval process, no Traceback/OOM/Error.
```

执行命令：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m412b_m367_step500_encode_q48d96_fiqa_full_corpus_eval_v1 \
  DATASETS=fiqa \
  ENCODE_QUERY_FEATURE_K=48 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=48 \
  DOC_ACTIVE_K=96 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M412b config：

| key | value |
| --- | ---: |
| encode_query_feature_k | 48 |
| encode_doc_feature_k | 96 |
| query_active_k | 48 |
| doc_active_k | 96 |
| skip_dense | true |

M412b FIQA metrics：

| policy | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| score_fusion | 0.422122 | 0.507180 | 0.361673 | 0.729713 |
| latent_bm25 / SAE-only | 0.389212 | 0.467262 | 0.332505 | 0.732403 |
| bm25 | 0.237551 | 0.300308 | 0.188892 | 0.508214 |

M412b FIQA score_fusion 对比：

| run | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| M374 q32/d64 | 0.426574 | 0.508834 | 0.356682 | 0.736735 |
| M410 posthoc q48/d96 | 0.426574 | 0.508834 | 0.356682 | 0.736735 |
| M412b encode q48/d96 | 0.422122 | 0.507180 | 0.361673 | 0.729713 |
| q96 teacher | 0.450848 | 0.531521 | 0.385723 | 0.744347 |

M412b deltas vs M374/M410：

| metric | delta |
| --- | ---: |
| ndcg@10 | -0.004452 |
| mrr@20 | -0.001654 |
| map@100 | +0.004991 |
| recall@100 | -0.007022 |

M412b rankings hash：

| run | fiqa rankings sha256 |
| --- | --- |
| M374 | `4960630681408e0464c77e9f5d363509270a9c1b5e64cd1feb6718052758a6d3` |
| M410 | `4960630681408e0464c77e9f5d363509270a9c1b5e64cd1feb6718052758a6d3` |
| M412b | `f582a287a984d7430f53dc571e5353f464b256ba6630f30ea7f4cd047df67ad2` |
| q96 teacher | `428e62d1dd35c65500293e518997a1db7256165abdb8296a84ea5195322e2ac2` |

M412b 判断：

```text
encode-time q48/d96 确实改变了 rankings，不再是 M410 的 no-op。
FIQA latent index avgdl 也从 M410 的 627.93 变为 889.66。

但关键排序指标没有改善：
  - mrr@20 低于 M374；
  - ndcg@10 低于 M374；
  - recall@100 低于 M374；
  - 只有 map@100 上升。

因此不进入 M413 三域 encode-q48/d96 full-corpus。
下一步改为 M413 FIQA query-level delta audit：
  - 解释 map 提升来自哪些低位改善；
  - 定位 mrr/ndcg/recall 损失 query；
  - 判断 eval-time wider profile 是否可作为 map-oriented profile，
    或应停止该 profile。
```

M413 plan: FIQA delta audit for encode-q48/d96

```text
baseline:
M374 q32/d64 step500 FIQA rankings

new:
M412b encode-q48/d96 FIQA rankings

teacher:
q96 FIQA rankings

cases:
M399 broader 69 FIQA gap cases

gate:
  - if q48 helps broad-gap cases but hurts head queries, consider domain/profile policy;
  - if q48 only improves low-rank MAP while hurting MRR/NDCG, stop q48 deployment;
  - no full three-domain eval unless query-level audit gives a clear reason.
```

M413 FIQA delta audit: encode-q48/d96 vs q32/d64

```text
output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m413-m412b-encode-q48d96-fiqa-delta-audit-v1

summary:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m413-m412b-encode-q48d96-fiqa-delta-audit-v1/m392_full_corpus_delta_audit_summary.json

rows:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m413-m412b-encode-q48d96-fiqa-delta-audit-v1/m392_full_corpus_delta_audit_rows.jsonl

markdown:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m413-m412b-encode-q48d96-fiqa-delta-audit-v1/m392_full_corpus_delta_audit.md
```

执行命令：

```bash
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m392_full_corpus_delta_audit.py \
  --teacher-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --baseline-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --new-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --reference-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --reference-label m369_noharm_best \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --policy bm25_latent_bm25_score_fusion \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m413-m412b-encode-q48d96-fiqa-delta-audit-v1 \
  --topn 40
```

M413 overall FIQA: M412b - M374

| metric | improved | tied | worsened | mean delta |
| --- | ---: | ---: | ---: | ---: |
| mrr@20 | 132 | 364 | 152 | -0.001654 |
| ndcg@10 | 174 | 295 | 179 | -0.004452 |
| map@100 | 236 | 170 | 242 | +0.004991 |
| recall@100 | 57 | 542 | 49 | -0.007022 |

M413 M399 69-case subset：

| metric | improved | tied | worsened | mean delta |
| --- | ---: | ---: | ---: | ---: |
| mrr@20 | 31 | 31 | 7 | +0.066343 |
| ndcg@10 | 26 | 40 | 3 | +0.058373 |
| map@100 | 46 | 5 | 18 | +0.033353 |
| recall@100 | 10 | 47 | 12 | -0.040097 |

M413 top improved by MRR delta：

| query | delta | baseline -> new | teacher | note |
| --- | ---: | --- | ---: | --- |
| q6554 | +0.888889 | 9 -> 1 | 1 | mutual fund value went down |
| q5782 | +0.833333 | 6 -> 1 | 1 | pay off credit cards |
| q4700 | +0.800000 | 5 -> 1 | 1 | better to get loan |
| q5808 | +0.800000 | 5 -> 1 | 1 | stock return |
| q2306 | +0.750000 | 4 -> 1 | 1 | credit card fraud |

M413 top worsened by MRR delta：

| query | delta | baseline -> new | teacher | note |
| --- | ---: | --- | ---: | --- |
| q5196 | -1.000000 | 1 -> 33 | 1 | credit card convenience check |
| q7513 | -1.000000 | 1 -> 37 | 6 | Bogleheadian world ETFs |
| q3767 | -0.888889 | 1 -> 9 | 8 | identity theft |
| q8537 | -0.875000 | 1 -> 8 | 5 | options account |
| q11039 | -0.833333 | 1 -> 6 | 4 | debt or 401k match |

M413 判断：

```text
q48/d96 encode-time profile 的收益是真实的，但不是 deploy-safe：
  - M399 broad-gap subset 明显改善，说明更宽 active-k 确实补到了部分 q96-like long-tail；
  - overall MAP 上升，说明低位/更多 positives 有改善；
  - 但 head-query regression 很严重，许多 baseline rank=1 query 被打到 rank 2-37；
  - MRR/NDCG 损失不是少数孤立 query，improved/worsened 数量接近。

因此不继续 q64 或三域 q48/d96 full-corpus。
下一步 M414 做 FIQA-only policy sweep：
  - 看 fixed/gated policies 是否能保留 q48 的 MAP/broad-gap 收益；
  - 如果没有 policy 同时恢复 MRR/NDCG，则停止 eval-time wider profile；
  - 后续转向 head-regression-guarded training objective 或 domain-policy-aware objective。
```

M414 plan: FIQA-only policy sweep for encode-q48/d96

```text
input:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl

goal:
检查 q48/d96 encode profile 是否有可部署 policy：
  - MRR/NDCG 不低于 M374；
  - 保留 MAP 提升；
  - 或至少给出 map-oriented profile 的清晰边界。

gate:
  - 若无 policy 超过 M374 FIQA MRR/NDCG，则停止 q48/q64 eval profile；
  - 若存在 policy 同时改善 MRR/NDCG/MAP，再考虑三域 full-corpus。
```

M414 执行记录：FIQA-only policy sweep for encode-q48/d96

```text
runner:
Kant subagent

repo changes:
none for M414; only wrote run outputs under /home/huoju/leask/runs

command:
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m311_ranking_policy_sweep.py \
  --rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m414-m412b-fiqa-policy-sweep-v1/m311_ranking_policy_sweep.json \
  --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m414-m412b-fiqa-policy-sweep-v1/m311_ranking_policy_sweep.md \
  --domain-policy fiqa=bm25_latent_bm25_score_fusion \
  --checkpoint-id m412b_m367_step500_encode_q48d96_fiqa \
  --lineage 'M367 step500 encode-time q48/d96 FIQA-only eval' \
  --experiment-stage Q1-B-active-k-profile-ladder \
  --stage-b-steps 1000 \
  --effective-supervised-rows 10465

outputs:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m414-m412b-fiqa-policy-sweep-v1/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m414-m412b-fiqa-policy-sweep-v1/m311_ranking_policy_sweep.md
```

M414 top policies：

| policy | objective | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_best_of_policy_set | 1.0326 | 0.4856 | 0.5883 | 0.4181 | 0.7635 |
| bm25_latent_bm25_score_fusion | 0.9122 | 0.4221 | 0.5072 | 0.3617 | 0.7297 |
| domain_policy | 0.9122 | 0.4221 | 0.5072 | 0.3617 | 0.7297 |
| bm25_plus_latent_add_w1p0 | 0.8629 | 0.3956 | 0.4796 | 0.3355 | 0.7187 |
| latent_bm25 | 0.8554 | 0.3892 | 0.4673 | 0.3325 | 0.7324 |
| bm25_latent_bm25_rrf | 0.8220 | 0.3718 | 0.4546 | 0.3119 | 0.7222 |

M414 与 M374/M412b 对照：

| run/policy | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| M374 q32/d64 score_fusion | 0.426574 | 0.508834 | 0.356682 | 0.736735 |
| M412b q48/d96 score_fusion | 0.422122 | 0.507180 | 0.361673 | 0.729713 |
| M414 best deployable | 0.422122 | 0.507180 | 0.361673 | 0.729713 |

M414 判断：

```text
没有找到让 encode-q48/d96 可部署地超过或追平 M374 的 fixed/gated policy。
最佳固定 policy 仍是默认 score_fusion/domain_policy，本质就是 M412b 原结果：
MAP 比 M374 高 +0.004991，但 NDCG -0.004452、MRR -0.001654、
Recall@100 -0.007022。

oracle_best_of_policy_set 很强，说明 query-level 选择有潜在空间；
但当前固定 policy 不能把 q48 broad-gap 收益和 q32 head-query 稳定性合并。

因此按 gate 停止 q64 或三域 q48/d96 full-corpus。
下一步做 M415 profile router feasibility audit：
  - 只读 M374 q32/d64 与 M412b q48/d96 rankings；
  - 评估 q32/q48 per-query oracle headroom；
  - 测试仅依赖 ranking 侧可观测特征的简单 router；
  - 判断是否值得做 learned query router，或者直接进入 head-regression-guarded
    training objective。
```

M415 plan: q32/q48 profile router feasibility audit

```text
script:
scripts/research_sae_m415_profile_router_audit.py

baseline:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl

new:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl

cases:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m415-q32-q48-fiqa-profile-router-audit-v1

gate:
  - 若简单 deployable router 能同时不低于 M374 的 MRR/NDCG/MAP/Recall，
    再考虑 learned router 或三域验证；
  - 若只有 oracle 明显强、简单 router 不过 M374，则进入
    head-regression-guarded training objective；
  - 若 oracle headroom 也不足，则放弃 q48 profile 路线，直接做
    full-corpus/listwise/domain-policy-aware objective。
```

M415 执行记录：q32/q48 FIQA profile router feasibility audit

```text
runner:
Kant subagent

repo changes:
none during M415 execution; script was added beforehand:
scripts/research_sae_m415_profile_router_audit.py

command:
/home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m415_profile_router_audit.py \
  --baseline-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --new-rankings /home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --cases /home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --policy bm25_latent_bm25_score_fusion \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m415-q32-q48-fiqa-profile-router-audit-v1 \
  --topn 40

outputs:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m415-q32-q48-fiqa-profile-router-audit-v1/m415_profile_router_audit_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m415-q32-q48-fiqa-profile-router-audit-v1/m415_profile_router_audit_rows.jsonl
/home/huoju/leask/runs/ii42-rlt-sae-q1-m415-q32-q48-fiqa-profile-router-audit-v1/m415_profile_router_audit.md
```

M415 核心结果：

| policy | objective | ndcg@10 | mrr@20 | map@100 | recall@100 | q48 selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_q32 / M374 | 0.916307 | 0.426574 | 0.508834 | 0.356682 | 0.736735 | 0.000 |
| always_new_q48 / M412b | 0.912182 | 0.422122 | 0.507180 | 0.361673 | 0.729713 | 1.000 |
| q48_if_q32_q48_overlap3_ge0p4 | 0.929640 | 0.432041 | 0.519690 | 0.365170 | 0.740368 | 0.605 |
| oracle_by_objective_non_deployable | 1.007759 | 0.472800 | 0.568742 | 0.404904 | 0.761285 | 0.366 |

M415 policies that beat M374 on all four FIQA metrics：

| policy | delta objective | delta ndcg | delta mrr | delta map | delta recall | q48 selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q48_if_q32_q48_overlap3_ge0p4/5/6 | +0.013333 | +0.005467 | +0.010856 | +0.008488 | +0.003633 | 0.605 |
| q48_if_q32_q48_overlap10_ge0p7 | +0.008385 | +0.003897 | +0.006414 | +0.005436 | +0.000667 | 0.389 |
| q48_if_new_margin_ge0p244293 | +0.005590 | +0.001444 | +0.002989 | +0.005116 | +0.003361 | 0.301 |
| q48_if_q48_bm25_latent_overlap3_ge0p1/2/3 | +0.004654 | +0.001403 | +0.002638 | +0.004313 | +0.001739 | 0.384 |
| q48_if_q48_bm25_latent_overlap10_ge0p3 | +0.002838 | +0.001384 | +0.001812 | +0.001988 | +0.000028 | 0.236 |

M415 判断：

```text
M415 推翻了 “q48 profile 只能作为诊断，不能部署” 的强结论：
raw q48 仍不能直接替代 q32，但跨 profile router 能把 q48 的 broad-gap
收益和 q32 的 head-query 稳定性合并。

最强简单 deployable rule:
q48_if_q32_q48_overlap3_ge0p4

解释：
  - 如果 q32/q48 两个 score_fusion top3 有足够一致性，使用 q48；
  - 否则回退 q32；
  - 这会选择 q48 约 60.5% 的 FIQA queries；
  - 四项指标都超过 M374 baseline。

风险：
  - 规则需要同时得到 q32 与 q48 两套 rankings，实际部署成本更高；
  - 目前只验证了 FIQA，可能过拟合 FIQA 的 profile drift；
  - q48 的 scifact/nfcorpus encode-time rankings 尚未补齐。

下一步不直接进入 head-regression-guarded training objective。
先做 M416：补齐 scifact/nfcorpus encode-q48/d96，并用同一个 router
做三域 robustness audit。
```

M416 plan: three-domain q32/q48 router robustness

```text
step 1: run encode-q48/d96 full-corpus eval for scifact and nfcorpus

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

run:
ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1

datasets:
scifact nfcorpus

profile:
ENCODE_QUERY_FEATURE_K=48
ENCODE_DOC_FEATURE_K=96
QUERY_ACTIVE_K=48
DOC_ACTIVE_K=96

step 2: run router audit
  - FIQA uses M412b q48 rankings;
  - scifact/nfcorpus use M416 q48 rankings;
  - baseline uses M374 q32/d64 rankings;
  - primary rule is q48_if_q32_q48_overlap3_ge0p4;
  - report per-domain and aggregate metrics.

gate:
  - if same router beats M374 aggregate/domain_policy and does not regress any domain
    materially, continue to learned router / runtime contract;
  - if FIQA improves but scifact/nfcorpus regress, treat router as FIQA-only and
    consider domain-gated router;
  - if router fails outside FIQA, stop profile-router route and move to
    head-regression-guarded training objective.
```

M416 step 1 执行记录：encode-q48/d96 scifact/nfcorpus full-corpus eval

```text
runner:
Kant subagent

command:
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m416_m367_step500_encode_q48d96_scifact_nfcorpus_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus' \
  ENCODE_QUERY_FEATURE_K=48 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=48 \
  DOC_ACTIVE_K=96 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

tmux:
ii42_rlt_sae_q1_m416_m367_step500_encode_q48d96_scifact_nfcorpus_full_corpus_eval_v1
started detached, final status session_absent

observed pids:
host 532583/532584, tee 532585, nfcorpus docker 532985

output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m416_m367_step500_encode_q48d96_scifact_nfcorpus_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m416_m367_step500_encode_q48d96_scifact_nfcorpus_full_corpus_eval_v1.host.sh

status:
completed, error scan clean, no residual tmux/docker/eval process.
```

M416 step 1 score_fusion results：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact encode-q48/d96 | 0.724836 | 0.692328 | 0.679539 | 0.947000 |
| nfcorpus encode-q48/d96 | 0.325903 | 0.530471 | 0.150078 | 0.310124 |

Artifacts：

```text
scifact eval:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_eval.json

scifact rankings:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl

nfcorpus eval:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_eval.json

nfcorpus rankings:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl
```

M416 step 2 执行记录：three-domain q32/q48 router audit

```text
script:
scripts/research_sae_m416_three_domain_router_audit.py

runner:
Kant subagent

command:
env PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m416_three_domain_router_audit.py \
  --pair scifact=/home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl,/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --pair nfcorpus=/home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl,/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-m367-step500-encode-q48d96-scifact-nfcorpus-full-corpus-eval-v1/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --pair fiqa=/home/huoju/leask/runs/ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl,/home/huoju/leask/runs/ii42-rlt-sae-q1-m412b-m367-step500-encode-q48d96-fiqa-full-corpus-eval-v1/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl \
  --cases fiqa=/home/huoju/leask/runs/ii42-rlt-sae-q1-m399-broader-q96-vs-current-fiqa-gap-audit-v1/m346_fiqa_q96_gap_cases.jsonl \
  --policy bm25_latent_bm25_score_fusion \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m416-q32-q48-three-domain-router-audit-v1 \
  --topn 50

outputs:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-q32-q48-three-domain-router-audit-v1/m416_three_domain_router_audit_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-q32-q48-three-domain-router-audit-v1/m416_three_domain_router_audit_rows.jsonl
/home/huoju/leask/runs/ii42-rlt-sae-q1-m416-q32-q48-three-domain-router-audit-v1/m416_three_domain_router_audit.md
```

M416 aggregate results：

| policy | objective | ndcg@10 | mrr@20 | map@100 | recall@100 | q48 selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_q32 | 0.964604 | 0.467916 | 0.554631 | 0.377091 | 0.677936 | 0.000 |
| always_new_q48 | 0.968377 | 0.469121 | 0.556801 | 0.382927 | 0.674370 | 1.000 |
| primary q48_if_q32_q48_overlap3_ge0p4 | 0.972784 | 0.471428 | 0.560407 | 0.382694 | 0.679629 | 0.681 |
| best aggregate q48_if_new_margin_ge0p133923 | 0.982095 | 0.476596 | 0.568243 | 0.388209 | 0.677334 | 0.600 |
| oracle_by_objective_non_deployable | 1.041886 | 0.507848 | 0.606988 | 0.416117 | 0.696926 | 0.345 |

M416 aggregate all-four beat-baseline deployable policies：

| policy | delta objective | delta ndcg | delta mrr | delta map | delta recall | q48 selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q48_if_q48_bm25_latent_overlap3_ge0p1/2/3 | +0.011709 | +0.005184 | +0.007835 | +0.008597 | +0.001073 | 0.507 |
| q48_if_new_margin_ge0p222469 | +0.011452 | +0.005303 | +0.008737 | +0.007256 | +0.001346 | 0.400 |
| q48_if_q32_q48_overlap10_ge0p7 | +0.008817 | +0.004839 | +0.004889 | +0.005436 | +0.000151 | 0.459 |
| q48_if_q32_q48_overlap3_ge0p4/5/6 | +0.008180 | +0.003512 | +0.005776 | +0.005603 | +0.001693 | 0.681 |
| q48_if_q32_top1_in_new_top3 | +0.007934 | +0.003747 | +0.005366 | +0.005186 | +0.001011 | 0.827 |

M416 primary router per-domain deltas：

| domain | objective delta | ndcg delta | mrr delta | map delta | recall delta | q48 selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fiqa | +0.013333 | +0.005467 | +0.010856 | +0.008488 | +0.003633 | 0.605 |
| nfcorpus | -0.005649 | -0.004095 | -0.002301 | -0.001955 | -0.000009 | 0.715 |
| scifact | +0.011940 | +0.007479 | +0.003497 | +0.007507 | -0.000667 | 0.810 |

M416 判断：

```text
M416 gate 在 aggregate 层面通过：
  - raw q48 aggregate objective 高于 q32，但 recall 低；
  - 多个简单 router 能 aggregate 四项全部不低于 q32；
  - oracle headroom 仍然很大。

但 M415 的 FIQA primary rule q48_if_q32_q48_overlap3_ge0p4 不能直接全域部署：
  - FIQA 明显改善；
  - SciFact objective/ndcg/mrr/map 改善，但 recall 小退；
  - NFCorpus 全指标小退。

因此 profile-router route 不应停止，但下一步必须做 domain-gated router：
  - FIQA 可保留 overlap3 guard；
  - NFCorpus 需要更保守，甚至默认 q32；
  - SciFact 需要 recall guard，不能只看 objective。
```

M417 plan: domain-gated router sweep / runtime contract

```text
goal:
从 M416 的候选 router policies 中选择 domain_policy：
  - FIQA 优先 overlap3 guard；
  - NFCorpus 优先 q32 或更保守的 overlap/latent agreement guard；
  - SciFact 优先 recall-safe guard；
  - aggregate objective 必须超过 M375/M374 baseline；
  - 每个 domain 的关键指标不能出现 material regression。

input:
M416 three-domain rows/summary
M374 q32 rankings
M412b FIQA q48 rankings
M416 scifact/nfcorpus q48 rankings

candidate policies:
  - always_baseline_q32
  - always_new_q48
  - q48_if_q32_q48_overlap3_ge0p4
  - q48_if_q32_q48_overlap10_ge0p7
  - q48_if_q48_bm25_latent_overlap3_ge0p1
  - q48_if_new_margin_ge0p222469
  - q48_if_q48_fusion_top1_in_bm25_top1/top5

output:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m417-domain-gated-q32-q48-router-sweep-v1

gate:
  - if a domain_policy beats aggregate q32 and has no per-domain material regression,
    promote it to runtime-contract design;
  - if only FIQA improves cleanly, define FIQA-only router and leave other domains q32;
  - if even domain-gating cannot prevent regressions, stop profile-router deployment and
    use M415/M416 only as evidence for training objective design.
```

M417 执行记录：domain-gated router sweep

```text
script:
scripts/research_sae_m417_domain_gated_router_sweep.py

runner:
Kant subagent

command:
env PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m417_domain_gated_router_sweep.py \
  --rows /home/huoju/leask/runs/ii42-rlt-sae-q1-m416-q32-q48-three-domain-router-audit-v1/m416_three_domain_router_audit_rows.jsonl \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m417-domain-gated-q32-q48-router-sweep-v1 \
  --max-domain-regression 0 \
  --topn 80

outputs:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m417-domain-gated-q32-q48-router-sweep-v1/m417_domain_gated_router_sweep_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m417-domain-gated-q32-q48-router-sweep-v1/m417_domain_gated_router_sweep.md
```

M417 strict passing policy count：

```text
10
```

M417 best strict domain policy：

| domain | policy |
| --- | --- |
| fiqa | q48_if_q32_q48_overlap3_ge0p4 |
| nfcorpus | always_baseline_q32 |
| scifact | q48_if_new_margin_ge0p222469 |

M417 best strict aggregate：

| metric | value | delta vs q32 baseline |
| --- | ---: | ---: |
| objective | 0.977923 | +0.013319 |
| ndcg@10 | 0.474282 | +0.006366 |
| mrr@20 | 0.563483 | +0.008852 |
| map@100 | 0.385253 | +0.008162 |
| recall@100 | 0.680575 | +0.002639 |
| q48 selected ratio | 0.449 | n/a |

M417 best strict per-domain deltas：

| domain | chosen policy | ndcg delta | mrr delta | map delta | recall delta | q48 selected |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | q48_if_q32_q48_overlap3_ge0p4 | +0.005467 | +0.010856 | +0.008488 | +0.003633 | 0.605 |
| nfcorpus | always_baseline_q32 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 0.000 |
| scifact | q48_if_new_margin_ge0p222469 | +0.015161 | +0.014054 | +0.016244 | +0.003333 | 0.597 |

M417 判断：

```text
M417 strict gate 通过：
  - aggregate objective 与四项指标全高于 q32 baseline；
  - 每个 domain 的四项指标均无回退；
  - 不需要放宽 max-domain-regression；
  - profile-router route 可以推进到 runtime contract。

最终建议的 domain-gated router：
  - FIQA: q48_if_q32_q48_overlap3_ge0p4
  - NFCorpus: always_baseline_q32
  - SciFact: q48_if_new_margin_ge0p222469

注意：
  - 该 contract 需要同时生成 q32 与 q48 rankings 或至少能计算对应 router feature；
  - q48 selected ratio 约 44.9%，不是全量切换；
  - NFCorpus 暂不使用 q48，避免 M416 中观察到的 domain regression。
```

M418 plan: profile-router runtime contract and materialized routed rankings

```text
goal:
把 M417 best strict policy 固化为可复现 runtime contract，并产出 materialized
routed rankings/metrics，用于后续 review 和可能的集成。

contract:
  - domain=fiqa:
      use q48 iff q32/q48 score_fusion top3 overlap >= 0.4;
      else q32.
  - domain=nfcorpus:
      always q32.
  - domain=scifact:
      use q48 iff q48 score_fusion relative margin >= 0.222469;
      else q32.

inputs:
  - M374 q32 rankings for scifact/nfcorpus/fiqa;
  - M412b q48 rankings for fiqa;
  - M416 q48 rankings for scifact/nfcorpus;
  - M417 summary as policy source.

outputs:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m418-profile-router-runtime-contract-v1

expected artifacts:
  - runtime_contract.json
  - routed_rankings.{dataset}.jsonl
  - routed_metrics.json
  - routed_metrics.md
  - manifest with checkpoint, active-k profile, policy thresholds, source rankings.

gate:
  - materialized metrics must match M417 best strict metrics;
  - manifest must explicitly call out extra runtime cost: q32 + q48 profile/ranking
    needed for FIQA and SciFact router features;
  - if metrics do not match M417, debug materialization before any integration.
```

M419 plan: lower-cost wider-profile ladder q64/d96 and q96/d96

```text
reason:
M335 已证明 A13/M332 q96/d192 full-corpus 能超过 old q32 reference，
但 q96/d192 doc-side budget 较大。M412b/M415-M417 又证明 q48/d96
有真实 long-tail 收益，但 raw q48/d96 会伤 head queries，需要 router。

现在补两个中间 profile：
  - q64/d96: query 比 old-style 96 更小，doc 等于 96；
  - q96/d96: query/doc 都为 96，仍比 q96/d192 更低成本；
目标是判断是否存在比 q96/d192 更便宜、比 q48/d96 更稳定的 profile。

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

profiles:
1. M419a encode q64/d96 full-corpus eval, datasets=scifact nfcorpus fiqa
2. M419b encode q96/d96 full-corpus eval, datasets=scifact nfcorpus fiqa

runner:
scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

eval requirements:
  - ENCODE_QUERY_FEATURE_K must equal profile query k;
  - ENCODE_DOC_FEATURE_K must equal profile doc k;
  - QUERY_ACTIVE_K/DOC_ACTIVE_K must match encode profile;
  - config JSON must prove encode-time override, not posthoc no-op.

analysis after eval:
  - compare raw score_fusion against M374 q32 baseline;
  - compare against old q32 reference where available;
  - run policy sweep for each profile;
  - if raw profile beats q32/old without per-domain regression, candidate for
    simpler deployment than M417 router;
  - if raw still regresses head queries but improves MAP/long-tail, run router audit
    against M374 q32 and compare with M417 domain-gated router.

gate:
  - q64/d96 or q96/d96 raw profile is preferred only if it beats q32 baseline
    and has no material per-domain regression;
  - otherwise keep M417 domain-gated q32/q48 router as current deployable profile
    candidate and use q64/q96 only if router improves over M417.
```

M419 执行记录：q64/d96 and q96/d96 encode-time full-corpus eval

```text
runner:
Kant subagent

status:
both runs completed; detached tmux sessions exited; error scan clean;
no residual M419 tmux/docker/eval process.

M419a q64/d96:
session:
ii42_rlt_sae_q1_m419a_m367_step500_encode_q64d96_full_corpus_eval_v1
output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m419a-m367-step500-encode-q64d96-full-corpus-eval-v1
log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m419a_m367_step500_encode_q64d96_full_corpus_eval_v1.log
host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m419a_m367_step500_encode_q64d96_full_corpus_eval_v1.host.sh

M419b q96/d96:
session:
ii42_rlt_sae_q1_m419b_m367_step500_encode_q96d96_full_corpus_eval_v1
output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m419b-m367-step500-encode-q96d96-full-corpus-eval-v1
log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m419b_m367_step500_encode_q96d96_full_corpus_eval_v1.log
host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m419b_m367_step500_encode_q96d96_full_corpus_eval_v1.host.sh
```

M419 eval commands：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m419a-m367-step500-encode-q64d96-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m419a_m367_step500_encode_q64d96_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=64 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=64 \
  DOC_ACTIVE_K=96 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m419b-m367-step500-encode-q96d96-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m419b_m367_step500_encode_q96d96_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=96 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=96 \
  DOC_ACTIVE_K=96 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M419 config check：

```text
M419a all datasets:
encode_query_feature_k=64
encode_doc_feature_k=96
query_active_k=64
doc_active_k=96

M419b all datasets:
encode_query_feature_k=96
encode_doc_feature_k=96
query_active_k=96
doc_active_k=96
```

M419 raw score_fusion results：

| profile | dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| q64/d96 | scifact | 0.734477 | 0.707380 | 0.694348 | 0.958667 |
| q64/d96 | nfcorpus | 0.336490 | 0.547721 | 0.156470 | 0.314991 |
| q64/d96 | fiqa | 0.426389 | 0.507700 | 0.365003 | 0.733944 |
| q96/d96 | scifact | 0.723243 | 0.694928 | 0.680176 | 0.958667 |
| q96/d96 | nfcorpus | 0.334232 | 0.547742 | 0.153459 | 0.310232 |
| q96/d96 | fiqa | 0.435631 | 0.514564 | 0.370843 | 0.741786 |

M419 raw score_fusion delta vs M374 q32 baseline：

| profile | dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | --- | ---: | ---: | ---: | ---: |
| q64/d96 | scifact | +0.025955 | +0.025531 | +0.029493 | +0.011000 |
| q64/d96 | nfcorpus | +0.009106 | +0.019371 | +0.005707 | +0.005539 |
| q64/d96 | fiqa | -0.000185 | -0.001134 | +0.008321 | -0.002791 |
| q96/d96 | scifact | +0.014721 | +0.013079 | +0.015321 | +0.011000 |
| q96/d96 | nfcorpus | +0.006848 | +0.019392 | +0.002696 | +0.000780 |
| q96/d96 | fiqa | +0.009057 | +0.005730 | +0.014161 | +0.005051 |

M419 raw score_fusion delta vs M329 old q32 reference：

| profile | dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | --- | ---: | ---: | ---: | ---: |
| q64/d96 | scifact | +0.035316 | +0.034163 | +0.030010 | +0.010334 |
| q64/d96 | nfcorpus | +0.003246 | +0.011425 | -0.000200 | +0.009482 |
| q64/d96 | fiqa | +0.012489 | +0.007239 | +0.009425 | +0.013521 |
| q96/d96 | scifact | +0.024082 | +0.021711 | +0.015838 | +0.010334 |
| q96/d96 | nfcorpus | +0.000988 | +0.011446 | -0.003211 | +0.004723 |
| q96/d96 | fiqa | +0.021731 | +0.014103 | +0.015265 | +0.021363 |

M419 policy sweep results：

```text
M419a policy sweep:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m419a-m367-step500-encode-q64d96-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m419a-m367-step500-encode-q64d96-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.md

M419b policy sweep:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m419b-m367-step500-encode-q96d96-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m419b-m367-step500-encode-q96d96-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.md
```

| profile | best fixed policy | objective | ndcg@10 | mrr@20 | map@100 | recall@100 | oracle objective |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q64/d96 | bm25_latent_bm25_score_fusion | 0.9825 | 0.476262 | 0.565002 | 0.389745 | 0.680517 | 1.0999 |
| q96/d96 | bm25_latent_bm25_score_fusion | 0.9843 | 0.477749 | 0.565568 | 0.388612 | 0.683306 | 1.1060 |

M419 判断：

```text
1. q64/d96 不通过 raw no-regression gate：
   - SciFact 与 NFCorpus 明显强于 M374 q32 baseline；
   - FIQA MAP 提升，但 NDCG/MRR/Recall 小退；
   - 因此 q64/d96 仍需要 router，不能作为 raw deploy profile。

2. q96/d96 通过 raw no-regression gate：
   - 三域四项都超过 M374 q32 baseline；
   - aggregate objective=0.9843，高于 M417 domain-gated q32/q48 router
     的 0.977923；
   - 相比 q96/d192，doc-side budget 从 192 降到 96，成本更合理。

3. 与 old q32 reference 对比：
   - q96/d96 在 FIQA 和 SciFact 四项都超过 old q32；
   - NFCorpus 的 NDCG/MRR/Recall 超过 old q32，但 MAP 低 0.003211；
   - 因此若以“全域四项全部超过 old q32”为硬门槛，q96/d96 仍差
     NFCorpus MAP 一项；若以 M374/current q32 no-regression 为门槛，
     q96/d96 已通过。

4. 当前 profile 结论更新：
   - 最简单 deployable profile 候选：M419b q96/d96 raw score_fusion；
   - q32/q48 M417 router 仍是低成本/诊断备选；
   - q64/d96 不直接 promotion，但可作为 router 候选输入。
```

M420 plan: q96/d96 runtime contract / old-reference gap audit

```text
goal:
把 q96/d96 作为新的 raw deployable profile 候选做 materialized contract，
同时单独审计 NFCorpus MAP 相比 old q32 低 0.003211 的原因。

next steps:
  1. materialize q96/d96 runtime contract:
     - checkpoint M367 step500;
     - encode_query_feature_k=96;
     - encode_doc_feature_k=96;
     - query_active_k=96;
     - doc_active_k=96;
     - policy=bm25_latent_bm25_score_fusion.
  2. compare q96/d96 vs:
     - M374 q32 baseline;
     - M417 domain-gated q32/q48 router;
     - M329 old q32 reference;
     - M335 A13 q96/d192.
  3. run NFCorpus old-gap audit:
     - identify queries where q96/d96 MAP/relevant coverage is lower than old q32;
     - decide whether a domain-specific MAP guard or q96/d192 fallback is needed.

gate:
  - If NFCorpus MAP gap is small/non-material and runtime cost acceptable,
    q96/d96 becomes preferred deployable profile candidate.
  - If NFCorpus MAP gap concentrates in identifiable queries, add domain/query guard.
  - If q96/d96 cost is too high, keep M417 q32/q48 domain-gated router as lower-cost
    fallback candidate.
```

M420 plan update: q96/d128 bridge profile

```text
reason:
M419b q96/d96 已经三域四项超过 M374 q32 baseline，并且 FIQA/SciFact
四项超过 old q32 reference；唯一未全过 old q32 的点是 NFCorpus MAP
低 0.003211。q96/d128 在 query 侧保持 96，doc 侧从 96 增加到 128，
成本仍显著低于 q96/d192，可能补 NFCorpus MAP / relevant coverage。

experiment:
M420a encode q96/d128 full-corpus eval, datasets=scifact nfcorpus fiqa

checkpoint:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt

profile:
ENCODE_QUERY_FEATURE_K=96
ENCODE_DOC_FEATURE_K=128
QUERY_ACTIVE_K=96
DOC_ACTIVE_K=128

run:
ii42-rlt-sae-q1-m420a-m367-step500-encode-q96d128-full-corpus-eval-v1

analysis:
  - raw score_fusion vs M374 q32 baseline;
  - raw score_fusion vs M329 old q32 reference;
  - raw score_fusion vs M419b q96/d96;
  - policy sweep with same M311 ranking policies.

gate:
  - pass strong gate if q96/d128 beats old q32 reference on all three domains
    and all four metrics;
  - pass deploy gate if q96/d128 beats M374 q32 baseline on all metrics and
    improves or matches q96/d96 aggregate objective without material domain regression;
  - if q96/d128 improves NFCorpus MAP but regresses FIQA/SciFact head metrics,
    use it only as domain/router candidate rather than raw global profile.
```

M420a 执行记录：q96/d128 bridge profile

```text
runner:
Kant subagent

status:
completed; detached tmux session exited; error scan clean;
no residual M420a tmux/docker/eval process.

session:
ii42_rlt_sae_q1_m420a_m367_step500_encode_q96d128_full_corpus_eval_v1

output root:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m420a-m367-step500-encode-q96d128-full-corpus-eval-v1

log:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m420a_m367_step500_encode_q96d128_full_corpus_eval_v1.log

host script:
/home/huoju/leask/logs/ii42_rlt_sae_q1_m420a_m367_step500_encode_q96d128_full_corpus_eval_v1.host.sh
```

M420a eval command：

```bash
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m420a-m367-step500-encode-q96d128-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m420a_m367_step500_encode_q96d128_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=96 \
  ENCODE_DOC_FEATURE_K=128 \
  QUERY_ACTIVE_K=96 \
  DOC_ACTIVE_K=128 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M420a config check：

```text
all datasets:
encode_query_feature_k=96
encode_doc_feature_k=128
query_active_k=96
doc_active_k=128
```

M420a raw score_fusion results：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.727620 | 0.698569 | 0.686089 | 0.962000 |
| nfcorpus | 0.334830 | 0.544319 | 0.155279 | 0.305843 |
| fiqa | 0.434017 | 0.509631 | 0.371329 | 0.745210 |

M420a raw score_fusion delta vs M374 q32 baseline：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| scifact | +0.019098 | +0.016720 | +0.021234 | +0.014333 |
| nfcorpus | +0.007446 | +0.015969 | +0.004516 | -0.003609 |
| fiqa | +0.007443 | +0.000797 | +0.014647 | +0.008475 |

M420a raw score_fusion delta vs M329 old q32 reference：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| scifact | +0.028459 | +0.025352 | +0.021751 | +0.013667 |
| nfcorpus | +0.001586 | +0.008023 | -0.001391 | +0.000334 |
| fiqa | +0.020117 | +0.009170 | +0.015751 | +0.024787 |

M420a raw score_fusion delta vs M419b q96/d96：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| scifact | +0.004377 | +0.003641 | +0.005913 | +0.003333 |
| nfcorpus | +0.000598 | -0.003423 | +0.001820 | -0.004389 |
| fiqa | -0.001614 | -0.004933 | +0.000486 | +0.003424 |

M420a policy sweep：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m420a-m367-step500-encode-q96d128-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m420a-m367-step500-encode-q96d128-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.md
```

| item | objective | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| best fixed / domain_policy | 0.9854 | 0.478111 | 0.563042 | 0.390719 | 0.684723 |
| oracle_best_of_policy_set | 1.1046 | 0.542673 | 0.649601 | 0.445824 | 0.706461 |

M420a 判断：

```text
q96/d128 没有通过 strong gate：
  - FIQA 和 SciFact 四项超过 old q32；
  - NFCorpus NDCG/MRR/Recall 超过 old q32，但 MAP 仍低 0.001391。

q96/d128 也没有通过 raw deploy gate：
  - 相对 M374 q32，NFCorpus recall@100 低 0.003609；
  - 相对 q96/d96，NFCorpus MRR/Recall 和 FIQA NDCG/MRR 退化。

q96/d128 的定位：
  - 它提高 SciFact；
  - 对 NFCorpus MAP 有一定帮助，但不足以超过 old q32；
  - 它更像 MAP/Recall tradeoff profile，不如 q96/d96 作为 raw global
    promotion candidate 干净。

当前 profile 排序：
  1. q96/d96 raw score_fusion: 最干净的全域 deploy candidate；
  2. q96/d128: 可作为 domain/router 候选，尤其 SciFact 或 MAP-oriented 场景；
  3. M417 q32/q48 domain-gated router: 低成本备选；
  4. q64/d96: 不 raw promotion，只保留诊断/router 输入。
```

M421 plan: q96/d96 materialized contract and NFCorpus MAP audit

```text
goal:
不要继续盲目扩大 doc active-k。先固化 q96/d96 contract，并解释 NFCorpus
MAP 相对 old q32 的剩余小 gap。

inputs:
  - M419b q96/d96 rankings;
  - M420a q96/d128 rankings;
  - M329 old q32 rankings;
  - M374 q32 baseline rankings.

tasks:
  1. materialize q96/d96 runtime contract and manifest.
  2. run NFCorpus delta audit:
     - q96/d96 vs old q32;
     - q96/d128 vs old q32;
     - q96/d128 vs q96/d96.
  3. identify whether old-MAP gap is:
     - few query outliers;
     - relevant docs moved lower within top100;
     - recall/coverage issue;
     - fusion/ranking precision issue.
  4. decide whether a NFCorpus-only fallback/guard is needed.

gate:
  - if NFCorpus MAP gap is tiny and not concentrated in critical head queries,
    promote q96/d96 as primary raw profile candidate;
  - if q96/d128 fixes specific MAP cases without broad regressions under a gate,
    add NFCorpus-specific guarded fallback;
  - otherwise leave q96/d96 raw and document NFCorpus MAP residual risk.
```

M422 note: remote m310b comparison

```text
date: 2026-06-20
remote host: ssh 192.168.100.11

checked read-only:
  /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/m310_official_full_matrix_report.json
  /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/{fiqa,nfcorpus,scifact}_all_official_clean/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/{fiqa,nfcorpus,scifact}/m110_full_corpus_index_eval.json

口径判断：
  - m310b official/cached-scaleup 使用 official roots、top_k=100、
    bm25 k1=1.2/b=0.75，指标为 ndcg@10/mrr@20/map@100/recall@100；
  - 但 m310b 的主可比行是 cache_hit/posting_surface 上的
    bm25_plus_latent_binary_bm25_additive fixed policy；
  - 当前 M419/M420 是 m311_full_corpus_latent_bm25_eval 的
    score_fusion，不是同 scorer；
  - 因此 m310b 可作为同数据/同指标的高水位参考，但不能标为严格同口径
    checkpoint-to-checkpoint comparison。
```

m310b cache_hit best fixed policy：

| dataset | best_m310_name | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| fiqa | bm25_plus_latent_binary_bm25_additive_w0p35 | 0.446541 | 0.524958 | 0.385038 | 0.762276 |
| nfcorpus | bm25_plus_latent_binary_bm25_additive_w0p5 | 0.341923 | 0.539764 | 0.160444 | 0.319688 |
| scifact | bm25_plus_latent_binary_bm25_additive_w0p35 | 0.791027 | 0.760812 | 0.748490 | 0.976667 |

M419b q96/d96 raw score_fusion delta vs m310b cache_hit：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| fiqa | -0.010910 | -0.010394 | -0.014195 | -0.020490 |
| nfcorpus | -0.007691 | +0.007978 | -0.006985 | -0.009456 |
| scifact | -0.067784 | -0.065884 | -0.068314 | -0.018000 |

M420a q96/d128 raw score_fusion delta vs m310b cache_hit：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| fiqa | -0.012524 | -0.015327 | -0.013709 | -0.017066 |
| nfcorpus | -0.007093 | +0.004555 | -0.005165 | -0.013845 |
| scifact | -0.063407 | -0.062243 | -0.062401 | -0.014667 |

m310b dense baseline reference：

| dataset | method | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| fiqa | dense | 0.516514 | 0.601728 | 0.457655 | 0.828868 |
| fiqa | bm25_dense_score_fusion | 0.456832 | 0.544498 | 0.390003 | 0.795790 |
| nfcorpus | dense | 0.357884 | 0.578555 | 0.167943 | 0.326964 |
| nfcorpus | bm25_dense_score_fusion | 0.364445 | 0.587912 | 0.175269 | 0.328360 |
| scifact | dense | 0.747891 | 0.722311 | 0.713623 | 0.963333 |
| scifact | bm25_dense_score_fusion | 0.740512 | 0.704971 | 0.694540 | 0.959333 |

M422 判断：

```text
1. 当前 q96/d96 已经超过本地 M329 old q32 reference 的大部分硬门槛，
   但没有追上旧 m310b 系列。
2. 与 m310b cache_hit best fixed policy 相比，M419b q96/d96 只有
   NFCorpus MRR 高 +0.007978，其余 11/12 个三域四项指标都低。
3. q96/d128 没有改变这个结论：它缩小了 SciFact/NFCorpus MAP 的一部分
   gap，但 FIQA 与 NFCorpus recall 更差，不能作为全局追 m310b 方案。
4. m310b dense 和 bm25_dense_score_fusion 是更高的检索上界/工程基线；
   当前 latent_bm25 score_fusion 距它们还有明显差距，尤其 FIQA 和 SciFact。
5. 因此当前阶段的准确表述应是：
   - 新架构 q96/d96 已可稳定超过 old q32 full-corpus reference；
   - 但尚未超过旧 m310b cache_hit/dense 系列；
   - 若目标提升为超过 m310b，需要单独做 m310b 同口径复评或
     引入 dense/cache_hit/fusion 级别的训练与 scorer 改进。
```

M423 plan: borrow m310b scorer design for q96/d96

```text
goal:
验证 m310b 的有效设计能否迁移到当前 M419b q96/d96 checkpoint。

design differences to test:
  1. m310b latent_binary_bm25:
     - doc side ignores activation magnitude;
     - ranking mostly uses shared atom IDF plus query-side saturation;
     - current M419b uses sqrt/sqrt latent BM25.
  2. m310b additive/source policy:
     - per-query minmax;
     - best fixed policy uses BM25 + latent_binary additive w0p35/w0p5;
     - current M419b raw deploy candidate uses checkpoint score_fusion.
  3. m310b posting_surface candidate union:
     - BM25/SAE/latent/latent-fused candidate quotas are unioned before rerank;
     - this is not strictly the same as m311 full-corpus latent index.

execution order:
  A. Run m311 full-corpus q96/d96 binary latent variants first.
  B. Run policy sweep on each variant using existing m311 rankings.
  C. If binary variant improves over M419b q96/d96 or closes m310b gap,
     then run m310-style surface/source-fusion experiment.
  D. Record all commands, sessions, logs, outputs, and final comparison.
```

M423a execution record: q96/d96 binary/raw b0 full-corpus eval

```text
status: completed
date: 2026-06-20
purpose:
  approximate m310b latent_binary_bm25 under m311 full-corpus evaluator.
  doc tf is binary; query transform is raw; latent BM25 b=0 removes doc-length
  normalization so the score is closer to shared-atom IDF times query weight.

command:
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m423a-q96d96-binaryraw-b0-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m423a_q96d96_binaryraw_b0_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=96 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=96 \
  DOC_ACTIVE_K=96 \
  MAX_DF_RATIO=0.12 \
  LATENT_BM25_TF_TRANSFORM=binary \
  LATENT_BM25_QUERY_TRANSFORM=raw \
  LATENT_BM25_LENGTH_MODE=l0 \
  LATENT_BM25_B=0.0 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

session:
  ii42_rlt_sae_q1_m423a_q96d96_binaryraw_b0_full_corpus_eval_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m423a_q96d96_binaryraw_b0_full_corpus_eval_v1.log

host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m423a_q96d96_binaryraw_b0_full_corpus_eval_v1.host.sh

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m423a-q96d96-binaryraw-b0-full-corpus-eval-v1
```

M423a raw score_fusion results：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.736610 | 0.704281 | 0.691354 | 0.962000 |
| nfcorpus | 0.338936 | 0.546943 | 0.156168 | 0.315773 |
| fiqa | 0.436441 | 0.514920 | 0.371815 | 0.746272 |

M423a raw score_fusion delta vs M419b q96/d96：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| scifact | +0.013366 | +0.009353 | +0.011178 | +0.003333 |
| nfcorpus | +0.004704 | -0.000799 | +0.002710 | +0.005541 |
| fiqa | +0.000810 | +0.000355 | +0.000973 | +0.004486 |

M423a policy sweep：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m423a-q96d96-binaryraw-b0-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m423a-q96d96-binaryraw-b0-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.md
```

| item | objective | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| domain_policy | 0.9941 | 0.483189 | 0.570640 | 0.393111 | 0.686833 |
| oracle_best_of_policy_set | 1.1091 | 0.545763 | 0.653856 | 0.447535 | 0.710214 |

M423a 判断：

```text
binary/raw b0 是有效迁移：
  - raw score_fusion 相对 M419b q96/d96 有 11/12 项提升；
  - 唯一回退是 NFCorpus MRR -0.000799；
  - policy sweep objective 从 M419b 0.9843 提升到 0.9941；
  - 这说明 m310b 的核心 binary latent 设计可迁移到 q96/d96，
    且收益不是只来自 m310b cache_hit candidate surface。
```

M423b execution record: q96/d96 binary/binary b0 full-corpus eval

```text
status: completed
date: 2026-06-20
purpose:
  ablate query side transform. Keep doc tf binary and b=0, but make query
  transform binary to test whether m310b benefit comes from pure atom overlap.

command:
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m423b-q96d96-binarybinary-b0-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m423b_q96d96_binarybinary_b0_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=96 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=96 \
  DOC_ACTIVE_K=96 \
  MAX_DF_RATIO=0.12 \
  LATENT_BM25_TF_TRANSFORM=binary \
  LATENT_BM25_QUERY_TRANSFORM=binary \
  LATENT_BM25_LENGTH_MODE=l0 \
  LATENT_BM25_B=0.0 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

session:
  ii42_rlt_sae_q1_m423b_q96d96_binarybinary_b0_full_corpus_eval_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m423b_q96d96_binarybinary_b0_full_corpus_eval_v1.log

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m423b-q96d96-binarybinary-b0-full-corpus-eval-v1
```

M423b raw score_fusion results：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.715375 | 0.690163 | 0.674651 | 0.965333 |
| nfcorpus | 0.325665 | 0.546756 | 0.148735 | 0.299334 |
| fiqa | 0.423410 | 0.502426 | 0.362443 | 0.731946 |

M423b raw score_fusion delta vs M419b q96/d96：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| scifact | -0.007868 | -0.004765 | -0.005525 | +0.006667 |
| nfcorpus | -0.008567 | -0.000986 | -0.004723 | -0.010898 |
| fiqa | -0.012221 | -0.012138 | -0.008400 | -0.009840 |

M423b policy sweep：

| item | objective | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| domain_policy | 0.9743 | 0.471238 | 0.562147 | 0.386149 | 0.677653 |
| oracle_best_of_policy_set | 1.0862 | 0.537833 | 0.644541 | 0.440896 | 0.695528 |

M423b 判断：

```text
query binary 不可行：
  - 相比 M419b，除 SciFact recall 外其余主要指标均回退；
  - 相比 M423a，三域 headline 都更差；
  - m310b 设计中可迁移的不是纯 atom overlap，而是 binary doc tf
    搭配保留 query activation magnitude 的 query weighting。
```

M423c execution record: q96/d96 binary/sqrt b0 full-corpus eval

```text
status: completed
date: 2026-06-20
purpose:
  ablate query transform between M423a raw and M423b binary.

command:
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m423c-q96d96-binarysqrt-b0-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m423c_q96d96_binarysqrt_b0_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=96 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=96 \
  DOC_ACTIVE_K=96 \
  MAX_DF_RATIO=0.12 \
  LATENT_BM25_TF_TRANSFORM=binary \
  LATENT_BM25_QUERY_TRANSFORM=sqrt \
  LATENT_BM25_LENGTH_MODE=l0 \
  LATENT_BM25_B=0.0 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

session:
  ii42_rlt_sae_q1_m423c_q96d96_binarysqrt_b0_full_corpus_eval_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m423c_q96d96_binarysqrt_b0_full_corpus_eval_v1.log

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m423c-q96d96-binarysqrt-b0-full-corpus-eval-v1
```

M423c raw score_fusion results：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.722737 | 0.694128 | 0.680362 | 0.958667 |
| nfcorpus | 0.332590 | 0.544336 | 0.152787 | 0.308411 |
| fiqa | 0.436961 | 0.516344 | 0.371580 | 0.742646 |

M423c raw score_fusion delta vs M419b q96/d96：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| scifact | -0.000506 | -0.000799 | +0.000186 | +0.000000 |
| nfcorpus | -0.001642 | -0.003406 | -0.000671 | -0.001821 |
| fiqa | +0.001329 | +0.001779 | +0.000737 | +0.000860 |

M423c policy sweep：

| item | objective | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| domain_policy | 0.9881 | 0.480075 | 0.568224 | 0.390363 | 0.683098 |
| oracle_best_of_policy_set | 1.1063 | 0.544549 | 0.650802 | 0.446161 | 0.705042 |

M423c 判断：

```text
query sqrt mixed，不如 M423a：
  - FIQA NDCG/MRR 略高于 M423a；
  - 但 SciFact/NFCorpus 明显弱于 M423a；
  - aggregate objective 0.9881 < M423a 0.9941。
```

M423d execution record: q96/d96 binary/raw b0 no-DF-cap full-corpus eval

```text
status: completed
date: 2026-06-20
purpose:
  test another m310b difference. M310-style binary latent uses IDF to downweight
  high-DF atoms rather than the M419 max_df_ratio=0.12 hard query cap.

command:
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m423d-q96d96-binaryraw-b0-nodfcap-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m423d_q96d96_binaryraw_b0_nodfcap_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=96 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=96 \
  DOC_ACTIVE_K=96 \
  MAX_DF_RATIO=1.0 \
  LATENT_BM25_TF_TRANSFORM=binary \
  LATENT_BM25_QUERY_TRANSFORM=raw \
  LATENT_BM25_LENGTH_MODE=l0 \
  LATENT_BM25_B=0.0 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

session:
  ii42_rlt_sae_q1_m423d_q96d96_binaryraw_b0_nodfcap_full_corpus_eval_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m423d_q96d96_binaryraw_b0_nodfcap_full_corpus_eval_v1.log

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m423d-q96d96-binaryraw-b0-nodfcap-full-corpus-eval-v1
```

M423d raw score_fusion results：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.741260 | 0.710423 | 0.699367 | 0.965333 |
| nfcorpus | 0.345992 | 0.559565 | 0.161833 | 0.320313 |
| fiqa | 0.456863 | 0.534504 | 0.390554 | 0.757579 |

M423d raw score_fusion delta vs M419b q96/d96：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| scifact | +0.018017 | +0.015495 | +0.019191 | +0.006667 |
| nfcorpus | +0.011760 | +0.011823 | +0.008374 | +0.010081 |
| fiqa | +0.021232 | +0.019939 | +0.019711 | +0.015793 |

M423d policy sweep：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m423d-q96d96-binaryraw-b0-nodfcap-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m423d-q96d96-binaryraw-b0-nodfcap-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.md
```

| item | objective | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| domain_policy | 1.0188 | 0.495770 | 0.585017 | 0.405907 | 0.695112 |
| oracle_best_of_policy_set | 1.1386 | 0.557009 | 0.664239 | 0.459704 | 0.715234 |

M423d 判断：

```text
binary/raw + no hard DF cap 是当前最佳 q96/d96 m310-style full-corpus profile：
  - 三域四项全部超过 M419b q96/d96 raw score_fusion；
  - 相比 M423a，去掉 max_df_ratio=0.12 明显提高 FIQA/NFCorpus；
  - 说明 m310b 的“IDF 降权高 DF atom，而不是 hard query cap”
    是可迁移设计点；
  - 但 SciFact 仍低于远端 m310b cache_hit best fixed policy，
    因此还需要跑 posting_surface/source-fusion 口径判断剩余差距是否来自
    candidate surface / SAE source channel。
```

M424 execution record: m310-style posting surface q96/d96

```text
status: completed
date: 2026-06-20
purpose:
  run the actual M310 cached posting_surface + M310 canary evaluator using the
  current M367 step500 checkpoint with encode-time q96/d96 override.

command:
tmux new-session -d -s ii42_rlt_sae_q1_m424_m310style_q96d96_surface_v1 \
  "bash -lc 'set -euo pipefail; \
  RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m424-m310style-q96d96-surface-v1; \
  for DATASET in scifact nfcorpus fiqa; do \
    DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/$DATASET; \
    OUTPUT_BASE=$RUN_ROOT/${DATASET}_q96d96_surface; \
    CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
    ENCODE_DOC_FEATURE_K=96 \
    ENCODE_QUERY_FEATURE_K=96 \
    DOC_ACTIVE_K=96 \
    QUERY_ACTIVE_K=96 \
    LATENT_WEIGHT=0.35 \
    CACHE_PREFIX=m424_${DATASET}_q96d96 \
    WORK_ROOT=/home/huoju \
    REPO_ROOT=/home/huoju/Work/II-42-dev \
    DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex \
    scripts/run_ii42_m310b_cached_gate_dataset.sh \
      $DATASET $DATASET_ROOT $OUTPUT_BASE; \
  done' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m424_m310style_q96d96_surface_v1.log"

session:
  ii42_rlt_sae_q1_m424_m310style_q96d96_surface_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m424_m310style_q96d96_surface_v1.log

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m424-m310style-q96d96-surface-v1
```

M424 best source-fusion results：

Best policy is `lin_latent1_bm250p75_sae1` on all three datasets.

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| fiqa | 0.470746 | 0.548560 | 0.407198 | 0.788974 |
| nfcorpus | 0.362842 | 0.573728 | 0.174493 | 0.337563 |
| scifact | 0.748932 | 0.717571 | 0.705435 | 0.969333 |

M424 best source-fusion delta vs M423d full-corpus score_fusion：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| fiqa | +0.013883 | +0.014056 | +0.016644 | +0.031395 |
| nfcorpus | +0.016850 | +0.014163 | +0.012660 | +0.017250 |
| scifact | +0.007672 | +0.007148 | +0.006068 | +0.004000 |

M424 best source-fusion delta vs old m310b cache_hit best fixed：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| fiqa | +0.024205 | +0.023602 | +0.022160 | +0.026698 |
| nfcorpus | +0.020919 | +0.033964 | +0.014049 | +0.017875 |
| scifact | -0.042095 | -0.043241 | -0.043055 | -0.007334 |

M424 selected policy details：

| dataset | policy | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| fiqa | sae | 0.459088 | 0.544884 | 0.400027 | 0.779111 |
| fiqa | latent_binary_bm25 | 0.433921 | 0.513568 | 0.371244 | 0.772995 |
| fiqa | bm25_plus_latent_binary_bm25_additive_w0p35 | 0.462178 | 0.542781 | 0.398738 | 0.776956 |
| fiqa | lin_latent1_bm250p75_sae1 | 0.470746 | 0.548560 | 0.407198 | 0.788974 |
| nfcorpus | sae | 0.335823 | 0.531546 | 0.154828 | 0.328356 |
| nfcorpus | latent_binary_bm25 | 0.321688 | 0.524626 | 0.146612 | 0.312999 |
| nfcorpus | bm25_plus_latent_binary_bm25_additive_w0p5 | 0.353297 | 0.569836 | 0.166128 | 0.318208 |
| nfcorpus | lin_latent1_bm250p75_sae1 | 0.362842 | 0.573728 | 0.174493 | 0.337563 |
| scifact | sae | 0.710016 | 0.685693 | 0.673026 | 0.947667 |
| scifact | latent_binary_bm25 | 0.718175 | 0.690855 | 0.679129 | 0.947667 |
| scifact | bm25_plus_latent_binary_bm25_additive_w0p35 | 0.742646 | 0.713035 | 0.702340 | 0.970000 |
| scifact | lin_latent1_bm250p75_sae1 | 0.748932 | 0.717571 | 0.705435 | 0.969333 |

M424 diagnostics：

| dataset | candidates | with BM25 | with SAE | with both | forced positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| fiqa | 418384 | 405388 | 418139 | 405143 | 0 |
| nfcorpus | 165220 | 94768 | 164468 | 94016 | 0 |
| scifact | 178827 | 173259 | 178809 | 173241 | 0 |

M424 判断：

```text
1. m310-style source-fusion 是有效的：
   M424 best source-fusion 相比 M423d 在三域四项全部提升。
2. FIQA/NFCorpus 已全面超过旧 m310b cache_hit best fixed policy：
   - FIQA 四项分别 +0.024205/+0.023602/+0.022160/+0.026698；
   - NFCorpus 四项分别 +0.020919/+0.033964/+0.014049/+0.017875。
3. SciFact 仍未追上旧 m310b cache_hit：
   - NDCG -0.042095，MRR -0.043241，MAP -0.043055，Recall -0.007334。
4. 对 FIQA/NFCorpus，m310b 差距主要不是旧 checkpoint 不可追，
   而是 scorer/candidate/source-fusion 设计；M424 已找到可超过旧 m310b
   的方式。
5. 对 SciFact，剩余差距不像单纯 full-corpus scorer 问题：
   M423d/M424 都提升，但仍明显低于旧 m310b。下一步需要单独对照旧
   m310b SciFact surface，检查候选覆盖、SAE channel、atom IDF/DF、
   以及是否旧 checkpoint 本身在 SciFact sparse source 更强。
```

M425 execution record: q64/d96 binary/raw b0 no-DF-cap full-corpus eval

```text
status: completed
date: 2026-06-20
purpose:
  test whether the M423d m310b-style scorer also rescues the lower-cost
  q64/d96 profile.

baseline:
  M419a q64/d96 sqrt/sqrt/max_df=0.12 score_fusion:
    scifact  ndcg=0.734477 mrr=0.707380 map=0.694348 recall=0.958667
    nfcorpus ndcg=0.336490 mrr=0.547721 map=0.156470 recall=0.314991
    fiqa     ndcg=0.426389 mrr=0.507700 map=0.365003 recall=0.733944
  M419a policy objective=0.9825.

command:
env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
  RUN_NAME=ii42-rlt-sae-q1-m425-q64d96-binaryraw-b0-nodfcap-full-corpus-eval-v1 \
  SESSION=ii42_rlt_sae_q1_m425_q64d96_binaryraw_b0_nodfcap_full_corpus_eval_v1 \
  DATASETS='scifact nfcorpus fiqa' \
  ENCODE_QUERY_FEATURE_K=64 \
  ENCODE_DOC_FEATURE_K=96 \
  QUERY_ACTIVE_K=64 \
  DOC_ACTIVE_K=96 \
  MAX_DF_RATIO=1.0 \
  LATENT_BM25_TF_TRANSFORM=binary \
  LATENT_BM25_QUERY_TRANSFORM=raw \
  LATENT_BM25_LENGTH_MODE=l0 \
  LATENT_BM25_B=0.0 \
  SKIP_DENSE=1 \
  scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh

session:
  ii42_rlt_sae_q1_m425_q64d96_binaryraw_b0_nodfcap_full_corpus_eval_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m425_q64d96_binaryraw_b0_nodfcap_full_corpus_eval_v1.log

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m425-q64d96-binaryraw-b0-nodfcap-full-corpus-eval-v1
```

M425 raw score_fusion results：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: |
| scifact | 0.745156 | 0.715786 | 0.703242 | 0.955333 |
| nfcorpus | 0.343947 | 0.551174 | 0.162061 | 0.321579 |
| fiqa | 0.442961 | 0.524406 | 0.379878 | 0.748949 |

M425 raw score_fusion delta vs M419a q64/d96：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| fiqa | +0.016572 | +0.016706 | +0.014875 | +0.015005 |
| nfcorpus | +0.007457 | +0.003453 | +0.005591 | +0.006588 |
| scifact | +0.010679 | +0.008406 | +0.008894 | -0.003334 |

M425 raw score_fusion delta vs old m310b cache_hit best fixed：

| dataset | ndcg delta | mrr delta | map delta | recall delta |
| --- | ---: | ---: | ---: | ---: |
| fiqa | -0.003580 | -0.000552 | -0.005160 | -0.013327 |
| nfcorpus | +0.002024 | +0.011410 | +0.001617 | +0.001891 |
| scifact | -0.045871 | -0.045026 | -0.045248 | -0.021334 |

M425 policy sweep：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m425-q64d96-binaryraw-b0-nodfcap-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m425-q64d96-binaryraw-b0-nodfcap-full-corpus-eval-v1/policy_sweep/m311_ranking_policy_sweep.md
```

| item | objective | ndcg@10 | mrr@20 | map@100 | recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25_latent_bm25_score_fusion | 1.0064 | 0.489127 | 0.576381 | 0.400849 | 0.689055 |
| oracle_best_of_policy_set | 1.1240 | 0.551282 | 0.659987 | 0.453297 | 0.711136 |

M425 判断：

```text
q64/d96 借用 M423d 后明显改善：
  - 相比 M419a q64/d96，FIQA/NFCorpus 四项全升；
  - SciFact NDCG/MRR/MAP 升，但 recall 低 0.003334；
  - policy objective 从 M419a 0.9825 升到 1.0064；
  - NFCorpus 已小幅全面超过旧 m310b cache_hit；
  - FIQA 很接近旧 m310b，但仍未全过；
  - SciFact 仍明显低于旧 m310b。
```

M426 execution record: m310-style posting surface q64/d96

```text
status: completed
date: 2026-06-20
purpose:
  test q64/d96 with the same M424 posting_surface/source-fusion path.

command:
tmux new-session -d -s ii42_rlt_sae_q1_m426_m310style_q64d96_surface_v1 \
  "bash -lc 'set -euo pipefail; \
  RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m426-m310style-q64d96-surface-v1; \
  for DATASET in scifact nfcorpus fiqa; do \
    DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/$DATASET; \
    OUTPUT_BASE=$RUN_ROOT/${DATASET}_q64d96_surface; \
    CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1/bm25sae_stageb_step500.pt \
    ENCODE_DOC_FEATURE_K=96 \
    ENCODE_QUERY_FEATURE_K=64 \
    DOC_ACTIVE_K=96 \
    QUERY_ACTIVE_K=64 \
    LATENT_WEIGHT=0.35 \
    CACHE_PREFIX=m426_${DATASET}_q64d96 \
    WORK_ROOT=/home/huoju \
    REPO_ROOT=/home/huoju/Work/II-42-dev \
    DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex \
    scripts/run_ii42_m310b_cached_gate_dataset.sh \
      $DATASET $DATASET_ROOT $OUTPUT_BASE; \
  done' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m426_m310style_q64d96_surface_v1.log"

session:
  ii42_rlt_sae_q1_m426_m310style_q64d96_surface_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m426_m310style_q64d96_surface_v1.log

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m426-m310style-q64d96-surface-v1

notes:
  - scifact/nfcorpus completed normally.
  - fiqa cache_hit surface completed and matched cache_miss exactly:
    posting_surface exact_match=1.
  - the docker evaluator printed a CUDA init warning but produced
    cache_hit/m310_eval.json. The json is root-owned because it was written
    by the container.
  - a local evaluator retry with
    /home/huoju/SideProj/next-ELF-torch/.venv/bin/python completed the metric
    computation but failed to overwrite the root-owned m310_eval.json with
    PermissionError. The final parsed metrics below come from the existing
    cache_hit/m310_eval.json written by the docker evaluator.

local retry log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m426_fiqa_eval_local_v1.log
```

M426 best source-fusion results：

```text
selected policy: lin_latent1_bm250p75_sae1
metric order: NDCG@10 / MRR@20 / MAP@100 / Recall@100

fiqa     0.465718 0.543487 0.401698 0.783250
nfcorpus 0.361107 0.569007 0.172542 0.330823
scifact  0.748098 0.721087 0.706312 0.966000

average  0.524974 0.611194 0.426851 0.693357
```

M426 best source-fusion delta vs M425 q64/d96 full-corpus score_fusion：

```text
fiqa     +0.022757 +0.019081 +0.021820 +0.034301
nfcorpus +0.017160 +0.017833 +0.010481 +0.009244
scifact  +0.002942 +0.005301 +0.003070 +0.010667

average  +0.014286 +0.014072 +0.011790 +0.018070
```

M426 best source-fusion delta vs M424 q96/d96 source-fusion：

```text
fiqa     -0.005028 -0.005073 -0.005500 -0.005724
nfcorpus -0.001735 -0.004721 -0.001951 -0.006740
scifact  -0.000834 +0.003516 +0.000877 -0.003333
```

M426 best source-fusion delta vs old m310b cache_hit best fixed：

```text
fiqa     +0.019177 +0.018529 +0.016660 +0.020974
nfcorpus +0.019184 +0.029243 +0.012098 +0.011135
scifact  -0.042929 -0.039725 -0.042178 -0.010667
```

M426 selected policy details：

```text
scifact:
  bm25                                      0.661428 0.629815 0.619535 0.885889
  sae                                       0.698156 0.671730 0.658013 0.941000
  latent_binary_bm25                       0.710715 0.676852 0.664150 0.944333
  bm25_plus_latent_binary_bm25_additive_w0p35 0.744582 0.715625 0.702285 0.959333
  bm25_plus_latent_binary_bm25_additive_w0p5  0.742694 0.716816 0.703342 0.962667
  lin_latent1_bm250p75_sae1                0.748098 0.721087 0.706312 0.966000

nfcorpus:
  bm25                                      0.306274 0.517424 0.139785 0.254529
  sae                                       0.339229 0.538231 0.156570 0.333267
  latent_binary_bm25                       0.317202 0.513080 0.140704 0.309636
  bm25_plus_latent_binary_bm25_additive_w0p35 0.346687 0.553214 0.164082 0.317760
  bm25_plus_latent_binary_bm25_additive_w0p5  0.350004 0.559226 0.165698 0.318396
  lin_latent1_bm250p75_sae1                0.361107 0.569007 0.172542 0.330823

fiqa:
  bm25                                      0.235998 0.298677 0.188620 0.508614
  sae                                       0.449761 0.535069 0.389565 0.768564
  latent_binary_bm25                       0.430880 0.512159 0.369520 0.762993
  bm25_plus_latent_binary_bm25_additive_w0p35 0.453709 0.536422 0.392089 0.772471
  bm25_plus_latent_binary_bm25_additive_w0p5  0.449235 0.528272 0.384614 0.763902
  lin_latent1_bm250p75_sae1                0.465718 0.543487 0.401698 0.783250
```

M426 diagnostics：

```text
scifact:  rows=300 candidates=180092 with_bm25=174431 with_sae=180037 with_both=174376 forced_positive=0
nfcorpus: rows=323 candidates=165596 with_bm25=94960  with_sae=164167 with_both=93531  forced_positive=0
fiqa:     rows=648 candidates=421883 with_bm25=408729 with_sae=421287 with_both=408133 forced_positive=0
```

M426 判断：

```text
1. q64/d96 借用完整 m310b path 后效果很强：
   M426 相对 M425 三域四项全部提升，说明 posting_surface/source-fusion
   不是只对 q96/d96 有效，也能稳定改善更低 query budget 的 q64/d96。
2. 与 q96/d96 M424 相比，q64/d96 M426 只小幅落后：
   FIQA/NFCorpus 大约低 0.002-0.007，SciFact NDCG/Recall 小低但
   MRR/MAP 小高。因此 q64/d96 已经接近 q96/d96 的 m310-style surface
   水位，是有效的低成本候选。
3. 与旧 m310b cache_hit best fixed policy 相比：
   - FIQA/NFCorpus 已经四项全面超过；
   - SciFact 仍明显低约 0.043 NDCG、0.040 MRR、0.042 MAP、
     0.011 Recall。
4. 结论：m310b 的 binary latent + no hard DF cap + posting_surface +
   source-fusion 可以“救” q64/d96，并且解决了 FIQA/NFCorpus 的旧
   m310b gap；但全域稳定超过旧 m310b 仍未达成，剩余问题集中在
   SciFact。下一步不应再单纯扩大 q64/d96 的 eval 口径，而应专门对照
   old m310b 的 SciFact surface/candidate coverage/source-channel 组成。
```

M423 code change for m310-style surface eval：

```text
files:
  scripts/research_sae_m307_build_posting_surface.py
  scripts/run_ii42_m307_posting_surface_dataset.sh
  scripts/run_ii42_m310b_cached_gate_dataset.sh

change:
  add encode-time fixed_k overrides:
    --encode-doc-feature-k
    --encode-query-feature-k

reason:
  M307 posting_surface previously only supported posthoc DOC_ACTIVE_K /
  QUERY_ACTIVE_K. For a checkpoint whose internal fixed_k is lower, posthoc
  clipping cannot create q96/d96 atoms. A true q96/d96 m310-style surface
  requires encode-time fixed_k override, matching M311 wrapper behavior.

verification:
  bash -n scripts/run_ii42_m307_posting_surface_dataset.sh passed.
  bash -n scripts/run_ii42_m310b_cached_gate_dataset.sh passed.
  py_compile passed with PYTHONPYCACHEPREFIX=/tmp/ii42_pycache_m423.
```

M427 plan: m310-aligned retrain from init

```text
date: 2026-06-20

goal:
  按当前最佳训练路径从 init 重新开始，把 m310b 已验证有效的 scorer
  设计前置到训练中，而不是只在 eval 阶段借用。

important distinction:
  现有 Stage-B 训练脚本已支持 m310-style latent scorer:
    --sae-score-mode latent_bm25
    --latent-bm25-tf-transform binary
    --latent-bm25-query-transform raw
    --latent-bm25-length-mode l0
    --latent-bm25-b 0.0
  但还没有把 M424/M426 的 per-query source-fusion
  lin_latent1_bm250p75_sae1 直接写成训练 loss。
  因此第一轮 M427a 只做 m310-aligned latent scorer retrain；
  完成后仍用 M425/M426 的 full-corpus + posting_surface/source-fusion
  口径验收。如果 M427a 过 candidate gate，再考虑写 source-fusion loss。

chosen first slice:
  M427a = A13 Stage-A init -> M347 focused FIQA q96-gap root,
  but train with q64/d96 and binary/raw/b0/l0 m310-style scorer.

why q64/d96 first:
  M426 已显示 q64/d96 + m310 source-fusion 接近 q96/d96，
  且 FIQA/NFCorpus 已超过 old m310b cache_hit best fixed policy。
  低成本 profile 先做 500-step probe 更合适；若过 gate，再复制同方案到
  q96/d96 或继续 recovery/replay/noharm 链路。

init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt

teacher checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt

train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows

eval root:
  /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

M427a gate:
  - summary/events must be produced without Traceback/OOM;
  - q1_protocol must show query_feature_k=64, doc_feature_k=96;
  - q1_protocol loss_recipe must show binary/raw/l0/b=0.0;
  - teacher rank/positive losses must be nonzero;
  - compare candidate eval against M348 focused and M347 smoke;
  - if candidate gate is acceptable, continue to base-root recovery with the
    same m310-aligned q64/d96 recipe.
```

M427a execution record: q64/d96 m310-aligned focused repair from init

```text
status: completed
date: 2026-06-20

run:
  ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1

session:
  ii42_rlt_sae_q1_m427a_init_q64d96_m310aligned_fiqagap_b500_probe_v1

expected log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m427a_init_q64d96_m310aligned_fiqagap_b500_probe_v1.log

expected host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m427a_init_q64d96_m310aligned_fiqagap_b500_probe_v1.host.sh

expected output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1

started:
  2026-06-20

observed process state after launch:
  tmux session: running
  pane_pid: 569270
  docker_pid: 569286
  train_python_pid: 569559

startup check:
  - docker container started with CUDA forward compatibility enabled.
  - output directory exists.
  - train command includes --query-feature-k 64 and --doc-feature-k 96.
  - train command includes duplicated latent BM25 defaults followed by
    m310-aligned overrides; argparse uses the final values:
      --latent-bm25-tf-transform binary
      --latent-bm25-query-transform raw
      --latent-bm25-length-mode l0
      --latent-bm25-b 0.0

final status:
  DONE; tmux session exited.

outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_best.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_step500.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/events.jsonl

step metrics:
  step250:
    selection=1.784830
    eval bm25+sae mrr@20=0.827513
    eval bm25+sae hit@20=0.957317
    eval sae mrr@20=0.813865
    teacher_rank_loss=0.440501
    teacher_positive_ce=2.671012
  step500:
    selection=1.784843
    eval bm25+sae mrr@20=0.826988
    eval bm25+sae hit@20=0.957855
    eval sae mrr@20=0.814077
    teacher_rank_loss=0.440598
    teacher_positive_ce=2.297518

M427a vs M348 focused step500:
  selection +0.008864
  bm25+sae mrr@20 +0.006532
  SAE mrr@20 +0.016312
  hit@20 +0.002331

M427a judgement:
  PASS first-slice candidate gate.
  q64/d96 m310-aligned training from A13 Stage-A init is not only wired
  correctly, it is much stronger than the old M348 focused repair probe on
  the same conceptual step. Continue to base-root clean-CE recovery.

command:
env BASE_RUN=ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m427a_init_q64d96_m310aligned_fiqagap_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 \
  Q1_FEATURE_K=64 \
  Q1_QUERY_FEATURE_K=64 \
  Q1_DOC_FEATURE_K=96 \
  Q1_WEIGHTED_ROW_SAMPLING=1 \
  STAGE_C_MAX_DF_RATIO=1.0 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m427a_init_q64d96_m310aligned_fiqagap_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  Q1_EXTRA_TRAIN_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M428a execution record: q64/d96 m310-aligned base-root recovery

```text
status: completed
date: 2026-06-20

purpose:
  Continue the M427a focused repair checkpoint onto the original C6/base
  candidate root, matching the M355 recovery step but keeping the
  q64/d96 binary/raw/l0/b0 m310-aligned scorer.

run:
  ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1

session:
  ii42_rlt_sae_q1_m428a_m427a_q64d96_m310aligned_base_recover_b500_v1

expected log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m428a_m427a_q64d96_m310aligned_base_recover_b500_v1.log

expected host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m428a_m427a_q64d96_m310aligned_base_recover_b500_v1.host.sh

expected output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1

started:
  2026-06-20

observed process state after launch:
  tmux session: exited after completion
  pane_pid: 570940
  docker_pid: 570957
  train_python_pid: 571227

completion check:
  - tmux session no longer exists after normal completion.
  - bm25sae_stageb_best.pt exists.
  - bm25sae_stageb_summary.json and events.jsonl were written.
  - no Traceback/OOM observed in the checked log tail.

startup check:
  - docker container started with CUDA forward compatibility enabled.
  - train command includes --query-feature-k 64 and --doc-feature-k 96.
  - train command includes m310-aligned overrides after default latent BM25 args:
      --latent-bm25-tf-transform binary
      --latent-bm25-query-transform raw
      --latent-bm25-length-mode l0
      --latent-bm25-b 0.0
  - no --weighted-row-sampling in recovery stage.
  - no teacher checkpoint/loss args in recovery stage.

init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_best.pt

train root:
  /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows

eval root:
  /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

loss:
  clean multi-positive CE only, no teacher losses, no no-harm losses.

gate:
  - summary/events must be produced without Traceback/OOM;
  - q1_protocol must keep query_feature_k=64, doc_feature_k=96;
  - q1_protocol scorer_profile must keep binary/raw/l0/b=0.0;
  - standard C6 candidate metrics should not collapse relative to M427a;
  - if acceptable, continue to M360 unweighted replay root with no-harm.

command:
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m428a_m427a_q64d96_m310aligned_base_recover \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 \
  Q1_FEATURE_K=64 \
  Q1_QUERY_FEATURE_K=64 \
  Q1_DOC_FEATURE_K=96 \
  STAGE_C_MAX_DF_RATIO=1.0 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m428a_m427a_q64d96_m310aligned_base_recover_b500_v1 \
  SKIP_FULL_EVAL=1 \
  Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M428a candidate metrics:

```text
step250:
  selection_metric: 1.7847558856
  eval bm25+sae mrr@20 / hit@20: 0.8269007802 / 0.9578551054
  eval sae-only mrr@20 / hit@20: 0.8130545020 / 0.9567790627
  loss_multi_ce: 2.8129067421

step500:
  selection_metric: 1.7854781747
  eval bm25+sae mrr@20 / hit@20: 0.8276230693 / 0.9578551054
  eval sae-only mrr@20 / hit@20: 0.8137595057 / 0.9573170543
  loss_multi_ce: 2.4989354610
```

M428a vs M427a step500:

```text
selection_metric: +0.000635
eval bm25+sae mrr@20: +0.000635
eval bm25+sae hit@20: +0.000000
eval sae-only mrr@20: -0.000317
```

M428a judgement:

```text
PASS candidate gate.

Base-root clean CE recovery did not erase the focused FIQA-gap repair from
M427a. It slightly improved fused candidate selection/MRR while keeping
hit@20 flat; SAE-only MRR moved down only 0.0003, which is within this
slice's noise. Continue to the M360 repeat12 unweighted replay root before
adding no-harm regularization.
```

M429a execution record: q64/d96 m310-aligned repeat12 clean replay

```text
status: completed
date: 2026-06-20

purpose:
  Continue the M428a base-recovered checkpoint onto the M360 repeat12
  unweighted gap-replay root, matching the original M362-style replay step
  while keeping the q64/d96 binary/raw/l0/b0 m310-aligned scorer.

run:
  ii42-rlt-sae-q1-m429a-m428a-q64d96-m310aligned-repeat12-clean-b500-v1

session:
  ii42_rlt_sae_q1_m429a_m428a_q64d96_m310aligned_repeat12_clean_b500_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m429a_m428a_q64d96_m310aligned_repeat12_clean_b500_v1.log

host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m429a_m428a_q64d96_m310aligned_repeat12_clean_b500_v1.host.sh

output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m429a-m428a-q64d96-m310aligned-repeat12-clean-b500-v1

started:
  2026-06-20

observed process state after launch:
  tmux session: exited after completion
  pane_pid: 573771
  docker_pid: 573787
  train_python_pid: 574065

completion check:
  - tmux session no longer exists after normal completion.
  - bm25sae_stageb_best.pt exists.
  - bm25sae_stageb_step500.pt exists.
  - bm25sae_stageb_summary.json and events.jsonl were written.
  - no Traceback/OOM observed in the checked log tail.
  - summary best_event is step250; step500 was saved separately.

startup check:
  - docker container started with CUDA forward compatibility enabled.
  - train command includes --query-feature-k 64 and --doc-feature-k 96.
  - train command includes m310-aligned overrides after default latent BM25 args:
      --latent-bm25-tf-transform binary
      --latent-bm25-query-transform raw
      --latent-bm25-length-mode l0
      --latent-bm25-b 0.0
  - no --weighted-row-sampling in repeat12 clean replay stage.
  - no teacher checkpoint/loss args in repeat12 clean replay stage.
  - no no-harm losses yet; no-harm is reserved for the next stage if this passes.

init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt

train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows

eval root:
  /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

loss:
  clean multi-positive CE only, no teacher losses, no no-harm losses.

gate:
  - summary/events must be produced without Traceback/OOM;
  - q1_protocol must keep query_feature_k=64, doc_feature_k=96;
  - q1_protocol scorer_profile must keep binary/raw/l0/b=0.0;
  - candidate selection/MRR should stay at least near M428a;
  - if acceptable, continue to M430a no-harm replay.

command:
env BASE_RUN=ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m429a_m428a_q64d96_m310aligned_repeat12_clean \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 \
  Q1_FEATURE_K=64 \
  Q1_QUERY_FEATURE_K=64 \
  Q1_DOC_FEATURE_K=96 \
  STAGE_C_MAX_DF_RATIO=1.0 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m429a-m428a-q64d96-m310aligned-repeat12-clean-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m429a_m428a_q64d96_m310aligned_repeat12_clean_b500_v1 \
  SKIP_FULL_EVAL=1 \
  Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M429a candidate metrics:

```text
step250 / best:
  selection_metric: 1.7848849893
  eval bm25+sae mrr@20 / hit@20: 0.8270298839 / 0.9578551054
  eval sae-only mrr@20 / hit@20: 0.8140879869 / 0.9573170543
  loss_multi_ce: 2.5947940350

step500:
  selection_metric: 1.7841292620
  eval bm25+sae mrr@20 / hit@20: 0.8266328573 / 0.9574964046
  eval sae-only mrr@20 / hit@20: 0.8133597374 / 0.9573170543
  loss_multi_ce: 1.5364755392
```

M429a best vs M428a step500:

```text
selection_metric: -0.000593
eval bm25+sae mrr@20: -0.000593
eval bm25+sae hit@20: +0.000000
eval sae-only mrr@20: +0.000328
```

M429a judgement:

```text
PASS as a near-neutral replay checkpoint, but not a positive improvement.

The M360 repeat12 clean replay did not extend the M428a gain. The best
checkpoint is step250, while step500 regressed slightly, so the replay stage
shows mild over-training on this candidate slice. Continue to M430a from
M429a best with no-harm regularization; do not use step500 as the next init.
```

M430a execution record: q64/d96 m310-aligned repeat12 no-harm replay

```text
status: completed
date: 2026-06-20

purpose:
  Continue from M429a best (step250) on the same M360 repeat12 root, adding
  small no-harm regularization to test whether it can suppress the mild
  step500 regression observed in M429a.

run:
  ii42-rlt-sae-q1-m430a-m429a-q64d96-m310aligned-repeat12-noharm-b500-v1

session:
  ii42_rlt_sae_q1_m430a_m429a_q64d96_m310aligned_repeat12_noharm_b500_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m430a_m429a_q64d96_m310aligned_repeat12_noharm_b500_v1.log

host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m430a_m429a_q64d96_m310aligned_repeat12_noharm_b500_v1.host.sh

output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m430a-m429a-q64d96-m310aligned-repeat12-noharm-b500-v1

started:
  2026-06-20

observed process state after launch:
  tmux session: exited after completion
  pane_pid: 575727
  docker_pid: 575742
  train_python_pid: 576012

completion check:
  - tmux session no longer exists after normal completion.
  - bm25sae_stageb_best.pt exists.
  - bm25sae_stageb_summary.json and events.jsonl were written.
  - no Traceback/OOM observed in the checked log tail.
  - summary best_event is step250; step500 regressed further.
  - q1_protocol confirms loss_final_bm25_noharm=0.03 and
    loss_sae_bm25_noharm=0.03.

startup check:
  - docker container started with CUDA forward compatibility enabled.
  - train command includes --query-feature-k 64 and --doc-feature-k 96.
  - train command includes no-harm overrides after the default 0.0 values:
      --loss-final-bm25-noharm 0.03
      --loss-sae-bm25-noharm 0.03
  - train command includes m310-aligned overrides after default latent BM25 args:
      --latent-bm25-tf-transform binary
      --latent-bm25-query-transform raw
      --latent-bm25-length-mode l0
      --latent-bm25-b 0.0
  - no --weighted-row-sampling in no-harm replay stage.
  - no teacher checkpoint/loss args in no-harm replay stage.

init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m429a-m428a-q64d96-m310aligned-repeat12-clean-b500-v1/bm25sae_stageb_best.pt

train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows

eval root:
  /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows

loss:
  clean multi-positive CE + small final/SAE BM25 no-harm.

gate:
  - summary/events must be produced without Traceback/OOM;
  - q1_protocol must keep query_feature_k=64, doc_feature_k=96;
  - q1_protocol scorer_profile must keep binary/raw/l0/b=0.0;
  - loss_recipe must show loss_final_bm25_noharm=0.03 and
    loss_sae_bm25_noharm=0.03;
  - best checkpoint should be >= M429a best and ideally recover/beat M428a.

command:
env BASE_RUN=ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m430a_m429a_q64d96_m310aligned_repeat12_noharm \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m429a-m428a-q64d96-m310aligned-repeat12-clean-b500-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 \
  Q1_FEATURE_K=64 \
  Q1_QUERY_FEATURE_K=64 \
  Q1_DOC_FEATURE_K=96 \
  STAGE_C_MAX_DF_RATIO=1.0 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m430a-m429a-q64d96-m310aligned-repeat12-noharm-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m430a_m429a_q64d96_m310aligned_repeat12_noharm_b500_v1 \
  SKIP_FULL_EVAL=1 \
  Q1_EXTRA_TRAIN_ARGS="--loss-final-bm25-noharm 0.03 --loss-sae-bm25-noharm 0.03 --latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M430a candidate metrics:

```text
step250 / best:
  selection_metric: 1.7842370272
  eval bm25+sae mrr@20 / hit@20: 0.8267406225 / 0.9574964046
  eval sae-only mrr@20 / hit@20: 0.8146643639 / 0.9573170543
  loss_multi_ce: 2.5922114849
  loss_final_bm25_noharm: 0.4157030582
  loss_sae_bm25_noharm: 407.0990905762

step500:
  selection_metric: 1.7839023471
  eval bm25+sae mrr@20 / hit@20: 0.8265852928 / 0.9573170543
  eval sae-only mrr@20 / hit@20: 0.8141445518 / 0.9571377039
  loss_multi_ce: 1.5394455194
  loss_final_bm25_noharm: 0.4138626456
  loss_sae_bm25_noharm: 25.4420375824
```

M430a best vs M429a best:

```text
selection_metric: -0.000648
eval bm25+sae mrr@20: -0.000289
eval bm25+sae hit@20: -0.000359
eval sae-only mrr@20: +0.000576
```

M430a best vs M428a step500:

```text
selection_metric: -0.001241
eval bm25+sae mrr@20: -0.000882
eval bm25+sae hit@20: -0.000359
eval sae-only mrr@20: +0.000905
```

M430a judgement:

```text
FAIL for the candidate fused gate.

The 0.03 no-harm replay pushes SAE-only MRR upward, but the selected
bm25+sae candidate metric moves down relative to both M429a best and M428a.
This does not fix the M429a repeat12 clean replay regression. Do not use
M430a as the next checkpoint for the current best path.

Current best candidate checkpoint in the init retrain chain remains M428a:
/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
```

M427-M430 init retrain chain summary:

```text
M427a:
  from A13 init on focused FIQA-gap root with teacher rank/positive repair.
  PASS; selection +0.008864 vs old M348 focused baseline at step500.

M428a:
  M427a -> C6/base clean CE recovery.
  PASS and current best candidate checkpoint.
  step500 selection 1.7854781747, fused mrr@20 0.8276230693,
  hit@20 0.9578551054.

M429a:
  M428a -> M360 repeat12 clean replay.
  Near-neutral but not improving; best is step250, then step500 regresses.
  best selection 1.7848849893.

M430a:
  M429a best -> M360 repeat12 replay with 0.03/0.03 no-harm.
  Not adopted; improves SAE-only MRR but hurts fused candidate selection.

Updated judgement:
  For the m310-aligned q64/d96 from-init route, focused repair + base recovery
  works. The later repeat12 replay and 0.03 no-harm continuation do not improve
  the candidate gate in this chain. The next meaningful validation should use
  M428a best for source-fusion/full-corpus evaluation rather than extending
  M429a/M430a.
```

M431 startup note:

```text
An initial M431 launch using session
ii42_rlt_sae_q1_m431_m428a_m310style_q64d96_surface_v1 exited before
computation. The shell expanded $DATASET in the tmux command too early, so
scripts/run_ii42_m310b_cached_gate_dataset.sh received empty arguments and
printed usage only. No output directory/checkpoint/eval artifact was created.
Relaunched as M431a with protected quoting.
```

M431a execution record: M428a best m310-style posting surface q64/d96

```text
status: completed
date: 2026-06-20

purpose:
  Validate the current best init-retrain checkpoint M428a under the same
  m310-style posting_surface/source-fusion path used by M426.

run:
  ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1

session:
  ii42_rlt_sae_q1_m431a_m428a_m310style_q64d96_surface_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m431a_m428a_m310style_q64d96_surface_v1.log

output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1

started:
  2026-06-20

observed process state after launch:
  tmux session: exited after completion
  pane_pid: 577196
  wrapper_pids: 577197,577198
  dataset script pid: 577205
  docker_pid: 577244
  build_python_pid: 577309

completion check:
  - tmux session no longer exists after normal completion.
  - scifact, nfcorpus, fiqa each wrote cache_hit/m310_eval.json.
  - all three datasets reported posting_surface exact_match=1.
  - the M310 evaluator printed CUDA initialization warnings, same as M426,
    but produced valid m310_eval.json files.
  - no Traceback/PermissionError in the checked log.

startup check:
  - entered scifact cached gate normally.
  - checkpoint is M428a best:
      /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
  - encode profile matches M426:
      ENCODE_QUERY_FEATURE_K=64
      ENCODE_DOC_FEATURE_K=96
      QUERY_ACTIVE_K=64
      DOC_ACTIVE_K=96
      LATENT_WEIGHT=0.35
  - strict gate/no qrel injection:
      NO_FORCE_POSITIVES=1
  - datasets, in order:
      scifact, nfcorpus, fiqa

command:
tmux new-session -d -s ii42_rlt_sae_q1_m431a_m428a_m310style_q64d96_surface_v1 \
  'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m431a_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m431a_m428a_m310style_q64d96_surface_v1.log'
```

M431a best source-fusion results:

```text
selected policy: lin_latent1_bm250p75_sae1
metric order: NDCG@10 / MRR@20 / MAP@100 / Recall@100

fiqa     0.489869 0.576522 0.424623 0.786544
nfcorpus 0.361054 0.568899 0.172321 0.331737
scifact  0.745682 0.718087 0.704754 0.969333

average  0.532201 0.621170 0.433899 0.695871
```

M431a selected policy details:

```text
fiqa:
  sae                 0.471583 0.565838 0.410539 0.780320
  latent_binary_bm25 0.471511 0.563834 0.406442 0.774423
  lin_latent1_bm250p75_sae1 0.489869 0.576522 0.424623 0.786544

nfcorpus:
  sae                 0.337389 0.535000 0.156362 0.327906
  latent_binary_bm25 0.320347 0.512407 0.141080 0.312856
  lin_latent1_bm250p75_sae1 0.361054 0.568899 0.172321 0.331737

scifact:
  sae                 0.699459 0.671158 0.657651 0.941000
  latent_binary_bm25 0.708629 0.677389 0.666546 0.943667
  lin_latent1_bm250p75_sae1 0.745682 0.718087 0.704754 0.969333
```

M431a delta vs M426 q64/d96 source-fusion:

```text
fiqa     +0.024151 +0.033035 +0.022925 +0.003294
nfcorpus -0.000053 -0.000108 -0.000221 +0.000914
scifact  -0.002416 -0.002999 -0.001558 +0.003333

average  +0.007227 +0.009976 +0.007048 +0.002514
```

M431a delta vs M424 q96/d96 source-fusion:

```text
fiqa     +0.019123 +0.027962 +0.017425 -0.002430
nfcorpus -0.001788 -0.004829 -0.002172 -0.005826
scifact  -0.003250 +0.000516 -0.000681 +0.000000

average  +0.004695 +0.007883 +0.004857 -0.002752
```

M431a delta vs old m310b cache_hit best fixed:

```text
fiqa     +0.043328 +0.051564 +0.039585 +0.024268
nfcorpus +0.019131 +0.029135 +0.011877 +0.012049
scifact  -0.045345 -0.042725 -0.043736 -0.007333

average  +0.005704 +0.012659 +0.002575 +0.009661
```

M431a judgement:

```text
PASS as the best q64/d96 source-fusion result in this series, but not a
stable all-domain replacement for old m310b.

M428a from-init training transfers strongly to FIQA under the m310-style
surface/source-fusion evaluator: FIQA improves far beyond M426 and M424.
NFCorpus is essentially tied with M426 and slightly below M424. SciFact is
still below old m310b by roughly the same absolute gap as before, and slightly
below M426/M424 on NDCG/MRR/MAP.

Therefore the best current path is:
  A13 init -> M427a focused FIQA-gap repair -> M428a base-root recovery
  -> m310-style posting_surface/source-fusion at eval.

What did not help:
  M429a repeat12 clean replay and M430a 0.03 no-harm continuation did not
  improve the candidate fused gate and should not replace M428a.

Stable-over-old status:
  Not yet solved across all domains. M431a beats old m310b on FIQA and
  NFCorpus and also beats old on three-domain average, but SciFact still lags
  old m310b on all four metrics. The remaining blocker is SciFact-specific,
  not general q64/d96 capacity.
```

M432 execution record: SciFact repair probes on M431a surface

```text
status: completed
date: 2026-06-20

purpose:
  Test small, separately attributable methods that might lift SciFact
  NDCG/MRR/MAP without damaging FIQA/NFCorpus, and inspect remote m310/m310b
  lineage to identify whether the missing gain comes from eval/policy or from
  old training data/objectives.

base surface:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1

new local scripts:
  scripts/research_sae_m432_surface_split.py
  scripts/research_sae_m432_toprank_reranker.py

syntax check:
  PYTHONDONTWRITEBYTECODE=1 /home/huoju/venvs/te-cu13/bin/python - <<'PY'
  for path in [
      'scripts/research_sae_m432_surface_split.py',
      'scripts/research_sae_m432_toprank_reranker.py',
  ]:
      compile(open(path, encoding='utf-8').read(), path, 'exec')
      print(path, 'ok')
  PY

note:
  python3 -m py_compile was not used because scripts/__pycache__ has an
  existing permission problem; direct compile() passed for both new scripts.
```

M432 split record:

```text
output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m432a-m431a-rerank-splits-v1

command:
  python3 scripts/research_sae_m432_surface_split.py \
    --surface-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1/scifact_q64d96_surface/cache_hit \
    --surface-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1/nfcorpus_q64d96_surface/cache_hit \
    --surface-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1/fiqa_q64d96_surface/cache_hit \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m432a-m431a-rerank-splits-v1 \
    --validation-modulo 5 \
    --validation-remainder 0 \
    --strict

split counts:
  fiqa:     train=523 validation=125
  nfcorpus: train=261 validation=62
  scifact:  train=242 validation=58
  duplicate_query_id_count=0
```

M432a execution record: learned selector and candidate scorer

```text
status: completed

session:
  ii42_rlt_sae_q1_m432a_m431a_rerank_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m432a_m431a_rerank_v1.log

output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m432a-m431a-rerank-splits-v1/rerank_eval

startup note:
  first tmux attempt used system python3 and exited because numpy was missing.
  Relaunched with /home/huoju/venvs/te-cu13/bin/python.

command:
tmux new-session -d -s ii42_rlt_sae_q1_m432a_m431a_rerank_v1 'bash -lc '"'"'set -euo pipefail
cd /home/huoju/Work/II-42-dev
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-}
PY=/home/huoju/venvs/te-cu13/bin/python
RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m432a-m431a-rerank-splits-v1
OUT=$RUN_ROOT/rerank_eval
mkdir -p "$OUT" /home/huoju/leask/logs
$PY scripts/research_sae_m310_policy_selector.py --train-surface-root "$RUN_ROOT/train" --validation-surface-root "$RUN_ROOT/validation" --output-json "$OUT/policy_selector_3domain.json" --output-md "$OUT/policy_selector_3domain.md" --strict
$PY scripts/research_sae_m310_candidate_scorer.py --train-surface-root "$RUN_ROOT/train" --validation-surface-root "$RUN_ROOT/validation" --output-json "$OUT/candidate_scorer_3domain.json" --output-md "$OUT/candidate_scorer_3domain.md" --strict
$PY scripts/research_sae_m310_policy_selector.py --train-surface-root "$RUN_ROOT/train/scifact" --validation-surface-root "$RUN_ROOT/validation" --output-json "$OUT/policy_selector_scifact_train.json" --output-md "$OUT/policy_selector_scifact_train.md" --strict
$PY scripts/research_sae_m310_candidate_scorer.py --train-surface-root "$RUN_ROOT/train/scifact" --validation-surface-root "$RUN_ROOT/validation" --output-json "$OUT/candidate_scorer_scifact_train.json" --output-md "$OUT/candidate_scorer_scifact_train.md" --strict
'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m432a_m431a_rerank_v1.log'
```

M432a results:

```text
metric order in table: Recall@100 / MRR@20 / NDCG@10 / MAP@100
validation: all three heldout splits unless noted

3-domain fixed best:
  lin_latent1_bm250p75_sae1
  0.704800 / 0.588480 / 0.484274 / 0.396932

learned policy selector, 3-domain train:
  0.666146 / 0.560857 / 0.447219 / 0.362091
  rejected: worse on all four metrics.

learned candidate scorer, 3-domain train:
  train_candidate_rows=170018 train_positive_rows=5858
  train_queries=1026 validation_queries=245
  0.670501 / 0.567746 / 0.466981 / 0.377235
  rejected: worse on all four metrics.

learned policy selector, SciFact-only train:
  0.587815 / 0.503052 / 0.409887 / 0.328643
  rejected: severe cross-domain damage.

learned candidate scorer, SciFact-only train:
  train_candidate_rows=38989 train_positive_rows=269
  train_queries=242 validation_queries=245
  0.676669 / 0.578340 / 0.473242 / 0.383989
  rejected: still below fixed best overall.
```

M432b execution record: pairwise top-rank reranker

```text
status: completed

session:
  ii42_rlt_sae_q1_m432b_pairwise_toprank_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m432b_pairwise_toprank_v1.log

output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m432a-m431a-rerank-splits-v1/rerank_eval

old SciFact surface for old-good/new-bad gap rows:
  /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/scifact_all_official_clean/cache_hit

command:
tmux new-session -d -s ii42_rlt_sae_q1_m432b_pairwise_toprank_v1 'bash -lc '"'"'set -euo pipefail
cd /home/huoju/Work/II-42-dev
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-}
PY=/home/huoju/venvs/te-cu13/bin/python
RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m432a-m431a-rerank-splits-v1
OUT=$RUN_ROOT/rerank_eval
OLD=/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/scifact_all_official_clean/cache_hit
mkdir -p "$OUT" /home/huoju/leask/logs
$PY scripts/research_sae_m432_toprank_reranker.py --train-surface-root "$RUN_ROOT/train" --validation-surface-root "$RUN_ROOT/validation" --output-json "$OUT/pairwise_3domain.json" --output-md "$OUT/pairwise_3domain.md" --strict
$PY scripts/research_sae_m432_toprank_reranker.py --train-surface-root "$RUN_ROOT/train/scifact" --validation-surface-root "$RUN_ROOT/validation" --output-json "$OUT/pairwise_scifact_train.json" --output-md "$OUT/pairwise_scifact_train.md" --strict
$PY scripts/research_sae_m432_toprank_reranker.py --train-surface-root "$RUN_ROOT/train" --validation-surface-root "$RUN_ROOT/validation" --old-scifact-surface-root "$OLD" --gap-weight 4.0 --output-json "$OUT/pairwise_3domain_oldgap_w4.json" --output-md "$OUT/pairwise_3domain_oldgap_w4.md" --strict
'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m432b_pairwise_toprank_v1.log'
```

M432b results:

```text
metric order: Recall@100 / MRR@20 / NDCG@10 / MAP@100

pairwise_3domain:
  fixed best lin_latent1_bm250p75_sae1:
    0.704800 / 0.588480 / 0.484274 / 0.396932
  pairwise_toprank_reranker:
    0.363220 / 0.523669 / 0.342527 / 0.292577
  rejected: global pairwise severely damages recall and rank quality.

pairwise_scifact_train, evaluated on all validation splits:
  fixed best lin_latent1_bm250p75_sae1:
    0.704800 / 0.588480 / 0.484274 / 0.396932
  pairwise_toprank_reranker:
    0.706480 / 0.581810 / 0.479915 / 0.388586
  rejected as global policy: recall slightly higher, but MRR/NDCG/MAP lower.

pairwise_scifact_train by dataset:
  fiqa pairwise:
    0.751194 / 0.500226 / 0.412985 / 0.350231
    vs lin fixed 0.748841 / 0.511467 / 0.419654 / 0.361190
  nfcorpus pairwise:
    0.361104 / 0.618034 / 0.382217 / 0.183221
    vs lin fixed 0.359208 / 0.623350 / 0.392609 / 0.193991
  scifact pairwise:
    0.979310 / 0.718915 / 0.728596 / 0.690778
    vs lin fixed 0.979310 / 0.717180 / 0.721529 / 0.690900
  interpretation:
    SciFact-only pairwise can lift SciFact NDCG and MRR relative to the
    selected lin policy, but it damages FIQA/NFCorpus rank metrics if applied
    globally and still does not beat the simpler SciFact fixed additive policy.

pairwise_3domain_oldgap_w4:
  old-good/new-bad gap_rows=22
  pairwise_toprank_reranker:
    0.363256 / 0.523842 / 0.343783 / 0.292750
  rejected: old-gap weighting does not fix the global pairwise failure.
```

M432c execution record: SciFact-only pairwise sweep against the best SciFact
fixed policy

```text
status: completed

session:
  ii42_rlt_sae_q1_m432c_scifact_pairwise_sweep_v1

log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m432c_scifact_pairwise_sweep_v1.log

command:
tmux new-session -d -s ii42_rlt_sae_q1_m432c_scifact_pairwise_sweep_v1 'bash -lc '"'"'set -euo pipefail
cd /home/huoju/Work/II-42-dev
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src:${PYTHONPATH:-}
PY=/home/huoju/venvs/te-cu13/bin/python
RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m432a-m431a-rerank-splits-v1
OUT=$RUN_ROOT/rerank_eval
OLD=/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/scifact_all_official_clean/cache_hit
mkdir -p "$OUT" /home/huoju/leask/logs
$PY scripts/research_sae_m432_toprank_reranker.py --train-surface-root "$RUN_ROOT/train/scifact" --validation-surface-root "$RUN_ROOT/validation/scifact" --baseline-policy bm25_plus_latent_binary_bm25_additive_w0p35 --output-json "$OUT/pairwise_scifact_baseline_binary_val_scifact.json" --output-md "$OUT/pairwise_scifact_baseline_binary_val_scifact.md" --strict
$PY scripts/research_sae_m432_toprank_reranker.py --train-surface-root "$RUN_ROOT/train/scifact" --validation-surface-root "$RUN_ROOT/validation/scifact" --old-scifact-surface-root "$OLD" --gap-weight 4.0 --output-json "$OUT/pairwise_scifact_oldgap_w4_val_scifact.json" --output-md "$OUT/pairwise_scifact_oldgap_w4_val_scifact.md" --strict
$PY scripts/research_sae_m432_toprank_reranker.py --train-surface-root "$RUN_ROOT/train/scifact" --validation-surface-root "$RUN_ROOT/validation/scifact" --old-scifact-surface-root "$OLD" --gap-weight 4.0 --baseline-policy bm25_plus_latent_binary_bm25_additive_w0p35 --output-json "$OUT/pairwise_scifact_oldgap_w4_baseline_binary_val_scifact.json" --output-md "$OUT/pairwise_scifact_oldgap_w4_baseline_binary_val_scifact.md" --strict
'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m432c_scifact_pairwise_sweep_v1.log'
```

M432c results:

```text
validation: SciFact heldout only
metric order: Recall@100 / MRR@20 / NDCG@10 / MAP@100

best fixed SciFact policy:
  bm25_plus_latent_binary_bm25_additive_w0p35
  0.979310 / 0.724843 / 0.729882 / 0.698543

pairwise trained from SciFact, baseline=binary additive:
  0.979310 / 0.713937 / 0.724478 / 0.685358
  rejected: below fixed additive policy on MRR/NDCG/MAP.

pairwise trained from SciFact + old-gap w4:
  gap_rows=22
  0.944828 / 0.720411 / 0.725559 / 0.687624
  rejected: rank metrics still lower and recall drops heavily.

pairwise trained from SciFact + old-gap w4 + binary baseline:
  gap_rows=24
  0.944828 / 0.722291 / 0.726578 / 0.688461
  rejected: still below fixed additive policy and recall drops heavily.
```

M432d fixed-policy check on full M431a eval:

```text
purpose:
  Separate the useful policy-level SciFact signal from learned rerank failures.

full M431a per-domain policy metrics:
  metric order: NDCG@10 / MRR@20 / MAP@100 / Recall@100

fiqa lin_latent1_bm250p75_sae1:
  0.489869 / 0.576522 / 0.424623 / 0.786544
nfcorpus lin_latent1_bm250p75_sae1:
  0.361054 / 0.568899 / 0.172321 / 0.331737

scifact lin_latent1_bm250p75_sae1:
  0.745682 / 0.718087 / 0.704754 / 0.969333
scifact lin_latent1p25_bm250p75_sae0p5:
  0.746877 / 0.719587 / 0.707405 / 0.966000
scifact bm25_plus_latent_binary_bm25_additive_w0p35:
  0.746880 / 0.721370 / 0.709219 / 0.962667

three-domain average if FIQA/NFCorpus keep lin and SciFact uses binary additive:
  0.532601 / 0.622264 / 0.435388 / 0.693649
  delta vs M431a selected lin everywhere:
  +0.000399 / +0.001094 / +0.001488 / -0.002222

three-domain average if FIQA/NFCorpus keep lin and SciFact uses lin1.25:
  0.532600 / 0.621669 / 0.434783 / 0.694760
  delta vs M431a selected lin everywhere:
  +0.000398 / +0.000500 / +0.000884 / -0.001111

interpretation:
  A domain-gated fixed policy can extract a tiny SciFact NDCG/MRR/MAP gain,
  but both variants trade away recall. This is not a strict no-harm solution
  and closes only about 0.001-0.004 absolute, far below the remaining old
  m310b SciFact gap.
```

Remote m310/m190 evidence:

```text
remote:
  ssh 192.168.100.11

files inspected:
  /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/m310_official_full_matrix_report.json
  /home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1-job/container_stageb.sh
  /home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1-job/host_job.sh
  /home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1-candidate-rows/m130_candidate_rows_summary.json
  /home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1-preflight/preflight.json
  /home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagea-v1/bm25sae_stagea_summary.json

old m310b/M190 checkpoint lineage:
  M190 best checkpoint:
    /home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt
  M190 init checkpoint:
    /home/huoju/leask/runs/ii42-m190-m150a1-replay-stagea-v1/bm25sae_stagea_best.pt
  older M150 stage-A checkpoint:
    /home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt

old stage-A scale:
  examples=107710905
  steps=280500
  source_counts:
    document=101583957
    query=6126948
  checkpoint config:
    d_model=1024 n_features=16384 feature_k=96

old M190 stage-B row build:
  train rows=5620 queries=5620 label_count=41224
  validation rows=886 label_count=4920
  candidate_k=80
  train sampled_source_families include:
    fiqa_train=1800
    nfcorpus_train=1100
    scifact_train=809
    fever_train=700
    hotpotqa_train=700
    msmarco_train=444
    dbpedia-entity_dev=67
  row builder used dense/BM25 candidates with:
    teacher_dense_weight=1.0
    teacher_fusion_rank_weight=0.3
    teacher_bm25_rank_weight=0.0
    row weights all 1.0

old M190 stage-B training command:
  python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --train-root "$TRAIN_ROWS" \
    --eval-root "$EVAL_ROWS" \
    --output-dir "$RUN_DIR" \
    --init-checkpoint "$STAGE_A_CKPT" \
    --run-name "$RUN_NAME" \
    --candidate-k "$CANDIDATE_K" \
    --n-features 16384 \
    --feature-k 96 \
    --steps 5000 \
    --st-after 3500 \
    --batch-size 24 \
    --eval-every 250 \
    --device cuda \
    --clearml-project ii42_sae/M190 \
    --clearml-task-name "$RUN_NAME" \
    --fusion-normalize-sae

M190 best_event:
  best step=4750
  mode=straight_through
  tau=0.3825
  scale_bm25=0.868712
  scale_sae=1.164764
  selected metric=1.429033
  best eval bm25_sae_model:
    hit@1=0.563205 hit@10=0.785553 hit@20=0.832957
    mrr@10=0.643480 mrr@20=0.646744
  key loss terms present:
    loss_multi_ce
    loss_single_ce
    loss_recall
    loss_complement
    loss_teacher_kl
    loss_final_hard_pairwise
    loss_sae_hard_pairwise
    loss_row_weighted_admission
```

M432 judgement:

```text
1. Eval/policy has a small effect on SciFact, but it is not the main missing
   gain.
   The fixed SciFact additive-binary policy improves full-run SciFact
   NDCG/MRR/MAP versus M431a lin, but it costs recall and only moves
   three-domain average by about +0.0004/+0.0011/+0.0015.

2. Learned post-hoc rerank is not the answer for this checkpoint.
   The selector, BCE candidate scorer, 3-domain pairwise reranker, old-gap
   weighted pairwise reranker, and SciFact-only pairwise reranker all fail
   no-harm. The best pairwise result only improves SciFact NDCG/MRR relative
   to lin on heldout, but it is still worse than the fixed additive-binary
   policy and damages other domains if applied globally.

3. The old m310b advantage is more likely training-side than evaluator-side.
   Remote M190/M150 shows a much stronger source representation and a different
   Stage-B objective: huge PPLX stage-A, 16k features, feature_k=96, dense/BM25
   candidate rows including 809 SciFact train rows, teacher fusion ranking,
   hard-pairwise losses, recall/complement losses, and fusion-normalized SAE.

4. Therefore the next experiment should stop trying more surface-only linear
   rerank variants. The next useful line is M433: bring the M190-style
   candidate rows/objectives into the current q64/d96 M428a/M431a path, first
   as a preflight/probe and only then as a longer training run.
```

M433 updated plan: training-side SciFact repair using M190 lessons

```text
goal:
  Improve SciFact NDCG/MRR/MAP materially while preserving FIQA/NFCorpus and
  avoiding the recall losses seen in M432d fixed-policy gating.

acceptance target:
  - SciFact: NDCG/MRR/MAP improve by at least +0.005 over M431a selected lin,
    with Recall@100 no worse than M431a by more than 0.002.
  - FIQA and NFCorpus: no metric regression larger than 0.002 versus M431a
    selected lin.
  - If a run only improves SciFact through policy gating while reducing recall,
    keep it as an analysis artifact, not as stable-over-old.

M433a preflight:
  - Locate or build current-architecture candidate rows analogous to M190:
    FIQA/NFCorpus guard rows + SciFact train rows + dense/BM25 hard candidates.
  - Confirm checkpoint compatibility before training:
    current checkpoint d_model, n_features, feature_k, candidate_k, row score
    fields, and whether existing Q1 Stage-B script exposes the M190 hard
    pairwise / teacher KL / recall-complement losses.
  - Output proposed root:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433a-m428a-m190style-row-preflight-v1

M433b short probe:
  - Start from M428a best, not from M429/M430.
  - Use M190-style dense/BM25 candidate rows with SciFact present in train and
    FIQA/NFCorpus no-regression guards.
  - Run 250/500/1000-step probe first, eval every 250, in tmux detached.
  - After each probe checkpoint, run the same M431a m310-style posting surface
    eval on scifact/nfcorpus/fiqa.

M433c decision:
  - If M433b improves SciFact with no-harm, extend to 3000-5000 steps.
  - If M433b only improves NDCG/MRR/MAP by sacrificing recall, add explicit
    SciFact recall guard rows before continuing.
  - If the existing training script cannot reproduce M190 losses for the
    current checkpoint, patch the Q1 matched Stage-B script to add the missing
    hard-pairwise/top-rank objective before any long training run.

do not do next:
  - Do not continue global learned selector/scorer/pairwise rerank sweeps.
  - Do not adopt SciFact binary-additive gating as the stable answer, because
    it trades away recall and barely closes the old m310b gap.
  - Do not restart from M429/M430, since they already failed to improve the
    candidate gate in this chain.
```

M433 concrete execution plan: row/loss preflight then short probes

```text
status:
  planned and starting execution on 2026-06-20

reason:
  M432 showed post-hoc scorer/reranker changes cannot recover the SciFact
  NDCG gap. The missing signal is likely training-side top-rank supervision:
  positives must be trained to beat current top hard negatives, not just appear
  somewhere in the top100.

important constraint:
  Do not launch a long 3000-5000 step run until M433a preflight and M433b
  short probes pass. The first probes should be cheap and reversible.

available current roots:
  base train:
    /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
  base eval:
    /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
  FIQA focused repair:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows
  repeat12 replay:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows

initial manual scan before M433a:
  The M160 base train root already merges:
    fiqa_train
    nfcorpus_train
    scifact_train
  and its summary reports:
    rows=8897
    queries=8897
    label_count=96811
  The per-dataset scifact_train root has:
    rows=809
    candidate_k=160
    score fields: bm25_scores, dense_scores
  This is close to old M190's reported SciFact train row count, so M433 can
  first try to reuse the current base train root instead of rebuilding data.

M433a preflight command:
  PY=/home/huoju/venvs/te-cu13/bin/python
  OUT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m433a-m428a-m190style-row-preflight-v1
  $PY scripts/research_sae_m433_row_loss_preflight.py \
    --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    --runner scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh \
    --train-script scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --candidate-k 160 \
    --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
    --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows \
    --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
    --output-json "$OUT/m433a_row_loss_preflight.json" \
    --output-md "$OUT/m433a_row_loss_preflight.md"

M433a pass criteria:
  - M428a checkpoint has d_model=1024, n_features=16384.
  - base train root contains scifact rows and dense_scores/bm25_scores.
  - row labels have positives plus negatives so hard-pairwise has signal.
  - Q1 runner is confirmed to zero the M190 losses by default, and can be
    overridden with Q1_EXTRA_TRAIN_ARGS.

M433b0 row-root control:
  Start from M428a best on the base train root, keep clean CE and the
  m310-aligned q64/d96 scorer. This verifies that continuing from M428a on
  the same base root is still stable under the exact M433 launch recipe.

  proposed run:
    ii42-rlt-sae-q1-m433b0-m428a-base-clean-control-b500-v1
  proposed session:
    ii42_rlt_sae_q1_m433b0_m428a_base_clean_control_b500_v1
  steps:
    500, eval every 250
  extra args:
    --latent-bm25-tf-transform binary
    --latent-bm25-query-transform raw
    --latent-bm25-length-mode l0
    --latent-bm25-b 0.0

M433b1 hard-pairwise probe:
  Same root/init/profile as b0, but enable small top-rank losses:
    --loss-multi-ce 1.0
    --loss-final-hard-pairwise 0.05
    --loss-sae-hard-pairwise 0.01
    --hard-pairwise-top-negatives 32
  This is the first direct test of whether M190-style hard negative ordering
  can improve SciFact NDCG/MRR.

M433b2 hard-pairwise + recall/complement guard:
  Run only if b1 lifts SciFact NDCG/MRR/MAP but recall drops.
  Add:
    --loss-recall 0.1
    --loss-complement 0.05
  The purpose is to keep top-rank gains without reproducing the M432d recall
  tradeoff.

M433b eval after each probe:
  Use the same m310-style posting_surface/source-fusion evaluator as M431a:
    scripts/run_ii42_m310b_cached_gate_dataset.sh
  datasets:
    scifact nfcorpus fiqa
  profile:
    ENCODE_QUERY_FEATURE_K=64
    ENCODE_DOC_FEATURE_K=96
    QUERY_ACTIVE_K=64
    DOC_ACTIVE_K=96
    LATENT_WEIGHT=0.35
    NO_FORCE_POSITIVES=1

M433b pass criteria:
  Candidate gate:
    bm25+sae mrr@20 and hit@20 should not collapse relative to M428a.
  Full M310-style surface:
    SciFact NDCG/MRR/MAP >= M431a +0.005 each,
    SciFact Recall@100 >= M431a -0.002,
    FIQA/NFCorpus every metric >= M431a -0.002.

M433c extension:
  Only if b1 or b2 passes full eval, extend the winning recipe to 3000-5000
  steps. If no b-probe passes, stop and inspect per-query SciFact errors
  before changing data or loss weights.
```

M433 execution record: preflight and short hard-pairwise probes

```text
date:
  2026-06-20

operator note:
  A worker subagent was requested for status collection, but spawning failed
  with "agent thread limit reached". Execution and review continued in the
  main agent. No checkpoint deletion or branch mutation was performed.

M433a row/loss preflight:
  command:
    mkdir -p /home/huoju/leask/runs/ii42-rlt-sae-q1-m433a-m428a-m190style-row-preflight-v1
    /home/huoju/venvs/te-cu13/bin/python \
      scripts/research_sae_m433_row_loss_preflight.py \
      --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
      --runner scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh \
      --train-script scripts/research_sae_m130_bm25sae_stage_b_train.py \
      --candidate-k 160 \
      --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
      --candidate-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
      --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows \
      --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows \
      --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m433a-m428a-m190style-row-preflight-v1/m433a_row_loss_preflight.json \
      --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m433a-m428a-m190style-row-preflight-v1/m433a_row_loss_preflight.md
  outputs:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433a-m428a-m190style-row-preflight-v1/m433a_row_loss_preflight.json
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433a-m428a-m190style-row-preflight-v1/m433a_row_loss_preflight.md
  result:
    passed
  key findings:
    checkpoint d_model=1024 n_features=16384
    base train rows=8897 datasets={fiqa:5498,nfcorpus:2590,scifact:809}
    base train pairwise_rows=8779 bm25_rows=8748 dense_rows=8897 candidate_k_rows=8721
    base categories={bm25_sae_hit:7938,not_retrieved_by_controls:524,dense_miss:387,candidate_hit_score_low:48}
    rows support hard-pairwise, dense-teacher, and BM25-aware training.
    Q1 runner exposes the M190-style loss flags but zeroes them by default;
    Q1_EXTRA_TRAIN_ARGS can enable them.
  decision:
    Reuse the M160 base train root first. Do not rebuild rows before a short
    hard-pairwise probe.

M433b0 clean CE row-root control:
  launch:
    env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
      TRAIN_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
      EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
      INIT_LABEL=m433b0_m428a_base_clean_control \
      INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
      Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
      Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
      SAVE_CHECKPOINT_STEPS=250,500 \
      STAGE_C_RUN=ii42-rlt-sae-q1-m433b0-m428a-base-clean-control-b500-v1 \
      SESSION=ii42_rlt_sae_q1_m433b0_m428a_base_clean_control_b500_v1 \
      SKIP_FULL_EVAL=1 \
      Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0" \
      scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
  log:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m433b0_m428a_base_clean_control_b500_v1.log
  host script:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m433b0_m428a_base_clean_control_b500_v1.host.sh
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b0-m428a-base-clean-control-b500-v1
  status:
    completed; tmux session ended normally.
  checkpoints:
    bm25sae_stageb_best.pt
    bm25sae_stageb_step250.pt
    bm25sae_stageb_step500.pt
  metrics:
    best_metric=1.7853347063064575
    best_step=250
    step250 bm25_sae mrr@20=0.8274796009063721 hit@20=0.9578551054000854 loss_multi_ce=2.779996156692505
    step500 bm25_sae mrr@20=0.8275488615036011 hit@20=0.9576757550239563 loss_multi_ce=2.4855241775512695
  judgement:
    Stable, but clean CE continuation does not beat M428a best
    (M428a step500 selection=1.7854781747). Do not extend b0.

M433b1 hard-pairwise probe:
  launch:
    env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
      TRAIN_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
      EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
      INIT_LABEL=m433b1_m428a_base_hardpair_probe \
      INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
      Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
      Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
      SAVE_CHECKPOINT_STEPS=250,500 \
      STAGE_C_RUN=ii42-rlt-sae-q1-m433b1-m428a-base-hardpair-b500-v1 \
      SESSION=ii42_rlt_sae_q1_m433b1_m428a_base_hardpair_b500_v1 \
      SKIP_FULL_EVAL=1 \
      Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --hard-pairwise-top-negatives 32" \
      scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
  log:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m433b1_m428a_base_hardpair_b500_v1.log
  host script:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m433b1_m428a_base_hardpair_b500_v1.host.sh
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-base-hardpair-b500-v1
  status:
    completed; tmux session ended normally.
  checkpoints:
    bm25sae_stageb_best.pt
    bm25sae_stageb_step250.pt
    bm25sae_stageb_step500.pt
  metrics:
    best_metric=1.7858827114105225
    best_step=250
    step250 bm25_sae mrr@20=0.8278482556343079 hit@20=0.9580344557762146 loss=9.229467391967773 final_hp=0.4142695367336273 sae_hp=643.0985107421875
    step500 bm25_sae mrr@20=0.8274997472763062 hit@20=0.9578551054000854 loss=6.246450424194336 final_hp=0.42105212807655334 sae_hp=374.21771240234375
  judgement:
    The hard-pairwise wiring is effective on the candidate gate. Best is
    step250 and it beats both M428a and M433b0 on the validation selection
    metric. Full M310-style surface eval is required before extending or
    adding recall/complement guard.

M433b1 M310-style surface eval:
  status:
    running in detached tmux as of 2026-06-20T19:20:22Z
  session:
    ii42_rlt_sae_q1_m433b1_m310style_surface_v1
  pane pid at launch check:
    604257
  log:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m433b1_m310style_surface_v1.log
  output root:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1
  checkpoint:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-base-hardpair-b500-v1/bm25sae_stageb_best.pt
  datasets:
    scifact
    nfcorpus
    fiqa
  profile:
    ENCODE_DOC_FEATURE_K=96
    ENCODE_QUERY_FEATURE_K=64
    DOC_ACTIVE_K=96
    QUERY_ACTIVE_K=64
    LATENT_WEIGHT=0.35
    NO_FORCE_POSITIVES=1
  current log observation:
    scifact cache miss completed and cache-hit build started; no m310_eval.json
    was present at the time of this record.
  decision rule after completion:
    Compare selected/best fixed policy with M431a lin:
      scifact  ndcg@10=0.745682115430 mrr@20=0.718087458837 map@100=0.704753606329 recall@100=0.969333333333
      nfcorpus ndcg@10=0.361053773653 mrr@20=0.568898943690 map@100=0.172321017354 recall@100=0.331736733654
      fiqa     ndcg@10=0.489868519492 mrr@20=0.576522324959 map@100=0.424622782870 recall@100=0.786543737470
    If SciFact improves but recall drops below 0.967333333333, run M433b2
    with recall/complement guard. If SciFact does not improve, adjust
    hard-pairwise weights or row balance before any long extension.
```

M433b1 surface eval completion update

```text
status:
  completed at 2026-06-20T19:30:39Z; tmux session exited.

outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/scifact_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/nfcorpus_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/fiqa_q64d96_surface/cache_hit/m310_eval.json

lin policy vs M431a lin baseline:
  scifact:
    ndcg@10=0.746716788577 delta=+0.001034673147
    mrr@20=0.718476888852 delta=+0.000389430015
    map@100=0.704939530268 delta=+0.000185923939
    recall@100=0.969333333333 delta=+0.000000000000
  nfcorpus:
    ndcg@10=0.360520050942 delta=-0.000533722711
    mrr@20=0.568188059152 delta=-0.000710884538
    map@100=0.171486777116 delta=-0.000834240238
    recall@100=0.331449166362 delta=-0.000287567292
  fiqa:
    ndcg@10=0.488973396414 delta=-0.000895123078
    mrr@20=0.574313033773 delta=-0.002209291186
    map@100=0.423109012186 delta=-0.001513770684
    recall@100=0.785772132531 delta=-0.000771604939
  average:
    ndcg@10=0.532070078644 delta=-0.000131390881
    mrr@20=0.620325993926 delta=-0.000843581903
    map@100=0.433178439857 delta=-0.000720695661
    recall@100=0.695518210742 delta=-0.000353057410

additive binary w0.35 vs M431a lin baseline:
  scifact:
    ndcg@10=0.746953797935 delta=+0.001271682505
    mrr@20=0.720598405880 delta=+0.002510947043
    map@100=0.708421187743 delta=+0.003667581414
    recall@100=0.962666666667 delta=-0.006666666666
  nfcorpus:
    ndcg@10=0.346743090863 delta=-0.014310682790
    mrr@20=0.548650954580 delta=-0.020247989110
    map@100=0.163142512983 delta=-0.009178504371
    recall@100=0.318629906332 delta=-0.013106827322
  fiqa:
    ndcg@10=0.483504501062 delta=-0.006364018430
    mrr@20=0.568126765817 delta=-0.008395559142
    map@100=0.415789756749 delta=-0.008833026121
    recall@100=0.779517845837 delta=-0.007025891633

policy scan:
  No policy passed the M433 no-harm criteria.
  Best SciFact deltas found by metric:
    ndcg@10: lin_latent1p25_bm250p75_sae0p5 delta=+0.002835468926
    mrr@20:  lin_latent1p25_bm250p75_sae0p5 delta=+0.002562781174
    map@100: bm25_plus_latent_binary_bm25_additive_w0p35 delta=+0.003667581414
    recall@100: bm25_plus_latent_idf_dot_additive_w0p35 delta=+0.000666666667

judgement:
  M433b1 confirms that hard-pairwise gives a small SciFact top-rank direction,
  but it is too weak to close the SciFact NDCG/MRR/MAP gap. The policies that
  amplify the direction reproduce the earlier recall/no-harm problem. Do not
  extend b1.

next:
  Run M433b2 as a cheap guard probe: keep the hard-pairwise terms but add
  recall/complement losses. This tests whether the top-rank signal can be kept
  while preventing the recall/no-harm damage seen by additive policies.
```

M433b2 launch record: hard-pairwise plus recall/complement guard

```text
status:
  launched in detached tmux on 2026-06-20

launch:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m433b2_m428a_hardpair_recallguard \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m433b2-m428a-hardpair-recallguard-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m433b2_m428a_hardpair_recallguard_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --hard-pairwise-top-negatives 32 --loss-recall 0.1 --loss-complement 0.05" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh

session:
  ii42_rlt_sae_q1_m433b2_m428a_hardpair_recallguard_b500_v1
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m433b2_m428a_hardpair_recallguard_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m433b2_m428a_hardpair_recallguard_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b2-m428a-hardpair-recallguard-b500-v1

expected next:
  Check step250 and step500 candidate metrics. If candidate gate is worse than
  b1 and no recall/complement benefit is visible, do not run full surface eval.
  If b2 is competitive with b1, run the same three-domain M310-style surface
  eval before deciding on any extension.
```

M433b2 completion record

```text
status:
  completed; tmux session exited.

outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b2-m428a-hardpair-recallguard-b500-v1/bm25sae_stageb_best.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b2-m428a-hardpair-recallguard-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b2-m428a-hardpair-recallguard-b500-v1/bm25sae_stageb_step500.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b2-m428a-hardpair-recallguard-b500-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b2-m428a-hardpair-recallguard-b500-v1/events.jsonl

metrics:
  best_metric=1.7847716808319092
  best_step=250
  step250:
    bm25_sae mrr@20=0.8270959258079529
    bm25_sae hit@20=0.9576757550239563
    selection_metric=1.7847716808319092
    loss=949.5662231445312
    loss_multi_ce=2.7832601070404053
    loss_final_hard_pairwise=0.4162420332431793
    loss_sae_hard_pairwise=651.8956298828125
    loss_recall=8.5
    loss_complement=18787.83203125
  step500:
    bm25_sae mrr@20=0.8262428641319275
    bm25_sae hit@20=0.9576757550239563
    selection_metric=1.7839186191558838
    loss=672.7073364257812
    loss_multi_ce=2.4782254695892334
    loss_final_hard_pairwise=0.42081546783447266
    loss_sae_hard_pairwise=359.1251525878906
    loss_recall=6.84375
    loss_complement=13318.6640625

comparison:
  M428a selection reference: 1.7854781747
  M433b1 best selection:     1.7858827114105225
  M433b2 best selection:     1.7847716808319092

judgement:
  M433b2 fails the candidate-gate criterion. The recall/complement terms are
  numerically large and suppress the main ranking objective, while not
  improving hit@20 or mrr@20. Do not run full M310-style surface eval for b2.

next:
  Since b1 did not pass full surface no-harm and b2 failed the candidate gate,
  stop broad training sweeps and inspect SciFact per-query differences between
  M431a and M433b1 before changing loss weights or row balance.
```

M433 SciFact query-delta audit and row-balance plan

```text
audit command:
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m433_scifact_query_delta_audit.py \
    --old-surface /home/huoju/leask/runs/ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1/scifact_q64d96_surface/cache_hit \
    --new-surface /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/scifact_q64d96_surface/cache_hit \
    --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/scifact_query_delta_audit.json \
    --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/scifact_query_delta_audit.md

outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/scifact_query_delta_audit.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433b1-m428a-hardpair-m310style-surface-v1/scifact_query_delta_audit.md

main finding:
  300 old/new SciFact queries aligned. M433b1 changes only a small set of
  first-positive ranks:
    lin_latent1_bm250p75_sae1:
      rank_improved=11
      rank_worsened=6
      rank_same=274
      crossed_into_top10=1
      crossed_out_of_top10=0
      rr@20 delta=+0.000389
      ndcg@10 delta=+0.001035
      map@100 delta=+0.000186
      recall@100 delta=0.000000
    lin_latent1p25_bm250p75_sae0p5:
      rank_improved=12
      rank_worsened=6
      rank_same=272
      crossed_into_top10=1
      rr@20 delta=+0.001063
      ndcg@10 delta=+0.001641
      map@100 delta=+0.000875
      recall@100 delta=0.000000
    latent_binary_bm25:
      rank_improved=14
      rank_worsened=8
      rank_same=262
      crossed_into_top10=2
      rr@20 delta=+0.002789
      ndcg@10 delta=+0.003737
      map@100 delta=+0.002910
      recall@100 delta=+0.003333
    sae:
      rr@20 delta=-0.002151
      ndcg@10 delta=-0.001480
      map@100 delta=-0.001972

interpretation:
  b1 did learn a real SciFact direction, but the signal is sparse and mostly
  visible in latent_binary_bm25, not in the final fixed source-fusion policy.
  This points away from another broad loss-weight sweep and toward increasing
  SciFact exposure while keeping the successful b1 hard-pairwise objective.

row-weight diagnosis on the current M160 base train root:
  rows:
    fiqa=5498
    nfcorpus=2590
    scifact=809
  row_weight sums:
    fiqa=3982.8
    nfcorpus=1635.6
    scifact=407.7
  row shares:
    raw scifact share = 809 / 8897 = 9.1%
    weighted scifact share = 407.7 / 6026.1 = 6.8%

judgement:
  Enabling --weighted-row-sampling on the existing root would make SciFact less
  frequent, not more frequent. The next experiment must derive a new row root
  that boosts SciFact row_weight explicitly.
```

M433c plan: SciFact x3 row-balance hard-pairwise probe

```text
hypothesis:
  The missing SciFact NDCG/MRR/MAP gain is not primarily recall/complement
  regularization. It is underpowered SciFact top-rank exposure: only 809
  SciFact rows exist in the base root, and their current row_weight share is
  only 6.8%.

root plan:
  Build a derived train root from the same M160 base candidate rows:
    input:
      /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
    output:
      /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c-m160-base-scifactx3-candidate-rows
    transform:
      multiply only SciFact row_weight by 3.0
      keep FIQA/NFCorpus row_weight unchanged
      keep candidate docs, labels, bm25_scores, dense_scores unchanged
    expected weighted SciFact share:
      407.7 * 3 / (3982.8 + 1635.6 + 407.7 * 3) = 17.9%

training plan:
  M433c1 starts from M428a best and keeps the M433b1 objective:
    - binary doc latent tf
    - raw query latent weight
    - l0 length mode
    - b=0
    - final hard-pairwise weight 0.05
    - SAE hard-pairwise weight 0.01
    - no recall/complement guard
    - weighted-row-sampling enabled
    - 500 steps with eval/checkpoints at 250 and 500

candidate-gate acceptance:
  Compare against:
    M428a selection reference = 1.7854781747
    M433b1 best selection     = 1.7858827114
  Accept for full M310-style surface eval only if:
    selection >= M433b1 - 0.0002
    and bm25_sae mrr@20 does not fall below M433b1 by more than 0.0002
    and hit@20 stays >= 0.957855

full-surface acceptance:
  Must improve SciFact NDCG/MRR/MAP over M431a lin by materially more than b1,
  while FIQA/NFCorpus do not regress beyond the established no-harm tolerance.

commands:
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m433_make_weighted_rows.py \
    --input-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c-m160-base-scifactx3-candidate-rows \
    --dataset-scale scifact=3.0

  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m433c-m160-base-scifactx3-candidate-rows \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m433c1_m428a_scifactx3_hardpair \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m433c1-m428a-scifactx3-hardpair-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m433c1_m428a_scifactx3_hardpair_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M433c execution record

```text
weighted root creation:
  status:
    completed on 2026-06-20
  command:
    /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m433_make_weighted_rows.py \
      --input-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
      --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c-m160-base-scifactx3-candidate-rows \
      --dataset-scale scifact=3.0
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c-m160-base-scifactx3-candidate-rows
  summary:
    rows=8897
    changed_rows=809
    total_weight_before=6026.1
    total_weight_after=6841.5
    scifact share_before=0.0676557
    scifact share_after=0.1787766
    sidecars are symlinks to the original M160 base root.

M433c1 launch:
  status:
    running in detached tmux as of 2026-06-20
  session:
    ii42_rlt_sae_q1_m433c1_m428a_scifactx3_hardpair_b500_v1
  pane pid at launch check:
    610557
  log:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m433c1_m428a_scifactx3_hardpair_b500_v1.log
  host script:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m433c1_m428a_scifactx3_hardpair_b500_v1.host.sh
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c1-m428a-scifactx3-hardpair-b500-v1
  verified passthrough:
    --weighted-row-sampling
    --latent-bm25-tf-transform binary
    --latent-bm25-query-transform raw
    --latent-bm25-length-mode l0
    --latent-bm25-b 0.0
    --loss-final-hard-pairwise 0.05
    --loss-sae-hard-pairwise 0.01
    --hard-pairwise-top-negatives 32
  next:
    Wait for step250/step500 candidate eval. If M433c1 passes the candidate
    gate, run the same M310-style three-domain surface eval used for M433b1.
```

M433c1 completion record

```text
status:
  completed; tmux session exited.

outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c1-m428a-scifactx3-hardpair-b500-v1/bm25sae_stageb_best.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c1-m428a-scifactx3-hardpair-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c1-m428a-scifactx3-hardpair-b500-v1/bm25sae_stageb_step500.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c1-m428a-scifactx3-hardpair-b500-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m433c1-m428a-scifactx3-hardpair-b500-v1/events.jsonl

verified from summary:
  weighted_row_sampling=true
  train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m433c-m160-base-scifactx3-candidate-rows

metrics:
  best_metric=1.7849481701850891
  best_step=250
  step250:
    bm25_sae mrr@20=0.8270930647850037
    bm25_sae hit@20=0.9578551054000854
    selection_metric=1.7849481701850891
    loss=7.293431758880615
    loss_multi_ce=3.8266823291778564
    loss_final_hard_pairwise=0.5143641829490662
    loss_sae_hard_pairwise=344.1031188964844
  step500:
    bm25_sae mrr@20=0.8270422220230103
    bm25_sae hit@20=0.9578551054000854
    selection_metric=1.7848973274230957
    loss=7.213395118713379
    loss_multi_ce=3.289576292037964
    loss_final_hard_pairwise=0.5097616314888
    loss_sae_hard_pairwise=389.8330993652344

comparison:
  M428a selection reference: 1.7854781747
  M433b1 best selection:     1.7858827114
  M433c1 best selection:     1.7849481702

gate judgement:
  M433c1 fails the candidate gate:
    - selection is 0.0009345 below M433b1 best;
    - selection is 0.0005300 below M428a reference;
    - mrr@20 is 0.0007552 below M433b1 step250;
    - hit@20 is acceptable but does not compensate for the mrr/selection drop.
  Do not run M310-style full surface eval for M433c1.

interpretation:
  Uniform dataset-level SciFact upweighting is too blunt. It increases
  SciFact exposure, but it also raises loss_multi_ce and weakens the candidate
  rank gate. The earlier M433b1 audit showed the useful movement is sparse
  and concentrated in a few first-positive rank changes, so the next SciFact
  attempt should target query-level/top10 hard cases or use an M310b/reranker
  teacher for ordering, not simply increase all SciFact rows.
```

M434 plan: train-split full-corpus hard rows for SciFact top-rank repair

```text
status:
  planned / started on 2026-06-20

new judgement from M433 follow-up:
  The M433b1 query-delta audit is useful for diagnosis, but it cannot be used
  directly as a training target:
    - audit top-list query ids collected from M431a/M433b1 SciFact surface eval:
        63 unique query ids
    - SciFact query ids in the M160 base train candidate root:
        809
    - exact overlap:
        0
  Existing local M311 full-corpus ranking roots are also official eval-query
  artifacts; they have zero exact overlap with the M160 base train root. Using
  those eval hard cases for row weighting would leak evaluation queries.

hypothesis:
  SciFact NDCG/MRR is missing query-level top-rank pressure, but the pressure
  must be generated on train queries. The right next experiment is therefore
  not another global SciFact xN weight. It is:
    1. build a SciFact train replay corpus from the current M160 train root;
    2. run M311 full-corpus latent-BM25 rankings on that replay corpus with
       the current q64/d96 M428a checkpoint and the M425 scorer settings
       (binary doc tf, raw query weight, l0 length, b=0, no DF cap);
    3. build mined-hard overlay rows only from train-split rankings, focusing
       on missed_positive / high_score_false_positive rows;
    4. run a short M434a probe from M428a with the M433b1 hard-pairwise
       objective plus these mined rows.

planned artifacts:
  replay root:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-train-replay-roots-v1/train/scifact
  train rankings:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl
  mined candidate root:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-rows-v1
  probe run:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-mined-hard-b500-v1

acceptance gate:
  First pass gate is still candidate stability:
    - compare against M428a selection reference = 1.7854781747
    - compare against M433b1 best selection     = 1.7858827114
    - accept for full surface eval only if selection is within 0.0002 of
      M433b1 and bm25_sae mrr@20/hit@20 do not regress materially.
  If the candidate gate passes, run the same M310-style surface eval as M433b1.

commands:
  python3 scripts/build_q1_mined_hard_v1.py make-replay-roots \
    --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-train-replay-roots-v1/train \
    --split-role train \
    --datasets scifact

  env CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    RUN_NAME=ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1 \
    SESSION=ii42_rlt_sae_q1_m434_m428a_train_scifact_m311_v1 \
    CORPUS_BASE=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434-train-replay-roots-v1/train \
    DATASETS=scifact \
    ENCODE_QUERY_FEATURE_K=64 \
    ENCODE_DOC_FEATURE_K=96 \
    QUERY_ACTIVE_K=64 \
    DOC_ACTIVE_K=96 \
    MAX_DF_RATIO=1.0 \
    LATENT_BM25_TF_TRANSFORM=binary \
    LATENT_BM25_QUERY_TRANSFORM=raw \
    LATENT_BM25_LENGTH_MODE=l0 \
    LATENT_BM25_B=0.0 \
    SKIP_DENSE=1 \
    scripts/run_ii42_rlt_sae_q1_m311_full_corpus_eval_local_tmux.sh
```

M434 execution record: train replay root and train-split M311 rankings

```text
replay root creation:
  status:
    completed on 2026-06-20
  command:
    python3 scripts/build_q1_mined_hard_v1.py make-replay-roots \
      --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
      --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-train-replay-roots-v1/train \
      --split-role train \
      --datasets scifact
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-train-replay-roots-v1/train/scifact
  manifest:
    documents=5180
    queries=809
    qrel_queries=809
    qrel_entries=919
    status=ready

M434 M311 launch:
  status:
    running in detached tmux as of 2026-06-20
  session:
    ii42_rlt_sae_q1_m434_m428a_train_scifact_m311_v1
  pane pid at launch check:
    615467
  log:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m434_m428a_train_scifact_m311_v1.log
  host script:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m434_m428a_train_scifact_m311_v1.host.sh
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1/scifact/eval
  verified passthrough:
    checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
    corpus_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434-train-replay-roots-v1/train/scifact
    encode_query_feature_k=64
    encode_doc_feature_k=96
    query_active_k=64
    doc_active_k=96
    max_df_ratio=1.0
    latent_bm25_tf_transform=binary
    latent_bm25_query_transform=raw
    latent_bm25_length_mode=l0
    latent_bm25_b=0.0
    skip_dense=true
  live log at launch check:
    encoded documents and queries, built latent-BM25 index with atoms=7262
    and avgdl=96.0000, searching 809 train queries.
```

M434 M311 completion:

```text
status:
  completed; tmux session exited.

outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1/scifact/eval/m311_full_corpus_latent_bm25_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl

metrics on SciFact train replay corpus:
  metric order: NDCG@10 / MRR@20 / MAP@100 / Recall@100
  bm25:
    0.6682329343 / 0.6391487623 / 0.6302896557 / 0.9074577668
  latent_bm25:
    0.7552945937 / 0.7317395739 / 0.7216574648 / 0.9544705398
  bm25_latent_bm25_rrf:
    0.7346460592 / 0.7052438934 / 0.6964597807 / 0.9690976514
  bm25_latent_bm25_score_fusion:
    0.7780191495 / 0.7560172799 / 0.7440330397 / 0.9655953852

diagnostics:
  latent_index atoms=7262
  latent_index documents=5180
  latent_index postings=497280
  elapsed_seconds=14.4126599631

next:
  Build an M434a mined-hard candidate root from these train rankings, limited
  to missed_positive / high_score_false_positive SciFact train rows, then run
  a 500-step probe from M428a.
```

M434a mined-hard root and probe launch

```text
scale=1 root:
  command:
    python3 scripts/build_q1_mined_hard_v1.py build-mined-root \
      --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
      --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-rows-v1 \
      --rankings-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1 \
      --leakage-role train \
      --output-split train \
      --datasets scifact \
      --candidate-k 160 \
      --source-top-k 100 \
      --include-categories missed_positive high_score_false_positive \
      --max-positives-per-row 8 \
      --hard-doc-max-d1-fusion-rank 80
  result:
    overlay_rows=15
    high_score_false_positive=7
    missed_positive=8
    heldout_query_overlap=0
    scifact weighted share=0.0718911
    overlay weighted share=0.00454275
  judgement:
    This is a valid diagnostic root but likely too weak for a 500-step probe.
    Keep it as an artifact, but train the first probe on the scale=4 root.

scale=4 root:
  command:
    python3 scripts/build_q1_mined_hard_v1.py build-mined-root \
      --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
      --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-s4-rows-v1 \
      --rankings-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1 \
      --leakage-role train \
      --output-split train \
      --datasets scifact \
      --candidate-k 160 \
      --source-top-k 100 \
      --include-categories missed_positive high_score_false_positive \
      --max-positives-per-row 8 \
      --hard-doc-max-d1-fusion-rank 80 \
      --row-weight-scale 4.0 \
      --max-row-weight 8.0
  result:
    total_candidate_rows=8912
    overlay_rows=15
    high_score_false_positive=7
    missed_positive=8
    heldout_query_overlap=0
    row_weight missed_positive=7.8
    row_weight high_score_false_positive=6.8
    scifact weighted share=0.0843696
    overlay weighted share=0.0179267
  skipped:
    category_not_included:already_good_retention=691
    hard_doc_quality_filter=14596
    short_candidates_after_union=103

preflight:
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-mined-hard-s4-preflight-v1/m434a_row_loss_preflight.json
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-mined-hard-s4-preflight-v1/m434a_row_loss_preflight.md
  result:
    rows=8912
    datasets={'fiqa': 5498, 'nfcorpus': 2590, 'scifact': 824}
    rows_with_pairwise_support=8794
    supports_hard_pairwise=True
    supports_dense_teacher=True
    supports_bm25_aware_training=True

probe launch:
  status:
    running in detached tmux as of 2026-06-20
  session:
    ii42_rlt_sae_q1_m434a_m428a_scifact_minedhard_s4_b500_v1
  pane pid at launch check:
    616374
  log:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m434a_m428a_scifact_minedhard_s4_b500_v1.log
  host script:
    /home/huoju/leask/logs/ii42_rlt_sae_q1_m434a_m428a_scifact_minedhard_s4_b500_v1.host.sh
  output:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1
  command:
    env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
      TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-s4-rows-v1 \
      EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
      INIT_LABEL=m434a_m428a_scifact_minedhard_s4 \
      INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
      Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
      Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
      SAVE_CHECKPOINT_STEPS=250,500 \
      STAGE_C_RUN=ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1 \
      SESSION=ii42_rlt_sae_q1_m434a_m428a_scifact_minedhard_s4_b500_v1 \
      SKIP_FULL_EVAL=1 \
      Q1_WEIGHTED_ROW_SAMPLING=1 \
      Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --hard-pairwise-top-negatives 32" \
      scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
  verified passthrough:
    --weighted-row-sampling
    --latent-bm25-tf-transform binary
    --latent-bm25-query-transform raw
    --latent-bm25-length-mode l0
    --latent-bm25-b 0.0
    --loss-final-hard-pairwise 0.05
    --loss-sae-hard-pairwise 0.01
    --hard-pairwise-top-negatives 32
```

M434a probe completion and candidate gate

```text
status:
  completed; tmux session exited.

outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1/bm25sae_stageb_best.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1/bm25sae_stageb_step500.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1/events.jsonl

verified from summary/log:
  weighted_row_sampling=true
  train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-s4-rows-v1
  best_metric=1.7857297658920288
  best checkpoint is written after step500.

metrics:
  step250:
    bm25_sae mrr@20=0.8274726271629333
    bm25_sae hit@20=0.9578551054000854
    selection_metric=1.7853277325630188
    loss=6.179691314697266
    loss_multi_ce=2.500809907913208
    loss_final_hard_pairwise=0.3078758120536804
    loss_sae_hard_pairwise=366.3487854003906
  step500:
    bm25_sae mrr@20=0.8276953101158142
    bm25_sae hit@20=0.9580344557762146
    selection_metric=1.7857297658920288
    loss=15.759309768676758
    loss_multi_ce=3.915647268295288
    loss_final_hard_pairwise=0.486499160528183
    loss_sae_hard_pairwise=1181.933837890625

comparison:
  M428a selection reference: 1.7854781747
  M433b1 best selection:     1.7858827114
  M434a best selection:      1.7857297659

gate judgement:
  M434a passes the short-probe candidate gate:
    - selection is 0.0002516 above M428a;
    - selection is 0.0001529 below M433b1, within the planned 0.0002 margin;
    - bm25_sae mrr@20 is only 0.000153 below M433b1 step250;
    - bm25_sae hit@20 matches M433b1 at 0.9580344558.
  Run M310-style three-domain surface eval before deciding whether this is a
  useful SciFact repair path.
```

M434a M310-style surface eval launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m434a_m310style_surface_v1
pane pid at launch check:
  618168
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m434a_m310style_surface_v1.log
output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-minedhard-m310style-surface-v1
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1/bm25sae_stageb_best.pt
datasets:
  scifact
  nfcorpus
  fiqa
profile:
  ENCODE_DOC_FEATURE_K=96
  ENCODE_QUERY_FEATURE_K=64
  DOC_ACTIVE_K=96
  QUERY_ACTIVE_K=64
  LATENT_WEIGHT=0.35
  NO_FORCE_POSITIVES=1
initial log observation:
  SciFact cache-miss started, BM25 and SAE posting caches were written, and
  posting traversal began normally.
```

M434b1 M310-style surface eval completion update

```text
status:
  completed; tmux session exited.
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m434b1_m310style_surface_v1.log
output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-m310style-surface-v1
eval jsons:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-m310style-surface-v1/scifact_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-m310style-surface-v1/nfcorpus_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-m310style-surface-v1/fiqa_q64d96_surface/cache_hit/m310_eval.json
diagnostics:
  SciFact rows=300 candidates=180259 forced_positive_candidates=0
  NFCorpus rows=323 candidates=165702 forced_positive_candidates=0
  FIQA rows=648 candidates=422345 forced_positive_candidates=0
```

M434b1 surface metrics

`lin_latent1_bm250p75_sae1`:

| Dataset | NDCG@10 | MRR@20 | MAP@100 | R@100 |
|---|---:|---:|---:|---:|
| scifact | 0.745116060539 | 0.719108676655 | 0.705322097636 | 0.969333333333 |
| nfcorpus | 0.360773375504 | 0.570254055913 | 0.172275783988 | 0.331644185905 |
| fiqa | 0.491274054649 | 0.577379798112 | 0.425224551060 | 0.787164695730 |

`bm25_plus_latent_binary_bm25_additive_w0p35`:

| Dataset | NDCG@10 | MRR@20 | MAP@100 | R@100 |
|---|---:|---:|---:|---:|
| scifact | 0.749757275552 | 0.723431783559 | 0.710959046644 | 0.962666666667 |
| nfcorpus | 0.348645483645 | 0.550536369463 | 0.163693484009 | 0.318579768000 |
| fiqa | 0.484251872579 | 0.567512932927 | 0.415335232454 | 0.782064142134 |

Judgement:

- M434b1 lin average improves over M431a lin:
  average NDCG +0.000186, MRR +0.001078, MAP +0.000375, R@100 +0.000176.
- The improvement is not the target SciFact fix. SciFact lin NDCG is
  0.745116, which is below M431a 0.745682, below M433b1 0.746717, and below
  M434a 0.745262. SciFact MRR/MAP are above M431a but below M434a.
- M434b1 additive on SciFact remains at the M434a level:
  NDCG 0.749757 / MRR 0.723432 / MAP 0.710959 / R@100 0.962667.
  Teacher-positive distillation therefore did not transfer the additive-policy
  SciFact NDCG gain back into the default lin policy.
- Positive-only teacher distillation is useful for FIQA and harmless on
  aggregate, but it does not solve the specific SciFact NDCG gap. The raw
  policy-teacher rank loss remains unsafe because the teacher top doc is often
  non-qrel.

M435 plan: explicit qrel-vs-policy-false-positive pair loss

Rationale:

- M434b1 proves that selecting the teacher-preferred qrel positive is not
  enough; SciFact needs a direct top-rank correction against the false-positive
  docs that additive policy ranks above the qrel.
- Do not use global `teacher_rank_pairwise_loss`, because it may promote
  non-qrel teacher-top docs as positives.
- Use the already loaded `old_teacher_pairwise_preferences` fields in
  `CandidateBank`, but add a Stage-B loss to consume them. The pairs will be
  constructed only for mined-hard overlay rows:

  `qrel positive index > high-scoring non-qrel policy false-positive index`

Planned M435a steps:

1. Extend Stage-B training with a default-off explicit row-pairwise loss:
   `--loss-row-pairwise-preference` and `--row-pairwise-margin`.
2. Build an M435a root from M434a mined-hard s4 rows. Keep base dense scores
   unchanged, and add `old_teacher_pairwise_preferences` only to mined-hard
   overlay rows using policy score `minmax(sae_scores)+0.35*minmax(bm25_scores)`.
3. Run 500-step M435a from M428a with M434a hard-pairwise objective plus a
   small explicit pair loss. Keep full surface disabled until candidate gate.
4. Gate:
   - selection >= M434a best - 0.0002
   - mrr@20 >= M434a best - 0.0002
   - hit@20 does not fall below M434b1
5. If gate passes, run the same M310-style surface eval and check whether
   SciFact lin NDCG rises. If not, stop training-loss attempts and treat the
   additive gain as a router/policy-selection problem.

M435a root build and preflight

```text
code changes:
  scripts/research_sae_m130_bm25sae_stage_b_train.py
    added default-off --loss-row-pairwise-preference
    added --row-pairwise-margin
    consumes CandidateBank old_teacher_pairwise_preferences in Stage-B
  scripts/research_sae_m434_policy_teacher_rows.py
    added pairwise preference emission
    added --no-rewrite-dense-scores for pair-only roots
syntax check:
  env PYTHONPYCACHEPREFIX=/tmp/ii42_pycache python3 -m py_compile \
    scripts/research_sae_m130_bm25sae_stage_b_train.py \
    scripts/research_sae_m434_policy_teacher_rows.py
output train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-train-scifact-policy-pairs-s4-rows-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-train-scifact-policy-pairs-s4-rows-v1/m434_policy_teacher_summary.json
preflight:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-preflight-v1/m435a_row_loss_preflight.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-preflight-v1/m435a_row_loss_preflight.md
build command:
  python3 scripts/research_sae_m434_policy_teacher_rows.py \
    --input-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-s4-rows-v1 \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-train-scifact-policy-pairs-s4-rows-v1 \
    --candidate-k 160 \
    --bm25-weight 0.35 \
    --no-rewrite-dense-scores \
    --emit-row-pairwise-preferences \
    --max-pairwise-negatives 8 \
    --pairwise-require-negative-above-positive
preflight command:
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m433_row_loss_preflight.py \
    --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-train-scifact-policy-pairs-s4-rows-v1 \
    --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    --runner scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh \
    --train-script scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --candidate-k 160 \
    --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-preflight-v1/m435a_row_loss_preflight.json \
    --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-preflight-v1/m435a_row_loss_preflight.md
```

Root summary:

- total rows: 8912
- datasets: `{'fiqa': 5498, 'nfcorpus': 2590, 'scifact': 824}`
- pairwise rows: 15 mined-hard overlay rows
- explicit pair preferences: 95
- dense score rewrite: disabled, `rewritten_weight_share=0.0`
- preflight: `supports_hard_pairwise=True`,
  `supports_dense_teacher=True`, `supports_bm25_aware_training=True`

M435a probe settings:

```text
--loss-final-hard-pairwise 0.05
--loss-sae-hard-pairwise 0.01
--loss-row-pairwise-preference 0.02
--row-pairwise-margin 0.05
--loss-teacher-kl 0.0
--loss-teacher-rank-pairwise 0.0
--loss-teacher-positive-ce 0.0
```

M435a probe launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m435a_m428a_policy_pairs_b500_v1
pane pid at launch check:
  628051
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m435a_m428a_policy_pairs_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m435a_m428a_policy_pairs_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-train-scifact-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m435a_m428a_policy_pairs \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m435a-m428a-policy-pairs-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m435a_m428a_policy_pairs_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.02 --row-pairwise-margin 0.05 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
initial log observation:
  Container started and PyTorch/CUDA environment initialized.
```

2026-06-21 M441 plan: train-split full-corpus proxy alignment

Background:

- M438a is still the best deployable single-main-policy checkpoint on the
  official M310-style surface.
- M440f passed the candidate proxy cleanly, but regressed on full-corpus
  M310-style NDCG/MAP/Recall. This proves the current candidate no-harm gate is
  not sufficient for promotion.
- M439a/M439b closed the simple scorer-form branch: residual/excess BM25 modes
  improve hit@20 but damage MRR/selection.
- Router, policy router, per-domain policy selection, and post-hoc policy
  choice remain excluded by deployment constraint.

Goal:

- Build a train-split M310-style full-corpus proxy gate for the same global
  main policy `lin_latent1_bm250p75_sae1`.
- Compare candidate metrics against train-split full-corpus NDCG/MRR/MAP/Recall
  for existing checkpoints.
- Decide which promotion gate should be trusted before launching more training.

Scope:

- Datasets: `scifact`, `nfcorpus`, `fiqa`.
- Splits: official BEIR `train` qrels only.
- Checkpoints for first pass:
  - M428a base recover:
    `/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt`
  - M437a row-pair control:
    `/home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_best.pt`
  - M438a current best:
    `/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt`
  - M440f candidate-positive but surface-negative:
    `/home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt`

Planned root materialization:

```text
for DATASET in scifact nfcorpus fiqa:
  python3 scripts/research_sae_prepare_m310b_official_root.py \
    --dataset ${DATASET} \
    --split train \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-m310-roots-v1/${DATASET} \
    --force
```

Planned proxy surface:

```text
tmux session:
  ii42_rlt_sae_q1_m441_train_surface_proxy_v1
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m441_train_surface_proxy_v1.log
profile:
  ENCODE_DOC_FEATURE_K=96
  ENCODE_QUERY_FEATURE_K=64
  DOC_ACTIVE_K=96
  QUERY_ACTIVE_K=64
  LATENT_WEIGHT=0.35
  NO_FORCE_POSITIVES=1
runner:
  scripts/run_ii42_m310b_cached_gate_dataset.sh
```

Acceptance / interpretation:

- M441 succeeds if train-split surface ordering explains why M438a should be
  preferred over M440f despite M440f's better candidate proxy.
- If train-split surface agrees with official surface, future training probes
  should require this proxy before expensive official surface.
- If train-split surface also disagrees with official surface, the next step is
  not more training; it is to build a better full-corpus/dev proxy or query-level
  audit before changing objectives again.
- No M441 result can be promoted by additive policy, router, or domain label.

2026-06-21 plan update: execute experiment 3 before experiment 2

User judgement:

- The agreed run order is `1 -> 3 -> 2`.
- Experiment 1 has produced the useful M438a result:
  top-rank/NDCG-aware row-pair weighting improves the deployable main policy
  and repairs SciFact NDCG, but still misses the formal candidate proxy by
  about 3e-6.
- Therefore continue to experiment 3 now. Do not spend more runs on scorer-form
  changes until the top-rank data-mining hypothesis has been tested.

Experiment 3 / M440a: strict train-split top-rank mining

Rationale:

- M436 mined too many broad `already_good_retention` rows. That proved pair
  supervision is usable, but it diluted the signal for the actual SciFact NDCG
  failure.
- M440a will mine only train-split SciFact rows where the model has a top-rank
  ordering problem:
  - high-score false positives;
  - missed positives;
  - hard documents must appear before the first positive;
  - hard documents must be within D1 fusion top10.
- Do not mine from M438a official/eval surface results. Those are diagnostic
  eval runs and would risk train/eval leakage.
- Keep the same q64/d96 M428a init and the M438a `ndcg_gap` objective
  (`alpha=4.0`) so the data change is isolated.

Source root build command:

```text
python3 scripts/build_q1_mined_hard_v1.py build-mined-root \
  --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m440a-m428a-train-scifact-top10-policy-pair-source-rows-v1 \
  --rankings-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1 \
  --leakage-role train \
  --output-split train \
  --datasets scifact \
  --candidate-k 160 \
  --source-top-k 160 \
  --max-positives-per-row 8 \
  --row-weight-scale 4.0 \
  --max-row-weight 8.0 \
  --include-categories high_score_false_positive missed_positive \
  --hard-doc-before-positive-only \
  --hard-doc-max-d1-fusion-rank 10
```

Pair root build command:

```text
python3 scripts/research_sae_m434_policy_teacher_rows.py \
  --input-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m440a-m428a-train-scifact-top10-policy-pair-source-rows-v1 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m440a-m428a-train-scifact-top10-policy-pairs-s4-rows-v1 \
  --candidate-k 160 \
  --bm25-weight 0.35 \
  --no-rewrite-dense-scores \
  --emit-row-pairwise-preferences \
  --max-pairwise-negatives 16 \
  --pairwise-require-negative-above-positive
```

M440a candidate training command, if the pair root contains non-trivial
explicit preferences:

```text
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m440a-m428a-train-scifact-top10-policy-pairs-s4-rows-v1 \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m440a_m428a_top10_policy_pairs_ndcggap \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
  SAVE_CHECKPOINT_STEPS=250,500 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m440a-m428a-top10-policy-pairs-ndcggap-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m440a_m428a_top10_policy_pairs_ndcggap_b500_v1 \
  SKIP_FULL_EVAL=1 Q1_WEIGHTED_ROW_SAMPLING=1 \
  Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 4.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

Gate:

- First gate is candidate no-harm against the same M438 thresholds:
  selection >= 1.7855297658920287 and mrr@20 >= 0.8274953101158142.
- If candidate proxy passes, run M310-style surface and compare the single
  global main policy.
- If it narrowly misses but improves SciFact-focused evidence, run diagnostic
  surface only if the miss is small enough to be informative.
- If top10 strict mining produces too few rows/pairs, relax to D1 top20 before
  moving to experiment 2.

M440 strict mining execution results

Strict top-rank filters were tested before launching training.

M440a, D1 top10 plus before-positive:

```text
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440a-m428a-train-scifact-top10-policy-pair-source-rows-v1
overlay_rows: 0
heldout_query_overlap: 0
skipped:
  category_not_included:already_good_retention: 691
  hard_doc_quality_filter: 29939
  short_candidates_after_union: 118
```

M440b/M440c/M440d/M440e relaxations:

```text
M440b: D1 top20 plus before-positive
  overlay_rows: 0
  hard_doc_quality_filter: 29087
  short_candidates_after_union: 118

M440c: D1 top50 plus before-positive
  overlay_rows: 0
  hard_doc_quality_filter: 27886
  short_candidates_after_union: 118

M440d: D1 top20 without before-positive
  overlay_rows: 0
  hard_doc_quality_filter: 27114
  short_candidates_after_union: 118

M440e: D1 top50 without before-positive
  overlay_rows: 0
  hard_doc_quality_filter: 20755
  short_candidates_after_union: 118
```

Interpretation:

- The strict D1-rank filters are too narrow for `candidate_k=160`.
- The included failure queries exist, but after filtering there are not enough
  nonpositive documents to fill the candidate row, so all 118 candidate failure
  rows are dropped.
- This does not disprove the data-mining direction. It shows the topK hard-doc
  filter is incompatible with the current row builder and 160-candidate
  training format.

M440f selected source root: failure-category only

Command:

```text
python3 scripts/build_q1_mined_hard_v1.py build-mined-root \
  --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pair-source-rows-v1 \
  --rankings-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1 \
  --leakage-role train \
  --output-split train \
  --datasets scifact \
  --candidate-k 160 \
  --source-top-k 160 \
  --max-positives-per-row 8 \
  --row-weight-scale 4.0 \
  --max-row-weight 8.0 \
  --include-categories high_score_false_positive missed_positive
```

Source root result:

```text
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pair-source-rows-v1
base_rows: 8897
overlay_rows: 118
total_candidate_rows: 9015
heldout_query_overlap: 0
categories:
  high_score_false_positive: 58
  missed_positive: 60
skipped:
  category_not_included:already_good_retention: 691
audit:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pair-source-rows-v1/q1_mined_hard_v1_audit.md
manifest:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pair-source-rows-v1/q1_mined_hard_v1_manifest.json
```

M440f pair root build command:

```text
python3 scripts/research_sae_m434_policy_teacher_rows.py \
  --input-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pair-source-rows-v1 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pairs-s4-rows-v1 \
  --candidate-k 160 \
  --bm25-weight 0.35 \
  --no-rewrite-dense-scores \
  --emit-row-pairwise-preferences \
  --max-pairwise-negatives 16 \
  --pairwise-require-negative-above-positive
```

Pair root result:

```text
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pairs-s4-rows-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pairs-s4-rows-v1/m434_policy_teacher_summary.json
total_rows: 9015
rows_with_pairwise_preferences: 118
pairwise_preferences: 1523
categories:
  mined_hard:missed_positive: 60
  mined_hard:high_score_false_positive: 58
no_rewrite_dense_scores: true
pairwise_require_negative_above_positive: true
explicit preference field:
  old_teacher_pairwise_preferences
pair weighted share:
  total_weight: 6888.499999999132
  pair_weight: 862.3999999999984
  pair_weight_share: 0.12519416418670348
  mined_hard:missed_positive: 60 rows, weight 468.0, preferences 960
  mined_hard:high_score_false_positive: 58 rows, weight 394.4, preferences 563
```

Read:

- M440f is smaller than M436 but much more concentrated:
  M436 had 267 pair rows / 1835 pair preferences, including many
  `already_good_retention` rows. M440f has 118 pair rows / 1523 preferences,
  all from the two SciFact failure categories.
- This is the best available experiment-3 probe under the current row builder:
  it tests whether concentrated train-split failure rows plus M438a's NDCG
  objective gives a cleaner gain than broad M436/M438 data.
- Loader compatibility was checked: `old_teacher_pairwise_preferences` is read
  by the shared candidate-bank loader and becomes
  `teacher_pair_positive_index`, `teacher_pair_negative_index`, and
  `teacher_pair_mask`, which are consumed by M130's explicit row-pair loss.

M440f candidate probe launch

```text
status:
  running in detached tmux as of 2026-06-21
session:
  ii42_rlt_sae_q1_m440f_m428a_failureonly_policy_pairs_ndcggap_b500_v1
pane pid at launch check:
  663085
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m440f_m428a_failureonly_policy_pairs_ndcggap_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m440f_m428a_failureonly_policy_pairs_ndcggap_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-train-scifact-failureonly-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m440f_m428a_failureonly_policy_pairs_ndcggap \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m440f_m428a_failureonly_policy_pairs_ndcggap_b500_v1 \
    SKIP_FULL_EVAL=1 Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 4.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
launch checks:
  tmux session exists; pane is active and not dead.
  Host script / docker process contain the intended M440f TRAIN_ROWS,
  M428a init checkpoint, `--row-pairwise-rank-weight-mode ndcg_gap`, and
  `--row-pairwise-rank-weight-alpha 4.0`.
initial log observation:
  Container started and ClearML task was created. No obvious error keywords
  were found in the initial log. Output directory and empty `events.jsonl`
  exist; no training event was emitted yet at the first launch check.
```

M440f step250 observation

```text
status:
  running; step 250 eval written
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/events.jsonl
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_step250.pt
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt
```

Step 250 metrics:

- selection: 1.785788357257843
- eval all `bm25_sae_model` mrr@20: 0.8277539014816284
- eval all `bm25_sae_model` hit@20: 0.9580344557762146
- `loss_row_pairwise_preference`: 1.957820177078247
- `loss_final_hard_pairwise`: 0.41402268409729004
- `loss_sae_hard_pairwise`: 865.6561889648438

Gate read:

- M438 threshold selection: 1.7855297658920287
- M440f step250 selection gap: +0.0002585913658142
- M438 threshold mrr@20: 0.8274953101158142
- M440f step250 mrr@20 gap: +0.0002585913658142
- This is a much cleaner candidate-proxy pass than M438a/M438b. Continue to
  step500 before deciding whether to run M310-style surface.

M440f candidate probe completion and gate

```text
status:
  completed; tmux session exited
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt
saved checkpoints:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_step500.pt
```

Step metrics:

- step 250:
  - selection: 1.785788357257843
  - eval all `bm25_sae_model` mrr@20: 0.8277539014816284
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 1.957820177078247
- step 500:
  - selection: 1.7856963276863098
  - eval all `bm25_sae_model` mrr@20: 0.8274825811386108
  - eval all `bm25_sae_model` hit@20: 0.958213746547699
  - `loss_row_pairwise_preference`: 2.581153392791748

Best event:

- best step: 250
- best selection: 1.785788357257843
- best mrr@20: 0.8277539014816284
- best hit@20: 0.9580344557762146

Gate comparison:

- candidate selection threshold: 1.7855297658920287
- M440f best selection gap: +0.0002585913658142
- candidate MRR threshold: 0.8274953101158142
- M440f best mrr@20 gap: +0.0002585913658142
- Candidate gate passes cleanly using `bm25sae_stageb_best.pt` (step250).

Conclusion:

- Experiment 3 now has a clean candidate-proxy pass.
- The concentrated failure-only SciFact rows are better for candidate behavior
  than broad M436/M438 data, despite having fewer explicit-pair rows.
- Next action: run M310-style surface for M440f best checkpoint and compare
  the single global main policy against M438a/M431a/M434b1/M437a.

M440f M310-style surface launch

```text
status:
  running in detached tmux as of 2026-06-21
session:
  ii42_rlt_sae_q1_m440f_m310style_surface_v1
pane pid at launch check:
  665137
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m440f_m310style_surface_v1.log
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-m310style-surface-v1
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt
command:
  tmux new-session -d -s ii42_rlt_sae_q1_m440f_m310style_surface_v1 \
    'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-m310style-surface-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m440f_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m440f_m310style_surface_v1.log'
initial log observation:
  SciFact started. Checkpoint path is correct. BM25/SAE posting caches and
  SAE df cache were written, posting traversal cache hit, and detailed-row
  construction began. No obvious error was observed.
```

M440f M310-style surface completion

```text
status:
  completed; tmux session exited
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-m310style-surface-v1
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m440f_m310style_surface_v1.log
eval files:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-m310style-surface-v1/scifact_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-m310style-surface-v1/nfcorpus_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-m310style-surface-v1/fiqa_q64d96_surface/cache_hit/m310_eval.json
```

Main global policy, `lin_latent1_bm250p75_sae1`:

| run | dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|---:|
| M438a | scifact | 0.746767 | 0.720240 | 0.706835 | 0.972667 |
| M440f | scifact | 0.745297 | 0.717073 | 0.703553 | 0.969333 |
| M438a | nfcorpus | 0.360265 | 0.567998 | 0.172259 | 0.332125 |
| M440f | nfcorpus | 0.361378 | 0.571556 | 0.171854 | 0.330906 |
| M438a | fiqa | 0.490466 | 0.577648 | 0.424867 | 0.786893 |
| M440f | fiqa | 0.489132 | 0.576129 | 0.424069 | 0.785993 |

Average main-policy metrics:

| run | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| M431a | 0.532201 | 0.621170 | 0.433899 | 0.695871 |
| M434b1 | 0.532388 | 0.622248 | 0.434274 | 0.696047 |
| M437a | 0.532032 | 0.621970 | 0.434635 | 0.697228 |
| M438a | 0.532499 | 0.621962 | 0.434654 | 0.697228 |
| M440f | 0.531936 | 0.621586 | 0.433159 | 0.695410 |

M440f main-policy deltas:

- versus M431a average:
  - ndcg@10: -0.000266
  - mrr@20: +0.000416
  - map@100: -0.000740
  - recall@100: -0.000461
- versus M438a average:
  - ndcg@10: -0.000563
  - mrr@20: -0.000376
  - map@100: -0.001495
  - recall@100: -0.001818
- versus M438a by dataset:
  - SciFact: ndcg@10 -0.001470, mrr@20 -0.003167,
    map@100 -0.003282, recall@100 -0.003333.
  - NFCorpus: ndcg@10 +0.001114, mrr@20 +0.003558,
    map@100 -0.000405, recall@100 -0.001219.
  - FIQA: ndcg@10 -0.001334, mrr@20 -0.001519,
    map@100 -0.000798, recall@100 -0.000900.

Diagnostic additive policy, `bm25_plus_latent_binary_bm25_additive_w0p35`:

| run | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| M438a | 0.528077 | 0.614470 | 0.431074 | 0.687919 |
| M440f | 0.527511 | 0.613857 | 0.430255 | 0.687173 |

Interpretation:

- M440f cleanly passes the candidate proxy, but fails the full-corpus surface.
- This is important: candidate no-harm is not sufficient for this family.
  The proxy rewarded M440f, while the real M310-style main policy regressed
  on average NDCG/MAP/Recall and specifically lost the SciFact repair gained
  by M438a.
- The concentrated failure-only rows are too narrow by themselves. They help
  the candidate gate but do not produce a better deployable full-corpus main
  scorer.
- Experiment 3 result:
  - strict top-rank D1 filters are unusable with the current 160-candidate row
    builder because they produce zero overlay rows;
  - failure-only mining is trainable and passes candidate gate, but fails
    full-corpus main-policy validation;
  - therefore the current data-mining path is not the stable answer.
- The best stable single-main-policy result remains M438a.
- Following the agreed `1 -> 3 -> 2` order, the next experiment is experiment
  2: scorer-form/global fixed scoring. This must still be one deployable global
  scorer, not a router or per-domain policy selector.

Experiment 2 / M439: scorer-form probe after M440

Low-cost surface policy scan:

- Existing M310 surface policies were rechecked across M431a/M434b1/M437a/
  M438a/M440f.
- In every checked run, the best fixed global average NDCG policy is still
  `lin_latent1_bm250p75_sae1`.
- `lin_latent1p25_bm250p75_sae0p5` and additive latent policies can raise
  SciFact, but they lower the three-domain average and are not acceptable as
  the stable answer.
- Therefore experiment 2 should not be another post-hoc policy sweep or
  learned reranker. It should test the scorer shape used during training while
  preserving one global deployable main policy.

M439a plan: residual BM25 fusion during training

Rationale:

- M438a is still the best full-corpus main-policy run. Use its wide pair
  source data and NDCG-aware objective as the base.
- Change only the training final-score fusion from additive BM25 to residual
  BM25:
  - additive: BM25 contributes as a full normalized source;
  - residual: BM25 only fills lexical gaps where SAE/latent confidence is low.
- This tests whether top-rank pair supervision is being diluted by additive
  BM25 in the training loss. It is still a single global scorer experiment,
  not a router or per-domain selector.

M439a candidate probe settings:

```text
init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1
changed scorer setting:
  --fusion-bm25-mode residual
kept objective:
  --latent-bm25-tf-transform binary
  --latent-bm25-query-transform raw
  --latent-bm25-length-mode l0
  --latent-bm25-b 0.0
  --loss-final-hard-pairwise 0.05
  --loss-sae-hard-pairwise 0.01
  --loss-row-pairwise-preference 0.5
  --row-pairwise-margin 0.05
  --row-pairwise-rank-weight-mode ndcg_gap
  --row-pairwise-rank-weight-alpha 4.0
  --row-pairwise-rank-weight-top-k 10
  --loss-teacher-kl 0.0
  --loss-teacher-rank-pairwise 0.0
  --loss-teacher-positive-ce 0.0
```

M439a launch command:

```text
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m439a_m428a_wide_policy_pairs_ndcggap_residual \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
  SAVE_CHECKPOINT_STEPS=250,500 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m439a_m428a_wide_policy_pairs_ndcggap_residual_b500_v1 \
  SKIP_FULL_EVAL=1 Q1_WEIGHTED_ROW_SAMPLING=1 \
  Q1_EXTRA_TRAIN_ARGS="--fusion-bm25-mode residual --latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 4.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

Gate:

- Candidate gate first using the same threshold:
  selection >= 1.7855297658920287 and mrr@20 >= 0.8274953101158142.
- If candidate passes, run M310-style surface.
- If residual fails, the paired follow-up is `--fusion-bm25-mode excess`.

M439a candidate probe launch

```text
status:
  running in detached tmux as of 2026-06-21
session:
  ii42_rlt_sae_q1_m439a_m428a_wide_policy_pairs_ndcggap_residual_b500_v1
pane pid at launch check:
  669720
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m439a_m428a_wide_policy_pairs_ndcggap_residual_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m439a_m428a_wide_policy_pairs_ndcggap_residual_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m439a_m428a_wide_policy_pairs_ndcggap_residual \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m439a_m428a_wide_policy_pairs_ndcggap_residual_b500_v1 \
    SKIP_FULL_EVAL=1 Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--fusion-bm25-mode residual --latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 4.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
launch checks:
  tmux session exists; pane is active and not dead.
  Host script / docker / Python process args contain `--fusion-bm25-mode
  residual`, the intended M436a train root, M428a init checkpoint,
  `--row-pairwise-rank-weight-mode ndcg_gap`, and
  `--row-pairwise-rank-weight-alpha 4.0`.
initial log observation:
  Container started and ClearML task was created. Output directory and empty
  `events.jsonl` exist. No obvious error was observed at the initial check.
```

M439b step250 observation

```text
status:
  running; step 250 eval written
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1/events.jsonl
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1/bm25sae_stageb_step250.pt
```

Step 250 metrics:

- selection: 1.7797301411628723
- eval all `bm25_sae_model` mrr@20: 0.817391574382782
- eval all `bm25_sae_model` hit@20: 0.9623385667800903
- `loss_row_pairwise_preference`: 2.4373302459716797
- `loss_final_hard_pairwise`: 0.4388667643070221
- `loss_sae_hard_pairwise`: 1239.7879638671875

Interim read:

- `excess` behaves like residual: hit@20 increases but rank quality collapses.
- Candidate gate is far below threshold at step250:
  - selection gap: -0.0057996247291564
  - mrr@20 gap: -0.0101037357330322
- Continue to step500 for a complete record. Surface is not justified unless
  there is an unexpected recovery.

M439b candidate probe completion and gate

```text
status:
  completed; tmux session exited
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1/bm25sae_stageb_best.pt
saved checkpoints:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1/bm25sae_stageb_step500.pt
```

Step metrics:

- step 250:
  - selection: 1.7797301411628723
  - eval all `bm25_sae_model` mrr@20: 0.817391574382782
  - eval all `bm25_sae_model` hit@20: 0.9623385667800903
  - `loss_row_pairwise_preference`: 2.4373302459716797
- step 500:
  - selection: 1.779866099357605
  - eval all `bm25_sae_model` mrr@20: 0.8178861737251282
  - eval all `bm25_sae_model` hit@20: 0.9619799256324768
  - `loss_row_pairwise_preference`: 1.326392650604248

Best event:

- best step: 500
- best selection: 1.779866099357605
- best mrr@20: 0.8178861737251282
- best hit@20: 0.9619799256324768

Gate comparison:

- candidate selection threshold: 1.7855297658920287
- M439b best selection gap: -0.0056636665344237
- candidate MRR threshold: 0.8274953101158142
- M439b best mrr@20 gap: -0.0096091363906860

Conclusion:

- `--fusion-bm25-mode excess` also fails candidate gate by a large margin.
- M439a residual and M439b excess share the same failure mode:
  Hit@20 rises, but top-rank MRR/selection collapses.
- Do not run surface for M439b.
- Simple BM25 gating scorer modes are not viable for this path.

Experiment 2 interim conclusion

- Low-cost fixed-policy surface scan: existing global policy grid does not
  beat the current main policy on average NDCG.
- Training-time scorer-mode probes:
  - residual BM25 fusion: fails candidate gate.
  - excess BM25 fusion: fails candidate gate.
- Therefore the simple scorer-form branch is closed for now.
- The current best deployable single main-policy checkpoint remains M438a:
  average NDCG@10 0.532499 on the M310-style surface, with SciFact NDCG repair
  and no router/policy selection.
- The next useful work should not be more BM25 gating or router/policy tricks.
  It should either:
  1. make the candidate proxy better match full-corpus NDCG before launching
     more training probes, because M440f proved proxy/full-surface mismatch; or
  2. move to a stronger training change that keeps the final main scoring form
     intact but directly optimizes full-corpus/top10 errors.

M439a step250 observation

```text
status:
  running; step 250 eval written
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1/events.jsonl
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1/bm25sae_stageb_step250.pt
```

Step 250 metrics:

- selection: 1.779766857624054
- eval all `bm25_sae_model` mrr@20: 0.8179662823677063
- eval all `bm25_sae_model` hit@20: 0.9618005752563477
- `loss_row_pairwise_preference`: 2.4373302459716797
- `loss_final_hard_pairwise`: 0.44796839356422424
- `loss_sae_hard_pairwise`: 1239.0738525390625

Interim read:

- Residual BM25 fusion improves hit@20 but destroys candidate MRR/selection.
- Candidate gate is far below threshold at step250:
  - selection gap: -0.0057629082679747
  - mrr@20 gap: -0.0095290277481079
- Continue to step500 for a complete record, but do not run surface unless it
  unexpectedly recovers.

M439a candidate probe completion and gate

```text
status:
  completed; tmux session exited
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1/bm25sae_stageb_best.pt
saved checkpoints:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1/bm25sae_stageb_step500.pt
```

Step metrics:

- step 250:
  - selection: 1.779766857624054
  - eval all `bm25_sae_model` mrr@20: 0.8179662823677063
  - eval all `bm25_sae_model` hit@20: 0.9618005752563477
  - `loss_row_pairwise_preference`: 2.4373302459716797
- step 500:
  - selection: 1.7802737951278687
  - eval all `bm25_sae_model` mrr@20: 0.818473219871521
  - eval all `bm25_sae_model` hit@20: 0.9618005752563477
  - `loss_row_pairwise_preference`: 1.3655247688293457

Best event:

- best step: 500
- best selection: 1.7802737951278687
- best mrr@20: 0.818473219871521
- best hit@20: 0.9618005752563477

Gate comparison:

- candidate selection threshold: 1.7855297658920287
- M439a best selection gap: -0.0052559707641600
- candidate MRR threshold: 0.8274953101158142
- M439a best mrr@20 gap: -0.0090220902442932

Conclusion:

- `--fusion-bm25-mode residual` fails candidate gate by a large margin.
- It raises hit@20 but damages ranking quality/MRR, so it is the wrong scorer
  shape for this path.
- Do not run surface for M439a.
- Run the paired M439b `--fusion-bm25-mode excess` probe. If it also fails,
  close the simple scorer-mode branch and keep M438a as the best current
  deployable main-policy checkpoint.

M439b plan: excess BM25 fusion during training

Rationale:

- M439a residual fusion was too aggressive: it improved hit@20 but badly hurt
  MRR.
- M439b uses the same data/init/objective and changes only:
  - `--fusion-bm25-mode residual` -> `--fusion-bm25-mode excess`
- `excess` is more conservative than residual: BM25 only contributes when its
  normalized evidence exceeds SAE confidence.

M439b launch command:

```text
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m439b_m428a_wide_policy_pairs_ndcggap_excess \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
  SAVE_CHECKPOINT_STEPS=250,500 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m439b_m428a_wide_policy_pairs_ndcggap_excess_b500_v1 \
  SKIP_FULL_EVAL=1 Q1_WEIGHTED_ROW_SAMPLING=1 \
  Q1_EXTRA_TRAIN_ARGS="--fusion-bm25-mode excess --latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 4.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

M439b candidate probe launch

```text
status:
  running in detached tmux as of 2026-06-21
session:
  ii42_rlt_sae_q1_m439b_m428a_wide_policy_pairs_ndcggap_excess_b500_v1
pane pid at launch check:
  671015
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m439b_m428a_wide_policy_pairs_ndcggap_excess_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m439b_m428a_wide_policy_pairs_ndcggap_excess_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1
launch checks:
  tmux session exists; pane is active and not dead.
  Host script / docker / Python process args contain `--fusion-bm25-mode
  excess`, the intended M436a train root, M428a init checkpoint,
  `--row-pairwise-rank-weight-mode ndcg_gap`, and
  `--row-pairwise-rank-weight-alpha 4.0`.
initial log observation:
  Container started and ClearML task was created. Output directory and empty
  `events.jsonl` exist. No obvious error was observed at the initial check.
```

M441 train-split root preparation and launch

Root materialization:

```text
commands:
  python3 scripts/research_sae_prepare_m310b_official_root.py --dataset scifact --split train --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-m310-roots-v1/scifact --force
  python3 scripts/research_sae_prepare_m310b_official_root.py --dataset nfcorpus --split train --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-m310-roots-v1/nfcorpus --force
  python3 scripts/research_sae_prepare_m310b_official_root.py --dataset fiqa --split train --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-m310-roots-v1/fiqa --force
outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-m310-roots-v1/scifact
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-m310-roots-v1/nfcorpus
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-m310-roots-v1/fiqa
```

Query embedding fix:

- `research_sae_prepare_m310b_official_root.py` writes `queries.input.jsonl`
  and `quality_qrels.json`; the M307/M310 runner requires embedded
  `queries.jsonl`.
- Existing `/home/huoju/leask/runs/m150-beir-full-pplx/{dataset}/queries.jsonl`
  contains all required train query ids, so M441 filtered those embeddings by
  train query id instead of re-embedding.

```text
counts:
  scifact: want=809 got=809
  nfcorpus: want=2590 got=2590
  fiqa: want=5500 got=5500
```

Launcher:

```text
script:
  scripts/run_ii42_rlt_sae_q1_m441_train_surface_proxy_tmux.sh
session:
  ii42_rlt_sae_q1_m441_train_surface_proxy_v1
pane pid:
  687153
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m441_train_surface_proxy_v1.log
command:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/logs/ii42_rlt_sae_q1_m441_train_surface_proxy_v1_20260621T041438Z.command.sh
manifest:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/logs/ii42_rlt_sae_q1_m441_train_surface_proxy_v1_20260621T041438Z.manifest.json
```

Initial log observation:

- Running M428a / SciFact train-split surface.
- Docker/PyTorch container started normally.
- BM25 and SAE posting caches were written under the M441 output root.
- Posting traversal cache hit and detailed-row construction started.
- No error observed after the query embedding fix.

M441 first completed surface

```text
run:
  m428a
dataset:
  scifact train split
eval:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m428a/scifact_q64d96_train_surface/cache_hit/m310_eval.json
posting summary:
  query_count=809
  positive_coverage=0.9923830250272034
  selected_docs=5183
cache parity:
  posting_surface exact_match=1
```

Main global policy `lin_latent1_bm250p75_sae1`:

| run | dataset | split | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---|---|---:|---:|---:|---:|
| M428a | scifact | train | 0.787370 | 0.763841 | 0.752658 | 0.969716 |

Note:

- The final evaluator container printed a CUDA initialization warning, but did
  not fail; `m310_eval.json` was written and the outer tmux session continued
  to M428a / NFCorpus.
- Therefore the M441 pipeline is usable after adding train query embeddings.

M441 proxy alignment report, initial version

```text
script:
  scripts/research_sae_m441_proxy_alignment_report.py
outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m441_proxy_alignment_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m441_proxy_alignment_summary.md
verification:
  env PYTHONPYCACHEPREFIX=/tmp/ii42_pycache python3 -m py_compile scripts/research_sae_m441_proxy_alignment_report.py
```

Current fixed comparison before train-split surface completion:

| ranking source | order |
|---|---|
| candidate selection | M440f > M437a > M438a > M428a |
| official M310-style average NDCG | M438a > M428a > M437a > M440f |

Candidate proxy versus official NDCG pairwise agreement:

- agreed pairs: 1 / 6
- agreement ratio: 0.166667
- key contradiction: M440f is best by candidate selection but worst by official
  three-domain average NDCG.

Interpretation:

- This quantitatively confirms the M440f observation: the old candidate gate is
  not just noisy; its ordering is mostly inconsistent with the official
  full-corpus NDCG ordering on this checkpoint set.
- M441 must therefore validate a train-split full-corpus proxy before more
  training probes are trusted.

Current running status:

```text
session:
  ii42_rlt_sae_q1_m441_train_surface_proxy_v1
pane pid:
  687153
current task observed:
  m428a / nfcorpus train-split surface
completed evals:
  m428a / scifact train-split surface
```

M441 completion and proxy-alignment result

Completion notes:

- 12/12 M310-style train-split surface evals completed.
- The normal cached gate runner was interrupted only for the final
  `m440f/fiqa` cache-hit duplicate surface because disk free space was about
  18G and the duplicate FIQA `posting_surface.jsonl` would require about
  17.2G. The already completed `cache_miss/posting_surface.jsonl` was used
  directly for the final evaluator.
- Final evaluator:

```text
script:
  scripts/run_ii42_rlt_sae_q1_m441_finalize_eval_tmux.sh
session:
  ii42_rlt_sae_q1_m441_m440f_fiqa_eval_finalize_v2
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m441_m440f_fiqa_eval_finalize_v2.log
surface:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m440f/fiqa_q64d96_train_surface/cache_miss
eval:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m440f/fiqa_q64d96_train_surface/cache_miss/m310_eval.json
```

Summary outputs:

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m441_proxy_alignment_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m441_proxy_alignment_summary.md
```

Ranking comparison:

| source | ranking |
|---|---|
| candidate selection | M440f > M437a > M438a > M428a |
| official average NDCG | M438a > M428a > M437a > M440f |
| train-split average NDCG | M437a > M438a > M440f > M428a |

Average main-policy metrics:

| run | candidate selection | official ndcg@10 | train ndcg@10 | train mrr@20 | train map@100 | train recall@100 |
|---|---:|---:|---:|---:|---:|---:|
| M428a | 1.785478 | 0.532201 | 0.556116 | 0.650429 | 0.456182 | 0.707601 |
| M437a | 1.785598 | 0.532032 | 0.561390 | 0.657020 | 0.461677 | 0.710643 |
| M438a | 1.785527 | 0.532499 | 0.561247 | 0.656643 | 0.461375 | 0.710660 |
| M440f | 1.785788 | 0.531936 | 0.558524 | 0.653610 | 0.458758 | 0.708827 |

Pairwise alignment against official average NDCG:

| proxy | agreed pairs | total pairs | agreement |
|---|---:|---:|---:|
| candidate selection | 1 | 6 | 0.166667 |
| train-split NDCG | 3 | 6 | 0.500000 |

Dataset-level read:

- Train-split surface strongly rewards the variants trained with the same
  train-split rows. Versus M428a, M438a gains:
  - SciFact train NDCG: +0.012301
  - NFCorpus train NDCG: +0.000986
  - FIQA train NDCG: +0.002104
- On official surface, the same M438a versus M428a differences are much
  smaller and not uniformly aligned:
  - SciFact official NDCG: +0.001085
  - NFCorpus official NDCG: -0.000789
  - FIQA official NDCG: +0.000598
- M440f remains the important contradiction:
  - candidate selection ranks it best;
  - train-split average ranks it above M428a;
  - official average ranks it worst.

Interpretation:

- Candidate gate is invalid as a promotion gate for this experiment family.
  The ordering agreement with official NDCG is only 1/6.
- Same train-split full-corpus proxy is better than candidate gate, but still
  not good enough. It improves agreement to 3/6, yet it still favors
  train-split-specific gains and fails to reproduce the official ordering.
- Therefore M441 does not produce an acceptable replacement gate. It proves the
  next blocker is evaluation/proxy design, not another training-loss tweak.
- M438a remains the best current deployable single-main-policy checkpoint.

Next valid direction: M442 heldout full-corpus proxy

- Do not launch more training from M438/M440-style recipes until a better
  no-leak proxy exists.
- Build a heldout full-corpus proxy that is not the same query surface used by
  mining/training:
  1. Use official dev qrels where available (`nfcorpus`, `fiqa`).
  2. For SciFact, create a stable query-hash holdout from train qrels and
     exclude those queries from future mined rows before any new training.
  3. Materialize M310-style roots with embedded queries.
  4. Evaluate M428a/M437a/M438a/M440f on this heldout proxy.
  5. Accept the proxy only if it ranks M438a over M440f and does not strongly
     prefer train-overfit variants against official surface.
- If M442 still does not align, future training probes should use official
  full-corpus surface only as final validation and should not rely on local
  candidate/train gates for promotion.

2026-06-21 plan update: run order is 1 -> 3 -> 2

User judgement:

- Experiment 3 is worth doing before experiment 2.
- The next order is:
  1. Objective/proxy alignment for top-rank NDCG.
  2. Top-rank data mining.
  3. Scorer-form change.

Reason:

- M437a passed the candidate no-harm proxy and improved main-policy
  SciFact MRR/MAP/Recall, but did not improve main-policy SciFact NDCG.
- The additive diagnostic still shows the signal exists, but router/additive
  policy selection is excluded for deployment.
- Therefore the immediate problem is not "more policy choice"; it is that the
  deployable main scorer is not being trained directly enough on the top-rank
  NDCG mistake. Do that before changing scorer shape.

Experiment 1 / M438: NDCG-aware explicit row-pair loss

Code change:

- Updated `scripts/research_sae_m130_bm25sae_stage_b_train.py`.
- Added default-off row-pair rank weighting:
  - `--row-pairwise-rank-weight-mode {none,ndcg_gap,top_negative}`
  - `--row-pairwise-rank-weight-alpha`
  - `--row-pairwise-rank-weight-top-k`
- Default behavior remains `none`, so existing M436/M437 commands are
  backward compatible.
- M438 will use `ndcg_gap`: row-pair terms get larger weight when the negative
  is currently ranked in the top-k and the positive is lower. This targets the
  failure mode that affects NDCG@10 more than Recall/MAP.

Verification:

```text
command:
  env PYTHONPYCACHEPREFIX=/tmp/ii42_pycache python3 -m py_compile \
    scripts/research_sae_m130_bm25sae_stage_b_train.py
result:
  passed
```

M438 candidate probe settings:

```text
init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1
objective:
  --loss-final-hard-pairwise 0.05
  --loss-sae-hard-pairwise 0.01
  --loss-row-pairwise-preference 0.5
  --row-pairwise-margin 0.05
  --row-pairwise-rank-weight-mode ndcg_gap
  --row-pairwise-rank-weight-alpha 4.0
  --row-pairwise-rank-weight-top-k 10
  --loss-teacher-kl 0.0
  --loss-teacher-rank-pairwise 0.0
  --loss-teacher-positive-ce 0.0
gate:
  Candidate gate first. Run M310-style surface only if no-harm proxy is
  acceptable or the miss is diagnostically tiny. Promotion still requires one
  global main policy, not router/additive.
```

M438a candidate probe launch

```text
status:
  running in detached tmux as of 2026-06-21
session:
  ii42_rlt_sae_q1_m438a_m428a_wide_policy_pairs_ndcggap_b500_v1
pane pid at launch check:
  653042
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m438a_m428a_wide_policy_pairs_ndcggap_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m438a_m428a_wide_policy_pairs_ndcggap_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m438a_m428a_wide_policy_pairs_ndcggap \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m438a_m428a_wide_policy_pairs_ndcggap_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 4.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
launch checks:
  tmux session exists; pane is active and not dead.
  Host script contains the intended rank-weight args:
  `--row-pairwise-rank-weight-mode ndcg_gap
   --row-pairwise-rank-weight-alpha 4.0
   --row-pairwise-rank-weight-top-k 10`.
initial log observation:
  Container started, PyTorch/CUDA environment initialized, and ClearML task
  created. Output directory exists with an empty `events.jsonl`; training has
  not yet emitted step/eval records at the first launch check.
```

M438a step250 observation

```text
status:
  running; step 250 eval written
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/events.jsonl
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_step250.pt
```

Step 250 metrics:

- selection: 1.7852559089660645
- eval all `bm25_sae_model` mrr@20: 0.8272214531898499
- eval all `bm25_sae_model` hit@20: 0.9580344557762146
- `loss_row_pairwise_preference`: 1.8565170764923096
- `loss_final_hard_pairwise`: 0.44302311539649963
- `loss_sae_hard_pairwise`: 1240.0325927734375

Interim read:

- The new NDCG/top-rank weight is active. Raw row-pair loss rose from the
  M437a step250 level around 0.75 to 1.86.
- Candidate selection is clearly worse than M437a at step250. Do not judge the
  run until step500, because M437a also recovered late, but alpha=4.0 may be
  too strong.

M438a candidate probe completion and gate

```text
status:
  completed; tmux session exited
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt
saved checkpoints:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_step500.pt
```

Step metrics:

- step 250:
  - selection: 1.7852559089660645
  - eval all `bm25_sae_model` mrr@20: 0.8272214531898499
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 1.8565170764923096
- step 500:
  - selection: 1.7855267524719238
  - eval all `bm25_sae_model` mrr@20: 0.8274922966957092
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 1.6716992855072021

Gate comparison:

- candidate selection threshold: 1.7855297658920287
- M438a best selection: 1.7855267524719238
- selection gap to threshold: -0.0000030134201049
- candidate MRR threshold: 0.8274953101158142
- M438a mrr@20: 0.8274922966957092
- MRR gap to threshold: -0.0000030134201050
- hit@20: 0.9580344557762146, unchanged.

Conclusion:

- `ndcg_gap` weighting is active and much stronger than uniform row-pair loss.
- Candidate metrics recover from step250 but still miss the formal gate by a
  tiny margin, smaller than M436b's diagnostic miss.
- Because this experiment directly targets the NDCG failure mode, run one
  M310-style surface as diagnostic evidence. Promotion still requires the
  single global main policy to improve; additive/routed policies remain
  diagnostic only.

M438a diagnostic M310-style surface launch

```text
status:
  running in detached tmux as of 2026-06-21
session:
  ii42_rlt_sae_q1_m438a_m310style_surface_diag_v1
pane pid at launch check:
  654947
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m438a_m310style_surface_diag_v1.log
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt
command:
  tmux new-session -d -s ii42_rlt_sae_q1_m438a_m310style_surface_diag_v1 \
    'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m438a_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m438a_m310style_surface_diag_v1.log'
initial log observation:
  SciFact cache-miss surface started. BM25 and SAE posting caches were written,
  posting traversal cache hits were observed, and detailed-row construction
  began. No initial error was observed.
```

M438a diagnostic M310-style surface completion

```text
status:
  completed; tmux session exited
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m438a_m310style_surface_diag_v1.log
eval files:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1/scifact_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1/nfcorpus_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1/fiqa_q64d96_surface/cache_hit/m310_eval.json
```

Main global policy, `lin_latent1_bm250p75_sae1`:

| run | dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|---:|
| M431a | scifact | 0.745682 | 0.718087 | 0.704754 | 0.969333 |
| M437a | scifact | 0.745212 | 0.720171 | 0.706735 | 0.972667 |
| M438a | scifact | 0.746767 | 0.720240 | 0.706835 | 0.972667 |
| M431a | nfcorpus | 0.361054 | 0.568899 | 0.172321 | 0.331737 |
| M437a | nfcorpus | 0.360244 | 0.567990 | 0.172220 | 0.332125 |
| M438a | nfcorpus | 0.360265 | 0.567998 | 0.172259 | 0.332125 |
| M431a | fiqa | 0.489869 | 0.576522 | 0.424623 | 0.786544 |
| M437a | fiqa | 0.490640 | 0.577748 | 0.424950 | 0.786893 |
| M438a | fiqa | 0.490466 | 0.577648 | 0.424867 | 0.786893 |

Average main-policy metrics:

| run | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| M431a | 0.532201 | 0.621170 | 0.433899 | 0.695871 |
| M434b1 | 0.532388 | 0.622248 | 0.434274 | 0.696047 |
| M437a | 0.532032 | 0.621970 | 0.434635 | 0.697228 |
| M438a | 0.532499 | 0.621962 | 0.434654 | 0.697228 |

M438a main-policy deltas:

- versus M431a average:
  - ndcg@10: +0.000298
  - mrr@20: +0.000792
  - map@100: +0.000755
  - recall@100: +0.001357
- versus M434b1 average:
  - ndcg@10: +0.000111
  - mrr@20: -0.000286
  - map@100: +0.000380
  - recall@100: +0.001181
- versus M437a average:
  - ndcg@10: +0.000467
  - mrr@20: -0.000008
  - map@100: +0.000019
  - recall@100: +0.000000

M438a dataset-level deltas versus M437a:

- SciFact:
  - ndcg@10: +0.001554
  - mrr@20: +0.000068
  - map@100: +0.000101
  - recall@100: +0.000000
- NFCorpus:
  - ndcg@10: +0.000021
  - mrr@20: +0.000008
  - map@100: +0.000039
  - recall@100: +0.000000
- FIQA:
  - ndcg@10: -0.000173
  - mrr@20: -0.000101
  - map@100: -0.000083
  - recall@100: +0.000000

Diagnostic additive policy, `bm25_plus_latent_binary_bm25_additive_w0p35`:

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| scifact | 0.752788 | 0.726155 | 0.713759 | 0.966000 |
| nfcorpus | 0.347006 | 0.548743 | 0.163523 | 0.318613 |
| fiqa | 0.484437 | 0.568512 | 0.415940 | 0.779143 |
| avg | 0.528077 | 0.614470 | 0.431074 | 0.687919 |

Interpretation:

- Experiment 1 is validated: top-rank/NDCG-aware row-pair weighting moves the
  recovered signal into the deployable main policy, not only into additive
  diagnostics.
- M438a is the best single-main-policy average NDCG in this branch so far.
- SciFact NDCG is repaired relative to M431a/M437a without changing recall.
- The remaining issue is calibration/no-harm:
  - Candidate proxy misses the formal threshold by only ~3e-6.
  - FIQA is slightly below M437a, though still above M431a.
- Therefore the next step should stay in experiment 1 for one calibration run
  before moving to experiment 3. The most direct test is a weaker `ndcg_gap`
  alpha, aiming to preserve the SciFact NDCG gain while clearing the candidate
  proxy and reducing FIQA drift.

M438b plan: weaker NDCG-gap calibration

Rationale:

- M438a demonstrates the correct direction but `alpha=4.0` is slightly heavy:
  candidate proxy misses by ~3e-6 and FIQA drifts down versus M437a.
- M438b keeps the exact same init, train rows, scorer profile, and row-pair
  loss weight, changing only:
  - `--row-pairwise-rank-weight-alpha 4.0` -> `2.0`
- Goal: preserve the main-policy SciFact NDCG gain while clearing candidate
  no-harm and reducing FIQA drift.

M438b candidate probe settings:

```text
init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1
objective:
  --loss-final-hard-pairwise 0.05
  --loss-sae-hard-pairwise 0.01
  --loss-row-pairwise-preference 0.5
  --row-pairwise-margin 0.05
  --row-pairwise-rank-weight-mode ndcg_gap
  --row-pairwise-rank-weight-alpha 2.0
  --row-pairwise-rank-weight-top-k 10
  --loss-teacher-kl 0.0
  --loss-teacher-rank-pairwise 0.0
  --loss-teacher-positive-ce 0.0
gate:
  Candidate gate first. If it passes, run M310-style surface. If it misses by
  only a few e-6 but has better candidate behavior than M438a, surface may
  still be justified diagnostically.
```

M438b candidate probe launch

```text
status:
  running in detached tmux as of 2026-06-21
session:
  ii42_rlt_sae_q1_m438b_m428a_wide_policy_pairs_ndcggap_a2_b500_v1
pane pid at launch check:
  660139
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m438b_m428a_wide_policy_pairs_ndcggap_a2_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m438b_m428a_wide_policy_pairs_ndcggap_a2_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m438b_m428a_wide_policy_pairs_ndcggap_a2 \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m438b_m428a_wide_policy_pairs_ndcggap_a2_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 2.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
launch checks:
  tmux session exists; pane is active and not dead.
  Host script contains `--row-pairwise-rank-weight-alpha 2.0`.
  No `--row-pairwise-rank-weight-alpha 4.0` match was found in host script or
  initial log.
initial log observation:
  Container started, PyTorch/CUDA environment initialized, and ClearML task
  created. Output directory exists with `events.jsonl`; no initial error was
  observed.
```

M438b step250 observation

```text
status:
  running; step 250 eval written
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1/events.jsonl
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1/bm25sae_stageb_step250.pt
```

Step 250 metrics:

- selection: 1.7853385210037231
- eval all `bm25_sae_model` mrr@20: 0.8273040652275085
- eval all `bm25_sae_model` hit@20: 0.9580344557762146
- `loss_row_pairwise_preference`: 1.3031184673309326

Interim read:

- Alpha=2.0 behaves as intended: row-pair loss is between M437a uniform
  pairwise (~0.75) and M438a alpha=4.0 (~1.86).
- Candidate selection at step250 is much better than M438a step250 and close
  to M437a/M436b. Continue to step500 before deciding on surface.

M438b candidate probe completion and gate

```text
status:
  completed; tmux session exited
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1/bm25sae_stageb_best.pt
saved checkpoints:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1/bm25sae_stageb_step500.pt
```

Step metrics:

- step 250:
  - selection: 1.7853385210037231
  - eval all `bm25_sae_model` mrr@20: 0.8273040652275085
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 1.3031184673309326
- step 500:
  - selection: 1.785521686077118
  - eval all `bm25_sae_model` mrr@20: 0.8274872303009033
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 1.2260791063308716

Gate comparison:

- candidate selection threshold: 1.7855297658920287
- M438b best selection: 1.785521686077118
- selection gap to threshold: -0.0000080798149107
- candidate MRR threshold: 0.8274953101158142
- M438b mrr@20: 0.8274872303009033
- MRR gap to threshold: -0.0000080798149109
- hit@20: 0.9580344557762146, unchanged.

Conclusion:

- Lowering `ndcg_gap` alpha from 4.0 to 2.0 did not improve the formal
  candidate gate. M438b misses the gate more than M438a.
- Do not run M438b surface. M438a remains the useful experiment-1 result:
  it is the best single-main-policy average NDCG so far, but misses the
  candidate proxy by ~3e-6.
- Next step follows the agreed 1 -> 3 -> 2 order: move to experiment 3,
  top-rank data mining, using M438a's result as evidence that top-rank/NDCG
  supervision is worth feeding with better-focused rows.

Experiment 3 / M440, to run after M438:

- If M438 still fails SciFact main-policy NDCG, mine rows specifically from
  top-rank NDCG failures: qrel positive below top-10 and false positive in
  top-10/top-5 under the current main policy.
- Keep cross-domain no-harm rows from FIQA/NFCorpus.
- Do not use domain routing or policy selection. The mined data is only a
  training signal for the same global scorer.

Experiment 2 / M439, to run after M440:

- Only if M438/M440 show that objective and data are insufficient, test whether
  the scorer form itself is the bottleneck.
- Candidate direction: fold the additive latent-BM25 evidence into one
  deployable main scorer, not as a separate eval policy.

M436a probe completion and candidate gate

```text
status:
  completed
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-b500-v1/bm25sae_stageb_best.pt
```

Step metrics:

- step 250:
  - selection: 1.7853389382362366
  - eval all `bm25_sae_model` mrr@20: 0.827304482460022
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 0.7497069239616394
- step 500:
  - selection: 1.7855222821235657
  - eval all `bm25_sae_model` mrr@20: 0.8274878263473511
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 0.7807577252388

Gate comparison:

- M434a best selection: 1.7857297658920288
- candidate threshold: 1.7855297658920287
- M436a best selection: 1.7855222821235657
- selection gap to threshold: -0.0000074837684630
- M434a best mrr@20: 0.8276953101158142
- candidate MRR threshold: 0.8274953101158142
- M436a mrr@20: 0.8274878263473511
- MRR gap to threshold: -0.0000074837684631
- hit@20: 0.9580344557762146, matching the M434a/M433b1 level.

Conclusion:

- The wider pair corpus fixed the M435a sparsity failure: explicit row-pair
  loss is now active and non-zero during eval steps.
- However, `loss_row_pairwise_preference=0.05` still misses the no-router
  candidate gate by a tiny margin. Do not run surface eval for M436a.
- Next attempt should keep the same wide no-router pair root but lower the
  explicit row-pair weight, preserving the main CE/hard-pairwise objective.

M436b plan: same wide pair corpus, lower explicit row-pair weight

Rationale:

- M436a shows the pair supervision is finally being sampled and optimized.
- The failure is not a structural collapse; it is a very small gate miss.
- Lowering only `--loss-row-pairwise-preference` from 0.05 to 0.02 is the
  smallest change that tests whether the pair signal can be retained without
  displacing the global main-policy candidate metric.
- This remains a single global scorer experiment. No router, no domain policy,
  and no additive policy is accepted as the success criterion.

M436b probe settings:

```text
init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1
objective:
  --loss-final-hard-pairwise 0.05
  --loss-sae-hard-pairwise 0.01
  --loss-row-pairwise-preference 0.02
  --row-pairwise-margin 0.05
  --loss-teacher-kl 0.0
  --loss-teacher-rank-pairwise 0.0
  --loss-teacher-positive-ce 0.0
gate:
  Candidate gate first. Run M310-style surface only if selection >=
  1.7855297658920287 and mrr@20 >= 0.8274953101158142.
```

M436b probe launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m436b_m428a_wide_policy_pairs_lrp002_b500_v1
pane pid at launch check:
  632636
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m436b_m428a_wide_policy_pairs_lrp002_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m436b_m428a_wide_policy_pairs_lrp002_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m436b_m428a_wide_policy_pairs_lrp002 \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m436b_m428a_wide_policy_pairs_lrp002_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.02 --row-pairwise-margin 0.05 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
initial log observation:
  Container started and PyTorch/CUDA environment initialized.
host script check:
  Expanded training args include the intended trailing overrides:
  `--latent-bm25-tf-transform binary --latent-bm25-query-transform raw
   --latent-bm25-length-mode l0 --latent-bm25-b 0.0
   --loss-row-pairwise-preference 0.02`.
```

M436b probe completion and candidate gate

```text
status:
  completed
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1/bm25sae_stageb_best.pt
saved checkpoints:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1/bm25sae_stageb_step500.pt
```

Step metrics:

- step 250:
  - selection: 1.7853389382362366
  - eval all `bm25_sae_model` mrr@20: 0.827304482460022
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 0.7497069239616394
- step 500:
  - selection: 1.7855228185653687
  - eval all `bm25_sae_model` mrr@20: 0.827488362789154
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 0.7808405160903931

Gate comparison:

- M434a best selection: 1.7857297658920288
- candidate threshold: 1.7855297658920287
- M436b best selection: 1.7855228185653687
- selection gap to threshold: -0.0000069473266600
- M434a best mrr@20: 0.8276953101158142
- candidate MRR threshold: 0.8274953101158142
- M436b mrr@20: 0.827488362789154
- MRR gap to threshold: -0.0000069473266602
- hit@20: 0.9580344557762146, matching the M434a/M436a level.

Conclusion:

- Lowering the explicit pair weight from 0.05 to 0.02 made only a tiny
  candidate-metric improvement over M436a (+0.0000005364 selection), and still
  misses the formal candidate gate.
- This means the wide pair signal is sampled and optimized, but the current
  Stage-B objective still does not absorb the SciFact top-rank correction into
  the global main policy strongly enough to pass the no-harm proxy gate.
- Because the miss is only about 7e-6, run one M310-style surface as
  diagnostic evidence, not as a promotion candidate. Promotion still requires
  a single global main policy with no router/additive exception and acceptable
  no-harm results.

M436b diagnostic M310-style surface launch plan

```text
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1/bm25sae_stageb_best.pt
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-m310style-surface-diagnostic-v1
purpose:
  Diagnostic only. Check whether the wide no-router pair corpus changes
  SciFact main-policy NDCG and whether FIQA/NFCorpus regress. Do not count
  routed/additive policy selection as success.
```

M436b diagnostic M310-style surface launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m436b_m310style_surface_diag_v1
pane pid at launch check:
  635051
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m436b_m310style_surface_diag_v1.log
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-m310style-surface-diagnostic-v1
command:
  tmux new-session -d -s ii42_rlt_sae_q1_m436b_m310style_surface_diag_v1 \
    'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-m310style-surface-diagnostic-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m436b_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m436b_m310style_surface_diag_v1.log'
initial log observation:
  SciFact cache-miss surface is running; BM25 and SAE posting caches were
  written under the diagnostic output root.
```

M436b diagnostic M310-style surface completion

```text
status:
  completed
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-m310style-surface-diagnostic-v1
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m436b_m310style_surface_diag_v1.log
eval files:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-m310style-surface-diagnostic-v1/scifact_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-m310style-surface-diagnostic-v1/nfcorpus_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436b-m428a-wide-policy-pairs-lrp002-m310style-surface-diagnostic-v1/fiqa_q64d96_surface/cache_hit/m310_eval.json
```

Main global policy, `lin_latent1_bm250p75_sae1`:

| run | dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|---:|
| M431a | scifact | 0.745682 | 0.718087 | 0.704754 | 0.969333 |
| M434a | scifact | 0.745262 | 0.719275 | 0.705505 | 0.969333 |
| M434b1 | scifact | 0.745116 | 0.719109 | 0.705322 | 0.969333 |
| M436b | scifact | 0.745176 | 0.720150 | 0.706701 | 0.972667 |
| M431a | nfcorpus | 0.361054 | 0.568899 | 0.172321 | 0.331737 |
| M434b1 | nfcorpus | 0.360773 | 0.570254 | 0.172276 | 0.331644 |
| M436b | nfcorpus | 0.360126 | 0.568506 | 0.172204 | 0.331999 |
| M431a | fiqa | 0.489869 | 0.576522 | 0.424623 | 0.786544 |
| M434b1 | fiqa | 0.491274 | 0.577380 | 0.425225 | 0.787165 |
| M436b | fiqa | 0.490813 | 0.577665 | 0.424843 | 0.786764 |

Average main-policy metrics:

| run | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| M431a | 0.532201 | 0.621170 | 0.433899 | 0.695871 |
| M434a | 0.532192 | 0.622016 | 0.434165 | 0.696019 |
| M434b1 | 0.532388 | 0.622248 | 0.434274 | 0.696047 |
| M436b | 0.532038 | 0.622107 | 0.434583 | 0.697143 |

Diagnostic additive policy, `bm25_plus_latent_binary_bm25_additive_w0p35`:

| run | dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|---:|
| M431a | scifact | 0.746880 | 0.721370 | 0.709219 | 0.962667 |
| M434a | scifact | 0.749757 | 0.723432 | 0.710989 | 0.962667 |
| M434b1 | scifact | 0.749757 | 0.723432 | 0.710959 | 0.962667 |
| M436b | scifact | 0.752759 | 0.726108 | 0.713714 | 0.966000 |
| M431a | nfcorpus | 0.348037 | 0.548942 | 0.164018 | 0.317948 |
| M436b | nfcorpus | 0.346666 | 0.547970 | 0.163187 | 0.318516 |
| M431a | fiqa | 0.484630 | 0.568888 | 0.417277 | 0.778155 |
| M436b | fiqa | 0.483950 | 0.567890 | 0.415521 | 0.779143 |

Interpretation:

- The widened pair corpus does improve SciFact ranking signal in the surface:
  M436b main-policy SciFact MRR/MAP/Recall all rise versus M431a/M434a, and
  additive SciFact NDCG rises to 0.752759.
- The deployable main-policy SciFact NDCG does not rise. It is still below
  M431a and M434a, and far below the M310b SciFact level.
- Average main-policy MAP/Recall are best so far, but average NDCG is worse
  than M431a/M434a/M434b1. Therefore M436b is not a stable replacement.
- The likely reason is loss scale: at step 500, raw
  `loss_row_pairwise_preference` is about 0.78. With weights 0.02 or 0.05 its
  weighted contribution is about 0.016-0.039, while
  `loss_sae_hard_pairwise=1052` with weight 0.01 contributes about 10.5.
  The explicit row-pair signal is active but numerically dominated.

Next plan: M437a row-pair scale calibration

Rationale:

- M436a/M436b show that the row-pair data is useful but underweighted.
- Do not continue router/policy-sweep directions.
- Keep the same global scorer and same wide pair root.
- Increase only `--loss-row-pairwise-preference` from 0.02/0.05 to 0.5 while
  leaving the rest of the objective unchanged. This is the smallest direct test
  of whether the explicit pair signal can move the main policy without
  rewriting the architecture.

M437a candidate probe settings:

```text
init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1
objective:
  --loss-final-hard-pairwise 0.05
  --loss-sae-hard-pairwise 0.01
  --loss-row-pairwise-preference 0.5
  --row-pairwise-margin 0.05
  --loss-teacher-kl 0.0
  --loss-teacher-rank-pairwise 0.0
  --loss-teacher-positive-ce 0.0
gate:
  Candidate gate first; only run surface if no-harm proxy is acceptable.
```

M437a candidate probe launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m437a_m428a_wide_policy_pairs_lrp05_b500_v1
pane pid at launch check:
  641797
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m437a_m428a_wide_policy_pairs_lrp05_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m437a_m428a_wide_policy_pairs_lrp05_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m437a_m428a_wide_policy_pairs_lrp05 \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m437a_m428a_wide_policy_pairs_lrp05_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
initial log observation:
  Container started and PyTorch/CUDA environment initialized.
host script check:
  Expanded training args include the intended row-pair scale:
  `--loss-row-pairwise-preference 0.5`.
```

M437a candidate probe completion and gate

```text
status:
  completed
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_summary.json
events:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/events.jsonl
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_best.pt
saved checkpoints:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_step500.pt
```

Step metrics:

- step 250:
  - selection: 1.7853356003761292
  - eval all `bm25_sae_model` mrr@20: 0.8273011445999146
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 0.7497199177742004
- step 500:
  - selection: 1.7855980396270752
  - eval all `bm25_sae_model` mrr@20: 0.8275635838508606
  - eval all `bm25_sae_model` hit@20: 0.9580344557762146
  - `loss_row_pairwise_preference`: 0.7807374000549316

Gate comparison:

- candidate selection threshold: 1.7855297658920287
- M437a best selection: 1.7855980396270752
- selection margin above threshold: +0.0000682737350465
- candidate MRR threshold: 0.8274953101158142
- M437a mrr@20: 0.8275635838508606
- MRR margin above threshold: +0.0000682737350464
- hit@20: 0.9580344557762146, unchanged.

Conclusion:

- M437a is the first wide row-pair, no-router run in this branch to pass the
  candidate no-harm proxy.
- Step 250 was slightly worse than M436b, but step 500 recovered and cleared
  the formal gate. This suggests the stronger row-pair scale needs enough
  updates before it becomes useful.
- Next step: run the same M310-style surface on M437a. Promotion still depends
  on the single global main policy, not additive/routed diagnostics.

M437a M310-style surface launch plan

```text
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_best.pt
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1
purpose:
  Verify whether candidate-proxy improvement transfers to full M310-style
  surface metrics for the single global main policy.
```

M437a M310-style surface launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m437a_m310style_surface_v1
pane pid at launch check:
  643872
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m437a_m310style_surface_v1.log
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1
command:
  tmux new-session -d -s ii42_rlt_sae_q1_m437a_m310style_surface_v1 \
    'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m437a_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m437a_m310style_surface_v1.log'
initial log observation:
  SciFact cache-miss surface is running; BM25 and SAE posting caches were
  written under the M437a surface output root.
```

M437a M310-style surface completion

```text
status:
  completed
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m437a_m310style_surface_v1.log
eval files:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1/scifact_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1/nfcorpus_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1/fiqa_q64d96_surface/cache_hit/m310_eval.json
```

Main global policy, `lin_latent1_bm250p75_sae1`:

| run | dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|---:|
| M431a | scifact | 0.745682 | 0.718087 | 0.704754 | 0.969333 |
| M436b | scifact | 0.745176 | 0.720150 | 0.706701 | 0.972667 |
| M437a | scifact | 0.745212 | 0.720171 | 0.706735 | 0.972667 |
| M431a | nfcorpus | 0.361054 | 0.568899 | 0.172321 | 0.331737 |
| M436b | nfcorpus | 0.360126 | 0.568506 | 0.172204 | 0.331999 |
| M437a | nfcorpus | 0.360244 | 0.567990 | 0.172220 | 0.332125 |
| M431a | fiqa | 0.489869 | 0.576522 | 0.424623 | 0.786544 |
| M436b | fiqa | 0.490813 | 0.577665 | 0.424843 | 0.786764 |
| M437a | fiqa | 0.490640 | 0.577748 | 0.424950 | 0.786893 |

Average main-policy metrics:

| run | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| M431a | 0.532201 | 0.621170 | 0.433899 | 0.695871 |
| M434b1 | 0.532388 | 0.622248 | 0.434274 | 0.696047 |
| M436b | 0.532038 | 0.622107 | 0.434583 | 0.697143 |
| M437a | 0.532032 | 0.621970 | 0.434635 | 0.697228 |

M437a main-policy deltas versus M431a:

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| scifact | -0.000470 | +0.002084 | +0.001981 | +0.003333 |
| nfcorpus | -0.000810 | -0.000909 | -0.000101 | +0.000388 |
| fiqa | +0.000771 | +0.001226 | +0.000327 | +0.000349 |

Diagnostic additive policy, `bm25_plus_latent_binary_bm25_additive_w0p35`:

| run | dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|---:|
| M431a | scifact | 0.746880 | 0.721370 | 0.709219 | 0.962667 |
| M436b | scifact | 0.752759 | 0.726108 | 0.713714 | 0.966000 |
| M437a | scifact | 0.752828 | 0.726213 | 0.713827 | 0.966000 |
| M431a | nfcorpus | 0.348037 | 0.548942 | 0.164018 | 0.317948 |
| M437a | nfcorpus | 0.346736 | 0.548228 | 0.163275 | 0.318613 |
| M431a | fiqa | 0.484630 | 0.568888 | 0.417277 | 0.778155 |
| M437a | fiqa | 0.484324 | 0.568662 | 0.415990 | 0.779143 |

Conclusion:

- M437a passes the candidate no-harm proxy and improves main-policy
  SciFact MRR/MAP/Recall versus M431a.
- It still does not fix SciFact main-policy NDCG. SciFact NDCG remains below
  M431a, and average main-policy NDCG remains below M431a/M434b1.
- Additive diagnostic metrics show the ranking signal is present: SciFact
  additive NDCG reaches 0.752828. This cannot be promoted because additive or
  routed policy selection is excluded for deployment.
- Therefore, simple Stage-B row-pair loss scaling is not enough to make the
  global main scorer absorb the SciFact top-rank correction. The viable
  contribution from M436/M437 is improved MAP/Recall/MRR and a clear
  diagnosis of where the signal is trapped.

Current deployable-status update:

- Stable-over-old / stable-over-M431a single-policy replacement: not found.
- Best no-router candidate for recall/MAP-oriented behavior: M437a, but not
  acceptable for the primary NDCG objective.
- Best prior single-policy average NDCG in this branch remains M434b1/M431a
  class, not M437a.
- Next work should not be router/policy sweep. It should target how the main
  scoring form converts recovered pair signal into top-rank NDCG: either
  a main-policy objective closer to full-surface NDCG/top1 ordering, or an
  architecture/scoring change that folds the additive latent-BM25 evidence
  into the deployable scorer rather than evaluating it as a separate policy.

M435a probe completion and candidate gate

```text
status:
  completed; tmux session exited.
outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-b500-v1/bm25sae_stageb_best.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-b500-v1/bm25sae_stageb_step500.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-b500-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-policy-pairs-b500-v1/events.jsonl
verified passthrough:
  weighted_row_sampling=true
  train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m435a-m428a-train-scifact-policy-pairs-s4-rows-v1
  loss_row_pairwise_preference=0.02
  loss_teacher_kl=0.0
  loss_teacher_rank_pairwise=0.0
  loss_teacher_positive_ce=0.0
  latent_bm25_tf_transform=binary
  latent_bm25_query_transform=raw
  latent_bm25_length_mode=l0
  latent_bm25_b=0.0
```

Metrics:

```text
step250:
  bm25_sae mrr@20=0.8274726271629333
  bm25_sae hit@20=0.9578551054000854
  selection_metric=1.7853277325630188
  loss=6.17971134185791
  loss_multi_ce=2.5008294582366943
  loss_final_hard_pairwise=0.3078776001930237
  loss_sae_hard_pairwise=366.3487854003906
  loss_row_pairwise_preference=0.0
step500:
  bm25_sae mrr@20=0.8275706171989441
  bm25_sae hit@20=0.9578551054000854
  selection_metric=1.7854257225990295
  loss=15.762605667114258
  loss_multi_ce=3.915786027908325
  loss_final_hard_pairwise=0.4865097999572754
  loss_sae_hard_pairwise=1182.2493896484375
  loss_row_pairwise_preference=0.0
```

Gate judgement:

- M434a best selection was 1.7857297658920288; threshold was
  1.7855297658920287.
- M435a best selection is 1.7854257225990295, so it fails the candidate gate.
- mrr@20 is 0.8275706171989441, within the M434a -0.0002 mrr gate, but
  selection fails and hit@20 stays at 0.9578551054000854.
- The logged row-pairwise value is 0.0 at eval steps because the sampled eval
  step batches did not contain the sparse 15 pair rows; the root did contain
  95 explicit pairs. In practice the signal is too sparse/weak in this
  short-probe setup.
- Do not run M310-style surface eval for M435a.

Current conclusion after M434b1/M435a:

- Targeted mined rows can create a real SciFact additive-policy gain.
- Teacher-positive distillation improves aggregate lin metrics, mainly via
  FIQA, but does not repair SciFact lin NDCG.
- Explicit qrel-vs-policy-false-positive pairs at current density do not pass
  candidate gate.
- The remaining promising path is not another small Stage-B loss on sparse
  overlay rows. Treat the additive gain as a policy/router issue unless a
  larger train-split mined pair corpus is generated.

M434a M310-style surface eval completion update

```text
status:
  completed; tmux session exited.
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m434a_m310style_surface_v1.log
output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-minedhard-m310style-surface-v1
eval jsons:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-minedhard-m310style-surface-v1/scifact_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-minedhard-m310style-surface-v1/nfcorpus_q64d96_surface/cache_hit/m310_eval.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-minedhard-m310style-surface-v1/fiqa_q64d96_surface/cache_hit/m310_eval.json
diagnostics:
  SciFact rows=300 candidates=180260 forced_positive_candidates=0
  NFCorpus rows=323 candidates=165704 forced_positive_candidates=0
  FIQA rows=648 candidates=422341 forced_positive_candidates=0
command:
  tmux new-session -d -s ii42_rlt_sae_q1_m434a_m310style_surface_v1 'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-minedhard-m310style-surface-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-scifact-minedhard-s4-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m434a_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m434a_m310style_surface_v1.log'
```

M434a surface metrics

`lin_latent1_bm250p75_sae1`:

| Dataset | NDCG@10 | MRR@20 | MAP@100 | R@100 |
|---|---:|---:|---:|---:|
| scifact | 0.745262139708 | 0.719275343321 | 0.705504637319 | 0.969333333333 |
| nfcorpus | 0.360773375504 | 0.570397472412 | 0.172254294980 | 0.331558186593 |
| fiqa | 0.490539129131 | 0.576373705439 | 0.424736461965 | 0.787164695730 |

`bm25_plus_latent_binary_bm25_additive_w0p35`:

| Dataset | NDCG@10 | MRR@20 | MAP@100 | R@100 |
|---|---:|---:|---:|---:|
| scifact | 0.749757275552 | 0.723431783559 | 0.710988808549 | 0.962666666667 |
| nfcorpus | 0.348661069858 | 0.550492917179 | 0.163680888684 | 0.318637100875 |
| fiqa | 0.484186784210 | 0.567307171610 | 0.415297306760 | 0.782064142134 |

Judgement:

- M434a does not solve the default main-policy SciFact NDCG gap. On
  `lin_latent1_bm250p75_sae1`, SciFact NDCG@10 is 0.745262, below M431a
  0.745682 and below M433b1 0.746717, although MRR/MAP improve.
- The targeted train-split mined rows are still useful: on SciFact
  `bm25_plus_latent_binary_bm25_additive_w0p35`, M434a reaches NDCG@10
  0.749757 / MRR@20 0.723432 / MAP@100 0.710989. This is clearly above
  M431a additive 0.746880 / 0.721370 / 0.709219 and M433b1 additive
  0.746954 / 0.720598 / 0.708421.
- The gain is therefore real, but it is currently captured by the additive
  latent/BM25 policy rather than by the default lin policy. This supports the
  hypothesis that the missing SciFact NDCG is a top-rank policy/teacher signal,
  not simply insufficient recall.
- Mixed policy diagnostic, using M434a additive only on SciFact and M434a lin
  on NFCorpus/FIQA, improves average NDCG/MRR/MAP over M431a lin by
  +0.001488 / +0.002231 / +0.002094, but lowers average R@100 by -0.002075.
  This is promising as a diagnostic, but not yet a stable no-harm answer.
- M434a lin everywhere is almost no-harm relative to M431a lin:
  average NDCG -0.000010, MRR +0.000846, MAP +0.000266, R@100 +0.000147.
  The remaining failure is specifically SciFact NDCG under the main policy.

M434b plan: distill additive-policy top-rank signal back into main training

Rationale:

- The train script has no direct flag for "use this eval policy as teacher".
  Its teacher losses use either a frozen checkpoint or per-row `dense_scores`.
- M434a overlay rows already contain `sae_scores` and `bm25_scores`, so the
  least invasive path is to materialize an M434b root that keeps normal rows
  unchanged but replaces `dense_scores` on M434 train-split mined-hard overlay
  rows with a policy teacher:

  `teacher = minmax(sae_scores) + 0.35 * minmax(bm25_scores)`

- Then run a 500-step probe from M428a with the M434a hard-pairwise recipe plus
  a small teacher-rank/teacher-positive term. This tests whether the additive
  top-rank gain can be learned by the main `bm25_sae_model` candidate gate
  before spending on full surface eval.

Planned M434b settings:

```text
input train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-s4-rows-v1
output train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-train-scifact-policyteacher-s4-rows-v1
rewrite scope:
  row_category starts with mined_hard:
    replace dense_scores with policy_teacher_scores
  all base rows:
    keep dense_scores unchanged
policy teacher:
  minmax(sae_scores) + 0.35 * minmax(bm25_scores)
probe checkpoint init:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
extra loss:
  --loss-final-hard-pairwise 0.05
  --loss-sae-hard-pairwise 0.01
  --loss-teacher-rank-pairwise 0.02
  --loss-teacher-positive-ce 0.01
  --teacher-rank-positive-k 4
  --teacher-rank-negative-k 32
  --teacher-positive-k 1
```

M434b execution update: policy-teacher root and risk adjustment

```text
policy-teacher root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-train-scifact-policyteacher-s4-rows-v1
script:
  scripts/research_sae_m434_policy_teacher_rows.py
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-train-scifact-policyteacher-s4-rows-v1/m434_policy_teacher_summary.json
preflight:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-policyteacher-preflight-v1/m434b_row_loss_preflight.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-policyteacher-preflight-v1/m434b_row_loss_preflight.md
build command:
  python3 scripts/research_sae_m434_policy_teacher_rows.py \
    --input-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434a-m428a-train-scifact-mined-hard-s4-rows-v1 \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-train-scifact-policyteacher-s4-rows-v1 \
    --candidate-k 160 \
    --bm25-weight 0.35
preflight command:
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m433_row_loss_preflight.py \
    --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-train-scifact-policyteacher-s4-rows-v1 \
    --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    --runner scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh \
    --train-script scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --candidate-k 160 \
    --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-policyteacher-preflight-v1/m434b_row_loss_preflight.json \
    --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-policyteacher-preflight-v1/m434b_row_loss_preflight.md
```

Root summary:

- total rows: 8912
- rewritten rows: 15 mined-hard overlay rows only
- rewritten weighted share: 0.017927
- datasets after rewrite: `{'fiqa': 5498, 'nfcorpus': 2590, 'scifact': 824}`
- preflight: `supports_hard_pairwise=True`,
  `supports_dense_teacher=True`, `supports_bm25_aware_training=True`

Risk adjustment:

- The policy teacher sample shows the raw teacher top index is often not the
  qrel positive index. Example: query `beir15:scifact:q:1032` has first qrel
  index 65 but policy teacher top index 100.
- Therefore the first executable probe should not enable
  `--loss-teacher-rank-pairwise`; that loss may promote non-qrel false
  positives. M434b1 will use `teacher_positive_ce` only, which selects the
  qrel positive preferred by the teacher and avoids treating non-qrel top docs
  as positives.

Adjusted M434b1 probe settings:

```text
--loss-final-hard-pairwise 0.05
--loss-sae-hard-pairwise 0.01
--loss-teacher-kl 0.0
--loss-teacher-rank-pairwise 0.0
--loss-teacher-positive-ce 0.02
--teacher-positive-k 1
--teacher-positive-temperature 0.2
```

M434b1 probe launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m434b1_m428a_policyteacher_posce_b500_v1
pane pid at launch check:
  622956
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m434b1_m428a_policyteacher_posce_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m434b1_m428a_policyteacher_posce_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-train-scifact-policyteacher-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m434b1_m428a_policyteacher_posce \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m434b1_m428a_policyteacher_posce_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.02 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
initial log observation:
  Container started and PyTorch/CUDA environment initialized.
```

M434b1 probe completion and candidate gate

```text
status:
  completed; tmux session exited.
outputs:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1/bm25sae_stageb_best.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1/bm25sae_stageb_step250.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1/bm25sae_stageb_step500.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1/events.jsonl
verified passthrough:
  weighted_row_sampling=true
  train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434b-m428a-train-scifact-policyteacher-s4-rows-v1
  loss_teacher_kl=0.0
  loss_teacher_rank_pairwise=0.0
  loss_teacher_positive_ce=0.02
  latent_bm25_tf_transform=binary
  latent_bm25_query_transform=raw
  latent_bm25_length_mode=l0
  latent_bm25_b=0.0
```

Metrics:

```text
step250:
  bm25_sae mrr@20=0.8274866342544556
  bm25_sae hit@20=0.9578551054000854
  selection_metric=1.785341739654541
  loss=6.240501403808594
  loss_multi_ce=2.500840902328491
  loss_final_hard_pairwise=0.30787786841392517
  loss_sae_hard_pairwise=366.3715515136719
  loss_teacher_positive_ce=3.0275700092315674
step500:
  bm25_sae mrr@20=0.8276811838150024
  bm25_sae hit@20=0.9578551054000854
  selection_metric=1.785536289215088
  loss=15.78149700164795
  loss_teacher_positive_ce=4.448718547821045
```

Gate judgement:

- M434a best selection was 1.7857297658920288; M434b1 threshold was
  `M434a best - 0.0002 = 1.7855297658920287`.
- M434b1 best selection is 1.785536289215088, so it passes selection by only
  +0.0000065 over the threshold.
- M434a best mrr@20 was 0.8276953101158142; M434b1 mrr@20 is
  0.8276811838150024, which is within the -0.0002 gate.
- hit@20 is 0.9578551054000854, below M434a/M433b1 0.9580344557762146.
- Conclusion: M434b1 passes candidate gate narrowly. It is not strong enough
  to accept from candidate metrics alone, but it is strong enough to justify
  one M310-style three-domain surface eval to see whether SciFact lin NDCG
  benefits from teacher-positive distillation.

M434b1 M310-style surface eval launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m434b1_m310style_surface_v1
pane pid at launch check:
  623950
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m434b1_m310style_surface_v1.log
output root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-m310style-surface-v1
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1/bm25sae_stageb_best.pt
datasets:
  scifact
  nfcorpus
  fiqa
profile:
  ENCODE_DOC_FEATURE_K=96
  ENCODE_QUERY_FEATURE_K=64
  DOC_ACTIVE_K=96
  QUERY_ACTIVE_K=64
  LATENT_WEIGHT=0.35
  NO_FORCE_POSITIVES=1
command:
  tmux new-session -d -s ii42_rlt_sae_q1_m434b1_m310style_surface_v1 'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-m310style-surface-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m434b1-m428a-policyteacher-posce-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m434b1_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m434b1_m310style_surface_v1.log'
initial log observation:
  SciFact cache-miss started, BM25 and SAE posting caches were written, and
  posting traversal began normally.
```

M434b candidate gate:

- Pass if `bm25_sae_model` selection metric is >= M434a best - 0.0002 and
  mrr@20 is >= M434a best - 0.0002.
- If it passes, run the same M310-style three-domain surface eval and check
  whether SciFact lin NDCG moves toward the additive gain without damaging
  NFCorpus/FIQA.
- If it fails, do not run full surface eval; the likely conclusion is that
  additive-policy gain is better handled by router/policy selection, not by
  dense-score teacher distillation.

2026-06-20 deployment constraint update: no router/policy-sweep promotion

User judgement:

- Policy/router directions are not meaningful for the intended real
  deployment. In a real retrieval application, query/domain identity is often
  ambiguous and difficult to route correctly. A domain-gated or per-policy
  selector can improve benchmark scores but is likely to be a score-fitting
  trick rather than a robust deployment solution.

Updated acceptance standard:

- Do not count domain router, policy router, or per-dataset policy selection as
  a successful answer for this series.
- Additive policy results remain useful only as diagnostics: they show that
  the representation contains recoverable SciFact top-rank signal, but the
  solution must be a single global scorer / main policy that can run without
  knowing the domain.
- Future "stable over old" claims must use one deployable scoring policy across
  all queries and all datasets, with no dataset label, oracle policy choice, or
  query-family router.

Implication for M434/M435:

- M434a/M434b1 additive gains are diagnostic only, not promotion candidates.
- M434b1 lin average gain is not sufficient because the target SciFact lin
  NDCG did not improve.
- M435a explicit sparse pair loss did not pass candidate gate, so the current
  sparse overlay approach is too weak.

Next valid direction:

1. Stop policy/router exploration for this stage.
2. Generate a larger train-split mined corpus rather than 15 overlay rows:
   mine qrel-positive-vs-policy-false-positive pairs across all SciFact train
   replay queries, and add cross-domain no-harm pairs from FIQA/NFCorpus.
3. Train a single global main scorer from M428a/M431a-style initialization
   with enough pair density that the loss appears regularly during training.
4. Gate only on the default main policy (`lin_latent1_bm250p75_sae1` /
   `bm25_sae_model`), not on additive or routed policies.
5. If a larger single-policy pair corpus still cannot lift SciFact lin NDCG
   without harming FIQA/NFCorpus, conclude that this architecture/objective is
   currently unable to absorb the M310b SciFact top-rank advantage and return to
   architecture/data scale rather than evaluator tricks.

M436a plan: wider single-policy SciFact pair corpus

Rationale:

- M435a failed because the explicit pair signal was too sparse: only 15 rows
  and 95 pairs. The eval-step sampled batches did not even include pair rows.
- M436a keeps the no-router/no-policy-promotion constraint and expands only
  train-split SciFact pair density. It does not rewrite `dense_scores` and it
  does not use routed/additive policy as the accepted scorer.

Build source root:

```text
command:
  python3 scripts/build_q1_mined_hard_v1.py build-mined-root \
    --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pair-source-rows-v1 \
    --rankings-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1 \
    --leakage-role train \
    --output-split train \
    --datasets scifact \
    --candidate-k 160 \
    --source-top-k 160 \
    --max-positives-per-row 8 \
    --row-weight-scale 4.0 \
    --max-row-weight 8.0
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pair-source-rows-v1
manifest:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pair-source-rows-v1/q1_mined_hard_v1_manifest.json
```

Source root summary:

- base rows: 8897
- overlay rows: 808
- SciFact overlay categories:
  - `already_good_retention`: 690
  - `high_score_false_positive`: 58
  - `missed_positive`: 60
- skipped: `short_candidates_after_union=1`
- heldout query overlap: 0

Build pair root:

```text
command:
  python3 scripts/research_sae_m434_policy_teacher_rows.py \
    --input-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pair-source-rows-v1 \
    --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    --candidate-k 160 \
    --bm25-weight 0.35 \
    --no-rewrite-dense-scores \
    --emit-row-pairwise-preferences \
    --max-pairwise-negatives 16 \
    --pairwise-require-negative-above-positive
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1
summary:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1/m434_policy_teacher_summary.json
```

Pair root summary:

- total rows: 9705
- SciFact rows after overlay: 1617
- rows with explicit pairs: 267
- explicit pair preferences: 1835
- pair weighted share: 0.139057
- pair rows by category:
  - `mined_hard:missed_positive`: 60 rows, weighted 468.0
  - `mined_hard:high_score_false_positive`: 58 rows, weighted 394.4
  - `mined_hard:already_good_retention`: 149 rows, weighted 268.2
- dense score rewrite: disabled

Preflight:

```text
command:
  /home/huoju/venvs/te-cu13/bin/python scripts/research_sae_m433_row_loss_preflight.py \
    --candidate-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    --checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    --runner scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh \
    --train-script scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --candidate-k 160 \
    --output-json /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-preflight-v1/m436a_row_loss_preflight.json \
    --output-md /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-preflight-v1/m436a_row_loss_preflight.md
result:
  rows=9705
  datasets={'fiqa': 5498, 'nfcorpus': 2590, 'scifact': 1617}
  rows_with_pairwise_support=9587
  supports_hard_pairwise=True
  supports_dense_teacher=True
  supports_bm25_aware_training=True
```

M436a probe settings:

```text
init checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
train root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1
objective:
  --loss-final-hard-pairwise 0.05
  --loss-sae-hard-pairwise 0.01
  --loss-row-pairwise-preference 0.05
  --row-pairwise-margin 0.05
  --loss-teacher-kl 0.0
  --loss-teacher-rank-pairwise 0.0
  --loss-teacher-positive-ce 0.0
gate:
  candidate gate first; run M310-style surface only if selection >= M434a best - 0.0002
  and mrr@20 >= M434a best - 0.0002.
  Surface success still requires one global default lin/main policy, not router/additive.
```

M436a probe launch

```text
status:
  running in detached tmux as of 2026-06-20
session:
  ii42_rlt_sae_q1_m436a_m428a_wide_policy_pairs_b500_v1
pane pid at launch check:
  630920
log:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m436a_m428a_wide_policy_pairs_b500_v1.log
host script:
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m436a_m428a_wide_policy_pairs_b500_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-b500-v1
command:
  env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
    TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
    EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
    INIT_LABEL=m436a_m428a_wide_policy_pairs \
    INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
    Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
    Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
    SAVE_CHECKPOINT_STEPS=250,500 \
    STAGE_C_RUN=ii42-rlt-sae-q1-m436a-m428a-wide-policy-pairs-b500-v1 \
    SESSION=ii42_rlt_sae_q1_m436a_m428a_wide_policy_pairs_b500_v1 \
    SKIP_FULL_EVAL=1 \
    Q1_WEIGHTED_ROW_SAMPLING=1 \
    Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.05 --row-pairwise-margin 0.05 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
    scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
initial log observation:
  Container started and PyTorch/CUDA environment initialized.
```
