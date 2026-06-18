2026-06-17 P0d 更新：fixed-b2 TREC atom-feature crossing surface 和 anchor candidate surface 已完成，并新增可复现 anchor proxy audit。

```text
atom feature surface:
  /home/huoju/leask/runs/_macro_reports/fixed_b2_trec_crossing_atom_features_20260617/fixed_b2_trec_crossing_surface_atom_features.jsonl
  rows: 7,491

anchor candidate surface:
  /home/huoju/leask/runs/_macro_reports/fixed_b2_trec_crossing_atom_features_20260617/fixed_b2_trec_anchor_candidate_atom_features.jsonl
  rows: 5,949

anchor proxy audit:
  script: scripts/research_sae_m160_b2_anchor_proxy_audit.py
  report: /home/huoju/leask/runs/_macro_reports/fixed_b2_trec_anchor_proxy_audit_20260617/fixed_b2_trec_anchor_proxy_audit.md
```

P0d 的结论比上一轮更收窄：

```text
scifact:
  sparse fallback

nfcorpus:
  sparse fallback

trec-covid:
  raw/head-prune latent branch remains quality-positive
  but simple atom/component anchor proxies do not pass binary AG/FP with useful lift
```

关键 frontier：

```text
baseline_sparse_fusion:
  macro NDCG@10 0.637519
  macro MAP@100 0.342525
  AG/FP all pass by definition

trec_raw_latent with scifact/nfcorpus sparse fallback:
  macro NDCG@10 0.656168
  macro MAP@100 0.346301
  AG@10/20/100 0.939316 / 0.931212 / 0.946941
  FP@20/100 0.998299 / 0.998408

base100_band_prefix4:
  macro NDCG@10 0.638815
  macro MAP@100 0.343562
  AG/FP all pass
  but useful lift collapses to +0.001296 NDCG over sparse

best useful-but-unsafe simple proxy example:
  ms1_mid20_entropy23_band
  macro NDCG@10 0.650335
  macro MAP@100 0.345922
  AG@10/20/100 0.969012 / 0.959587 / 0.949533
  FP@20/100 0.998299 / 0.998408
```

Anchor recall explains why:

```text
ms2:
  load mean 38.5 docs/query
  positive recall@10/20/100 0.984 / 0.943 / 0.499
  first-positive recall 1.0
  too little AG@100 coverage

ms1:
  load mean 86.8 docs/query
  positive recall@10/20/100 1.000 / 1.000 / 0.896
  first-positive recall 1.0
  still not enough AG@100 coverage, already close to full-band load

base100:
  only proxy with positive recall@100 = 1.0
  but it is full-band protection and removes most deployable lift

separability probe:
  baseline top100 docs: 5,000
  baseline top100 qrel-positive docs: 2,766
  candidate simple predicate / pair-conjunction terms: 609
  best 1-term full-recall rule: b100, load 5,000
  best 2-term full-recall rule: b100 OR abs05, load 5,000
  best 3-term full-recall rule: abs05 OR ms1 OR sparse100&mid10, load 4,990
```

Interpretation:

```text
1. atom features are useful diagnostics, but current simple thresholds do not isolate positive-like anchors well enough.
2. head-share is not the main discriminator after head-pruned scoring; multi-source support and contribution margins have signal but not enough.
3. binary AG@100 is the dominant blocker; prefix/first-positive guards can fix FP but not AG.
4. simple full-recall positive-anchor rules collapse to near full-band protection.
5. fixed-b2 remains quality-positive and oracle-positive, but no deployable simple rule exists yet.
```

Next P0d branch:

```text
Option A:
  learned or monotonic shallow positive-anchor proxy from atom/component features,
  trained only on local dev and reported as diagnostic before any promotion use.

Option B:
  crossing-level veto over predicted protected anchors,
  with explicit counts for vetoed equal/higher-grade qrel replacements vs unjudged/zero/risk replacements.

Option C:
  if binary AG failures are overwhelmingly equal/higher-grade qrel replacements,
  open a formal graded-safe TREC-COVID gate discussion.

Still blocked:
  official BEIR15
  M207b / SAE warm-start
  32k/k96 rescue
  global latent-BM25 replacement
```

2026-06-17 更新：32k/k96 不再作为 official BEIR15 候选。32k latest 原 best fusion 是 NDCG@10 0.623533 / MAP@100 0.311994；IDF-aware TopK best fusion 只有 NDCG@10 0.624938 / MAP@100 0.307646。后续 contribution audit 的 apples-to-apples macro 也显示 raw fusion 0.623446 / 0.311979，IDF fusion 0.624991 / 0.307705。IDF TopK 把 top1% postings share 从约 0.308 降到约 0.136，并把 postings touched 降到 raw 的 34.2%，但质量没有起来，MAP 下降。这说明 32k/k96 的主要失败不是 TopK 被 high-activation broad atoms 挤占，而是 atom allocation / retrieval vocabulary formation 本身不够好。IDF-aware TopK 保留为 diagnostic / cost-control retrieval view，不作为 promotion path。

当前状态：

```text
Tier 1:
  b2_recall020_step12000
  b2_recall020_broad_step12000

Tier 2:
  m160a_simple_c6 / m160a_complex_c6
  m160a_stagea_v1_latest

Tier 3:
  m160a_broad_stageb
  m180a/m180b latest

Tier 4:
  32k/k96 latest
  cont-e3 latest

Blocked:
  32k/k96 best
  32k/k96 official BEIR15 expansion
```

32k/k96 的 next action 只保留 mechanism audit，不做 wider eval。下一步主线是 fixed-b2 noharm / query-domain gate / contribution audit；训练控制组保留 16k v1 latest；新架构优先 background/retrieval split、DF band quota、mid-tail qrel contribution objective，而不是继续扩大 latent_dim。

2026-06-17 P0 更新：fixed-b2 domain-gated policy 的质量正信号成立，但不能直接 promotion。现有 summary 中 domain-gated 规则是 `nfcorpus -> bm25_sparse_dot_score_fusion`，`scifact -> bm25_latent_bm25_sqrt_score_fusion`，`trec-covid -> bm25_latent_bm25_raw_head_prune_0p01_score_fusion`，local triad macro 为 NDCG@10 `0.661775` / MAP@100 `0.353701` / MRR@20 `0.759300` / R@100 `0.484968`。我新增了 local qrel noharm proxy：`/home/huoju/leask/runs/_macro_reports/fixed_b2_domain_gate_noharm_proxy_20260617/fixed_b2_domain_gate_noharm_proxy.md`。该 proxy 只使用 ranking row 内的 qrel-positive ids，不能替代 official pseudo/CN-T0 gate；但它显示如果以 `bm25_sparse_dot_score_fusion` 为 baseline，domain-gated b2 不满足 hard noharm：overall already_good@10/20/100 分别是 `0.938025` / `0.929923` / `0.946768`，first_positive_top20/top100 是 `0.972789` / `0.971338`。nfcorpus 因 fallback 到 sparse fusion 全部为 `1.0`；scifact 已有小幅 first-positive drift；trec-covid already_good@10/20/100 只有 `0.747989` / `0.773692` / `0.889009`。这说明 b2 的下一步不是简单 domain label gate 后扩到 official BEIR15，而是先做 noharm-preserving query/atom-level gate 或 demotion-cap：保留 trec-covid 的 latent-BM25 lift，同时保护 baseline top-k qrel positives、first-positive、pseudo 和 CN-T0。

P0 当前拆解：

```text
P0a:
  materialize fixed-b2 domain-gated / candidate policy rankings on the official gate surface.

P0b:
  run hard gate:
    already_good@10/@20/@100 = 1.0
    first_positive_top20/top100 = 1.0
    adjudicated_strong_pseudo_retention = 1.0
    CN-T0 promoted@10/@20/@100 = 0
    MAP/MRR/NDCG/R@100 deltas >= 0

P0c:
  add noharm-preserving gate variants:
    sparse fallback when first-positive/top-k positive would drift;
    demotion-cap preserving baseline top20/top100 positives;
    atom/query-level rule for trec-covid wins without broad positive displacement.

P1:
  b2 contribution audit focused on trec-covid gains and scifact first-positive regressions.

P2:
  16k v1 latest remains training/control baseline.

P3:
  32k/k96 remains mechanism autopsy only.
```

2026-06-17 P0c 第一轮结果：已新增 qrel-oracle frontier 和 trec-covid crossing audit。

```text
frontier report:
  /home/huoju/leask/runs/_macro_reports/fixed_b2_noharm_frontier_20260617/fixed_b2_noharm_frontier.md

crossing audit:
  /home/huoju/leask/runs/_macro_reports/fixed_b2_trec_crossing_audit_20260617/fixed_b2_trec_crossing_audit.md
```

P0c-0 的关键结论是：**noharm-compatible lift 存在，但简单 deployable rule 还没有找到。**

```text
baseline_sparse_fusion:
  NDCG@10 0.637519
  MAP@100 0.342525
  already_good / first_positive all pass by definition

domain_gate_raw:
  NDCG@10 0.661775
  MAP@100 0.353701
  already_good@10/20/100 0.938025 / 0.929923 / 0.946768
  first_positive_top20/top100 0.972789 / 0.971338

oracle_qrel_band_plus_firstpos_lock:
  NDCG@10 0.668816
  MAP@100 0.348981
  already_good@10/20/100 1.0 / 1.0 / 1.0
  first_positive_top20/top100 1.0 / 1.0

oracle_qrel_position_lock:
  NDCG@10 0.639692
  MAP@100 0.348072
  already_good and first_positive all 1.0
```

这说明 raw latent-BM25 的收益并不全依赖 unsafe crossing。若允许 qrel oracle 保护 baseline positives，同时保留 latent-BM25 对其他 docs 的提升，仍能得到明显 NDCG lift 和 MAP lift。因此 P0c 值得继续。但 deployable 规则还没过：

```text
deploy_full_band_membership:
  already_good all 1.0
  first_positive_top20/top100 0.977891 / 0.972930
  fail

deploy_rankcap_t10d0_t20d2:
  already_good all 1.0
  first_positive_top20/top100 0.994898 / 0.988854
  fail

deploy_lambda_0p01:
  first_positive top20/top100 1.0
  already_good@10/20/100 0.999354 / 0.999570 / 1.0
  still fail, and lift is tiny

deploy_entry_veto_20_100:
  retains most quality
  NDCG@10 0.660457 / MAP@100 0.353803
  but already_good still fails
```

所以下一步不能只做 global lambda、entry-veto、或 coarse demotion cap。需要 query/crossing-level gate：只 veto 会伤 already_good/first-positive 的具体 crossing，同时允许 qrel-positive/likely-positive crossing 保留。

trec-covid crossing audit 解释了为什么简单 cap 难：raw policy 的 lost already_good 大多被 qrel-positive 替换，而不是纯坏 doc 替换。

```text
@10 lost positives:
  lost grade1: 22
  lost grade2: 72
  event has_equal_grade_replacement: 74
  event has_higher_grade_replacement: 18
  event only_judged_zero_or_unjudged: 1
  event only_unjudged: 1

@20 lost positives:
  lost grade1: 40
  lost grade2: 120
  event has_equal_grade_replacement: 118
  event has_higher_grade_replacement: 39
  event only_unjudged: 3

@100 lost positives:
  lost grade1: 101
  lost grade2: 206
  event has_equal_grade_replacement: 200
  event has_higher_grade_replacement: 97
  unsafe-only style events remain small but nonzero.
```

Interpretation:

```text
TREC-COVID latent-BM25 is often replacing qrel-positive with equal/higher-grade qrel-positive.
This explains why average NDCG/MAP improves while binary already_good fails.
But current hard gate still treats any baseline positive demotion past the cutoff as fail.
Therefore raw domain gate remains non-deployable.
```

Next P0c should focus on:

```text
1. crossing-level veto/cap rather than query-wide fallback;
2. features that distinguish qrel-positive-like crossing from unjudged/zero/CN-T0 crossing;
3. atom contribution audit for the small unsafe-only crossing set and first-positive failures;
4. full row-level surface before any official BEIR15 expansion.
```

2026-06-17 P0c-1 更新：frontier 脚本现在接入了 local `quality_qrels.json` 的 graded qrels，并新增了 oracle decomposition 与第一版 crossing surface。

```text
crossing surface:
  /home/huoju/leask/runs/_macro_reports/fixed_b2_trec_crossing_audit_20260617/fixed_b2_trec_crossing_surface.jsonl
  rows: 7,491
  fields:
    query_id / old_doc_id / new_doc_id
    old/new baseline rank
    old/new raw policy rank
    old/new oracle rank
    old/new qrel grade
    crossing relation/type
    score_features for bm25, sparse_dot, latent_bm25, fusion scores
    atom_features currently deferred
```

Oracle decomposition:

```text
oracle_firstpos_only:
  NDCG@10 0.658452
  MAP@100 0.346432
  first_positive top20/top100 1.0
  already_good still fails

oracle_unsafe_only:
  NDCG@10 0.662842
  MAP@100 0.353859
  barely improves hard noharm

oracle_firstpos_plus_unsafe:
  NDCG@10 0.658876
  MAP@100 0.346518
  first_positive pass
  already_good still fails

oracle_binary_already_good_only:
  same as qrel band membership
  NDCG@10 0.673692
  MAP@100 0.356338
  already_good pass
  first_positive still fails

oracle_qrel_band_plus_firstpos_lock:
  NDCG@10 0.668816
  MAP@100 0.348981
  already_good + first_positive all pass
```

Interpretation:

```text
Only vetoing unsafe-only crossings is not enough.
Only locking first-positive is not enough.
The binary hard-gate gap is mostly baseline qrel-positive cutoff retention,
not just a few unsafe-only or first-positive cases.
```

First deployable crossing/proxy attempts:

```text
deploy_crossing_veto_weak_v0:
  NDCG@10 0.661862
  MAP@100 0.353765
  AG@10/20/100 0.945126 / 0.931642 / 0.946768
  FP@20/100 0.974490 / 0.972930

deploy_crossing_veto_weak_plus_top1:
  NDCG@10 0.656093
  MAP@100 0.348470
  AG still fails
  FP still fails overall

deploy_crossing_veto_weak_plus_multisource:
  NDCG@10 0.658155
  MAP@100 0.348224
  AG still fails
  FP still fails overall
```

Weak-support crossing veto is directionally useful but insufficient. It preserves almost all raw quality while slightly improving already_good, so support/risk features have signal. But it does not approximate the oracle. The next rule must use the crossing surface more directly, likely with:

```text
binary cutoff protection proxy:
  detect baseline qrel-positive-like docs near top10/top20/top100 boundaries,
  not just weak new-doc support.

first-positive proxy:
  handle scifact + trec separately;
  top1/multisource locks fixed trec first-positive but not all overall failures.

atom contribution audit:
  fill atom_features for crossing_surface rows,
  especially unsafe-only, judged_zero, unjudged, and first-positive-demoted rows.
```

---

我的判断是：这轮结果说明 pooled SAE 里已经有“latent vocabulary”雏形，但以前的 sparse dot scorer 把它当成普通 embedding coordinate 来用，所以高 DF broad atoms、activation magnitude、doc latent length 这些因素没有被正确校准。Latent-BM25 有效，是因为它把这些因素重新解释成 classical sparse retrieval 里的 DF / IDF / tf saturation / length normalization 问题。

更进一步，这个发现对训练和架构的含义是：下一代 SAE 不应只追求 reconstruction 或 retrieval proxy，而应追求 BM25-readiness：atom 要有可用的 DF 分布、可控的 head、稳定的 activation scale、足够的 narrow / lexical / discriminative atoms，以及不会通过 fanout 换指标。


---

1. 为什么这样做有效

你这轮 fixed-SAE audit 没有训练 checkpoint，只是重算 sparse activations 并改变 scorer/index policy；b2 的 best latent-BM25 policy 相比原 baseline_bm25_sae_score_fusion，NDCG@10 提升 +0.022539，MAP@100 提升 +0.009470，d0/d7 也有较小正信号，m200 信号很弱。 这说明提升不是来自 SAE geometry 变好，而是来自 score operator 更适合这些 atoms。

论文的核心观点也正是这个：dense retriever 内部存在可被 SAE 提取的 sparse、indexable、近似 Zipfian latent vocabulary；这些 sparse features 可以直接用 BM25，而不需要 sparse retrieval supervision。论文还明确说 dense retriever 的默认 scoring interface 不一定暴露了全部 retrieval-relevant structure。

对你的 pooled SAE 来说，机制可以拆成四个。

1.1 sparse dot 错把 atom 当“等价坐标”

原始 scorer 是：

score(q, d) = sum_a q_a * d_a

这隐含几个假设：

所有 atom 的 prior 一样；
high-DF atom 和 rare atom 一样值得贡献；
activation magnitude 可直接相乘；
doc 激活很多 broad atoms 不需要惩罚；
重复 / 强激活应该线性增加贡献。

这些假设对 reconstruction SAE 不自然。SAE activation 主要是为了重构 embedding，不是为了直接成为 retrieval weight。M160 audit 明确说，旧 sparse dot 把 atom 当普通 embedding coordinate；Latent-BM25 则把 atom id 当 term id，把 doc activation 当 tf proxy，把 atom DF 当 df，再用 BM25 的 IDF / saturation / length normalization。

1.2 BM25 给 high-DF / broad atom 加了“先验惩罚”

b2 的 DF 分布不是均匀的：trec-covid 上 DF Gini = 0.828244，top 1% atoms 占 25.4461% postings；scifact 和 nfcorpus 的 top 1% postings share 分别是 17.2652% 和 19.1921%。

这说明很多 atom 是“latent stopword / broad topic background”。在 sparse dot 下，这些 atom 仍然能大量贡献分数，因为它们会出现在很多 document postings 里。BM25 的 IDF 和 head-prune 则把它们降权或删除。trec-covid 上，sparse_dot NDCG@10 = 0.724595，latent_bm25_head_prune_0p01 NDCG@10 = 0.787140，BM25 + latent_bm25_head_prune_0p01 NDCG@10 = 0.813128，正好对应 high-DF head 更集中、prune 更有效。

1.3 saturation 抑制了 activation magnitude 的过强线性效应

你的实现里 doc-side weight 是：

tf = activation_transform(d_a)
dl = sum(tf over active doc atoms)
avgdl = mean(dl over docs)
norm = k1 * (1 - b + b * dl / avgdl)
w(d, a) = idf(a) * tf * (k1 + 1) / (tf + norm)

检索时 query vector 仍沿用 SAE query activations，但 doc vector 替换成 BM25-style doc weights。

这比 sparse dot 多了两个关键控制：

activation_transform:
  raw / sqrt / log1p / binary_doc

tf saturation:
  activation 变大时，贡献不是无限线性增长。

这解释了为什么 atom_idf_dot 不是主要答案。单纯给 doc atom 乘 IDF，macro NDCG 反而从 0.614583 降到 0.608434；而加入 BM25 saturation/head-prune 后，macro NDCG 明显升到 0.635974，fusion 后到 0.658250。

也就是说，问题不是“缺 IDF”这么简单，而是 raw activation magnitude 本身没有 retrieval calibration。

1.4 length normalization 把“broad document”惩罚进来了

pooled SAE 没有真实 token-level tf，但它仍然有一个 latent length：

dl = sum(tf over active doc atoms)

这个量大致表示 document 在 SAE vocabulary 里激活了多少、激活得多强。高 latent length 的 doc 往往是 broad / multi-topic / generic candidate，容易和很多 query 重叠。BM25 的 b 项会抑制这种 broadness。

论文也指出，BM25 的结构机制——term-frequency saturation、document-length normalization、IDF-based downweighting——可以从自然语言词项迁移到 latent features，只要这些 sparse features 有有意义的 collection frequency、magnitude 和 length。


---

2. 这个现象说明了什么

2.1 b2 atoms 不是坏的，旧 scorer 有 mismatch

M160 audit 的结论已经很直接：latent_bm25_raw_head_prune_0p01 是清楚的改进信号；改进主要来自 BM25 saturation / length normalization 抑制 activation magnitude 的线性过强影响，以及 head-atom pruning 删除高 DF 泛化 atoms；同时 nfcorpus 上 sparse dot 仍最好，因此不能全局替换。

所以现在对 b2 的正确解释是：

b2 SAE 已经学到了一批可倒排、可统计 DF、可 BM25 scoring 的 latent atoms。
但 sparse dot 没有正确使用这些 atoms。

这和之前 M207b-1 的失败有本质区别。M207b-1 是 geometry update 后 top-rank safety fail；这轮是 fixed-SAE scoring 改进，没有动 checkpoint。报告最后也明确说，证据仍是 score-policy evidence，不是 SAE-geometry evidence，没有 checkpoint 被训练或更新。

2.2 “term-like” 不等于“lexical”

这里的 atom 不一定是词面 term。论文把 latent features 分成 lexical、narrow semantic、broad topical 三类，并指出 latent vocabulary 是一种 lexical/semantic hybrid；这对你当前项目很重要，因为 CN-T0/NFCorpus 里的 entity confusion、broad topic overlap、qrel weak 都正是 broad semantic atom 容易出问题的地方。

对 pooled SAE，更准确的说法是：

atom 是 latent evidence unit，
不是 lexical token，
但它可以拥有类似 term 的 collection statistics。

因此 BM25 有效不是因为 atom 变成了词，而是因为：

atom 有 DF；
atom 有 head/tail；
atom 有 activation magnitude；
doc 有 latent length；
query/doc 有 sparse overlap。

这已经足够让 BM25 的结构性假设部分成立。

2.3 不同 checkpoint 的差异说明“BM25-readiness”是可训练目标

b2 的收益强，d0/d7 有弱信号，m200 很弱。m200 的 DF Gini = 0.532439，top1% postings share 只有 0.113075，明显比 b2 更平；m200 的 best policy 又是 binary_doc，说明它的 activation magnitude 不太可信，presence 比 value 更稳定。

这说明 checkpoint 之间有一个之前没显式优化过的性质：

BM25-readiness =
  atom DF 分布是否足够 term-like，
  head 是否可控，
  activation magnitude 是否可 saturation，
  doc latent length 是否有意义，
  BM25 scorer 是否强于 sparse dot。

这应该成为新的 Stage-A / Stage-B checkpoint selection criterion。

2.4 这个现象也解释了为什么不能只做 retrieval loss

项目历史已经多次说明：SAE sparse geometry 可以被训练移动，但 compression 与 noharm 冲突真实存在；A2 能提高 retrieval proxy / dense-positive preservation，但主要靠更高 postings 和 accumulator，iso-cost 后不成立。

这轮 Latent-BM25 结果说明：有些收益可以不通过 geometry mutation 获得，而是通过 scorer/index policy 获得。这会改变训练优先级：

先训练出 BM25-ready atom vocabulary；
再用 scorer / gate / head-prune 使用它；
最后才考虑把 supervised signal 写回 SAE。


---

3. 如何基于这个发现训练更好的 SAE

我建议把下一代 pooled SAE 目标从：

reconstruction + sparse top-k + retrieval proxy

改成：

reconstruction + sparse top-k
+ BM25-readiness
+ cost/readiness
+ noharm-readiness

3.1 新的 checkpoint selection：BM25-readiness gate

每个 Stage-A checkpoint 除 reconstruction loss 外，必须输出：

reconstruction_loss
live_atom_count
dead_atom_ratio
doc_active_count
query_active_count
DF Gini
Zipf slope / Zipf R²
top0.1% postings share
top1% postings share
max_df_ratio
BM25-vs-dot dev gap
head-prune robustness
binary-vs-value gap
postings / accumulator budget

关键 selection metric：

BM25-vs-dot dev gap > 0

也就是：

latent_bm25 over same atoms
  should outperform sparse_dot over same atoms.

如果一个 checkpoint 上 dot 仍然强于 BM25，说明它更像 distributed semantic coordinate，不像 latent vocabulary。m200 就接近这种情况：它有很弱的 latent-BM25 signal，但不是主 candidate。

3.2 不要把 DF 分布压平，要抑制极端 head

训练目标不应该让所有 atom 使用频率均匀。BM25 需要 heavy-tail / Zipf-like distribution。目标是：

允许自然 head；
压制 saturated stop-atom；
减少 dead atoms；
让 broad atoms 不支配 postings；
让 tail / mid-tail atoms 有足够覆盖。

可以加一个温和 regularizer：

L_head =
  mean_a max(0, df_ratio_ema(a) - τ_head)^2

但只惩罚非常高 DF 的 atoms，例如：

df_ratio > 0.20 或 0.30

不要惩罚正常 high-frequency semantic atoms。否则会把 useful broad domain feature 也打掉。

再加一个 dead atom / usage floor：

L_dead =
  mean_a max(0, τ_min - usage_ema(a))^2

这个目标不是让 usage 均匀，而是防止大量 atoms 永远不参与检索。

3.3 把 reconstruction-only atoms 和 retrieval atoms 分开

这是我认为最有价值的架构改进。

现在一个 atom 同时承担两件事：

reconstruct embedding
contribute retrieval score

但 high-DF background atoms 对 reconstruction 可能有用，对 retrieval 排序却有害。解决方式是引入 background/retrieval split：

SAE code = z_bg + z_ret

z_bg:
  可用于 decoder reconstruction；
  不进入 postings，或进入 postings 但 score weight = 0 / very low；
  主要吸收 high-DF background / domain style / generic semantic mass。

z_ret:
  用于 reconstruction；
  也进入 inverted index；
  需要满足 BM25-readiness。

训练仍然是 reconstruction-first，但 index build 只 materialize z_ret。这样可以让 SAE 不必为了 retrieval 把所有 background signal 都挤进可评分 atoms。

实现上可以先不用复杂架构，只做一个 posthoc rule：

if atom_df_ratio > τ_bg:
    mark as reconstruction-only / no-score atom

如果效果稳定，再做真正架构：

K_total = 96
K_bg    = 16 or 24
K_ret   = 72 or 80

TopK_bg:
  allowed to select high-DF atoms for reconstruction

TopK_ret:
  selected with activation * idf^α
  materialized into postings

这比“全局 head-prune”更干净，因为它在训练/encoding 阶段就承认了：有些 atoms 是 background，不该承担 ranking。

3.4 使用 IDF-aware TopK selection，而不是 raw activation TopK

当前 active_k=96 是按 activation 选 atom。这个会偏向 high-activation broad atoms。可以测试一个 retrieval view：

select_score_doc(a) = activation(a) * idf(a)^α
select_score_query(a) = activation(a) * idf(a)^β

其中：

α ∈ {0.25, 0.5, 0.75, 1.0}
β ∈ {0.5, 1.0}

注意不要直接替换 reconstruction TopK。更稳的设计是双 view：

reconstruction view:
  raw TopK for decoder

retrieval/index view:
  IDF-aware TopK for postings

如果想保持单 view，也可以用 quota：

K = 96
max_head_atoms = 8 or 12
min_mid_tail_atoms = 48
remaining by raw activation

这会直接降低 postings fanout，同时保留 high-IDF / discriminative atoms。

3.5 训练 activation scale，让 value 可用

m200 上 binary_doc 最好，说明 activation magnitude 不稳定：presence 有信号，value 反而可能污染。

这给训练一个明确方向：

support quality 和 value calibration 要分开评估。

但不要回到 B2/B3 的 gate/value 完全分离，因为历史上 B2/B3 显著低于 B0，可能破坏 tied support/value inductive bias。

更稳的方式是保留 B0 / tied TopK，但对 retrieval value 做单调校准：

retrieval_value(a) =
  log1p(raw_activation(a))

or

retrieval_value(a) =
  sqrt(raw_activation(a))

or

retrieval_value(a) =
  min(raw_activation(a), cap_a)

然后把 calibration 纳入 checkpoint selection：

if binary_doc > raw/sqrt/log1p:
    support is useful but value is not calibrated;
    train activation scale / clipping.

if sqrt/log1p > binary_doc:
    value carries useful strength signal;
    keep saturation scorer.

3.6 加大 dictionary 以拆分 broad atoms

如果 broad topical atoms 过多，可能是 latent dimension 不够或 active budget 太小，导致多个 narrow concepts 被压到同一个 high-DF atom。下一步 Stage-A-Pooled-LT 可以扫：

latent_dim:
  current
  16k
  32k
  64k

active_k:
  64
  96
  128

判断标准不是只看 reconstruction，而是看：

top1% postings share 是否下降到可控范围；
DF Gini / Zipf slope 是否合理；
BM25-vs-dot gap 是否扩大；
nfcorpus 是否不崩；
trec-covid head-prune 是否仍有效但不依赖过强 prune；
postings 是否不超预算。

如果增大 dictionary 后 high-DF broad atoms 被拆成 mid-DF narrower atoms，BM25-readiness 应该上升。


---

4. 更好的架构候选

我会把架构实验分成四类，不建议一上来做复杂 neural scorer。

A. B0-LT：B0 TopK + BM25-readiness selection

encoder:
  same B0 Linear TopK SAE

training:
  reconstruction only
  optional dead/head usage regularizer

index:
  latent-BM25 doc weights
  head atom list
  query/domain gate

selection:
  checkpoint picked by BM25-vs-dot gap + DF stats

这是最低风险版本。它回答：

只改 checkpoint selection，是否能训练出比 b2 更 BM25-ready 的 pooled SAE？

B. B0-IDFTopK：IDF-aware retrieval view

raw_code = SAE(x)

recon_code:
  topK(raw_activation)

retrieval_code:
  topK(raw_activation * idf_ema^α)

decoder 用 recon_code，index 用 retrieval_code。这避免让 reconstruction loss 被 IDF selection 破坏。

C. B0-BGRET：background / retrieval atom split

latent atoms:
  background atoms:
    high-DF allowed
    reconstruction only
    no retrieval score

  retrieval atoms:
    BM25-ready
    materialized to postings

这个架构直接解决当前核心冲突：

reconstruction wants broad atoms;
retrieval ranking dislikes broad atoms.

D. B0-CalibratedValue：support tied, value monotonic calibrated

support:
  TopK(raw encoder logits)

value for decoder:
  raw activation

value for retrieval:
  calibrated activation = sqrt/log1p/capped/binary

这适合 m200 这种 binary_doc 强于 value scorer 的情况。它保留 support/value tied inductive bias，不重复 B2/B3 的失败路径。


---

5. 必须做的机制验证实验

在训练新 SAE 前，建议先用 b2 做完机制验证。否则很容易把 scorer artifact 当成 representation improvement。

5.1 BM25 component ablation

对同一批 atoms 跑：

S0 sparse_dot
S1 idf_only
S2 saturation_only, idf=1, b=0
S3 idf + saturation, b=0
S4 length_norm_only, idf=1
S5 idf + length_norm, no saturation
S6 full_BM25
S7 full_BM25 + high_DF_head_prune
S8 full_BM25 + random_prune_same_count
S9 full_BM25 + shuffled_IDF
S10 full_BM25 + shuffled_doc_length

判断：

S7 >> S8:
  high-DF head atoms 确实有害，不是 prune 数量本身有效。

S6 >> S9:
  atom DF 统计有真实 retrieval 意义。

S6 >> S10:
  latent doc length 有真实意义。

S3 ~ S6:
  length normalization 不关键。

S6 >> S3:
  broad document penalty 是关键收益来源。

5.2 atom contribution decomposition

对每个 top-rank gain/loss query 输出：

query_id
positive_doc
intruder_doc
baseline ranks
policy ranks
top contributing atoms under sparse_dot
top contributing atoms under latent_BM25
atom_df
atom_idf
atom_head_rank
atom_activation_q
atom_activation_doc
atom_category_proxy
crossing_reason

crossing_reason 至少分：

HEAD_DF_STOP_ATOM
BROAD_TOPICAL_ATOM
ENTITY_CONFUSION_ATOM
LEXICAL_ANCHOR_MISSING
NARROW_SEMANTIC_MATCH
DOC_LENGTH_BIAS
VALUE_SCALE_ERROR
UNKNOWN

这一步能直接回答“BM25 到底救了什么”。

5.3 query-level gate，不要只用 domain-gate

domain-gated rule 很有价值：报告里 explicit domain-gated rule 达到 NDCG@10 0.661775、MAP@100 0.353701，比原 BM25+SAE 分别高 +0.024042 和 +0.011059，并保留 nfcorpus sparse fallback。

但最终不应依赖 dataset label。应该转成 query-level features：

query_head_fanout_share_top0.5/top1
query_head_weight_mass_top0.5/top1
score_head_contribution_share@20
nonhead_count_after_prune
weighted_query_idf
latent_length_of_top_docs
sparse_dot_top1_margin
BM25_lexical_margin

policy 可以先是规则：

if nonhead_count_after_prune < 8:
    fallback to BM25 + sparse_dot

elif score_head_contribution_share@20 high:
    use latent_BM25 + head_prune_0p005

elif query_head_fanout_share high:
    use latent_BM25 + head_prune_0p005

elif query looks nfcorpus-like / broad biomedical:
    fallback to sparse_dot or BM25+sparse_dot

else:
    use latent_BM25_sqrt


---

6. 训练路线建议

Stage-A-Pooled-LT-v1：不加 retrieval loss，只重训 reconstruction SAE

目标：

训练出更 BM25-ready 的 pooled atoms。

配置：

base:
  frozen dense embedding model

input:
  pooled document/query embeddings

architecture:
  B0 Linear TopK SAE

latent_dim:
  current, 16k, 32k, 64k

active_k:
  64, 96, 128

loss:
  reconstruction only
  optional dead_atom_penalty
  optional extreme_head_penalty
  optional activation_scale_penalty

selection：

must pass:
  reconstruction not worse beyond tolerance
  live atoms high enough
  dead atoms controlled
  postings within budget

must improve:
  BM25-vs-dot dev gap
  head-prune robustness
  noharm-ready macro metrics
  DF/Zipf readiness

must not fail:
  nfcorpus-like fallback
  CN-T0 stress
  already_good
  strong pseudo retention

Stage-A-Pooled-LT-v2：加入 collection-stat regularizers

只在 v1 证明有空间后加：

L = L_reconstruction
  + λ_dead * L_dead
  + λ_head * L_extreme_head
  + λ_budget * L_active_budget
  + λ_scale * L_activation_scale

不要加入 qrel pairwise loss。原因是项目历史已经显示 raw non-qrel 不能当 negative，qrel incompleteness 会污染训练；CN-T2 虽有窄口径规模，但 training_enabled 仍为 false，因为 deployable noharm gate 未过。

Stage-A-Pooled-LT-v3：background/retrieval split

如果 v2 中 high-DF head 仍然是主要污染源，再做：

B0-BGRET:
  K_bg = 16 / 24
  K_ret = 72 / 80
  bg atoms reconstruction-only
  ret atoms indexed/scored

selection：

ret_top1% postings share drops
BM25-vs-dot gap increases
reconstruction remains acceptable
postings does not rise
head-prune dependency weakens

理想结果不是“不需要 head atoms”，而是：

head atoms 可以帮助 reconstruction，
但不会污染 retrieval score。

Stage-B：只训练 scorer/gate，不训练 SAE

在新 Stage-A checkpoint 固定后，先训练或调参：

BM25 k1/b
activation transform
head-prune threshold
query gate thresholds
fusion weights

这些必须在 train/dev 上定，heldout 只 final gate。gate 文档也明确要求 fixed-SAE score-policy 必须保护 already_good、first-positive、strong pseudo、CN-T0，并保证主要 metrics 不回退；任何 SAE mutation/writeback 还要额外报告 postings、DF concentration、active atom count、score drift、positive/intruder margin 等。

Stage-C：最后才考虑 SAE mutation

只有当 fixed-SAE score-policy 已经通过 noharm 后，才考虑把一部分 signal 写回 SAE。即便 M207a 找到 deployable noharm-safe policy，也不代表 SAE warm-start 一定成功，因为训练可能重新引入 postings、DF concentration、positive/intruder margin 或 already_good 损伤；项目文档也要求先做 no-update loss audit，再小步 warm-start。


---

7. 这个发现对 M207b 的影响

它不支持马上恢复 M207b。

正确变化是：

旧问题:
  如何训练 SAE 让 R@100 提升且 noharm pass？

新问题:
  能否训练出更 BM25-ready 的 SAE atoms，
  让 fixed scorer/gate 获得 noharm-compatible top-rank lift？

M207b-1 的问题是 geometry update 立即引发 top-rank regression；而这轮 b2 latent-BM25 是 no-update score-policy。两者不能混为一谈。当前更合理的路线是：

1. 固定 b2，完成 full noharm audit。
2. 做 query-level head gate。
3. 做 atom contribution decomposition。
4. 用 BM25-readiness 重新训练 Stage-A-Pooled-LT。
5. 只有 fixed policy 通过后，再考虑 very small warm-start。


---

8. 我会优先做的实验清单

Experiment 1：BM25-readiness dashboard

对所有 checkpoint 输出：

BM25-vs-dot gap
IDF-only gap
saturation-only gap
length-norm gap
random-prune control
shuffled-IDF control
top1% postings share
Zipf slope/R²
binary-vs-value gap

目的：

把“好 SAE”定义从 reconstruction/retrieval proxy 改成 BM25-ready latent vocabulary。

Experiment 2：b2 atom failure taxonomy

重点审计：

trec-covid gains
nfcorpus regressions
scifact head-prune vs sqrt difference

输出：

哪些 atom 被 prune 后 positive 上升？
哪些 atom 被 prune 后 positive 丢失？
high-DF atoms 是 broad topical、entity confusion，还是 domain background？

Experiment 3：IDF-aware retrieval TopK

不重训，先 posthoc：

doc/query retrieval active set =
  topK(activation * idf^α)

α:
  0, 0.25, 0.5, 0.75, 1.0

head quota:
  max_head_atoms ∈ {4, 8, 12, 16}

如果 posthoc 有效，再进训练。

Experiment 4：Stage-A-Pooled-LT-v1

B0 TopK SAE
latent_dim: current / 32k / 64k
active_k: 64 / 96 / 128
loss: reconstruction only
selection: BM25-readiness + noharm proxy

Experiment 5：background/retrieval split

K_bg/K_ret:
  16/80
  24/72
  32/64

bg atoms:
  decoder only

ret atoms:
  postings + BM25

观察：

does reconstruction stay stable?
does head-prune sweet spot shrink?
does CN-T0 promotion reduce?
does nfcorpus fallback rate reduce?


---

9. 最核心的结论

这轮实验的含义不是：

BM25 后处理偶然涨分。

而是：

pooled SAE 已经学到部分 latent term vocabulary；
当前 sparse dot scorer 没有正确利用它；
retrieval failure 的一部分来自 scoring/interface mismatch，
而不是 representation 完全失败。

因此，下一代 SAE 的目标应该是：

训练一个低成本 pooled SAE，
它的 atoms 不只是能重构 embedding，
还要形成 BM25-ready collection statistics。

具体落点是：

1. checkpoint selection 加 BM25-vs-dot gap；
2. 训练时控制 extreme head / dead atoms / activation scale；
3. 架构上允许 reconstruction-only background atoms；
4. retrieval view 使用 IDF-aware TopK 或 head quota；
5. scorer 保持 latent-BM25 + head-prune + query gate；
6. 所有收益必须过 already_good / first-positive / pseudo / CN-T0 gate。

这比直接重启 M207b 更符合现在的证据。


---

2026-06-17 P0c-2 更新：新增 scifact-fallback / trec-only deployable variants，结果进一步确认：**noharm-compatible lift 存在，但 score/rank-only deployable rule 还没有学到 oracle crossing。**

更新后的 frontier report：

```text
/home/huoju/leask/runs/_macro_reports/fixed_b2_noharm_frontier_20260617/fixed_b2_noharm_frontier.md
```

新增策略把 `nfcorpus` 和 `scifact` 都回退到 `bm25_sparse_dot_score_fusion`，只在 `trec-covid` 上尝试 latent-BM25 crossing rule。原因是上一轮 failure examples 显示，full-band / rankcap 后剩余 first-positive fail 主要来自 scifact；scifact latent branch 虽然提高平均 NDCG/MAP，但 noharm oracle 后几乎退回 sparse baseline，因此不应作为 P0c 主 candidate。

关键结果：

```text
baseline_sparse_fusion:
  NDCG@10 0.637519
  MAP@100 0.342525
  AG/FP all pass

deploy_sparse_scifact_trec_raw:
  NDCG@10 0.656168
  MAP@100 0.346301
  FP@20/100 0.998299 / 0.998408
  AG@10/20/100 0.939316 / 0.931212 / 0.946941

deploy_sparse_scifact_trec_entry_veto_prefix4:
  NDCG@10 0.647149
  MAP@100 0.346108
  FP@20/100 1.0 / 1.0
  AG@10/20/100 0.953518 / 0.936371 / 0.946941

deploy_sparse_scifact_trec_full_band_prefix4:
  NDCG@10 0.638752
  MAP@100 0.343559
  AG@10/20/100 1.0 / 1.0 / 1.0
  FP@20/100 1.0 / 1.0
```

Interpretation：

```text
1. scifact fallback is correct for P0c.
   It removes almost all global first-positive failures.

2. trec-only entry/weak crossing veto preserves useful quality
   but still fails binary already_good, especially AG@100.

3. full-band + prefix4 is a hard-pass deployable lower bound,
   but macro NDCG lift is only +0.001233 and therefore not a promotion candidate.

4. score/rank-only features are not enough:
   if we protect enough baseline docs to pass binary hard gate,
   the trec lift mostly collapses;
   if we preserve lift, AG remains far below 1.0.
```

This updates P0c status:

```text
fixed-b2 latent-BM25:
  quality signal: strong
  qrel-oracle noharm-compatible lift: positive
  scifact branch: fallback to sparse for P0c
  trec score/rank-only deployable rules: insufficient
  conservative hard-pass floor: exists but not promotable
  next bottleneck: atom-feature crossing rule
```

Next P0c step should fill `atom_features` in:

```text
/home/huoju/leask/runs/_macro_reports/fixed_b2_trec_crossing_audit_20260617/fixed_b2_trec_crossing_surface.jsonl
```

Implementation stub added:

```text
scripts/research_sae_m160_b2_crossing_atom_features.py
```

It enriches each `(query, old_doc, new_doc, crossing)` row with:

```text
support ranks/scores:
  bm25
  sparse_dot
  latent_bm25_raw_head_prune_0p01
  sparse fusion
  trec raw latent fusion

atom contribution summaries:
  sparse_dot
  latent_full_bm25
  latent_headprune_bm25

atom bands:
  head_0p1
  head_1
  mid_high
  mid
  tail

per-doc/query summaries:
  head/mid/tail mass share
  pruned mass share
  contribution entropy
  top atom concentration
  multi-source support
  latent-only promotion flag
```

Full run should wait until the current `hotpotqa` dense streaming eval is done, then run inside the NVIDIA/PyTorch container, not host Python:

```bash
docker run --rm --gpus all --ipc=host \
  -v /home/huoju:/home/huoju \
  -w /home/huoju/Work/II-42-dev \
  nvcr.io/nvidia/pytorch:26.03-py3 \
  bash -lc 'set -euo pipefail; PYTHONPATH=scripts python3 scripts/research_sae_m160_b2_crossing_atom_features.py'
```

Priority rows:

```text
1. first_positive_demoted rows for trec q12/q33-style failures
2. qrel_replaced_by_unjudged / judged_zero crossing rows at @10/@20
3. oracle_restores_old_at_cutoff = true and oracle_keeps_new_at_cutoff = false
4. rows where entry/weak veto did not fire but AG fails
```

Required atom/query features:

```text
old/new top contribution atoms under:
  sparse_dot
  latent_bm25_raw_head_prune_0p01

summary features:
  top1 contribution df_ratio
  top3 contribution share
  head_df contribution share
  mid_df contribution share
  narrow_df contribution share
  new_minus_old latent contribution margin
  new support mostly broad/head vs mid/narrow
  old useful broad-anchor dependency
```

The decision point after atom-feature surface:

```text
If atom-risk rule can reach:
  AG/FP all 1.0
  NDCG@10 >= baseline + 0.010
  MAP@100 >= baseline
then proceed to full pseudo/CN-T0 row-level surface.

If not:
  fixed-b2 remains a positive diagnostic scorer,
  but not an official BEIR15 candidate.
```
