RLT-SAE-Q1：质量上限探索版

0. 版本定位

RLT-SAE-Q1 的目标需要改成：

在公平训练阶段对齐的前提下，验证新的 RLT-SAE pretrain 是否能产生更高质量上限。

它不是：

fresh Stage-A pretrain 直接超过 simple_c6

而是：

new Stage-A
  -> no-update scorer audit
  -> identical Stage-B continuation
  -> full Stage-B / scorer / gate
  -> 再正式对比 simple_c6

simple_c6 仍然是最终质量目标线，但不是 early Stage-A 的淘汰线。原因是 simple_c6 已经从 clean broad Stage-B checkpoint 初始化，并经过 C6 official dense-miss rows 上 9000 steps 的 multi-positive CE 训练；它不是一个可直接和 fresh pretrain 对比的同阶段 checkpoint。报告中也明确指出，simple_c6 的实际目标是固定 fusion 下的 CE_multi(final_score, qrels)，并且它的 MRR/MAP、SAE-only R@100、SAE@1000 ceiling 和 geometry probe 都是多段训练后的结果。

因此，Q1 的正确主问题是：

新的 RLT-SAE Stage-A 是否比旧 Stage-A / broad-init precursor 更好？
新的 Stage-A 在相同 Stage-B 预算下是否比旧 init 学得更快、更稳？
新的 Stage-A + full Stage-B 是否最终超过 simple_c6？

这个设定也符合 probe 总结中的结论：Stage-A init 不能替代 broad Stage-B initializer；Stage-B/C6 是把潜在 coverage 压缩成可用 top100 retrieval geometry 的关键。


---

1. RLT-SAE-Q1 的核心目标

1.1 主目标

最大化检索质量上限，同时保证实验比较公平。

质量优先级：

1. MRR@20 / NDCG@10 / MAP@100
2. R@100
3. latent-only / SAE-only R@100、R@1000
4. first-positive@10/@20/@100
5. per-domain robustness
6. noharm / entity-confusion / broad-topic safety
7. atom-level interpretability

暂时不作为优化目标：

postings
QD-FLOPs
latency
index size
block/superblock replay
query-time cost
serving-side pruning

这些指标可以记录，但不能在 Q1 early 阶段作为 stop condition。Q1 的作用是先判断质量上限，不是做低成本产品候选。

1.2 与 simple_c6 的关系

simple_c6 在 Q1 里有三个角色：

1. final target line
2. training recipe reference
3. full-pipeline promotion baseline

它不再是：

Stage-A early checkpoint 的直接比较对象

也就是说：

new Stage-A < simple_c6

不能说明新路线失败；只有：

new Stage-A + matched Stage-B full budget < old init + matched Stage-B full budget

才说明新 pretrain 没有带来有效增益。


---

2. 公平比较框架

Q1 必须采用四层比较。

Level 0：Stage-A matched comparison

回答：

新的 pretrain 是否产生了更好的 latent geometry？

比较对象：

new RLT-SAE Stage-A
old Stage-A checkpoint
broad Stage-B initializer 的前置版本
同训练步数 / 同样本量的旧 pretrain
random / weak initialization baseline

不和 simple_c6 硬比。

主要指标：

latent-only R@1000
latent-only R@100
dense-hit miss
positive-negative shared atom margin
local continuity
dead atom ratio
usage balance
DF histogram
IDF effective range
top1/top5/top10% atom concentration
domain-wise atom distribution
first-positive candidate availability

通过条件：

new Stage-A 在 matched budget 下，
至少在 coverage、atom margin、DF/IDF 分布、local continuity 中有明确优势；
不能出现 massive dead atom collapse 或明显 domain collapse。

Level 1：no-update scorer audit

回答：

新的 atom vocabulary 是否更适合 latent-BM25 / gated scoring？

在不更新 SAE 的情况下，对每个 checkpoint 跑统一 scorer grid：

sparse_dot
BM25 + sparse_dot
latent_BM25_raw
latent_BM25_sqrt
latent_BM25_log1p
latent_BM25_binary_doc
BM25 + latent_BM25_raw
BM25 + latent_BM25_sqrt
BM25 + latent_BM25_log1p
BM25 + latent_BM25_head_prune_1%
domain-best fixed profile
oracle query-best profile

比较对象：

new Stage-A
old Stage-A
broad initializer
simple_c6  # 只作为参考，不作为淘汰线

解释规则：

如果 new Stage-A under scorer grid > old Stage-A：
  pretrain 有效。

如果 new Stage-A 接近 simple_c6：
  潜力很强。

如果 new Stage-A 低于 simple_c6：
  正常，不作为失败。

如果 new Stage-A 所有 scorer 都低于 old Stage-A：
  pretrain 需要回滚或重设。

BM25 latent 路线已经证明 fixed-SAE latent-BM25 / latent-IDF score policy 可行，但 ungated global replacement 不可行；因此 Q1 scorer audit 必须包含 sparse fallback、BM25+latent fusion、head-prune profile 和 domain/query gate，而不能只看一个全局 latent-BM25 分数。

Level 2：identical Stage-B continuation

这是 Q1 最关键的公平比较。

固定：

same Stage-B train rows
same candidate_k
same loss
same scorer / fusion profile
same steps
same batch size
same eval protocol
same checkpoint selection rule
same seed group

只替换初始化：

old_init + identical Stage-B
new_init + identical Stage-B

建议步数：

short:  1000 / 2000 steps
mid:    4000 / 5000 steps
full:   9000 steps

比较方式：

对比	目的

new_init + 2k vs old_init + 2k	看新 pretrain 是否学得更快
new_init + 5k vs old_init + 5k	看中期是否保持优势
new_init + 9k vs old_init + 9k	看完整 Stage-B 后是否真正更强
new_init + 9k vs released simple_c6	最终目标线参考


只有完成 new_init + 9k 后，才允许把 simple_c6 作为硬基线。

Level 3：full pipeline comparison

回答：

RLT-SAE-Q1 完整链路是否超过当前主 checkpoint？

完整链路包括：

RLT-SAE Stage-A
+ matched or improved Stage-B
+ scorer grid selection
+ quality-only domain/query gate
+ full-corpus evaluation
+ noharm / failure-domain replay

此时才正式比较：

simple_c6
dense
BM25
BM25+dense
current best latent-BM25 fixed-score policy


---

3. 模型架构

3.1 主模型

RLT-SAE-Q1-main

输入：

frozen dense embedding, 1024-d

结构：

shared latent atom dictionary
+ query adapter
+ document adapter
+ nonnegative TopK activation
+ low-dose decoder for audit only

不要完全共享 query/doc encoder。保留共享 atom vocabulary，但允许两侧 adapter：

query activation = query intent / atom impact
doc activation   = latent term tf / evidence strength

近期综述也建议保留 shared atom dictionary，同时允许 query/doc adapter 或 calibration head；不强求 query/doc k 相同。

3.2 质量优先配置

Q1 不以低成本为目标，因此 k 可以比产品候选更高。

建议三档：

Q1-small:
  n_atoms = 16384
  q_k = 64
  d_k = 128

Q1-main:
  n_atoms = 32768
  q_k = 96
  d_k = 192

Q1-ceiling:
  n_atoms = 65536
  q_k = 96 or 128
  d_k = 192 or 256

解释：

Q1-small:
  用于快速验证新 objective / data surface。

Q1-main:
  Q1 主力质量模型。

Q1-ceiling:
  不考虑部署成本，只验证容量上限。

如果 Q1-ceiling 都不能在 matched Stage-B 后明显超过旧 init，那么问题不在成本约束，而在训练目标、数据面或 scorer policy。

3.3 k-annealing

虽然 Q1 不优化低成本，但仍保留 k-annealing。这里 k-annealing 的目的不是压缩，而是防止 early dead atom 和 atom usage collapse。

建议：

A0 warmup:
  q_k = 128
  d_k = 192 or 256

A1 stabilization:
  q_k = 96
  d_k = 192

A2 target:
  q_k = 64 or 96
  d_k = 128 or 192

近期文献综述中把 CSRv2 的 progressive k-annealing、dead atom 控制、usage balance 列为应直接进入实验设计的 A 类吸收项；这适合 Q1，即使当前不做成本优化。

3.4 Decoder 角色

decoder 只用于：

atom card
dead atom diagnosis
semantic audit
low-dose local regularization

不做 reconstruction-heavy training。

已有 probe 总结说明 reconstruction 可以让表示更像 dense、atom overlap 更高，但会增加 fanout/DF pressure 并伤 final ranking；因此它只能是低剂量稳定项，不能回到主 loss。


---

4. Scorer 设计

4.1 Q1 scorer grid

每个 checkpoint 必须统一跑以下 profile：

P0  sparse_dot
P1  BM25 + sparse_dot
P2  latent_BM25_raw
P3  latent_BM25_sqrt
P4  latent_BM25_log1p
P5  latent_BM25_binary_doc
P6  BM25 + latent_BM25_raw
P7  BM25 + latent_BM25_sqrt
P8  BM25 + latent_BM25_log1p
P9  BM25 + latent_BM25_head_prune_1%
P10 domain-best fixed profile
P11 query/domain gated quality-only profile
P12 oracle query-best profile

BM25 latent 实验已经明确：sparse_dot 在部分域仍然最好，必须保留 fallback；atom_idf_dot 单独不够；latent_bm25_raw/sqrt/log1p 可行但依域不同；BM25 + latent 是目前最有实践价值的形态；RRF / gated mixture 是方向正确但仍需完成的路线。

4.2 不做全局 latent-BM25 replacement

Q1 不能把 latent-BM25 设为唯一 scorer。原因已经足够明确：

nfcorpus:
  latent-BM25 / BM25 fusion 可能弱于 sparse_dot fallback

webis_touche2020:
  M310b 上四项主指标负向

dbpedia_entity:
  NDCG/MRR 正向但 MAP/R@100 混合或负向

因此 Q1 的 scorer policy 必须是：

profile set + fallback + domain/query gate

不是：

single global latent-BM25

M310b 结果显示 10 个 evaluated surfaces 中多数域正向，但 webis_touche2020、nfcorpus 是明确 fallback 域，dbpedia_entity 需要单独 gate；这直接决定 Q1 scorer 不能做全局替换。

4.3 Quality-only gate

Q1 gate 不考虑成本，只考虑质量和安全。

输入特征：

domain_id
query atom entropy
query high-DF mass
query idf mean
query macro-atom ratio
BM25 top1 margin
BM25 top10 concentration
latent-vs-sparse disagreement
latent-vs-BM25 disagreement
top candidate score gap
entity-like query flag
broad-topic query flag

候选 gate：

G0 global best fixed profile
G1 per-domain fixed profile
G2 domain + query-feature linear gate
G3 monotonic tree gate
G4 oracle query-best profile

目标：

maximize:
  NDCG@10 + MRR@20 + MAP@100

subject to:
  noharm pass
  no top-rank collapse on failure domains

这里不加入：

cost penalty
postings penalty
QD-FLOPs penalty
latency penalty

gate 的价值必须用下游 retrieval quality 判断，而不是 profile classification accuracy。近期综述也明确建议 gate 按 downstream gain 评估，而不是按 oracle profile accuracy。


---

5. 数据计划

5.1 数据面优先

Q1 的第一杠杆是扩大和重构训练面，而不是加大 loss 权重。

M106A 已经给出负向证据：提高 qrel/pairwise pressure 没有显著超过 M105；M106C 的正向信号来自把 human-qrel train surface 从 886 query 扩到 2000 query，NDCG delta 从 +0.0044 到 +0.0071。

因此 Q1 数据策略是：

扩大 supervision / candidate surface
细分 hard negatives
保持 human labels 优先
pseudo 只作弱补充

5.2 Stage-A 数据

Stage-A 不做纯 reconstruction pretrain，而做 retrieval-native sparse pretraining。

数据来源：

human qrel positives
dense-neighbor positives
BM25 positives
BM25+dense positives
current sparse positives
hard negatives
domain failure negatives
already-good / noharm rows

Stage-A 目标是学到更好的 latent vocabulary，不要求直接输出 top100 最优 ranking。

5.3 Stage-B row surface

建议 Q1 Stage-B rows：

row 类型	建议比例	作用

human-qrel ordinary	25%	基础 relevance geometry
dense-miss	15%	补 dense 能覆盖但 sparse/BM25+SAE 未覆盖的语义正例
sparse-miss / BM25-miss	10%	修 exact / semantic 互补失败
top20/top100 compression	20%	专门提高 MRR、NDCG、first-positive
high-DF atom collision negatives	10%	降 broad atom false positive
entity intruder negatives	8%	修 entity confusion
broad-topic intruder negatives	5%	修 webis / broad-topic query
failure-domain rows	5%	nfcorpus、webis、dbpedia 等反例域
high-confidence pseudo	2%	只补覆盖，不覆盖 human labels


近期综述也建议 Stage-B row surface 扩大为 human qrel、dense-miss、sparse-miss、top100 compression、high-DF false positive、noharm、failure-domain、少量 pseudo，并把 hard negatives 细分为 high-DF collision、entity intruder、broad-topic intruder、dense-neighbor non-relevant。

5.4 Candidate pool

Q1 不压 candidate 成本。

建议：

candidate_k = 256 or 384

每个 query 的候选来源：

BM25 top 300
dense top 300
BM25+dense top 300
current sparse_dot top 300
latent_BM25 top 300
head-pruned latent_BM25 top 300
failure-domain candidates
high-DF atom collision candidates
entity intruders
broad-topic intruders

训练时再从 union 中采样。

5.5 Label 优先级

固定 label hierarchy：

human qrel positive
> adjudicated / strong pseudo
> dense teacher positive
> heuristic pseudo

规则：

dense teacher 只能补覆盖；
pseudo 只能补弱信号；
不能覆盖 human negative / explicit non-relevant。


---

6. 训练流程

Stage Q0：协议冻结

先冻结所有评估和训练 lineage 字段，避免后续不可比。

必须记录：

checkpoint_id
init_checkpoint
pretrain_steps
pretrain_samples
Stage-A objective
Stage-B steps
Stage-B rows
candidate_k
loss recipe
scorer profile
selection metric
total optimizer updates
total seen query-doc pairs
total seen positives
effective supervised budget
lineage

每张结果表必须带：

lineage
effective Stage-B steps
effective supervised rows

示例：

checkpoint	lineage	Stage-B steps	是否可直接和 simple_c6 比

q1_stagea_only	fresh Stage-A only	0	否
q1_stagea_score_audit	Stage-A + no-update scorer	0	只作参考
q1_stagea_b2k	Stage-A + CE Stage-B	2000	可和 old_init_b2k 比
q1_stagea_b9k	Stage-A + CE Stage-B	9000	可和 simple_c6 reproduced line 比
simple_c6	broad Stage-B init + C6 CE	9000	最终目标线


Stage Q1-A：retrieval-native pretraining

目标：

学习 BM25-ready latent term vocabulary；
不追求直接 final ranking 超过 simple_c6。

Loss：

L_A =
  0.35 * local_contrast
+ 0.25 * atom_margin
+ 0.20 * supervised_or_weak_contrast
+ 0.10 * usage_balance
+ 0.05 * dead_atom_revival
+ 0.05 * low_dose_reconstruction

其中：

local_contrast:
  同 query / 同 relevance neighborhood 的 positive docs 共享更多有效 atoms。

atom_margin:
  shared_atom_score(q, positive)
  >
  shared_atom_score(q, hard_negative) + margin

supervised_or_weak_contrast:
  使用 human qrel、dense neighbor、BM25+dense positives 的弱监督混合。

usage_balance:
  防止少数 macro atom 吞掉语义空间。

dead_atom_revival:
  防止早期 atom 死亡。

low_dose_reconstruction:
  只稳定局部几何，不主导训练。

暂时不加入：

QD-FLOPs loss
expected_postings loss
latency proxy
index replay loss
hard k-budget penalty

Stage Q1-B0：no-update scorer audit

不训练，只评估 scorer grid。

输出：

global macro table
per-domain table
per-profile table
oracle gap table
failure-domain table

关键判断：

如果 scorer grid 显示 new Stage-A 明显优于 old Stage-A：
  进入 Stage-B continuation。

如果 scorer grid 只有 oracle query-best 明显高：
  优先做 quality-only gate。

如果 scorer grid 全部低于 old Stage-A：
  回到 Stage-A objective / data surface。

Stage Q1-B：matched Stage-B continuation

先用 simple_c6-style clean objective 做公平 continuation：

L = CE_multi(final_profile_score, qrels)

第一版不要同时打开大量辅助项。simple_c6 的核心经验就是干净 multi-positive CE、固定/受限 fusion、少量目标，比复杂多 loss 更稳。近期综述也把这一点列为当前 stage1 的关键前提。

B-short

steps = 1000 / 2000
goal = learning speed
compare = new_init vs old_init at same steps

B-mid

steps = 4000 / 5000
goal = mid-course stability
compare = new_init vs old_init at same steps

B-full

steps = 9000
goal = full fair comparison
compare = new_init vs old_init / simple_c6 reproduced line

Stage Q1-B+：quality-enhanced Stage-B

只有 B-full 显示新 init 有优势后，才加入 Q1-specific quality losses：

L_B_plus =
  1.00 * multi_positive_CE(final_profile_score)
+ 0.25 * first_positive_top20_loss
+ 0.20 * top100_compression_loss
+ 0.20 * typed_hard_negative_margin
+ 0.10 * noharm_already_good_loss
+ 0.05 * local_continuity_loss
+ 0.05 * weak_teacher_regularization

typed hard negative：

high_DF_collision_margin
entity_intruder_margin
broad_topic_intruder_margin
dense_neighbor_nonrel_margin
latent_BM25_false_positive_margin
BM25_high_rank_nonrel_margin

不要把 teacher-KL、reconstruction、complement、unfreeze scale 变成主目标。probe 总结已经明确：dense preservation 越高不等于最终检索越好；teacher-KL、reconstruction、complement、unfreeze scale 都不支持作为主线。

Stage Q1-C：quality-only gate

冻结 SAE 和 Stage-B checkpoint，只训练或选择 profile policy。

候选：

global best fixed profile
domain-static profile
domain + query-feature linear gate
monotonic tree gate
oracle upper bound

目标：

NDCG@10 + MRR@20 + MAP@100

约束：

already_good noharm
first_positive no regression
nfcorpus/webis no top-rank collapse
dbpedia no MAP/R@100 hidden collapse
entity-confusion no regression
broad-topic no regression

Stage Q1-D：token-level Latent-Terms canary

这是可选质量上限分支，不阻塞主线。

如果能取 dense encoder token activations，则跑：

token activation
  -> token TopK SAE
  -> sum-pool latent atoms
  -> sqrt/log1p transform
  -> latent-BM25
  -> BM25 + latent fusion

目的：

验证 embedding-level SAE 是否丢失 term-frequency 结构。

但注意：BM25 latent 报告也明确指出 Stage-A-LT-token 尚无实证，不能把 fixed-score 成功直接外推为“token pretraining 一定成功”。


---

7. 评估指标

7.1 Stage-A 指标

latent-only R@100
latent-only R@1000
dense-hit miss
positive-negative atom margin
local continuity
dead atom ratio
revived atom ratio
query atom entropy
doc atom entropy
DF histogram
IDF histogram
Zipf slope
top1/top5/top10% atom concentration
domain-wise atom distribution

不要求：

MRR/MAP 超过 simple_c6

7.2 Stage-B 指标

R@100
MRR@20
NDCG@10
MAP@100
first_positive@10/@20/@100
latent-only R@100/R@1000
per-domain delta
source-balanced macro

7.3 noharm / robustness

already_good@10/@20/@100
first_positive non-regression
strong pseudo retention
CN-T0 entity confusion
broad-topic stress
nfcorpus stress
webis stress
dbpedia entity stress
positive/intruder margin

这些保留为质量门槛，不属于性能优化。

7.4 记录但不优化的性能指标

Q1 可以记录：

postings
top1% postings share
doc DF Gini
QD-FLOPs estimate
latency proxy
index size

但不把它们作为 Q1 early stop condition。只有到了后续 RLT-SAE-Q2，才把它们转为优化目标。


---

8. Promotion / stop gates

8.1 Stage-A gate

通过条件：

new Stage-A > old Stage-A / matched pretrain

至少满足多数：

latent-only R@1000 更高
positive-negative atom margin 更高
dead atom ratio 不更差
DF/IDF 分布不塌
local continuity 不更差
failure-domain latent coverage 不更差

不要求：

超过 simple_c6 MRR/MAP

8.2 Stage-B short gate

通过条件：

new_init + 2k steps
>= old_init + 2k steps

至少在以下指标多数不差：

MRR@20
NDCG@10
MAP@100
latent-only R@100
latent-only R@1000
first_positive@20

8.3 Stage-B full gate

通过条件：

new_init + 9k steps
> old_init + 9k steps

此时允许与 simple_c6 进行正式比较。

目标线：

MRR@20  > 0.3342
MAP@100 > 0.1599
SAE/latent R@100 > 0.3378
SAE/latent R@1000 > 0.4960

这些来自 simple_c6 full-corpus fixed-profile 和 geometry probe。

8.4 Final Q1 gate

最终通过条件：

Q1 full pipeline > simple_c6 fixed profile

并且：

noharm pass
failure-domain pass
domain/query gate > best global fixed profile or within tolerance
dense/BM25+dense comparison 完成

Dense 目标暂时分两级：

dense-adjacent:
  macro NDCG/MRR/MAP 达到 dense 的 98%+

dense-beating:
  source-balanced macro NDCG/MRR/MAP 全部超过 dense，
  且不能靠掩盖 nfcorpus/webis/dbpedia 负向取得。

当前 latent score 在 hotpotqa 上仍低于 dense 和 BM25+dense，因此 Q1 不能预设 dense replacement；它只能通过完整评估后再判断。


---

9. 实验矩阵

实验	内容	比较对象	目的

Q0-lineage	复现 old Stage-A、broad init、simple_c6、dense、BM25+dense	固定协议	防止不可比
Q1-stageA-small	16k atoms, high-k Stage-A	old Stage-A matched	验证新 pretrain objective
Q2-stageA-main	32k atoms, high-k Stage-A	Q1-small / old Stage-A	验证容量收益
Q3-score-audit	no-update scorer grid	old Stage-A / broad init / simple_c6 reference	判断 scorer vs geometry
Q4-B-short	identical Stage-B 2k	old_init + 2k	看学习速度
Q5-B-mid	identical Stage-B 5k	old_init + 5k	看中期稳定性
Q6-B-full	identical Stage-B 9k	old_init + 9k / simple_c6	公平主比较
Q7-B-plus	加 first-positive、typed hard negatives	Q6	验证质量增强 loss
Q8-quality-gate	domain/query quality-only gate	best fixed profile	验证 policy
Q9-ceiling	64k high-k ceiling	Q1-main	测质量上限
Q10-token-canary	token-level Latent-Terms SAE	embedding-level Q1	验证 term-frequency 结构



---

10. 明确不做的事

Q1 暂时不做：

QD-FLOPs 正则
expected_postings penalty
低 k 产品化压缩
serving-side max_df pruning
block/superblock replay
forward index compression
latency-driven gate
query-time budget training

Q1 仍然不做：

heavy reconstruction
heavy teacher-KL
complement loss 主线
learned global BM25/SAE scale 主线
ungated global latent-BM25 replacement
只加 qrel/pairwise weight
复杂黑箱 MLP gate 起步
激进删除 high-DF atoms

high-DF / macro atoms 的策略是：

默认保留为 profile / gate 选择对象；
不全局删除；
不允许 ungated macro-heavy global scorer promotion。

近期综述也明确建议 high-DF atoms 不要激进删除，top 1% prune 可以试，5%–10% 必须谨慎；复杂 MLP gate 也不应作为第一版。


---

11. 推荐第一轮实际 run

Run family

rlt_sae_q1_fair_pretrain_v1

Architecture

n_atoms = 32768
q_k schedule = 128 -> 96
d_k schedule = 256 -> 192
shared atom dictionary
query adapter
doc adapter
nonnegative TopK activation
decoder audit only

Stage-A objective

local_contrast
atom_margin
supervised_or_weak_contrast
usage_balance
dead_atom_revival
low_dose_reconstruction

Stage-B matched continuation

先做 simple_c6-style clean continuation：

loss = multi_positive_CE
fusion/profile = fixed or profile-sampled, but identical between old/new init
steps = 2k, 5k, 9k

Scorer audit

sparse_dot
BM25+sparse_dot
latent_BM25 raw/sqrt/log1p/binary
BM25+latent variants
head_prune_1%
domain-best
query/domain quality gate
oracle

Evaluation

full-corpus R@100/MRR@20/NDCG@10/MAP@100
latent-only R@100/R@1000
first-positive
per-domain delta
noharm
entity confusion
broad-topic stress
nfcorpus/webis/dbpedia stress
atom cards


---

12. 最终改写后的 Q1 一句话

RLT-SAE-Q1 是质量上限探索计划；
它不要求 fresh Stage-A 直接超过 simple_c6，
而是通过 matched Stage-A、no-update scorer audit、identical Stage-B continuation、
full Stage-B 和 quality-only gate，公平验证新的 latent-term SAE pretraining
是否能在完整训练链路后超过 simple_c6，并进一步逼近或超过 dense/BM25+dense。

这版 Q1 的关键修正是：

simple_c6 = final pipeline baseline
old Stage-A / broad init = pretrain-stage baseline
old_init + identical Stage-B = 新 pretrain 的真正对照

这样可以避免把“训练阶段不同”误判成“架构优劣”，也能更准确定位失败原因：是 Stage-A latent vocabulary 不够好，还是 scorer policy 不够好，还是 Stage-B compression 没有把 coverage 压到 top100。
