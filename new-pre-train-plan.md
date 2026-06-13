有一条更合理的路线：**不要把新版 Stage-A 再定义成“把 PPLX dense 空间压成 sparse atoms”**，而应定义成：

```text
Stage-A-v2 =
  retrieval-oriented sparse manifold pretrain
  目标是给 Stage-B / Stage-D 一个低 fanout、低 intruder、稳定 atom support、可检索的 sparse latent init
```

旧 Stage-A 的问题不是训练不够，而是目标错位。旧 best 主要由 batch-level dense-neighborhood preservation 选出来；但项目后续已经证明，真正瓶颈是 rank100 boundary、intruder contribution 和 noharm，而不是 reconstruction 或 dense overlap 本身。报告里也明确总结：Stage-A 需要保留低权重 reconstruction / embedding retention，但 reconstruction 不能主导最终 retrieval geometry；后续 simple / recall020 经验也表明，降低 false-positive shared atom contribution 比单纯提高 positive score 更重要。

下面是我建议的新版 Stage-A 方案。

---

## 1. 总体结论

我建议重做 Stage-A 时改成三段式：

```text
A0: dictionary warmup
    只学稳定、均衡、可解释的 sparse atoms；
    低权重保留 PPLX embedding geometry。

A1: retrieval-manifold pretrain
    加入 qrel / dense / BM25 / boundary candidate 结构；
    但不直接变成完整 Stage-B ranking CE。

A2: gate-oriented consolidation
    用 frozen dev candidate pool + PAE-style probes + mini full-corpus gate 选 checkpoint；
    不再用当前 batch 的 neighbor_overlap - loss 选 best.pt。
```

最关键的变化是 eval：**Stage-A checkpoint selection 必须从 batch dense-overlap 改成 frozen retrieval-manifold gate**。旧 m180a 的 best.pt 在训练时没有 official/full-corpus gate 参与，这会天然偏向“dense 近邻保持好、loss 低、fanout 暂时低”的点，而不是后续最有用的 sparse retriever init。项目现在已经有 fixed-profile full-corpus eval 和 PAE-style geometry probe，应直接进入 Stage-A selection。

---

## 2. 数据集：不要让 documents 压倒 queries

当前 m180a 每 epoch 约 70.74% 是 BEIR documents，BEIR queries 只有 4.27%，neutral queries 也只有 2.93%。这对“压 dense corpus surface”合理，但对 retrieval sparse geometry 不够合理。Stage-A 学到的 atom vocabulary 会强烈偏向 document manifold，query support 容易变成后续 Stage-B/D 才强行修的东西。

我建议新版采样不要按 materialized record 自然比例走，而是用 **stream-balanced sampling**。

### 推荐 A0 采样

```text
BEIR documents:        40%
BEIR queries:          15%
neutral documents:     25%
neutral queries:       15%
query-like generated:   5%   # 可从 M39 / broad query generator 里来
```

A0 仍然是 representation pretrain，但要让 query distribution 足够可见。query 不需要和 doc 分 encoder；仍然共享 atoms。目标是让 shared atoms 在 query 侧也有稳定 support。

### 推荐 A1 采样

A1 开始加入 relation-aware batches：

```text
single text records:       55%
qrel pair batches:         20%
dense-neighbor batches:    10%
BM25-hard batches:          7.5%
boundary-intruder batches:  7.5%
```

其中：

```text
qrel pair batch:
  q, positive docs, qrel-known negatives / sampled candidates

dense-neighbor batch:
  PPLX dense top neighbors，用于保留 local semantic continuity

BM25-hard batch:
  lexical high-score but semantically ambiguous candidates

boundary-intruder batch:
  rank 80-150 或 rank 100 附近的 suspected intruders
```

boundary-intruder 尤其重要。报告中的 lost-good 分析显示，direct runs 的 lost-good 主要是 `C_boundary_fragile_101_150`，也就是 rank100 边界附近候选把 already-good positive 挤出；atom probe 还显示 stable lost queries 中 positive 与 top intruder 的 shared contribution margin 在 D0 就是负的，并且 Stage-D direction 让 intruder contribution 增长更快。

这说明：如果 Stage-A 完全不看 boundary/intruder 结构，后面 Stage-D 会一直在修一个已经偏斜的 sparse geometry。

---

## 3. Architecture：不要只重跑旧 TopK，至少并行 B0 / B2 / B3

我不建议一开始就大改成深 MLP。报告里的硬约束仍然成立：需要保留可解释 linear dictionary、sparse atoms、top-k、atom-level contribution decomposition 和倒排路径。

但新版 Stage-A 至少应并行三条：

```text
B0: Linear TopK SAE
    旧结构对照，必须跑。

B2: Linear Gated SAE
    gate/value 分离。

B3: Linear Gated SAE + global atom utility
    gate/value 分离 + 训练期 atom utility。
```

B2 / B3 是更值得优先的。项目报告已把 selection/value 分离和训练期 atom utility 列为 M160B 重点方向；B2 的目的就是测试 atom selection 与 atom contribution 分离是否能缓解 intruder contribution 增长，B3 则是第一批最重要的 baseline candidate。

外部 SAE 研究也支持这个方向。Gated SAE 的核心是把“决定用哪些方向”和“估计这些方向的 magnitude”分离，以减少 L1 sparsity 带来的 shrinkage 等副作用。([arXiv][1]) JumpReLU SAE 和 BatchTopK SAE 也都针对 reconstruction-sparsity tradeoff 做了改进；BatchTopK 还允许每个样本激活不同数量的 latents，在平均 sparsity 不变的情况下放松 fixed top-k。([arXiv][2])

### 我对第一轮的优先级

```text
必须跑:
  B0: Linear TopK
  B2: Linear Gated
  B3: Linear Gated + atom utility

暂缓:
  B4: JumpReLU
  B5: BatchTopK
```

原因是 B4/B5 会引入 sparsity mechanism 变量；第一轮先验证“selection/value 分离 + atom utility”是否直接击中 intruder problem。报告本身也建议 Phase 1 先跑 B0-B3，B4/B5 只有在 B0-B3 没明显胜出时再跑。

---

## 4. Loss：从 dense compressor 改成 PAE-style retrieval manifold loss

旧 Stage-A loss：

```text
reconstruction
cosine preservation
dense-neighborhood KL/MSE
activation L1
fanout regularization
```

问题是 dense-neighborhood KL 过强时，会把 sparse space 推向“像 dense”，而后续实验已经显示：teacher-KL / reconstruction / high recall 这类方向虽然能改善 coverage、continuity 或 SAE@1000，但 full-corpus fused ranking 不稳定，fanout / DF concentration 也可能变差。

新版 Stage-A loss 应该把 PAE-style probes 转成训练目标。PAE 的核心启发不是照搬图像 tokenizer，而是：不要只追 reconstruction fidelity，要显式塑造 latent manifold 的 spatial structure、local continuity、global semantics。PAE 论文也明确把 latent manifold organization 放在 reconstruction 之前。([arXiv][3])

### 推荐 A0 loss

A0 只做 dictionary warmup：

```text
L_A0 =
  0.05 * L_recon_unit
+ 0.05 * L_cosine_unit
+ 0.10 * L_dense_local_gsq
+ 0.20 * L_support_stability
+ 0.20 * L_df_fanout
+ 0.15 * L_atom_balance
+ 0.10 * L_dead_atom_aux
+ 0.05 * L_value_norm
```

解释：

```text
L_recon_unit:
  对 L2-normalized PPLX embedding 做 reconstruction；
  不建议 raw embedding MSE 权重大，因为当前 dense policy 是 cosine。

L_cosine_unit:
  保留 x 与 x_hat 的方向关系。

L_dense_local_gsq:
  只保留局部 dense neighborhood，不做强 global KL。
  重点是 local continuity，不是完整复刻 dense ranking。

L_support_stability:
  对同一个 embedding 加轻微 noise/dropout 后，top-k atom support 应稳定。
  对应 LPC-R。

L_df_fanout:
  控制 high-DF atoms、top1% postings、doc DF gini。
  对应 eRank-R / P2。

L_atom_balance:
  防止少数 atoms 承担过多 common-component / hub 作用。

L_dead_atom_aux:
  防止大量 dead atoms。

L_value_norm:
  防止 active values 过大，减少后续 intruder shared contribution 爆炸。
```

这里 reconstruction 权重故意压低。旧报告已经说明 Stage-A 应保留低权重 reconstruction，但不能让 reconstruction 主导 retrieval geometry。

### 推荐 A1 loss

A1 加入 retrieval-manifold 约束：

```text
L_A1 =
  0.03 * L_recon_unit
+ 0.03 * L_cosine_unit
+ 0.08 * L_dense_local_gsq
+ 0.20 * L_qrel_local_contrast
+ 0.20 * L_ssc_margin
+ 0.20 * L_intruder_no_increase
+ 0.15 * L_boundary_guard
+ 0.15 * L_support_stability
+ 0.20 * L_df_fanout
+ 0.10 * L_atom_balance
```

关键新增项：

```text
L_qrel_local_contrast:
  qrel positive 在 sparse score 上应高于 sampled negatives。
  不要做完整 Stage-B fused CE，只做 local relation shaping。

L_ssc_margin:
  positive shared-atom contribution 应高于 negative / intruder shared contribution。
  对应 SSC-R。

L_intruder_no_increase:
  对 boundary intruder 的 shared contribution 加上单调约束：
  不允许 intruder contribution 增长快于 positive。

L_boundary_guard:
  对 rank 80-150 / rank100 附近 candidates 做 soft margin。
```

如果 B3 用 global atom utility，建议：

```text
g_i = softplus(gamma_i)
init g_i = 1.0
L_g = ||log g_i||_2^2 + high_df_weight_penalty
```

也就是说，atom utility 可以动，但不要让它变成无约束 reranker。报告里 E2 后处理有弱正向但不够；更合理的是把 atom utility 放到训练期里作为可解释 scoring head，而不是训完 SAE 后再补。

---

## 5. Eval：Stage-A best.pt 不应再由 batch neighbor_overlap 选

这是最需要改的地方。

旧 eval 每 250 step 在当前 batch 上算 loss 和 neighbor_overlap，本质是 batch-level dense-neighborhood preservation，不是 full-corpus retrieval，也不是 qrel retrieval。现在已经知道 fixed-profile eval 的价值：它固定 doc/query active-k、DF cap、fusion scale 和 top_k，防止把 active-k、DF cap、fusion scale 的差异误认为模型差异。

新版 eval 应该分四层。

### E0：训练 batch logging

频率：每 250 steps。

只用于观察，不用于选 best：

```text
loss_recon
loss_cosine
loss_dense_local
loss_qrel_contrast
loss_boundary
loss_df
active_l0
dead_atom_rate
batch_atom_entropy
batch_support_jaccard
```

### E1：frozen reservoir eval

频率：每 1,000 steps。

固定一个小型 dev reservoir：

```text
queries: 2k-10k
docs:    100k-500k
pairs:   qrel positives + dense top + BM25 top + boundary candidates
```

每次 eval 用同一个 reservoir，不用当前 batch。

指标：

```text
GSQ-R:
  dense/qrel local neighborhood 在 sparse ranking 中是否保留。

SSC-R:
  positive vs negative/intruder shared contribution margin。
  看 mean、p25、p10，不只看平均值。

LPC-R:
  query embedding perturbation 后 active atom support 是否稳定；
  ranking@100 overlap 是否稳定。

eRank-R / P2:
  atom 使用率、dead atoms、DF concentration、top1% postings、fanout。
```

这些正是报告中已经定义的 PAE-style retrieval probes：GSQ-R、SSC-R、LPC-R、eRank-R/P2，用于判断 checkpoint 是否真的让 latent geometry 更适合 retrieval，而不是局部 metric 变好。

### E2：candidate retrieval gate

频率：每 2,500 或 5,000 steps。

用预先 materialize 的 candidate_eval_root，强烈建议这次必须配置。candidate pool 应包括：

```text
qrel positives
BM25 top200
PPLX dense top200
old SAE baseline top1000
boundary intruders rank80-150
Stage-D lost-good intruders
```

指标：

```text
SAE MRR@20 candidate
SAE MAP@100 candidate
SAE R@100 candidate
BM25+SAE MRR@20 candidate
compressible->100
already_good@100
absent->1000
positive/intruder margin p10
intruder contribution no-increase rate
```

报告里后续 E2/P4/Stage-D 已经有 SAE@1000 diagnostic split，并且区分了 already_good、compressible、absent_1000；这些 split 应该前移到 Stage-A eval。

### E3：mini full-corpus fixed-profile gate

频率：每 10k-20k steps，或只对 E2 top checkpoints 跑。

固定 profile：

```text
doc_active_k = 96
query_active_k = 96
max_df_ratio = 0.12
score_fusion_sae_weight = 1.0
score_fusion_bm25_weight = 0.45
top_k = 100
```

指标沿用当前主口径：

```text
BM25+SAE MRR@20
BM25+SAE MAP@100
BM25+SAE NDCG@10
BM25+SAE R@100
SAE MRR@20
SAE MAP@100
SAE R@100
SAE R@1000
postings touched
top1% postings share
doc DF gini
```

这些 fixed-profile 指标已经是当前横向比较核心口径。

---

## 6. 新 checkpoint selection metric

不要再用：

```text
neighbor_overlap - loss - 0.1 * fanout
```

建议改成 **hard gate + weighted score**。

### 先做 hard gate

任何 checkpoint 满足下面任一条件，直接不能成为 best：

```text
already_good@100 < B0_baseline - tolerance

positive/intruder margin p10 < B0_baseline - tolerance

postings > B0_baseline * 1.05

top1% postings share > B0_baseline + tolerance

doc DF gini > B0_baseline + tolerance

dead atom rate > threshold

support stability < threshold

candidate BM25+SAE MRR@20 明显低于 B0
```

这与报告中的 baseline pass 规则一致：already_good@100、positive/intruder margin、postings、SAE R@100、BM25+SAE MRR 都应该进入选择规则，而不是只看 dense overlap。

### 再算 selection score

可以用：

```text
S_A =
  0.20 * z(SAE_R@100_candidate)
+ 0.15 * z(SAE_MAP@100_candidate)
+ 0.15 * z(BM25+SAE_MRR@20_candidate)
+ 0.15 * z(compressible_to_100)
+ 0.15 * z(SSC_margin_p10)
+ 0.10 * z(LPC_support_stability)
+ 0.10 * z(atom_usage_entropy)

- 0.15 * z(postings_touched)
- 0.10 * z(top1pct_postings_share)
- 0.10 * z(doc_DF_gini)
- 0.05 * z(recon_nMSE)
```

注意：`recon_nMSE` 是 penalty，不是主目标。Stage-A 的 best 应该是“对后续 retrieval alignment 最友好”的 checkpoint，而不是“最会重建 PPLX”的 checkpoint。

---

## 7. 训练长度：不要默认再跑 3 epochs

m180a 完整 3 epochs 约 373,941 steps，但 best checkpoint 出现在 57,750 steps。这个现象说明，旧 loss 下后期训练可能主要在推高 coverage / dense-like behavior，同时引入 high-frequency atoms 或 fanout 风险。

新版建议：

```text
smoke phase:
  20k-30k steps
  跑 B0/B2/B3，每个至少 2 seeds

main phase:
  60k-90k steps
  只跑 smoke phase 通过 E2 gate 的 top 2 configs

extension phase:
  120k-150k steps
  只对真正 E3 fixed-profile gate 仍上升的 config 延长
```

不要把 11 小时单 run 当默认预算。更好的预算分配是：

```text
更多 configs + 更强 eval
少跑无效后半程
```

---

## 8. 我会如何命名第一批实验

建议直接开一个 Stage-A-v2 系列，例如：

```text
m200-b0-topk-a0a1-evalv2
m200-b2-gated-a0a1-evalv2
m200-b3-gated-utility-a0a1-evalv2
```

每个实验都固定：

```text
n_features = 16384
doc_active_k = 96
query_active_k = 96
max_df_ratio = 0.12
fusion_sae_weight = 1.0
fusion_bm25_weight = 0.45
```

第一批不要同时改 teacher。报告的 M160B 计划也建议先做 no-teacher baseline，再逐步加入 teacher ladder，以免 teacher、loss、架构混杂。

---

## 9. 第一轮具体配置建议

### m200-b0：旧架构 + 新数据/eval/loss

目的：确认不是 pipeline 问题。

```text
architecture:
  Linear TopK SAE

loss:
  A0 + A1 loss
  no global atom utility
  no teacher ladder

selection:
  hard gate + E2 candidate score + E3 fixed-profile gate
```

如果 B0 在新 eval 下明显好于 m180a，说明主要问题是旧 loss/eval，而不是 architecture。

### m200-b2：Gated SAE

目的：验证 selection/value 分离是否减少 intruder contribution。

```text
gate_logits = W_g x + b_g
value_logits = W_v x + b_v
active_atoms = TopK(gate_logits, 96)
z_i = value_logits_i for active atoms
```

重点看：

```text
SSC-R p10 margin
already_good@100
boundary intruder contribution
support stability
postings
```

### m200-b3：Gated SAE + atom utility

目的：把 E2 的弱正向吸收到训练期。

```text
score(q,d) =
  normalized Σ_i g_i z_q,i z_d,i
```

约束：

```text
g_i >= 0
init g_i = 1
regularize log(g_i)
penalize high-DF atoms with high g_i
```

如果 B3 提升 compressible->100 但 already_good 不掉、postings 不升，这就是最值得进入 Stage-B / Stage-C 的 init。

---

## 10. 不建议做的事

不建议直接这样重跑：

```text
same m180a data ratio
same reconstruction / cosine / dense-KL heavy loss
same current-batch neighbor_overlap selection
same 3 epochs
post-hoc 再 official gate
```

这大概率只会复现旧问题。

也不建议第一轮就加入：

```text
alternative dense teacher
SPLADE/BGE sparse teacher
reranker score regression
query/doc split
deep MLP encoder
full teacher-KL
strong reconstruction
unfreeze fusion scale
```

这些方向要么已经被项目经验标记为不稳，要么会把变量混在一起。报告也明确列出 teacher-KL、reconstruction、complement、unfreeze-scale、static query/doc split、P4/P4c 等都不适合作为当前主线。

---

## 11. 最小可执行版本

如果只想尽快开始，我建议先实现这个最小版本：

```text
1. 数据：
   改成 balanced sampler：
   docs 65-70%，queries 30-35%；
   其中 BEIR queries 至少 15%。

2. Loss：
   reconstruction 权重降到 0.03-0.05；
   dense KL 降到 0.05-0.10；
   加 support stability；
   加 DF/fanout/eRank penalty；
   加 qrel local contrast；
   加 boundary intruder margin。

3. Eval：
   建 frozen candidate_eval_root；
   每 2.5k/5k steps 跑 candidate gate；
   每 10k/20k steps 跑 mini full-corpus gate；
   best.pt 由 hard gate + candidate/full-corpus score 选。

4. 架构：
   同时跑 B0、B2、B3；
   不加 teacher。

5. 训练：
   先 30k smoke；
   通过者再到 90k；
   不默认跑满 3 epochs。
```

---

## 12. 判断新版 Stage-A 是否成功

新版 Stage-A 不需要直接超过 Stage-D 的最终检索指标。它需要满足的是：作为 init，它比 m180a 更好。

我会用这些 pass 条件：

```text
A. sparse geometry:
   GSQ-R 不低于 m180a
   SSC-R p10 margin 高于 m180a
   LPC-R support stability 高于 m180a
   eRank/P2 不恶化

B. retrieval proxy:
   candidate SAE R@100 >= m180a
   candidate BM25+SAE MRR@20 >= m180a - tolerance
   compressible->100 > m180a
   already_good@100 >= m180a

C. index health:
   postings <= m180a
   top1% postings share <= m180a
   doc DF gini <= m180a
   dead atom rate 可控

D. downstream readiness:
   用同一 Stage-B simple / recall020 配方 fine-tune 后，
   比 m180a init 更快达到同等指标，
   或在同等训练预算下有更好的 noharm/compression frontier。
```

最终最重要的是 D。Stage-A 的目标不是自己赢 full-corpus retrieval，而是给 Stage-B/D 一个更少 intruder debt 的起点。当前项目结论已经很清楚：瓶颈主要在 shared SAE retrieval geometry，尤其 rank100 boundary 和 intruder contribution；因此新版 Stage-A 应该从第一天就把这些作为 eval 和轻量训练信号，而不是等 Stage-D 再补救。

[1]: https://arxiv.org/abs/2404.16014?utm_source=chatgpt.com "Improving Dictionary Learning with Gated Sparse Autoencoders"
[2]: https://arxiv.org/abs/2407.14435?utm_source=chatgpt.com "Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders"
[3]: https://arxiv.org/abs/2605.07915?utm_source=chatgpt.com "What Matters for Diffusion-Friendly Latent Manifold? Prior-Aligned Autoencoders for Latent Diffusion"
