# Full Stage-A Evaluation Plan

日期：2026-06-12

## 0. 目标

本计划用于重新评估 Stage-A 及其关键后代 checkpoint 的 sparse semantic geometry。

这次评估不把 Stage-A 当作已经完成 query-doc ranking 训练的检索模型，因此不使用
BM25+SAE fixed-profile full retrieval 作为主评估。Stage-A 的核心问题是：

```text
PPLX dense embedding 的语义空间被 SAE sparse atoms 保留得怎么样？
query 在 sparse atom 空间里是否稳定？
SAE-only deep recall 是否足够支持后续 Stage-B / C / D？
是否存在 collapsed/high-fanout atoms 或 top1% postings 过度集中？
```

主评估只做三类：

```text
1. PPLX dense preservation
2. PAE geometry / atom utilization
3. SAE-only deep recall
```

BM25+SAE fusion 指标只作为背景参考，不作为 Stage-A checkpoint 选择标准。

---

## 1. Checkpoint 分组

### 1.1 B2 lineage 的 Stage-A 祖先组

这是当前最重要的一组。`b2_recall020_broad_step12000` 的真实祖先不是 M180A，
而是 M160A Stage-A continuation：

```text
bm25sae-m160a-pplx16384k96-stagea-v1/latest
  -> bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/latest
  -> bm25sae-m160a-latest-stageb-direct-v1
  -> ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1
```

#### A1. `m160a_stagea_v1_best`

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt
```

为什么评估：

- 这是 M160A Stage-A v1 中训练内部 selection metric 最好的点；
- 训练时 loss 更低、neighbor overlap 更高；
- 之前观察显示它 fanout/postings 低，但 SAE coverage 较弱；
- 用它判断“训练内部 best”是否真的保留了更好的 semantic geometry。

关键对照：

```text
m160a_stagea_v1_best vs m160a_stagea_v1_latest
```

#### A2. `m160a_stagea_v1_latest`

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt
```

为什么评估：

- 这是 `stagea-cont-e3` 的实际 resume checkpoint；
- 是后续 B2 lineage 的真实祖先之一；
- 相比 `best`，它训练更久，SAE R@100/R@1000 曾显示更高，但 postings/fanout 更高；
- 用它判断继续 Stage-A 训练带来的 coverage 提升是否以 atom collapse 或高频 atom 为代价。

#### A3. `m160a_stagea_cont_e3_best`

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt
```

为什么评估：

- 这是从 `m160a_stagea_v1_latest` 继续训练后的 internal best；
- 用于判断 continuation 阶段是否真正改善 dense preservation / SAE-only deep recall；
- 与 `cont_e3_latest` 比较，可看 continuation 的 best/latest drift 是否很小。

#### A4. `m160a_stagea_cont_e3_latest`

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_latest.pt
```

为什么评估：

- 这是 `bm25sae-m160a-latest-stageb-direct-v1` checkpoint config 中记录的
  `init_checkpoint`；
- 是 B2 broad lineage 的直接 Stage-A 祖先；
- 必须作为 B2 lineage 的 Stage-A anchor。

### 1.2 B2 lineage 的后代对照组

这组不是 Stage-A，但必须纳入同表，用来解释 Stage-A 到 Stage-B/C 的几何变化。

#### B1. `m160a_broad_stageb`

```text
/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
```

为什么评估：

- 直接从 `m160a_stagea_cont_e3_latest` 初始化；
- 是 broad Stage-B retrieval alignment 后的第一关键 checkpoint；
- 用于回答 Stage-B 是否保留 PPLX dense geometry，还是牺牲 dense preservation 换取 ranking alignment。

#### B2. `b2_recall020_broad_step12000`

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt
```

为什么评估：

- 当前 B2/Stage-D 相关主线的重要 base；
- 直接 init 是 `m160a_broad_stageb`；
- 用于观察 B2 recall020 训练对 dense preservation、SAE-only deep recall、fanout 和 atom utilization 的净影响；
- 也是后续 Stage-D D0 的上游参考。

#### B3. `b2_recall020_step12000`

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-step12000-v1/bm25sae_stageb_best.pt
```

为什么评估：

- 这是 provenance-tainted/old-init 对照，config 显示其 init 是：

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
```

- 它不应作为 clean B2 主线胜出点，但适合作为初始化路径对照；
- 用于验证不同 init 会如何改变 PPLX preservation / PAE geometry。

### 1.3 M180 clean 分支

M180A 不是 B2 lineage 的祖先，但它是后来整理出的 clean Stage-A 分支，应该单独评估。

#### C1. `m180a_stagea_best`

```text
/home/huoju/leask/runs/ii42-m180a-clean-stagea-v1/bm25sae_stagea_best.pt
```

为什么评估：

- 最新 clean Stage-A 的 internal best；
- 训练数据比例、manifest、row-weighted stream 与 M160A 不同；
- 用于判断 clean Stage-A 是否比 M160A Stage-A 有更好的 dense preservation / fanout tradeoff。

#### C2. `m180a_stagea_latest`

```text
/home/huoju/leask/runs/ii42-m180a-clean-stagea-v1/bm25sae_stagea_latest.pt
```

为什么评估：

- M180B 的实际 init checkpoint；
- 用于检查 M180A best/latest drift；
- 与 `m160a_stagea_cont_e3_latest` 比较，可看新 clean 数据配比是否改善 Stage-A geometry。

#### C3. `m180b_indexed_stageb`

```text
/home/huoju/leask/runs/ii42-m180b-indexed-stageb-v1/bm25sae_stageb_best.pt
```

为什么评估：

- 直接从 `m180a_stagea_latest` 初始化；
- 是 M180 clean branch 的 Stage-B 后代；
- 用于比较 M180 的 Stage-B alignment 是否比 M160 broad Stage-B 更保留 PPLX dense geometry。

### 1.4 跨代 Stage-A baseline

这组可选，但建议纳入第一轮或第二轮。它们帮助解释 Stage-A 数据/脚本演进带来的变化。

#### D1. `m150_stagea_best`

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt
```

为什么评估：

- 早期 M150 Stage-A baseline；
- 可作为 M160A Stage-A 改动前的基线。

#### D2. `m150_stagea_latest`

```text
/home/huoju/leask/runs/bm25sae-m150-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt
```

为什么评估：

- 用于检查早期 Stage-A best/latest drift 是否与 M160A 一致。

#### D3. `m170a_stagea_best`

```text
/home/huoju/leask/runs/ii42-m170a-broad-m150loss-v1/bm25sae_stagea_best.pt
```

为什么评估：

- M170A 是 M150-loss / broader materialization 路线；
- 与 M180A clean Stage-A 对照，可看数据配比与 selection policy 的变化。

#### D4. `m170a_stagea_latest`

```text
/home/huoju/leask/runs/ii42-m170a-broad-m150loss-v1/bm25sae_stagea_latest.pt
```

为什么评估：

- 用于检查 M170A best/latest drift；
- 可判断 M170A 是否也存在 latest coverage 强但 fanout 更高的问题。

---

## 2. 第一轮最小评估矩阵

第一轮先覆盖最关键 lineage。P0 六个必须跑；P1 按资源追加，完整首轮最多
11 个 checkpoint：

| name | checkpoint | priority |
| --- | --- | --- |
| `m160a_stagea_v1_best` | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt` | P0 |
| `m160a_stagea_v1_latest` | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt` | P0 |
| `m160a_stagea_cont_e3_best` | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt` | P0 |
| `m160a_stagea_cont_e3_latest` | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_latest.pt` | P0 |
| `m160a_broad_stageb` | `/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt` | P0 |
| `b2_recall020_broad_step12000` | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt` | P0 |
| `m180a_stagea_best` | `/home/huoju/leask/runs/ii42-m180a-clean-stagea-v1/bm25sae_stagea_best.pt` | P1 |
| `m180a_stagea_latest` | `/home/huoju/leask/runs/ii42-m180a-clean-stagea-v1/bm25sae_stagea_latest.pt` | P1 |
| `m180b_indexed_stageb` | `/home/huoju/leask/runs/ii42-m180b-indexed-stageb-v1/bm25sae_stageb_best.pt` | P1 |
| `m170a_stagea_best` | `/home/huoju/leask/runs/ii42-m170a-broad-m150loss-v1/bm25sae_stagea_best.pt` | P1 |
| `m170a_stagea_latest` | `/home/huoju/leask/runs/ii42-m170a-broad-m150loss-v1/bm25sae_stagea_latest.pt` | P1 |

如果时间或 GPU 资源紧张，先只跑 P0 六个。

---

## 3. 评估内容

### 3.1 PPLX Dense Preservation

目标：

```text
衡量 SAE sparse representation 是否保留 PPLX dense embedding 的局部几何。
```

数据：

```text
eval_corpus=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
```

建议固定参数：

```text
doc_active_k=96
query_active_k=96
top_k=100
deep_top_k=1000
max_df_ratio=0.12
```

核心指标：

| metric | 解释 |
| --- | --- |
| `dense_top100_to_sae_top100_jaccard` | dense top100 与 SAE top100 的集合重叠 |
| `dense_top100_to_sae_top100_recall` | dense top100 中有多少被 SAE top100 保留 |
| `dense_top100_to_sae_top1000_recall` | dense top100 是否至少在 SAE top1000 中可恢复 |
| `dense_sae_spearman_union` | dense ranking 与 SAE ranking 的局部顺序一致性 |
| `pairwise_inversion_rate` | dense 排序对在 SAE 排序中的反转比例 |
| `first_dense_positive_rank_drift` | dense 近邻/positive 在 SAE 中的 rank drift |
| `query_neighbor_overlap` | query dense-neighborhood 是否被 sparse atoms 保留 |

分开统计：

```text
doc->doc preservation
query->doc preservation
query->query local continuity
```

判读方式：

- Stage-A checkpoint 不要求 qrel ranking 最强；
- 重点看 dense teacher 的邻域是否被 sparse atom 空间保留；
- 如果 `latest` dense preservation 更低但 SAE@1000 更高，说明它可能牺牲局部结构换 deep coverage；
- 如果某个 checkpoint dense preservation 高但 SAE-only deep recall 低，说明它“像 dense”，但候选覆盖不足。

### 3.2 PAE Geometry / Atom Utilization

目标：

```text
用 PAE-style 指标检查 sparse atom 是否稳定、可解释、不过度 collapsed。
```

核心指标：

| metric | 解释 |
| --- | --- |
| `active_atoms` | 实际使用的 atom 数 |
| `dead_atom_ratio` | 长尾未使用 atom 比例 |
| `query_live_atoms` | query 侧实际活跃 atom 数 |
| `dead_query_ratio` | query 编码是否出现大量无效/死 atom |
| `atom_df_entropy` | atom document frequency 分布熵 |
| `atom_df_gini` | atom DF 分布不均衡程度 |
| `top1_percent_postings_share` | top1% atom 占 postings 比例 |
| `max_atom_df_ratio` | 最大高频 atom 覆盖比例 |
| `mean_postings_touched` | 每 query 平均触达 postings |
| `mean_accumulator_entries` | 每 query 平均 accumulator entry 数 |
| `query_atom_jaccard` | 语义近邻 query 的 active atom Jaccard |
| `positive_negative_atom_margin` | positive 与 hard negative 的 shared atom contribution margin |

重点对照：

```text
m160a_stagea_v1_best  vs m160a_stagea_v1_latest
m160a_stagea_v1_latest -> m160a_stagea_cont_e3_latest
m160a_stagea_cont_e3_latest -> m160a_broad_stageb
m160a_broad_stageb -> b2_recall020_broad_step12000
m180a_stagea_latest -> m180b_indexed_stageb
```

判读方式：

- `top1_percent_postings_share` 上升说明可能有高频 atom / fanout 风险；
- `atom_df_gini` 下降且 SAE@1000 不下降，是更健康的 sparse geometry；
- `query_atom_jaccard` 过低说明 query continuity 差；
- `positive_negative_atom_margin` 为负或继续变差，说明 relevant doc 和 intruder doc 的 atom contribution 关系不健康。

### 3.3 SAE-Only Deep Recall

目标：

```text
不使用 BM25 fusion，只看 SAE sparse space 自身是否能把 qrel positives 放入候选池。
```

核心指标：

| metric | 解释 |
| --- | --- |
| `SAE R@100` | sparse top100 是否能覆盖 qrel positives |
| `SAE R@1000` | sparse deep candidate pool 的 ceiling |
| `query_hit@100` | query 级别 top100 hit |
| `query_hit@1000` | query 级别 top1000 hit |
| `first_positive_rank` | 第一个 positive 在 SAE ranking 中的位置 |
| `positive_in_sae_top1000` | positive 是否至少 deep recoverable |
| `absent_positive_rate` | positive 完全不在 SAE@1000 的比例 |
| `compressible_1000_to_100_rate` | 已在 SAE@1000 的 positive 有多少能进入 top100 |

判读方式：

- Stage-A 的 SAE@100 不应被当成最终模型指标，但 SAE@1000 很重要；
- SAE@1000 高说明 Stage-B/C/D 有候选基础；
- SAE@1000 高但 PAE fanout 很差，说明 coverage 可能靠高频 atom 堆出来；
- SAE@100 高但 dense preservation 差，说明 sparse space 可能偏离 PPLX teacher。

---

## 4. 不做的评估

### 4.1 不把 BM25+SAE full retrieval 当作 Stage-A 主评估

原因：

```text
Stage-A 没有 qrel ranking loss；
没有 hard negative ordering；
没有 BM25+SAE fusion calibration；
query-doc ranking 不是 Stage-A 的训练目标。
```

因此：

- 不用 BM25+SAE `MRR@20` / `MAP@100` 选择 Stage-A checkpoint；
- 不用 fused ranking 判断 Stage-A 是否“训练得好”；
- 可保留历史 fixed-profile full eval 数字作为背景，但不作为本计划主输出。

### 4.2 不重训

本计划只做离线 eval：

```text
不重新训练；
不删除 checkpoint；
不改远端分支；
不把 test qrels 用回训练。
```

---

## 5. 输出目录建议

建议统一输出到：

```text
/home/huoju/leask/runs/full-stagea-eval-v1
```

目录结构：

```text
/home/huoju/leask/runs/full-stagea-eval-v1/
  manifest/
    checkpoints.json
    eval_config.json
  dense_preservation/
    <checkpoint_name>/dense_preservation.json
    <checkpoint_name>/dense_preservation.md
  pae_geometry/
    <checkpoint_name>/pae_geometry.json
    <checkpoint_name>/pae_geometry.md
  sae_deep_recall/
    <checkpoint_name>/sae_deep_recall.json
    <checkpoint_name>/sae_deep_recall.md
  matrix/
    full_stagea_eval_matrix.json
    full_stagea_eval_matrix.md
  logs/
    <checkpoint_name>.log
```

每个 checkpoint 必须记录：

```text
checkpoint path
checkpoint sha256 或 tensor hash
stage
run_name
init_checkpoint / resume_checkpoint
eval corpus
doc_active_k
query_active_k
max_df_ratio
top_k
deep_top_k
script commit
command
log path
```

---

## 6. 最终汇总表

最终报告至少包含三张表。

### 6.1 Dense Preservation Matrix

| checkpoint | dense->SAE Jaccard@100 | dense@100 in SAE@100 | dense@100 in SAE@1000 | Spearman | inversion | query atom Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m160a_stagea_v1_best` | | | | | | |
| `m160a_stagea_v1_latest` | | | | | | |
| `m160a_stagea_cont_e3_best` | | | | | | |
| `m160a_stagea_cont_e3_latest` | | | | | | |
| `m160a_broad_stageb` | | | | | | |
| `b2_recall020_broad_step12000` | | | | | | |
| `m180a_stagea_best` | | | | | | |
| `m180a_stagea_latest` | | | | | | |
| `m180b_indexed_stageb` | | | | | | |

### 6.2 PAE / Utilization Matrix

| checkpoint | active atoms | query live atoms | dead query ratio | top1% postings share | doc DF Gini | postings touched | accumulator entries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m160a_stagea_v1_best` | | | | | | | |
| `m160a_stagea_v1_latest` | | | | | | | |
| `m160a_stagea_cont_e3_best` | | | | | | | |
| `m160a_stagea_cont_e3_latest` | | | | | | | |
| `m160a_broad_stageb` | | | | | | | |
| `b2_recall020_broad_step12000` | | | | | | | |
| `m180a_stagea_best` | | | | | | | |
| `m180a_stagea_latest` | | | | | | | |
| `m180b_indexed_stageb` | | | | | | | |

### 6.3 SAE-Only Deep Recall Matrix

| checkpoint | SAE R@100 | SAE R@1000 | query hit@100 | query hit@1000 | first positive rank | absent positive rate | compressible 1000->100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m160a_stagea_v1_best` | | | | | | | |
| `m160a_stagea_v1_latest` | | | | | | | |
| `m160a_stagea_cont_e3_best` | | | | | | | |
| `m160a_stagea_cont_e3_latest` | | | | | | | |
| `m160a_broad_stageb` | | | | | | | |
| `b2_recall020_broad_step12000` | | | | | | | |
| `m180a_stagea_best` | | | | | | | |
| `m180a_stagea_latest` | | | | | | | |
| `m180b_indexed_stageb` | | | | | | | |

---

## 7. 决策问题

这次 eval 完成后，应回答以下问题。

### 7.1 Stage-A best vs latest

```text
m160a_stagea_v1_best 是否真的比 latest 更适合做 Stage-B init？
还是 latest 虽然 fanout 更高，但 deep recall 更适合作为后续训练基础？
```

重点看：

- dense preservation；
- SAE R@1000；
- top1% postings share；
- atom DF Gini；
- query local continuity。

### 7.2 continuation 是否必要

```text
m160a_stagea_cont_e3_latest 相比 m160a_stagea_v1_latest 是否带来实质改善？
```

重点看：

- SAE@1000 是否提升；
- fanout 是否可控；
- query continuity 是否改善；
- positive-negative atom margin 是否改善。

### 7.3 Stage-B 改变了什么

```text
m160a_broad_stageb 相比 m160a_stagea_cont_e3_latest，
到底是提升 sparse candidate coverage，还是主要改变 ranking calibration？
```

重点看：

- SAE-only deep recall；
- dense preservation；
- atom utilization；
- high-DF atom concentration。

### 7.4 B2 recall020 的收益是否健康

```text
b2_recall020_broad_step12000 是否在不破坏 PPLX geometry 的前提下提升 SAE-only deep recall？
```

重点看：

- dense preservation 是否明显下降；
- SAE R@100 / R@1000 是否提升；
- postings touched 是否下降；
- top1% postings share / doc DF Gini 是否改善。

### 7.5 M180 clean Stage-A 是否优于 M160A lineage

```text
m180a_stagea_latest 是否比 m160a_stagea_cont_e3_latest 更适合作为新 Stage-B init？
```

重点看：

- dense preservation；
- query continuity；
- SAE@1000；
- atom concentration；
- M180B 相对 M180A 的 geometry drift。

---

## 8. 验收标准

评估完成后必须交付：

```text
1. 每个 checkpoint 的 raw JSON eval 输出；
2. 每个 checkpoint 的 markdown 摘要；
3. 一个统一 matrix JSON；
4. 一个统一 matrix markdown；
5. checkpoint provenance 表；
6. 对 best/latest、Stage-A->Stage-B、M160A->M180A 的结论；
7. 明确说明哪些 checkpoint 只是 analysis/control，不应作为主线候选。
```

不接受只有单项指标的结论。每个 checkpoint 至少要同时解释：

```text
dense preservation
SAE-only deep recall
PAE atom utilization
fanout / postings cost
query-side continuity
```
