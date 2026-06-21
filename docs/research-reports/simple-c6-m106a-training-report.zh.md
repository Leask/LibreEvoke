# Simple C6 与 M106A 路线项目报告

日期：2026-06-18

本文面向需要快速接手 SAE 检索训练结果的同事，重点解释两条路线：

- `simple_c6`：M160A 主线中当前最有价值的 `.pt` checkpoint，核心产物是
  `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt`。
- `M106A`：M105/M106 postings residual ranker 线上的 qrel-hard 参数探针。它
  不是被提升的最佳 checkpoint，而是一个重要负向证据：只提高 qrel/pairwise
  压力并不能显著超过 M105。

## 1. 总结结论

`simple_c6` 的价值在于把 M160A 的 C6 训练缩成一个干净实验：复用 official
non-test dense-miss rows，从 clean broad Stage-B checkpoint 初始化，只保留
`multi-positive CE`，并固定 BM25/SAE fusion scale。它的 full-corpus fixed-profile
结果显示：虽然 BM25+SAE R@100 略低于 complex C6，但 MRR@20、MAP@100、
SAE-only R@100、SAE@1000 ceiling 和 fanout 都更好，因此它是 M160A 当前主
checkpoint。

`M106A` 的价值在于排除一条看似直接的路线：在 M105 multiconfig postings
ranker 上把 qrel/pairwise 权重加大，并没有带来有效提升。M106 报告的真正
正向结论是：Stage-B ranker 更受监督数据规模限制，后续应扩大 M81 human-qrel
训练面，而不是只调 loss 权重。

## 2. 关键产物

| 路线 | 产物 | 状态 | 说明 |
| --- | --- | --- | --- |
| `simple_c6` | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt` | 本机存在 | 129M；标准 PyTorch checkpoint |
| `simple_c6` summary | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_summary.json` | 本机存在 | candidate-surface best event |
| `simple_c6` events | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/events.jsonl` | 本机存在 | 每次 eval 的 loss/metric |
| M106A | `/home/huoju/leask/runs/m106-qrel-hard-v1` | 本机未找到 | 文档记录路径；当前机器无 run root |
| M106C 对照 | `/home/huoju/leask/runs/m106-m81-train2000-stageb-v1` | 本机未找到 | M106 中真正正向的监督规模探针 |

M106A 因为当前机器上没有 run root，本报告对它的描述来自
`docs/research-reports/sae-m106-stage-b-supervision-scale-results-report.md`
和对应训练代码。

## 3. Simple C6 路线

### 3.1 目标

M160A 的目标是把 1024 维 dense embedding 中有用的 score geometry 压缩成可倒排
索引的 sparse atoms：

```text
dense embedding -> AdaptiveTopKSAE -> top-k sparse atoms -> sparse dot score
BM25 score + SAE score -> fixed fusion -> top-k ranking
```

`simple_c6` 不再继续保护完整 dense teacher geometry，也不继续学习全局
fusion calibrator。它只回答一个问题：

```text
如果固定 BM25/SAE fusion scale，只用 qrel multi-positive CE 训练 sparse score
geometry，会不会比复杂多目标 C6 更好？
```

结论是会：simple C6 的 MRR/MAP、SAE-only 和 fanout 更好。

### 3.2 模型结构

模型是 `diffsae` 的 `AdaptiveTopKSAE` 加 `DifferentiableSparseRetriever`：

```text
d_model = 1024
n_features = 16384
feature_k = 96
dynamic_k = false
SparseDotConfig(normalize=true, score_scale=20.0)
```

结构含义：

- query/doc embedding 都是 1024 维；
- SAE encoder 把 embedding 投到 16384 个 latent atoms；
- 每条 query/doc 固定保留 top-96 active atoms；
- query 和 doc 默认共享同一套 SAE 参数；
- retriever 用 sparse dot score 产生 SAE 排序分数；
- 最终 serving profile 使用 `SAE=1.0, BM25=0.45` 的 fixed score fusion。

关键代码摘录：

```python
# scripts/research_sae_m130_bm25sae_stage_b_train.py
def build_retriever(*, args, device):
    sae = AdaptiveTopKSAE(
        d_model=1024,
        n_features=args.n_features,
        fixed_k=args.feature_k,
        dynamic_k=False,
        k_max=max(args.feature_k + 1, args.n_features),
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=args.retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    payload = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
    retriever.load_state_dict(payload['model'])
    retriever.to(device)
    return retriever
```

训练 wrapper 固定传入模型规模：

```bash
# scripts/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh
python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --candidate-k "$STAGE_C_CANDIDATE_K" \
    --n-features 16384 \
    --feature-k 96 \
    --steps "$STAGE_C_STEPS" \
    --batch-size "$STAGE_C_BATCH_SIZE" \
    --device cuda \
    $STAGE_C_TRAIN_EXTRA_ARGS
```

### 3.3 数据集与 candidate rows

Simple C6 复用 complex C6 的 official dense-miss rows，不重新混入 broad rows。
训练/验证 split 继承 C6 非 test qrels 纪律：

| 用途 | split |
| --- | --- |
| train rows | `fiqa:train,nfcorpus:train,scifact:train` |
| eval rows | `fiqa:dev,nfcorpus:dev,quora:dev` |

对应路径：

```text
train_rows=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
eval_rows=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
```

C6 row surface 的设计重点不是行数最大化，而是集中补 dense 能找到、但当前
BM25+SAE 找不到或排不好的正例。row category 和权重：

| row category | 含义 | weight |
| --- | --- | ---: |
| `bm25_sae_hit` | 当前 BM25+SAE 已命中正例 | 0.45 |
| `dense_miss` | dense/BM25+dense 能命中，BM25+SAE 未命中 | 4.00 |
| `candidate_hit_score_low` | BM25 或 SAE 能覆盖，但 fusion 排低 | 2.50 |
| `not_retrieved_by_controls` | control ranking 都没覆盖 | 1.50 |

关键代码摘录：

```python
# scripts/research_sae_m130_build_pplx_candidate_rows.py
def classify_row(*, relevant, bm25, dense, sae, bm25_dense, bm25_sae, top_k):
    relevant_set = set(relevant)
    bm25_set = ranking_set(bm25, top_k=top_k)
    dense_set = ranking_set(dense, top_k=top_k)
    sae_set = ranking_set(sae, top_k=top_k)
    bm25_dense_set = ranking_set(bm25_dense, top_k=top_k)
    bm25_sae_set = ranking_set(bm25_sae, top_k=top_k)

    if relevant_set & bm25_sae_set:
        return 'bm25_sae_hit'
    if relevant_set & (bm25_dense_set | dense_set):
        return 'dense_miss'
    if relevant_set & (bm25_set | sae_set):
        return 'candidate_hit_score_low'
    return 'not_retrieved_by_controls'
```

```python
# scripts/research_sae_m130_build_pplx_candidate_rows.py
return {
    'bm25_scores': [bm25_raw.get(doc_id, 0.0) for doc_id in retained],
    'candidate_doc_ids': retained,
    'dense_scores': [teacher_scores.get(doc_id, 0.0) for doc_id in retained],
    'labels': labels,
    'query_id': query_id,
    'row_category': category,
    'row_weight': row_weight,
    'source_family': source_family,
}
```

训练加载逻辑来自 `CandidateBank`：读取 `candidate_rows.jsonl`、`queries.jsonl`、
`documents.jsonl`，并过滤无正例、候选不足、embedding 缺失、正例被截断等行。

```python
# scripts/research_sae_m109_diffsae_aligned_train.py
raw_rows = read_jsonl(root / 'candidate_rows.jsonl')
query_by_id = load_embedding_map(root / 'queries.jsonl', query_ids)
doc_by_id = load_embedding_map(root / 'documents.jsonl', doc_ids)

labels.append(row_labels[:candidate_k])
dense_scores.append([float(value) for value in dense[:candidate_k]])
bm25_scores.append([float(value) for value in bm25[:candidate_k]])
row_categories.append(str(row.get('row_category') or 'unknown'))
row_weights.append(max(0.0, float(row.get('row_weight') or 1.0)))
```

### 3.4 训练方式

Simple C6 从 broad Stage-B checkpoint 启动，而不是从 complex C6 继续：

```text
init_checkpoint=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1
steps=9000
batch_size=10
candidate_k=160
eval_every=1000
```

入口脚本直接说明了实验目的：

```bash
# scripts/run_ii42_m160a_stageb_direct_c6_simple_loss_local_continue.sh
# M160A C6 simple-loss probe.
# This reuses the materialized C6 official dense-miss candidate rows, but
# starts from the clean broad Stage-B checkpoint instead of the already-trained
# complex C6 checkpoint. The objective is intentionally small:
#
#   L = multi-positive CE(BM25+SAE fused scores, qrels)
```

Simple C6 的实际参数：

```bash
# scripts/run_ii42_m160a_stageb_direct_c6_simple_loss_local_continue.sh
--fusion-normalize-sae
--weighted-row-sampling
--freeze-fusion-scales
--initial-sae-scale 1.0
--initial-bm25-scale 0.45
--loss-recall 0.0
--loss-single-ce 0.0
--loss-multi-ce 1.0
--loss-teacher-kl 0.0
--loss-complement 0.0
--loss-final-hard-pairwise 0.0
--loss-sae-hard-pairwise 0.0
--loss-reconstruction 0.0
--loss-k-budget 0.0
--loss-scale-regularization 0.0
--selection-hit-k 20
--selection-hit-weight 1.3
--selection-mrr-weight 0.8
--selection-scale-drift-weight 0.0
```

实现注意：当前计划仓库中的同名 trainer 版本缺少 `--freeze-fusion-scales`
argparse；实际运行 wrapper 挂载的是
`/home/huoju/leask/psql_bm25s_sae`，该执行仓库版本包含这个参数并冻结 scale
梯度：

```python
# /home/huoju/leask/psql_bm25s_sae/scripts/research_sae_m130_bm25sae_stage_b_train.py
parser.add_argument(
    '--freeze-fusion-scales',
    action='store_true',
    help='Keep the global SAE/BM25 fusion scales fixed at their initial values.',
)

sae_scale = torch.nn.Parameter(scale_init(args.initial_sae_scale).to(device))
bm25_scale = torch.nn.Parameter(scale_init(args.initial_bm25_scale).to(device))
optimizer_groups = [{'params': retriever.parameters()}]
if args.freeze_fusion_scales:
    sae_scale.requires_grad_(False)
    bm25_scale.requires_grad_(False)
else:
    optimizer_groups.append({'params': [sae_scale, bm25_scale], 'weight_decay': 0.0})
```

### 3.5 Loss 设计

Trainer 会计算多种 loss，但 simple C6 通过参数只保留 `loss_multi_ce`：

```python
# scripts/research_sae_m130_bm25sae_stage_b_train.py
final_scores = final_bm25_sae_scores(
    out.scores,
    bm25_scores,
    sae_scale=sae_scale,
    bm25_scale=bm25_scale,
    normalize_sae=args.fusion_normalize_sae,
    bm25_mode=args.fusion_bm25_mode,
)

loss_multi = multi_positive_cross_entropy_loss(
    final_scores,
    labels,
    temperature=args.ce_temperature,
)

loss = (
    args.loss_recall * loss_recall
    + args.loss_single_ce * loss_single
    + args.loss_multi_ce * loss_multi
    + args.loss_teacher_kl * loss_teacher
    + args.loss_complement * loss_complement
    + args.loss_final_hard_pairwise * loss_final_hard
    + args.loss_sae_hard_pairwise * loss_sae_hard
    + args.loss_reconstruction * loss_reconstruction
    + args.loss_k_budget * loss_k
    + args.loss_scale_regularization * loss_scale
)
```

因此 simple C6 的实际目标可以写成：

```text
L = CE_multi(final_score, qrels)
final_score = 1.0 * normalized(SAE_sparse_dot) + 0.45 * normalized(BM25)
```

这和 complex C6 的差别很大。Complex C6 同时使用：

```text
loss_recall=1.35
loss_multi_ce=1.0
loss_teacher_kl=0.65
loss_complement=0.75
loss_scale_regularization=0.01
```

Simple C6 的设计含义：

- 不保护 dense teacher 完整排序；
- 不用 reconstruction / k budget 继续约束 autoencoder；
- 不用 complement loss 单独补 BM25 弱项；
- 不学习全局 BM25/SAE scale；
- 只让 qrel 正例在同 query candidate set 内排上去。

### 3.6 评估结果

固定 full-corpus profile：

```text
corpus_root=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
top_k=100
```

横向结果：

| checkpoint | BM25+SAE R@100 | MRR@20 | MAP@100 | SAE R@100 | SAE postings |
| --- | ---: | ---: | ---: | ---: | ---: |
| `broad_stageb` | 0.3114 | 0.2784 | 0.1412 | 0.2943 | 2241565 |
| `complex_c6` | 0.3354 | 0.2980 | 0.1504 | 0.3279 | 2318261 |
| `simple_c6` | 0.3334 | 0.3342 | 0.1599 | 0.3378 | 2093146 |

Geometry probe 结果：

| checkpoint | SAE R@1000 | atom margin | top1% postings share | doc DF Gini |
| --- | ---: | ---: | ---: | ---: |
| `broad_stageb` | 0.4387 | 0.1219 | 0.1582 | 0.7478 |
| `complex_c6` | 0.4903 | 0.1192 | 0.1536 | 0.7532 |
| `simple_c6` | 0.4960 | 0.1253 | 0.1461 | 0.7231 |

解读：

- `complex_c6` 的 BM25+SAE R@100 最高，但排序弱于 simple；
- `simple_c6` 的 MRR/MAP 明显最好，说明它提升的是前排排序质量；
- `simple_c6` 的 SAE-only R@100 和 SAE@1000 ceiling 最高，说明不是靠 BM25
  fusion 掩盖 SAE 本体；
- `simple_c6` 的 postings 和 concentration 更低，说明质量提升不是用高 fanout
  换来的；
- atom margin 更高主要来自降低 false-positive shared atom contribution。

## 4. M106A 路线

### 4.1 路线定位

M106A 属于 M105/M106 postings Stage-B ranker 路线，不是 M160A `diffsae`
checkpoint 路线。它训练的是一个轻量 residual ranker，用于在 postings-generated
candidate set 上修正固定 BM25+SAE scorer。

M106A 的实验定义：

```text
run=/home/huoju/leask/runs/m106-qrel-hard-v1
qrel_weight=1.25
teacher_weight=0.35
pairwise_weight=0.80
pairwise_negatives=128
regularization_weight=0.020
```

结果：没有显著超过 M105。M106 报告中的 eval average NDCG delta：

| Run | Split | Recall@100 delta | MRR@20 delta | NDCG@10 delta | MAP@100 delta |
| --- | --- | ---: | ---: | ---: | ---: |
| M105 | eval | +0.0022 | +0.0100 | +0.0044 | +0.0047 |
| M106A | eval | +0.0022 | +0.0100 | +0.0043 | +0.0047 |

因此 M106A 的结论是负向的：只加大 qrel/pairwise 压力不能解决问题。

### 4.2 M106A 继承的 M105 模型结构

模型类是 `BatchedCandidateResidualRanker`。它不是重新训练 SAE atoms，而是在
已有 BM25/SAE candidate scores 上学习一个 query-conditioned scale、BM25*SAE
cross term 和 candidate residual：

```python
# scripts/research_sae_m101_batched_stage_b_ranker.py
class BatchedCandidateResidualRanker(nn.Module):
    def __init__(self, *, query_feature_dim, candidate_feature_dim, hidden_dim, residual_max):
        super().__init__()
        self.scale_head = nn.Sequential(
            nn.Linear(query_feature_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.cross_logit = nn.Parameter(torch.tensor(-2.0))
        self.residual_logit = nn.Parameter(torch.tensor(-1.5))
        self.residual = nn.Sequential(
            nn.Linear(candidate_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
            nn.GELU(),
            nn.Linear(max(8, hidden_dim // 2), 1),
        )
        self.residual_max = float(residual_max)

    def forward(self, batch, indices):
        query_features = batch.query_features[indices]
        candidate_features = batch.candidate_features[indices]
        bm25 = batch.bm25[indices]
        sae = batch.sae[indices]
        raw_scale = self.scale_head(query_features).squeeze(-1)
        sae_scale = F.softplus(raw_scale) + 1.0e-4
        cross = torch.sigmoid(self.cross_logit)
        residual_weight = self.residual_max * torch.sigmoid(self.residual_logit)
        residual = torch.tanh(self.residual(candidate_features)).squeeze(-1)
        return (
            bm25
            + sae_scale[:, None] * sae
            + cross * bm25 * sae
            + residual_weight * residual
        )
```

直观上，M106A 训练的是：

```text
score = BM25 + query_scale(query_features) * SAE
        + cross * BM25 * SAE
        + bounded_residual(candidate_features)
```

这条路线适合做低成本 scorer calibration，不适合替代 SAE checkpoint 训练。

### 4.3 数据集与候选生成

M106A 保持 M105 的四个 candidate configs：

```text
d8_p16_bm25100
d8_p32_bm25100
d16_p16_bm25100
d16_p32_bm25100
```

M105 数据面：

| 字段 | 值 |
| --- | ---: |
| Documents | 30059 |
| Queries | 886 |
| Runtime rows | 3544 |
| Train rows | 2468 |
| Validation rows | 532 |
| Holdout rows | 544 |
| Latent run | `m96_k512` |

加载逻辑：

```python
# scripts/research_sae_m105_multiconfig_postings_stage_b.py
documents = load_text_records(args.corpus_root / 'documents.jsonl')
queries = load_text_records(args.corpus_root / 'queries.jsonl')
qrels = load_qrels(args.corpus_root / 'quality_qrels.json')
latent_root = args.corpus_root / args.latent_run
doc_latents = load_latent_records(latent_root / 'doc_latents.jsonl')
query_latents = load_latent_records(latent_root / 'query_latents.jsonl')
```

runtime rows 由 postings 路线生成：选 query SAE terms、按 postings 取 SAE
candidates、取 BM25 top-k，然后 union 成候选集：

```python
# scripts/research_sae_m103_postings_runtime_candidate_path.py
selected_terms = select_terms(
    context.full_terms,
    strategy='top_weight',
    active_dims=config.active_dims,
    postings_per_dim=config.postings_per_dim,
    doc_indices_by_dim=doc_indices_by_dim,
    df=df,
    doc_count=len(documents),
)
sae_candidates, sae_postings_touched = generate_candidates(
    selected_terms,
    doc_indices_by_dim=doc_indices_by_dim,
)
bm25_candidates = top_doc_indices(
    context.bm25_scores,
    config.bm25_candidate_k,
)
candidates = sorted(set(sae_candidates) | bm25_candidates)
```

query split 在 M105/M106A 中按 query id 稳定划分，避免同一 query 在不同 config
中同时进入 train 和 holdout：

```python
# scripts/research_sae_m105_multiconfig_postings_stage_b.py
train_cut = max(1, int(count * 0.70))
validation_cut = max(train_cut + 1, int(count * 0.85))
validation_cut = min(validation_cut, count - 1)
```

### 4.4 M106A 训练方式与 loss

最接近 M106A 的入口是 M105 的 multiconfig runner；M106A 等价于用同一 runner
覆盖 loss 权重：

```bash
# scripts/run_sae_m105_multiconfig_postings_stage_b.sh
docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$REPO:/workspace" \
    -v /home/huoju/leask/data:/home/huoju/leask/data \
    -v /home/huoju/leask/runs:/home/huoju/leask/runs \
    -e PYTHONPATH=/workspace/scripts \
    -w /workspace "$IMG" \
    python3 scripts/research_sae_m105_multiconfig_postings_stage_b.py \
        --corpus-root "$CORPUS_ROOT" \
        --latent-run "$LATENT_RUN" \
        --m101-export-json "$M101_EXPORT_JSON" \
        --output-dir "$RUN" \
        --candidate-configs "$CANDIDATE_CONFIGS" \
        --epochs "$EPOCHS" \
        --device cuda
```

M105 默认 loss 权重：

```text
teacher_weight=0.55
qrel_weight=0.85
pairwise_weight=0.45
regularization_weight=0.025
pairwise_negatives=48
```

M106A 覆盖为：

```text
teacher_weight=0.35
qrel_weight=1.25
pairwise_weight=0.80
regularization_weight=0.020
pairwise_negatives=128
```

loss 实现：

```python
# scripts/research_sae_m104_postings_stage_b_ranker.py
def train_loss(
    model,
    batch,
    indices,
    *,
    qrel_weight,
    teacher_weight,
    pairwise_weight,
    regularization_weight,
    fixed_sae_weight,
    teacher_temperature,
    pairwise_negatives,
):
    scores = model(batch, indices)
    labels = batch.labels[indices]
    bm25 = batch.bm25[indices]
    sae = batch.sae[indices]
    mask = batch.mask[indices]
    log_probs = masked_log_softmax(scores, mask)
    qloss = qrel_loss(scores, labels, mask)
    target = fixed_teacher_targets(
        bm25,
        sae,
        mask,
        fixed_sae_weight=fixed_sae_weight,
        temperature=teacher_temperature,
    )
    tloss = (target * (torch.log(target.clamp_min(1.0e-12)) - log_probs)).sum(dim=1)
    fixed_teacher = bm25 + fixed_sae_weight * sae
    ploss = batched_pairwise_rank_loss(
        scores,
        labels,
        fixed_teacher,
        mask,
        max_negatives=pairwise_negatives,
    )
    reg = ((scores - fixed_teacher).square() * mask.float()).sum(dim=1)
    reg = reg / mask.float().sum(dim=1).clamp_min(1.0)
    loss = qrel_weight * qloss + teacher_weight * tloss
    loss = loss + pairwise_weight * ploss + regularization_weight * reg
    return loss.mean()
```

M106A 实际是把这个 loss 调向更强 qrel/hard-negative pressure。它失败说明问题
不在“qrel 权重太小”这么简单。

### 4.5 M106 系列对 M106A 的解释

M106 同时测试了三种解释：

1. `M106A`：更多 qrel/pairwise 权重。结果：无有效提升。
2. `M106B`：更大的 hard-negative candidate configs。结果：大 config 提升
   recall/MAP，但 compact `d8_p16_bm25100` 基本不变。
3. `M106C`：把 M81 train human-qrel surface 从 886 query 扩到 2000 query。
   结果：NDCG delta 从 M105 的 `+0.0044` 提升到 `+0.0071`。

所以 M106A 的正确读法不是“这个 checkpoint 很强”，而是：

```text
Stage-B residual ranker 主要受监督面规模限制；
单纯加大 qrel/hard-negative loss 压力不是最有效方向。
```

## 5. 给同事的快速判断

如果要继续 M160A 主线：

- 从 `simple_c6` checkpoint 开始理解模型与训练，因为它是当前最清晰、证据最强
  的 M160A `.pt` checkpoint。
- 评估必须固定 `doc_active_k=96/query_active_k=96/max_df_ratio=0.12` 和
  `SAE=1.0/BM25=0.45`，否则会把 deployment profile 差异误读成 checkpoint
  差异。
- 后续 ablation 应保持 simple 主目标，只单独恢复一个辅助项，观察对 MRR/MAP、
  SAE@1000、atom margin、postings concentration 的边际影响。

如果要继续 M106/M105 postings ranker 线：

- 不要把 M106A 当成 promoted artifact；它是一个负向探针。
- M106 后续更应该沿 M106C/M107 的数据规模路线走：扩大 human-qrel train
  surface，并在 compact runtime config 上复验。
- M106A 的代码重点是 residual scorer 和 qrel/teacher/pairwise/reg loss，不是
  SAE atom checkpoint 训练。

## 6. 主要引用文件

- `docs/research-reports/ii42-m160a-current-status-simple-decision-report.zh.md`
- `docs/research-reports/ii42-m160a-simple-loss-pae-probe-report.zh.md`
- `docs/research-reports/ii42-m160a-simple-c6-ablation-plan.zh.md`
- `docs/research-reports/sae-m106-stage-b-supervision-scale-results-report.md`
- `docs/research-reports/sae-m105-multiconfig-postings-stage-b-results-report.md`
- `scripts/run_ii42_m160a_stageb_direct_c6_simple_loss_local_continue.sh`
- `scripts/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh`
- `scripts/run_ii42_m160a_stageb_direct_c6_official_dense_miss_spark.sh`
- `scripts/research_sae_m130_bm25sae_stage_b_train.py`
- `/home/huoju/leask/psql_bm25s_sae/scripts/research_sae_m130_bm25sae_stage_b_train.py`
- `scripts/research_sae_m130_build_pplx_candidate_rows.py`
- `scripts/research_sae_m109_diffsae_aligned_train.py`
- `scripts/research_sae_m105_multiconfig_postings_stage_b.py`
- `scripts/research_sae_m104_postings_stage_b_ranker.py`
- `scripts/research_sae_m101_batched_stage_b_ranker.py`
- `scripts/research_sae_m103_postings_runtime_candidate_path.py`
