# SPLARE Latent Sparse Retrieval Research Plan

日期：2026-06-15

## 0. Branch 和范围决定

新研究分支：

```text
branch: splare-latent-sparse-research
worktree: /home/huoju/Work/II-42-splare-research
base_commit: f63c13f Record M160A P0 and BEIR eval baseline
```

选择 `f63c13f` 的理由：

- 它已经包含 M160A PAE/geometry probe、P0/BEIR baseline、official BEIR eval
  计划和当前关键 evaluator 改动。
- 它还没有引入后续 Stage-D、M200、M207/M208、Qwen shadow、adapter fitting
  等大批近期实验噪声。
- 当前原工作区存在大量未提交和未跟踪文件；用 worktree 从基础 commit 建新
  branch，可以避免把旧方向的临时状态带进新方向。

本分支不是继续 Stage-A 重新训练，也不是继续 M207/M208 的 fixed-SAE
policy/adapter 路线。研究目标改为复现并改造
`Learning Retrieval Models with Sparse Autoencoders`
（arXiv:2603.13277v1）里的 SPLARE-style sparse latent retriever。

核心架构变化：

```text
旧路线:
  text -> PPLX/dense embedding -> DiffSAE/AdaptiveTopKSAE
       -> sparse atoms -> BM25+SAE fusion

新路线:
  text -> LLM hidden states at layer l -> frozen residual-stream SAE encoder
       -> token-level latent sparse features -> SPLADE-pool
       -> sequence sparse latent vector -> sparse dot product / ii42 sparse index
```

关键原则：

- 不再把当前 PPLX dense embedding SAE 当作主模型结构。
- 不再把近期 Stage-A/Stage-B/Stage-D/M207/M208 训练路线当主线迁移。
- eval harness、official BEIR 数据、baseline JSON/report、PAE-style probe
  方法继续保留。
- Python 运行继续遵守项目约束：host 不直接跑 Python；实验、训练、长任务在
  docker/tmux detached session 中执行。

## 1. 论文要点

论文链接：

```text
https://arxiv.org/html/2603.13277v1
https://arxiv.org/pdf/2603.13277
```

SPLARE 的关键做法：

- 用预训练 SAE 替换 SPLADE 的 LM-head vocabulary projection，把 LLM 中间层
  residual stream 映射到 latent vocabulary。
- 只使用 SAE encoder；SAE 参数冻结。
- 训练时 fine-tune LLM LoRA adapter，而不是训练 SAE 本身。
- token-level latent activations 用 SPLADE-style pooling 聚合成 query/doc
  sequence-level sparse vector。
- 检索分数是 query/doc sparse latent vector 的 dot product。
- 训练目标是 cross-encoder teacher score distribution 的 KL distillation，
  外加 SPLADE/FLOPS-style sparsity loss。
- inference 用 Top-K pooling 控制 query/doc active latent 数量；论文默认
  `query k=40`、`doc k=400`。
- 层选择经验：最佳层通常在模型深度约三分之二处，但层选择也可作为
  effectiveness/latency tradeoff。
- 论文强调：从头训练 projection head 很难；SAE/LM head initialization 很关键。

和当前项目的直接启发：

- 我们之前的 "dense embedding -> SAE" 路线只是在 dense vector 后做稀疏化；
  SPLARE 是 LLM token hidden states 上的 learned sparse retriever。
- 当前 PAE probe 仍有价值，但指标解释对象要从 dense-embedding atoms 改成
  LLM-SAE latent features。
- 当前 `m110_full_corpus_index_eval` 的 sparse inverted index evaluator 可以复用，
  但 encoder/checkpoint contract 要重写。
- 论文的 low-latency 目标是 Top-K latent sparse vectors；这比当前数百万
  postings/query 的 DiffSAE serving shape 更接近 ii42 应实现的生产形态。

## 2. 已迁移和保留资产

基础 commit 中已经保留：

- `scripts/research_sae_m110_full_corpus_index_eval.py`
- `scripts/research_sae_prepare_official_beir_dataset.py`
- `scripts/research_sae_m160_pae_geometry_probe.py`
- `scripts/research_sae_m160_followup_geometry_probe.py`
- `scripts/research_sae_m160_p0_report.py`
- `scripts/run_ii42_m160a_next_p0_fixed_eval.sh`
- `scripts/run_ii42_m160a_next_beir_local_smoke.sh`
- `scripts/run_ii42_m160a_beir_compare_local.sh`
- `docs/ii42-m160a-next-beir-eval-plan.zh.md`
- `docs/ii42-m160a-next-execution-plan.zh.md`
- `docs/research-reports/ii42-m160a-pae-geometry-probe-plan.md`
- `docs/research-reports/ii42-m160a-simple-loss-pae-probe-report.zh.md`
- `docs/performance/data/diagnostics/official-beir-upstream-current-2026-04-02.json`
- `docs/performance/data/diagnostics/pg18-beir-quality-matrix-current-2026-05-06.json`
- `docs/performance/data/canonical/official-beir-ids-current-2026-04-02.json`
- `docs/performance/data/canonical/official-beir-text-current-2026-04-02.json`

从旧分支额外迁移到本分支的 eval 辅助脚本：

- `scripts/collect_ii42_official_beir15_comparison.py`
- `scripts/collect_research_sae_sharded_eval.py`
- `scripts/research_sae_shard_eval_corpus.py`
- `scripts/run_ii42_official_beir15_checkpoint_eval.sh`
- `scripts/run_ii42_official_beir15_streaming_checkpoint_eval.sh`
- `scripts/run_ii42_sharded_eval_dataset_spark.sh`

这些迁移只保留评估、切片和汇总能力；不迁移 M200/M207/M208 训练和 policy
实验主线。

暂不迁移：

- M202-M204 ranking diagnostic、external reranker、PPLX adapter、teacher audit。
- M205-M206 clean label、adjudication、pseudo-positive、precision repair。
- M207 no-update/tiny warm-start/posttrain replay。
- M208 adapter fitting、canonical policy、runtime shadow、Qwen live eval。
- Stage-D/M200 后训练、runtime/shadow 工具。
- 当前旧工作区中未提交修改的训练脚本。

这些内容只作为经验教训引用，不作为新分支默认代码资产。

## 3. 当前 Baseline 和 Eval 指标

### 3.1 M130 continuity surface

来源：`sae-m130-bm25-sae-results-report.md`

数据面：

```text
corpus_root=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
documents=993,336
heldout_eval_queries=886
profile=doc_active_k=64, query_active_k=80
```

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3154 | 0.2849 | 0.2111 | 0.1391 |
| SAE | 0.3302 | 0.3471 | 0.2457 | 0.1536 |
| BM25+SAE score fusion | 0.3349 | 0.3688 | 0.2521 | 0.1626 |

Cost reference:

| Profile | SAE postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| Stage B default | 1,752,814 | 652,513 | 1.065 s |
| Stage C default `doc96/query96` | 1,980,963 | 691,958 | 1.125 s |
| Stage C clipped `doc64/query80` | 1,536,353 | 603,979 | 0.735 s |

Interpretation:

- Continuity surface 上 BM25+SAE 已经能超过 Dense 和 BM25+dense。
- 但 cost 形态很重，和 SPLARE 论文的 `query k=40/doc k=400` 目标差距大。
- 这个结果只能作为本项目内部 continuity baseline，不能替代 official BEIR gate。

### 3.2 M160A Stage-B direct continuity surface

来源：`sae-m160a-stage-a-results-report.md`

| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.2439 | 0.2211 | 0.1542 | 0.0965 |
| Dense | 0.3132 | 0.2992 | 0.2251 | 0.1504 |
| BM25+dense score fusion | 0.3173 | 0.2994 | 0.2262 | 0.1493 |
| SAE | 0.3369 | 0.3542 | 0.2487 | 0.1553 |
| BM25+SAE score fusion | 0.3421 | 0.3581 | 0.2528 | 0.1557 |

Physical diagnostics:

| Profile | SAE postings/query | Accumulator entries/query | Sparse elapsed/query |
| --- | ---: | ---: | ---: |
| M160A Stage A latest | 1,872,487 | 771,015 | 1.093 s |
| M160A latest + Stage-B direct | 2,574,658 | 847,743 | 1.420 s |

Interpretation:

- Stage-B direct 证明了 sparse representation 有检索能力。
- 但 cost 明显恶化，说明旧路线靠扩大 postings 和 calibration 获取收益。
- 新路线必须优先控制 active latent 和 postings fanout。

### 3.3 Official BEIR partial reference

来源：`docs/ii42-m160a-next-beir-eval-plan.zh.md`

远端 M160A C6 partial macro：

| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.4518 | 0.5625 | 0.4894 | 0.4195 | 0.2849 |
| `dense` | 0.5520 | 0.6726 | 0.5999 | 0.5357 | 0.3748 |
| `bm25_dense_score_fusion` | 0.5562 | 0.6734 | 0.6010 | 0.5342 | 0.3716 |
| `sae` | 0.5220 | 0.6436 | 0.5483 | 0.4791 | 0.3382 |
| `bm25_sae_score_fusion` | 0.5393 | 0.6574 | 0.5764 | 0.5055 | 0.3573 |

Interpretation:

- Official BEIR 上 dense 仍领先。
- 旧 BM25+SAE 能接近 dense，但没有超过 dense。
- 新 SPLARE 路线的 first gate 应该先追平/超过这个 official partial reference，
  再谈 full BEIR15 和产品化。

### 3.4 Official BM25/extension baseline data

数据源：

- `docs/performance/data/diagnostics/official-beir-upstream-current-2026-04-02.json`
- `docs/performance/data/diagnostics/pg18-beir-quality-matrix-current-2026-05-06.json`
- `docs/performance/data/raw/pg18-beir-extension-matrix-2026-03-31/`

主指标：

```text
ndcg@10
map@100
recall@100
precision@10
qps / query_ms / build_ms / index bytes
```

这些 baseline 用来保证新 SPLARE 结果可以同时回答两个问题：

1. 是否改善 retrieval quality。
2. 是否有足够低的 sparse retrieval cost，值得进入 ii42 native index。

## 4. PAE / Geometry Probe 指标

来源：

- `docs/research-reports/ii42-m160a-pae-geometry-probe-plan.md`
- `docs/research-reports/ii42-m160a-simple-loss-pae-probe-report.zh.md`
- `scripts/research_sae_m160_pae_geometry_probe.py`
- `scripts/research_sae_m160_followup_geometry_probe.py`

### 4.1 Fixed-profile full eval

| Checkpoint | BM25+SAE R@100 | MRR@20 | NDCG@10 | MAP@100 | SAE R@100 | SAE postings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `broad_stageb` | 0.3114 | 0.2784 | 0.2066 | 0.1412 | 0.2943 | 2,241,565 |
| `complex_c6` | 0.3354 | 0.2980 | 0.2249 | 0.1504 | 0.3279 | 2,318,261 |
| `simple_c6` | 0.3334 | 0.3342 | 0.2416 | 0.1599 | 0.3378 | 2,093,146 |

Reading:

- `simple_c6` 的 R@100 略低于 `complex_c6`，但 MRR/NDCG/MAP 和 SAE-only
  R@100 更好。
- 它的 postings 更低，说明收益不是简单扩大 fanout。

### 4.2 Deep coverage and atom utility

| Checkpoint | SAE R@100 | SAE R@1000 | Atom margin | active atom Jaccard | top1% postings share |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stagea_v1_best` | 0.2724 | 0.3911 | 0.1156 | 0.1321 | 0.0922 |
| `stagea_v1_latest` | 0.2887 | 0.4154 | 0.1052 | 0.1182 | 0.1644 |
| `stagea_cont_e3_best` | 0.2896 | 0.4294 | 0.1186 | 0.1271 | 0.1355 |
| `stagea_cont_e3_latest` | 0.2911 | 0.4321 | 0.1184 | 0.1278 | 0.1374 |
| `broad_stageb` | 0.2943 | 0.4387 | 0.1219 | 0.1482 | 0.1582 |
| `complex_c6` | 0.3279 | 0.4903 | 0.1192 | 0.1510 | 0.1536 |
| `simple_c6` | 0.3378 | 0.4960 | 0.1253 | 0.1475 | 0.1461 |

Reading:

- `simple_c6` 不是 top100 偶然排序；它也提高 SAE@1000 ceiling。
- `simple_c6` 的 positive/negative atom margin 最好，主要来自降低
  false-positive shared atom contribution。
- 没有看到 local continuity collapse。
- `simple_c6` 的 top1% postings share 低于 broad/complex，说明没有依赖少数
  高 DF generic atoms 刷指标。

### 4.3 新路线中的 PAE 转译

旧 PAE probe 保留，但指标对象需要改成 SPLARE latent features：

| PAE idea | 旧项目转译 | 新 SPLARE 转译 |
| --- | --- | --- |
| GSQ | dense-hit / BM25+SAE-miss、SAE@1000 coverage | SPLARE latent top-k 是否覆盖 qrel positives、是否保留 dense/SPLADE hits |
| SSC | query-doc shared atom contribution | latent feature shared contribution、positive/negative margin、feature DF |
| LPC | dense-neighbor query active atom Jaccard | paraphrase/query-neighbor latent stability、rank drift |
| eRank | atom usage/fanout/dead atom | LLM-SAE feature usage、Top-K saturation、query/doc l0、index posting concentration |

## 5. 当前项目主要问题

### 5.1 continuity surface 胜利没有迁移到 official BEIR

M130/M160A continuity surface 上 BM25+SAE 能超过 dense，但 official BEIR partial
上 dense 仍领先。新研究必须以 official BEIR/MTEB-like retrieval eval 为主，
不能只在 M130 PPLX all-data continuity surface 上选模型。

### 5.2 旧路线把 coverage、ranking、fanout 混在一起

旧 DiffSAE 路线多次出现：

- SAE@1000 deep coverage 有提升，但 top100 ranking 不稳定。
- BM25+SAE fusion 可能改善 Recall@100，却伤害 MAP/MRR/NDCG。
- 提升经常伴随 postings/query 和 accumulator entries/query 增长。

SPLARE 新路线必须把三件事分开记录：

```text
latent feature coverage
ranking quality
sparse retrieval cost
```

### 5.3 SAE mutation/writeback 方向风险已暴露

近期 M207/M208 证据显示，把 teacher-compatible signal 写回旧 SAE geometry
很容易产生 unsafe top-rank drift：

- raw step1 能制造 R@100 lift。
- MAP/MRR/NDCG top-rank 回退。
- demotion-cap 可以恢复 noharm，但会清掉 R@100 lift。
- adapter fitting 最终选择 canonical fallback，active adapter 没有 promotion。

因此新路线不应从这些 checkpoint 或 objective family 继续 warm-start。

### 5.4 旧模型结构和 SPLARE 论文不匹配

当前 BM25-SAE 模型的 sparse atoms 来自 dense embedding SAE。SPLARE 的 latent
features 来自 LLM hidden-state residual SAE。两者的训练信号、feature 语义、
sequence pooling、sparsity regularization 都不同。继续 Stage-A 重新训练无法回答
SPLARE 论文提出的问题。

### 5.5 Code/domain-specific risk

论文里 SPLARE 在 multilingual/out-of-domain 上更强，但 Code split 可能弱于
vocabulary-based SPLADE，因为 SAE features 对代码语义可能过于泛化。ii42 后续如果
关心 code/search，需要单独评估 code corpus 或训练 code-focused SAE，不能假设
SPLARE 全域更优。

## 6. 分阶段研究计划

### Phase 0: branch hygiene and artifact freeze

状态：已完成初始分支。

目标：

- 固定新分支基点和迁移资产。
- 将旧路线 artifact 标记为 reference-only。
- 新增 SPLARE 计划文档，作为后续执行合同。

产物：

- 本文档。
- 新 branch/worktree。
- eval/PAE/BEIR 脚本迁移清单。

验收：

- `git status` 只显示本计划文档和明确迁移的 eval 脚本。
- 当前旧工作区未被切换或清理。

### Phase 1: SPLARE model contract and encoder smoke

目标：先不训练，建立 SPLARE-style encoder 的数据合同。

任务：

1. 选第一个可运行模型组合：
   - 首选小成本：Gemma-2-2B + Gemma Scope residual SAE。
   - 第二档：Llama-3.1-8B + Llama Scope residual SAE。
2. 定义统一 sparse vector artifact：

   ```text
   query_id/doc_id
   model_id
   backbone_layer
   sae_id
   dimensions:int32[]
   weights:float32[]
   raw_l0
   pooled_l0
   top_k
   text_hash
   encoder_config_hash
   ```

3. 实现 `splare_encode` smoke：
   - capture selected LLM layer hidden states；
   - apply frozen SAE encoder；
   - SPLADE-pool token latent activations；
   - Top-K prune query/doc vectors；
   - 写 JSONL/pt sparse vectors。
4. 用 `scifact`、`nfcorpus` 各跑小样本：
   - no-train SPLARE sparse retrieval；
   - BM25、dense、BM25+dense、旧 SAE baseline 同表输出。

验收：

- no-train encoder 产出稳定 sparse vectors。
- query/doc active dimensions 可控，至少能跑 `query k=40/doc k=400` 和
  `query k=64/doc k=256` 两档。
- evaluator 能读取 SPLARE vectors，不依赖旧 DiffSAE checkpoint。

### Phase 2: eval harness adaptation

目标：把现有 full-corpus evaluator 从 DiffSAE checkpoint evaluator 改成通用
sparse-vector evaluator。

任务：

1. 将 `research_sae_m110_full_corpus_index_eval.py` 拆出通用入口：
   - 直接读取 precomputed query/doc sparse vectors；
   - 仍保留 BM25/dense/BM25+dense controls；
   - 输出同样的 metrics、rankings、cost stats。
2. 迁移 PAE probe 到 SPLARE artifact：
   - rankings-artifact probe 先跑；
   - atom/feature utility probe 后跑；
   - eRank/fanout metrics 加入 raw_l0/pooled_l0/top feature DF。
3. 增加 deterministic config hash：
   - model；
   - layer；
   - SAE；
   - pooling；
   - Top-K；
   - corpus/query split；
   - checkpoint/LoRA adapter hash。

验收：

- `scifact`/`nfcorpus` 两次同配置结果可复现。
- 输出中可以直接比较 SPLARE、旧 SAE、BM25、dense、BM25+dense。
- 不需要任何旧 Stage-A/Stage-B checkpoint 才能评估 SPLARE vectors。

### Phase 3: baselines before training

目标：先建立强 baseline，防止 SAE enthusiasm 掩盖更简单方案。

任务：

1. 跑同一数据面的 no-train SPLARE。
2. 跑 SPLADE/SparseEncoder/BGE-M3 sparse baseline，至少一项。
3. 记录模型 inference cost：
   - encoder latency；
   - query/doc sparse l0；
   - index postings；
   - retrieval latency。
4. 对齐论文指标：
   - BEIR `NDCG@10`；
   - MS MARCO `MRR@10`；
   - 项目 continuity metrics `Recall@100/MRR@20/MAP@100`。

验收：

- 如果 SPLADE/BGE-M3 明显更强且工程代价可接受，优先推进 generic weighted
  sparse index，而不是强行训练 SPLARE。
- 如果 no-train SPLARE 已经接近旧 SAE baseline，则进入 LoRA distillation。

### Phase 4: SPLARE distillation smoke

目标：复现论文训练形态的最小可行版本。

训练合同：

```text
SAE parameters: frozen
LLM parameters: LoRA only
loss: KL teacher distribution + lambda_q FLOPS + lambda_d FLOPS
teacher: cross-encoder/reranker scores or existing strong dense/reranker teacher
negative pool: positive + hard negatives
eval pooling: Top-K query/doc
```

任务：

1. 准备训练 rows：
   - MS MARCO / BEIR train/dev；
   - 当前 M130/M160 candidate rows 只作为辅助 hard-negative source；
   - official test qrels 不得进训练。
2. 先跑 1k-2k step smoke：
   - 保存 LoRA adapter；
   - 不保存或修改 SAE；
   - 每 N steps 输出 no-train vs LoRA SPLARE metrics。
3. 温度和 FLOPS 参数 sweep：
   - 论文强调 temperature 关键；
   - 初始 sweep 使用 NanoBEIR/scifact/nfcorpus 作为快速 gate。
4. 检查 collapse：
   - raw_l0 / pooled_l0；
   - feature DF；
   - query/doc active dimensions；
   - top1% postings share；
   - dead/high-DF latent features。

验收：

- smoke 不出现 l0 collapse 或 feature concentration collapse。
- LoRA 后 `NDCG@10/MRR/MAP` 相比 no-train SPLARE 有明确提升。
- Top-K pooled vectors 仍保持可检索 cost，而不是回到百万 postings/query。

### Phase 5: representative BEIR validation

目标：在 official BEIR 上验证新架构是否值得继续。

数据集顺序：

1. B0 smoke：
   - `scifact`
   - `nfcorpus`
2. B1 representative：
   - `fiqa`
   - `scidocs`
   - `cqadupstack`
   - `trec-covid`
   - `msmarco` canary
3. B2 full BEIR15：
   - 只有 B1 过 gate 后再跑。

对比对象：

- BM25
- dense
- BM25+dense score fusion
- old BM25+SAE reference
- no-train SPLARE
- trained SPLARE
- SPLADE/BGE-M3 sparse baseline

验收：

- B1 macro 不低于 M160A C6 official partial reference。
- 至少在 `NDCG@10` 或 `MAP@100` 上接近 dense；如果 Recall@100 提升但
  top-rank regression，不能推进。
- 成本指标要接近 SPLARE-style sparse vector 形态，而不是旧 DiffSAE 的
  postings/query 量级。

### Phase 6: ii42 sparse index path

目标：只有模型证明有效后，再进入系统实现。

任务：

1. 把 SPLARE vector 当作 generic weighted sparse vector 输入。
2. SQL/sidecar exact index 先验证：

   ```text
   dim_id -> [(doc_id/ctid, weight)]
   score = sum(q_weight * d_weight)
   optional score = sum(q_weight * d_weight * idf(dim))
   ```

3. native index 分三步：
   - exact top-k accumulator；
   - impact/block-max safe pruning；
   - Seismic/SINDI-inspired approximate sparse MIPS only after exact path stable。

验收：

- Native work 不早于 Phase 5。
- C index 不绑定 SPLARE 专有模型；它只接受 weighted sparse dimensions。
- SPLADE/BGE-M3/未来 SAE vectors 仍可作为同一 index 输入。

## 7. 第一轮具体执行建议

下一步不启动训练。先做四件事：

1. 写 `splare_encode` smoke 设计和 CLI contract。
2. 把 `m110_full_corpus_index_eval` 拆出 precomputed sparse vector evaluator。
3. 在 docker 中验证是否能加载 Gemma Scope 或 Llama Scope 的 residual SAE。
4. 用 `scifact/nfcorpus` 生成 no-train SPLARE sparse vectors，并跑一次 evaluator。

第一轮停止条件：

- SAE/LLM 组合无法在可用 GPU/内存中稳定 encode。
- no-train vectors l0 或 feature DF 极端异常。
- evaluator 需要大规模改动才能脱离 DiffSAE checkpoint。

第一轮通过后，才进入 LoRA distillation smoke。

## 8. 决策门

继续 SPLARE 的最低条件：

- B0 smoke 可复现。
- sparse vector cost 明显优于旧 BM25-SAE postings 形态。
- no-train 或 small-LoRA SPLARE 在至少一个 official BEIR 小集上接近旧 SAE
  reference。
- PAE/geometry probe 没有显示 high-DF feature collapse。

停止或转向 generic sparse baseline 的条件：

- SPLADE/BGE-M3 sparse baseline 质量大幅领先，且工程上更容易落地。
- SPLARE 只能通过无界 l0 或极高 doc Top-K 获得质量。
- LoRA distillation 重复出现 top-rank regression 或 feature collapse。
- 训练/推理成本超过 ii42 可接受范围。

