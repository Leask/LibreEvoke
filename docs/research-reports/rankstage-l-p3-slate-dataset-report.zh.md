# RankStage-L P3 Slate Dataset Report

日期：2026-07-03

## 结论

Step 4 已开始。当前已完成 validation slate 构建，并完成 train q128/surface 小规模
teacher scoring + slate smoke，用于固化 `depth100` teacher student 目标和 B800 top20
positive guard 字段。当前还不是 full train teacher scoring，也没有启动 student 训练。

核心方向已更新到 stepwise plan：

```text
primary teacher target = Qwen3-Reranker-4B-fixedtok depth100
Qwen8 role = validation upper-bound / later calibration only
training objective = maximize NDCG@20 while preserving B800 top20 judged positives
do not blindly distill depth100 teacher regressions
```

## Plan Update

已更新：

```text
docs/research-reports/rankstage-l-stepwise-experiment-plan.zh.md
```

新增约束：

1. `depth100` 是 primary student target。
2. `depth200` 只作为 upper-bound NDCG/headroom probe。
3. `depth50` 作为 conservative fallback / ablation。
4. slate 必须包含 `b800_top20_positive_guard`。
5. student loss 必须显式包含 `L_top20_positive_preservation`，且其优先级高于 teacher KL。
6. P3 q128 对比后，Qwen4 是主线 full-train teacher；Qwen8 暂不跑 full train，等 Qwen4
   路线稳定收益后再考虑。

## Validation Slate

远端输出：

```text
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/validation_depth100_qwen8/
rankstage_l_slate_validation_qwen8_depth100.jsonl
rankstage_l_slate_validation_qwen8_depth100_query_summary.csv
rankstage_l_slate_validation_qwen8_depth100_manifest.json
rankstage_l_slate_validation_qwen8_depth100_report.zh.md
```

构建设置：

```text
manifest_id = rankstage-l-eval-daa989a56bf74e3a
teacher = Qwen3-Reranker-8B-fixedtok
split = validation
slate_depth = 200
primary_teacher_depth = 100
diagnostic_teacher_depth = 200
```

Validation slate 结果：

| metric | value |
|---|---:|
| input validation queries | 1623 |
| slate queries | 1560 |
| missing teacher score rows | 63 |
| unaligned teacher score rows | 0 |
| slate JSONL rows | 1560 |
| slate JSONL size | 149 MiB |
| guard candidates | 1802 |
| guard conflicts | 40 |
| guard query losses | 6 |
| queries with positive in 21-100 | 123 |
| queries recovered 21-100 positive to top20 | 55 |

Guard by cohort：

| cohort | queries | guard candidates | teacher conflicts | query hit@20 losses |
|---|---:|---:|---:|---:|
| rrf_hit_control | 1424 | 1802 | 40 | 6 |
| headroom_21_50 | 43 | 0 | 0 | 0 |
| boundary_51_100 | 21 | 0 | 0 | 0 |
| headroom_101_800 | 27 | 0 | 0 | 0 |
| pool_miss | 45 | 0 | 0 | 0 |

Positive candidate buckets inside slate：

| bucket | positive candidates |
|---|---:|
| top20 | 1802 |
| 21-50 | 164 |
| 51-100 | 99 |
| 101-200 | 112 |

解释：validation slate 复现了 depth100 的 6 个 `rrf_hit_control` hit@20 regression。
训练时需要利用 1802 个 B800 top20 judged positive guard，其中 40 个与 depth100 teacher
top20 排序冲突；这 40 个候选级冲突是 `L_top20_positive_preservation` 的直接监督来源。

## Slate Schema

每个 JSONL 行对应一个 query，`candidates` 保持 B800 原始顺序。

关键 query 字段：

```text
surface
query_id
query_text_ref
split
dataset
source_family
baseline_cohort
baseline_first_positive_rank
baseline_metrics
teacher_depth100_metrics
b800_top20_positive_guard_count
b800_top20_positive_teacher_conflict_count
b800_top20_positive_query_loss
has_positive_21_100
recovered_positive_21_100_to_top20
```

关键 candidate 字段：

```text
doc_id
doc_text_ref
original_rank
candidate_bucket
label
qrel_label
bm25_score
dense_score
b800_rank_prior
b800_top20_flag
b800_top20_positive_guard
teacher_score_depth100
teacher_rank_depth100
teacher_score_depth200
teacher_rank_depth200
```

注意：当前 slate 使用 `query_text_ref` / `doc_text_ref`，没有内联全文。训练脚本需要从
BEIR official root 或 m150 root 解析文本；P0 candidate root 中 `queries.jsonl`、
`documents.jsonl`、`quality_qrels.json` 是 broken symlink，不能作为文本来源。

## Train Q128 Smoke

因为当前没有 train split 的 Qwen8 teacher score，已启动小规模 train smoke，验证 train
slate 生成路径：

```text
session = rankstage_l_p3_qwen8_t100_train_q128
pane PID = 469928
log = /home/huoju/leask/logs/rankstage_l_p3_qwen8_t100_train_q128.log
command = /home/huoju/leask/logs/rankstage_l_p3_qwen8_t100_train_q128.command.txt
run script = scripts/run_rankstage_l_p3_train_q128_smoke_gpu0.sh
```

设置：

```text
split = train
max_queries_per_surface = 128
top_k = 100
model = Qwen3-Reranker-8B-fixedtok
gpu = docker --gpus device=0
CUDA_VISIBLE_DEVICES = 0
```

输出目标：

```text
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_teacher_scores/
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_depth100_qwen8/
```

任务已完成。GPU0 峰值与前序 Qwen8 fixed run 一致，约 `18538 MiB`；GPU1 全程保持
`1 MiB/0%`。结束后 GPU0/GPU1 均空闲，且无残留 `rankstage_l_*` tmux session。

Teacher scoring 输出：

```text
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_teacher_scores/
Qwen3-Reranker-8B-fixedtok_top100_train_q128_smoke.scores.jsonl
Qwen3-Reranker-8B-fixedtok_top100_train_q128_smoke.scores_long.jsonl
Qwen3-Reranker-8B-fixedtok_top100_train_q128_smoke.summary.json
```

Teacher scoring coverage：

| metric | value |
|---|---:|
| input train queries | 256 |
| scored queries | 254 |
| scored query-doc pairs | 25400 |
| mix_dev_fullold scored | 126 |
| qa_heldout scored | 128 |
| missing query text | 1 |
| missing doc-text queries | 1 |
| missing doc text total | 7 |
| wanted query texts | 256 |
| found query texts | 255 |
| wanted doc texts | 18352 |
| found doc texts | 18308 |

缺失样本：

```text
missing query text:
  stackexchange:dba.stackexchange.com:q:105910

missing doc text query:
  beir15:cqadupstack:synq:00002903
  missing stackexchange:dba.stackexchange.com docs = 7
```

Train q128 slate 输出：

```text
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_depth100_qwen8/
rankstage_l_slate_train_q128_qwen8_depth100.jsonl
rankstage_l_slate_train_q128_qwen8_depth100_query_summary.csv
rankstage_l_slate_train_q128_qwen8_depth100_manifest.json
rankstage_l_slate_train_q128_qwen8_depth100_report.zh.md
```

Train q128 slate 结果：

| metric | value |
|---|---:|
| input queries after deterministic q128/surface selection | 256 |
| slate queries | 254 |
| missing teacher score rows | 2 |
| unaligned teacher score rows | 0 |
| guard candidates | 261 |
| guard conflicts | 2 |
| guard query losses | 1 |
| queries with positive in 21-100 | 22 |
| queries recovered 21-100 positive to top20 | 16 |

Guard by surface：

| surface | queries | guard candidates | teacher conflicts | query hit@20 losses |
|---|---:|---:|---:|---:|
| mix_dev_fullold | 126 | 134 | 1 | 0 |
| qa_heldout | 128 | 127 | 1 | 1 |

Guard by cohort：

| cohort | queries | guard candidates | teacher conflicts | query hit@20 losses |
|---|---:|---:|---:|---:|
| rrf_hit_control | 231 | 261 | 2 | 1 |
| headroom_21_50 | 10 | 0 | 0 | 0 |
| boundary_51_100 | 8 | 0 | 0 | 0 |
| pool_miss | 5 | 0 | 0 | 0 |

Positive candidate buckets inside train q128 slate：

| bucket | positive candidates |
|---|---:|
| top20 | 261 |
| 21-50 | 19 |
| 51-100 | 14 |

注意：第一次 train slate build 的 q128 smoke 统计里 `input_queries/missing_teacher_score_rows`
虚高，因为 builder 没有按 scorer 的 stable-bucket order 先截取 q128。已修复
`scripts/build_rankstage_l_slate_dataset.py`，重建后统计为 `input_queries=256`、
`missing_teacher_score_rows=2`，与 teacher scoring coverage 对齐。

## Qwen4 vs Qwen8 Q128 Compare

按用户要求，低成本 teacher 也跑同样的 train q128/top100 smoke。低成本候选先选
`Qwen3-Reranker-4B-fixedtok`，因为它在 P2 fixed top100 validation smoke 中 clean pass，
且质量明显高于 0.6B。

Qwen4 远端任务：

```text
session = rankstage_l_p3_qwen4_t100_train_q128
pane PID = 472189
log = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_q128.log
command = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_q128.command.txt
run script = scripts/run_rankstage_l_p3_train_q128_teacher_smoke_gpu0.sh
```

Qwen4 输出：

```text
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_teacher_scores_Qwen3-Reranker-4B-fixedtok/
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_depth100_Qwen3-Reranker-4B-fixedtok/
```

成本对比：

| teacher | scored queries | scored pairs | batch | elapsed | peak GPU0 memory | GPU1 |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-Reranker-8B-fixedtok | 254 | 25400 | 2 | 3041 s | 18538 MiB | idle |
| Qwen3-Reranker-4B-fixedtok | 254 | 25400 | 4 | 1910 s | 10058 MiB | idle |

Qwen4 相对 Qwen8：耗时约 `0.63x`，显存约 `0.54x`。两次运行结束后 GPU0/GPU1 都空闲，
且无残留 `rankstage_l_*` tmux session。

同一批 train q128 query 的 slate 指标：

| teacher | slate queries | avg ΔNDCG@20 | avg Δhit@20 | guard conflicts | query hit@20 losses | recovered 21-100 to top20 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-Reranker-8B-fixedtok | 254 | +0.063130 | +0.059055 | 2 | 1 | 16 |
| Qwen3-Reranker-4B-fixedtok | 254 | +0.063263 | +0.066929 | 1 | 0 | 17 |

同 query pairwise 对比：

| comparison | Qwen4 better | Qwen8 better | tied |
|---|---:|---:|---:|
| candidate NDCG@20 | 30 | 21 | 203 |
| candidate hit@20 | 2 | 0 | 252 |

这批 train q128 上，Qwen4 与 Qwen8 基本打平，甚至 guard/no-harm 略好；但这只是 q128
train smoke，不足以推翻 validation upper-bound 排名。

Validation q128 的 teacher upper-bound 对比仍然是 Qwen8 更强：

| teacher | queries | ΔNDCG@20 | Δhit@20 | Δhit@50 | RRF-control lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|
| Qwen3-Reranker-4B-fixedtok top100 | 247 | +0.045450 | +0.024291 | +0.008097 | 0/0/0 |
| Qwen3-Reranker-8B-fixedtok top100 | 247 | +0.060855 | +0.024291 | +0.008097 | 0/0/0 |

Validation q128 上 Qwen8 的 `ΔNDCG@20` 高出 Qwen4 `+0.015405`，主要来自
`mix_dev_fullold`。因此当前解释是：

```text
Qwen8 = best validation upper-bound teacher
Qwen4 = viable lower-cost train teacher candidate
```

路线决策：

```text
primary_full_train_teacher = Qwen3-Reranker-4B-fixedtok depth100
hold_qwen8_full_train = true
revisit_qwen8_after = Qwen4 full train slate + student smoke shows stable validation gain
```

原因：Qwen4 在同一批 train q128 上和 Qwen8 基本打平，guard/no-harm 略好，同时耗时和
显存显著更低。Qwen8 仍是 validation upper-bound，但不值得在 Qwen4 路线稳定前优先承担
full train scoring 成本。

## Commands

Validation slate 构建：

```text
docker run --rm \
  -v /home/huoju/leask:/home/huoju/leask \
  -v /data/public/models:/data/public/models \
  -v /data/public/models/huggingface:/data/public/models/huggingface \
  -w /home/huoju/leask/runs/rankstage-l-tools-v1 \
  q1-pplx-embed:st \
  python scripts/build_rankstage_l_slate_dataset.py \
    --manifest /home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json \
    --teacher-scores /home/huoju/leask/runs/rankstage-l-p2-teacher-bakeoff-v1/Qwen3-Reranker-8B-fixedtok_top200_validation_qall_smoke.scores.jsonl \
    --teacher-label Qwen3-Reranker-8B-fixedtok \
    --split validation \
    --slate-depth 200 \
    --primary-teacher-depth 100 \
    --diagnostic-teacher-depth 200 \
    --output-root /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/validation_depth100_qwen8 \
    --output-prefix rankstage_l_slate_validation_qwen8_depth100
```

Train q128 smoke 使用 detached tmux，完整命令已记录到：

```text
/home/huoju/leask/logs/rankstage_l_p3_qwen8_t100_train_q128.command.txt
```

## Next

1. q128 train slate 结构已通过，Qwen4/Qwen8 两路 smoke 都已完成。
2. Qwen4 full train depth100 teacher scoring 已启动，完成后生成 full train slate。
3. 暂不启动 Qwen8 full train；Qwen8 只保留 validation upper-bound 与后续必要校验。
4. 在 full train slate 之前，不启动 student 训练。

## Qwen4 Full Train Run

按当前路线决策，Qwen4 full train depth100 teacher scoring 是当前主线。第一次启动使用
batch4 naive scorer；因为 scorer 只在结束时写出 scores，预计剩余仍需约 15 小时，已按用户
确认中断并重启。旧 run 中断前日志最后记录：

```text
session = rankstage_l_p3_qwen4_t100_train_qall
pane PID = 473713
log = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall.log
last_progress_rows_seen = 2275
last_scored_queries = 2210
batch_size = 4
streaming_scores = false
reuse_after_interrupt = false
```

已新增 scorer streaming write + resume：

```text
scores JSONL is appended per scored query
resume key = (surface, query_id)
resume repairs malformed or duplicate score rows before append
progress JSON is flushed every scored query
dtype = float16
attention = sdpa
torch inference mode = true
causal use_cache = false
pad_to_multiple_of = 8
```

重启前做了 q2 smoke：

```text
log = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_q2_batch8_smoke.log
command = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_q2_batch8_smoke.command.txt
scored_queries = 4
batch_size = 8
attn_implementation = sdpa
torch_dtype = float16
gpu = docker --gpus device=0
result = pass
```

当前全量重启任务：

```text
session = rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume
pane PID = 484399
log = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume.log
command = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume.command.txt
teacher = Qwen3-Reranker-4B-fixedtok
split = train
top_k = 100
max_queries_per_surface = 0
batch_size = 8
torch_dtype = float16
attn_implementation = sdpa
resume = true
flush_every = 1
length_sorted_batches = true
gpu = docker --gpus device=0
```

预期输出：

```text
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_teacher_scores_Qwen3-Reranker-4B-fixedtok/
/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/
```

启动检查：GPU0/GPU1 均从 `1 MiB/0%` 空闲状态开始；当前不运行 Qwen8 full train。

## Inference Speed Notes

原 batch4 naive scorer 在中断前约 `700 rows/hour`。加入 streaming/resume 后，batch8 +
sdpa + fp16 的 5 分钟采样约 `618 rows/hour`，主要收益是可恢复，不是吞吐提升。

已尝试更大 batch：

```text
session = rankstage_l_p3_qwen4_t100_train_qall_b16_resume
log = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall_b16_resume.log
batch_size = 16
gpu0_memory = ~16.5 GiB
5min_sample = 172 -> 219 rows
throughput = ~564 rows/hour
decision = stop; slower than batch8
```

随后加入 query 内 length-sorted batching，按 doc 文本长度组 batch 并按原 candidate 顺序写回
scores/ranks，减少 padding 浪费：

```text
session = rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume
log = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume.log
command = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume.command.txt
batch_size = 8
length_sorted_batches = true
5min_sample = 243 -> 329 rows
throughput = ~1032 rows/hour
gpu0_memory = ~15.9 GiB
gpu1 = idle
decision = keep running
```

vLLM 可用性已验证到 engine 层：

```text
image = vllm/vllm-openai:latest
vllm_version = 0.19.1
gpu = docker --gpus device=0
engine = starts on GPU0 with FlashAttention
```

但当前不能直接替换 HF scorer：RankStage-L 这里需要精确取 lowercase `yes/no` 两个 token
的二分类 log-softmax。vLLM `allowed_token_ids`、`logit_bias + top logprobs`、以及
`StructuredOutputsParams(choice=["no","yes"])` smoke 均不能稳定同时返回 lowercase
`yes` 和 `no` 的 logprob；直接使用会改变 teacher score 语义。除非后续实现自定义 logits
processor 或可验证的 full-vocab logits 路径，否则 full train 不切 vLLM。

## Qwen4 Full Train Completion

Qwen4 full train depth100 teacher scoring 与 slate build 已完成。最终任务结束时 GPU0/GPU1
均为空闲。

```text
completed_at = 2026-07-04T14:54:26+00:00
session = rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume
log = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume.log
command = /home/huoju/leask/logs/rankstage_l_p3_qwen4_t100_train_qall_b8_lensort_resume.command.txt
teacher = Qwen3-Reranker-4B-fixedtok
backend = causal_yes_no
batch_size = 8
torch_dtype = float16
attn_implementation = sdpa
length_sorted_batches = true
gpu = docker --gpus device=0
```

Teacher scoring 输出：

```text
summary = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_teacher_scores_Qwen3-Reranker-4B-fixedtok/Qwen3-Reranker-4B-fixedtok_top100_train_qall_smoke.summary.json
scores = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_teacher_scores_Qwen3-Reranker-4B-fixedtok/Qwen3-Reranker-4B-fixedtok_top100_train_qall_smoke.scores.jsonl
scores_long = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_teacher_scores_Qwen3-Reranker-4B-fixedtok/Qwen3-Reranker-4B-fixedtok_top100_train_qall_smoke.scores_long.jsonl
```

Teacher scoring coverage：

| metric | value |
|---|---:|
| input queries | 12677 |
| scored queries | 12406 |
| resume skipped queries | 236 |
| scored new queries | 12170 |
| missing query text | 49 |
| missing doc-text queries | 222 |
| missing doc-text total | 419 |
| mix_dev_fullold scored | 7854 |
| qa_heldout scored | 4552 |

Full train slate 输出：

```text
manifest = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100_manifest.json
slate = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100.jsonl
query_summary = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100_query_summary.csv
report = /home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100_report.zh.md
```

Slate summary：

| metric | value |
|---|---:|
| slate queries | 12406 |
| missing teacher score rows | 271 |
| guard candidates | 13941 |
| guard conflicts | 318 |
| guard query losses | 34 |
| queries with positive 21-100 | 911 |
| queries recovered 21-100 to top20 | 440 |
| positives in top20 | 13941 |
| positives in 21-50 | 1208 |
| positives in 51-100 | 852 |

Surface breakdown：

| surface | queries | guard candidates | guard conflicts | guard query losses |
|---|---:|---:|---:|---:|
| mix_dev_fullold | 7854 | 8932 | 170 | 16 |
| qa_heldout | 4552 | 5009 | 148 | 18 |

这个 full train slate 可作为下一步 student smoke 的主训练输入。注意 guard conflict/query loss
仍然存在，因此 student loss 必须保留 `L_top20_positive_preservation` 优先于 teacher KL 的
约束，不能盲目蒸馏 Qwen4 depth100 排序。
