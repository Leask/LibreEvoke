# Q2 Stage-B B16 Judged Pair Audit

更新日期：2026-06-23

## 结论

B16 top-rank regression seeds **不能直接用于训练 repair**。

原因很具体：M311 三域 roots 的 `quality_qrels.json` 没有显式 nonpositive
judgments。FIQA 和 SciFact 只有 `1.0` 正例；NFCorpus 只有 `1.0/2.0` 正例。
因此，B5 step1500 regression queries 里排在 positive 前面的 blockers 全部是
`unjudged`，不是 safe judged negatives。

```text
safe_judged_negative_pairs = 0
```

所以当前不应该启动 250/500-step targeted repair，也不应该把这些 unjudged FP
当负例训练。

## Input

```text
ranking_root=/home/huoju/leask/runs/ii42-q2-stageb-b16-m311-toprank-rankings-v1
corpus_base=/home/huoju/leask/runs/ii42-m310b-official-roots-v1
main=b5_step1500
compare=b2_step6000,b5_step2500
datasets=fiqa,nfcorpus,scifact
```

输出：

```text
/home/huoju/leask/runs/ii42-q2-stageb-b16-m311-toprank-rankings-v1/q2_stageb_b16_judged_pair_audit.json
/home/huoju/leask/runs/ii42-q2-stageb-b16-m311-toprank-rankings-v1/q2_stageb_b16_judged_pair_audit.md
```

本地副本：

```text
docs/research-reports/q2-stageb-b16-judged-pair-audit.json
docs/research-reports/q2-stageb-b16-judged-pair-audit.md
```

## Qrels Coverage

| dataset | judged pairs | positive | nonpositive | scores |
|---|---:|---:|---:|---|
| fiqa | 1706 | 1706 | 0 | `[1.0]` |
| nfcorpus | 12334 | 12334 | 0 | `[1.0, 2.0]` |
| scifact | 339 | 339 | 0 | `[1.0]` |

这意味着：在这些 roots 上，未出现在 qrels 中的 top-ranked doc 只能判为
`unjudged`，不能判为负例。

## Regression Pair Availability

### B5 step1500 vs B2 step6000

| dataset | regression queries | blockers before positive | unjudged blockers | judged nonrel blockers | safe pairs |
|---|---:|---:|---:|---:|---:|
| fiqa | 143 | 3842 | 3842 | 0 | 0 |
| nfcorpus | 79 | 1458 | 1458 | 0 | 0 |
| scifact | 68 | 1010 | 1010 | 0 | 0 |

### B5 step1500 vs B5 step2500

| dataset | regression queries | blockers before positive | unjudged blockers | judged nonrel blockers | safe pairs |
|---|---:|---:|---:|---:|---:|
| fiqa | 77 | 1829 | 1829 | 0 | 0 |
| nfcorpus | 48 | 1631 | 1631 | 0 | 0 |
| scifact | 49 | 1222 | 1222 | 0 | 0 |

## Decision

当前不启动 repair training。

允许做的下一步：

```text
1. 使用 TREC g0/g01 roots 做同类 judged-pair audit，因为 TREC qrels 更可能含
   显式 0/graded lower judgments。

2. 对 B16 regression seeds 做人工 adjudication，产出小规模 safe negatives。

3. 只把 B16 seeds 作为分析样本，不作为训练数据。
```

不允许做的下一步：

```text
1. 不把 unjudged blockers 当 negative。
2. 不做 oldpos positive-only injection。
3. 不启动 B13/B14。
4. 不做全域继续训练。
```

## Current Stage-B State

```text
q2_stageb_current = B5 step1500
q2_stageb_safe = B2 step6000
q2_stageb_official_diag = B5 step2500
B13 = do_not_start
repair_training = do_not_start
```
