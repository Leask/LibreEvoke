# QA M1b Step3000 Best-Recall Checkpoint: Do Not Delete

This file marks a promoted recall-stage sample checkpoint.

Checkpoint:

```text
/home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1/bm25sae_stagea_step3000.pt
```

Why this checkpoint is preserved:

```text
Experiment: Qa M1b full-old + new q128/d256 from-zero
Role: best-recall / candidate-admission checkpoint
Selection metric: four-surface sae_model.hit@100 average

qa1_savedbest avg hit@100      = 0.993125
m1b_step3000 avg hit@100       = 0.994457
m1b_fine_step3050 avg hit@100  = 0.994012
3050 vs 3000 delta             = -0.000445
```

Decision:

```text
3000 is the first accepted recall-stage candidate.
Fine-probe from 3000 to 3050 already showed hit@100 decline, so later
training steps are not used as recall-stage promotion candidates.

Do not delete this checkpoint, its run directory, or the matching eval outputs
while Qa-series recall/ranking follow-up experiments reference it.
```

Related outputs:

```text
train_run =
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1

fine_probe_train =
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-recall-fineprobe-3000-3400-v1

fine_probe_eval =
  /home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-recall-fineprobe-3000-3400-eval-v1

report =
  docs/research-reports/qa-medium-mixed-fromzero-m1b-fullold-report.zh.md
```
