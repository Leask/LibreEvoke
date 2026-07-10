# M1552 Frozen Lexical Residual Head

Decision: **stop_residual_head_current_mode**.

| Holdout | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | Target@100 | Gain kept |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | dense | 0.323041 | 0.139690 | 0.269468 | 0.549231 | 0.000000 | - |
| nfcorpus | m1549_teacher | 0.323041 | 0.140242 | 0.288901 | 0.549231 | 1.000000 | - |
| nfcorpus | residual_head | 0.323041 | 0.139764 | 0.270218 | 0.549231 | 0.006192 | 0.039 |
| scifact | dense | 0.714060 | 0.685142 | 0.898222 | 0.694454 | 0.000000 | - |
| scifact | m1549_teacher | 0.714060 | 0.685675 | 0.949889 | 0.694454 | 1.000000 | - |
| scifact | residual_head | 0.714060 | 0.685142 | 0.898222 | 0.694454 | 0.010000 | 0.000 |
| fiqa | dense | 0.510599 | 0.451725 | 0.804102 | 0.599713 | 0.000000 | - |
| fiqa | m1549_teacher | 0.510599 | 0.451736 | 0.804796 | 0.599713 | 1.000000 | - |
| fiqa | residual_head | 0.510599 | 0.451714 | 0.803588 | 0.599713 | 0.006173 | -0.741 |

## Gate

- Passed: `False`
- Macro Recall gain kept: `0.0032741800267182737`
- Failures: `[{'dataset': 'nfcorpus', 'reasons': ['row_recall_gain_retention', 'target_recovery_below_signal_floor']}, {'dataset': 'scifact', 'reasons': ['row_recall_gain_retention', 'target_recovery_below_signal_floor']}, {'dataset': 'fiqa', 'reasons': ['target_recovery_below_signal_floor']}, {'dataset': 'macro', 'reasons': ['macro_recall_gain_retention']}]`
