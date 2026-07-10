# M1551 Protected Tail Selector Audit

Decision: **authorize_m1552_frozen_lexical_residual_distillation**.

| Holdout | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | Head@100 | Target@100 | Gain kept |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | dense | 0.323041 | 0.139690 | 0.269468 | 0.549231 | 1.000000 | 0.009288 | - |
| nfcorpus | m1549_teacher | 0.323041 | 0.140242 | 0.288901 | 0.549231 | 1.000000 | 1.000000 | - |
| nfcorpus | protected_raw_lexical | 0.323041 | 0.140242 | 0.288901 | 0.549231 | 1.000000 | 1.000000 | 1.000 |
| nfcorpus | protected_local_tail | 0.323041 | 0.140302 | 0.290015 | 0.549231 | 1.000000 | 0.517028 | 1.057 |
| nfcorpus | protected_context_tail | 0.323041 | 0.140173 | 0.283726 | 0.549231 | 1.000000 | 0.761610 | 0.734 |
| scifact | dense | 0.714060 | 0.685142 | 0.898222 | 0.694454 | 1.000000 | 0.003333 | - |
| scifact | m1549_teacher | 0.714060 | 0.685675 | 0.949889 | 0.694454 | 1.000000 | 1.000000 | - |
| scifact | protected_raw_lexical | 0.714060 | 0.685675 | 0.949889 | 0.694454 | 1.000000 | 1.000000 | 1.000 |
| scifact | protected_local_tail | 0.714060 | 0.685675 | 0.947667 | 0.694454 | 1.000000 | 0.650000 | 0.957 |
| scifact | protected_context_tail | 0.714060 | 0.685642 | 0.946556 | 0.694454 | 1.000000 | 0.793333 | 0.935 |
| fiqa | dense | 0.510599 | 0.451725 | 0.804102 | 0.599713 | 1.000000 | 0.003086 | - |
| fiqa | m1549_teacher | 0.510599 | 0.451736 | 0.804796 | 0.599713 | 1.000000 | 1.000000 | - |
| fiqa | protected_raw_lexical | 0.510599 | 0.451736 | 0.804796 | 0.599713 | 1.000000 | 1.000000 | 1.000 |
| fiqa | protected_local_tail | 0.510599 | 0.451794 | 0.807626 | 0.599713 | 1.000000 | 0.356481 | 5.074 |
| fiqa | protected_context_tail | 0.510599 | 0.451736 | 0.804796 | 0.599713 | 1.000000 | 0.703704 | 1.000 |

## Gates

- `protected_raw_lexical`: passed=`True`, macro gain kept=`1.0`
- `protected_local_tail`: passed=`True`, macro gain kept=`1.0239670933912883`
- `protected_context_tail`: passed=`True`, macro gain kept=`0.881485603747937`

## Interpretation

A pair-local lexical tail model retains the teacher gain while the hard controller preserves dense top99. Test text-to-posting residual generation with the semantic path frozen.
