# M527 Dense Surface Alignment

M527 trains small adapters from raw AutoModel mean-pooled dense to
materialized official PPLX dense using corpus documents only.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Teacher surface: `row_int8`
- Model revision: `2c4d510dd4a732063c31a0f70193e35067b51fd8`
- Train rows per task: `1024`

## Macro

| Source | Cosine | Active Recall | Active Jaccard | Signed Active Recall | Sign Acc | Active Mag Cos | MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_mean` | 0.99155 | 0.93866 | 0.89398 | 0.93866 | 0.99997 | 0.99756 | 0.00001651 |

## Training
